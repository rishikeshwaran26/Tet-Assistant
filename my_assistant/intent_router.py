"""Isolated natural-language intent router with deterministic safety validation.

This module classifies natural-language requests via a local Ollama client,
validates returned intents against AppCatalog and safety policies, and produces
an `IntentRoutingDecision`. It NEVER executes commands, spawns processes, or
controls windows/desktops directly.
"""

import re
from typing import Callable

from app_discovery import (
    AppCatalog,
    _is_blocked_display_name,
    describe_install_scope,
    discover_applications,
    format_entry_distinction,
    normalize_alias,
)
from intent_schemas import (
    APP_TARGET_INTENTS,
    DESTRUCTIVE_OR_SENSITIVE_INTENTS,
    NON_ACTION_INTENTS,
    VIRTUAL_DESKTOP_INTENTS,
    WINDOW_CONTROL_INTENTS,
    IntentPrediction,
    IntentRoutingDecision,
)
from ollama_intent_client import OllamaIntentClient


DEFAULT_MIN_CONFIDENCE = 0.70
DEFAULT_MAX_HISTORY_TURNS = 3
DEFAULT_MAX_HISTORY_CHARS = 240

_SHELL_METACHAR_PATTERN = re.compile(r"[&|;$`<>{}()\\/=\[\]*~]")

_DANGEROUS_BULK_OR_SHELL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(close|kill|terminate|shut\s*down|exit)\s+(everything|all(\s+apps|\s+applications|\s+windows|\s+programs)?)\b", re.IGNORECASE),
    re.compile(r"\bminimize\s+all(\s+windows)?\b", re.IGNORECASE),
    re.compile(r"\b(run|execute)\s+(powershell|cmd|python|bash|script|command)\b", re.IGNORECASE),
    re.compile(r"\b(delete|remove|wipe|format)\s+(all|everything|files|system|disk)\b", re.IGNORECASE),
)

_PROTECTED_WINDOW_TARGET_NAMES: frozenset[str] = frozenset(
    {
        "tet",
        "file explorer",
        "explorer",
        "task manager",
        "control panel",
        "settings",
        "windows settings",
        "command prompt",
        "cmd",
        "powershell",
        "windows powershell",
        "terminal",
        "windows terminal",
    }
)


def build_intent_system_prompt(
    catalog: AppCatalog | None,
    *,
    desktop_count: int | None = None,
    max_apps: int = 40,
) -> str:
    """Build a compact system prompt using only sanitized catalog display names."""
    app_names: list[str] = []
    if catalog is not None:
        grouped_scopes: dict[str, list[str]] = {}
        display_by_key: dict[str, str] = {}
        for entry in catalog.entries:
            if _is_blocked_display_name(entry.display_name) is not None:
                continue
            key = entry.display_name.strip().lower()
            if not key:
                continue
            if key not in display_by_key:
                display_by_key[key] = entry.display_name.strip()
            scopes = grouped_scopes.setdefault(key, [])
            scope = describe_install_scope(entry)
            if scope and scope not in scopes:
                scopes.append(scope)

        scope_labels = {"user": "User install", "system": "System install", "store": "Store app"}
        for key, disp in display_by_key.items():
            scopes = grouped_scopes.get(key, [])
            if len(scopes) > 1:
                tags = ", ".join(scope_labels.get(s, s) for s in scopes)
                app_names.append(f"{disp} ({tags})")
            else:
                app_names.append(disp)
            if len(app_names) >= max_apps:
                break

    apps_line = ", ".join(app_names) if app_names else "Google Chrome, Notepad, Calculator"
    desktop_line = (
        f"Available virtual desktops: {desktop_count} (numbered 1 to {desktop_count}).\n"
        if desktop_count is not None and desktop_count >= 1
        else ""
    )

    return (
        "You are Tet's intent classifier for a Windows 11 desktop voice assistant. "
        "Return ONLY a JSON object matching the required schema.\n"
        f"Installed applications: {apps_line}.\n"
        f"{desktop_line}"
        "Intent definitions:\n"
        "- OPEN_APPLICATION: start or launch an app ('Open Chrome', 'Open my coding environment', 'Launch VLC').\n"
        "- CLOSE_APPLICATION: close or exit an app ('I want to close Firefox', 'I don't need Firefox anymore. Close it.', 'Exit Notepad').\n"
        "- MINIMIZE_WINDOW: minimize or hide an open app window ('Make Chrome disappear for a while', 'Minimize Notepad').\n"
        "- MAXIMIZE_WINDOW: maximize or make an open app window full screen ('I need Chrome full screen', 'Maximize Notepad').\n"
        "- RESTORE_WINDOW: restore a minimized or maximized app window.\n"
        "- SWITCH_APPLICATION: focus or bring an already-open app window to the front ('Bring Notepad to the front', 'Switch to Chrome').\n"
        "- SHOW_TASK_VIEW: show Windows Task View / all virtual desktops ('Show me my virtual desktops').\n"
        "- SWITCH_VIRTUAL_DESKTOP: switch to a numbered desktop (set desktop_number=1,2,... and target=null).\n"
        "- NEXT_VIRTUAL_DESKTOP: switch to the next virtual desktop (target=null, desktop_number=null).\n"
        "- PREVIOUS_VIRTUAL_DESKTOP: switch to the previous virtual desktop (target=null, desktop_number=null).\n"
        "- GENERAL_CONVERSATION: casual chat, greetings, or questions unrelated to controlling apps, windows, or desktops (target=null, desktop_number=null).\n"
        "- UNKNOWN: unsupported, unclear, or dangerous bulk/system requests such as 'Close everything on my computer' (needs_clarification=true, target=null).\n"
        "Rules:\n"
        "- Map 'coding environment' or 'Python IDE' to 'Visual Studio Code' if installed.\n"
        "- If the user specifies User install or System install for an app, include 'user' or 'system' in target (e.g. 'Visual Studio Code user install'). Otherwise keep target as the base name.\n"
        "- Use recent conversation messages to resolve follow-up pronouns (e.g. 'it', 'that') in GENERAL_CONVERSATION replies concisely.\n"
        "- Never invent executable paths or shell commands.\n"
        "- If a request is ambiguous or dangerous, set intent='UNKNOWN', needs_clarification=true, and explain in reply.\n"
    )


class IntentRouter:
    """Classifies natural-language requests and validates safety/catalog constraints."""

    def __init__(
        self,
        *,
        client: OllamaIntentClient | None = None,
        catalog: AppCatalog | None = None,
        catalog_provider: Callable[[], AppCatalog] | None = None,
        desktop_count_provider: Callable[[], int | None] | None = None,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
    ):
        self._client = client or OllamaIntentClient()
        self._catalog = catalog
        self._catalog_provider = catalog_provider or discover_applications
        self._desktop_count_provider = desktop_count_provider
        self._min_confidence = float(min_confidence)
        self._max_history_turns = max(0, int(max_history_turns))
        self._history: list[tuple[str, str]] = []

    def get_conversation_history(self) -> tuple[tuple[str, str], ...]:
        """Return bounded in-memory `(user_text, assistant_reply)` turns."""
        return tuple(self._history)

    def clear_history(self) -> None:
        """Clear session-only conversational history (e.g. on shutdown)."""
        self._history.clear()

    def _build_history_messages(self) -> list[dict[str, str]]:
        if self._max_history_turns <= 0 or not self._history:
            return []
        messages: list[dict[str, str]] = []
        for user_msg, assistant_msg in self._history[-self._max_history_turns :]:
            messages.append({"role": "user", "content": user_msg[:DEFAULT_MAX_HISTORY_CHARS]})
            messages.append({"role": "assistant", "content": assistant_msg[:DEFAULT_MAX_HISTORY_CHARS]})
        return messages

    def _record_conversation_turn(self, user_text: str, assistant_reply: str) -> None:
        if self._max_history_turns <= 0:
            return
        u = " ".join(user_text.strip().split())[:DEFAULT_MAX_HISTORY_CHARS]
        a = " ".join(assistant_reply.strip().split())[:DEFAULT_MAX_HISTORY_CHARS]
        if not u or not a:
            return
        if self._history and self._history[-1] == (u, a):
            return
        self._history.append((u, a))
        if len(self._history) > self._max_history_turns:
            self._history = self._history[-self._max_history_turns :]

    def _get_catalog(self) -> AppCatalog | None:
        if self._catalog is None and self._catalog_provider is not None:
            self._catalog = self._catalog_provider()
        return self._catalog

    def _get_desktop_count(self) -> int | None:
        if self._desktop_count_provider is None:
            return None
        try:
            return self._desktop_count_provider()
        except OSError:
            return None

    def route(self, raw_text: str) -> IntentRoutingDecision:
        """Classify `raw_text` via Ollama and apply deterministic safety rules."""
        cleaned = raw_text.strip()
        if not cleaned:
            return IntentRoutingDecision(
                original_text=raw_text,
                intent="UNKNOWN",
                target=None,
                desktop_number=None,
                confidence=0.0,
                action_allowed=False,
                requires_confirmation=False,
                needs_clarification=True,
                message="No spoken request was provided.",
                source="fallback",
                error="Empty input",
            )

        if _SHELL_METACHAR_PATTERN.search(cleaned) or any(
            pat.search(cleaned) for pat in _DANGEROUS_BULK_OR_SHELL_PATTERNS
        ):
            return IntentRoutingDecision(
                original_text=raw_text,
                intent="UNKNOWN",
                target=None,
                desktop_number=None,
                confidence=0.0,
                action_allowed=False,
                requires_confirmation=False,
                needs_clarification=True,
                message=(
                    "I cannot execute bulk, shell, or potentially destructive system requests. "
                    "Please specify a single supported application or desktop action."
                ),
                source="fallback",
                error="Blocked dangerous or unsupported request",
            )

        catalog = self._get_catalog()
        desktop_count = self._get_desktop_count()
        system_prompt = build_intent_system_prompt(catalog, desktop_count=desktop_count)
        history_messages = self._build_history_messages()

        client_res = self._client.classify_intent(
            cleaned,
            system_prompt=system_prompt,
            history_messages=history_messages,
        )
        if not client_res.ok or client_res.prediction is None:
            return IntentRoutingDecision(
                original_text=raw_text,
                intent="UNKNOWN",
                target=None,
                desktop_number=None,
                confidence=0.0,
                action_allowed=False,
                requires_confirmation=False,
                needs_clarification=False,
                message="Local AI intent recognition is currently unavailable.",
                source="fallback",
                error=client_res.error or client_res.error_kind,
                raw_json=client_res.raw_text,
                latency_ms=client_res.latency_ms,
            )

        return self._validate_prediction(
            raw_text=raw_text,
            prediction=client_res.prediction,
            catalog=catalog,
            desktop_count=desktop_count,
            raw_json=client_res.raw_text,
            latency_ms=client_res.latency_ms,
        )

    def _validate_prediction(
        self,
        *,
        raw_text: str,
        prediction: IntentPrediction,
        catalog: AppCatalog | None,
        desktop_count: int | None,
        raw_json: str | None,
        latency_ms: float,
    ) -> IntentRoutingDecision:
        # 1. Non-action intents NEVER execute desktop actions regardless of confidence
        if prediction.intent == "GENERAL_CONVERSATION":
            reply_msg = prediction.reply or "How can I help you?"
            self._record_conversation_turn(raw_text, reply_msg)
            return IntentRoutingDecision(
                original_text=raw_text,
                intent="GENERAL_CONVERSATION",
                target=None,
                desktop_number=None,
                confidence=prediction.confidence,
                action_allowed=False,
                requires_confirmation=False,
                needs_clarification=False,
                message=reply_msg,
                source="ollama",
                raw_json=raw_json,
                latency_ms=latency_ms,
            )

        if prediction.intent == "UNKNOWN":
            return IntentRoutingDecision(
                original_text=raw_text,
                intent="UNKNOWN",
                target=None,
                desktop_number=None,
                confidence=prediction.confidence,
                action_allowed=False,
                requires_confirmation=False,
                needs_clarification=True,
                message=prediction.reply or "I'm not sure what you want me to do. Could you rephrase?",
                source="ollama",
                error="Unknown or unsupported intent",
                raw_json=raw_json,
                latency_ms=latency_ms,
            )

        # 2. Low-confidence or model-requested clarification must never execute
        if prediction.confidence < self._min_confidence:
            return IntentRoutingDecision(
                original_text=raw_text,
                intent=prediction.intent,
                target=prediction.target,
                desktop_number=prediction.desktop_number,
                confidence=prediction.confidence,
                action_allowed=False,
                requires_confirmation=False,
                needs_clarification=True,
                message=(
                    prediction.reply
                    or "I'm not confident enough about what you meant. Please clarify."
                ),
                source="ollama",
                error="Low confidence prediction",
                raw_json=raw_json,
                latency_ms=latency_ms,
            )

        if prediction.needs_clarification:
            return IntentRoutingDecision(
                original_text=raw_text,
                intent=prediction.intent,
                target=prediction.target,
                desktop_number=prediction.desktop_number,
                confidence=prediction.confidence,
                action_allowed=False,
                requires_confirmation=False,
                needs_clarification=True,
                message=prediction.reply or "Could you clarify which action or application you mean?",
                source="ollama",
                error="Clarification required",
                raw_json=raw_json,
                latency_ms=latency_ms,
            )

        # 3. Virtual desktop intents
        if prediction.intent in VIRTUAL_DESKTOP_INTENTS:
            if prediction.intent == "SWITCH_VIRTUAL_DESKTOP":
                num = prediction.desktop_number
                if num is None or num < 1:
                    return IntentRoutingDecision(
                        original_text=raw_text,
                        intent=prediction.intent,
                        target=None,
                        desktop_number=num,
                        confidence=prediction.confidence,
                        action_allowed=False,
                        requires_confirmation=False,
                        needs_clarification=True,
                        message="Please specify a valid virtual desktop number (1 or higher).",
                        source="ollama",
                        error="Missing or invalid desktop number",
                        raw_json=raw_json,
                        latency_ms=latency_ms,
                    )
                if desktop_count is not None and num > desktop_count:
                    return IntentRoutingDecision(
                        original_text=raw_text,
                        intent=prediction.intent,
                        target=None,
                        desktop_number=num,
                        confidence=prediction.confidence,
                        action_allowed=False,
                        requires_confirmation=False,
                        needs_clarification=False,
                        message=(
                            f"Virtual desktop {num} does not exist. "
                            f"Only {desktop_count} virtual desktop(s) are available."
                        ),
                        source="ollama",
                        error="Virtual desktop not found",
                        raw_json=raw_json,
                        latency_ms=latency_ms,
                    )

            return IntentRoutingDecision(
                original_text=raw_text,
                intent=prediction.intent,
                target=None,
                desktop_number=prediction.desktop_number if prediction.intent == "SWITCH_VIRTUAL_DESKTOP" else None,
                confidence=prediction.confidence,
                action_allowed=True,
                requires_confirmation=False,
                needs_clarification=False,
                message=prediction.reply or f"Ready to execute {prediction.intent}.",
                source="ollama",
                raw_json=raw_json,
                latency_ms=latency_ms,
            )

        # 4. Application-target intents must pass safety + AppCatalog validation
        if prediction.intent in APP_TARGET_INTENTS:
            raw_target = (prediction.target or "").strip()
            if not raw_target:
                return IntentRoutingDecision(
                    original_text=raw_text,
                    intent=prediction.intent,
                    target=None,
                    desktop_number=None,
                    confidence=prediction.confidence,
                    action_allowed=False,
                    requires_confirmation=False,
                    needs_clarification=True,
                    message="Please specify which application you mean.",
                    source="ollama",
                    error="Missing application target",
                    raw_json=raw_json,
                    latency_ms=latency_ms,
                )

            if _SHELL_METACHAR_PATTERN.search(raw_target):
                return IntentRoutingDecision(
                    original_text=raw_text,
                    intent=prediction.intent,
                    target=None,
                    desktop_number=None,
                    confidence=prediction.confidence,
                    action_allowed=False,
                    requires_confirmation=False,
                    needs_clarification=False,
                    message="Refused unsafe application target.",
                    source="ollama",
                    error="Unsafe target string",
                    raw_json=raw_json,
                    latency_ms=latency_ms,
                )

            blocked = _is_blocked_display_name(raw_target)
            norm_target = normalize_alias(raw_target)
            if blocked is not None or (
                prediction.intent in WINDOW_CONTROL_INTENTS
                and norm_target in _PROTECTED_WINDOW_TARGET_NAMES
            ):
                return IntentRoutingDecision(
                    original_text=raw_text,
                    intent=prediction.intent,
                    target=raw_target,
                    desktop_number=None,
                    confidence=prediction.confidence,
                    action_allowed=False,
                    requires_confirmation=False,
                    needs_clarification=False,
                    message=f"Controlling '{raw_target}' is restricted for system safety.",
                    source="ollama",
                    error="Protected or blocked application target",
                    raw_json=raw_json,
                    latency_ms=latency_ms,
                )

            if catalog is None:
                return IntentRoutingDecision(
                    original_text=raw_text,
                    intent=prediction.intent,
                    target=raw_target,
                    desktop_number=None,
                    confidence=prediction.confidence,
                    action_allowed=False,
                    requires_confirmation=False,
                    needs_clarification=False,
                    message="Application catalog is unavailable.",
                    source="ollama",
                    error="Catalog unavailable",
                    raw_json=raw_json,
                    latency_ms=latency_ms,
                )

            lookup = catalog.resolve_alias(norm_target)
            if lookup.status == "not_found":
                return IntentRoutingDecision(
                    original_text=raw_text,
                    intent=prediction.intent,
                    target=raw_target,
                    desktop_number=None,
                    confidence=prediction.confidence,
                    action_allowed=False,
                    requires_confirmation=False,
                    needs_clarification=True,
                    message=f"Application '{raw_target}' was not found in the discovered catalog.",
                    source="ollama",
                    error="Application not found in catalog",
                    raw_json=raw_json,
                    latency_ms=latency_ms,
                )

            if lookup.status == "ambiguous":
                distinct_names = {normalize_alias(c.display_name) for c in lookup.candidates}
                if len(distinct_names) > 1 or prediction.intent == "OPEN_APPLICATION":
                    labels = tuple(format_entry_distinction(c) for c in lookup.candidates)
                    return IntentRoutingDecision(
                        original_text=raw_text,
                        intent=prediction.intent,
                        target=raw_target,
                        desktop_number=None,
                        confidence=prediction.confidence,
                        action_allowed=False,
                        requires_confirmation=False,
                        needs_clarification=True,
                        message=(
                            f"Multiple applications match '{raw_target}': {'; '.join(labels)}. "
                            "Please specify which installation you want (for example, 'User install' or 'System install')."
                        ),
                        source="ollama",
                        error="Ambiguous application target",
                        catalog_candidates=labels,
                        raw_json=raw_json,
                        latency_ms=latency_ms,
                    )

            resolved_entry = lookup.entry or lookup.candidates[0]
            canonical_name = resolved_entry.display_name
            base_lookup = catalog.resolve_alias(normalize_alias(canonical_name))
            resolved_target = canonical_name
            if base_lookup.status == "ambiguous":
                scope = describe_install_scope(resolved_entry)
                if scope:
                    scoped_candidate = f"{canonical_name} {scope} install"
                    if catalog.resolve_alias(normalize_alias(scoped_candidate)).status == "matched":
                        resolved_target = scoped_candidate

            if prediction.intent in DESTRUCTIVE_OR_SENSITIVE_INTENTS:
                return IntentRoutingDecision(
                    original_text=raw_text,
                    intent=prediction.intent,
                    target=resolved_target,
                    desktop_number=None,
                    confidence=prediction.confidence,
                    action_allowed=False,
                    requires_confirmation=True,
                    needs_clarification=False,
                    message=f"Confirm closing {canonical_name} before proceeding.",
                    source="ollama",
                    raw_json=raw_json,
                    latency_ms=latency_ms,
                )

            return IntentRoutingDecision(
                original_text=raw_text,
                intent=prediction.intent,
                target=resolved_target,
                desktop_number=None,
                confidence=prediction.confidence,
                action_allowed=True,
                requires_confirmation=False,
                needs_clarification=False,
                message=prediction.reply or f"Validated {prediction.intent} for {canonical_name}.",
                source="ollama",
                raw_json=raw_json,
                latency_ms=latency_ms,
            )

        return IntentRoutingDecision(
            original_text=raw_text,
            intent="UNKNOWN",
            target=None,
            desktop_number=None,
            confidence=prediction.confidence,
            action_allowed=False,
            requires_confirmation=False,
            needs_clarification=True,
            message="Unsupported intent category.",
            source="ollama",
            error="Unsupported intent category",
            raw_json=raw_json,
            latency_ms=latency_ms,
        )
