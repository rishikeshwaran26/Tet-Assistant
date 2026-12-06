from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
from typing import Callable, Iterable, Literal

from app_discovery import (
    AppCatalog,
    CatalogEntry,
    CatalogLookupResult,
    SOURCE_CORE_BUILTIN,
    _is_blocked_display_name,
    activate_aumid,
    discover_applications,
    format_entry_distinction,
    is_protected_windowsapps_path,
    is_valid_aumid,
    normalize_alias,
    validate_exe_path,
    validate_shortcut_arguments,
)
from window_controller import (
    WindowAction,
    WindowController,
    format_window_label,
    send_global_window_switch_hotkey,
)
from virtual_desktop_controller import (
    VirtualDesktopCommand,
    VirtualDesktopController,
    parse_virtual_desktop_command,
    read_virtual_desktop_state,
)
from intent_router import IntentRouter
from intent_schemas import IntentRoutingDecision


SHELL_METACHAR_PATTERN = re.compile(r"[&|;$`<>{}()\\/=\[\]*~]")
BENIGN_PUNCT_PATTERN = re.compile(r"[.,!?:;'\"\-]+")

DETACHED_PROCESS = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)

LEADING_FILLERS = (
    "tet ",
    "please ",
    "can you ",
    "could you ",
    "would you ",
)
TRAILING_FILLERS = (
    " please",
    " now",
)

SUPPORTED_LAUNCH_VERBS: tuple[str, ...] = ("open", "launch", "start", "run")
SUPPORTED_CLOSE_VERBS: tuple[str, ...] = ("close", "exit")
SUPPORTED_WINDOW_STATE_VERBS: dict[str, WindowAction] = {
    "minimize": "minimize",
    "minimise": "minimize",
    "maximize": "maximize",
    "maximise": "maximize",
    "restore": "restore",
}
SUPPORTED_SWITCH_PREFIXES: tuple[str, ...] = ("switch to ",)
GLOBAL_WINDOW_SWITCH_COMMANDS: dict[str, Literal["next", "previous"]] = {
    "switch tab": "next",
    "switch tabs": "next",
    "next window": "next",
    "previous window": "previous",
}
REJECTED_BULK_WINDOW_QUERIES: frozenset[str] = frozenset(
    {
        "all",
        "all window",
        "all windows",
        "every window",
        "windows",
        "everything",
    }
)

_CORE_COMMAND_NAMES: dict[str, str] = {
    "google chrome": "chrome",
    "chrome": "chrome",
    "notepad": "notepad",
    "calculator": "calculator",
}


@dataclass(frozen=True)
class AppTarget:
    """Static allowlisted desktop application entry."""

    name: str
    display_name: str
    phrases: tuple[str, ...]
    executable_candidates: tuple[Path, ...]
    which_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class PendingIntentAction:
    """Deferred sensitive action awaiting explicit user confirmation."""

    intent: str
    target: str
    original_text: str


@dataclass(frozen=True)
class CommandResult:
    """Outcome of normalizing, matching, and optionally executing a command."""

    matched: bool
    executed: bool
    command_name: str | None
    normalized_text: str
    message: str
    error: str | None = None
    ambiguous: bool = False
    candidates: tuple[str, ...] = ()
    launch_method: str | None = None
    action: str = "launch"
    requires_confirmation: bool = False
    pending_action: PendingIntentAction | None = None
    intent_source: str | None = None


def build_default_targets() -> tuple[AppTarget, ...]:
    """Build the Phase 2 Step 2 allowlisted application targets."""
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()

    chrome_candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ]
    if local_app_data:
        chrome_candidates.append(
            Path(local_app_data) / "Google" / "Chrome" / "Application" / "chrome.exe"
        )

    return (
        AppTarget(
            name="chrome",
            display_name="Google Chrome",
            phrases=("open chrome", "open google chrome"),
            executable_candidates=tuple(chrome_candidates),
            which_names=("chrome.exe", "chrome"),
        ),
        AppTarget(
            name="notepad",
            display_name="Notepad",
            phrases=("open notepad",),
            executable_candidates=(system_root / "System32" / "notepad.exe",),
            which_names=("notepad.exe",),
        ),
        AppTarget(
            name="calculator",
            display_name="Calculator",
            phrases=("open calculator",),
            executable_candidates=(system_root / "System32" / "calc.exe",),
            which_names=("calc.exe",),
        ),
    )


def normalize_command_text(text: str) -> str:
    """Normalize transcribed command text while rejecting shell-like input."""
    if not text or not text.strip():
        return ""

    stripped = text.strip()
    if SHELL_METACHAR_PATTERN.search(stripped):
        return ""

    cleaned = BENIGN_PUNCT_PATTERN.sub(" ", stripped.lower())
    normalized = " ".join(cleaned.split())
    if not normalized:
        return ""

    changed = True
    while changed:
        changed = False
        for prefix in LEADING_FILLERS:
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix):].strip()
                changed = True
        for suffix in TRAILING_FILLERS:
            if normalized.endswith(suffix):
                normalized = normalized[: -len(suffix)].strip()
                changed = True

    return normalized


def parse_launch_command(raw_text: str) -> tuple[str | None, str, str]:
    """Normalize text and extract `(verb, query_text, full_normalized)` if launch verb valid."""
    normalized = normalize_command_text(raw_text)
    if not normalized:
        return None, "", ""

    words = normalized.split()
    if len(words) < 2 or words[0] not in SUPPORTED_LAUNCH_VERBS:
        return None, "", normalized

    return words[0], " ".join(words[1:]), normalized


def parse_close_command(raw_text: str) -> tuple[str | None, str, str]:
    """Normalize text and extract `(verb, query_text, full_normalized)` if close verb valid."""
    normalized = normalize_command_text(raw_text)
    if not normalized:
        return None, "", ""

    words = normalized.split()
    if len(words) < 2 or words[0] not in SUPPORTED_CLOSE_VERBS:
        return None, "", normalized

    return words[0], " ".join(words[1:]), normalized


def parse_global_window_switch_command(
    raw_text: str,
) -> tuple[Literal["next", "previous"] | None, str]:
    """Match direct global Alt+Tab / Alt+Shift+Tab window-switching phrases."""
    normalized = normalize_command_text(raw_text)
    if not normalized:
        return None, ""
    direction = GLOBAL_WINDOW_SWITCH_COMMANDS.get(normalized)
    return direction, normalized


def parse_window_command(raw_text: str) -> tuple[WindowAction | None, str | None, str, str]:
    """Extract `(action, verb, query_text, normalized)` for close/minimize/maximize/restore/switch."""
    normalized = normalize_command_text(raw_text)
    if not normalized:
        return None, None, "", ""

    for prefix in SUPPORTED_SWITCH_PREFIXES:
        if normalized.startswith(prefix):
            query = normalized[len(prefix):].strip()
            if query:
                return "switch", prefix.strip(), query, normalized
            return None, None, "", normalized

    words = normalized.split()
    if len(words) < 2:
        return None, None, "", normalized

    first = words[0]
    query = " ".join(words[1:])
    if first in SUPPORTED_CLOSE_VERBS:
        return "close", first, query, normalized

    mapped_action = SUPPORTED_WINDOW_STATE_VERBS.get(first)
    if mapped_action is not None:
        return mapped_action, first, query, normalized

    return None, None, "", normalized


def parse_voice_command(raw_text: str) -> tuple[str | None, str | None, str, str]:
    """Extract `(action, verb, query_text, normalized)` for launch or window commands."""
    verb, query, normalized = parse_launch_command(raw_text)
    if verb is not None:
        return "launch", verb, query, normalized

    w_action, w_verb, w_query, w_norm = parse_window_command(raw_text)
    if w_action is not None:
        return w_action, w_verb, w_query, w_norm

    return None, None, "", normalized


def _format_candidate_label(entry: CatalogEntry) -> str:
    return format_entry_distinction(entry)


def _canonical_command_name(entry: CatalogEntry) -> str:
    norm = normalize_alias(entry.display_name)
    if entry.source == SOURCE_CORE_BUILTIN and norm in _CORE_COMMAND_NAMES:
        return _CORE_COMMAND_NAMES[norm]
    return norm or entry.app_id


def validate_catalog_entry_for_launch(
    entry: CatalogEntry,
    *,
    file_exists_fn: Callable[[Path], bool] | None = None,
) -> tuple[bool, Path | None, str | None, str | None]:
    """Strictly re-validate a CatalogEntry immediately before launch.

    Returns `(is_valid, validated_exe_path, error_code, error_message)`.
    """
    blocked_name = _is_blocked_display_name(entry.display_name)
    if blocked_name is not None:
        return (
            False,
            None,
            f"Unsafe catalog entry: {blocked_name}",
            f"Refused unsafe application entry '{entry.display_name}'.",
        )

    if entry.launch_method == "executable":
        if entry.executable_path is None:
            return (
                False,
                None,
                "Executable not found",
                f"Executable for {entry.display_name} was not found.",
            )

        exe_path, exe_err = validate_exe_path(
            str(entry.executable_path),
            allow_squirrel_updater=True,
            file_exists_fn=file_exists_fn,
        )
        if exe_path is None:
            if exe_err == "missing_executable":
                return (
                    False,
                    None,
                    "Executable not found",
                    f"Executable for {entry.display_name} was not found.",
                )
            return (
                False,
                None,
                f"Unsafe catalog entry: {exe_err}",
                f"Refused unsafe executable target for {entry.display_name}.",
            )

        if entry.launch_args:
            joined_args = " ".join(f'"{arg}"' if " " in arg else arg for arg in entry.launch_args)
            validated_args, arg_err = validate_shortcut_arguments(
                exe_path, joined_args, file_exists_fn=file_exists_fn
            )
            if arg_err is not None or validated_args != entry.launch_args:
                return (
                    False,
                    None,
                    f"Unsafe catalog entry: {arg_err or 'argument_mismatch'}",
                    f"Refused unsafe launch arguments for {entry.display_name}.",
                )

        return True, exe_path, None, None

    if entry.launch_method == "aumid":
        if entry.launch_args:
            return (
                False,
                None,
                "Unsafe catalog entry: unexpected_aumid_arguments",
                f"Refused unexpected launch arguments for packaged app {entry.display_name}.",
            )
        if not entry.aumid or not is_valid_aumid(entry.aumid) or is_protected_windowsapps_path(entry.aumid):
            return (
                False,
                None,
                "Unsafe catalog entry: invalid_aumid",
                f"Refused invalid packaged application identifier for {entry.display_name}.",
            )
        return True, None, None, None

    return (
        False,
        None,
        f"Unsafe catalog entry: unsupported_launch_method:{entry.launch_method}",
        f"Unsupported launch method for {entry.display_name}.",
    )


class CommandExecutor:
    """Safe allowlisted and discovered-catalog launcher/closer."""

    def __init__(
        self,
        targets: Iterable[AppTarget] | None = None,
        popen_fn: Callable[..., object] | None = None,
        which_fn: Callable[[str], str | None] | None = None,
        *,
        catalog: AppCatalog | None = None,
        catalog_provider: Callable[[], AppCatalog] | None = None,
        aumid_activator_fn: Callable[[str, str | None], int] | None = None,
        file_exists_fn: Callable[[Path], bool] | None = None,
        window_controller: WindowController | None = None,
        virtual_desktop_controller: VirtualDesktopController | None = None,
        global_window_switcher: Callable[[Literal["next", "previous"]], bool] | None = None,
        intent_router: IntentRouter | None = None,
        enable_ai_intent: bool = False,
    ):
        self._popen = popen_fn or subprocess.Popen
        self._which = which_fn or shutil.which
        self._file_exists_fn = file_exists_fn
        self._aumid_activator = aumid_activator_fn or activate_aumid
        self._window_controller = window_controller or WindowController()
        self._virtual_desktop_controller = (
            virtual_desktop_controller or VirtualDesktopController()
        )
        self._global_window_switcher = (
            global_window_switcher or send_global_window_switch_hotkey
        )
        self._intent_router = intent_router
        self._enable_ai_intent = bool(enable_ai_intent or intent_router is not None)
        self._catalog_lock = threading.Lock()
        self._catalog: AppCatalog | None = None
        self._compact_index: dict[str, tuple[CatalogEntry, ...]] = {}
        self._catalog_provider = catalog_provider or discover_applications

        # Legacy explicit-targets mode when `targets` is passed without `catalog`.
        if targets is not None and catalog is None:
            target_tuple = tuple(targets)
            self._use_catalog = False
            self.targets = target_tuple
            self._phrase_map: dict[str, AppTarget] = {}
            for target in target_tuple:
                for phrase in target.phrases:
                    self._phrase_map[phrase] = target
        else:
            self._use_catalog = True
            self.targets = build_default_targets()
            self._phrase_map = {}
            if catalog is not None:
                self._set_catalog_locked(catalog)

    def _set_catalog_locked(self, catalog: AppCatalog) -> None:
        self._catalog = catalog
        compact_buckets: dict[str, list[CatalogEntry]] = {}
        for alias, matches in catalog.alias_index.items():
            compact = "".join(alias.split())
            if len(compact) < 3:
                continue
            bucket = compact_buckets.setdefault(compact, [])
            for entry in matches:
                if all(existing.app_id != entry.app_id for existing in bucket):
                    bucket.append(entry)
        self._compact_index = {
            compact: tuple(entries) for compact, entries in compact_buckets.items()
        }

    def get_catalog(self, *, refresh: bool = False) -> AppCatalog | None:
        """Return active AppCatalog in catalog mode (discovering lazily on first use)."""
        if not self._use_catalog:
            return None
        with self._catalog_lock:
            if self._catalog is None or refresh:
                catalog = self._catalog_provider()
                self._set_catalog_locked(catalog)
            return self._catalog

    def warmup(self) -> AppCatalog | None:
        """Pre-populate the discovery catalog in background startup before listening."""
        return self.get_catalog(refresh=False)

    def match(self, normalized_text: str) -> AppTarget | None:
        """Return matching AppTarget for an already-normalized command (catalog or static), or None."""
        if not normalized_text:
            return None
        if not self._use_catalog:
            return self._phrase_map.get(normalized_text)

        verb, query, _ = parse_launch_command(normalized_text)
        if verb is None or not query:
            return None
        lookup = self._lookup_catalog(verb, query)
        if lookup.status != "matched" or lookup.entry is None:
            return None
        entry = lookup.entry
        return AppTarget(
            name=_canonical_command_name(entry),
            display_name=entry.display_name,
            phrases=(normalized_text,),
            executable_candidates=(entry.executable_path,) if entry.executable_path else (),
            which_names=(),
        )

    def resolve_executable(self, target: AppTarget) -> Path | None:
        """Resolve an existing executable path strictly from legacy allowlisted candidates."""
        for candidate in target.executable_candidates:
            if candidate.is_file():
                return candidate

        for name in target.which_names:
            found = self._which(name)
            if found:
                found_path = Path(found)
                if found_path.is_file():
                    return found_path

        return None

    def _lookup_catalog(self, verb: str, query: str) -> CatalogLookupResult:
        catalog = self.get_catalog()
        if catalog is None or not query:
            return CatalogLookupResult("not_found", query, None, ())

        query_variants: list[str] = [query]
        if verb == "start" and query.startswith("up ") and len(query) > 3:
            query_variants.append(query[3:].strip())
        for variant in list(query_variants):
            if variant.startswith("the ") and len(variant) > 4:
                query_variants.append(variant[4:].strip())

        # 1. Exact alias lookup against catalog
        for variant in query_variants:
            res = catalog.resolve_alias(variant)
            if res.status != "not_found":
                return res

        # 2. Safe exact space-collapsed fallback (no edit-distance guessing)
        for variant in query_variants:
            compact = "".join(variant.split())
            if len(compact) >= 3 and compact in self._compact_index:
                matches = self._compact_index[compact]
                if len(matches) == 1:
                    return CatalogLookupResult("matched", variant, matches[0], matches)
                return CatalogLookupResult("ambiguous", variant, None, matches)

        return CatalogLookupResult("not_found", query, None, ())

    def execute(self, raw_text: str) -> CommandResult:
        """Normalize, match against allowlist/catalog, validate, and safely launch or close an app."""
        vd_cmd = parse_virtual_desktop_command(raw_text)
        if vd_cmd is not None:
            return self._execute_virtual_desktop(vd_cmd)

        switch_dir, switch_norm = parse_global_window_switch_command(raw_text)
        if switch_dir is not None:
            return self._execute_global_window_switch(switch_dir, switch_norm)

        if not self._use_catalog:
            return self._execute_legacy_targets(raw_text)

        action, verb, query, normalized = parse_voice_command(raw_text)
        if action is None or verb is None or not query:
            if normalized and self._enable_ai_intent:
                return self._execute_ai_intent(raw_text, normalized)
            return CommandResult(
                matched=False,
                executed=False,
                command_name=None,
                normalized_text=normalized,
                message=f"Unknown or unsupported command: {raw_text.strip()!r}",
            )

        if action != "launch" and query in REJECTED_BULK_WINDOW_QUERIES:
            return CommandResult(
                matched=False,
                executed=False,
                command_name=None,
                normalized_text=normalized,
                message=f"Unknown or unsupported command: {raw_text.strip()!r}",
                action=action,
            )

        lookup = self._lookup_catalog(verb, query)
        if lookup.status == "not_found":
            if normalized and self._enable_ai_intent:
                return self._execute_ai_intent(raw_text, normalized)
            return CommandResult(
                matched=False,
                executed=False,
                command_name=None,
                normalized_text=normalized,
                message=f"Unknown or unsupported command: {raw_text.strip()!r}",
                action=action,
            )

        if action in ("close", "minimize", "maximize", "restore", "switch"):
            return self._execute_window_action(lookup, action=action, normalized=normalized)

        return self._execute_launch(lookup, normalized)

    def _execute_launch(self, lookup: CatalogLookupResult, normalized: str) -> CommandResult:
        """Validate and safely launch an application catalog entry."""
        if lookup.status == "ambiguous":
            cand_labels = tuple(_format_candidate_label(c) for c in lookup.candidates)
            joined = "; ".join(cand_labels)
            return CommandResult(
                matched=True,
                executed=False,
                command_name=None,
                normalized_text=normalized,
                message=(
                    f"Multiple applications match '{lookup.query}': {joined}. "
                    "Please specify which installation you want."
                ),
                error="Ambiguous application name",
                ambiguous=True,
                candidates=cand_labels,
                action="launch",
            )

        entry = lookup.entry
        assert entry is not None
        cmd_name = _canonical_command_name(entry)

        valid, exe_path, err_code, err_msg = validate_catalog_entry_for_launch(
            entry, file_exists_fn=self._file_exists_fn
        )
        if not valid:
            return CommandResult(
                matched=True,
                executed=False,
                command_name=cmd_name,
                normalized_text=normalized,
                message=err_msg or f"Cannot safely launch {entry.display_name}.",
                error=err_code,
                launch_method=entry.launch_method,
            )

        if entry.launch_method == "executable":
            assert exe_path is not None
            argv = [str(exe_path), *entry.launch_args]
            try:
                self._popen(
                    argv,
                    shell=False,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                    creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
                )
            except OSError as exc:
                return CommandResult(
                    matched=True,
                    executed=False,
                    command_name=cmd_name,
                    normalized_text=normalized,
                    message=f"Failed to launch {entry.display_name}: {exc}",
                    error=str(exc),
                    launch_method="executable",
                )
            return CommandResult(
                matched=True,
                executed=True,
                command_name=cmd_name,
                normalized_text=normalized,
                message=f"Opened {entry.display_name}.",
                launch_method="executable",
            )

        # Packaged Windows app via validated COM AUMID activation
        assert entry.aumid is not None
        try:
            self._aumid_activator(entry.aumid, None)
        except (OSError, ValueError, RuntimeError) as exc:
            return CommandResult(
                matched=True,
                executed=False,
                command_name=cmd_name,
                normalized_text=normalized,
                message=f"Failed to launch {entry.display_name}: {exc}",
                error=str(exc),
                launch_method="aumid",
            )

        return CommandResult(
            matched=True,
            executed=True,
            command_name=cmd_name,
            normalized_text=normalized,
            message=f"Opened {entry.display_name}.",
            launch_method="aumid",
        )

    def _execute_window_action(
        self,
        lookup: CatalogLookupResult,
        *,
        action: WindowAction,
        normalized: str,
    ) -> CommandResult:
        """Safely execute a single-app window management action via WindowController."""
        candidates = lookup.candidates
        if not candidates and lookup.entry is not None:
            candidates = (lookup.entry,)

        # If alias spans genuinely different app names, do not guess across unrelated apps.
        distinct_names = {normalize_alias(c.display_name) for c in candidates}
        if len(distinct_names) > 1:
            cand_labels = tuple(_format_candidate_label(c) for c in candidates)
            return CommandResult(
                matched=True,
                executed=False,
                command_name=None,
                normalized_text=normalized,
                message=(
                    f"Multiple applications match '{lookup.query}': {'; '.join(cand_labels)}. "
                    f"Please specify which application you want to {action}."
                ),
                error="Ambiguous application name",
                ambiguous=True,
                candidates=cand_labels,
                action=action,
            )

        # Ensure target candidates pass catalog safety checks (no unsafe display names/interpreters)
        for cand in candidates:
            blocked_name = _is_blocked_display_name(cand.display_name)
            if blocked_name is not None:
                return CommandResult(
                    matched=True,
                    executed=False,
                    command_name=_canonical_command_name(cand),
                    normalized_text=normalized,
                    message=f"Refused unsafe application entry '{cand.display_name}'.",
                    error=f"Unsafe catalog entry: {blocked_name}",
                    action=action,
                )

        cmd_name = _canonical_command_name(candidates[0])
        res = self._window_controller.perform_action_for_entries(
            candidates, action=action, query_label=lookup.query
        )

        method_map = {
            "closed": "wm_close",
            "minimized": "show_window",
            "maximized": "show_window",
            "restored": "show_window",
            "switched": "set_foreground",
        }
        if res.status in method_map:
            return CommandResult(
                matched=True,
                executed=True,
                command_name=cmd_name,
                normalized_text=normalized,
                message=res.message,
                launch_method=method_map[res.status],
                action=action,
            )

        if res.status == "ambiguous":
            win_labels = tuple(format_window_label(w) for w in res.matched_windows)
            return CommandResult(
                matched=True,
                executed=False,
                command_name=cmd_name,
                normalized_text=normalized,
                message=res.message,
                error=res.error,
                ambiguous=True,
                candidates=win_labels,
                action=action,
            )

        if res.status in ("not_open", "already_in_state", "already_active"):
            return CommandResult(
                matched=True,
                executed=False,
                command_name=cmd_name,
                normalized_text=normalized,
                message=res.message,
                error=None,
                action=action,
            )

        return CommandResult(
            matched=True,
            executed=False,
            command_name=cmd_name,
            normalized_text=normalized,
            message=res.message,
            error=res.error,
            action=action,
        )

    def _execute_global_window_switch(
        self,
        direction: Literal["next", "previous"],
        normalized: str,
    ) -> CommandResult:
        """Execute a single global Alt+Tab or Alt+Shift+Tab window switch."""
        cmd_name = f"global_window_{direction}"
        try:
            ok = bool(self._global_window_switcher(direction))
        except OSError as exc:
            return CommandResult(
                matched=True,
                executed=False,
                command_name=cmd_name,
                normalized_text=normalized,
                message=f"Failed to switch window: {exc}",
                error=str(exc),
                launch_method="send_input",
                action="global_switch",
            )

        if not ok:
            return CommandResult(
                matched=True,
                executed=False,
                command_name=cmd_name,
                normalized_text=normalized,
                message="Windows blocked the global window switch shortcut.",
                error="SendInput failed for global window switch",
                launch_method="send_input",
                action="global_switch",
            )

        msg = "Switched to next window." if direction == "next" else "Switched to previous window."
        return CommandResult(
            matched=True,
            executed=True,
            command_name=cmd_name,
            normalized_text=normalized,
            message=msg,
            launch_method="send_input",
            action="global_switch",
        )

    def _execute_virtual_desktop(self, vd_cmd: VirtualDesktopCommand) -> CommandResult:
        """Execute a validated Windows 11 Virtual Desktop command."""
        res = self._virtual_desktop_controller.execute_command(vd_cmd)
        if res.action == "task_view":
            cmd_name = "virtual_desktop_task_view"
        elif res.action == "next":
            cmd_name = "virtual_desktop_next"
        elif res.action == "previous":
            cmd_name = "virtual_desktop_previous"
        elif res.target_number is not None:
            cmd_name = f"virtual_desktop_{res.target_number}"
        else:
            cmd_name = "virtual_desktop"

        if res.status in ("task_view_opened", "switched"):
            return CommandResult(
                matched=True,
                executed=True,
                command_name=cmd_name,
                normalized_text=vd_cmd.normalized_text,
                message=res.message,
                launch_method="virtual_desktop",
                action="virtual_desktop",
            )

        if res.status in ("already_active", "boundary"):
            return CommandResult(
                matched=True,
                executed=False,
                command_name=cmd_name,
                normalized_text=vd_cmd.normalized_text,
                message=res.message,
                error=None,
                action="virtual_desktop",
            )

        return CommandResult(
            matched=True,
            executed=False,
            command_name=cmd_name,
            normalized_text=vd_cmd.normalized_text,
            message=res.message,
            error=res.error,
            action="virtual_desktop",
        )

    def _get_intent_router(self) -> IntentRouter:
        if self._intent_router is None:
            self._intent_router = IntentRouter(
                catalog_provider=self.get_catalog,
                desktop_count_provider=lambda: read_virtual_desktop_state().count,
            )
        return self._intent_router

    def clear_conversation_history(self) -> None:
        """Clear session-only conversational history if an IntentRouter is active."""
        if self._intent_router is not None:
            self._intent_router.clear_history()

    def confirm_pending_action(self, pending: PendingIntentAction) -> CommandResult:
        """Execute a previously gated sensitive action after explicit user confirmation."""
        if pending.intent != "CLOSE_APPLICATION" or not pending.target:
            return CommandResult(
                matched=False,
                executed=False,
                command_name=None,
                normalized_text=normalize_command_text(pending.original_text),
                message="No valid pending action to confirm.",
                error="Invalid pending action",
            )

        lookup = self._lookup_catalog("close", normalize_alias(pending.target))
        if lookup.status == "not_found":
            return CommandResult(
                matched=True,
                executed=False,
                command_name=None,
                normalized_text=normalize_command_text(pending.original_text),
                message=f"Application '{pending.target}' was not found.",
                error="Application not found",
                action="close",
            )

        result = self._execute_window_action(
            lookup,
            action="close",
            normalized=normalize_command_text(pending.original_text),
        )
        return CommandResult(
            matched=result.matched,
            executed=result.executed,
            command_name=result.command_name,
            normalized_text=result.normalized_text,
            message=result.message,
            error=result.error,
            ambiguous=result.ambiguous,
            candidates=result.candidates,
            launch_method=result.launch_method,
            action=result.action,
            intent_source="ollama",
        )

    def _execute_ai_intent(self, raw_text: str, normalized: str) -> CommandResult:
        """Route unmatched natural-language text through IntentRouter and existing controllers."""
        decision: IntentRoutingDecision = self._get_intent_router().route(raw_text)

        if decision.intent == "GENERAL_CONVERSATION":
            return CommandResult(
                matched=True,
                executed=False,
                command_name="general_conversation",
                normalized_text=normalized,
                message=decision.message,
                error=None,
                action="conversation",
                intent_source=decision.source,
            )

        if decision.requires_confirmation and decision.target:
            return CommandResult(
                matched=True,
                executed=False,
                command_name=None,
                normalized_text=normalized,
                message=decision.message,
                error=None,
                action="close",
                requires_confirmation=True,
                pending_action=PendingIntentAction(
                    intent=decision.intent,
                    target=decision.target,
                    original_text=raw_text,
                ),
                intent_source=decision.source,
            )

        if not decision.action_allowed:
            if decision.source == "fallback":
                return CommandResult(
                    matched=False,
                    executed=False,
                    command_name=None,
                    normalized_text=normalized,
                    message=(
                        decision.message
                        or f"Unknown or unsupported command: {raw_text.strip()!r}"
                    ),
                    error=decision.error,
                    intent_source=decision.source,
                )
            return CommandResult(
                matched=True,
                executed=False,
                command_name=None,
                normalized_text=normalized,
                message=decision.message,
                error=decision.error,
                ambiguous=bool(decision.catalog_candidates),
                candidates=decision.catalog_candidates,
                intent_source=decision.source,
            )

        # Virtual desktop intents -> existing VirtualDesktopController path
        vd_map = {
            "SHOW_TASK_VIEW": VirtualDesktopCommand(action="task_view", normalized_text=normalized),
            "NEXT_VIRTUAL_DESKTOP": VirtualDesktopCommand(action="next", normalized_text=normalized),
            "PREVIOUS_VIRTUAL_DESKTOP": VirtualDesktopCommand(action="previous", normalized_text=normalized),
            "SWITCH_VIRTUAL_DESKTOP": VirtualDesktopCommand(
                action="switch_to",
                target_number=decision.desktop_number,
                normalized_text=normalized,
            ),
        }
        if decision.intent in vd_map:
            res = self._execute_virtual_desktop(vd_map[decision.intent])
            return CommandResult(
                matched=res.matched,
                executed=res.executed,
                command_name=res.command_name,
                normalized_text=res.normalized_text,
                message=res.message,
                error=res.error,
                launch_method=res.launch_method,
                action=res.action,
                intent_source=decision.source,
            )

        # App-target intents -> existing AppCatalog + launch / WindowController path
        target_query = normalize_alias(decision.target or "")
        if decision.intent == "OPEN_APPLICATION":
            lookup = self._lookup_catalog("open", target_query)
            if lookup.status == "not_found":
                return CommandResult(
                    matched=True,
                    executed=False,
                    command_name=None,
                    normalized_text=normalized,
                    message=f"Application '{decision.target}' was not found.",
                    error="Application not found",
                    intent_source=decision.source,
                )
            res = self._execute_launch(lookup, normalized)
            return CommandResult(
                matched=res.matched,
                executed=res.executed,
                command_name=res.command_name,
                normalized_text=res.normalized_text,
                message=res.message,
                error=res.error,
                ambiguous=res.ambiguous,
                candidates=res.candidates,
                launch_method=res.launch_method,
                action=res.action,
                intent_source=decision.source,
            )

        win_action_map: dict[str, WindowAction] = {
            "MINIMIZE_WINDOW": "minimize",
            "MAXIMIZE_WINDOW": "maximize",
            "RESTORE_WINDOW": "restore",
            "SWITCH_APPLICATION": "switch",
        }
        win_action = win_action_map.get(decision.intent)
        if win_action is not None:
            lookup = self._lookup_catalog(win_action, target_query)
            if lookup.status == "not_found":
                return CommandResult(
                    matched=True,
                    executed=False,
                    command_name=None,
                    normalized_text=normalized,
                    message=f"Application '{decision.target}' was not found.",
                    error="Application not found",
                    action=win_action,
                    intent_source=decision.source,
                )
            res = self._execute_window_action(lookup, action=win_action, normalized=normalized)
            return CommandResult(
                matched=res.matched,
                executed=res.executed,
                command_name=res.command_name,
                normalized_text=res.normalized_text,
                message=res.message,
                error=res.error,
                ambiguous=res.ambiguous,
                candidates=res.candidates,
                launch_method=res.launch_method,
                action=res.action,
                intent_source=decision.source,
            )

        return CommandResult(
            matched=False,
            executed=False,
            command_name=None,
            normalized_text=normalized,
            message=f"Unknown or unsupported command: {raw_text.strip()!r}",
            intent_source=decision.source,
        )

    def _execute_close(self, lookup: CatalogLookupResult, normalized: str) -> CommandResult:
        """Backward-compatible wrapper for window closing."""
        return self._execute_window_action(lookup, action="close", normalized=normalized)

    def _execute_legacy_targets(self, raw_text: str) -> CommandResult:
        normalized = normalize_command_text(raw_text)
        target = self.match(normalized)

        if target is None:
            return CommandResult(
                matched=False,
                executed=False,
                command_name=None,
                normalized_text=normalized,
                message=f"Unknown or unsupported command: {raw_text.strip()!r}",
            )

        exe_path = self.resolve_executable(target)
        if exe_path is None:
            return CommandResult(
                matched=True,
                executed=False,
                command_name=target.name,
                normalized_text=normalized,
                message=f"Executable for {target.display_name} was not found.",
                error="Executable not found",
                launch_method="executable",
            )

        try:
            self._popen(
                [str(exe_path)],
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
            )
        except OSError as exc:
            return CommandResult(
                matched=True,
                executed=False,
                command_name=target.name,
                normalized_text=normalized,
                message=f"Failed to launch {target.display_name}: {exc}",
                error=str(exc),
                launch_method="executable",
            )

        return CommandResult(
            matched=True,
            executed=True,
            command_name=target.name,
            normalized_text=normalized,
            message=f"Opened {target.display_name}.",
            launch_method="executable",
        )


_BRACKETED_PATH_RE = re.compile(r"\s*\[[^\]]+\]")


def format_spoken_feedback(result: CommandResult) -> str:
    """Build a concise, natural spoken response from a CommandResult without leaking paths/JSON."""
    if not result or not result.message:
        return ""
    if not result.matched:
        if result.intent_source == "fallback" and result.error:
            err_lower = result.error.lower()
            if "cooldown" in err_lower:
                return "My local AI is cooling down after an error. Please try again in a moment."
            if "timed out" in err_lower or "timeout" in err_lower:
                return "My local AI is taking too long. Please try again."
            if "blocked dangerous" in err_lower or "empty utterance" in err_lower:
                return "Sorry, I can't run that request."
            return "My local AI is currently unavailable. Please try again."
        return "Sorry, I didn't understand that command."
    cleaned = _BRACKETED_PATH_RE.sub("", result.message).strip()
    if result.requires_confirmation:
        return f"{cleaned} Say yes to confirm or no to cancel."
    return cleaned
