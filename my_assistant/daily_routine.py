"""Daily startup greeting, once-per-day persistence, Chrome profile launcher, and Ollama startup manager."""

from dataclasses import dataclass
from datetime import date
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable, Literal, Sequence
from urllib.parse import urlparse

from app_discovery import (
    AppCatalog,
    normalize_alias,
    validate_exe_path,
)
from ollama_intent_client import (
    DEFAULT_OLLAMA_MODEL,
    OllamaClientResult,
    OllamaIntentClient,
)


GREETING_TEXT = "Hey Rishi! I'm ready. What about you?"
DAILY_QUESTION_TEXT = "Shall we begin our three daily tasks?"
ACCEPTED_TEXT = "Alright! Let's get started."
DECLINED_TEXT = "No problem! We'll try next time."
CLARIFICATION_TEXT = (
    "Sorry, did you mean yes to start the three daily tasks, or no to skip today?"
)
PARTIAL_LAUNCH_ERROR_TEXT = (
    "I tried to start your daily tasks, but some websites could not be opened."
)

DETACHED_PROCESS = getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)

_DEFAULT_MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_STATE_FILE = _DEFAULT_MODULE_DIR / "daily_routine_state.json"
DEFAULT_CONFIG_FILE = _DEFAULT_MODULE_DIR / "daily_routine_config.json"

_URL_UNSAFE_CHARS_RE = re.compile(r"[\s\"'`<>|;&$(){}\\]")
_PROFILE_DIR_SAFE_RE = re.compile(r"^[A-Za-z0-9 _.-]+$")
_PUNCT_TRIM_RE = re.compile(r"[.,!?;:\-]+")
_APOSTROPHE_RE = re.compile(r"['’]")
_WHITESPACE_RE = re.compile(r"\s+")

RoutineDecision = Literal["YES", "NO", "AMBIGUOUS"]

DAILY_RESPONSE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["YES", "NO", "AMBIGUOUS"]},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "needs_clarification": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["decision", "confidence", "needs_clarification", "reason"],
    "additionalProperties": False,
}

_DAILY_RESPONSE_SYSTEM_PROMPT = (
    "You interpret a user's spoken reply to Tet asking: 'Shall we begin our three daily tasks?'\n"
    "Return ONLY JSON matching the schema.\n"
    "Classification rules:\n"
    "- YES: affirmative intent to start now (e.g. 'Yes', 'Yeah', 'Sure', 'Let's go', "
    "'Let's get started', 'Absolutely', 'Start the routine', 'Go ahead', 'Okay do it').\n"
    "- NO: declining or postponing today (e.g. 'No', 'Not now', 'Maybe later', 'Skip today', "
    "'Not today', 'Nah', 'Another time', 'No thanks').\n"
    "- AMBIGUOUS: unclear, off-topic, contradictory, or uncertain replies (e.g. 'What?', "
    "'Maybe', 'I am not sure', 'Yes maybe later', 'Hold on'). Set needs_clarification=true."
)

_FALLBACK_YES_PHRASES: frozenset[str] = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "lets go",
        "let s go",
        "let us go",
        "lets get started",
        "let s get started",
        "let us get started",
        "get started",
        "absolutely",
        "definitely",
        "of course",
        "start the routine",
        "start routine",
        "start daily tasks",
        "begin",
        "go ahead",
        "ok",
        "okay",
        "alright",
        "all right",
        "do it",
        "ready",
    }
)

_FALLBACK_NO_PHRASES: frozenset[str] = frozenset(
    {
        "no",
        "nope",
        "nah",
        "not now",
        "maybe later",
        "later",
        "skip",
        "skip today",
        "skip it",
        "not today",
        "no thanks",
        "no thank you",
        "cancel",
        "dont",
        "don t",
        "next time",
        "another time",
        "pass",
    }
)

_AMBIGUOUS_HEDGES: frozenset[str] = frozenset(
    {
        "maybe",
        "not sure",
        "unsure",
        "i dont know",
        "i don t know",
        "what",
        "huh",
        "hold on",
        "wait",
        "depends",
    }
)


@dataclass(frozen=True)
class DailyTaskSite:
    """One daily website entry bound to a verified Chrome profile directory."""

    name: str
    url: str
    profile_directory: str
    profile_label: str = ""


def default_chrome_user_data_dir() -> Path | None:
    """Return the standard per-user Chrome User Data directory when LOCALAPPDATA is set."""
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if not local_app_data:
        return None
    return Path(local_app_data) / "Google" / "Chrome" / "User Data"


DEFAULT_DAILY_TASKS: tuple[DailyTaskSite, ...] = (
    DailyTaskSite(
        name="LeetCode",
        url="https://leetcode.com/",
        profile_directory="Profile 1",
        profile_label="Rishikesh (rishi)",
    ),
    DailyTaskSite(
        name="2Captcha",
        url="https://2captcha.com/",
        profile_directory="Profile 1",
        profile_label="Rishikesh (rishi)",
    ),
    DailyTaskSite(
        name="YouTube Studio",
        url="https://studio.youtube.com/",
        profile_directory="Profile 3",
        profile_label="SHIVTECH",
    ),
)


def is_valid_http_url(url: str) -> bool:
    """Validate that `url` is a clean http/https URL without unsafe shell characters."""
    if not isinstance(url, str):
        return False
    stripped = url.strip()
    if not stripped or _URL_UNSAFE_CHARS_RE.search(stripped):
        return False
    parsed = urlparse(stripped)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def load_daily_tasks(config_path: Path | None = None) -> tuple[tuple[DailyTaskSite, ...], str | None]:
    """Load daily task sites from optional config file, falling back to verified defaults."""
    target_path = config_path if config_path is not None else DEFAULT_CONFIG_FILE
    if not target_path.exists():
        return DEFAULT_DAILY_TASKS, None

    try:
        raw = json.loads(target_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return (), f"Failed to read daily routine config '{target_path}': {exc}"

    raw_tasks = raw.get("tasks") if isinstance(raw, dict) else None
    if not isinstance(raw_tasks, list) or not raw_tasks:
        return (), f"Daily routine config '{target_path}' has missing or empty 'tasks' list."

    parsed_tasks: list[DailyTaskSite] = []
    for idx, item in enumerate(raw_tasks):
        if not isinstance(item, dict):
            return (), f"Task entry #{idx + 1} in '{target_path}' must be an object."
        name = str(item.get("name", "")).strip()
        url = str(item.get("url", "")).strip()
        profile_dir = str(item.get("profile_directory", "")).strip()
        profile_label = str(item.get("profile_label", "")).strip()
        if not name or not profile_dir:
            return (), f"Task entry #{idx + 1} in '{target_path}' is missing 'name' or 'profile_directory'."
        if not is_valid_http_url(url):
            return (), f"Task '{name}' has missing or invalid website URL."
        parsed_tasks.append(
            DailyTaskSite(
                name=name,
                url=url,
                profile_directory=profile_dir,
                profile_label=profile_label,
            )
        )
    return tuple(parsed_tasks), None


@dataclass(frozen=True)
class DailyRoutineState:
    """Persisted local calendar-day tracking state."""

    last_prompted_date: str | None = None
    last_decision: Literal["pending", "accepted", "declined"] | None = None
    accepted_date: str | None = None
    declined_date: str | None = None
    websites_opened_date: str | None = None
    last_opened_sites: tuple[str, ...] = ()


class DailyRoutineStateStore:
    """Crash-safe atomic JSON persistence enforcing the once-per-calendar-day rule."""

    def __init__(
        self,
        state_path: Path | None = None,
        *,
        date_provider: Callable[[], date] | None = None,
    ):
        self.state_path = Path(state_path) if state_path is not None else DEFAULT_STATE_FILE
        self._date_provider = date_provider or date.today
        self._lock = threading.Lock()

    def today_iso(self) -> str:
        return self._date_provider().isoformat()

    def _read_locked(self) -> DailyRoutineState:
        if not self.state_path.exists():
            return DailyRoutineState()
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return DailyRoutineState()
        if not isinstance(data, dict):
            return DailyRoutineState()

        raw_sites = data.get("last_opened_sites", [])
        sites = tuple(str(s) for s in raw_sites if isinstance(s, str)) if isinstance(raw_sites, list) else ()
        raw_dec = data.get("last_decision")
        dec: Literal["pending", "accepted", "declined"] | None = (
            raw_dec if raw_dec in ("pending", "accepted", "declined") else None
        )
        return DailyRoutineState(
            last_prompted_date=str(data["last_prompted_date"]) if data.get("last_prompted_date") else None,
            last_decision=dec,
            accepted_date=str(data["accepted_date"]) if data.get("accepted_date") else None,
            declined_date=str(data["declined_date"]) if data.get("declined_date") else None,
            websites_opened_date=str(data["websites_opened_date"]) if data.get("websites_opened_date") else None,
            last_opened_sites=sites,
        )

    def _write_locked(self, state: DailyRoutineState) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "last_prompted_date": state.last_prompted_date,
            "last_decision": state.last_decision,
            "accepted_date": state.accepted_date,
            "declined_date": state.declined_date,
            "websites_opened_date": state.websites_opened_date,
            "last_opened_sites": list(state.last_opened_sites),
        }
        tmp_path = self.state_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.state_path)

    def load_state(self) -> DailyRoutineState:
        with self._lock:
            return self._read_locked()

    def should_prompt_today(self) -> bool:
        """Return True only if today's local date has not been prompted, accepted, or declined."""
        today = self.today_iso()
        with self._lock:
            st = self._read_locked()
            return (
                st.last_prompted_date != today
                and st.accepted_date != today
                and st.declined_date != today
            )

    def websites_opened_today(self) -> bool:
        today = self.today_iso()
        with self._lock:
            return self._read_locked().websites_opened_date == today

    def mark_prompt_started(self) -> DailyRoutineState:
        """Persist today's date BEFORE speaking the question to guard against crashes/restarts."""
        today = self.today_iso()
        with self._lock:
            st = self._read_locked()
            updated = DailyRoutineState(
                last_prompted_date=today,
                last_decision="pending",
                accepted_date=st.accepted_date,
                declined_date=st.declined_date,
                websites_opened_date=st.websites_opened_date,
                last_opened_sites=st.last_opened_sites,
            )
            self._write_locked(updated)
            return updated

    def mark_accepted(self) -> DailyRoutineState:
        today = self.today_iso()
        with self._lock:
            st = self._read_locked()
            updated = DailyRoutineState(
                last_prompted_date=today,
                last_decision="accepted",
                accepted_date=today,
                declined_date=st.declined_date if st.declined_date != today else None,
                websites_opened_date=st.websites_opened_date,
                last_opened_sites=st.last_opened_sites,
            )
            self._write_locked(updated)
            return updated

    def mark_websites_opened(self, opened_sites: Sequence[str]) -> DailyRoutineState:
        today = self.today_iso()
        with self._lock:
            st = self._read_locked()
            updated = DailyRoutineState(
                last_prompted_date=today,
                last_decision="accepted",
                accepted_date=today,
                declined_date=st.declined_date if st.declined_date != today else None,
                websites_opened_date=today,
                last_opened_sites=tuple(opened_sites),
            )
            self._write_locked(updated)
            return updated

    def mark_declined(self) -> DailyRoutineState:
        today = self.today_iso()
        with self._lock:
            st = self._read_locked()
            updated = DailyRoutineState(
                last_prompted_date=today,
                last_decision="declined",
                accepted_date=st.accepted_date if st.accepted_date != today else None,
                declined_date=today,
                websites_opened_date=st.websites_opened_date,
                last_opened_sites=st.last_opened_sites,
            )
            self._write_locked(updated)
            return updated


@dataclass(frozen=True)
class DailyResponseInterpretation:
    """Validated interpretation of the user's YES/NO/AMBIGUOUS reply."""

    decision: RoutineDecision
    source: Literal["ollama", "fallback", "ambiguity_guard"]
    confidence: float
    reason: str
    error: str | None = None


def _normalize_reply_text(text: str) -> str:
    no_apos = _APOSTROPHE_RE.sub("", text.lower().strip())
    cleaned = _PUNCT_TRIM_RE.sub(" ", no_apos)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _deterministic_yes_no_fallback(text: str) -> DailyResponseInterpretation:
    norm = _normalize_reply_text(text)
    if not norm:
        return DailyResponseInterpretation("AMBIGUOUS", "fallback", 0.0, "Empty reply.")

    # Reject explicit ambiguity hedges and mixed affirmative/negative phrases first
    if norm in _AMBIGUOUS_HEDGES:
        return DailyResponseInterpretation("AMBIGUOUS", "ambiguity_guard", 0.0, "Uncertain reply.")

    words = set(norm.split())
    has_yes_token = bool(words & {"yes", "yeah", "yep", "yup", "sure", "absolutely", "okay", "ok"})
    has_no_token = bool(words & {"no", "nope", "nah", "skip", "cancel", "never"})
    if has_yes_token and has_no_token:
        return DailyResponseInterpretation("AMBIGUOUS", "ambiguity_guard", 0.0, "Contradictory reply.")

    if norm in _FALLBACK_YES_PHRASES:
        return DailyResponseInterpretation("YES", "fallback", 0.9, f"Matched affirmative phrase '{norm}'.")
    if norm in _FALLBACK_NO_PHRASES:
        return DailyResponseInterpretation("NO", "fallback", 0.9, f"Matched negative phrase '{norm}'.")

    # Bounded prefix/suffix checks (never trigger on bare substrings inside unrelated sentences)
    for phrase in ("yes ", "yeah ", "sure ", "let s go", "lets go", "let s get started", "lets get started"):
        if norm.startswith(phrase):
            return DailyResponseInterpretation("YES", "fallback", 0.85, f"Matched affirmative prefix '{phrase.strip()}'.")
    for phrase in ("no ", "nope ", "not now", "maybe later", "skip today", "not today"):
        if norm.startswith(phrase):
            return DailyResponseInterpretation("NO", "fallback", 0.85, f"Matched negative prefix '{phrase.strip()}'.")

    return DailyResponseInterpretation("AMBIGUOUS", "fallback", 0.0, "Unrecognized natural response without AI.")


def interpret_daily_routine_response(
    raw_text: str,
    *,
    ollama_client: OllamaIntentClient | None = None,
    min_confidence: float = 0.70,
) -> DailyResponseInterpretation:
    """Interpret natural YES/NO responses using local Ollama with deterministic fallback."""
    cleaned = raw_text.strip()
    norm = _normalize_reply_text(cleaned)
    if not norm:
        return DailyResponseInterpretation("AMBIGUOUS", "ambiguity_guard", 0.0, "Empty utterance.")

    if norm in _AMBIGUOUS_HEDGES:
        return DailyResponseInterpretation("AMBIGUOUS", "ambiguity_guard", 0.0, "Uncertain reply.")

    words = set(norm.split())
    if bool(words & {"yes", "yeah", "yep", "sure"}) and bool(words & {"no", "nope", "nah", "not", "later", "skip"}):
        return DailyResponseInterpretation("AMBIGUOUS", "ambiguity_guard", 0.0, "Mixed/contradictory reply.")

    if ollama_client is not None:
        ai_res: OllamaClientResult = ollama_client.query_structured_json(
            cleaned,
            system_prompt=_DAILY_RESPONSE_SYSTEM_PROMPT,
            json_schema=DAILY_RESPONSE_JSON_SCHEMA,
        )
        if ai_res.ok and ai_res.raw_text:
            try:
                parsed = json.loads(ai_res.raw_text)
            except json.JSONDecodeError as exc:
                fallback = _deterministic_yes_no_fallback(cleaned)
                return DailyResponseInterpretation(
                    decision=fallback.decision,
                    source="fallback",
                    confidence=fallback.confidence,
                    reason=fallback.reason,
                    error=f"Malformed Ollama daily-routine JSON: {exc}",
                )

            if isinstance(parsed, dict):
                decision = parsed.get("decision")
                needs_clarification = parsed.get("needs_clarification")
                raw_conf = parsed.get("confidence", 0.0)
                try:
                    confidence = float(raw_conf)
                except (TypeError, ValueError):
                    confidence = 0.0

                if (
                    decision in ("YES", "NO")
                    and needs_clarification is False
                    and confidence >= min_confidence
                ):
                    return DailyResponseInterpretation(
                        decision=decision,
                        source="ollama",
                        confidence=confidence,
                        reason=str(parsed.get("reason", "")) or "Classified by local Ollama.",
                    )
                return DailyResponseInterpretation(
                    decision="AMBIGUOUS",
                    source="ollama",
                    confidence=confidence,
                    reason=str(parsed.get("reason", "")) or "Low-confidence or ambiguous reply.",
                )

        # Ollama offline/timeout/error -> fall back cleanly to deterministic YES/NO rules
        fallback = _deterministic_yes_no_fallback(cleaned)
        return DailyResponseInterpretation(
            decision=fallback.decision,
            source="fallback",
            confidence=fallback.confidence,
            reason=fallback.reason,
            error=ai_res.error,
        )

    return _deterministic_yes_no_fallback(cleaned)


@dataclass(frozen=True)
class TabOpenResult:
    site: DailyTaskSite
    opened: bool
    command: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class RoutineLaunchSummary:
    all_opened: bool
    results: tuple[TabOpenResult, ...]
    error: str | None = None


def resolve_chrome_executable(
    *,
    catalog: AppCatalog | None = None,
    file_exists_fn: Callable[[Path], bool] | None = None,
) -> Path | None:
    """Resolve verified Google Chrome executable via existing AppCatalog or standard Windows install paths."""
    exists_fn = file_exists_fn or Path.exists
    if catalog is not None:
        for entry in catalog.alias_index.get(normalize_alias("google chrome"), ()):
            if entry.launch_method == "executable" and entry.executable_path is not None:
                ok, validated, _code, _msg = validate_exe_path(
                    entry.executable_path,
                    file_exists_fn=exists_fn,
                )
                if ok and validated is not None:
                    return validated

    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ]
    if local_app_data:
        candidates.append(Path(local_app_data) / "Google" / "Chrome" / "Application" / "chrome.exe")

    for cand in candidates:
        ok, validated, _code, _msg = validate_exe_path(cand, file_exists_fn=exists_fn)
        if ok and validated is not None:
            return validated
    return None


class BrowserRoutineLauncher:
    """Safely opens daily websites as separate tabs in their verified Chrome profiles."""

    def __init__(
        self,
        *,
        user_data_dir: Path | None = None,
        chrome_exe_resolver: Callable[[], Path | None] | None = None,
        dir_exists_fn: Callable[[Path], bool] | None = None,
        popen_fn: Callable[..., Any] | None = None,
        tab_delay_s: float = 0.25,
        sleep_fn: Callable[[float], None] | None = None,
    ):
        self.user_data_dir = (
            Path(user_data_dir) if user_data_dir is not None else default_chrome_user_data_dir()
        )
        self._chrome_exe_resolver = chrome_exe_resolver or resolve_chrome_executable
        self._dir_exists_fn = dir_exists_fn or Path.is_dir
        self._popen = popen_fn or subprocess.Popen
        self.tab_delay_s = max(0.0, float(tab_delay_s))
        self._sleep = sleep_fn or time.sleep

    def open_tasks(self, tasks: Sequence[DailyTaskSite]) -> RoutineLaunchSummary:
        if not tasks:
            return RoutineLaunchSummary(all_opened=False, results=(), error="No daily tasks configured.")

        chrome_exe = self._chrome_exe_resolver()
        if chrome_exe is None:
            return RoutineLaunchSummary(
                all_opened=False,
                results=tuple(
                    TabOpenResult(site=t, opened=False, error="Google Chrome executable not found.")
                    for t in tasks
                ),
                error="Google Chrome executable not found.",
            )

        results: list[TabOpenResult] = []
        for idx, site in enumerate(tasks):
            if not is_valid_http_url(site.url):
                results.append(
                    TabOpenResult(
                        site=site,
                        opened=False,
                        error=f"Invalid or missing URL for {site.name}.",
                    )
                )
                continue

            if (
                not site.profile_directory
                or ".." in site.profile_directory
                or not _PROFILE_DIR_SAFE_RE.match(site.profile_directory)
            ):
                results.append(
                    TabOpenResult(
                        site=site,
                        opened=False,
                        error=f"Invalid Chrome profile directory for {site.name}.",
                    )
                )
                continue

            if self.user_data_dir is None or not self._dir_exists_fn(
                self.user_data_dir / site.profile_directory
            ):
                results.append(
                    TabOpenResult(
                        site=site,
                        opened=False,
                        error=f"Chrome profile directory '{site.profile_directory}' not found.",
                    )
                )
                continue

            argv = [
                str(chrome_exe),
                f"--profile-directory={site.profile_directory}",
                site.url,
            ]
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
                results.append(
                    TabOpenResult(
                        site=site,
                        opened=False,
                        command=tuple(argv),
                        error=f"Failed to open Chrome tab for {site.name}: {exc}",
                    )
                )
                continue

            results.append(TabOpenResult(site=site, opened=True, command=tuple(argv)))
            if idx + 1 < len(tasks) and self.tab_delay_s > 0.0:
                self._sleep(self.tab_delay_s)

        all_opened = all(r.opened for r in results)
        errors = [r.error for r in results if r.error]
        return RoutineLaunchSummary(
            all_opened=all_opened,
            results=tuple(results),
            error="; ".join(errors) if errors else None,
        )


@dataclass(frozen=True)
class OllamaStartupStatus:
    """Result of automatic local Ollama server and model verification."""

    server_running: bool
    model_available: bool
    started_by_tet: bool
    models: tuple[str, ...] = ()
    error: str | None = None


def resolve_ollama_executable(which_fn: Callable[[str], str | None] | None = None) -> Path | None:
    """Locate local Ollama CLI executable without downloading anything."""
    lookup = which_fn or shutil.which
    found = lookup("ollama")
    if found:
        cand = Path(found)
        if cand.exists() and cand.is_file():
            return cand
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        fallback = Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe"
        if fallback.exists() and fallback.is_file():
            return fallback
    return None


def _model_is_present(installed_models: Iterable[str], required_model: str) -> bool:
    target = required_model.strip().lower()
    if not target:
        return False
    for m in installed_models:
        cand = m.strip().lower()
        if cand == target or cand == f"{target}:latest":
            return True
    return False


class OllamaStartupManager:
    """Checks, optionally launches `ollama serve`, and verifies `qwen3.5:4b` availability."""

    def __init__(
        self,
        *,
        client: OllamaIntentClient,
        required_model: str = DEFAULT_OLLAMA_MODEL,
        startup_timeout_s: float = 15.0,
        poll_interval_s: float = 0.4,
        exe_resolver: Callable[[], Path | None] | None = None,
        popen_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ):
        self.client = client
        self.required_model = required_model
        self.startup_timeout_s = max(0.2, float(startup_timeout_s))
        self.poll_interval_s = max(0.05, float(poll_interval_s))
        self._exe_resolver = exe_resolver or resolve_ollama_executable
        self._popen = popen_fn or subprocess.Popen
        self._sleep = sleep_fn or time.sleep
        self._clock = clock_fn or time.monotonic
        self._lock = threading.Lock()
        self._serve_process: Any = None
        self.last_status: OllamaStartupStatus | None = None

    def ensure_running(self, *, stop_event: threading.Event | None = None) -> OllamaStartupStatus:
        """Reuse running Ollama or launch `ollama serve` once without blocking UI thread."""
        with self._lock:
            ok, models, err = self.client.is_available(timeout_s=1.5)
            if ok:
                self.client.reset_cooldown()
                has_model = _model_is_present(models, self.required_model)
                status = OllamaStartupStatus(
                    server_running=True,
                    model_available=has_model,
                    started_by_tet=False,
                    models=tuple(models),
                    error=(
                        None
                        if has_model
                        else f"Required Ollama model '{self.required_model}' is not installed."
                    ),
                )
                self.last_status = status
                return status

            # Avoid spawning duplicate `ollama serve` processes from this manager if one is alive
            if self._serve_process is not None and getattr(self._serve_process, "poll", lambda: 0)() is None:
                started_now = False
            else:
                exe_path = self._exe_resolver()
                if exe_path is None:
                    status = OllamaStartupStatus(
                        server_running=False,
                        model_available=False,
                        started_by_tet=False,
                        error=err or "Ollama executable not found.",
                    )
                    self.last_status = status
                    return status

                try:
                    self._serve_process = self._popen(
                        [str(exe_path), "serve"],
                        shell=False,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        close_fds=True,
                        creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP,
                    )
                    started_now = True
                except OSError as exc:
                    status = OllamaStartupStatus(
                        server_running=False,
                        model_available=False,
                        started_by_tet=False,
                        error=f"Failed to launch 'ollama serve': {exc}",
                    )
                    self.last_status = status
                    return status

            deadline = self._clock() + self.startup_timeout_s
            last_err = err
            while self._clock() < deadline:
                if stop_event is not None and stop_event.is_set():
                    status = OllamaStartupStatus(
                        server_running=False,
                        model_available=False,
                        started_by_tet=started_now,
                        error="Ollama startup cancelled during shutdown.",
                    )
                    self.last_status = status
                    return status

                ok, models, poll_err = self.client.is_available(timeout_s=1.0)
                if ok:
                    self.client.reset_cooldown()
                    has_model = _model_is_present(models, self.required_model)
                    status = OllamaStartupStatus(
                        server_running=True,
                        model_available=has_model,
                        started_by_tet=started_now,
                        models=tuple(models),
                        error=(
                            None
                            if has_model
                            else f"Required Ollama model '{self.required_model}' is not installed."
                        ),
                    )
                    self.last_status = status
                    return status

                last_err = poll_err
                if stop_event is not None and self._sleep is time.sleep:
                    stop_event.wait(self.poll_interval_s)
                else:
                    self._sleep(self.poll_interval_s)

            status = OllamaStartupStatus(
                server_running=False,
                model_available=False,
                started_by_tet=started_now,
                error=last_err or f"Timed out waiting for Ollama after {self.startup_timeout_s:.1f}s.",
            )
            self.last_status = status
            return status


@dataclass(frozen=True)
class DailyResponseOutcome:
    """Outcome after interpreting and acting on the user's daily routine response."""

    decision: RoutineDecision
    spoken_text: str
    keep_listening: bool = False
    launch_summary: RoutineLaunchSummary | None = None
    error: str | None = None


class DailyRoutineCoordinator:
    """Coordinates once-per-day startup prompting, response handling, and Chrome tab opening."""

    def __init__(
        self,
        *,
        state_store: DailyRoutineStateStore | None = None,
        launcher: BrowserRoutineLauncher | None = None,
        ollama_client: OllamaIntentClient | None = None,
        tasks: Sequence[DailyTaskSite] | None = None,
        config_path: Path | None = None,
        max_clarifications: int = 1,
    ):
        self.state_store = state_store or DailyRoutineStateStore()
        self.launcher = launcher or BrowserRoutineLauncher()
        self.ollama_client = ollama_client
        self._config_path = config_path
        if tasks is not None:
            self.tasks = tuple(tasks)
            self.config_error: str | None = None
        else:
            self.tasks, self.config_error = load_daily_tasks(config_path)
        self.max_clarifications = max(0, int(max_clarifications))
        self._startup_lock = threading.Lock()
        self._session_prompt_triggered = False
        self._clarifications_asked = 0

    def try_begin_startup_prompt(self) -> tuple[bool, str | None]:
        """Atomically claim today's single startup prompt before any speech output."""
        with self._startup_lock:
            if self._session_prompt_triggered:
                return False, None
            if self.config_error:
                self._session_prompt_triggered = True
                return False, self.config_error
            if not self.tasks:
                self._session_prompt_triggered = True
                return False, "No daily tasks configured."
            if not self.state_store.should_prompt_today():
                self._session_prompt_triggered = True
                return False, None

            self.state_store.mark_prompt_started()
            self._session_prompt_triggered = True
            self._clarifications_asked = 0
            return True, None

    @staticmethod
    def build_startup_speech() -> str:
        return f"{GREETING_TEXT} {DAILY_QUESTION_TEXT}"

    def evaluate_response(self, raw_text: str) -> DailyResponseOutcome:
        """Interpret and persist YES/NO/AMBIGUOUS state before opening websites."""
        interp = interpret_daily_routine_response(
            raw_text,
            ollama_client=self.ollama_client,
        )
        if interp.decision == "YES":
            self.state_store.mark_accepted()
            return DailyResponseOutcome(
                decision="YES",
                spoken_text=ACCEPTED_TEXT,
                keep_listening=False,
            )

        if interp.decision == "NO":
            self.state_store.mark_declined()
            return DailyResponseOutcome(
                decision="NO",
                spoken_text=DECLINED_TEXT,
                keep_listening=False,
            )

        if self._clarifications_asked < self.max_clarifications:
            self._clarifications_asked += 1
            return DailyResponseOutcome(
                decision="AMBIGUOUS",
                spoken_text=CLARIFICATION_TEXT,
                keep_listening=True,
                error=interp.error,
            )

        return DailyResponseOutcome(
            decision="AMBIGUOUS",
            spoken_text=DECLINED_TEXT,
            keep_listening=False,
            error=interp.error or "Daily routine reply remained ambiguous.",
        )

    def launch_daily_tasks(self) -> RoutineLaunchSummary:
        """Open configured websites if they have not already been opened today."""
        if self.state_store.websites_opened_today():
            return RoutineLaunchSummary(all_opened=True, results=())

        summary = self.launcher.open_tasks(self.tasks)
        opened_names = [r.site.name for r in summary.results if r.opened]
        if opened_names:
            self.state_store.mark_websites_opened(opened_names)
        return summary

    def handle_user_response(self, raw_text: str) -> DailyResponseOutcome:
        outcome = self.evaluate_response(raw_text)
        if outcome.decision != "YES":
            return outcome

        summary = self.launch_daily_tasks()
        if not summary.all_opened:
            return DailyResponseOutcome(
                decision="YES",
                spoken_text=PARTIAL_LAUNCH_ERROR_TEXT,
                keep_listening=False,
                launch_summary=summary,
                error=summary.error,
            )
        return DailyResponseOutcome(
            decision="YES",
            spoken_text=ACCEPTED_TEXT,
            keep_listening=False,
            launch_summary=summary,
        )
