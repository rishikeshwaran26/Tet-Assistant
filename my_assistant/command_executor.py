from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Callable, Iterable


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


@dataclass(frozen=True)
class AppTarget:
    """Static allowlisted desktop application entry."""

    name: str
    display_name: str
    phrases: tuple[str, ...]
    executable_candidates: tuple[Path, ...]
    which_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class CommandResult:
    """Outcome of normalizing, matching, and optionally executing a command."""

    matched: bool
    executed: bool
    command_name: str | None
    normalized_text: str
    message: str
    error: str | None = None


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


class CommandExecutor:
    """Safe allowlisted command matcher and launcher using subprocess.Popen(shell=False)."""

    def __init__(
        self,
        targets: Iterable[AppTarget] | None = None,
        popen_fn: Callable[..., object] | None = None,
        which_fn: Callable[[str], str | None] | None = None,
    ):
        target_tuple = tuple(targets) if targets is not None else build_default_targets()
        self.targets = target_tuple
        self._phrase_map: dict[str, AppTarget] = {}
        for target in target_tuple:
            for phrase in target.phrases:
                self._phrase_map[phrase] = target

        self._popen = popen_fn or subprocess.Popen
        self._which = which_fn or shutil.which

    def match(self, normalized_text: str) -> AppTarget | None:
        """Return the allowlisted AppTarget for an exact normalized command, or None."""
        if not normalized_text:
            return None
        return self._phrase_map.get(normalized_text)

    def resolve_executable(self, target: AppTarget) -> Path | None:
        """Resolve an existing executable path strictly from allowlisted candidates."""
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

    def execute(self, raw_text: str) -> CommandResult:
        """Normalize, allowlist-match, and launch the requested application safely."""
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
            )

        return CommandResult(
            matched=True,
            executed=True,
            command_name=target.name,
            normalized_text=normalized,
            message=f"Opened {target.display_name}.",
        )
