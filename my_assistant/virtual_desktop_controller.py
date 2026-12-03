"""Safe Windows 11 Virtual Desktop inspection and control.

Uses read-only Windows Explorer registry state
(`HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\VirtualDesktops`)
to enumerate virtual desktops in exact order and identify the active desktop,
paired with atomic Win32 `SendInput` global shell hotkeys (`Win+Tab`,
`Ctrl+Win+Left`, `Ctrl+Win+Right`).
"""

from dataclasses import dataclass
import ctypes
from ctypes import wintypes
import re
import time
from typing import Callable, Literal
import uuid

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows fallback for static checks
    winreg = None  # type: ignore[assignment]


VirtualDesktopAction = Literal["task_view", "switch_to", "next", "previous"]
VirtualDesktopStatus = Literal[
    "task_view_opened",
    "switched",
    "already_active",
    "not_found",
    "invalid_number",
    "boundary",
    "error",
]
VirtualDesktopHotkey = Literal["task_view", "next", "previous"]

VIRTUAL_DESKTOPS_REG_PATH = (
    r"Software\Microsoft\Windows\CurrentVersion\Explorer\VirtualDesktops"
)

_SHELL_METACHAR_PATTERN = re.compile(r"[&|;$`<>{}()\\/=\[\]*~]")
_BENIGN_PUNCT_PATTERN = re.compile(r"[.,!?:;'\"\-]+")
_LEADING_FILLERS = ("tet ", "please ", "can you ", "could you ", "would you ")
_TRAILING_FILLERS = (" please", " now")

_WORD_NUMBERS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
}

# Win32 SendInput constants
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002

VK_TAB = 0x09
VK_LEFT = 0x25
VK_RIGHT = 0x27
VK_LWIN = 0x5B
VK_LCONTROL = 0xA2


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", _KEYBDINPUT),
        ("mi", _MOUSEINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


@dataclass(frozen=True)
class VirtualDesktopCommand:
    """Parsed virtual desktop voice command."""

    action: VirtualDesktopAction
    target_number: int | None = None
    normalized_text: str = ""
    invalid_number: bool = False


@dataclass(frozen=True)
class VirtualDesktopState:
    """Snapshot of Windows 11 virtual desktops from Explorer registry state."""

    desktop_ids: tuple[uuid.UUID, ...]
    current_desktop_id: uuid.UUID | None
    current_index: int | None  # 1-based index into desktop_ids, or None if unknown

    @property
    def count(self) -> int:
        return len(self.desktop_ids)


@dataclass(frozen=True)
class VirtualDesktopResult:
    """Outcome of a virtual desktop control action."""

    status: VirtualDesktopStatus
    action: VirtualDesktopAction
    message: str
    target_number: int | None = None
    current_index: int | None = None
    desktop_count: int | None = None
    error: str | None = None


def _normalize_desktop_text(raw_text: str) -> str:
    if not raw_text or not raw_text.strip():
        return ""
    stripped = raw_text.strip()
    if _SHELL_METACHAR_PATTERN.search(stripped):
        return ""
    cleaned = _BENIGN_PUNCT_PATTERN.sub(" ", stripped.lower())
    normalized = " ".join(cleaned.split())
    if not normalized:
        return ""

    changed = True
    while changed:
        changed = False
        for prefix in _LEADING_FILLERS:
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix):].strip()
                changed = True
        for suffix in _TRAILING_FILLERS:
            if normalized.endswith(suffix):
                normalized = normalized[: -len(suffix)].strip()
                changed = True
    return normalized


def _parse_desktop_number_token(token_text: str) -> tuple[int | None, bool]:
    """Parse desktop number token into `(number, is_invalid_number)`."""
    cleaned = token_text.strip().lower()
    if not cleaned:
        return None, True

    if re.fullmatch(r"\d+", cleaned):
        value = int(cleaned)
        if value >= 1:
            return value, False
        return None, True

    if cleaned in _WORD_NUMBERS:
        return _WORD_NUMBERS[cleaned], False

    return None, True


def parse_virtual_desktop_command(raw_text: str) -> VirtualDesktopCommand | None:
    """Parse virtual desktop commands without matching app/window switching."""
    normalized = _normalize_desktop_text(raw_text)
    if not normalized:
        return None

    if normalized in {
        "show desktops",
        "show virtual desktops",
        "show task view",
        "open task view",
        "task view",
    }:
        return VirtualDesktopCommand(action="task_view", normalized_text=normalized)

    if normalized in {
        "next desktop",
        "next virtual desktop",
        "switch to next desktop",
        "switch to the next desktop",
        "go to next desktop",
        "go to the next desktop",
    }:
        return VirtualDesktopCommand(action="next", normalized_text=normalized)

    if normalized in {
        "previous desktop",
        "previous virtual desktop",
        "prev desktop",
        "switch to previous desktop",
        "switch to the previous desktop",
        "go to previous desktop",
        "go to the previous desktop",
    }:
        return VirtualDesktopCommand(action="previous", normalized_text=normalized)

    for prefix in (
        "switch to virtual desktop ",
        "switch to desktop ",
        "go to virtual desktop ",
        "go to desktop ",
    ):
        if normalized.startswith(prefix):
            rest = normalized[len(prefix):].strip()
            number, invalid = _parse_desktop_number_token(rest)
            return VirtualDesktopCommand(
                action="switch_to",
                target_number=number,
                normalized_text=normalized,
                invalid_number=invalid,
            )

    return None


def _decode_guid_array(raw_bytes: bytes) -> tuple[uuid.UUID, ...]:
    if not raw_bytes or len(raw_bytes) % 16 != 0:
        return ()
    return tuple(
        uuid.UUID(bytes_le=raw_bytes[idx : idx + 16])
        for idx in range(0, len(raw_bytes), 16)
    )


def _decode_single_guid(raw_bytes: bytes) -> uuid.UUID | None:
    if not raw_bytes or len(raw_bytes) != 16:
        return None
    return uuid.UUID(bytes_le=raw_bytes)


def read_virtual_desktop_state() -> VirtualDesktopState:
    """Read current ordered virtual desktop IDs and active desktop from Windows registry."""
    if winreg is None:
        raise OSError("winreg is only available on Windows")

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, VIRTUAL_DESKTOPS_REG_PATH) as key:
        raw_ids, _ = winreg.QueryValueEx(key, "VirtualDesktopIDs")
        desktop_ids = _decode_guid_array(bytes(raw_ids))
        current_id: uuid.UUID | None = None
        try:
            raw_cur, _ = winreg.QueryValueEx(key, "CurrentVirtualDesktop")
            current_id = _decode_single_guid(bytes(raw_cur))
        except FileNotFoundError:
            current_id = None

    current_index: int | None = None
    if current_id is not None and current_id in desktop_ids:
        current_index = desktop_ids.index(current_id) + 1
    elif len(desktop_ids) == 1:
        current_index = 1

    return VirtualDesktopState(
        desktop_ids=desktop_ids,
        current_desktop_id=current_id,
        current_index=current_index,
    )


def _make_key_input(vk: int, *, key_up: bool = False, extended: bool = False) -> _INPUT:
    flags = 0
    if extended:
        flags |= KEYEVENTF_EXTENDEDKEY
    if key_up:
        flags |= KEYEVENTF_KEYUP
    return _INPUT(
        type=INPUT_KEYBOARD,
        union=_INPUT_UNION(
            ki=_KEYBDINPUT(
                wVk=vk,
                wScan=0,
                dwFlags=flags,
                time=0,
                dwExtraInfo=0,
            )
        ),
    )


def send_virtual_desktop_hotkey(hotkey: VirtualDesktopHotkey) -> bool:
    """Send an atomic system shell hotkey via Win32 SendInput."""
    user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
    if user32 is None:
        return False

    if hotkey == "task_view":
        events = [
            _make_key_input(VK_LWIN, extended=True),
            _make_key_input(VK_TAB),
            _make_key_input(VK_TAB, key_up=True),
            _make_key_input(VK_LWIN, key_up=True, extended=True),
        ]
    elif hotkey == "next":
        events = [
            _make_key_input(VK_LCONTROL),
            _make_key_input(VK_LWIN, extended=True),
            _make_key_input(VK_RIGHT, extended=True),
            _make_key_input(VK_RIGHT, key_up=True, extended=True),
            _make_key_input(VK_LWIN, key_up=True, extended=True),
            _make_key_input(VK_LCONTROL, key_up=True),
        ]
    elif hotkey == "previous":
        events = [
            _make_key_input(VK_LCONTROL),
            _make_key_input(VK_LWIN, extended=True),
            _make_key_input(VK_LEFT, extended=True),
            _make_key_input(VK_LEFT, key_up=True, extended=True),
            _make_key_input(VK_LWIN, key_up=True, extended=True),
            _make_key_input(VK_LCONTROL, key_up=True),
        ]
    else:
        return False

    array_type = _INPUT * len(events)
    buf = array_type(*events)

    send_input = user32.SendInput
    send_input.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
    send_input.restype = wintypes.UINT

    sent = int(send_input(len(events), buf, ctypes.sizeof(_INPUT)))
    return sent == len(events)


class VirtualDesktopController:
    """Safe Windows 11 Virtual Desktop controller backed by injectable OS hooks."""

    def __init__(
        self,
        *,
        state_reader: Callable[[], VirtualDesktopState] | None = None,
        hotkey_sender: Callable[[VirtualDesktopHotkey], bool] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        step_delay_s: float = 0.05,
        verify_timeout_s: float = 0.35,
    ):
        self._read_state = state_reader or read_virtual_desktop_state
        self._send_hotkey = hotkey_sender or send_virtual_desktop_hotkey
        self._sleep = sleep_fn or time.sleep
        self._step_delay_s = step_delay_s
        self._verify_timeout_s = verify_timeout_s

    def execute_command(self, cmd: VirtualDesktopCommand) -> VirtualDesktopResult:
        """Execute a parsed VirtualDesktopCommand safely without creating/deleting desktops."""
        if cmd.action == "task_view":
            return self.show_task_view()
        if cmd.action == "next":
            return self.next_desktop()
        if cmd.action == "previous":
            return self.previous_desktop()
        if cmd.action == "switch_to":
            if cmd.invalid_number or cmd.target_number is None or cmd.target_number < 1:
                return VirtualDesktopResult(
                    status="invalid_number",
                    action="switch_to",
                    target_number=cmd.target_number,
                    message="Desktop numbers must be 1 or higher.",
                    error="Invalid virtual desktop number",
                )
            return self.switch_to_desktop(cmd.target_number)

        return VirtualDesktopResult(
            status="error",
            action=cmd.action,
            message=f"Unsupported virtual desktop action: {cmd.action}",
            error="Unsupported virtual desktop action",
        )

    def show_task_view(self) -> VirtualDesktopResult:
        try:
            ok = self._send_hotkey("task_view")
        except OSError as exc:
            return VirtualDesktopResult(
                status="error",
                action="task_view",
                message=f"Failed to open Task View: {exc}",
                error=str(exc),
            )
        if not ok:
            return VirtualDesktopResult(
                status="error",
                action="task_view",
                message="Windows blocked opening Task View.",
                error="SendInput failed for Task View",
            )
        return VirtualDesktopResult(
            status="task_view_opened",
            action="task_view",
            message="Opened Windows Task View.",
        )

    def _safe_read_state(self, action: VirtualDesktopAction) -> tuple[VirtualDesktopState | None, VirtualDesktopResult | None]:
        try:
            state = self._read_state()
        except OSError as exc:
            return None, VirtualDesktopResult(
                status="error",
                action=action,
                message=f"Unable to read Windows virtual desktop state: {exc}",
                error=str(exc),
            )
        if state.count == 0 or state.current_index is None:
            return None, VirtualDesktopResult(
                status="error",
                action=action,
                desktop_count=state.count,
                current_index=state.current_index,
                message="Unable to determine the current virtual desktop position.",
                error="Virtual desktop position unavailable",
            )
        return state, None

    def _verify_active_index(self, expected_index: int) -> int | None:
        deadline = time.monotonic() + max(0.0, self._verify_timeout_s)
        latest: int | None = None
        while True:
            try:
                latest = self._read_state().current_index
            except OSError:
                return latest
            if latest == expected_index:
                return latest
            if time.monotonic() >= deadline:
                return latest
            self._sleep(0.05)

    def next_desktop(self) -> VirtualDesktopResult:
        state, err = self._safe_read_state("next")
        if err is not None:
            return err
        assert state is not None and state.current_index is not None

        if state.count <= 1 or state.current_index >= state.count:
            return VirtualDesktopResult(
                status="boundary",
                action="next",
                current_index=state.current_index,
                desktop_count=state.count,
                message=(
                    f"Already on the last virtual desktop ({state.current_index} of {state.count})."
                ),
            )

        target = state.current_index + 1
        return self._step_to_desktop(
            action="next",
            current_index=state.current_index,
            target_index=target,
            desktop_count=state.count,
        )

    def previous_desktop(self) -> VirtualDesktopResult:
        state, err = self._safe_read_state("previous")
        if err is not None:
            return err
        assert state is not None and state.current_index is not None

        if state.count <= 1 or state.current_index <= 1:
            return VirtualDesktopResult(
                status="boundary",
                action="previous",
                current_index=state.current_index,
                desktop_count=state.count,
                message=(
                    f"Already on the first virtual desktop ({state.current_index} of {state.count})."
                ),
            )

        target = state.current_index - 1
        return self._step_to_desktop(
            action="previous",
            current_index=state.current_index,
            target_index=target,
            desktop_count=state.count,
        )

    def switch_to_desktop(self, target_number: int) -> VirtualDesktopResult:
        if target_number < 1:
            return VirtualDesktopResult(
                status="invalid_number",
                action="switch_to",
                target_number=target_number,
                message="Desktop numbers must be 1 or higher.",
                error="Invalid virtual desktop number",
            )

        state, err = self._safe_read_state("switch_to")
        if err is not None:
            return err
        assert state is not None and state.current_index is not None

        if target_number > state.count:
            plural = "desktop is" if state.count == 1 else "desktops are"
            return VirtualDesktopResult(
                status="not_found",
                action="switch_to",
                target_number=target_number,
                current_index=state.current_index,
                desktop_count=state.count,
                message=(
                    f"Virtual desktop {target_number} does not exist. "
                    f"Only {state.count} virtual {plural} available."
                ),
                error="Virtual desktop not found",
            )

        if target_number == state.current_index:
            return VirtualDesktopResult(
                status="already_active",
                action="switch_to",
                target_number=target_number,
                current_index=state.current_index,
                desktop_count=state.count,
                message=f"Already on virtual desktop {target_number}.",
            )

        return self._step_to_desktop(
            action="switch_to",
            current_index=state.current_index,
            target_index=target_number,
            desktop_count=state.count,
        )

    def _step_to_desktop(
        self,
        *,
        action: VirtualDesktopAction,
        current_index: int,
        target_index: int,
        desktop_count: int,
    ) -> VirtualDesktopResult:
        delta = target_index - current_index
        hotkey: VirtualDesktopHotkey = "next" if delta > 0 else "previous"
        steps = abs(delta)

        for idx in range(steps):
            try:
                ok = self._send_hotkey(hotkey)
            except OSError as exc:
                return VirtualDesktopResult(
                    status="error",
                    action=action,
                    target_number=target_index,
                    current_index=current_index,
                    desktop_count=desktop_count,
                    message=f"Failed to switch virtual desktop: {exc}",
                    error=str(exc),
                )
            if not ok:
                return VirtualDesktopResult(
                    status="error",
                    action=action,
                    target_number=target_index,
                    current_index=current_index,
                    desktop_count=desktop_count,
                    message="Windows blocked switching virtual desktops.",
                    error=f"SendInput failed for {hotkey}",
                )
            if idx + 1 < steps and self._step_delay_s > 0:
                self._sleep(self._step_delay_s)

        observed = self._verify_active_index(target_index)
        if observed is not None and observed != target_index:
            return VirtualDesktopResult(
                status="error",
                action=action,
                target_number=target_index,
                current_index=observed,
                desktop_count=desktop_count,
                message=(
                    f"Attempted to switch to virtual desktop {target_index}, "
                    f"but Windows reports desktop {observed} is active."
                ),
                error="Virtual desktop switch verification mismatch",
            )

        return VirtualDesktopResult(
            status="switched",
            action=action,
            target_number=target_index,
            current_index=target_index,
            desktop_count=desktop_count,
            message=f"Switched to virtual desktop {target_index}.",
        )
