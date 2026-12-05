"""Safe Windows window inspection, state control, foreground switching, and WM_CLOSE.

All window identification and control uses Win32 APIs (EnumWindows,
IsWindowVisible, IsIconic, IsZoomed, IsWindow, GetWindowThreadProcessId,
QueryFullProcessImageNameW, GetPackageFullName, GetApplicationUserModelId,
DwmGetWindowAttribute, ShowWindowAsync, SetForegroundWindow, BringWindowToTop,
AttachThreadInput, and PostMessageW(WM_CLOSE)). Forceful process termination
and keyboard/mouse synthesis are never used.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Callable, Iterable, Literal, Sequence

from app_discovery import CatalogEntry, SHELL_INTERPRETER_NAMES, normalize_alias


WM_CLOSE = 0x0010
SW_MAXIMIZE = 3
SW_MINIMIZE = 6
SW_SHOWMINNOACTIVE = 7
SW_RESTORE = 9

INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
VK_TAB = 0x09
VK_MENU = 0x12
VK_LSHIFT = 0xA0

GW_OWNER = 4
GWL_EXSTYLE = -20
WS_EX_TOOLWINDOW = 0x00000080
DWMWA_CLOAKED = 14
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

WindowAction = Literal["close", "minimize", "maximize", "restore", "switch"]
WindowActionStatus = Literal[
    "closed",
    "minimized",
    "maximized",
    "restored",
    "switched",
    "already_in_state",
    "already_active",
    "not_open",
    "ambiguous",
    "protected",
    "error",
]

GENERIC_HOST_EXE_NAMES: frozenset[str] = frozenset(
    {
        "applicationframehost.exe",
        "update.exe",
        "rundll32.exe",
    }
)

# Critical OS, shell, runtime, and script-interpreter binaries that must never be controlled/closed via voice.
PROTECTED_PROCESS_NAMES: frozenset[str] = frozenset(
    {
        *SHELL_INTERPRETER_NAMES,
        "applicationframehost.exe",
        "conhost.exe",
        "csrss.exe",
        "ctfmon.exe",
        "dwm.exe",
        "explorer.exe",
        "fontdrvhost.exe",
        "lsass.exe",
        "runtimebroker.exe",
        "searchhost.exe",
        "services.exe",
        "shellexperiencehost.exe",
        "sihost.exe",
        "smss.exe",
        "startmenuexperiencehost.exe",
        "svchost.exe",
        "systemsettings.exe",
        "taskmgr.exe",
        "wininit.exe",
        "winlogon.exe",
    }
)

PROTECTED_WINDOW_CLASSES: frozenset[str] = frozenset(
    {
        "Shell_TrayWnd",
        "Shell_SecondaryTrayWnd",
        "Progman",
        "WorkerW",
    }
)

# Companion packaged AUMIDs/families for Windows 11 inbox core aliases.
CORE_COMPANION_AUMIDS: dict[str, tuple[str, ...]] = {
    "notepad": ("microsoft.windowsnotepad_8wekyb3d8bbwe!app",),
    "calculator": ("microsoft.windowscalculator_8wekyb3d8bbwe!app",),
    "file explorer": (),
}


@dataclass(frozen=True)
class WindowInfo:
    """Metadata describing one visible top-level Windows application window."""

    hwnd: int
    pid: int
    title: str
    class_name: str
    exe_path: str
    exe_name: str
    aumid: str = ""
    package_family_name: str = ""
    child_exe_names: tuple[str, ...] = ()
    child_aumids: tuple[str, ...] = ()
    child_package_families: tuple[str, ...] = ()
    is_minimized: bool = False
    is_maximized: bool = False


@dataclass(frozen=True)
class WindowActionResult:
    """Result of inspecting open windows and safely applying one window action."""

    status: WindowActionStatus
    matched_windows: tuple[WindowInfo, ...]
    target_window: WindowInfo | None
    message: str
    error: str | None = None
    action: WindowAction = "close"

    @property
    def closed_window(self) -> WindowInfo | None:
        """Backward-compatible accessor retained from Step 2B."""
        return self.target_window if self.action == "close" else None


# Backward-compatible type alias retained for callers importing CloseResult.
CloseResult = WindowActionResult


def package_family_from_full_name(package_full_name: str) -> str:
    """Extract `<Name>_<PublisherId>` family name from a Windows PackageFullName."""
    parts = (package_full_name or "").strip().split("_")
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[-1]}".lower()
    return ""


def package_family_from_aumid(aumid: str) -> str:
    """Extract lowercase PackageFamilyName from `<FamilyName>!<AppId>`."""
    if "!" in (aumid or ""):
        return aumid.split("!", 1)[0].strip().lower()
    return ""


def _read_process_identity(pid: int) -> tuple[str, str, str]:
    """Return `(exe_path, aumid, package_family_name)` for a process ID cleanly."""
    kernel32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
    if kernel32 is None or pid <= 0:
        return "", "", ""

    open_process = kernel32.OpenProcess
    open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    open_process.restype = wintypes.HANDLE

    close_handle = kernel32.CloseHandle
    close_handle.argtypes = [wintypes.HANDLE]
    close_handle.restype = wintypes.BOOL

    query_exe = kernel32.QueryFullProcessImageNameW
    query_exe.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    query_exe.restype = wintypes.BOOL

    handle = open_process(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return "", "", ""

    exe_path = ""
    aumid = ""
    pkg_family = ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(1024)
        if query_exe(handle, 0, buf, ctypes.byref(size)):
            exe_path = buf.value or ""

        get_aumid = getattr(kernel32, "GetApplicationUserModelId", None)
        if get_aumid is not None:
            get_aumid.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.UINT), wintypes.LPWSTR]
            get_aumid.restype = wintypes.LONG
            asz = wintypes.UINT(260)
            abuf = ctypes.create_unicode_buffer(260)
            if get_aumid(handle, ctypes.byref(asz), abuf) == 0:
                aumid = (abuf.value or "").strip()

        get_pkg = getattr(kernel32, "GetPackageFullName", None)
        if get_pkg is not None:
            get_pkg.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.UINT), wintypes.LPWSTR]
            get_pkg.restype = wintypes.LONG
            psz = wintypes.UINT(260)
            pbuf = ctypes.create_unicode_buffer(260)
            if get_pkg(handle, ctypes.byref(psz), pbuf) == 0:
                pkg_family = package_family_from_full_name(pbuf.value)

        if not pkg_family and aumid:
            pkg_family = package_family_from_aumid(aumid)
    finally:
        close_handle(handle)

    return exe_path, aumid, pkg_family


def _is_window_cloaked(hwnd: int) -> bool:
    dwmapi = getattr(getattr(ctypes, "windll", None), "dwmapi", None)
    if dwmapi is None:
        return False
    dwm_get = getattr(dwmapi, "DwmGetWindowAttribute", None)
    if dwm_get is None:
        return False
    dwm_get.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    dwm_get.restype = ctypes.HRESULT
    cloaked = wintypes.DWORD(0)
    try:
        hr = dwm_get(wintypes.HWND(hwnd), DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
        return hr == 0 and cloaked.value != 0
    except OSError:
        return False


def enumerate_top_level_windows() -> list[WindowInfo]:
    """Enumerate visible, uncloaked, unowned top-level application windows on Windows."""
    user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
    if user32 is None:
        return []

    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    enum_windows = user32.EnumWindows
    enum_windows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
    enum_windows.restype = wintypes.BOOL

    enum_child = user32.EnumChildWindows
    enum_child.argtypes = [wintypes.HWND, WNDENUMPROC, wintypes.LPARAM]
    enum_child.restype = wintypes.BOOL

    is_visible = user32.IsWindowVisible
    is_visible.argtypes = [wintypes.HWND]
    is_visible.restype = wintypes.BOOL

    is_iconic = user32.IsIconic
    is_iconic.argtypes = [wintypes.HWND]
    is_iconic.restype = wintypes.BOOL

    is_zoomed = user32.IsZoomed
    is_zoomed.argtypes = [wintypes.HWND]
    is_zoomed.restype = wintypes.BOOL

    get_owner = user32.GetWindow
    get_owner.argtypes = [wintypes.HWND, wintypes.UINT]
    get_owner.restype = wintypes.HWND

    get_len = user32.GetWindowTextLengthW
    get_len.argtypes = [wintypes.HWND]
    get_len.restype = ctypes.c_int

    get_text = user32.GetWindowTextW
    get_text.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    get_text.restype = ctypes.c_int

    get_class = user32.GetClassNameW
    get_class.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    get_class.restype = ctypes.c_int

    get_long_ptr = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
    get_long_ptr.argtypes = [wintypes.HWND, ctypes.c_int]
    get_long_ptr.restype = ctypes.c_ssize_t

    get_tid_pid = user32.GetWindowThreadProcessId
    get_tid_pid.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    get_tid_pid.restype = wintypes.DWORD

    proc_cache: dict[int, tuple[str, str, str]] = {}

    def cached_identity(proc_id: int) -> tuple[str, str, str]:
        if proc_id not in proc_cache:
            proc_cache[proc_id] = _read_process_identity(proc_id)
        return proc_cache[proc_id]

    windows: list[WindowInfo] = []

    def _on_window(hwnd_val: int, _lparam: int) -> bool:
        hwnd_arg = wintypes.HWND(hwnd_val)
        if not is_visible(hwnd_arg):
            return True
        if get_owner(hwnd_arg, GW_OWNER):
            return True
        ex_style = int(get_long_ptr(hwnd_arg, GWL_EXSTYLE))
        if ex_style & WS_EX_TOOLWINDOW:
            return True

        title_len = get_len(hwnd_arg)
        if title_len <= 0:
            return True
        title_buf = ctypes.create_unicode_buffer(title_len + 1)
        get_text(hwnd_arg, title_buf, title_len + 1)
        title = title_buf.value.strip()
        if not title:
            return True

        cls_buf = ctypes.create_unicode_buffer(256)
        get_class(hwnd_arg, cls_buf, 256)
        cls_name = cls_buf.value.strip()
        if cls_name in PROTECTED_WINDOW_CLASSES:
            return True

        if _is_window_cloaked(hwnd_val):
            return True

        pid = wintypes.DWORD(0)
        get_tid_pid(hwnd_arg, ctypes.byref(pid))
        pid_int = int(pid.value)
        if pid_int <= 0:
            return True

        exe_path, aumid, pkg_family = cached_identity(pid_int)
        exe_name = os.path.basename(exe_path).lower() if exe_path else ""

        child_exes: list[str] = []
        child_aumids: list[str] = []
        child_families: list[str] = []

        if exe_name == "applicationframehost.exe":
            seen_child_pids: set[int] = set()

            def _on_child(chwnd_val: int, _clparam: int) -> bool:
                cpid = wintypes.DWORD(0)
                get_tid_pid(wintypes.HWND(chwnd_val), ctypes.byref(cpid))
                cpid_int = int(cpid.value)
                if cpid_int <= 0 or cpid_int == pid_int or cpid_int in seen_child_pids:
                    return True
                seen_child_pids.add(cpid_int)
                cexe, caumid, cfamily = cached_identity(cpid_int)
                cname = os.path.basename(cexe).lower() if cexe else ""
                if cname and cname not in child_exes:
                    child_exes.append(cname)
                if caumid and caumid.lower() not in child_aumids:
                    child_aumids.append(caumid.lower())
                if cfamily and cfamily.lower() not in child_families:
                    child_families.append(cfamily.lower())
                return True

            enum_child(hwnd_arg, WNDENUMPROC(_on_child), 0)

        windows.append(
            WindowInfo(
                hwnd=int(hwnd_val),
                pid=pid_int,
                title=title,
                class_name=cls_name,
                exe_path=exe_path,
                exe_name=exe_name,
                aumid=aumid.lower(),
                package_family_name=pkg_family.lower(),
                child_exe_names=tuple(child_exes),
                child_aumids=tuple(child_aumids),
                child_package_families=tuple(child_families),
                is_minimized=bool(is_iconic(hwnd_arg)),
                is_maximized=bool(is_zoomed(hwnd_arg)),
            )
        )
        return True

    enum_windows(WNDENUMPROC(_on_window), 0)
    return windows


def post_wm_close(hwnd: int) -> bool:
    """Post graceful WM_CLOSE to a window handle without terminating the process."""
    user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
    if user32 is None:
        return False
    post_msg = user32.PostMessageW
    post_msg.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    post_msg.restype = wintypes.BOOL
    return bool(post_msg(wintypes.HWND(hwnd), WM_CLOSE, 0, 0))


def show_window_async(hwnd: int, cmd: int) -> bool:
    """Request an asynchronous window state change without blocking the worker thread."""
    user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
    if user32 is None:
        return False
    is_win = user32.IsWindow
    is_win.argtypes = [wintypes.HWND]
    is_win.restype = wintypes.BOOL
    hwnd_arg = wintypes.HWND(hwnd)
    if not is_win(hwnd_arg):
        return False

    sw_async = user32.ShowWindowAsync
    sw_async.argtypes = [wintypes.HWND, ctypes.c_int]
    sw_async.restype = wintypes.BOOL
    return bool(sw_async(hwnd_arg, int(cmd)))


def get_foreground_window() -> int:
    """Return the current Win32 foreground HWND (or 0 if unavailable)."""
    user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
    if user32 is None:
        return 0
    get_fg = user32.GetForegroundWindow
    get_fg.argtypes = []
    get_fg.restype = wintypes.HWND
    return int(get_fg() or 0)


def attempt_foreground_activation(
    hwnd: int,
    *,
    is_window_fn: Callable[[int], bool],
    get_foreground_fn: Callable[[], int],
    set_foreground_fn: Callable[[int], bool],
    bring_to_top_fn: Callable[[int], bool],
    get_thread_id_fn: Callable[[int], int],
    current_thread_id_fn: Callable[[], int],
    attach_thread_input_fn: Callable[[int, int, bool], bool],
) -> tuple[bool, str | None]:
    """Activate `hwnd` in the foreground, using bounded AttachThreadInput only on lock."""
    if not is_window_fn(hwnd):
        return False, "Target window handle is no longer valid"

    if get_foreground_fn() == hwnd:
        return True, None

    if set_foreground_fn(hwnd) and get_foreground_fn() == hwnd:
        return True, None

    fg_hwnd = get_foreground_fn()
    fg_tid = get_thread_id_fn(fg_hwnd) if fg_hwnd else 0
    cur_tid = current_thread_id_fn()

    if fg_tid and cur_tid and fg_tid != cur_tid:
        attached = bool(attach_thread_input_fn(cur_tid, fg_tid, True))
        try:
            set_foreground_fn(hwnd)
            bring_to_top_fn(hwnd)
        finally:
            if attached:
                attach_thread_input_fn(cur_tid, fg_tid, False)
    else:
        bring_to_top_fn(hwnd)

    if get_foreground_fn() == hwnd:
        return True, None

    return (
        False,
        "Windows prevented foreground focus transfer (foreground lock or elevated window active)",
    )


def activate_window_foreground(hwnd: int) -> tuple[bool, str | None]:
    """Bring a top-level Win32/UWP frame window to the foreground safely."""
    user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
    kernel32 = getattr(getattr(ctypes, "windll", None), "kernel32", None)
    if user32 is None or kernel32 is None:
        return False, "Win32 user32/kernel32 unavailable"

    is_win = user32.IsWindow
    is_win.argtypes = [wintypes.HWND]
    is_win.restype = wintypes.BOOL

    set_fg = user32.SetForegroundWindow
    set_fg.argtypes = [wintypes.HWND]
    set_fg.restype = wintypes.BOOL

    bring_top = user32.BringWindowToTop
    bring_top.argtypes = [wintypes.HWND]
    bring_top.restype = wintypes.BOOL

    get_tid_pid = user32.GetWindowThreadProcessId
    get_tid_pid.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    get_tid_pid.restype = wintypes.DWORD

    attach = user32.AttachThreadInput
    attach.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    attach.restype = wintypes.BOOL

    cur_tid_fn = kernel32.GetCurrentThreadId
    cur_tid_fn.argtypes = []
    cur_tid_fn.restype = wintypes.DWORD

    return attempt_foreground_activation(
        hwnd,
        is_window_fn=lambda h: bool(is_win(wintypes.HWND(h))),
        get_foreground_fn=get_foreground_window,
        set_foreground_fn=lambda h: bool(set_fg(wintypes.HWND(h))),
        bring_to_top_fn=lambda h: bool(bring_top(wintypes.HWND(h))),
        get_thread_id_fn=lambda h: int(get_tid_pid(wintypes.HWND(h), None)),
        current_thread_id_fn=lambda: int(cur_tid_fn()),
        attach_thread_input_fn=lambda id_attach, id_to, f_attach: bool(
            attach(wintypes.DWORD(id_attach), wintypes.DWORD(id_to), wintypes.BOOL(f_attach))
        ),
    )


def is_protected_window(win: WindowInfo, current_pid: int) -> bool:
    """Return True if controlling this window could affect Tet itself or critical OS shells."""
    if win.pid == current_pid:
        return True
    if win.class_name in PROTECTED_WINDOW_CLASSES:
        return True

    low_exe = win.exe_name.lower()
    if low_exe == "applicationframehost.exe":
        if not (win.child_aumids or win.child_package_families or win.child_exe_names):
            return True
        for child_exe in win.child_exe_names:
            if child_exe.lower() in PROTECTED_PROCESS_NAMES:
                return True
        return False

    if low_exe in PROTECTED_PROCESS_NAMES:
        return True

    return False


def _is_entry_protected_for_window_action(entry: CatalogEntry) -> bool:
    """Prevent controlling OS shell utilities, interpreters, or protected targets."""
    if entry.executable_path is not None:
        if entry.executable_path.name.lower() in PROTECTED_PROCESS_NAMES:
            return True
    norm = normalize_alias(entry.display_name)
    if norm in {"file explorer", "task manager", "control panel", "settings", "windows settings"}:
        return True
    if entry.aumid and entry.aumid.lower().startswith("microsoft.windows.explorer"):
        return True
    return False


# Backward-compatible helper name retained for internal imports.
_is_entry_protected_for_close = _is_entry_protected_for_window_action


def _entry_identity_signals(
    entry: CatalogEntry,
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Extract `(expected_aumids, expected_families, expected_exe_paths, expected_exe_names)`."""
    aumids: set[str] = set()
    families: set[str] = set()
    exe_paths: set[str] = set()
    exe_names: set[str] = set()

    if entry.aumid:
        low_aumid = entry.aumid.strip().lower()
        aumids.add(low_aumid)
        fam = package_family_from_aumid(low_aumid)
        if fam:
            families.add(fam)
        if low_aumid.startswith("com.squirrel."):
            parts = low_aumid.split(".")
            if len(parts) >= 3 and parts[-1]:
                exe_names.add(f"{parts[-1]}.exe")

    norm_name = normalize_alias(entry.display_name)
    for companion in CORE_COMPANION_AUMIDS.get(norm_name, ()):
        aumids.add(companion)
        fam = package_family_from_aumid(companion)
        if fam:
            families.add(fam)

    if entry.executable_path is not None:
        raw_exe = str(entry.executable_path)
        exe_paths.add(raw_exe.replace("/", "\\").lower())
        try:
            exe_paths.add(str(entry.executable_path.resolve()).replace("/", "\\").lower())
        except OSError:
            pass

        exe_lower = entry.executable_path.name.lower()
        if exe_lower == "update.exe":
            for idx, arg in enumerate(entry.launch_args):
                if arg == "--processStart" and idx + 1 < len(entry.launch_args):
                    exe_names.add(entry.launch_args[idx + 1].lower())
        elif exe_lower not in GENERIC_HOST_EXE_NAMES:
            exe_names.add(exe_lower)

    return aumids, families, exe_paths, exe_names


def _window_matches_entry(win: WindowInfo, entry: CatalogEntry) -> bool:
    """Determine cleanly whether a visible window belongs to `entry`."""
    aumids, families, exe_paths, exe_names = _entry_identity_signals(entry)

    # 1. Exact packaged AUMID or PackageFamilyName match (Store apps & ApplicationFrameHost).
    if win.aumid and win.aumid.lower() in aumids:
        return True
    if win.package_family_name and win.package_family_name.lower() in families:
        return True
    if any(ca in aumids for ca in win.child_aumids):
        return True
    if any(cf in families for cf in win.child_package_families):
        return True

    # ApplicationFrameHost must match ONLY via packaged child identity above, never exe name.
    if win.exe_name.lower() == "applicationframehost.exe":
        return False

    # 2. Exact resolved executable path match.
    win_exe_norm = win.exe_path.replace("/", "\\").lower() if win.exe_path else ""
    if win_exe_norm and win_exe_norm in exe_paths:
        return True

    # 3. Exact binary filename match (only for non-host, non-protected executables).
    if win.exe_name and win.exe_name.lower() in exe_names:
        return True

    return False


def format_window_label(win: WindowInfo) -> str:
    """Create a readable label identifying a window candidate for the user."""
    source = win.exe_name or win.class_name or f"pid:{win.pid}"
    return f"{win.title} ({source})"


class WindowController:
    """Safe Win32/UWP window manager backed by injectable Win32 APIs."""

    def __init__(
        self,
        *,
        window_enumerator: Callable[[], Iterable[WindowInfo]] | None = None,
        post_close_fn: Callable[[int], bool] | None = None,
        show_window_fn: Callable[[int, int], bool] | None = None,
        focus_window_fn: Callable[[int], tuple[bool, str | None]] | None = None,
        foreground_window_fn: Callable[[], int] | None = None,
        current_pid_fn: Callable[[], int] | None = None,
    ):
        self._enumerate_windows = window_enumerator or enumerate_top_level_windows
        self._post_close = post_close_fn or post_wm_close
        self._show_window = show_window_fn or show_window_async
        self._focus_window = focus_window_fn or activate_window_foreground
        self._get_foreground_window = foreground_window_fn or get_foreground_window
        self._current_pid_fn = current_pid_fn or os.getpid

    def perform_action_for_entries(
        self,
        entries: Sequence[CatalogEntry],
        *,
        action: WindowAction,
        query_label: str,
    ) -> WindowActionResult:
        """Inspect matching open windows safely and apply `action` when unambiguous."""
        if not entries:
            return WindowActionResult(
                status="not_open",
                matched_windows=(),
                target_window=None,
                message=f"No application target found for '{query_label}'.",
                action=action,
            )

        display_label = entries[0].display_name
        if any(_is_entry_protected_for_window_action(e) for e in entries):
            verb_word = "Closing" if action == "close" else "Controlling"
            return WindowActionResult(
                status="protected",
                matched_windows=(),
                target_window=None,
                message=f"{verb_word} '{display_label}' is restricted for system safety.",
                error="Protected application or system process",
                action=action,
            )

        current_pid = self._current_pid_fn()
        try:
            all_windows = list(self._enumerate_windows())
        except OSError as exc:
            return WindowActionResult(
                status="error",
                matched_windows=(),
                target_window=None,
                message=f"Unable to inspect open windows: {exc}",
                error=str(exc),
                action=action,
            )

        matched: list[WindowInfo] = []
        seen_hwnds: set[int] = set()
        protected_hit = False

        for win in all_windows:
            if win.hwnd in seen_hwnds:
                continue
            if any(_window_matches_entry(win, entry) for entry in entries):
                if is_protected_window(win, current_pid):
                    protected_hit = True
                    continue
                seen_hwnds.add(win.hwnd)
                matched.append(win)

        if protected_hit and not matched:
            return WindowActionResult(
                status="protected",
                matched_windows=(),
                target_window=None,
                message=f"Refused to {action} protected system or Tet window for '{display_label}'.",
                error="Protected window",
                action=action,
            )

        if not matched:
            return WindowActionResult(
                status="not_open",
                matched_windows=(),
                target_window=None,
                message=f"{display_label} is not currently open.",
                action=action,
            )

        if len(matched) > 1:
            labels = "; ".join(format_window_label(w) for w in matched)
            return WindowActionResult(
                status="ambiguous",
                matched_windows=tuple(matched),
                target_window=None,
                message=(
                    f"Multiple open windows match '{display_label}': {labels}. "
                    f"Please specify which window you want to {action}."
                ),
                error="Multiple matching windows",
                action=action,
            )

        target_win = matched[0]
        if action == "close":
            return self._execute_close_window(target_win, display_label)
        if action == "minimize":
            return self._execute_minimize_window(target_win, display_label)
        if action == "maximize":
            return self._execute_maximize_window(target_win, display_label)
        if action == "restore":
            return self._execute_restore_window(target_win, display_label)
        if action == "switch":
            return self._execute_switch_window(target_win, display_label)

        return WindowActionResult(
            status="error",
            matched_windows=(target_win,),
            target_window=None,
            message=f"Unsupported window action: {action}",
            error="Unsupported window action",
            action=action,
        )

    def close_for_entries(
        self,
        entries: Sequence[CatalogEntry],
        *,
        query_label: str,
    ) -> WindowActionResult:
        """Backward-compatible wrapper performing graceful WM_CLOSE."""
        return self.perform_action_for_entries(entries, action="close", query_label=query_label)

    def _execute_close_window(self, win: WindowInfo, display_label: str) -> WindowActionResult:
        try:
            ok = self._post_close(win.hwnd)
        except OSError as exc:
            return WindowActionResult(
                status="error",
                matched_windows=(win,),
                target_window=None,
                message=f"Failed to send close request to {display_label}: {exc}",
                error=str(exc),
                action="close",
            )

        if not ok:
            return WindowActionResult(
                status="error",
                matched_windows=(win,),
                target_window=None,
                message=f"Windows could not close {display_label} ({win.title}).",
                error="WM_CLOSE rejected or window handle invalid",
                action="close",
            )

        return WindowActionResult(
            status="closed",
            matched_windows=(win,),
            target_window=win,
            message=f"Closing {display_label} ({win.title}).",
            action="close",
        )

    def _execute_minimize_window(self, win: WindowInfo, display_label: str) -> WindowActionResult:
        if win.is_minimized:
            return WindowActionResult(
                status="already_in_state",
                matched_windows=(win,),
                target_window=win,
                message=f"{display_label} ({win.title}) is already minimized.",
                action="minimize",
            )

        try:
            fg_hwnd = self._get_foreground_window()
        except OSError:
            fg_hwnd = 0
        # Use SW_MINIMIZE when active so desktop focus passes cleanly; avoid focus disruption when already background.
        cmd = SW_MINIMIZE if fg_hwnd == win.hwnd else SW_SHOWMINNOACTIVE
        return self._apply_show_command(
            win,
            cmd,
            action="minimize",
            success_status="minimized",
            success_verb="Minimized",
            display_label=display_label,
        )

    def _execute_maximize_window(self, win: WindowInfo, display_label: str) -> WindowActionResult:
        if win.is_maximized and not win.is_minimized:
            return WindowActionResult(
                status="already_in_state",
                matched_windows=(win,),
                target_window=win,
                message=f"{display_label} ({win.title}) is already maximized.",
                action="maximize",
            )

        return self._apply_show_command(
            win,
            SW_MAXIMIZE,
            action="maximize",
            success_status="maximized",
            success_verb="Maximized",
            display_label=display_label,
        )

    def _execute_restore_window(self, win: WindowInfo, display_label: str) -> WindowActionResult:
        if not win.is_minimized and not win.is_maximized:
            return WindowActionResult(
                status="already_in_state",
                matched_windows=(win,),
                target_window=win,
                message=f"{display_label} ({win.title}) is already in its restored state.",
                action="restore",
            )

        return self._apply_show_command(
            win,
            SW_RESTORE,
            action="restore",
            success_status="restored",
            success_verb="Restored",
            display_label=display_label,
        )

    def _execute_switch_window(self, win: WindowInfo, display_label: str) -> WindowActionResult:
        # Restore minimized window before foreground activation; never un-maximize an already-maximized window.
        if win.is_minimized:
            restore_res = self._apply_show_command(
                win,
                SW_RESTORE,
                action="switch",
                success_status="switched",
                success_verb="Restored",
                display_label=display_label,
            )
            if restore_res.status == "error":
                return restore_res
        else:
            try:
                if self._get_foreground_window() == win.hwnd:
                    return WindowActionResult(
                        status="already_active",
                        matched_windows=(win,),
                        target_window=win,
                        message=f"{display_label} ({win.title}) is already the active window.",
                        action="switch",
                    )
            except OSError:
                pass

        try:
            focus_result = self._focus_window(win.hwnd)
        except OSError as exc:
            return WindowActionResult(
                status="error",
                matched_windows=(win,),
                target_window=None,
                message=f"Could not switch to {display_label}: {exc}",
                error=str(exc),
                action="switch",
            )

        if isinstance(focus_result, tuple):
            ok, err_detail = focus_result
        else:
            ok, err_detail = bool(focus_result), None

        if not ok:
            reason = err_detail or "Foreground activation prevented by Windows"
            return WindowActionResult(
                status="error",
                matched_windows=(win,),
                target_window=None,
                message=f"Could not switch to {display_label} ({win.title}): {reason}.",
                error=reason,
                action="switch",
            )

        return WindowActionResult(
            status="switched",
            matched_windows=(win,),
            target_window=win,
            message=f"Switched to {display_label} ({win.title}).",
            action="switch",
        )

    def _apply_show_command(
        self,
        win: WindowInfo,
        cmd: int,
        *,
        action: WindowAction,
        success_status: WindowActionStatus,
        success_verb: str,
        display_label: str,
    ) -> WindowActionResult:
        try:
            ok = self._show_window(win.hwnd, cmd)
        except OSError as exc:
            return WindowActionResult(
                status="error",
                matched_windows=(win,),
                target_window=None,
                message=f"Failed to {action} {display_label}: {exc}",
                error=str(exc),
                action=action,
            )

        if not ok:
            return WindowActionResult(
                status="error",
                matched_windows=(win,),
                target_window=None,
                message=f"Windows could not {action} {display_label} ({win.title}).",
                error=f"ShowWindowAsync({cmd}) rejected or window handle invalid",
                action=action,
            )

        return WindowActionResult(
            status=success_status,
            matched_windows=(win,),
            target_window=win,
            message=f"{success_verb} {display_label} ({win.title}).",
            action=action,
        )


class _SWITCH_KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _SWITCH_MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _SWITCH_HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _SWITCH_INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", _SWITCH_KEYBDINPUT),
        ("mi", _SWITCH_MOUSEINPUT),
        ("hi", _SWITCH_HARDWAREINPUT),
    ]


class _SWITCH_INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _SWITCH_INPUT_UNION),
    ]


def build_window_switch_key_events(
    direction: Literal["next", "previous"],
) -> tuple[tuple[int, bool], ...]:
    """Return `(vk, is_key_up)` sequence for Alt+Tab ('next') or Alt+Shift+Tab ('previous')."""
    if direction == "next":
        return (
            (VK_MENU, False),
            (VK_TAB, False),
            (VK_TAB, True),
            (VK_MENU, True),
        )
    if direction == "previous":
        return (
            (VK_MENU, False),
            (VK_LSHIFT, False),
            (VK_TAB, False),
            (VK_TAB, True),
            (VK_LSHIFT, True),
            (VK_MENU, True),
        )
    raise ValueError(f"Unsupported global window switch direction: {direction!r}")


def _win32_send_key_events(events: Sequence[tuple[int, bool]]) -> bool:
    user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
    if user32 is None or not events:
        return False

    items = [
        _SWITCH_INPUT(
            type=INPUT_KEYBOARD,
            union=_SWITCH_INPUT_UNION(
                ki=_SWITCH_KEYBDINPUT(
                    wVk=vk,
                    wScan=0,
                    dwFlags=KEYEVENTF_KEYUP if is_up else 0,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        for vk, is_up in events
    ]
    array_type = _SWITCH_INPUT * len(items)
    buf = array_type(*items)

    send_input = user32.SendInput
    send_input.argtypes = [wintypes.UINT, ctypes.POINTER(_SWITCH_INPUT), ctypes.c_int]
    send_input.restype = wintypes.UINT
    sent = int(send_input(len(items), buf, ctypes.sizeof(_SWITCH_INPUT)))
    return sent == len(items)


def send_global_window_switch_hotkey(
    direction: Literal["next", "previous"],
    *,
    send_events_fn: Callable[[Sequence[tuple[int, bool]]], bool] | None = None,
) -> bool:
    """Safely send Alt+Tab or Alt+Shift+Tab, always releasing modifiers on error."""
    events = build_window_switch_key_events(direction)
    sender = send_events_fn or _win32_send_key_events
    release_events = tuple((vk, True) for vk, is_up in reversed(events) if not is_up)
    sent_ok = False
    try:
        sent_ok = bool(sender(events))
        return sent_ok
    finally:
        if not sent_ok:
            try:
                sender(release_events)
            except OSError:
                pass
