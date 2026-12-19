"""Windows universal application discovery and safe catalog builder.

This module discovers installed desktop, Store/MSIX, Registry App Paths,
and curated system applications using read-only Windows APIs without requiring
administrator privileges and without executing applications during discovery.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Iterable, Literal
import uuid

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows fallback for import safety
    winreg = None  # type: ignore[assignment]

import ctypes
from ctypes import wintypes


LaunchMethod = Literal["executable", "aumid"]

# Source identifiers ordered by default resolution precedence (lower = higher priority).
SOURCE_CORE_BUILTIN = "core_builtin"
SOURCE_SYSTEM_CURATED = "system_curated"
SOURCE_APPS_FOLDER = "apps_folder"
SOURCE_START_MENU_USER = "start_menu_user"
SOURCE_START_MENU_COMMON = "start_menu_common"
SOURCE_APP_PATHS_HKCU = "app_paths_hkcu"
SOURCE_APP_PATHS_HKLM = "app_paths_hklm"

SOURCE_PRIORITIES: dict[str, int] = {
    SOURCE_CORE_BUILTIN: 100,
    SOURCE_SYSTEM_CURATED: 90,
    SOURCE_APPS_FOLDER: 80,
    SOURCE_START_MENU_USER: 70,
    SOURCE_START_MENU_COMMON: 60,
    SOURCE_APP_PATHS_HKCU: 50,
    SOURCE_APP_PATHS_HKLM: 40,
}

# Shell / script interpreters blocked from generic discovery and registry scanning.
SHELL_INTERPRETER_NAMES: frozenset[str] = frozenset(
    {
        "cmd.exe",
        "powershell.exe",
        "pwsh.exe",
        "wscript.exe",
        "cscript.exe",
        "mshta.exe",
        "rundll32.exe",
        "regsvr32.exe",
        "msiexec.exe",
        "bash.exe",
        "wsl.exe",
        "python.exe",
        "pythonw.exe",
        "py.exe",
        "pyw.exe",
    }
)

# Standalone updater/uninstaller/installer executable filenames blocked from discovery.
UNSAFE_EXE_NAMES: frozenset[str] = frozenset(
    {
        "uninstall.exe",
        "uninst.exe",
        "unins000.exe",
        "setup.exe",
        "installer.exe",
        "updater.exe",
        "squirrel.exe",
        "officeclicktorun.exe",
        "crashreporter.exe",
    }
)

# Substrings inside executable filenames/stems indicating internal helpers/uninstallers.
BLOCKED_EXE_SUBSTRINGS: tuple[str, ...] = (
    "uninstall",
    "uninst",
    "redist",
    "crashreport",
    "ssh-askpass",
    "ssh-proxy",
    "make-data-folder",
    "autostarter",
    "native-host",
    "shellext",
    "elevatedft_alias",
    "command-runner",
    "update.exe",
    "helper",
    "diagcmd",
)

# Display-name patterns identifying documentation, help, uninstallers, or secondary variants.
BLOCKED_DISPLAY_PHRASES: tuple[str, ...] = (
    "uninstall",
    "remove only",
    "documentation",
    "user guide",
    "release notes",
    "what is new",
    "whats new",
    "readme",
    "read me",
    "license",
    "licence",
    "website",
    "on the web",
    "frequently asked questions",
    "reset preferences",
    "reset utility",
    "skinned",
    "localization reference",
    "skin format reference",
    "module docs",
    "manuals",
    "manual",
    "install additional tools",
    "check for ",
    "command prompt",
    "pydoc",
    "samples",
    "support center",
    "(administrator)",
)

BLOCKED_DISPLAY_EXACT: frozenset[str] = frozenset(
    {
        "help",
        "history",
        "readme",
        "license",
        "samples",
        "documentation",
        "faq",
        "user guide",
        "whats new",
        "release notes",
    }
)

URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
SHELL_META_ARG_RE = re.compile(r"[&|;$`<>\n\r]")
SAFE_SWITCH_TOKEN_RE = re.compile(r"^(?:/|--|-)[A-Za-z0-9][A-Za-z0-9_.:=-]{0,48}$")
SAFE_IDENT_VALUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:\-]{0,80}$")
SAFE_EXE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}\.exe$", re.IGNORECASE)
SAFE_AUMID_RE = re.compile(r"^[A-Za-z0-9._!{}\\\- ]{2,220}$")
MSIX_AUMID_RE = re.compile(r"^[A-Za-z0-9._\-]+_[a-z0-9]{13}![A-Za-z0-9._\-]+$", re.IGNORECASE)

DISALLOWED_ARG_FLAGS: frozenset[str] = frozenset(
    {
        "/c",
        "/k",
        "/x",
        "/uninstall",
        "--uninstall",
        "--reset-config",
        "--reset-plugins-cache",
        "-command",
        "-encodedcommand",
        "-enc",
        "-executionpolicy",
        "-file",
        "/checknow",
    }
)

# Flags allowed to take one safe identifier value token (e.g. "/name Microsoft.AdministrativeTools").
FLAGS_WITH_IDENT_VALUE: frozenset[str] = frozenset({"/app", "/name", "-from"})

BENIGN_ALIAS_PUNCT_RE = re.compile(r"[.,!?:;'\"()\-\[\]]+")
TRAILING_VERSION_RE = re.compile(r"\s+(?:v?\d+(?:\.\d+)+|\d+\s*-\s*bit|x64|x86|64-bit|32-bit)$", re.I)

# Known friendly aliases keyed by lowercase normalized canonical name or binary stem.
CURATED_ALIASES: dict[str, tuple[str, ...]] = {
    "google chrome": ("chrome", "google chrome"),
    "notepad": ("notepad",),
    "calculator": ("calculator", "calc"),
    "file explorer": ("file explorer", "explorer", "windows explorer"),
    "task manager": ("task manager", "taskmgr"),
    "control panel": ("control panel",),
    "settings": ("settings", "windows settings"),
    "visual studio code": ("visual studio code", "vs code", "vscode"),
    "microsoft edge": ("microsoft edge", "edge"),
    "terminal": ("terminal", "windows terminal"),
    "whatsapp": ("whatsapp", "whats app"),
    "spotify": ("spotify",),
    "vlc media player": ("vlc media player", "vlc"),
    "7-zip file manager": ("7-zip file manager", "7-zip", "7zip"),
    "snipping tool": ("snipping tool",),
}

# Inbox Store AUMIDs suppressed when the matching Tier-0 Win32 core entry is active.
CORE_SHADOWED_AUMIDS: frozenset[str] = frozenset(
    {
        "microsoft.windowscalculator_8wekyb3d8bbwe!app",
        "microsoft.windowsnotepad_8wekyb3d8bbwe!app",
        "chrome",
    }
)

# Secondary OS shell AUMIDs shadowed when curated system binary entries exist cleanly.
SYSTEM_SHADOWED_AUMIDS: frozenset[str] = frozenset(
    {
        "microsoft.windows.explorer",
        "microsoft.windows.controlpanel",
    }
)

DEFAULT_CACHE_TTL_SECONDS = 60.0

S_OK = 0x00000000
S_FALSE = 0x00000001
RPC_E_CHANGED_MODE = -2147417850  # 0x80010106
COINIT_APARTMENTTHREADED = 0x2
CLSCTX_ALL = 0x17
AO_NONE = 0x00000000


@dataclass(frozen=True)
class RawShortcutInfo:
    """Resolved metadata from one Start Menu .lnk file."""

    shortcut_path: Path
    display_name: str
    target_path: str
    arguments: str = ""
    error: str | None = None


@dataclass(frozen=True)
class RawAppsFolderItem:
    """Raw entry enumerated from Windows FOLDERID_AppsFolder."""

    display_name: str
    aumid: str
    target_path: str = ""


@dataclass(frozen=True)
class RawRegistryAppPath:
    """Raw entry read from Windows Registry App Paths."""

    key_name: str
    raw_value: str
    hive_label: str
    view_bits: int


@dataclass(frozen=True)
class CatalogEntry:
    """Validated, launch-ready discovered application descriptor."""

    app_id: str
    display_name: str
    executable_path: Path | None
    shortcut_path: Path | None
    aumid: str | None
    source: str
    sources_seen: tuple[str, ...]
    aliases: tuple[str, ...]
    launch_method: LaunchMethod
    launch_args: tuple[str, ...] = ()
    priority: int = 0


@dataclass(frozen=True)
class RejectedEntry:
    """Diagnostic record explaining why a candidate was excluded."""

    source: str
    display_name: str
    target: str
    reason: str


@dataclass(frozen=True)
class DiscoveryStats:
    """Summary counters for one catalog build."""

    by_source: dict[str, int]
    total_raw_candidates: int
    total_catalog_entries: int
    duplicates_merged: int
    rejected_count: int
    ambiguous_alias_count: int
    elapsed_ms: float
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class CatalogLookupResult:
    """Result of resolving one normalized application alias against AppCatalog."""

    status: Literal["matched", "ambiguous", "not_found"]
    query: str
    entry: CatalogEntry | None
    candidates: tuple[CatalogEntry, ...]


@dataclass(frozen=True)
class AppCatalog:
    """Immutable deduplicated catalog produced by discovery."""

    entries: tuple[CatalogEntry, ...]
    alias_index: dict[str, tuple[CatalogEntry, ...]]
    rejected_entries: tuple[RejectedEntry, ...]
    stats: DiscoveryStats

    @property
    def ambiguous_aliases(self) -> dict[str, tuple[CatalogEntry, ...]]:
        """Return only aliases that resolve to two or more distinct entries."""
        return {
            alias: matches
            for alias, matches in self.alias_index.items()
            if len(matches) > 1
        }

    def is_ambiguous(self, alias: str) -> bool:
        """Return True if the normalized alias maps to multiple distinct applications."""
        key = normalize_alias(alias)
        return len(self.alias_index.get(key, ())) > 1

    def resolve_alias(self, alias: str) -> CatalogLookupResult:
        """Safely resolve an alias, refusing to pick arbitrarily on ambiguity."""
        key = normalize_alias(alias)
        if not key:
            return CatalogLookupResult("not_found", "", None, ())
        matches = self.alias_index.get(key, ())
        if len(matches) == 1:
            return CatalogLookupResult("matched", key, matches[0], matches)
        if len(matches) > 1:
            return CatalogLookupResult("ambiguous", key, None, matches)
        return CatalogLookupResult("not_found", key, None, ())


# =====================================================================
# COM & PATH UTILITIES
# =====================================================================

class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, value: str) -> "_GUID":
        parsed = uuid.UUID(value)
        guid = cls()
        guid.Data1, guid.Data2, guid.Data3 = parsed.fields[:3]
        tail = parsed.bytes[8:]
        for idx in range(8):
            guid.Data4[idx] = tail[idx]
        return guid


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [
        ("fmtid", _GUID),
        ("pid", wintypes.DWORD),
    ]


class _ComScope:
    """Thread-safe STA COM initializer handling already-initialized threads."""

    def __init__(self, coinit_flags: int = COINIT_APARTMENTTHREADED):
        self._flags = coinit_flags
        self._should_uninit = False
        self._ole32 = getattr(getattr(ctypes, "windll", None), "ole32", None)

    def __enter__(self) -> "_ComScope":
        if self._ole32 is None:
            raise RuntimeError("Win32 ole32.dll is unavailable on this platform.")
        hr = int(self._ole32.CoInitializeEx(None, self._flags))
        # Sign-normalize 32-bit HRESULT returned as c_int / DWORD
        if hr > 0x7FFFFFFF:
            hr -= 0x100000000
        if hr in (S_OK, S_FALSE):
            self._should_uninit = True
        elif hr != RPC_E_CHANGED_MODE:
            raise OSError(f"CoInitializeEx failed with HRESULT 0x{hr & 0xFFFFFFFF:08X}")
        return self

    def __exit__(self, *_exc_info) -> bool:
        if self._should_uninit and self._ole32 is not None:
            self._ole32.CoUninitialize()
            self._should_uninit = False
        return False


def _com_vtable(ptr: ctypes.c_void_p):
    return ctypes.cast(
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p))[0],
        ctypes.POINTER(ctypes.c_void_p),
    )


def _com_release(ptr: ctypes.c_void_p | None) -> None:
    if ptr:
        vtbl = _com_vtable(ptr)
        ctypes.WINFUNCTYPE(wintypes.ULONG, ctypes.c_void_p)(vtbl[2])(ptr)


def normalize_alias(text: str) -> str:
    """Normalize a display name or alias into clean lowercase space-separated tokens."""
    if not text:
        return ""
    cleaned = BENIGN_ALIAS_PUNCT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


def is_protected_windowsapps_path(path_str: str) -> bool:
    """Return True if path resides under WindowsApps (must never be probed directly)."""
    if not path_str:
        return False
    lowered = path_str.replace("/", "\\").lower()
    return "\\windowsapps\\" in lowered or lowered.endswith("\\windowsapps")


def describe_install_scope(entry: CatalogEntry) -> str | None:
    """Return a safe installation scope tag ('user', 'system', 'store') when distinguishable."""
    if entry.executable_path is not None:
        lowered = str(entry.executable_path).replace("/", "\\").lower()
        if "\\program files" in lowered or "\\programdata\\" in lowered:
            return "system"
        if "\\appdata\\" in lowered or "\\users\\" in lowered:
            return "user"
    if entry.source == SOURCE_START_MENU_COMMON:
        return "system"
    if entry.source == SOURCE_START_MENU_USER:
        return "user"
    if entry.launch_method == "aumid" and entry.aumid:
        return "store"
    return None


def format_entry_distinction(entry: CatalogEntry) -> str:
    """Format a catalog entry with installation scope and executable/AUMID for disambiguation."""
    scope_labels = {
        "user": "User install",
        "system": "System install",
        "store": "Store app",
    }
    scope = describe_install_scope(entry)
    scope_tag = scope_labels.get(scope or "")
    location = (
        str(entry.executable_path)
        if entry.executable_path is not None
        else (entry.aumid or "")
    )
    if scope_tag and location:
        return f"{entry.display_name} ({scope_tag}) [{location}]"
    if location:
        return f"{entry.display_name} [{location}]"
    if scope_tag:
        return f"{entry.display_name} ({scope_tag})"
    return entry.display_name


def is_valid_aumid(aumid: str) -> bool:
    """Validate AUMID syntax while rejecting URL schemes, quotes, and metacharacters."""
    if not aumid or not aumid.strip():
        return False
    candidate = aumid.strip()
    if URL_SCHEME_RE.match(candidate) or "://" in candidate:
        return False
    if SHELL_META_ARG_RE.search(candidate) or '"' in candidate or "'" in candidate:
        return False
    if any(ord(ch) < 32 for ch in candidate):
        return False
    return bool(SAFE_AUMID_RE.match(candidate))


def is_packaged_msix_aumid(aumid: str) -> bool:
    """Return True when AUMID matches packaged Store/MSIX `<FamilyName>!<AppId>` syntax."""
    return is_valid_aumid(aumid) and bool(MSIX_AUMID_RE.match(aumid.strip()))


def _is_blocked_display_name(display_name: str) -> str | None:
    norm = normalize_alias(display_name)
    if not norm:
        return "empty_display_name"
    if norm in BLOCKED_DISPLAY_EXACT:
        return f"blocked_exact_name:{norm}"
    lowered = display_name.strip().lower()
    for phrase in BLOCKED_DISPLAY_PHRASES:
        if phrase in lowered:
            return f"blocked_display_phrase:{phrase.strip()}"
    return None


def _split_windows_args(raw_args: str) -> list[str]:
    """Split shortcut arguments cleanly without posix backslash stripping."""
    tokens: list[str] = []
    buf: list[str] = []
    in_quotes = False
    for ch in raw_args.strip():
        if ch == '"':
            in_quotes = not in_quotes
        elif ch.isspace() and not in_quotes:
            if buf:
                tokens.append("".join(buf))
                buf.clear()
        else:
            buf.append(ch)
    if in_quotes:
        raise ValueError("Unclosed quote in shortcut arguments")
    if buf:
        tokens.append("".join(buf))
    return tokens


def validate_exe_path(
    raw_target: str | os.PathLike[str] | None,
    *,
    allow_squirrel_updater: bool = False,
    file_exists_fn: Callable[[Path], bool] | None = None,
) -> tuple[Path | None, str | None]:
    """Expand env vars and validate an executable candidate path without touching WindowsApps."""
    if isinstance(raw_target, os.PathLike):
        raw_str = str(os.fspath(raw_target))
    elif isinstance(raw_target, str):
        raw_str = raw_target
    elif raw_target is None:
        return None, "empty_target"
    else:
        return None, "invalid_target_type"

    if not raw_str or not raw_str.strip():
        return None, "empty_target"

    cleaned = raw_str.strip()
    if URL_SCHEME_RE.match(cleaned) or "://" in cleaned:
        return None, "url_scheme_target"
    if SHELL_META_ARG_RE.search(cleaned):
        return None, "shell_metachar_in_path"

    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
        cleaned = cleaned[1:-1].strip()
    elif '"' in cleaned:
        return None, "embedded_quotes_or_args"

    expanded = os.path.expandvars(cleaned)
    if is_protected_windowsapps_path(expanded):
        return None, "protected_windowsapps_path"

    path = Path(expanded)
    if path.suffix.lower() != ".exe":
        return None, f"non_executable_extension:{path.suffix.lower() or 'none'}"

    exe_lower = path.name.lower()
    if exe_lower in SHELL_INTERPRETER_NAMES:
        return None, f"blocked_shell_interpreter:{exe_lower}"
    if exe_lower in UNSAFE_EXE_NAMES:
        return None, f"blocked_unsafe_executable:{exe_lower}"

    for substr in BLOCKED_EXE_SUBSTRINGS:
        if substr == "update.exe" and allow_squirrel_updater and exe_lower == "update.exe":
            continue
        if substr in exe_lower:
            return None, f"blocked_executable_pattern:{substr}"

    exists_check = file_exists_fn or Path.is_file
    try:
        exists = exists_check(path)
    except OSError as exc:
        return None, f"path_check_failed:{exc}"

    if not exists:
        return None, "missing_executable"

    return path, None


def validate_shortcut_arguments(
    exe_path: Path,
    raw_args: str,
    *,
    file_exists_fn: Callable[[Path], bool] | None = None,
) -> tuple[tuple[str, ...], str | None]:
    """Validate and filter Start Menu shortcut arguments cleanly."""
    is_squirrel = exe_path.name.lower() == "update.exe"
    stripped = (raw_args or "").strip()

    if not stripped:
        if is_squirrel:
            return (), "squirrel_missing_process_start"
        return (), None

    if SHELL_META_ARG_RE.search(stripped) or "://" in stripped:
        return (), "unsafe_metachar_or_url_in_args"

    try:
        tokens = _split_windows_args(stripped)
    except ValueError as exc:
        return (), str(exc)

    if is_squirrel:
        if len(tokens) != 2 or tokens[0] != "--processStart":
            return (), "unsupported_squirrel_arguments"
        app_exe = tokens[1]
        if not SAFE_EXE_NAME_RE.match(app_exe):
            return (), "unsafe_squirrel_process_name"
        exists_check = file_exists_fn or Path.is_file
        parent_dir = exe_path.parent
        sibling_found = False
        try:
            for child in parent_dir.iterdir():
                if child.is_dir() and child.name.lower().startswith("app-"):
                    if exists_check(child / app_exe):
                        sibling_found = True
                        break
        except OSError:
            return (), "squirrel_directory_inaccessible"
        if not sibling_found:
            return (), "missing_squirrel_target_binary"
        return ("--processStart", app_exe), None

    if len(tokens) > 4:
        return (), "too_many_shortcut_arguments"

    idx = 0
    safe_tokens: list[str] = []
    while idx < len(tokens):
        tok = tokens[idx]
        low = tok.lower()
        if low in DISALLOWED_ARG_FLAGS or any(
            low.endswith(ext) for ext in (".bat", ".cmd", ".ps1", ".vbs", ".py", ".pyw", ".dll", ".js")
        ):
            return (), f"disallowed_argument:{tok}"
        if not SAFE_SWITCH_TOKEN_RE.match(tok):
            return (), f"non_switch_or_unsafe_argument:{tok}"
        safe_tokens.append(tok)
        if low in FLAGS_WITH_IDENT_VALUE and idx + 1 < len(tokens):
            val = tokens[idx + 1]
            if not SAFE_IDENT_VALUE_RE.match(val):
                return (), f"unsafe_flag_value:{val}"
            safe_tokens.append(val)
            idx += 2
            continue
        idx += 1

    # Benign shortcut-location telemetry flags do not need to be passed on launch.
    if safe_tokens == ["--source-shortcut-location=start-menu"]:
        return (), None

    return tuple(safe_tokens), None


def generate_aliases(display_name: str, exe_path: Path | None = None) -> tuple[str, ...]:
    """Generate deterministic normalized voice/text lookup aliases for a catalog entry."""
    candidates: list[str] = []
    primary = normalize_alias(display_name)
    if primary:
        candidates.append(primary)
        no_version = normalize_alias(TRAILING_VERSION_RE.sub("", display_name))
        if no_version and no_version != primary:
            candidates.append(no_version)
        for extra in CURATED_ALIASES.get(primary, ()):
            norm_extra = normalize_alias(extra)
            if norm_extra:
                candidates.append(norm_extra)

    if exe_path is not None and exe_path.name.lower() != "update.exe":
        stem_norm = normalize_alias(exe_path.stem)
        if (
            len(stem_norm) >= 4
            and stem_norm not in {"main", "launcher", "client", "app"}
            and not any(bad in stem_norm for bad in ("host", "helper", "server"))
        ):
            candidates.append(stem_norm)

    seen: set[str] = set()
    ordered: list[str] = []
    for item in candidates:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


# =====================================================================
# SOURCE A: START MENU SHORTCUTS (.lnk VIA COM IShellLinkW)
# =====================================================================

_CLSID_ShellLink = _GUID.from_str("{00021401-0000-0000-C000-000000000046}")
_IID_IShellLinkW = _GUID.from_str("{000214F9-0000-0000-C000-000000000046}")
_IID_IPersistFile = _GUID.from_str("{0000010b-0000-0000-C000-000000000046}")


def resolve_lnk_com(lnk_path: Path) -> RawShortcutInfo:
    """Resolve one .lnk shortcut safely via Windows COM IShellLinkW."""
    ole32 = getattr(getattr(ctypes, "windll", None), "ole32", None)
    if ole32 is None:
        return RawShortcutInfo(lnk_path, lnk_path.stem, "", "", error="ole32 unavailable")

    shell_link = ctypes.c_void_p()
    persist_file = ctypes.c_void_p()
    try:
        with _ComScope():
            hr = ole32.CoCreateInstance(
                ctypes.byref(_CLSID_ShellLink),
                None,
                1,  # CLSCTX_INPROC_SERVER
                ctypes.byref(_IID_IShellLinkW),
                ctypes.byref(shell_link),
            )
            if hr != 0 or not shell_link:
                return RawShortcutInfo(lnk_path, lnk_path.stem, "", "", error=f"CoCreateInstance hr={hr:#x}")

            sl_vtbl = _com_vtable(shell_link)
            qi = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_void_p),
            )(sl_vtbl[0])
            qi_hr = qi(shell_link, ctypes.byref(_IID_IPersistFile), ctypes.byref(persist_file))
            if qi_hr != 0 or not persist_file:
                return RawShortcutInfo(lnk_path, lnk_path.stem, "", "", error=f"IPersistFile QI hr={qi_hr:#x}")

            pf_vtbl = _com_vtable(persist_file)
            load_fn = ctypes.WINFUNCTYPE(
                ctypes.HRESULT, ctypes.c_void_p, wintypes.LPCWSTR, wintypes.DWORD
            )(pf_vtbl[5])
            load_hr = load_fn(persist_file, str(lnk_path), 0)
            if load_hr != 0:
                return RawShortcutInfo(lnk_path, lnk_path.stem, "", "", error=f"IPersistFile.Load hr={load_hr:#x}")

            get_path = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                wintypes.LPWSTR,
                ctypes.c_int,
                ctypes.c_void_p,
                wintypes.DWORD,
            )(sl_vtbl[3])
            get_args = ctypes.WINFUNCTYPE(
                ctypes.HRESULT, ctypes.c_void_p, wintypes.LPWSTR, ctypes.c_int
            )(sl_vtbl[10])

            target_buf = ctypes.create_unicode_buffer(1024)
            args_buf = ctypes.create_unicode_buffer(1024)
            get_path(shell_link, target_buf, 1024, None, 0)
            get_args(shell_link, args_buf, 1024)

            return RawShortcutInfo(
                shortcut_path=lnk_path,
                display_name=lnk_path.stem,
                target_path=target_buf.value.strip(),
                arguments=args_buf.value.strip(),
            )
    except OSError as exc:
        return RawShortcutInfo(lnk_path, lnk_path.stem, "", "", error=str(exc))
    finally:
        _com_release(persist_file)
        _com_release(shell_link)


def default_start_menu_roots() -> list[tuple[str, Path]]:
    """Return existing current-user and all-users Start Menu Programs folders."""
    roots: list[tuple[str, Path]] = []
    app_data = os.environ.get("APPDATA", "").strip()
    if app_data:
        roots.append((SOURCE_START_MENU_USER, Path(app_data) / "Microsoft" / "Windows" / "Start Menu" / "Programs"))
    prog_data = os.environ.get("ProgramData", r"C:\ProgramData").strip()
    if prog_data:
        roots.append((SOURCE_START_MENU_COMMON, Path(prog_data) / "Microsoft" / "Windows" / "Start Menu" / "Programs"))
    return roots


def scan_start_menu(
    roots: Iterable[tuple[str, Path]] | None = None,
    *,
    lnk_resolver: Callable[[Path], RawShortcutInfo] | None = None,
) -> tuple[list[tuple[str, RawShortcutInfo]], list[str]]:
    """Collect shortcut metadata across Start Menu directories with isolated errors."""
    selected_roots = list(roots) if roots is not None else default_start_menu_roots()
    resolver = lnk_resolver or resolve_lnk_com
    collected: list[tuple[str, RawShortcutInfo]] = []
    errors: list[str] = []

    for source_label, root_dir in selected_roots:
        if not root_dir.exists():
            continue
        try:
            lnk_files = sorted(
                (p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".lnk"),
                key=lambda p: str(p).lower(),
            )
        except OSError as exc:
            errors.append(f"{source_label}: failed scanning {root_dir}: {exc}")
            continue

        for lnk_path in lnk_files:
            try:
                info = resolver(lnk_path)
            except Exception as exc:  # isolate single corrupt shortcut
                info = RawShortcutInfo(lnk_path, lnk_path.stem, "", "", error=str(exc))
            collected.append((source_label, info))

    return collected, errors


# =====================================================================
# SOURCE B: WINDOWS APPSFOLDER (FOLDERID_AppsFolder + Activation)
# =====================================================================

_FOLDERID_AppsFolder = _GUID.from_str("{1e87508d-89c2-42f0-8a7e-645a0f50ca58}")
_BHID_EnumItems = _GUID.from_str("{94f60519-2850-4924-aa5a-d15e84868039}")
_IID_IShellItem2 = _GUID.from_str("{7e9fb0d3-919f-4307-ab2e-9b1860310c93}")
_IID_IEnumShellItems = _GUID.from_str("{70629033-e363-4a28-a567-0db78006e6d7}")
_PKEY_AUMID = _PROPERTYKEY(_GUID.from_str("{9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}"), 5)
_PKEY_TARGET_PATH = _PROPERTYKEY(_GUID.from_str("{B9B4B3FC-2B51-4A42-B5D8-324146AFCF25}"), 2)

CLSID_ApplicationActivationManager = "{45BA127D-10A8-46EA-8AB7-56EA9078943C}"
IID_IApplicationActivationManager = "{2e941141-7f97-4756-ba1d-9decde894a3d}"
_CLSID_AAM = _GUID.from_str(CLSID_ApplicationActivationManager)
_IID_IAAM = _GUID.from_str(IID_IApplicationActivationManager)


def enumerate_apps_folder_com() -> tuple[list[RawAppsFolderItem], list[str]]:
    """Enumerate installed Shell/Store applications from FOLDERID_AppsFolder."""
    shell32 = getattr(getattr(ctypes, "windll", None), "shell32", None)
    ole32 = getattr(getattr(ctypes, "windll", None), "ole32", None)
    if shell32 is None or ole32 is None:
        return [], ["Win32 shell32/ole32 unavailable"]

    items: list[RawAppsFolderItem] = []
    errors: list[str] = []
    pidl = ctypes.c_void_p()
    folder_item = ctypes.c_void_p()
    enum_items = ctypes.c_void_p()

    try:
        with _ComScope():
            hr = shell32.SHGetKnownFolderIDList(
                ctypes.byref(_FOLDERID_AppsFolder), 0, None, ctypes.byref(pidl)
            )
            if hr != 0 or not pidl:
                return [], [f"SHGetKnownFolderIDList failed hr={hr:#x}"]

            hr = shell32.SHCreateItemFromIDList(
                pidl, ctypes.byref(_IID_IShellItem2), ctypes.byref(folder_item)
            )
            ole32.CoTaskMemFree(pidl)
            pidl = ctypes.c_void_p()
            if hr != 0 or not folder_item:
                return [], [f"SHCreateItemFromIDList failed hr={hr:#x}"]

            f_vtbl = _com_vtable(folder_item)
            bind_fn = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_void_p),
            )(f_vtbl[3])
            hr = bind_fn(
                folder_item,
                None,
                ctypes.byref(_BHID_EnumItems),
                ctypes.byref(_IID_IEnumShellItems),
                ctypes.byref(enum_items),
            )
            if hr != 0 or not enum_items:
                return [], [f"BindToHandler(BHID_EnumItems) failed hr={hr:#x}"]

            e_vtbl = _com_vtable(enum_items)
            next_fn = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                wintypes.ULONG,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(wintypes.ULONG),
            )(e_vtbl[3])

            while True:
                child = ctypes.c_void_p()
                child2 = ctypes.c_void_p()
                fetched = wintypes.ULONG()
                step_hr = next_fn(enum_items, 1, ctypes.byref(child), ctypes.byref(fetched))
                if step_hr != 0 or fetched.value == 0:
                    break
                try:
                    c_vtbl = _com_vtable(child)
                    qi = ctypes.WINFUNCTYPE(
                        ctypes.HRESULT,
                        ctypes.c_void_p,
                        ctypes.POINTER(_GUID),
                        ctypes.POINTER(ctypes.c_void_p),
                    )(c_vtbl[0])
                    if qi(child, ctypes.byref(_IID_IShellItem2), ctypes.byref(child2)) != 0:
                        continue
                    c2_vtbl = _com_vtable(child2)
                    get_disp = ctypes.WINFUNCTYPE(
                        ctypes.HRESULT, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(wintypes.LPWSTR)
                    )(c2_vtbl[5])
                    get_str = ctypes.WINFUNCTYPE(
                        ctypes.HRESULT,
                        ctypes.c_void_p,
                        ctypes.POINTER(_PROPERTYKEY),
                        ctypes.POINTER(wintypes.LPWSTR),
                    )(c2_vtbl[17])

                    name_ptr = wintypes.LPWSTR()
                    aumid_ptr = wintypes.LPWSTR()
                    targ_ptr = wintypes.LPWSTR()
                    disp = ""
                    aumid = ""
                    targ = ""
                    try:
                        if get_disp(child2, 0, ctypes.byref(name_ptr)) == 0 and name_ptr:
                            disp = name_ptr.value or ""
                            ole32.CoTaskMemFree(name_ptr)
                    except OSError:
                        pass
                    try:
                        if get_str(child2, ctypes.byref(_PKEY_AUMID), ctypes.byref(aumid_ptr)) == 0 and aumid_ptr:
                            aumid = aumid_ptr.value or ""
                            ole32.CoTaskMemFree(aumid_ptr)
                    except OSError:
                        pass
                    try:
                        if get_str(child2, ctypes.byref(_PKEY_TARGET_PATH), ctypes.byref(targ_ptr)) == 0 and targ_ptr:
                            targ = targ_ptr.value or ""
                            ole32.CoTaskMemFree(targ_ptr)
                    except OSError:
                        pass

                    if disp or aumid:
                        items.append(RawAppsFolderItem(display_name=disp.strip(), aumid=aumid.strip(), target_path=targ.strip()))
                except OSError as exc:
                    errors.append(f"apps_folder item error: {exc}")
                finally:
                    _com_release(child2)
                    _com_release(child)
    except OSError as exc:
        errors.append(f"apps_folder COM failure: {exc}")
    finally:
        if pidl:
            ole32.CoTaskMemFree(pidl)
        _com_release(enum_items)
        _com_release(folder_item)

    items.sort(key=lambda it: (it.display_name.lower(), it.aumid.lower()))
    return items, errors


def activate_aumid(
    aumid: str,
    arguments: str | None = None,
    *,
    activator_fn: Callable[[str, str | None], int] | None = None,
) -> int:
    """Activate a validated AUMID cleanly via Win32 COM IApplicationActivationManager.

    Note: Kept strictly separate from discovery; never called during catalog creation.
    """
    if not is_valid_aumid(aumid):
        raise ValueError(f"Invalid or unsafe AUMID: {aumid!r}")
    if arguments is not None and SHELL_META_ARG_RE.search(arguments):
        raise ValueError("Unsafe shell metacharacters in activation arguments.")

    if activator_fn is not None:
        return activator_fn(aumid, arguments)

    ole32 = getattr(getattr(ctypes, "windll", None), "ole32", None)
    if ole32 is None:
        raise RuntimeError("Win32 ole32.dll is unavailable on this platform.")

    manager = ctypes.c_void_p()
    try:
        with _ComScope():
            hr = ole32.CoCreateInstance(
                ctypes.byref(_CLSID_AAM),
                None,
                CLSCTX_ALL,
                ctypes.byref(_IID_IAAM),
                ctypes.byref(manager),
            )
            if hr != 0 or not manager:
                raise OSError(f"CoCreateInstance(ApplicationActivationManager) failed: 0x{hr & 0xFFFFFFFF:08X}")

            vtbl = _com_vtable(manager)
            # Slot 3: IApplicationActivationManager::ActivateApplication
            activate_fn = ctypes.WINFUNCTYPE(
                ctypes.HRESULT,
                ctypes.c_void_p,
                wintypes.LPCWSTR,
                wintypes.LPCWSTR,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
            )(vtbl[3])
            pid = wintypes.DWORD(0)
            act_hr = activate_fn(manager, aumid, arguments, AO_NONE, ctypes.byref(pid))
            if act_hr != 0:
                raise OSError(f"ActivateApplication({aumid!r}) failed: 0x{act_hr & 0xFFFFFFFF:08X}")
            return int(pid.value)
    finally:
        _com_release(manager)


# =====================================================================
# SOURCE C: REGISTRY APP PATHS (HKCU + HKLM, 64-BIT & 32-BIT VIEWS)
# =====================================================================

APP_PATHS_SUBKEY = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"


def scan_registry_app_paths(reg_module: Any = None) -> tuple[list[RawRegistryAppPath], list[str]]:
    """Read App Paths entries across HKCU and HKLM (64-bit and 32-bit views)."""
    reg = reg_module if reg_module is not None else winreg
    if reg is None:
        return [], ["winreg module unavailable"]

    wow64_64 = getattr(reg, "KEY_WOW64_64KEY", 0x0100)
    wow64_32 = getattr(reg, "KEY_WOW64_32KEY", 0x0200)
    key_read = getattr(reg, "KEY_READ", 0x20019)

    roots = (
        (SOURCE_APP_PATHS_HKCU, reg.HKEY_CURRENT_USER, (64, wow64_64)),
        (SOURCE_APP_PATHS_HKLM, reg.HKEY_LOCAL_MACHINE, (64, wow64_64)),
        (SOURCE_APP_PATHS_HKLM, reg.HKEY_LOCAL_MACHINE, (32, wow64_32)),
    )

    entries: list[RawRegistryAppPath] = []
    errors: list[str] = []

    for hive_label, hive, (view_bits, wow_flag) in roots:
        try:
            with reg.OpenKey(hive, APP_PATHS_SUBKEY, 0, key_read | wow_flag) as parent:
                subkey_count = reg.QueryInfoKey(parent)[0]
                for idx in range(subkey_count):
                    try:
                        subkey_name = reg.EnumKey(parent, idx)
                        with reg.OpenKey(parent, subkey_name, 0, key_read | wow_flag) as sub:
                            raw_val, _ = reg.QueryValueEx(sub, "")
                        if isinstance(raw_val, str) and raw_val.strip():
                            entries.append(
                                RawRegistryAppPath(
                                    key_name=subkey_name,
                                    raw_value=raw_val.strip(),
                                    hive_label=hive_label,
                                    view_bits=view_bits,
                                )
                            )
                    except OSError:
                        # Individual inaccessible or valueless key must not halt discovery.
                        continue
        except OSError as exc:
            errors.append(f"{hive_label} ({view_bits}-bit): {exc}")

    entries.sort(key=lambda item: (item.hive_label, item.view_bits, item.key_name.lower()))
    return entries, errors


# =====================================================================
# SOURCE D: CORE DEFAULTS + CURATED WINDOWS SYSTEM APPLICATIONS
# =====================================================================

def build_core_builtin_candidates() -> list[tuple[str, str, tuple[Path, ...], tuple[str, ...]]]:
    """Preserve Tet's existing Phase 2 Chrome, Notepad, and Calculator definitions."""
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    chrome_paths = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ]
    if local_app_data:
        chrome_paths.append(Path(local_app_data) / "Google" / "Chrome" / "Application" / "chrome.exe")

    return [
        ("core:chrome", "Google Chrome", tuple(chrome_paths), ("chrome", "google chrome")),
        ("core:notepad", "Notepad", (system_root / "System32" / "notepad.exe",), ("notepad",)),
        ("core:calculator", "Calculator", (system_root / "System32" / "calc.exe",), ("calculator", "calc")),
    ]


def build_curated_system_candidates() -> list[tuple[str, str, tuple[Path, ...], tuple[str, ...]]]:
    """Explicit safe OS utilities (never bulk-scanning System32)."""
    system_root = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    return [
        ("system:file-explorer", "File Explorer", (system_root / "explorer.exe",), ("file explorer", "explorer", "windows explorer")),
        ("system:task-manager", "Task Manager", (system_root / "System32" / "Taskmgr.exe",), ("task manager", "taskmgr")),
        ("system:control-panel", "Control Panel", (system_root / "System32" / "control.exe",), ("control panel",)),
        ("system:mspaint", "Paint", (system_root / "System32" / "mspaint.exe",), ("paint", "mspaint")),
        ("system:snipping-tool", "Snipping Tool", (system_root / "System32" / "SnippingTool.exe",), ("snipping tool",)),
    ]


# =====================================================================
# CATALOG BUILDER, SAFETY VALIDATION & DEDUPLICATION
# =====================================================================

def _canonical_exe_key(exe_path: Path) -> str:
    try:
        resolved = exe_path.resolve()
    except OSError:
        resolved = exe_path
    return f"exe:{str(resolved).replace('/', '\\').lower()}"


def _canonical_squirrel_key(update_exe: Path, app_token: str) -> str:
    stem = app_token[:-4] if app_token.lower().endswith(".exe") else app_token
    return f"{_canonical_exe_key(update_exe)}#{stem.lower()}"


def _canonical_aumid_key(aumid: str) -> str:
    return f"aumid:{aumid.strip().lower()}"


def _friendly_name_from_app_path(key_name: str, exe_path: Path) -> str:
    stem = exe_path.stem.strip() or Path(key_name).stem.strip()
    if stem.islower():
        return stem.title()
    return stem


def _merge_entry(existing: CatalogEntry, candidate: CatalogEntry) -> CatalogEntry:
    """Merge duplicate discoveries pointing to the same canonical application target."""
    if candidate.priority > existing.priority:
        primary, secondary = candidate, existing
    else:
        primary, secondary = existing, candidate

    seen_sources = list(existing.sources_seen)
    for src in candidate.sources_seen:
        if src not in seen_sources:
            seen_sources.append(src)

    merged_aliases = list(primary.aliases)
    for alias in secondary.aliases:
        if alias not in merged_aliases:
            merged_aliases.append(alias)

    keep_empty_args = (
        primary.launch_method == "aumid"
        or primary.source in (SOURCE_CORE_BUILTIN, SOURCE_SYSTEM_CURATED)
    )
    merged_args = () if keep_empty_args else (primary.launch_args or secondary.launch_args)

    return CatalogEntry(
        app_id=primary.app_id,
        display_name=primary.display_name,
        executable_path=primary.executable_path or secondary.executable_path,
        shortcut_path=primary.shortcut_path or secondary.shortcut_path,
        aumid=primary.aumid or secondary.aumid,
        source=primary.source,
        sources_seen=tuple(seen_sources),
        aliases=tuple(merged_aliases),
        launch_method=primary.launch_method,
        launch_args=merged_args,
        priority=max(existing.priority, candidate.priority),
    )


class AppDiscoveryEngine:
    """Orchestrates multi-source Windows application discovery and catalog assembly."""

    def __init__(
        self,
        *,
        start_menu_scanner: Callable[[], tuple[list[tuple[str, RawShortcutInfo]], list[str]]] | None = None,
        apps_folder_scanner: Callable[[], tuple[list[RawAppsFolderItem], list[str]]] | None = None,
        app_paths_scanner: Callable[[], tuple[list[RawRegistryAppPath], list[str]]] | None = None,
        core_provider: Callable[[], list[tuple[str, str, tuple[Path, ...], tuple[str, ...]]]] | None = None,
        system_provider: Callable[[], list[tuple[str, str, tuple[Path, ...], tuple[str, ...]]]] | None = None,
        file_exists_fn: Callable[[Path], bool] | None = None,
        cache_ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
    ):
        self._start_menu_scanner = start_menu_scanner
        self._apps_folder_scanner = apps_folder_scanner
        self._app_paths_scanner = app_paths_scanner
        self._core_provider = core_provider or build_core_builtin_candidates
        self._system_provider = system_provider or build_curated_system_candidates
        self._file_exists_fn = file_exists_fn or Path.is_file
        self._cache_ttl_seconds = cache_ttl_seconds
        self._lock = threading.Lock()
        self._cached_catalog: AppCatalog | None = None
        self._cached_at: float = 0.0

    def clear_cache(self) -> None:
        with self._lock:
            self._cached_catalog = None
            self._cached_at = 0.0

    def discover(self, *, use_cache: bool = True, refresh: bool = False) -> AppCatalog:
        """Discover installed applications across all enabled sources safely."""
        with self._lock:
            if (
                use_cache
                and not refresh
                and self._cached_catalog is not None
                and (time.monotonic() - self._cached_at) < self._cache_ttl_seconds
            ):
                return self._cached_catalog

        t0 = time.perf_counter()
        raw_candidates: list[CatalogEntry] = []
        rejected: list[RejectedEntry] = []
        errors: list[str] = []
        by_source: dict[str, int] = {src: 0 for src in SOURCE_PRIORITIES}

        # 1. Core Builtin (Chrome, Notepad, Calculator)
        for _app_id, disp_name, paths, aliases in self._core_provider():
            found = next((p for p in paths if self._safe_exists(p)), None)
            if found is None:
                rejected.append(RejectedEntry(SOURCE_CORE_BUILTIN, disp_name, str(paths[0]) if paths else "", "missing_executable"))
                continue
            by_source[SOURCE_CORE_BUILTIN] += 1
            raw_candidates.append(
                CatalogEntry(
                    app_id=_canonical_exe_key(found),
                    display_name=disp_name,
                    executable_path=found,
                    shortcut_path=None,
                    aumid=None,
                    source=SOURCE_CORE_BUILTIN,
                    sources_seen=(SOURCE_CORE_BUILTIN,),
                    aliases=tuple(dict.fromkeys([*aliases, *generate_aliases(disp_name, found)])),
                    launch_method="executable",
                    launch_args=(),
                    priority=SOURCE_PRIORITIES[SOURCE_CORE_BUILTIN],
                )
            )

        # 2. Curated System Applications
        for _sys_id, disp_name, paths, aliases in self._system_provider():
            found = next((p for p in paths if self._safe_exists(p)), None)
            if found is None:
                rejected.append(RejectedEntry(SOURCE_SYSTEM_CURATED, disp_name, str(paths[0]) if paths else "", "missing_system_binary"))
                continue
            by_source[SOURCE_SYSTEM_CURATED] += 1
            raw_candidates.append(
                CatalogEntry(
                    app_id=_canonical_exe_key(found),
                    display_name=disp_name,
                    executable_path=found,
                    shortcut_path=None,
                    aumid=None,
                    source=SOURCE_SYSTEM_CURATED,
                    sources_seen=(SOURCE_SYSTEM_CURATED,),
                    aliases=tuple(dict.fromkeys([*aliases, *generate_aliases(disp_name, found)])),
                    launch_method="executable",
                    launch_args=(),
                    priority=SOURCE_PRIORITIES[SOURCE_SYSTEM_CURATED],
                )
            )

        # 3. FOLDERID_AppsFolder COM enumeration
        af_items, af_errors = (self._apps_folder_scanner or enumerate_apps_folder_com)()
        errors.extend(af_errors)
        for item in af_items:
            entry, rej = self._validate_apps_folder_item(item)
            if rej is not None:
                rejected.append(rej)
            elif entry is not None:
                by_source[SOURCE_APPS_FOLDER] += 1
                raw_candidates.append(entry)

        # 4. Start Menu .lnk Shortcuts
        sm_items, sm_errors = (self._start_menu_scanner or scan_start_menu)()
        errors.extend(sm_errors)
        for src_label, info in sm_items:
            entry, rej = self._validate_shortcut_item(src_label, info)
            if rej is not None:
                rejected.append(rej)
            elif entry is not None:
                by_source[src_label] = by_source.get(src_label, 0) + 1
                raw_candidates.append(entry)

        # 5. Registry App Paths (HKCU + HKLM)
        reg_items, reg_errors = (self._app_paths_scanner or scan_registry_app_paths)()
        errors.extend(reg_errors)
        for reg_item in reg_items:
            entry, rej = self._validate_registry_item(reg_item)
            if rej is not None:
                rejected.append(rej)
            elif entry is not None:
                by_source[reg_item.hive_label] = by_source.get(reg_item.hive_label, 0) + 1
                raw_candidates.append(entry)

        # Deduplicate by canonical app_id while tracking merge count
        merged_by_id: dict[str, CatalogEntry] = {}
        duplicates_merged = 0
        for candidate in raw_candidates:
            existing = merged_by_id.get(candidate.app_id)
            if existing is None:
                merged_by_id[candidate.app_id] = candidate
            else:
                duplicates_merged += 1
                merged_by_id[candidate.app_id] = _merge_entry(existing, candidate)

        final_entries = tuple(
            sorted(merged_by_id.values(), key=lambda e: (-e.priority, e.display_name.lower(), e.app_id))
        )

        # Build alias index retaining ALL distinct entries so collisions stay explicitly ambiguous.
        alias_map: dict[str, list[CatalogEntry]] = {}
        for entry in final_entries:
            for alias in entry.aliases:
                bucket = alias_map.setdefault(alias, [])
                if all(existing.app_id != entry.app_id for existing in bucket):
                    bucket.append(entry)

        # Register scoped disambiguation aliases (e.g., 'vs code user', 'vs code system install')
        # when multiple genuine installations share an alias with distinct scopes.
        scoped_additions: dict[str, list[CatalogEntry]] = {}
        for alias, bucket in alias_map.items():
            if len(bucket) <= 1:
                continue
            scopes_present = {describe_install_scope(e) for e in bucket}
            if len(scopes_present - {None}) <= 1:
                continue
            for entry in bucket:
                scope = describe_install_scope(entry)
                if not scope:
                    continue
                for suffix in (scope, f"{scope} install"):
                    scoped_alias = f"{alias} {suffix}".strip()
                    if scoped_alias in alias_map:
                        continue
                    s_bucket = scoped_additions.setdefault(scoped_alias, [])
                    if all(existing.app_id != entry.app_id for existing in s_bucket):
                        s_bucket.append(entry)

        for scoped_alias, s_bucket in scoped_additions.items():
            alias_map[scoped_alias] = s_bucket

        frozen_aliases: dict[str, tuple[CatalogEntry, ...]] = {
            alias: tuple(matches) for alias, matches in sorted(alias_map.items())
        }
        ambiguous_count = sum(1 for matches in frozen_aliases.values() if len(matches) > 1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        catalog = AppCatalog(
            entries=final_entries,
            alias_index=frozen_aliases,
            rejected_entries=tuple(rejected),
            stats=DiscoveryStats(
                by_source=by_source,
                total_raw_candidates=len(raw_candidates),
                total_catalog_entries=len(final_entries),
                duplicates_merged=duplicates_merged,
                rejected_count=len(rejected),
                ambiguous_alias_count=ambiguous_count,
                elapsed_ms=elapsed_ms,
                errors=tuple(errors),
            ),
        )

        with self._lock:
            self._cached_catalog = catalog
            self._cached_at = time.monotonic()

        return catalog

    def _safe_exists(self, path: Path) -> bool:
        if is_protected_windowsapps_path(str(path)):
            return False
        try:
            return bool(self._file_exists_fn(path))
        except OSError:
            return False

    def _validate_apps_folder_item(
        self, item: RawAppsFolderItem
    ) -> tuple[CatalogEntry | None, RejectedEntry | None]:
        disp = item.display_name.strip()
        aumid = item.aumid.strip()
        targ = item.target_path.strip()

        blocked_reason = _is_blocked_display_name(disp)
        if blocked_reason is not None:
            return None, RejectedEntry(SOURCE_APPS_FOLDER, disp, aumid or targ, blocked_reason)

        if not is_valid_aumid(aumid):
            return None, RejectedEntry(SOURCE_APPS_FOLDER, disp, aumid or targ, "invalid_or_url_aumid")

        low_aumid = aumid.lower()
        if low_aumid in CORE_SHADOWED_AUMIDS or low_aumid in SYSTEM_SHADOWED_AUMIDS:
            return None, RejectedEntry(SOURCE_APPS_FOLDER, disp, aumid, "shadowed_by_core_or_system_entry")

        # Packaged Store/MSIX app: always activate natively via AUMID (never inspect WindowsApps directly).
        if is_packaged_msix_aumid(aumid):
            if targ and Path(targ).suffix.lower() not in ("", ".exe"):
                return None, RejectedEntry(SOURCE_APPS_FOLDER, disp, targ, "non_executable_target")
            return (
                CatalogEntry(
                    app_id=_canonical_aumid_key(aumid),
                    display_name=disp,
                    executable_path=None,
                    shortcut_path=None,
                    aumid=aumid,
                    source=SOURCE_APPS_FOLDER,
                    sources_seen=(SOURCE_APPS_FOLDER,),
                    aliases=generate_aliases(disp, None),
                    launch_method="aumid",
                    launch_args=(),
                    priority=SOURCE_PRIORITIES[SOURCE_APPS_FOLDER],
                ),
                None,
            )

        # Desktop app with target path inside AppsFolder
        if targ:
            if is_protected_windowsapps_path(targ):
                return None, RejectedEntry(SOURCE_APPS_FOLDER, disp, targ, "protected_windowsapps_non_msix")
            # Squirrel packaged desktop app (e.g. com.squirrel.Discord.Discord -> Update.exe)
            if low_aumid.startswith("com.squirrel.") and Path(targ).name.lower() == "update.exe":
                update_path = Path(targ)
                if not self._safe_exists(update_path):
                    return None, RejectedEntry(SOURCE_APPS_FOLDER, disp, targ, "missing_squirrel_updater")
                squirrel_parts = aumid.split(".")
                app_token = squirrel_parts[-1] if len(squirrel_parts) >= 3 else disp
                return (
                    CatalogEntry(
                        app_id=_canonical_squirrel_key(update_path, app_token),
                        display_name=disp,
                        executable_path=update_path,
                        shortcut_path=None,
                        aumid=aumid,
                        source=SOURCE_APPS_FOLDER,
                        sources_seen=(SOURCE_APPS_FOLDER,),
                        aliases=generate_aliases(disp, None),
                        launch_method="aumid",
                        launch_args=(),
                        priority=SOURCE_PRIORITIES[SOURCE_APPS_FOLDER],
                    ),
                    None,
                )

            exe_path, reason = validate_exe_path(targ, file_exists_fn=self._file_exists_fn)
            if exe_path is None:
                return None, RejectedEntry(SOURCE_APPS_FOLDER, disp, targ, reason or "invalid_target")

            return (
                CatalogEntry(
                    app_id=_canonical_exe_key(exe_path),
                    display_name=disp,
                    executable_path=exe_path,
                    shortcut_path=None,
                    aumid=aumid,
                    source=SOURCE_APPS_FOLDER,
                    sources_seen=(SOURCE_APPS_FOLDER,),
                    aliases=generate_aliases(disp, exe_path),
                    launch_method="executable",
                    launch_args=(),
                    priority=SOURCE_PRIORITIES[SOURCE_APPS_FOLDER],
                ),
                None,
            )

        # Target-less non-MSIX shell entry (e.g. Microsoft.Windows.RemoteDesktop or Desktop AUMID)
        return (
            CatalogEntry(
                app_id=_canonical_aumid_key(aumid),
                display_name=disp,
                executable_path=None,
                shortcut_path=None,
                aumid=aumid,
                source=SOURCE_APPS_FOLDER,
                sources_seen=(SOURCE_APPS_FOLDER,),
                aliases=generate_aliases(disp, None),
                launch_method="aumid",
                launch_args=(),
                priority=SOURCE_PRIORITIES[SOURCE_APPS_FOLDER],
            ),
            None,
        )

    def _validate_shortcut_item(
        self, src_label: str, info: RawShortcutInfo
    ) -> tuple[CatalogEntry | None, RejectedEntry | None]:
        disp = info.display_name.strip() or info.shortcut_path.stem
        if info.error:
            return None, RejectedEntry(src_label, disp, str(info.shortcut_path), f"shortcut_read_error:{info.error}")

        blocked_reason = _is_blocked_display_name(disp)
        if blocked_reason is not None:
            return None, RejectedEntry(src_label, disp, info.target_path or str(info.shortcut_path), blocked_reason)

        exe_path, reason = validate_exe_path(
            info.target_path,
            allow_squirrel_updater=True,
            file_exists_fn=self._file_exists_fn,
        )
        if exe_path is None:
            return None, RejectedEntry(src_label, disp, info.target_path or str(info.shortcut_path), reason or "invalid_target")

        safe_args, arg_err = validate_shortcut_arguments(
            exe_path, info.arguments, file_exists_fn=self._file_exists_fn
        )
        if arg_err is not None:
            return None, RejectedEntry(src_label, disp, f"{exe_path} {info.arguments}", arg_err)

        # Preserve Squirrel target identity separately from Update.exe itself so AppsFolder & Start Menu merge
        app_id = _canonical_exe_key(exe_path)
        if exe_path.name.lower() == "update.exe" and len(safe_args) == 2 and safe_args[0] == "--processStart":
            app_id = _canonical_squirrel_key(exe_path, safe_args[1])

        return (
            CatalogEntry(
                app_id=app_id,
                display_name=disp,
                executable_path=exe_path,
                shortcut_path=info.shortcut_path,
                aumid=None,
                source=src_label,
                sources_seen=(src_label,),
                aliases=generate_aliases(disp, exe_path),
                launch_method="executable",
                launch_args=safe_args,
                priority=SOURCE_PRIORITIES.get(src_label, 50),
            ),
            None,
        )

    def _validate_registry_item(
        self, reg_item: RawRegistryAppPath
    ) -> tuple[CatalogEntry | None, RejectedEntry | None]:
        disp = Path(reg_item.key_name).stem.strip() or reg_item.key_name
        blocked_reason = _is_blocked_display_name(disp)
        if blocked_reason is not None:
            return None, RejectedEntry(reg_item.hive_label, disp, reg_item.raw_value, blocked_reason)

        exe_path, reason = validate_exe_path(
            reg_item.raw_value,
            allow_squirrel_updater=False,
            file_exists_fn=self._file_exists_fn,
        )
        if exe_path is None:
            return None, RejectedEntry(reg_item.hive_label, disp, reg_item.raw_value, reason or "invalid_registry_target")

        friendly = _friendly_name_from_app_path(reg_item.key_name, exe_path)
        return (
            CatalogEntry(
                app_id=_canonical_exe_key(exe_path),
                display_name=friendly,
                executable_path=exe_path,
                shortcut_path=None,
                aumid=None,
                source=reg_item.hive_label,
                sources_seen=(reg_item.hive_label,),
                aliases=generate_aliases(friendly, exe_path),
                launch_method="executable",
                launch_args=(),
                priority=SOURCE_PRIORITIES.get(reg_item.hive_label, 40),
            ),
            None,
        )


_DEFAULT_ENGINE = AppDiscoveryEngine()


def discover_applications(*, use_cache: bool = True, refresh: bool = False) -> AppCatalog:
    """Discover installed Windows applications using the shared default engine."""
    return _DEFAULT_ENGINE.discover(use_cache=use_cache, refresh=refresh)


def clear_discovery_cache() -> None:
    """Clear the cached discovery catalog."""
    _DEFAULT_ENGINE.clear_cache()
