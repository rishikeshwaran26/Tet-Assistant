from pathlib import Path
import queue
import sys
import tempfile
import threading
import unittest

import numpy as np
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app_discovery import (
    AppDiscoveryEngine,
    AppCatalog,
    CatalogEntry,
    DiscoveryStats,
    RawAppsFolderItem,
    RawShortcutInfo,
    SOURCE_APPS_FOLDER,
    SOURCE_START_MENU_COMMON,
)
from command_executor import (
    AppTarget,
    CommandExecutor,
    normalize_command_text,
)
from tet import TetAssistant
from ui.tet_ui import TetUI
from wake_detector import SpeechSegment
from whisper_loader import COMMAND_INITIAL_PROMPT
from window_controller import (
    SW_MAXIMIZE,
    SW_MINIMIZE,
    SW_RESTORE,
    SW_SHOWMINNOACTIVE,
    WindowController,
    WindowInfo,
)


def _touch_exe(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"MZ")
    return path


def _build_mock_catalog(root: Path) -> tuple[AppCatalog, dict[str, Path]]:
    paths = {
        "chrome": _touch_exe(root / "Google" / "Chrome" / "Application" / "chrome.exe"),
        "notepad": _touch_exe(root / "Windows" / "System32" / "notepad.exe"),
        "calc": _touch_exe(root / "Windows" / "System32" / "calc.exe"),
        "explorer": _touch_exe(root / "Windows" / "explorer.exe"),
        "vlc": _touch_exe(root / "VideoLAN" / "VLC" / "vlc.exe"),
        "vscode_user": _touch_exe(root / "Users" / "Code" / "Code.exe"),
        "vscode_sys": _touch_exe(root / "ProgramFiles" / "Code" / "Code.exe"),
    }
    engine = AppDiscoveryEngine(
        core_provider=lambda: [
            ("core:chrome", "Google Chrome", (paths["chrome"],), ("chrome", "google chrome")),
            ("core:notepad", "Notepad", (paths["notepad"],), ("notepad",)),
            ("core:calculator", "Calculator", (paths["calc"],), ("calculator", "calc")),
        ],
        system_provider=lambda: [
            ("system:explorer", "File Explorer", (paths["explorer"],), ("file explorer", "explorer")),
        ],
        apps_folder_scanner=lambda: (
            [
                RawAppsFolderItem("WhatsApp", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App", ""),
                RawAppsFolderItem("Firefox", "Mozilla.Firefox_n80bbvh6b1yt2!App", ""),
                RawAppsFolderItem("Settings", "windows.immersivecontrolpanel_cw5n1h2txyewy!microsoft.windows.immersivecontrolpanel", ""),
                RawAppsFolderItem("Terminal", "Microsoft.WindowsTerminal_8wekyb3d8bbwe!App", ""),
                RawAppsFolderItem("Paint", "Microsoft.Paint_8wekyb3d8bbwe!App", ""),
                RawAppsFolderItem("Snipping Tool", "Microsoft.ScreenSketch_8wekyb3d8bbwe!App", ""),
                RawAppsFolderItem("VLC media player", r"{6D809377}\VLC\vlc.exe", str(paths["vlc"])),
                RawAppsFolderItem("Visual Studio Code", "Microsoft.VisualStudioCode", str(paths["vscode_user"])),
                RawAppsFolderItem("Photos", "Microsoft.Windows.Photos_8wekyb3d8bbwe!App", ""),
                RawAppsFolderItem("Photos", "Microsoft.OneDrive.Photos_8wekyb3d8bbwe!OneDrive.App", ""),
            ],
            [],
        ),
        start_menu_scanner=lambda: (
            [
                (
                    SOURCE_START_MENU_COMMON,
                    RawShortcutInfo(root / "Visual Studio Code.lnk", "Visual Studio Code", str(paths["vscode_sys"]), ""),
                ),
            ],
            [],
        ),
        app_paths_scanner=lambda: ([], []),
    )
    return engine.discover(use_cache=False), paths


class _FakeUI:
    def __init__(self):
        self.states = []
        self.audio_levels = []
        self.activation_progress = []
        self.quit_requested = _DummySignal()

    def set_state(self, state: str):
        self.states.append(state)

    def set_audio_level(self, level: float):
        self.audio_levels.append(level)

    def set_activation_progress(self, progress: float):
        self.activation_progress.append(progress)


class _DummySignal:
    def connect(self, _fn):
        pass


class _FakeHotkeyMonitor:
    def start(self):
        pass

    def stop(self):
        pass

    def set_enabled(self, _enabled: bool):
        pass

    @property
    def holding_changed(self):
        return _DummySignal()

    @property
    def hold_progress(self):
        return _DummySignal()

    @property
    def activated(self):
        return _DummySignal()


class CommandExecutorTests(unittest.TestCase):
    def setUp(self):
        self.popen_calls = []

        def fake_popen(args, **kwargs):
            self.popen_calls.append((args, kwargs))
            return object()

        self.window_controller = WindowController(
            window_enumerator=lambda: [],
            post_close_fn=lambda _hwnd: False,
            current_pid_fn=lambda: 9999,
        )
        self.executor = CommandExecutor(
            popen_fn=fake_popen,
            window_controller=self.window_controller,
        )

    def test_normalization(self):
        from command_executor import parse_close_command, parse_launch_command, parse_window_command

        self.assertEqual(normalize_command_text("Open Chrome."), "open chrome")
        self.assertEqual(normalize_command_text("  Please, open   Notepad now! "), "open notepad")
        self.assertEqual(normalize_command_text("Can you open calculator, please?"), "open calculator")
        self.assertEqual(normalize_command_text("   "), "")
        self.assertEqual(parse_launch_command("Launch   Firefox!"), ("launch", "firefox", "launch firefox"))
        self.assertEqual(parse_launch_command("Start WhatsApp."), ("start", "whatsapp", "start whatsapp"))
        self.assertEqual(parse_launch_command("Run File Explorer now"), ("run", "file explorer", "run file explorer"))
        self.assertEqual(parse_launch_command("Close Chrome"), (None, "", "close chrome"))
        self.assertEqual(parse_close_command("Close Chrome."), ("close", "chrome", "close chrome"))
        self.assertEqual(parse_close_command("Exit Notepad now!"), ("exit", "notepad", "exit notepad"))
        self.assertEqual(parse_close_command("Open Chrome"), (None, "", "open chrome"))
        self.assertEqual(parse_window_command("Please minimize Chrome now."), ("minimize", "minimize", "chrome", "minimize chrome"))
        self.assertEqual(parse_window_command("Maximise VS Code"), ("maximize", "maximise", "vs code", "maximise vs code"))
        self.assertEqual(parse_window_command("Restore Notepad!"), ("restore", "restore", "notepad", "restore notepad"))
        self.assertEqual(parse_window_command("Switch to Chrome."), ("switch", "switch to", "chrome", "switch to chrome"))
        self.assertEqual(parse_window_command("Switch Chrome"), (None, None, "", "switch chrome"))
        chrome_target = self.executor.match("open chrome")
        self.assertIsNotNone(chrome_target)
        self.assertEqual(chrome_target.name, "chrome")

    def test_command_initial_prompt_includes_target_app_vocabulary_cleanly(self):
        for expected in (
            "Chrome",
            "Notepad",
            "Calculator",
            "VLC",
            "WhatsApp",
            "Visual Studio Code",
            "VS Code",
            "Minimize",
            "Maximize",
            "Restore",
            "Switch to",
            "Show desktops",
            "Show Task View",
            "Switch to desktop",
            "Next desktop",
            "Previous desktop",
        ):
            self.assertIn(expected, COMMAND_INITIAL_PROMPT)

    def test_supported_commands_execute_with_shell_false(self):
        for phrase, expected_name in (
            ("Open Chrome.", "chrome"),
            ("open google chrome", "chrome"),
            ("Open Notepad.", "notepad"),
            ("Open Calculator!", "calculator"),
        ):
            self.popen_calls.clear()
            result = self.executor.execute(phrase)
            self.assertTrue(result.matched, phrase)
            self.assertTrue(result.executed, f"{phrase} failed: {result}")
            self.assertEqual(result.command_name, expected_name)
            self.assertIsNone(result.error)
            self.assertEqual(len(self.popen_calls), 1)
            args, kwargs = self.popen_calls[0]
            self.assertEqual(len(args), 1)
            self.assertTrue(Path(args[0]).is_file())
            self.assertIs(kwargs["shell"], False)

    def test_unknown_commands_are_rejected(self):
        for phrase in (
            "what time is it",
            "open nonexistent imaginary app",
            "close nonexistent imaginary app",
            "kill chrome",
            "terminate notepad",
            "uninstall firefox",
            "open chrome and also notepad",
            "close chrome and notepad",
            "delete all files",
            "chrome",
            "",
        ):
            result = self.executor.execute(phrase)
            self.assertFalse(result.matched, phrase)
            self.assertFalse(result.executed, phrase)
            self.assertIsNone(result.command_name)
            self.assertEqual(len(self.popen_calls), 0)

    def test_voice_close_and_exit_commands_via_catalog_and_window_controller(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog, paths = _build_mock_catalog(Path(tmp))
            open_windows = [
                WindowInfo(10, 1001, "notes.txt - Notepad", "Notepad", str(paths["notepad"]), "notepad.exe"),
                WindowInfo(11, 1002, "New Tab - Google Chrome", "Chrome_WidgetWin_1", str(paths["chrome"]), "chrome.exe"),
                WindowInfo(12, 1003, "VLC media player", "QtQWindowIcon", str(paths["vlc"]), "vlc.exe"),
                WindowInfo(
                    13,
                    1004,
                    "WhatsApp",
                    "WinUIDesktopWin32WindowClass",
                    r"C:\Program Files\WindowsApps\5319275A.WhatsAppDesktop_1.0_x64__cv1g1gvanyjgm\WhatsApp.exe",
                    "whatsapp.exe",
                    aumid="5319275a.whatsappdesktop_cv1g1gvanyjgm!app",
                    package_family_name="5319275a.whatsappdesktop_cv1g1gvanyjgm",
                ),
                WindowInfo(14, 1005, "workspace - Visual Studio Code", "Chrome_WidgetWin_1", str(paths["vscode_user"]), "code.exe"),
                WindowInfo(
                    15,
                    1006,
                    "Mozilla Firefox",
                    "MozillaWindowClass",
                    r"C:\Program Files\WindowsApps\Mozilla.Firefox_1.0_x64__n80bbvh6b1yt2\firefox.exe",
                    "firefox.exe",
                    aumid="mozilla.firefox_n80bbvh6b1yt2!app",
                    package_family_name="mozilla.firefox_n80bbvh6b1yt2",
                ),
                WindowInfo(
                    16,
                    4000,
                    "Calculator",
                    "ApplicationFrameWindow",
                    r"C:\Windows\System32\ApplicationFrameHost.exe",
                    "applicationframehost.exe",
                    child_exe_names=("calculatorapp.exe",),
                    child_aumids=("microsoft.windowscalculator_8wekyb3d8bbwe!app",),
                    child_package_families=("microsoft.windowscalculator_8wekyb3d8bbwe",),
                ),
                WindowInfo(17, 1007, "Tet", "QtQWindow", r"C:\Python314\python.exe", "python.exe"),
                WindowInfo(18, 1008, "File Explorer", "CabinetWClass", str(paths["explorer"]), "explorer.exe"),
            ]
            posted_closes: list[int] = []

            executor = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda *a, **kw: self.fail("Launch Popen must not be called for close commands"),
                window_controller=WindowController(
                    window_enumerator=lambda: open_windows,
                    post_close_fn=lambda hwnd: (posted_closes.append(hwnd) or True),
                    current_pid_fn=lambda: 1007,
                ),
            )

            close_cases = (
                ("Close Notepad.", 10, "notepad"),
                ("Close Chrome.", 11, "chrome"),
                ("Close VLC.", 12, "vlc media player"),
                ("Exit V.L.C.", 12, "vlc media player"),
                ("Close WhatsApp.", 13, "whatsapp"),
                ("Exit What's App.", 13, "whatsapp"),
                ("Close Visual Studio Code.", 14, "visual studio code"),
                ("Close VS Code.", 14, "visual studio code"),
                ("Close Firefox.", 15, "firefox"),
                ("Close Calculator.", 16, "calculator"),
            )
            for phrase, expected_hwnd, expected_cmd in close_cases:
                posted_closes.clear()
                res = executor.execute(phrase)
                self.assertTrue(res.matched, phrase)
                self.assertTrue(res.executed, f"{phrase}: {res}")
                self.assertEqual(res.action, "close")
                self.assertEqual(res.launch_method, "wm_close")
                self.assertEqual(res.command_name, expected_cmd)
                self.assertEqual(posted_closes, [expected_hwnd], phrase)

            # Not-open app reports cleanly without crashing
            posted_closes.clear()
            paint_res = executor.execute("Close Paint.")
            self.assertTrue(paint_res.matched)
            self.assertFalse(paint_res.executed)
            self.assertIsNone(paint_res.error)
            self.assertIn("not currently open", paint_res.message.lower())
            self.assertEqual(posted_closes, [])

            # Protected OS apps (File Explorer / Settings) cannot be closed
            exp_res = executor.execute("Close File Explorer.")
            self.assertTrue(exp_res.matched)
            self.assertFalse(exp_res.executed)
            self.assertIn("Protected", exp_res.error or "")
            self.assertEqual(posted_closes, [])

            # Ambiguous multi-window case asks user instead of closing arbitrarily
            open_windows.append(
                WindowInfo(19, 1009, "draft.txt - Notepad", "Notepad", str(paths["notepad"]), "notepad.exe")
            )
            ambig_res = executor.execute("Close Notepad.")
            self.assertTrue(ambig_res.matched)
            self.assertFalse(ambig_res.executed)
            self.assertTrue(ambig_res.ambiguous)
            self.assertEqual(len(ambig_res.candidates), 2)
            self.assertEqual(posted_closes, [])

    def test_voice_minimize_maximize_restore_and_switch_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog, paths = _build_mock_catalog(Path(tmp))
            open_windows = [
                WindowInfo(20, 2001, "Tab - Google Chrome", "Chrome_WidgetWin_1", str(paths["chrome"]), "chrome.exe"),
                WindowInfo(21, 2002, "notes.txt - Notepad", "Notepad", str(paths["notepad"]), "notepad.exe", is_minimized=True),
                WindowInfo(22, 2003, "workspace - Visual Studio Code", "Chrome_WidgetWin_1", str(paths["vscode_user"]), "code.exe", is_maximized=True),
                WindowInfo(
                    23, 2004, "WhatsApp", "WinUIDesktopWin32WindowClass",
                    r"C:\Program Files\WindowsApps\5319275A.WhatsAppDesktop_1.0_x64__cv1g1gvanyjgm\WhatsApp.exe",
                    "whatsapp.exe",
                    aumid="5319275a.whatsappdesktop_cv1g1gvanyjgm!app",
                    package_family_name="5319275a.whatsappdesktop_cv1g1gvanyjgm",
                ),
            ]
            actions_log: list[tuple[str, int, int]] = []
            fg_state = {"hwnd": 20}

            executor = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda *a, **kw: self.fail("Popen must not run on window management commands"),
                window_controller=WindowController(
                    window_enumerator=lambda: open_windows,
                    show_window_fn=lambda hwnd, cmd: (actions_log.append(("show", hwnd, cmd)) or True),
                    focus_window_fn=lambda hwnd: (actions_log.append(("focus", hwnd, 0)) or (True, None)),
                    foreground_window_fn=lambda: fg_state["hwnd"],
                    current_pid_fn=lambda: 9999,
                ),
            )

            # Minimize active Chrome -> SW_MINIMIZE
            res_min = executor.execute("Minimize Chrome.")
            self.assertTrue(res_min.matched)
            self.assertTrue(res_min.executed)
            self.assertEqual(res_min.action, "minimize")
            self.assertEqual(actions_log, [("show", 20, SW_MINIMIZE)])

            # Maximize WhatsApp -> SW_MAXIMIZE
            actions_log.clear()
            res_max = executor.execute("Maximize WhatsApp.")
            self.assertTrue(res_max.executed)
            self.assertEqual(res_max.action, "maximize")
            self.assertEqual(actions_log, [("show", 23, SW_MAXIMIZE)])

            # Restore already-maximized VS Code (via dual-install alias resolution) -> SW_RESTORE
            actions_log.clear()
            res_rest = executor.execute("Restore V.S. Code.")
            self.assertTrue(res_rest.executed)
            self.assertEqual(res_rest.action, "restore")
            self.assertEqual(actions_log, [("show", 22, SW_RESTORE)])

            # Switch to minimized Notepad -> SW_RESTORE before focus
            actions_log.clear()
            res_sw_np = executor.execute("Switch to Notepad.")
            self.assertTrue(res_sw_np.executed)
            self.assertEqual(res_sw_np.action, "switch")
            self.assertEqual(actions_log, [("show", 21, SW_RESTORE), ("focus", 21, 0)])

            # Switch to already-maximized background VS Code -> no SW_RESTORE
            actions_log.clear()
            res_sw_vs = executor.execute("Switch to Visual Studio Code.")
            self.assertTrue(res_sw_vs.executed)
            self.assertEqual(actions_log, [("focus", 22, 0)])

            # "Minimize all windows" is explicitly NOT implemented / deferred
            actions_log.clear()
            for bulk in ("Minimize all windows.", "Minimize everything", "Minimize all"):
                bulk_res = executor.execute(bulk)
                self.assertFalse(bulk_res.matched, bulk)
                self.assertFalse(bulk_res.executed, bulk)
            self.assertEqual(actions_log, [])

            # Multi-window ambiguity refuses switch/minimize cleanly
            open_windows.append(
                WindowInfo(24, 2001, "Docs - Google Chrome", "Chrome_WidgetWin_1", str(paths["chrome"]), "chrome.exe")
            )
            ambig_sw = executor.execute("Switch to Chrome.")
            self.assertTrue(ambig_sw.matched)
            self.assertFalse(ambig_sw.executed)
            self.assertTrue(ambig_sw.ambiguous)
            self.assertEqual(len(ambig_sw.candidates), 2)
            self.assertEqual(actions_log, [])

            # Not open -> clean non-error message
            not_open = executor.execute("Minimize VLC.")
            self.assertTrue(not_open.matched)
            self.assertFalse(not_open.executed)
            self.assertIsNone(not_open.error)
            self.assertIn("not currently open", not_open.message.lower())

    def test_universal_catalog_verbs_aliases_and_dual_launch_backends(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_catalog, paths = _build_mock_catalog(Path(tmp))
            single_entries = tuple(
                e for e in raw_catalog.entries if e.executable_path != paths["vscode_sys"]
            )
            vscode_user_entry = next(
                e for e in single_entries if e.executable_path == paths["vscode_user"]
            )
            alias_idx = dict(raw_catalog.alias_index)
            for k in ("visual studio code", "vs code", "vscode"):
                alias_idx[k] = (vscode_user_entry,)
            catalog = type(raw_catalog)(
                entries=single_entries,
                alias_index=alias_idx,
                rejected_entries=raw_catalog.rejected_entries,
                stats=raw_catalog.stats,
            )
            popen_calls = []
            aumid_calls = []

            executor = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kwargs: (popen_calls.append((args, kwargs)) or object()),
                aumid_activator_fn=lambda aumid, args=None: (aumid_calls.append((aumid, args)) or 1234),
            )

            # Executable verbs & aliases (open / launch / start / run)
            exe_cases = (
                ("Open Chrome.", paths["chrome"], "chrome"),
                ("Launch VLC.", paths["vlc"], "vlc media player"),
                ("Start File Explorer.", paths["explorer"], "file explorer"),
                ("Run Notepad now.", paths["notepad"], "notepad"),
                ("Please launch the Calculator!", paths["calc"], "calculator"),
                ("Launch V.L.C.", paths["vlc"], "vlc media player"),
            )
            for phrase, expected_exe, expected_cmd in exe_cases:
                popen_calls.clear()
                aumid_calls.clear()
                res = executor.execute(phrase)
                self.assertTrue(res.matched, phrase)
                self.assertTrue(res.executed, f"{phrase}: {res}")
                self.assertEqual(res.launch_method, "executable")
                self.assertEqual(res.command_name, expected_cmd)
                self.assertEqual(len(popen_calls), 1)
                self.assertEqual(len(aumid_calls), 0)
                self.assertEqual(popen_calls[0][0], [str(expected_exe)])
                self.assertIs(popen_calls[0][1]["shell"], False)

            # Packaged Windows apps via validated AUMID activation
            aumid_cases = (
                ("Launch Firefox.", "Mozilla.Firefox_n80bbvh6b1yt2!App"),
                ("Start WhatsApp.", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"),
                ("Start up WhatsApp.", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"),
                ("Open What's App.", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"),
                ("Open Settings.", "windows.immersivecontrolpanel_cw5n1h2txyewy!microsoft.windows.immersivecontrolpanel"),
                ("Run Terminal.", "Microsoft.WindowsTerminal_8wekyb3d8bbwe!App"),
                ("Open Paint.", "Microsoft.Paint_8wekyb3d8bbwe!App"),
                ("Open Snipping Tool.", "Microsoft.ScreenSketch_8wekyb3d8bbwe!App"),
            )
            for phrase, expected_aumid in aumid_cases:
                popen_calls.clear()
                aumid_calls.clear()
                res = executor.execute(phrase)
                self.assertTrue(res.matched, phrase)
                self.assertTrue(res.executed, f"{phrase}: {res}")
                self.assertEqual(res.launch_method, "aumid")
                self.assertEqual(len(popen_calls), 0)
                self.assertEqual(aumid_calls, [(expected_aumid, None)])

    def test_ambiguous_application_names_refuse_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog, _paths = _build_mock_catalog(Path(tmp))
            popen_calls = []
            aumid_calls = []
            executor = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kwargs: (popen_calls.append((args, kwargs)) or object()),
                aumid_activator_fn=lambda aumid, args=None: (aumid_calls.append((aumid, args)) or 1234),
            )

            for phrase in ("Open VS Code.", "Open Visual Studio Code.", "Open V.S. Code.", "Open Photos."):
                res = executor.execute(phrase)
                self.assertTrue(res.matched, phrase)
                self.assertFalse(res.executed, phrase)
                self.assertTrue(res.ambiguous, phrase)
                self.assertEqual(res.error, "Ambiguous application name")
                self.assertGreaterEqual(len(res.candidates), 2)
                self.assertIn("specify", res.message.lower())
                self.assertEqual(len(popen_calls), 0)
                self.assertEqual(len(aumid_calls), 0)

    def test_unsafe_catalog_entries_and_activation_failures_handled_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmd_exe = _touch_exe(root / "cmd.exe")
            ps_exe = _touch_exe(root / "powershell.exe")
            uninst_exe = _touch_exe(root / "uninstall.exe")
            good_exe = _touch_exe(root / "app.exe")

            unsafe_entries = (
                CatalogEntry("e1", "Bad Cmd", cmd_exe, None, None, SOURCE_APPS_FOLDER, (SOURCE_APPS_FOLDER,), ("badcmd",), "executable"),
                CatalogEntry("e2", "Bad PowerShell", ps_exe, None, None, SOURCE_APPS_FOLDER, (SOURCE_APPS_FOLDER,), ("badps",), "executable"),
                CatalogEntry("e3", "Uninstall App", uninst_exe, None, None, SOURCE_APPS_FOLDER, (SOURCE_APPS_FOLDER,), ("baduninst",), "executable"),
                CatalogEntry("e4", "Bad Args", good_exe, None, None, SOURCE_APPS_FOLDER, (SOURCE_APPS_FOLDER,), ("badargs",), "executable", ("/c", "calc.exe")),
                CatalogEntry("e5", "Bad URL", None, None, "https://evil.example", SOURCE_APPS_FOLDER, (SOURCE_APPS_FOLDER,), ("badurl",), "aumid"),
                CatalogEntry("e6", "Protected Stub", Path(r"C:\Program Files\WindowsApps\App\stub.exe"), None, None, SOURCE_APPS_FOLDER, (SOURCE_APPS_FOLDER,), ("badstub",), "executable"),
                CatalogEntry("e7", "Good Store", None, None, "Vendor.App_1234567890abc!App", SOURCE_APPS_FOLDER, (SOURCE_APPS_FOLDER,), ("goodstore",), "aumid"),
            )
            alias_index = {entry.aliases[0]: (entry,) for entry in unsafe_entries}
            custom_catalog = AppCatalog(
                entries=unsafe_entries,
                alias_index=alias_index,
                rejected_entries=(),
                stats=DiscoveryStats({}, len(unsafe_entries), len(unsafe_entries), 0, 0, 0, 0.0),
            )

            popen_calls = []

            def fail_activate(_aumid, _args=None):
                raise OSError("COM activation failed")

            executor = CommandExecutor(
                catalog=custom_catalog,
                popen_fn=lambda args, **kwargs: (popen_calls.append((args, kwargs)) or object()),
                aumid_activator_fn=fail_activate,
            )

            for alias in ("badcmd", "badps", "baduninst", "badargs", "badurl", "badstub"):
                res = executor.execute(f"open {alias}")
                self.assertTrue(res.matched, alias)
                self.assertFalse(res.executed, alias)
                self.assertIsNotNone(res.error, alias)
                self.assertIn("Unsafe catalog entry", res.error or "")
                self.assertEqual(len(popen_calls), 0)

            # Activation OSError is caught gracefully without crashing
            store_res = executor.execute("launch goodstore")
            self.assertTrue(store_res.matched)
            self.assertFalse(store_res.executed)
            self.assertEqual(store_res.launch_method, "aumid")
            self.assertIn("COM activation failed", store_res.error or "")

            # Missing executable after discovery returns Executable not found
            good_exe.unlink()
            missing_entry = CatalogEntry(
                "e8", "Deleted App", good_exe, None, None, SOURCE_APPS_FOLDER, (SOURCE_APPS_FOLDER,), ("deletedapp",), "executable"
            )
            deleted_catalog = AppCatalog(
                entries=(missing_entry,),
                alias_index={"deletedapp": (missing_entry,)},
                rejected_entries=(),
                stats=DiscoveryStats({}, 1, 1, 0, 0, 0, 0.0),
            )
            del_executor = CommandExecutor(
                catalog=deleted_catalog,
                popen_fn=lambda *a, **kw: self.fail("Popen should not run for missing binary"),
            )
            del_res = del_executor.execute("open deletedapp")
            self.assertTrue(del_res.matched)
            self.assertFalse(del_res.executed)
            self.assertEqual(del_res.error, "Executable not found")

    def test_shell_like_inputs_are_rejected(self):
        for malicious in (
            "open chrome && dir",
            "open chrome &&",
            "open notepad; calc.exe",
            "open notepad;",
            "cmd /c calc.exe",
            "$(whoami)",
            "open calculator | more",
            "open notepad > out.txt",
            "open chrome `whoami`",
        ):
            self.assertEqual(normalize_command_text(malicious), "", malicious)
            result = self.executor.execute(malicious)
            self.assertFalse(result.matched, malicious)
            self.assertFalse(result.executed, malicious)
            self.assertEqual(len(self.popen_calls), 0)

    def test_missing_executable_handled_safely(self):
        missing_target = AppTarget(
            name="chrome",
            display_name="Google Chrome",
            phrases=("open chrome",),
            executable_candidates=(Path(r"C:\nonexistent\chrome.exe"),),
            which_names=("definitely_missing_chrome_bin.exe",),
        )
        executor = CommandExecutor(
            targets=(missing_target,),
            popen_fn=lambda *a, **kw: self.fail("Popen should not run when executable is missing"),
            which_fn=lambda _name: None,
        )
        result = executor.execute("Open Chrome")
        self.assertTrue(result.matched)
        self.assertFalse(result.executed)
        self.assertEqual(result.error, "Executable not found")

    def test_popen_oserror_handled_safely(self):
        def failing_popen(*_args, **_kwargs):
            raise OSError("Access is denied")

        executor = CommandExecutor(popen_fn=failing_popen)
        result = executor.execute("Open Notepad")
        self.assertTrue(result.matched)
        self.assertFalse(result.executed)
        self.assertEqual(result.command_name, "notepad")
        self.assertIn("Access is denied", result.error or "")

    def test_virtual_desktop_commands_dispatch_without_touching_app_windows(self):
        from virtual_desktop_controller import VirtualDesktopController, VirtualDesktopState
        from window_controller import WindowInfo
        import uuid

        d1 = uuid.UUID("00000000-0000-0000-0000-000000000001")
        d2 = uuid.UUID("00000000-0000-0000-0000-000000000002")
        state = {"idx": 1}
        sent_hotkeys: list[str] = []
        aumid_calls: list[tuple[str, str | None]] = []

        def fake_state() -> VirtualDesktopState:
            cur = d1 if state["idx"] == 1 else d2
            return VirtualDesktopState(
                desktop_ids=(d1, d2),
                current_desktop_id=cur,
                current_index=state["idx"],
            )

        def fake_hotkey(hk: str) -> bool:
            sent_hotkeys.append(hk)
            if hk == "next":
                state["idx"] = min(2, state["idx"] + 1)
            elif hk == "previous":
                state["idx"] = max(1, state["idx"] - 1)
            return True

        win_calls: list[tuple[str, int]] = []
        win_ctrl = WindowController(
            window_enumerator=lambda: [
                WindowInfo(
                    hwnd=701,
                    pid=7001,
                    title="Chrome",
                    class_name="Chrome_WidgetWin_1",
                    exe_path=r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                    exe_name="chrome.exe",
                )
            ],
            focus_window_fn=lambda hwnd: (win_calls.append(("focus", hwnd)) or True, None),
        )
        vd_ctrl = VirtualDesktopController(
            state_reader=fake_state,
            hotkey_sender=fake_hotkey,
            sleep_fn=lambda _s: None,
            verify_timeout_s=0.0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            test_catalog, _ = _build_mock_catalog(Path(tmp))
            executor = CommandExecutor(
                catalog=test_catalog,
                popen_fn=lambda args, **kw: self.popen_calls.append((args, kw)),
                aumid_activator_fn=lambda aumid, args: aumid_calls.append((aumid, args)) or 0,
                file_exists_fn=lambda _p: True,
                window_controller=win_ctrl,
                virtual_desktop_controller=vd_ctrl,
            )

            r1 = executor.execute("Show desktops.")
            self.assertTrue(r1.executed)
            self.assertEqual(r1.launch_method, "virtual_desktop")
            self.assertEqual(sent_hotkeys[-1], "task_view")

            r2 = executor.execute("Switch to desktop 2.")
            self.assertTrue(r2.executed)
            self.assertEqual(r2.command_name, "virtual_desktop_2")
            self.assertEqual(sent_hotkeys[-1], "next")

            r3 = executor.execute("Previous desktop.")
            self.assertTrue(r3.executed)
            self.assertEqual(r3.command_name, "virtual_desktop_previous")
            self.assertEqual(sent_hotkeys[-1], "previous")

            r4 = executor.execute("Switch to desktop 5.")
            self.assertTrue(r4.matched)
            self.assertFalse(r4.executed)
            self.assertIn("does not exist", r4.message)

            r5 = executor.execute("Switch to desktop 0.")
            self.assertTrue(r5.matched)
            self.assertFalse(r5.executed)
            self.assertEqual(r5.error, "Invalid virtual desktop number")

            # Confirm zero app window focus calls or launches were triggered by desktop commands
            self.assertEqual(win_calls, [])
            self.assertEqual(self.popen_calls, [])
            self.assertEqual(aumid_calls, [])


class TetAssistantCommandIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(sys.argv)

    def test_strict_two_step_and_no_duplicate_execution(self):
        popen_calls = []

        def fake_popen(args, **kwargs):
            popen_calls.append((args, kwargs))
            return object()

        assistant = TetAssistant(
            ui=_FakeUI(),
            hotkey_monitor=_FakeHotkeyMonitor(),
            command_executor=CommandExecutor(popen_fn=fake_popen),
        )
        assistant._set_state("IDLE")

        # 1. Inline wake phrase + command must ONLY enter LISTENING (strictly two-step)
        transcripts = iter(["Hey Tet, open Chrome.", "Open Chrome."])
        assistant.transcribe_audio = lambda _audio, initial_prompt=None: next(transcripts)

        seg1 = SpeechSegment(1, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1)
        assistant.process_segment(seg1)
        self.assertEqual(assistant.state, "LISTENING")
        self.assertEqual(len(popen_calls), 0)

        # 2. Follow-up spoken command executes once and returns to IDLE
        seg2 = SpeechSegment(2, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1)
        assistant.process_segment(seg2)
        self.assertEqual(assistant.state, "IDLE")
        self.assertEqual(len(popen_calls), 1)
        self.assertIn("chrome.exe", popen_calls[0][0][0].lower())

        # 3. Replaying the same segment_id must NOT re-execute
        assistant._set_state("LISTENING")
        assistant.process_segment(seg2)
        self.assertEqual(len(popen_calls), 1)
        assistant.stop()

    def test_empty_segment_keeps_listening_and_preserves_timeout_clock(self):
        popen_calls = []

        def fake_popen(args, **kwargs):
            popen_calls.append((args, kwargs))
            return object()

        fake_ui = _FakeUI()
        assistant = TetAssistant(
            ui=fake_ui,
            hotkey_monitor=_FakeHotkeyMonitor(),
            command_executor=CommandExecutor(popen_fn=fake_popen),
        )
        assistant._set_state("LISTENING")
        initial_started_at = assistant._listening_started_at
        self.assertIsNotNone(initial_started_at)

        transcripts = iter(["", "Open Notepad.", "What time is it?"])
        assistant.transcribe_audio = lambda _audio, initial_prompt=None: next(transcripts)

        # 1. Empty / unintelligible segment keeps Tet in LISTENING without resetting timer
        seg1 = SpeechSegment(1, np.zeros(1600, dtype=np.float32), 2, 0.002, 0.1)
        assistant.process_segment(seg1)
        self.assertEqual(assistant.state, "LISTENING")
        self.assertEqual(assistant._listening_started_at, initial_started_at)
        self.assertEqual(len(popen_calls), 0)
        self.assertEqual(fake_ui.states[-2:], ["THINKING", "LISTENING"])

        # Replaying same empty segment_id is ignored cleanly
        assistant.process_segment(seg1)
        self.assertEqual(assistant.state, "LISTENING")

        # 2. Next valid command executes once and returns to IDLE
        seg2 = SpeechSegment(2, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1)
        assistant.process_segment(seg2)
        self.assertEqual(assistant.state, "IDLE")
        self.assertEqual(len(popen_calls), 1)
        self.assertIn("notepad.exe", popen_calls[0][0][0].lower())

        # 3. Unsupported command in LISTENING still rejects and returns to IDLE
        assistant._set_state("LISTENING")
        seg3 = SpeechSegment(3, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1)
        assistant.process_segment(seg3)
        self.assertEqual(assistant.state, "IDLE")
        self.assertEqual(len(popen_calls), 1)
        assistant.stop()

    def test_assistant_discovered_aumid_ambiguity_and_clean_worker_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog, paths = _build_mock_catalog(Path(tmp))
            popen_calls = []
            aumid_calls = []

            executor = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kwargs: (popen_calls.append((args, kwargs)) or object()),
                aumid_activator_fn=lambda aumid, args=None: (aumid_calls.append((aumid, args)) or 5678),
            )
            fake_ui = _FakeUI()
            assistant = TetAssistant(
                ui=fake_ui,
                hotkey_monitor=_FakeHotkeyMonitor(),
                command_executor=executor,
            )
            assistant.initialize_model = lambda: (assistant._set_state("IDLE") or True)
            assistant.start_audio = lambda: True

            transcripts = iter([
                "Hello Tet.",
                "Start WhatsApp.",
                "Hey Tet.",
                "Open VS Code.",
                "Hey Tet.",
                "Launch VLC.",
                "Hey Tet.",
                "Minimize VLC.",
                "Hey Tet.",
                "Switch to VLC.",
                "Hey Tet.",
                "Close VLC.",
            ])
            assistant.transcribe_audio = lambda _audio, initial_prompt=None: next(transcripts)

            posted_closes: list[int] = []
            sw_events: list[tuple[str, int, int]] = []
            executor._window_controller = WindowController(
                window_enumerator=lambda: [
                    WindowInfo(91, 9100, "VLC media player", "QtQWindowIcon", str(paths["vlc"]), "vlc.exe"),
                ],
                post_close_fn=lambda hwnd: (posted_closes.append(hwnd) or True),
                show_window_fn=lambda hwnd, cmd: (sw_events.append(("show", hwnd, cmd)) or True),
                focus_window_fn=lambda hwnd: (sw_events.append(("focus", hwnd, 0)) or (True, None)),
                foreground_window_fn=lambda: 100,
                current_pid_fn=lambda: 9999,
            )

            q = queue.Queue()
            for idx in range(1, 13):
                q.put(SpeechSegment(idx, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            assistant.segmenter.utterance_queue = q

            worker = threading.Thread(target=assistant.run, daemon=True)
            worker.start()

            deadline = 5.0
            import time
            start_t = time.monotonic()
            while not q.empty() and (time.monotonic() - start_t) < deadline:
                time.sleep(0.02)
            # Allow final segment processing to return to IDLE cleanly
            while assistant.state != "IDLE" and (time.monotonic() - start_t) < deadline:
                time.sleep(0.02)

            assistant.stop()
            worker.join(timeout=2.0)

            self.assertFalse(worker.is_alive())
            self.assertFalse(assistant.running)
            self.assertEqual(aumid_calls, [("5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App", None)])
            self.assertEqual(len(popen_calls), 1)
            self.assertEqual(popen_calls[0][0], [str(paths["vlc"])])
            self.assertEqual(sw_events, [("show", 91, SW_SHOWMINNOACTIVE), ("focus", 91, 0)])
            self.assertEqual(posted_closes, [91])
            self.assertEqual(assistant.state, "IDLE")


class Phase3Step3PipelineIntegrationTests(unittest.TestCase):
    """Phase 3 Step 3 integration tests: CommandExecutor + TetAssistant + IntentRouter."""

    def test_direct_commands_bypass_ollama_and_nl_commands_route_safely(self):
        import json
        from intent_router import IntentRouter
        from ollama_intent_client import OllamaIntentClient
        from virtual_desktop_controller import VirtualDesktopController, VirtualDesktopState
        from window_controller import SW_MAXIMIZE, SW_SHOWMINNOACTIVE, WindowInfo
        import uuid

        ollama_calls: list[str] = []
        responses = iter(
            [
                {
                    "intent": "OPEN_APPLICATION",
                    "target": "Visual Studio Code",
                    "desktop_number": None,
                    "confidence": 0.95,
                    "needs_clarification": False,
                    "reply": "Opening Visual Studio Code.",
                },
                {
                    "intent": "SWITCH_APPLICATION",
                    "target": "Notepad",
                    "desktop_number": None,
                    "confidence": 0.92,
                    "needs_clarification": False,
                    "reply": "Bringing Notepad to the front.",
                },
                {
                    "intent": "MINIMIZE_WINDOW",
                    "target": "Google Chrome",
                    "desktop_number": None,
                    "confidence": 0.91,
                    "needs_clarification": False,
                    "reply": "Minimizing Chrome.",
                },
                {
                    "intent": "MAXIMIZE_WINDOW",
                    "target": "Google Chrome",
                    "desktop_number": None,
                    "confidence": 0.93,
                    "needs_clarification": False,
                    "reply": "Maximizing Chrome.",
                },
                {
                    "intent": "SHOW_TASK_VIEW",
                    "target": None,
                    "desktop_number": None,
                    "confidence": 0.95,
                    "needs_clarification": False,
                    "reply": "Showing desktops.",
                },
                {
                    "intent": "SWITCH_VIRTUAL_DESKTOP",
                    "target": None,
                    "desktop_number": 2,
                    "confidence": 0.95,
                    "needs_clarification": False,
                    "reply": "Switching to desktop 2.",
                },
                {
                    "intent": "GENERAL_CONVERSATION",
                    "target": None,
                    "desktop_number": None,
                    "confidence": 0.95,
                    "needs_clarification": False,
                    "reply": "I'm here to chat!",
                },
            ]
        )

        class _FakeResp:
            def __init__(self, content: dict):
                self._raw = json.dumps({"message": {"content": json.dumps(content)}}).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def fake_opener(req, _timeout):
            payload = json.loads(req.data.decode("utf-8"))
            ollama_calls.append(payload["messages"][-1]["content"])
            return _FakeResp(next(responses))

        with tempfile.TemporaryDirectory() as tmp:
            raw_catalog, paths = _build_mock_catalog(Path(tmp))
            single_entries = tuple(
                e for e in raw_catalog.entries if e.executable_path != paths["vscode_sys"]
            )
            vscode_user_entry = next(
                e for e in single_entries if e.executable_path == paths["vscode_user"]
            )
            alias_idx = dict(raw_catalog.alias_index)
            for k in ("visual studio code", "vs code", "vscode"):
                alias_idx[k] = (vscode_user_entry,)
            catalog = type(raw_catalog)(
                entries=single_entries,
                alias_index=alias_idx,
                rejected_entries=raw_catalog.rejected_entries,
                stats=raw_catalog.stats,
            )
            popen_calls = []
            win_events = []
            vd_hotkeys = []
            d1 = uuid.UUID("00000000-0000-0000-0000-000000000001")
            d2 = uuid.UUID("00000000-0000-0000-0000-000000000002")
            vd_state = {"idx": 1}

            def fake_vd_state():
                return VirtualDesktopState(
                    desktop_ids=(d1, d2),
                    current_desktop_id=d1 if vd_state["idx"] == 1 else d2,
                    current_index=vd_state["idx"],
                )

            def fake_vd_hotkey(hk: str) -> bool:
                vd_hotkeys.append(hk)
                if hk == "next":
                    vd_state["idx"] = 2
                elif hk == "previous":
                    vd_state["idx"] = 1
                return True

            win_ctrl = WindowController(
                window_enumerator=lambda: [
                    WindowInfo(101, 1101, "Chrome", "Chrome_WidgetWin_1", str(paths["chrome"]), "chrome.exe"),
                    WindowInfo(102, 1102, "Notepad", "Notepad", str(paths["notepad"]), "notepad.exe"),
                    WindowInfo(103, 1103, "Calculator", "ApplicationFrameWindow", "", "applicationframehost.exe", child_aumids=("microsoft.windowscalculator_8wekyb3d8bbwe!app",)),
                ],
                post_close_fn=lambda hwnd: (win_events.append(("close", hwnd)) or True),
                show_window_fn=lambda hwnd, cmd: (win_events.append(("show", hwnd, cmd)) or True),
                focus_window_fn=lambda hwnd: (win_events.append(("focus", hwnd)) or True, None),
                foreground_window_fn=lambda: 999,
                current_pid_fn=lambda: 9999,
            )
            vd_ctrl = VirtualDesktopController(
                state_reader=fake_vd_state,
                hotkey_sender=fake_vd_hotkey,
                sleep_fn=lambda _s: None,
                verify_timeout_s=0.0,
            )
            client = OllamaIntentClient(opener_fn=fake_opener, cooldown_s=0.0)
            router = IntentRouter(
                client=client,
                catalog=catalog,
                desktop_count_provider=lambda: 2,
            )
            executor = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kw: popen_calls.append((args, kw)),
                aumid_activator_fn=lambda *_args: 0,
                file_exists_fn=lambda _p: True,
                window_controller=win_ctrl,
                virtual_desktop_controller=vd_ctrl,
                intent_router=router,
            )

            # 1. Direct commands MUST bypass Ollama completely
            for direct in (
                "Open Chrome.",
                "Close Notepad.",
                "Minimize Calculator.",
                "Show desktops.",
                "Switch to desktop 2.",
            ):
                r = executor.execute(direct)
                self.assertTrue(r.executed, f"{direct} -> {r}")
            self.assertEqual(ollama_calls, [])

            # Reset desktop to 1 for NL virtual desktop switch
            vd_state["idx"] = 1
            vd_hotkeys.clear()
            popen_calls.clear()
            win_events.clear()

            # 2. Natural-language commands invoke Ollama and route through existing controllers
            r_code = executor.execute("I want to practise Python. Open my coding environment.")
            self.assertTrue(r_code.executed)
            self.assertEqual(r_code.intent_source, "ollama")
            self.assertIn("code.exe", popen_calls[0][0][0].lower())

            r_sw = executor.execute("Bring Notepad to the front.")
            self.assertTrue(r_sw.executed)
            self.assertIn(("focus", 102), win_events)

            r_min = executor.execute("Make Chrome disappear for a while.")
            self.assertTrue(r_min.executed)
            self.assertIn(("show", 101, SW_SHOWMINNOACTIVE), win_events)

            r_max = executor.execute("I need Chrome full screen.")
            self.assertTrue(r_max.executed)
            self.assertIn(("show", 101, SW_MAXIMIZE), win_events)

            r_tv = executor.execute("Show me my desktops.")
            self.assertTrue(r_tv.executed)
            self.assertIn("task_view", vd_hotkeys)

            r_vd2 = executor.execute("Move to my second desktop.")
            self.assertTrue(r_vd2.executed)
            self.assertIn("next", vd_hotkeys)

            # 3. GENERAL_CONVERSATION returns reply and executes NOTHING
            prev_popen = len(popen_calls)
            prev_win = len(win_events)
            prev_vd = len(vd_hotkeys)
            r_chat = executor.execute("I'm bored. Talk to me.")
            self.assertTrue(r_chat.matched)
            self.assertFalse(r_chat.executed)
            self.assertEqual(r_chat.command_name, "general_conversation")
            self.assertEqual(r_chat.message, "I'm here to chat!")
            self.assertEqual(len(popen_calls), prev_popen)
            self.assertEqual(len(win_events), prev_win)
            self.assertEqual(len(vd_hotkeys), prev_vd)
            self.assertEqual(len(ollama_calls), 7)

    def test_ai_close_confirmation_and_cancellation_in_assistant(self):
        import json
        from intent_router import IntentRouter
        from ollama_intent_client import OllamaIntentClient
        from window_controller import WindowInfo

        class _FakeResp:
            def __init__(self, content: dict):
                self._raw = json.dumps({"message": {"content": json.dumps(content)}}).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def fake_opener(_req, _timeout):
            return _FakeResp(
                {
                    "intent": "CLOSE_APPLICATION",
                    "target": "Firefox",
                    "desktop_number": None,
                    "confidence": 0.95,
                    "needs_clarification": False,
                    "reply": "Closing Firefox.",
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            catalog, paths = _build_mock_catalog(Path(tmp))
            closed_hwnds = []
            win_ctrl = WindowController(
                window_enumerator=lambda: [
                    WindowInfo(
                        201,
                        2201,
                        "Mozilla Firefox",
                        "ApplicationFrameWindow",
                        "",
                        "applicationframehost.exe",
                        child_aumids=("mozilla.firefox_n80bbvh6b1yt2!app",),
                    ),
                ],
                post_close_fn=lambda hwnd: (closed_hwnds.append(hwnd) or True),
                current_pid_fn=lambda: 9999,
            )
            router = IntentRouter(
                client=OllamaIntentClient(opener_fn=fake_opener, cooldown_s=0.0),
                catalog=catalog,
            )
            executor = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda *_args, **_kw: None,
                file_exists_fn=lambda _p: True,
                window_controller=win_ctrl,
                intent_router=router,
            )
            assistant = TetAssistant(
                ui=_FakeUI(),
                hotkey_monitor=_FakeHotkeyMonitor(),
                command_executor=executor,
            )

            # A. Cancel flow: "I don't need Firefox anymore. Close it." -> "No."
            assistant._set_state("LISTENING")
            transcripts = iter(["I don't need Firefox anymore. Close it.", "No."])
            assistant.transcribe_audio = lambda _a, initial_prompt=None: next(transcripts)

            assistant.process_segment(SpeechSegment(1, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(assistant.state, "LISTENING")
            self.assertIsNotNone(assistant._pending_confirmation)
            self.assertEqual(closed_hwnds, [])

            assistant.process_segment(SpeechSegment(2, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(assistant.state, "IDLE")
            self.assertIsNone(assistant._pending_confirmation)
            self.assertEqual(closed_hwnds, [])

            # B. Confirm flow: "I don't need Firefox anymore. Close it." -> "Yes."
            assistant._set_state("LISTENING")
            transcripts2 = iter(["I don't need Firefox anymore. Close it.", "Yes."])
            assistant.transcribe_audio = lambda _a, initial_prompt=None: next(transcripts2)

            assistant.process_segment(SpeechSegment(3, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(assistant.state, "LISTENING")
            self.assertIsNotNone(assistant._pending_confirmation)

            assistant.process_segment(SpeechSegment(4, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(assistant.state, "IDLE")
            self.assertIsNone(assistant._pending_confirmation)
            self.assertEqual(closed_hwnds, [201])
            assistant.stop()

    def test_error_paths_ambiguity_low_confidence_timeout_concurrency_and_shutdown(self):
        import json
        import time
        import urllib.error
        from intent_router import IntentRouter
        from ollama_intent_client import OllamaIntentClient

        class _FakeResp:
            def __init__(self, body: str):
                self._raw = json.dumps({"message": {"content": body}}).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        with tempfile.TemporaryDirectory() as tmp:
            catalog, _ = _build_mock_catalog(Path(tmp))
            popen_calls = []

            # 1. Ambiguous target ("vs code" has 2 installs in _build_mock_catalog)
            r_amb = IntentRouter(
                client=OllamaIntentClient(
                    opener_fn=lambda _r, _t: _FakeResp(
                        json.dumps(
                            {
                                "intent": "OPEN_APPLICATION",
                                "target": "vs code",
                                "desktop_number": None,
                                "confidence": 0.95,
                                "needs_clarification": False,
                                "reply": "Opening VS Code.",
                            }
                        )
                    ),
                    cooldown_s=0.0,
                ),
                catalog=catalog,
            )
            ex_amb = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kw: popen_calls.append(args),
                file_exists_fn=lambda _p: True,
                intent_router=r_amb,
            )
            res_amb = ex_amb.execute("Open my editor please")
            self.assertFalse(res_amb.executed)
            self.assertTrue(res_amb.ambiguous)
            self.assertEqual(popen_calls, [])

            # 2. Low-confidence rejection
            r_low = IntentRouter(
                client=OllamaIntentClient(
                    opener_fn=lambda _r, _t: _FakeResp(
                        json.dumps(
                            {
                                "intent": "OPEN_APPLICATION",
                                "target": "Notepad",
                                "desktop_number": None,
                                "confidence": 0.40,
                                "needs_clarification": False,
                                "reply": "Maybe Notepad?",
                            }
                        )
                    ),
                    cooldown_s=0.0,
                ),
                catalog=catalog,
            )
            res_low = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kw: popen_calls.append(args),
                file_exists_fn=lambda _p: True,
                intent_router=r_low,
            ).execute("Some vague mumble")
            self.assertFalse(res_low.executed)
            self.assertEqual(res_low.error, "Low confidence prediction")
            self.assertEqual(popen_calls, [])

            # 3. Invalid model JSON
            r_bad = IntentRouter(
                client=OllamaIntentClient(opener_fn=lambda _r, _t: _FakeResp("{not json"), cooldown_s=0.0),
                catalog=catalog,
            )
            res_bad = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kw: popen_calls.append(args),
                intent_router=r_bad,
            ).execute("Do something natural")
            self.assertFalse(res_bad.executed)
            self.assertFalse(res_bad.matched)

            # 4. Ollama unavailable -> direct commands still work!
            def _down(_r, _t):
                raise urllib.error.URLError(ConnectionRefusedError("down"))

            ex_down = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kw: popen_calls.append(args),
                file_exists_fn=lambda _p: True,
                intent_router=IntentRouter(
                    client=OllamaIntentClient(opener_fn=_down, cooldown_s=0.0),
                    catalog=catalog,
                ),
            )
            self.assertFalse(ex_down.execute("Open my browser please").executed)
            self.assertTrue(ex_down.execute("Open Notepad.").executed)
            self.assertEqual(len(popen_calls), 1)
            popen_calls.clear()

            # 5. Ollama timeout
            def _timeout(_r, _t):
                raise TimeoutError("timed out")

            ex_to = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kw: popen_calls.append(args),
                intent_router=IntentRouter(
                    client=OllamaIntentClient(opener_fn=_timeout, timeout_s=0.5, cooldown_s=0.0),
                    catalog=catalog,
                ),
            )
            self.assertFalse(ex_to.execute("Open my browser please").executed)

            # 6. Concurrent Ollama request prevention
            entered = threading.Event()
            release = threading.Event()

            def _slow_opener(_r, _t):
                entered.set()
                release.wait(timeout=2.0)
                return _FakeResp(
                    json.dumps(
                        {
                            "intent": "GENERAL_CONVERSATION",
                            "target": None,
                            "desktop_number": None,
                            "confidence": 0.9,
                            "needs_clarification": False,
                            "reply": "hi",
                        }
                    )
                )

            conc_client = OllamaIntentClient(opener_fn=_slow_opener, cooldown_s=0.0)
            results: list[object] = []
            t1 = threading.Thread(
                target=lambda: results.append(conc_client.classify_intent("first", system_prompt="sys"))
            )
            t1.start()
            self.assertTrue(entered.wait(timeout=2.0))
            second_res = conc_client.classify_intent("second", system_prompt="sys")
            release.set()
            t1.join(timeout=2.0)
            self.assertFalse(second_res.ok)
            self.assertIn("already in progress", second_res.error or "")

            # 7. Safe shutdown during pending AI request
            entered2 = threading.Event()
            release2 = threading.Event()

            def _slow_shutdown_opener(_r, _t):
                entered2.set()
                release2.wait(timeout=2.0)
                return _FakeResp(
                    json.dumps(
                        {
                            "intent": "OPEN_APPLICATION",
                            "target": "Notepad",
                            "desktop_number": None,
                            "confidence": 0.95,
                            "needs_clarification": False,
                            "reply": "Opening Notepad.",
                        }
                    )
                )

            ex_sd = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kw: popen_calls.append(args),
                file_exists_fn=lambda _p: True,
                intent_router=IntentRouter(
                    client=OllamaIntentClient(opener_fn=_slow_shutdown_opener, cooldown_s=0.0),
                    catalog=catalog,
                ),
            )
            assistant = TetAssistant(
                ui=_FakeUI(),
                hotkey_monitor=_FakeHotkeyMonitor(),
                command_executor=ex_sd,
            )
            assistant._set_state("LISTENING")
            assistant.transcribe_audio = lambda _a, initial_prompt=None: "I need to write a quick note"
            seg = SpeechSegment(1, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1)
            worker = threading.Thread(target=lambda: assistant.process_segment(seg), daemon=True)
            worker.start()
            self.assertTrue(entered2.wait(timeout=2.0))
            assistant.stop()
            release2.set()
            worker.join(timeout=2.0)
            self.assertFalse(worker.is_alive())
            self.assertEqual(assistant.state, "THINKING")  # Stopped cleanly before returning to IDLE/executing

    def test_live_qwen35_4b_integrated_command_executor_pipeline(self):
        from intent_router import IntentRouter
        from ollama_intent_client import OllamaIntentClient
        from virtual_desktop_controller import VirtualDesktopController, VirtualDesktopState
        from window_controller import SW_MAXIMIZE, SW_SHOWMINNOACTIVE, WindowInfo
        import uuid

        client = OllamaIntentClient(model="qwen3.5:4b", timeout_s=30.0)
        ok, models, err = client.is_available(timeout_s=2.0)
        if not ok or not any(m.startswith("qwen3.5:4b") for m in models):
            self.skipTest(f"Ollama qwen3.5:4b unavailable: {err or models}")

        with tempfile.TemporaryDirectory() as tmp:
            catalog, paths = _build_mock_catalog(Path(tmp))
            single_entries = tuple(
                e for e in catalog.entries if e.executable_path != paths["vscode_sys"]
            )
            alias_idx = dict(catalog.alias_index)
            vscode_single = next(
                e for e in single_entries if e.executable_path == paths["vscode_user"]
            )
            for k in ("visual studio code", "vs code", "vscode"):
                alias_idx[k] = (vscode_single,)
            clean_catalog = type(catalog)(
                entries=single_entries,
                alias_index=alias_idx,
                rejected_entries=catalog.rejected_entries,
                stats=catalog.stats,
            )

            popen_calls = []
            win_events = []
            vd_hotkeys = []
            d1 = uuid.UUID("00000000-0000-0000-0000-000000000001")
            d2 = uuid.UUID("00000000-0000-0000-0000-000000000002")
            vd_state = {"idx": 1}

            win_ctrl = WindowController(
                window_enumerator=lambda: [
                    WindowInfo(101, 1101, "Google Chrome", "Chrome_WidgetWin_1", str(paths["chrome"]), "chrome.exe"),
                    WindowInfo(102, 1102, "Notepad", "Notepad", str(paths["notepad"]), "notepad.exe"),
                    WindowInfo(
                        103,
                        1103,
                        "Mozilla Firefox",
                        "ApplicationFrameWindow",
                        "",
                        "applicationframehost.exe",
                        child_aumids=("mozilla.firefox_n80bbvh6b1yt2!app",),
                    ),
                ],
                post_close_fn=lambda hwnd: (win_events.append(("close", hwnd)) or True),
                show_window_fn=lambda hwnd, cmd: (win_events.append(("show", hwnd, cmd)) or True),
                focus_window_fn=lambda hwnd: (win_events.append(("focus", hwnd)) or True, None),
                foreground_window_fn=lambda: 999,
                current_pid_fn=lambda: 9999,
            )
            def _live_vd_hotkey(hk: str) -> bool:
                vd_hotkeys.append(hk)
                if hk == "next":
                    vd_state["idx"] = 2
                elif hk == "previous":
                    vd_state["idx"] = 1
                return True

            vd_ctrl = VirtualDesktopController(
                state_reader=lambda: VirtualDesktopState(
                    (d1, d2), d1 if vd_state["idx"] == 1 else d2, vd_state["idx"]
                ),
                hotkey_sender=_live_vd_hotkey,
                sleep_fn=lambda _s: None,
                verify_timeout_s=0.0,
            )
            executor = CommandExecutor(
                catalog=clean_catalog,
                popen_fn=lambda args, **kw: popen_calls.append(args),
                aumid_activator_fn=lambda *_a: 0,
                file_exists_fn=lambda _p: True,
                window_controller=win_ctrl,
                virtual_desktop_controller=vd_ctrl,
                intent_router=IntentRouter(
                    client=client,
                    catalog=clean_catalog,
                    desktop_count_provider=lambda: 2,
                ),
            )

            # Verify all 8 Section 4E examples through integrated CommandExecutor
            r1 = executor.execute("I want to practise Python. Open my coding environment.")
            self.assertTrue(r1.executed, r1)
            self.assertIn("code.exe", popen_calls[-1][0].lower())

            r2 = executor.execute("Bring Notepad to the front.")
            self.assertTrue(r2.executed, r2)
            self.assertIn(("focus", 102), win_events)

            r3 = executor.execute("I don't need Firefox anymore. Close it.")
            self.assertTrue(r3.requires_confirmation, r3)
            self.assertIsNotNone(r3.pending_action)
            r3_confirm = executor.confirm_pending_action(r3.pending_action)
            self.assertTrue(r3_confirm.executed, r3_confirm)
            self.assertIn(("close", 103), win_events)

            r4 = executor.execute("Make Chrome disappear for a while.")
            self.assertTrue(r4.executed, r4)
            self.assertIn(("show", 101, SW_SHOWMINNOACTIVE), win_events)

            r5 = executor.execute("I need Chrome full screen.")
            self.assertTrue(r5.executed, r5)
            self.assertIn(("show", 101, SW_MAXIMIZE), win_events)

            r6 = executor.execute("Show me my desktops.")
            self.assertTrue(r6.executed, r6)
            self.assertIn("task_view", vd_hotkeys)

            r7 = executor.execute("Move to my second desktop.")
            self.assertTrue(r7.executed, r7)
            self.assertIn("next", vd_hotkeys)

            r8 = executor.execute("I'm bored. Talk to me.")
            self.assertTrue(r8.matched, r8)
            self.assertFalse(r8.executed, r8)
            self.assertEqual(r8.command_name, "general_conversation")

    def test_standalone_tet_wake_phrase_activates_listening_and_processes_nl_command(self):
        import json
        from intent_router import IntentRouter
        from ollama_intent_client import OllamaIntentClient

        class _FakeResp:
            def __init__(self, content: dict):
                self._raw = json.dumps({"message": {"content": json.dumps(content)}}).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        with tempfile.TemporaryDirectory() as tmp:
            raw_catalog, paths = _build_mock_catalog(Path(tmp))
            single_entries = tuple(
                e for e in raw_catalog.entries if e.executable_path != paths["vscode_sys"]
            )
            vscode_entry = next(
                e for e in single_entries if e.executable_path == paths["vscode_user"]
            )
            alias_idx = dict(raw_catalog.alias_index)
            for k in ("visual studio code", "vs code", "vscode"):
                alias_idx[k] = (vscode_entry,)
            catalog = type(raw_catalog)(
                entries=single_entries,
                alias_index=alias_idx,
                rejected_entries=raw_catalog.rejected_entries,
                stats=raw_catalog.stats,
            )

            popen_calls = []
            router = IntentRouter(
                client=OllamaIntentClient(
                    opener_fn=lambda _r, _t: _FakeResp(
                        {
                            "intent": "OPEN_APPLICATION",
                            "target": "Visual Studio Code",
                            "desktop_number": None,
                            "confidence": 0.95,
                            "needs_clarification": False,
                            "reply": "Opening Visual Studio Code.",
                        }
                    ),
                    cooldown_s=0.0,
                ),
                catalog=catalog,
            )
            executor = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kw: popen_calls.append(args),
                file_exists_fn=lambda _p: True,
                intent_router=router,
            )
            fake_ui = _FakeUI()
            assistant = TetAssistant(
                ui=fake_ui,
                hotkey_monitor=_FakeHotkeyMonitor(),
                command_executor=executor,
            )
            assistant._set_state("IDLE")

            transcripts = iter(
                [
                    "Tet holiday is nice.",
                    "Tet.",
                    "I want to practise Python. Open my coding environment.",
                    "Hey Tet.",
                    "Open Notepad.",
                    "Hello Tet.",
                    "Open Chrome.",
                ]
            )
            assistant.transcribe_audio = lambda _a, initial_prompt=None: next(transcripts)

            # 1. Embedded 'Tet' in unrelated speech does NOT wake Tet
            assistant.process_segment(SpeechSegment(1, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(assistant.state, "IDLE")

            # 2. Standalone 'Tet.' enters LISTENING -> NL command via IntentRouter -> IDLE
            assistant.process_segment(SpeechSegment(2, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(assistant.state, "LISTENING")
            assistant.process_segment(SpeechSegment(3, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(assistant.state, "IDLE")
            self.assertIn("code.exe", popen_calls[0][0].lower())

            # 3. 'Hey Tet.' and 'Hello Tet.' continue to work
            assistant.process_segment(SpeechSegment(4, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(assistant.state, "LISTENING")
            assistant.process_segment(SpeechSegment(5, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(assistant.state, "IDLE")
            self.assertIn("notepad.exe", popen_calls[1][0].lower())

            assistant.process_segment(SpeechSegment(6, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(assistant.state, "LISTENING")
            assistant.process_segment(SpeechSegment(7, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
            self.assertEqual(assistant.state, "IDLE")
            self.assertIn("chrome.exe", popen_calls[2][0].lower())

            assistant.stop()

    def test_dual_vscode_installs_disambiguation_in_executor_and_intent_router(self):
        import json
        from intent_router import IntentRouter, build_intent_system_prompt
        from ollama_intent_client import OllamaIntentClient

        class _FakeResp:
            def __init__(self, content: dict):
                self._raw = json.dumps({"message": {"content": json.dumps(content)}}).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            vscode_user = _touch_exe(root / "Users" / "rishi" / "AppData" / "Local" / "Programs" / "Microsoft VS Code" / "Code.exe")
            vscode_sys = _touch_exe(root / "Program Files" / "Microsoft VS Code" / "Code.exe")
            chrome_exe = _touch_exe(root / "Google" / "Chrome" / "Application" / "chrome.exe")

            engine = AppDiscoveryEngine(
                core_provider=lambda: [("core:chrome", "Google Chrome", (chrome_exe,), ("chrome", "google chrome"))],
                system_provider=lambda: [],
                apps_folder_scanner=lambda: (
                    [RawAppsFolderItem("Visual Studio Code", "Microsoft.VisualStudioCode", str(vscode_user))],
                    [],
                ),
                start_menu_scanner=lambda: (
                    [
                        (SOURCE_START_MENU_COMMON, RawShortcutInfo(root / "Visual Studio Code.lnk", "Visual Studio Code", str(vscode_sys), "")),
                    ],
                    [],
                ),
                app_paths_scanner=lambda: ([], []),
            )
            catalog = engine.discover(use_cache=False)

            prompt = build_intent_system_prompt(catalog)
            self.assertIn("Visual Studio Code (User install, System install)", prompt)

            responses = iter(
                [
                    {
                        "intent": "OPEN_APPLICATION",
                        "target": "Visual Studio Code",
                        "desktop_number": None,
                        "confidence": 0.95,
                        "needs_clarification": False,
                        "reply": "Opening Visual Studio Code.",
                    },
                    {
                        "intent": "OPEN_APPLICATION",
                        "target": "Visual Studio Code user install",
                        "desktop_number": None,
                        "confidence": 0.95,
                        "needs_clarification": False,
                        "reply": "Opening User install of Visual Studio Code.",
                    },
                ]
            )
            popen_calls = []
            executor = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda args, **kw: popen_calls.append(args),
                file_exists_fn=lambda _p: True,
                intent_router=IntentRouter(
                    client=OllamaIntentClient(
                        opener_fn=lambda _r, _t: _FakeResp(next(responses)),
                        cooldown_s=0.0,
                    ),
                    catalog=catalog,
                ),
            )

            # 1. Ambiguous NL & direct requests refuse with distinct User/System labels (no guessing)
            r_nl_amb = executor.execute("Open my coding environment.")
            self.assertFalse(r_nl_amb.executed)
            self.assertTrue(r_nl_amb.ambiguous)
            self.assertIn("User install", r_nl_amb.message)
            self.assertIn("System install", r_nl_amb.message)
            self.assertEqual(popen_calls, [])

            r_dir_amb = executor.execute("Launch VS Code.")
            self.assertFalse(r_dir_amb.executed)
            self.assertTrue(r_dir_amb.ambiguous)
            self.assertIn("User install", r_dir_amb.message)
            self.assertIn("System install", r_dir_amb.message)

            # 2. Scoped NL & direct requests resolve cleanly to the exact install
            r_nl_user = executor.execute("Open the user install of Visual Studio Code.")
            self.assertTrue(r_nl_user.executed, r_nl_user)
            self.assertEqual(popen_calls[-1], [str(vscode_user)])

            r_dir_sys = executor.execute("Open Visual Studio Code system install.")
            self.assertTrue(r_dir_sys.executed, r_dir_sys)
            self.assertEqual(popen_calls[-1], [str(vscode_sys)])

            # 3. Existing Chrome launch continues working
            r_chrome = executor.execute("Open Chrome.")
            self.assertTrue(r_chrome.executed)
            self.assertEqual(popen_calls[-1], [str(chrome_exe)])

    def test_global_window_switch_commands_bypass_ai_and_preserve_app_switch(self):
        from intent_router import IntentRouter
        from ollama_intent_client import OllamaIntentClient
        from window_controller import WindowInfo

        switch_calls = []
        win_events = []
        ai_calls = []

        def _fail_if_ai_called(_req, _timeout):
            ai_calls.append("called")
            raise AssertionError("Global window switch must bypass Ollama")

        with tempfile.TemporaryDirectory() as tmp:
            catalog, paths = _build_mock_catalog(Path(tmp))
            win_ctrl = WindowController(
                window_enumerator=lambda: [
                    WindowInfo(101, 1101, "Google Chrome", "Chrome_WidgetWin_1", str(paths["chrome"]), "chrome.exe"),
                ],
                focus_window_fn=lambda hwnd: (win_events.append(("focus", hwnd)) or True, None),
                foreground_window_fn=lambda: 999,
                current_pid_fn=lambda: 9999,
            )
            executor = CommandExecutor(
                catalog=catalog,
                popen_fn=lambda *_a, **_kw: None,
                file_exists_fn=lambda _p: True,
                window_controller=win_ctrl,
                global_window_switcher=lambda direction: switch_calls.append(direction) or True,
                intent_router=IntentRouter(
                    client=OllamaIntentClient(opener_fn=_fail_if_ai_called, cooldown_s=0.0),
                    catalog=catalog,
                ),
            )

            for phrase, expected_dir in (
                ("Switch tab.", "next"),
                ("Switch tabs.", "next"),
                ("Next window.", "next"),
                ("Previous window.", "previous"),
                ("Tet, please previous window now!", "previous"),
            ):
                res = executor.execute(phrase)
                self.assertTrue(res.matched, phrase)
                self.assertTrue(res.executed, phrase)
                self.assertEqual(res.launch_method, "send_input")
                self.assertEqual(res.action, "global_switch")
                self.assertEqual(switch_calls[-1], expected_dir)

            self.assertEqual(len(switch_calls), 5)
            self.assertEqual(ai_calls, [])
            self.assertEqual(win_events, [])

            # Existing app-specific 'Switch to Chrome' remains unchanged
            res_app = executor.execute("Switch to Chrome.")
            self.assertTrue(res_app.executed)
            self.assertEqual(res_app.action, "switch")
            self.assertEqual(win_events, [("focus", 101)])
            self.assertEqual(len(switch_calls), 5)


if __name__ == "__main__":
    unittest.main()
