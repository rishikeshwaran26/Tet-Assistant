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

        self.executor = CommandExecutor(popen_fn=fake_popen)

    def test_normalization(self):
        from command_executor import parse_launch_command

        self.assertEqual(normalize_command_text("Open Chrome."), "open chrome")
        self.assertEqual(normalize_command_text("  Please, open   Notepad now! "), "open notepad")
        self.assertEqual(normalize_command_text("Can you open calculator, please?"), "open calculator")
        self.assertEqual(normalize_command_text("   "), "")
        self.assertEqual(parse_launch_command("Launch   Firefox!"), ("launch", "firefox", "launch firefox"))
        self.assertEqual(parse_launch_command("Start WhatsApp."), ("start", "whatsapp", "start whatsapp"))
        self.assertEqual(parse_launch_command("Run File Explorer now"), ("run", "file explorer", "run file explorer"))
        self.assertEqual(parse_launch_command("Close Chrome"), (None, "", "close chrome"))
        chrome_target = self.executor.match("open chrome")
        self.assertIsNotNone(chrome_target)
        self.assertEqual(chrome_target.name, "chrome")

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
            "close chrome",
            "uninstall firefox",
            "open chrome and also notepad",
            "delete all files",
            "chrome",
            "",
        ):
            result = self.executor.execute(phrase)
            self.assertFalse(result.matched, phrase)
            self.assertFalse(result.executed, phrase)
            self.assertIsNone(result.command_name)
            self.assertEqual(len(self.popen_calls), 0)

    def test_universal_catalog_verbs_aliases_and_dual_launch_backends(self):
        with tempfile.TemporaryDirectory() as tmp:
            catalog, paths = _build_mock_catalog(Path(tmp))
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
            ])
            assistant.transcribe_audio = lambda _audio, initial_prompt=None: next(transcripts)

            q = queue.Queue()
            for idx in range(1, 7):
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
            self.assertEqual(assistant.state, "IDLE")


if __name__ == "__main__":
    unittest.main()
