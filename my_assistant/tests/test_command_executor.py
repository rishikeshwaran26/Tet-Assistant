from pathlib import Path
import sys
import unittest

import numpy as np
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from command_executor import (
    AppTarget,
    CommandExecutor,
    normalize_command_text,
)
from tet import TetAssistant
from ui.tet_ui import TetUI
from wake_detector import SpeechSegment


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
        self.assertEqual(normalize_command_text("Open Chrome."), "open chrome")
        self.assertEqual(normalize_command_text("  Please, open   Notepad now! "), "open notepad")
        self.assertEqual(normalize_command_text("Can you open calculator, please?"), "open calculator")
        self.assertEqual(normalize_command_text("   "), "")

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
            "open vs code",
            "open terminal",
            "open chrome and also notepad",
            "delete all files",
            "",
        ):
            result = self.executor.execute(phrase)
            self.assertFalse(result.matched, phrase)
            self.assertFalse(result.executed, phrase)
            self.assertIsNone(result.command_name)
            self.assertEqual(len(self.popen_calls), 0)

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


if __name__ == "__main__":
    unittest.main()
