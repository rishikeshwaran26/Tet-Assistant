import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app_discovery import AppCatalog, CatalogEntry, DiscoveryStats
from audio_capture import AudioCapture, CHUNK_SIZE, SAMPLE_RATE
from command_executor import CommandExecutor, format_spoken_feedback
from intent_router import IntentRouter
from ollama_intent_client import DEFAULT_OLLAMA_TIMEOUT_S, OllamaIntentClient
from tet import TetAssistant
from tts_service import (
    DEFAULT_TTS_VOICE,
    TTSService,
    load_wav_pcm_float32,
    sanitize_spoken_text,
)
from wake_detector import SpeechSegment, SpeechSegmenter


def _write_test_wav(path: Path, samples: np.ndarray, sr: int = 22050, channels: int = 1) -> None:
    int16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    if channels == 2:
        int16 = np.column_stack([int16, int16]).reshape(-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(int16.tobytes())


class _FakeOutputStream:
    def __init__(self, *, write_delay_s: float = 0.0, written_chunks: list[np.ndarray] | None = None):
        self.write_delay_s = write_delay_s
        self.written_chunks = written_chunks if written_chunks is not None else []
        self.closed = False
        self.aborted = False
        self.stopped = False

    def write(self, data: np.ndarray) -> None:
        if self.write_delay_s > 0:
            time.sleep(self.write_delay_s)
        self.written_chunks.append(np.asarray(data).copy())

    def abort(self) -> None:
        self.aborted = True

    def stop(self) -> None:
        self.stopped = True

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.closed = True
        return False


class _FakeUI:
    def __init__(self):
        self.states = []
        self.response_levels = []
        self.audio_levels = []
        self.activation_progress = []

        class _Sig:
            def __init__(self):
                self._cbs = []

            def connect(self, cb):
                self._cbs.append(cb)

            def emit(self, *args):
                for cb in self._cbs:
                    cb(*args)

        self.quit_requested = _Sig()

    def set_state(self, s: str):
        self.states.append(s)

    def set_audio_level(self, level: float):
        self.audio_levels.append(level)

    def set_response_level(self, level: float):
        self.response_levels.append(level)

    def set_activation_progress(self, p: float):
        self.activation_progress.append(p)


class _FakeHotkeyMonitor:
    def start(self):
        pass

    def stop(self):
        pass

    def set_enabled(self, _enabled: bool):
        pass

    class _Sig:
        def connect(self, _cb):
            pass

    holding_changed = _Sig()
    hold_progress = _Sig()
    activated = _Sig()


class TTSServiceTests(unittest.TestCase):
    def test_sanitize_spoken_text_blocks_empty_json_tracebacks_and_internal_intents(self):
        self.assertEqual(sanitize_spoken_text(""), "")
        self.assertEqual(sanitize_spoken_text("   \n\t "), "")
        self.assertEqual(sanitize_spoken_text('{"intent": "OPEN_APPLICATION"}'), "")
        self.assertEqual(sanitize_spoken_text("Traceback (most recent call last):\n  File x"), "")
        self.assertEqual(sanitize_spoken_text("Intent was OPEN_APPLICATION"), "")
        self.assertEqual(sanitize_spoken_text("  Hello   world!  "), "Hello world!")

    def test_initialize_missing_voice_and_probe_failures(self):
        def _probe_ok(_cmd, **_kw):
            return subprocess.CompletedProcess(
                _cmd, 0, stdout="VOICES:Microsoft David Desktop|Microsoft Zira Desktop\n", stderr=""
            )

        svc_ok = TTSService(voice_name=DEFAULT_TTS_VOICE, runner_fn=_probe_ok)
        self.assertTrue(svc_ok.initialize())
        self.assertTrue(svc_ok.is_available())
        self.assertEqual(svc_ok.installed_voices, ("Microsoft David Desktop", "Microsoft Zira Desktop"))

        def _probe_no_zira(_cmd, **_kw):
            return subprocess.CompletedProcess(
                _cmd, 0, stdout="VOICES:Microsoft David Desktop\n", stderr=""
            )

        svc_missing = TTSService(voice_name=DEFAULT_TTS_VOICE, runner_fn=_probe_no_zira)
        self.assertFalse(svc_missing.initialize())
        self.assertFalse(svc_missing.is_available())
        self.assertIn("not found", svc_missing.last_error or "")

        def _probe_err(_cmd, **_kw):
            raise OSError("powershell missing")

        svc_err = TTSService(runner_fn=_probe_err)
        self.assertFalse(svc_err.initialize())
        self.assertFalse(svc_err.is_available())
        self.assertFalse(svc_err.speak("Hello"))

    def test_safe_stdin_transport_pcm_playback_rms_completion_and_temp_cleanup(self):
        captured_runs = []
        created_wavs: list[Path] = []
        tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(4410) / 22050.0).astype(np.float32)

        def _fake_runner(cmd, **kw):
            if "input" not in kw:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=f"VOICES:{DEFAULT_TTS_VOICE}\n", stderr=""
                )
            captured_runs.append((cmd, kw))
            # Extract WAV path from encoded PS script? Easier: decode base64 -EncodedCommand to find temp path
            import base64
            ps_src = base64.b64decode(cmd[-1]).decode("utf-16le")
            for line in ps_src.splitlines():
                if "SetOutputToWaveFile(" in line:
                    wav_str = line.split("SetOutputToWaveFile('", 1)[1].rsplit("'", 1)[0]
                    p = Path(wav_str)
                    created_wavs.append(p)
                    _write_test_wav(p, tone, sr=22050)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        written_chunks: list[np.ndarray] = []
        svc = TTSService(
            runner_fn=_fake_runner,
            stream_factory=lambda **_kw: _FakeOutputStream(written_chunks=written_chunks),
        )
        self.assertTrue(svc.initialize())

        levels: list[float] = []
        completed: list[bool] = []
        tricky_text = "Python's $(calc.exe); \"quotes\" & pipes | work safely!"
        ok = svc.speak(
            tricky_text,
            on_level=levels.append,
            on_complete=completed.append,
            blocking=True,
        )
        self.assertTrue(ok)
        self.assertEqual(completed, [True])
        self.assertTrue(any(lvl > 0.05 for lvl in levels))
        self.assertEqual(levels[-1], 0.0)
        self.assertGreater(len(written_chunks), 0)
        # Arbitrary text went strictly via stdin, never embedded in PS source
        self.assertEqual(captured_runs[0][1]["input"], tricky_text)
        # Temp WAV reliably cleaned up
        self.assertTrue(all(not p.exists() for p in created_wavs))

        # Verify stereo PCM WAV loading
        with tempfile.TemporaryDirectory() as tmp:
            stereo_wav = Path(tmp) / "stereo.wav"
            _write_test_wav(stereo_wav, tone, sr=22050, channels=2)
            pcm, sr = load_wav_pcm_float32(stereo_wav)
            self.assertEqual(sr, 22050)
            self.assertEqual(pcm.ndim, 1)
            self.assertEqual(len(pcm), len(tone))

    def test_interruption_concurrent_prevention_synthesis_failure_and_shutdown(self):
        long_tone = 0.2 * np.ones(22050, dtype=np.float32)  # 1.0 s
        created_wavs: list[Path] = []

        def _fake_runner(cmd, **kw):
            if "input" not in kw:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"VOICES:{DEFAULT_TTS_VOICE}\n", stderr="")
            import base64
            ps_src = base64.b64decode(cmd[-1]).decode("utf-16le")
            for line in ps_src.splitlines():
                if "SetOutputToWaveFile(" in line:
                    p = Path(line.split("SetOutputToWaveFile('", 1)[1].rsplit("'", 1)[0])
                    created_wavs.append(p)
                    _write_test_wav(p, long_tone, sr=22050)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        chunks_written: list[np.ndarray] = []
        svc = TTSService(
            runner_fn=_fake_runner,
            stream_factory=lambda **_kw: _FakeOutputStream(write_delay_s=0.03, written_chunks=chunks_written),
        )
        self.assertTrue(svc.initialize())

        done_flags: list[bool] = []
        levels: list[float] = []
        started = threading.Event()
        self.assertTrue(
            svc.speak(
                "Long sentence for interruption test.",
                on_start=started.set,
                on_level=levels.append,
                on_complete=done_flags.append,
                blocking=False,
            )
        )
        self.assertTrue(started.wait(timeout=2.0))
        svc.interrupt()
        self.assertEqual(done_flags, [False])
        self.assertEqual(levels[-1], 0.0)
        self.assertLess(len(chunks_written), 25)
        self.assertTrue(all(not p.exists() for p in created_wavs))

        # Shutdown during active playback stops cleanly and rejects subsequent speak()
        started2 = threading.Event()
        svc.speak("Another sentence.", on_start=started2.set, blocking=False)
        self.assertTrue(started2.wait(timeout=2.0))
        svc.shutdown()
        self.assertFalse(svc.is_available())
        self.assertFalse(svc.speak("Should not play"))

        # Timeout failure returns False without crashing
        def _timeout_runner(cmd, **kw):
            if "input" not in kw:
                return subprocess.CompletedProcess(cmd, 0, stdout=f"VOICES:{DEFAULT_TTS_VOICE}\n", stderr="")
            raise subprocess.TimeoutExpired(cmd, 1.0)

        svc_to = TTSService(runner_fn=_timeout_runner)
        self.assertTrue(svc_to.initialize())
        self.assertFalse(svc_to.speak("Hello", blocking=True))
        self.assertIn("timed out", (svc_to.last_error or "").lower())


class ConversationMemoryAndFeedbackTests(unittest.TestCase):
    def test_microphone_gating_discards_tts_frames_and_resumes_for_wake_word(self):
        cap = AudioCapture()
        seg = SpeechSegmenter(preroll_provider=cap.get_preroll_snapshot, adaptive_threshold=False)
        loud = np.full(CHUNK_SIZE, 0.25, dtype=np.float32)

        # While muted during TTS playback, loud speaker frames must NOT form a segment
        seg.set_muted(True)
        for _ in range(10):
            seg.process_frame(loud, 0.25)
        cap.clear_preroll()
        self.assertTrue(seg.utterance_queue.empty())

        # Unmute and immediately speak -> segmenter captures cleanly
        seg.set_muted(False)
        for _ in range(4):
            seg.process_frame(loud, 0.25)
        silent = np.zeros(CHUNK_SIZE, dtype=np.float32)
        for _ in range(18):
            seg.process_frame(silent, 0.0)
        self.assertFalse(seg.utterance_queue.empty())
        queued = seg.utterance_queue.get_nowait()
        self.assertGreaterEqual(queued.active_chunks, 2)

    def test_three_turn_conversation_memory_and_followup_resolution(self):
        chrome = CatalogEntry(
            app_id="chrome",
            display_name="Google Chrome",
            aliases=("chrome",),
            launch_method="executable",
            executable_path=Path(r"C:\Apps\chrome.exe"),
            shortcut_path=None,
            aumid=None,
            source="core_builtin",
            sources_seen=("core_builtin",),
        )
        catalog = AppCatalog(
            entries=(chrome,),
            alias_index={"chrome": (chrome,)},
            rejected_entries=(),
            stats=DiscoveryStats(
                by_source={"core_builtin": 1},
                total_raw_candidates=1,
                total_catalog_entries=1,
                duplicates_merged=0,
                rejected_count=0,
                ambiguous_alias_count=0,
                elapsed_ms=1.0,
            ),
        )

        recorded_requests: list[list[dict]] = []
        replies = iter(
            [
                "Python is a high-level programming language.",
                "Python is used in web backends, automation, and AI.",
                "For example: print('Hello, Tet!')",
                "Sure, ask away!",
            ]
        )

        class _FakeResp:
            def __init__(self, reply_text: str):
                payload = {
                    "intent": "GENERAL_CONVERSATION",
                    "target": None,
                    "desktop_number": None,
                    "confidence": 0.95,
                    "needs_clarification": False,
                    "reply": reply_text,
                }
                self._raw = json.dumps({"message": {"content": json.dumps(payload)}}).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def fake_opener(req, _timeout):
            body = json.loads(req.data.decode("utf-8"))
            recorded_requests.append(body["messages"])
            return _FakeResp(next(replies))

        router = IntentRouter(
            client=OllamaIntentClient(opener_fn=fake_opener, cooldown_s=0.0),
            catalog=catalog,
            max_history_turns=3,
        )

        router.route("What is Python?")
        router.route("Where is it used?")
        router.route("Can you give me an example?")
        router.route("One more question")

        # Turn 2 includes Turn 1 in history
        self.assertEqual(recorded_requests[1][1]["content"], "What is Python?")
        self.assertEqual(recorded_requests[1][2]["content"], "Python is a high-level programming language.")
        # Turn 4 is bounded to at most 3 prior user/assistant turns (6 history + 1 system + 1 current = 8)
        self.assertEqual(len(recorded_requests[3]), 8)
        self.assertEqual(len(router.get_conversation_history()), 3)

        router.clear_history()
        self.assertEqual(router.get_conversation_history(), ())

    def test_assistant_spoken_conversation_confirmation_and_responding_lifecycle(self):
        fake_ui = _FakeUI()
        spoken_calls: list[str] = []

        class _FakeTTS:
            voice_name = DEFAULT_TTS_VOICE

            def __init__(self):
                self.available = True
                self.interrupted = False

            def initialize(self) -> bool:
                return True

            def is_available(self) -> bool:
                return self.available

            def speak(self, text: str, *, on_level=None, blocking: bool = False, **_kw) -> bool:
                spoken_calls.append(text)
                if on_level is not None:
                    on_level(0.75)
                    on_level(0.0)
                return True

            def interrupt(self) -> None:
                self.interrupted = True

            def shutdown(self) -> None:
                self.available = False

        firefox = CatalogEntry(
            app_id="aumid:firefox",
            display_name="Firefox",
            aliases=("firefox",),
            launch_method="aumid",
            executable_path=None,
            shortcut_path=None,
            aumid="Mozilla.Firefox_n80bbvh6b1yt2!App",
            source="apps_folder",
            sources_seen=("apps_folder",),
        )
        chrome = CatalogEntry(
            app_id="chrome",
            display_name="Google Chrome",
            aliases=("chrome",),
            launch_method="executable",
            executable_path=Path(r"C:\Apps\chrome.exe"),
            shortcut_path=None,
            aumid=None,
            source="core_builtin",
            sources_seen=("core_builtin",),
        )
        catalog = AppCatalog(
            entries=(chrome, firefox),
            alias_index={"chrome": (chrome,), "firefox": (firefox,)},
            rejected_entries=(),
            stats=DiscoveryStats(
                by_source={"core_builtin": 1, "apps_folder": 1},
                total_raw_candidates=2,
                total_catalog_entries=2,
                duplicates_merged=0,
                rejected_count=0,
                ambiguous_alias_count=0,
                elapsed_ms=1.0,
            ),
        )

        ai_payloads = iter(
            [
                {
                    "intent": "GENERAL_CONVERSATION",
                    "target": None,
                    "desktop_number": None,
                    "confidence": 0.95,
                    "needs_clarification": False,
                    "reply": "I'm doing great, ready to help!",
                },
                {
                    "intent": "CLOSE_APPLICATION",
                    "target": "Firefox",
                    "desktop_number": None,
                    "confidence": 0.95,
                    "needs_clarification": False,
                    "reply": "Closing Firefox.",
                },
            ]
        )

        class _FakeResp:
            def __init__(self, payload: dict):
                self._raw = json.dumps({"message": {"content": json.dumps(payload)}}).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        ai_call_count = {"n": 0}

        def fake_opener(_req, _timeout):
            ai_call_count["n"] += 1
            return _FakeResp(next(ai_payloads))

        popen_calls = []
        from window_controller import WindowController, WindowInfo

        win_ctrl = WindowController(
            window_enumerator=lambda: [
                WindowInfo(
                    301,
                    3301,
                    "Mozilla Firefox",
                    "ApplicationFrameWindow",
                    "",
                    "applicationframehost.exe",
                    child_aumids=("mozilla.firefox_n80bbvh6b1yt2!app",),
                )
            ],
            post_close_fn=lambda _h: True,
            current_pid_fn=lambda: 9999,
        )
        executor = CommandExecutor(
            catalog=catalog,
            popen_fn=lambda args, **kw: popen_calls.append(args),
            file_exists_fn=lambda _p: True,
            window_controller=win_ctrl,
            intent_router=IntentRouter(
                client=OllamaIntentClient(opener_fn=fake_opener, cooldown_s=0.0),
                catalog=catalog,
            ),
        )
        fake_tts = _FakeTTS()
        assistant = TetAssistant(
            ui=fake_ui,
            hotkey_monitor=_FakeHotkeyMonitor(),
            command_executor=executor,
            tts_service=fake_tts,
        )

        transcripts = iter(
            [
                "How are you?",
                "Open Chrome.",
                "I don't need Firefox anymore. Close it.",
                "No.",
            ]
        )
        assistant.transcribe_audio = lambda _a, initial_prompt=None: next(transcripts)

        # 1. General conversation -> RESPONDING -> COMPLETED -> IDLE
        assistant._set_state("LISTENING")
        assistant.process_segment(SpeechSegment(1, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
        self.assertEqual(spoken_calls[-1], "I'm doing great, ready to help!")
        self.assertEqual(fake_ui.states[-2:], ["RESPONDING", "COMPLETED"])
        self.assertFalse(assistant.segmenter.is_muted())

        # 2. Direct command bypasses Qwen (ai_call_count stays 1) and speaks confirmation
        assistant._set_state("LISTENING")
        assistant.process_segment(SpeechSegment(2, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
        self.assertEqual(ai_call_count["n"], 1)
        self.assertEqual(spoken_calls[-1], "Opened Google Chrome.")
        self.assertEqual(len(popen_calls), 1)

        # 3. AI-inferred close speaks confirmation prompt, waits in LISTENING, then cancels cleanly
        assistant._set_state("LISTENING")
        assistant.process_segment(SpeechSegment(3, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
        self.assertIn("Confirm closing Firefox", spoken_calls[-1])
        self.assertEqual(assistant.state, "LISTENING")
        assistant.process_segment(SpeechSegment(4, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
        self.assertEqual(spoken_calls[-1], "Cancelled closing Firefox.")
        self.assertEqual(fake_ui.states[-1], "COMPLETED")

        assistant.stop()
        self.assertFalse(fake_tts.is_available())
        self.assertEqual(executor._intent_router.get_conversation_history(), ())


class ConversationRoutingAndRecoveryTests(unittest.TestCase):
    """Tests for Phase 3 Step 4 conversation routing, error preservation, cooldown recovery, and UI lifecycle."""

    @staticmethod
    def _build_catalog() -> AppCatalog:
        chrome = CatalogEntry(
            app_id="chrome",
            display_name="Google Chrome",
            aliases=("chrome",),
            launch_method="executable",
            executable_path=Path(r"C:\Apps\chrome.exe"),
            shortcut_path=None,
            aumid=None,
            source="core_builtin",
            sources_seen=("core_builtin",),
        )
        return AppCatalog(
            entries=(chrome,),
            alias_index={"chrome": (chrome,)},
            rejected_entries=(),
            stats=DiscoveryStats(
                by_source={"core_builtin": 1},
                total_raw_candidates=1,
                total_catalog_entries=1,
                duplicates_merged=0,
                rejected_count=0,
                ambiguous_alias_count=0,
                elapsed_ms=1.0,
            ),
        )

    @staticmethod
    def _make_fake_ui_and_hotkey():
        class _FakeUI:
            def __init__(self):
                self.states = []
                self.levels = []
                self.response_levels = []
                self.quit_requested = type(
                    "_Sig", (), {"connect": lambda _s, _cb: None}
                )()

            def set_state(self, state):
                self.states.append(state)

            def set_audio_level(self, level):
                self.levels.append(level)

            def set_response_level(self, level):
                self.response_levels.append(level)

            def set_hotkey_progress(self, _p):
                pass

            def set_activation_progress(self, _p):
                pass

        class _FakeHotkeyMonitor:
            def __init__(self):
                sig = type("_Sig", (), {"connect": lambda _s, _cb: None})()
                self.holding_changed = sig
                self.hold_progress = sig
                self.activated = sig

            def set_enabled(self, _e):
                pass

            def start(self):
                pass

            def stop(self):
                pass

        return _FakeUI(), _FakeHotkeyMonitor()

    @staticmethod
    def _make_json_response(payload: dict):
        class _FakeResp:
            def __init__(self, data: dict):
                self._raw = json.dumps({"message": {"content": json.dumps(data)}}).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        return _FakeResp(payload)

    def test_timeout_default_and_configurable(self):
        self.assertEqual(DEFAULT_OLLAMA_TIMEOUT_S, 25.0)
        seen_timeouts = []

        def opener(_req, timeout):
            seen_timeouts.append(timeout)
            return self._make_json_response(
                {
                    "intent": "GENERAL_CONVERSATION",
                    "target": None,
                    "desktop_number": None,
                    "confidence": 0.95,
                    "needs_clarification": False,
                    "reply": "I'm Tet.",
                }
            )

        client_default = OllamaIntentClient(opener_fn=opener)
        client_default.classify_intent("Who are you?", system_prompt="sys")
        client_custom = OllamaIntentClient(timeout_s=12.5, opener_fn=opener)
        client_custom.classify_intent("Who are you?", system_prompt="sys", timeout_s=7.0)
        self.assertEqual(seen_timeouts, [25.0, 7.0])

    def test_ollama_timeout_unavailable_error_preservation_and_spoken_feedback(self):
        import urllib.error

        catalog = self._build_catalog()

        # 1. Timeout -> preserved error + friendly spoken feedback (no raw exception)
        def timeout_opener(_req, _timeout):
            raise TimeoutError("timed out after 25.0s")

        executor_timeout = CommandExecutor(
            catalog=catalog,
            popen_fn=lambda *_a, **_kw: None,
            file_exists_fn=lambda _p: True,
            intent_router=IntentRouter(
                client=OllamaIntentClient(opener_fn=timeout_opener, cooldown_s=0.0),
                catalog=catalog,
            ),
        )
        res_timeout = executor_timeout.execute("Who are you?")
        self.assertFalse(res_timeout.matched)
        self.assertEqual(res_timeout.intent_source, "fallback")
        self.assertIn("timed out", (res_timeout.error or "").lower())
        self.assertNotIn("Unknown or unsupported", res_timeout.message)
        spoken_timeout = format_spoken_feedback(res_timeout)
        self.assertEqual(spoken_timeout, "My local AI is taking too long. Please try again.")

        # 2. Unavailable -> preserved error + friendly spoken feedback + deterministic commands still work
        popen_calls = []

        def unavailable_opener(_req, _timeout):
            raise urllib.error.URLError(ConnectionRefusedError("WinError 10061"))

        executor_unavail = CommandExecutor(
            catalog=catalog,
            popen_fn=lambda args, **kw: popen_calls.append(args),
            file_exists_fn=lambda _p: True,
            intent_router=IntentRouter(
                client=OllamaIntentClient(opener_fn=unavailable_opener, cooldown_s=15.0),
                catalog=catalog,
            ),
        )
        res_unavail = executor_unavail.execute("Who are you?")
        self.assertFalse(res_unavail.matched)
        self.assertEqual(res_unavail.intent_source, "fallback")
        self.assertIn("unavailable", (res_unavail.error or "").lower())
        spoken_unavail = format_spoken_feedback(res_unavail)
        self.assertEqual(spoken_unavail, "My local AI is currently unavailable. Please try again.")
        self.assertNotIn("10061", spoken_unavail)

        # Deterministic command bypasses Ollama and still launches Chrome
        det_res = executor_unavail.execute("Open Chrome.")
        self.assertTrue(det_res.matched)
        self.assertTrue(det_res.executed)
        self.assertEqual(len(popen_calls), 1)

    def test_circuit_breaker_cooldown_and_recovery(self):
        catalog = self._build_catalog()
        calls = {"n": 0}

        def flaky_opener(_req, _timeout):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("simulated timeout")
            return self._make_json_response(
                {
                    "intent": "GENERAL_CONVERSATION",
                    "target": None,
                    "desktop_number": None,
                    "confidence": 0.96,
                    "needs_clarification": False,
                    "reply": "I am Tet, back online.",
                }
            )

        client = OllamaIntentClient(opener_fn=flaky_opener, cooldown_s=0.08)
        executor = CommandExecutor(
            catalog=catalog,
            popen_fn=lambda *_a, **_kw: None,
            file_exists_fn=lambda _p: True,
            intent_router=IntentRouter(client=client, catalog=catalog),
        )

        # First call times out and trips cooldown
        r1 = executor.execute("Who are you?")
        self.assertFalse(r1.matched)
        self.assertIn("timed out", (r1.error or "").lower())

        # Immediate second call hits cooldown without invoking opener
        r2 = executor.execute("Who are you?")
        self.assertFalse(r2.matched)
        self.assertIn("cooldown", (r2.error or "").lower())
        self.assertEqual(calls["n"], 1)
        self.assertEqual(
            format_spoken_feedback(r2),
            "My local AI is cooling down after an error. Please try again in a moment.",
        )

        # After cooldown expires, Tet retries and succeeds
        time.sleep(0.12)
        r3 = executor.execute("Who are you?")
        self.assertTrue(r3.matched)
        self.assertEqual(r3.command_name, "general_conversation")
        self.assertEqual(r3.message, "I am Tet, back online.")
        self.assertEqual(calls["n"], 2)

    def test_ui_state_transitions_for_tts_failure_and_empty_response(self):
        catalog = self._build_catalog()
        fake_ui, fake_hotkey = self._make_fake_ui_and_hotkey()

        class _FailingTTS:
            def __init__(self, should_fail: bool = True):
                self.should_fail = should_fail
                self.calls = []

            def initialize(self) -> bool:
                return True

            def is_available(self) -> bool:
                return True

            def speak(self, text: str, *, on_start=None, on_level=None, blocking: bool = False, **_kw) -> bool:
                self.calls.append(text)
                if self.should_fail:
                    return False
                if on_start is not None:
                    on_start()
                if on_level is not None:
                    on_level(0.5)
                    on_level(0.0)
                return True

            def interrupt(self) -> None:
                pass

            def shutdown(self) -> None:
                pass

        def ok_opener(_req, _timeout):
            return self._make_json_response(
                {
                    "intent": "GENERAL_CONVERSATION",
                    "target": None,
                    "desktop_number": None,
                    "confidence": 0.95,
                    "needs_clarification": False,
                    "reply": "Hello there!",
                }
            )

        tts = _FailingTTS(should_fail=True)
        executor = CommandExecutor(
            catalog=catalog,
            popen_fn=lambda *_a, **_kw: None,
            file_exists_fn=lambda _p: True,
            intent_router=IntentRouter(
                client=OllamaIntentClient(opener_fn=ok_opener, cooldown_s=0.0),
                catalog=catalog,
            ),
        )
        assistant = TetAssistant(
            ui=fake_ui,
            hotkey_monitor=fake_hotkey,
            command_executor=executor,
            tts_service=tts,
        )
        assistant.transcribe_audio = lambda _a, initial_prompt=None: "Who are you?"

        # 1. TTS failure -> THINKING -> IDLE (no RESPONDING, no COMPLETED)
        assistant._set_state("LISTENING")
        fake_ui.states.clear()
        assistant.process_segment(SpeechSegment(1, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
        self.assertEqual(fake_ui.states, ["THINKING", "IDLE"])
        self.assertNotIn("RESPONDING", fake_ui.states)
        self.assertNotIn("COMPLETED", fake_ui.states)

        # 2. Empty response -> _speak_response returns False without RESPONDING
        fake_ui.states.clear()
        self.assertFalse(assistant._speak_response("   "))
        self.assertEqual(fake_ui.states, [])

        # 3. TTS succeeds -> THINKING -> RESPONDING -> COMPLETED
        tts.should_fail = False
        assistant._set_state("LISTENING")
        fake_ui.states.clear()
        assistant.process_segment(SpeechSegment(2, np.zeros(1600, dtype=np.float32), 4, 0.1, 0.1))
        self.assertEqual(fake_ui.states, ["THINKING", "RESPONDING", "COMPLETED"])
        assistant.stop()


class LeftCtrlInterruptionTests(unittest.TestCase):
    """Tests for Left Ctrl speech interruption, pre-playback race prevention, and stream abort."""

    def test_stream_abort_on_interrupt_vs_stop_on_normal_completion(self):
        samples = np.ones(22050 * 2, dtype=np.float32) * 0.2
        streams: list[_FakeOutputStream] = []

        def _runner(cmd, **kw):
            if "input" not in kw:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=f"VOICES:{DEFAULT_TTS_VOICE}\n", stderr=""
                )
            import base64
            ps_src = base64.b64decode(cmd[-1]).decode("utf-16le")
            wav_path = None
            for line in ps_src.splitlines():
                if "SetOutputToWaveFile(" in line:
                    wav_path = Path(line.split("SetOutputToWaveFile('", 1)[1].rsplit("'", 1)[0])
                    break
            assert wav_path is not None
            _write_test_wav(wav_path, samples, sr=22050, channels=1)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        def _stream_factory(**_kw):
            st = _FakeOutputStream(write_delay_s=0.025)
            streams.append(st)
            return st

        svc = TTSService(runner_fn=_runner, stream_factory=_stream_factory)
        self.assertTrue(svc.initialize())

        # 1. Normal completion calls stop() and not abort()
        self.assertTrue(svc.speak("Short normal speech.", blocking=True))
        self.assertTrue(streams[-1].stopped)
        self.assertFalse(streams[-1].aborted)
        self.assertTrue(streams[-1].closed)

        # 2. Pre-playback interrupt() is not cleared and skips speak()
        svc.interrupt()
        self.assertFalse(svc.speak("Skipped due to pre-interrupt.", blocking=True))
        self.assertEqual(len(streams), 1)

        # 3. Interrupted active playback calls abort() and not stop(), then next speak() works
        started = threading.Event()
        self.assertTrue(
            svc.speak("Interrupted active speech.", on_start=started.set, blocking=False)
        )
        self.assertTrue(started.wait(timeout=2.0))
        svc.interrupt()
        self.assertTrue(streams[-1].aborted)
        self.assertFalse(streams[-1].stopped)
        self.assertTrue(streams[-1].closed)

        # Next normal playback after interruption succeeds cleanly
        self.assertTrue(svc.speak("Recovered normal speech.", blocking=True))
        self.assertTrue(streams[-1].stopped)
        self.assertFalse(streams[-1].aborted)
        svc.shutdown()

    def test_left_ctrl_interrupts_active_playback_without_entering_listening(self):
        from hotkey_monitor import LeftCtrlMonitor

        fake_ui, _ = ConversationRoutingAndRecoveryTests._make_fake_ui_and_hotkey()
        pressed = {"v": False}
        now = {"t": 0.0}
        mon = LeftCtrlMonitor(
            hold_seconds=5.0,
            grace_seconds=0.4,
            key_state_fn=lambda: pressed["v"],
            clock_fn=lambda: now["t"],
        )
        mon.set_enabled(True)

        samples = np.ones(22050 * 2, dtype=np.float32) * 0.2
        streams: list[_FakeOutputStream] = []

        def _runner(cmd, **kw):
            if "input" not in kw:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=f"VOICES:{DEFAULT_TTS_VOICE}\n", stderr=""
                )
            import base64
            ps_src = base64.b64decode(cmd[-1]).decode("utf-16le")
            wav_path = None
            for line in ps_src.splitlines():
                if "SetOutputToWaveFile(" in line:
                    wav_path = Path(line.split("SetOutputToWaveFile('", 1)[1].rsplit("'", 1)[0])
                    break
            assert wav_path is not None
            _write_test_wav(wav_path, samples, sr=22050, channels=1)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        svc = TTSService(
            runner_fn=_runner,
            stream_factory=lambda **_kw: streams.append(_FakeOutputStream(write_delay_s=0.02))
            or streams[-1],
        )
        self.assertTrue(svc.initialize())

        assistant = TetAssistant(
            ui=fake_ui,
            hotkey_monitor=mon,
            command_executor=CommandExecutor(
                catalog=ConversationRoutingAndRecoveryTests._build_catalog(),
                popen_fn=lambda *_a, **_kw: None,
                file_exists_fn=lambda _p: True,
            ),
            tts_service=svc,
        )
        assistant.model = object()

        # 1. Idle 5-second Left Ctrl hold activates LISTENING as before
        assistant._set_state("IDLE")
        pressed["v"] = True
        now["t"] = 1.0
        mon.poll()
        now["t"] = 1.5
        mon.poll()
        self.assertEqual(assistant.state, "ACTIVATING")
        now["t"] = 6.1
        mon.poll()
        self.assertEqual(assistant.state, "LISTENING")
        pressed["v"] = False
        mon.poll()

        # 2. Left Ctrl already held before _speak_response() skips playback
        assistant._set_state("THINKING")
        pressed["v"] = True
        self.assertTrue(mon.is_holding)
        self.assertFalse(assistant._speak_response("Should not play while held."))
        self.assertEqual(len(streams), 0)
        pressed["v"] = False
        mon.poll()

        # 3. 5-second _on_hotkey_activated() while THINKING/speaking interrupts playback and does NOT enter LISTENING
        assistant._speech_interrupted_during_turn = False
        svc.clear_pending_interrupt()
        started = threading.Event()
        result_box = {"ok": None}

        def _speak_bg():
            orig_speak = svc.speak

            def _wrapped(text, **kw):
                orig_on_start = kw.get("on_start")

                def _both():
                    if orig_on_start:
                        orig_on_start()
                    started.set()

                kw["on_start"] = _both
                return orig_speak(text, **kw)

            svc.speak = _wrapped
            result_box["ok"] = assistant._speak_response("Long speaking response.")
            svc.speak = orig_speak

        t = threading.Thread(target=_speak_bg, daemon=True)
        t.start()
        self.assertTrue(started.wait(timeout=2.0))
        assistant._on_hotkey_activated()
        t.join(timeout=2.0)

        self.assertFalse(result_box["ok"])
        self.assertTrue(streams[-1].aborted)
        self.assertNotEqual(assistant.state, "LISTENING")
        self.assertFalse(assistant.segmenter.is_muted())
        assistant.stop()


if __name__ == "__main__":
    unittest.main()
