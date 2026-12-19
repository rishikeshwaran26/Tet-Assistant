import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tts_service import (
    ALTERNATIVE_TTS_VOICE,
    AUDITION_VOICE_BY_LABEL,
    DEFAULT_KOKORO_MODEL_DIR,
    DEFAULT_KOKORO_SPEAKER_ID,
    DEFAULT_KOKORO_SPEAKER_NAME,
    DEFAULT_KOKORO_VOICE_LABEL,
    DEFAULT_TTS_BACKEND,
    DEFAULT_TTS_VOICE,
    KOKORO_AUDITION_VOICES,
    KOKORO_TTS_BACKEND,
    SherpaKokoroBackend,
    TTSService,
)
from voice_audition import (
    AUDITION_SENTENCE_1,
    AUDITION_SENTENCE_2,
    AUDITION_TEXT,
    AuditionController,
    VoiceAuditionWindow,
)


class _ConcurrencyTrackingOutputStream:
    """Fake sounddevice.OutputStream tracking active overlap, abort(), and stop()."""

    active_count = 0
    max_active_count = 0
    lock = threading.Lock()

    def __init__(self, *, write_delay_s: float = 0.02):
        self.write_delay_s = write_delay_s
        self.written_chunks: list[np.ndarray] = []
        self.aborted = False
        self.stopped = False
        self.closed = False

    def write(self, data: np.ndarray) -> None:
        if self.write_delay_s > 0:
            time.sleep(self.write_delay_s)
        self.written_chunks.append(np.asarray(data).copy())

    def abort(self) -> None:
        self.aborted = True

    def stop(self) -> None:
        self.stopped = True

    def __enter__(self):
        with self.lock:
            _ConcurrencyTrackingOutputStream.active_count += 1
            _ConcurrencyTrackingOutputStream.max_active_count = max(
                _ConcurrencyTrackingOutputStream.max_active_count,
                _ConcurrencyTrackingOutputStream.active_count,
            )
        return self

    def __exit__(self, *_args):
        with self.lock:
            _ConcurrencyTrackingOutputStream.active_count = max(
                0, _ConcurrencyTrackingOutputStream.active_count - 1
            )
        self.closed = True
        return False


class _FakeKokoroEngine:
    """Fast deterministic fake Sherpa-ONNX engine for unit tests."""

    num_speakers = 54
    sample_rate = 24000

    def __init__(self, synth_delay_s: float = 0.05):
        self.synth_delay_s = synth_delay_s
        self.calls: list[tuple[str, int, float]] = []

    def generate(self, text: str, *, sid: int = 0, speed: float = 1.0):
        self.calls.append((text, sid, speed))
        if self.synth_delay_s > 0:
            time.sleep(self.synth_delay_s)
        freq = 220.0 + (sid * 15.0)
        t = np.arange(12000, dtype=np.float32) / float(self.sample_rate)
        samples = (0.2 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
        return type("_Audio", (), {"samples": samples, "sample_rate": self.sample_rate})()


class KokoroAuditionUnitTests(unittest.TestCase):
    """Offline mocked unit tests for speaker mapping, Zira preservation, switching, Stop, and UI."""

    def test_default_voice_is_female_voice_08_af_kore_and_twenty_voices_mapped(self):
        self.assertEqual(DEFAULT_TTS_BACKEND, "sherpa_kokoro")
        self.assertEqual(DEFAULT_KOKORO_VOICE_LABEL, "Female Voice 08")
        self.assertEqual(DEFAULT_KOKORO_SPEAKER_NAME, "af_kore")
        self.assertEqual(DEFAULT_KOKORO_SPEAKER_ID, 5)
        self.assertEqual(DEFAULT_TTS_VOICE, "Microsoft Zira Desktop")
        self.assertEqual(ALTERNATIVE_TTS_VOICE, "Microsoft David Desktop")
        self.assertIn(AUDITION_SENTENCE_1, AUDITION_TEXT)
        self.assertIn(AUDITION_SENTENCE_2, AUDITION_TEXT)

        default_svc = TTSService()
        self.assertEqual(default_svc.backend_name, "sherpa_kokoro")
        self.assertEqual(default_svc.speaker_id, 5)
        self.assertEqual(default_svc.voice_name, "Female Voice 08 (af_kore)")
        self.assertTrue(default_svc.enable_sapi_fallback)

        self.assertEqual(len(KOKORO_AUDITION_VOICES), 20)
        females = [v for v in KOKORO_AUDITION_VOICES if v.gender == "female"]
        males = [v for v in KOKORO_AUDITION_VOICES if v.gender == "male"]
        self.assertEqual([v.label for v in females], [f"Female Voice {i:02d}" for i in range(1, 11)])
        self.assertEqual([v.label for v in males], [f"Male Voice {i:02d}" for i in range(1, 11)])
        self.assertEqual(AUDITION_VOICE_BY_LABEL["Female Voice 08"].speaker_name, "af_kore")
        self.assertEqual(AUDITION_VOICE_BY_LABEL["Female Voice 08"].speaker_id, 5)
        self.assertEqual(len({v.speaker_id for v in KOKORO_AUDITION_VOICES}), 20)
        self.assertEqual(len({v.speaker_name for v in KOKORO_AUDITION_VOICES}), 20)

    def test_missing_kokoro_model_files_fail_cleanly_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            svc = TTSService(
                backend=KOKORO_TTS_BACKEND,
                kokoro_model_dir=Path(tmp) / "missing_model",
            )
            self.assertFalse(svc.initialize())
            self.assertFalse(svc.is_available())
            self.assertIn("not found", (svc.last_error or "").lower())
            self.assertFalse(svc.speak("Hello"))

    def test_play_stop_switching_and_no_overlapping_playback(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            (mdir / "model.int8.onnx").write_bytes(b"stub")
            (mdir / "voices.bin").write_bytes(b"stub")
            (mdir / "tokens.txt").write_bytes(b"stub")
            (mdir / "espeak-ng-data").mkdir()

            fake_engine = _FakeKokoroEngine(synth_delay_s=0.02)
            streams: list[_ConcurrencyTrackingOutputStream] = []
            _ConcurrencyTrackingOutputStream.active_count = 0
            _ConcurrencyTrackingOutputStream.max_active_count = 0

            def _stream_factory(**_kw):
                st = _ConcurrencyTrackingOutputStream(write_delay_s=0.03)
                streams.append(st)
                return st

            backend = SherpaKokoroBackend(
                model_dir=mdir,
                tts_factory=lambda **_kw: fake_engine,
            )
            svc = TTSService(kokoro_backend=backend, stream_factory=_stream_factory)
            self.assertTrue(svc.initialize())
            self.assertEqual(len(svc.installed_voices), 20)

            started1 = threading.Event()
            self.assertTrue(
                svc.speak(
                    AUDITION_TEXT,
                    speaker_id=AUDITION_VOICE_BY_LABEL["Female Voice 01"].speaker_id,
                    on_start=started1.set,
                    blocking=False,
                )
            )
            self.assertTrue(started1.wait(timeout=2.0))

            # Switching directly to Male Voice 02 must interrupt Voice 01 cleanly with zero overlap
            done2 = threading.Event()
            self.assertTrue(
                svc.speak(
                    AUDITION_TEXT,
                    speaker_id=AUDITION_VOICE_BY_LABEL["Male Voice 02"].speaker_id,
                    on_complete=lambda _ok: done2.set(),
                    blocking=False,
                )
            )
            self.assertTrue(done2.wait(timeout=3.0))
            self.assertTrue(streams[0].aborted)
            self.assertTrue(streams[-1].stopped)
            self.assertLessEqual(_ConcurrencyTrackingOutputStream.max_active_count, 1)

            # Active playback can be stopped cleanly via interrupt()
            started3 = threading.Event()
            done3 = threading.Event()
            svc.speak(
                AUDITION_TEXT,
                speaker_id=AUDITION_VOICE_BY_LABEL["Female Voice 05"].speaker_id,
                on_start=started3.set,
                on_complete=lambda _ok: done3.set(),
                blocking=False,
            )
            self.assertTrue(started3.wait(timeout=2.0))
            svc.interrupt()
            self.assertTrue(done3.wait(timeout=2.0))
            self.assertTrue(streams[-1].aborted)
            svc.shutdown()
            self.assertFalse(svc.is_available())

    def test_existing_sapi_zira_backend_and_automatic_fallback_work(self):
        def _fake_runner(cmd, **kw):
            if "input" not in kw:
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=f"VOICES:{DEFAULT_TTS_VOICE}|{ALTERNATIVE_TTS_VOICE}\n", stderr=""
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="unused")

        svc = TTSService(runner_fn=_fake_runner)
        self.assertEqual(svc.backend_name, "sapi")
        self.assertEqual(svc.voice_name, "Microsoft Zira Desktop")
        self.assertTrue(svc.initialize())
        svc.shutdown()

        # Automatic fallback to Microsoft Zira Desktop when Kokoro model dir is missing
        with tempfile.TemporaryDirectory() as tmp:
            fb_svc = TTSService(
                backend=KOKORO_TTS_BACKEND,
                kokoro_model_dir=Path(tmp) / "missing_kokoro",
                enable_sapi_fallback=True,
                runner_fn=_fake_runner,
            )
            self.assertTrue(fb_svc.initialize())
            self.assertTrue(fb_svc.using_sapi_fallback)
            self.assertEqual(fb_svc.backend_name, "sapi")
            self.assertEqual(fb_svc.voice_name, "Microsoft Zira Desktop")
            fb_svc.shutdown()

    def test_left_ctrl_interruption_and_mic_gating_with_default_kokoro_backend(self):
        from hotkey_monitor import LeftCtrlMonitor
        from command_executor import CommandExecutor
        from tet import TetAssistant

        class _Sig:
            def connect(self, _cb):
                pass

        class _FakeUI:
            def __init__(self):
                self.states = []
                self.quit_requested = _Sig()

            def set_state(self, state):
                self.states.append(state)

            def set_audio_level(self, _l):
                pass

            def set_response_level(self, _l):
                pass

            def set_activation_progress(self, _p):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            (mdir / "model.int8.onnx").write_bytes(b"stub")
            (mdir / "voices.bin").write_bytes(b"stub")
            (mdir / "tokens.txt").write_bytes(b"stub")
            (mdir / "espeak-ng-data").mkdir()

            streams = []
            backend = SherpaKokoroBackend(
                model_dir=mdir,
                tts_factory=lambda **_kw: _FakeKokoroEngine(synth_delay_s=0.01),
            )
            svc = TTSService(
                kokoro_backend=backend,
                stream_factory=lambda **_kw: streams.append(
                    _ConcurrencyTrackingOutputStream(write_delay_s=0.03)
                )
                or streams[-1],
            )
            mon = LeftCtrlMonitor(hold_seconds=5.0, grace_seconds=0.4, key_state_fn=lambda: False)
            mon.set_enabled(True)
            assistant = TetAssistant(
                ui=_FakeUI(),
                hotkey_monitor=mon,
                command_executor=CommandExecutor(enable_ai_intent=False),
                tts_service=svc,
                enable_daily_routine=False,
                enable_ollama_autostart=False,
            )
            self.assertEqual(assistant.tts_service.speaker_id, 5)
            self.assertTrue(assistant.tts_service.initialize())

            muted_during_speak = []

            def _speak_thread():
                orig_write = _ConcurrencyTrackingOutputStream.write

                def _spy_write(st, data):
                    muted_during_speak.append(assistant.segmenter.is_muted())
                    orig_write(st, data)

                _ConcurrencyTrackingOutputStream.write = _spy_write
                try:
                    assistant._speak_response("Testing interruption with af_kore.")
                finally:
                    _ConcurrencyTrackingOutputStream.write = orig_write

            t = threading.Thread(target=_speak_thread, daemon=True)
            t.start()
            deadline = time.monotonic() + 2.0
            while not streams and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.05)
            assistant._on_hotkey_activated()
            t.join(timeout=2.0)

            self.assertTrue(any(muted_during_speak))
            self.assertFalse(assistant.segmenter.is_muted())
            self.assertTrue(streams[-1].aborted)
            assistant.stop()

    def test_pyside6_voice_audition_window_and_controller(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])

        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            (mdir / "model.int8.onnx").write_bytes(b"stub")
            (mdir / "voices.bin").write_bytes(b"stub")
            (mdir / "tokens.txt").write_bytes(b"stub")
            (mdir / "espeak-ng-data").mkdir()

            fake_engine = _FakeKokoroEngine(synth_delay_s=0.01)
            backend = SherpaKokoroBackend(model_dir=mdir, tts_factory=lambda **_kw: fake_engine)
            svc = TTSService(
                kokoro_backend=backend,
                stream_factory=lambda **_kw: _ConcurrencyTrackingOutputStream(write_delay_s=0.02),
            )
            ctrl = AuditionController(tts_service=svc)
            ready_done = threading.Event()
            ctrl.model_ready.connect(lambda _ok, _msg: ready_done.set())

            win = VoiceAuditionWindow(controller=ctrl, auto_start=True)
            self.assertEqual(len(win.play_buttons), 20)
            deadline = time.monotonic() + 3.0
            while not ready_done.is_set() and time.monotonic() < deadline:
                app.processEvents()
                time.sleep(0.01)
            app.processEvents()
            self.assertTrue(ready_done.is_set())
            self.assertTrue(all(btn.isEnabled() for btn in win.play_buttons.values()))

            # Click Play on Female Voice 01, then switch to Male Voice 03, then Stop
            win.play_buttons["Female Voice 01"].click()
            app.processEvents()
            self.assertIn("Female Voice 01", win.current_voice_label.text())

            win.play_buttons["Male Voice 03"].click()
            app.processEvents()
            self.assertIn("Male Voice 03", win.current_voice_label.text())

            for _ in range(15):
                app.processEvents()
                time.sleep(0.01)
            win.stop_button.click()
            app.processEvents()
            self.assertEqual(win.current_voice_label.text(), "Current voice: None")
            self.assertIn("Stopped", win.status_label.text())

            win.close()
            app.processEvents()
            self.assertFalse(svc.is_available())


class KokoroRealModelIntegrationTests(unittest.TestCase):
    """Real CPU synthesis check across all 20 selected Kokoro INT8 English voices."""

    @unittest.skipUnless(
        DEFAULT_KOKORO_MODEL_DIR.is_dir(),
        "Kokoro INT8 model directory not present locally.",
    )
    def test_real_kokoro_int8_loads_on_cpu_and_generates_all_20_voices(self):
        backend = SherpaKokoroBackend(model_dir=DEFAULT_KOKORO_MODEL_DIR, num_threads=4)
        self.assertTrue(backend.initialize(), msg=f"Init failed: {backend.last_error}")
        self.assertGreaterEqual(backend.num_speakers, 28)
        self.assertEqual(backend.sample_rate, 24000)

        generated_sigs: list[tuple[str, int, float]] = []
        for idx, voice in enumerate(KOKORO_AUDITION_VOICES):
            phrase = AUDITION_TEXT if idx in (0, 10) else "Hey Rishi! Ready."
            res = backend.synthesize_pcm(phrase, speaker_id=voice.speaker_id, speed=1.0)
            self.assertTrue(
                res.ok and res.samples is not None,
                msg=f"{voice.label} ({voice.speaker_name}, sid={voice.speaker_id}) failed: {res.error}",
            )
            arr = res.samples
            rms = float(np.sqrt(np.mean(arr * arr)))
            dur_s = len(arr) / float(res.sample_rate)
            self.assertEqual(res.sample_rate, 24000)
            self.assertGreater(dur_s, 0.7, msg=f"{voice.label} audio unusually short ({dur_s:.2f}s)")
            self.assertGreater(rms, 0.01, msg=f"{voice.label} audio nearly silent (rms={rms:.4f})")
            generated_sigs.append((voice.label, arr.size, round(rms, 5)))

        self.assertEqual(len(generated_sigs), 20)
        # Ensure voices actually produce varied waveforms rather than returning identical audio
        self.assertGreater(len({sig[1:] for sig in generated_sigs}), 10)
        backend.shutdown()

        # Verify default TTSService() initializes Female Voice 08 (af_kore, sid=5) on CPU
        default_svc = TTSService(stream_factory=lambda **_kw: _ConcurrencyTrackingOutputStream(write_delay_s=0.0))
        self.assertTrue(default_svc.initialize(), msg=f"Default init failed: {default_svc.last_error}")
        self.assertEqual(default_svc.backend_name, "sherpa_kokoro")
        self.assertEqual(default_svc.speaker_id, 5)
        self.assertEqual(default_svc.voice_name, "Female Voice 08 (af_kore)")
        self.assertFalse(default_svc.using_sapi_fallback)
        default_svc.shutdown()


if __name__ == "__main__":
    unittest.main()
