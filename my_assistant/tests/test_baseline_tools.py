from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest
import wave

import numpy as np
import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import benchmark_baseline
import record_baseline_samples
from audio_capture import CHUNK_SIZE, SAMPLE_RATE, select_input_device
from wake_detector import SpeechSegmenter
from whisper_loader import (
    COMMAND_INITIAL_PROMPT,
    DEFAULT_NO_REPEAT_NGRAM_SIZE,
    DEFAULT_TEMPERATURE,
    normalize_utterance_audio,
    transcribe_utterance,
)


class _FakeModel:
    def __init__(self, responses):
        self._responses = list(responses)

    def transcribe(self, _audio, **_kwargs):
        txt = self._responses.pop(0) if self._responses else ""

        class _Seg:
            def __init__(self, t):
                self.text = t
                self.no_speech_prob = 0.05

        return ([_Seg(txt)] if txt else []), None


class BaselineToolsTests(unittest.TestCase):
    def test_baseline_manifest_counts(self):
        self.assertEqual(len(record_baseline_samples.BASELINE_SAMPLES), 17)
        counts = Counter(s.label for s in record_baseline_samples.BASELINE_SAMPLES)
        self.assertEqual(counts["Hey Tet"], 3)
        self.assertEqual(counts["Hello Tet"], 3)
        self.assertEqual(counts["Open Notepad"], 3)
        self.assertEqual(counts["Open Calculator"], 3)
        self.assertEqual(counts["Open Chrome"], 3)
        self.assertEqual(counts["Quiet room noise / no command"], 2)

    def test_realtek_selection_does_not_fail(self):
        idx, name = select_input_device(samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        self.assertIsInstance(idx, int)
        self.assertIn("realtek", name.lower())

    def test_record_sample_and_wav_roundtrip(self):
        class _FakeStream:
            def __init__(self, *a, **kw):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self, n):
                return np.full((n, 1), 0.1, dtype=np.float32), False

        orig_stream = sd.InputStream
        sd.InputStream = _FakeStream
        try:
            audio = record_baseline_samples.record_sample(
                device_index=1,
                spec=record_baseline_samples.BASELINE_SAMPLES[0],
                countdown_seconds=0.0,
            )
        finally:
            sd.InputStream = orig_stream

        expected_chunks = (
            record_baseline_samples.PRE_SILENCE_CHUNKS
            + record_baseline_samples.SPEECH_WINDOW_CHUNKS
            + record_baseline_samples.POST_SILENCE_CHUNKS
        )
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(len(audio), expected_chunks * CHUNK_SIZE)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "sample.wav"
            record_baseline_samples.save_wav_float32_as_pcm16(wav_path, audio, SAMPLE_RATE)
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertEqual(wf.getsampwidth(), 2)
                self.assertEqual(wf.getframerate(), SAMPLE_RATE)
            loaded, sr = benchmark_baseline.load_wav_as_float32(wav_path)
            self.assertEqual(sr, SAMPLE_RATE)
            self.assertAlmostEqual(float(np.mean(loaded)), 0.1, places=3)

    def test_benchmark_evaluation_handles_present_dropped_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # 1. Active speech sample for hey_tet_01 (10 silent + 6 loud + 18 silent chunks > 0.9s)
            loud_wav = np.concatenate([
                np.zeros(10 * CHUNK_SIZE, dtype=np.float32),
                np.full(6 * CHUNK_SIZE, 0.2, dtype=np.float32),
                np.zeros(18 * CHUNK_SIZE, dtype=np.float32),
            ])
            record_baseline_samples.save_wav_float32_as_pcm16(
                tmp_dir / "hey_tet_01.wav", loud_wav, SAMPLE_RATE
            )

            # 2. Quiet sub-threshold noise for open_notepad_01 (drops below adaptive floor 0.0008)
            quiet_wav = np.concatenate([
                np.zeros(10 * CHUNK_SIZE, dtype=np.float32),
                np.full(6 * CHUNK_SIZE, 0.0002, dtype=np.float32),
                np.zeros(20 * CHUNK_SIZE, dtype=np.float32),
            ])
            record_baseline_samples.save_wav_float32_as_pcm16(
                tmp_dir / "open_notepad_01.wav", quiet_wav, SAMPLE_RATE
            )

            # 3. Command sample that triggers segmentation for open_chrome_01
            record_baseline_samples.save_wav_float32_as_pcm16(
                tmp_dir / "open_chrome_01.wav", loud_wav, SAMPLE_RATE
            )

            # 4. Quiet room noise sample
            record_baseline_samples.save_wav_float32_as_pcm16(
                tmp_dir / "room_noise_01.wav",
                np.zeros(30 * CHUNK_SIZE, dtype=np.float32),
                SAMPLE_RATE,
            )

            model = _FakeModel(["Hey Tet.", "Open Curl."])
            results = benchmark_baseline.evaluate_baseline(tmp_dir, model)
            report = benchmark_baseline.format_report(results, tmp_dir)

            by_name = {r.spec.filename: r for r in results}
            self.assertTrue(by_name["hey_tet_01.wav"].wake_detected)
            self.assertTrue(by_name["hey_tet_01.wav"].phrase_exact_match)
            self.assertEqual(by_name["open_notepad_01.wav"].segments, [])
            self.assertIsNone(by_name["open_chrome_01.wav"].command_matched)
            self.assertFalse(by_name["open_chrome_01.wav"].phrase_exact_match)
            self.assertFalse(by_name["hey_tet_02.wav"].present)
            self.assertIn("Missing recordings       : 13", report)
            self.assertIn("Dropped speech utterances: 1", report)
            self.assertIn("Wake detection accuracy  : 1/1 (100.0%)", report)
            self.assertIn("Exact command accuracy   : 0/2 (0.0%)", report)

    def test_step_b_adaptive_segmentation_and_click_rejection(self):
        # Quiet room (0.00002) adapts threshold near 0.0008, captures 2-chunk soft speech (0.0011),
        # and rejects 1-chunk transient spike.
        seg = SpeechSegmenter(preroll_provider=lambda: [])
        for _ in range(10):
            seg.process_frame(np.full(CHUNK_SIZE, 0.00002, dtype=np.float32), 0.00002)

        # 1-chunk transient click -> rejected (min_speech_chunks=2)
        seg.process_frame(np.full(CHUNK_SIZE, 0.05, dtype=np.float32), 0.05)
        for _ in range(16):
            seg.process_frame(np.full(CHUNK_SIZE, 0.00002, dtype=np.float32), 0.00002)
        self.assertTrue(seg.utterance_queue.empty())

        # 2-chunk soft speech (0.0011) -> captured
        for _ in range(2):
            seg.process_frame(np.full(CHUNK_SIZE, 0.0011, dtype=np.float32), 0.0011)
        for _ in range(16):
            seg.process_frame(np.full(CHUNK_SIZE, 0.00002, dtype=np.float32), 0.00002)
        self.assertEqual(seg.utterance_queue.qsize(), 1)
        item = seg.utterance_queue.get_nowait()
        self.assertEqual(item.active_chunks, 2)

        # Noisier background (0.003) adapts threshold above 0.003 without getting stuck
        noisy_seg = SpeechSegmenter(preroll_provider=lambda: [])
        for _ in range(135):
            noisy_seg.process_frame(np.full(CHUNK_SIZE, 0.003, dtype=np.float32), 0.003)
        self.assertGreater(noisy_seg.current_threshold, 0.003)

    def test_step_c_bounded_normalization_and_decoding_settings(self):
        # Noise / near-silence below min_peak (0.015) must remain untouched (1.0x gain)
        quiet_noise = np.full(1024, 0.0005, dtype=np.float32)
        norm_noise, g_noise = normalize_utterance_audio(quiet_noise)
        self.assertEqual(g_noise, 1.0)
        self.assertTrue(np.allclose(norm_noise, quiet_noise))

        # Faint 0.0062 peak stays untouched (below 0.015 min_peak)
        faint = np.full(1024, 0.0062, dtype=np.float32)
        _, g_faint = normalize_utterance_audio(faint)
        self.assertEqual(g_faint, 1.0)

        # Quiet speech (peak=0.05) scales by max_gain=8.0x to 0.40
        quiet_speech = np.full(1024, 0.05, dtype=np.float32)
        norm_speech, g_speech = normalize_utterance_audio(quiet_speech)
        self.assertAlmostEqual(g_speech, 8.0, places=3)
        self.assertAlmostEqual(float(np.max(np.abs(norm_speech))), 0.40, places=3)

        # Normal speech (peak=0.10) scales to target_peak=0.50 (gain=5.0x)
        med_speech = np.full(1024, 0.10, dtype=np.float32)
        norm_med, g_med = normalize_utterance_audio(med_speech)
        self.assertAlmostEqual(g_med, 5.0, places=3)
        self.assertAlmostEqual(float(np.max(np.abs(norm_med))), 0.50, places=3)

        # Loud speech (peak=0.80) is not attenuated
        loud = np.full(1024, 0.80, dtype=np.float32)
        _, g_loud = normalize_utterance_audio(loud)
        self.assertEqual(g_loud, 1.0)

        # Verify transcribe_utterance passes tuned Step C kwargs
        captured_kwargs = {}

        class _SpyModel:
            def transcribe(self, _audio, **kwargs):
                captured_kwargs.update(kwargs)
                return [], None

        transcribe_utterance(_SpyModel(), med_speech, initial_prompt=COMMAND_INITIAL_PROMPT)
        self.assertEqual(captured_kwargs["temperature"], DEFAULT_TEMPERATURE)
        self.assertEqual(DEFAULT_NO_REPEAT_NGRAM_SIZE, 2)
        self.assertEqual(captured_kwargs["no_repeat_ngram_size"], 2)
        self.assertTrue(captured_kwargs["vad_filter"])
        self.assertFalse(captured_kwargs["condition_on_previous_text"])
        self.assertEqual(captured_kwargs["initial_prompt"], COMMAND_INITIAL_PROMPT)

    def test_wake_phrase_matching_supports_tet_hey_tet_hello_tet_and_rejects_embedded(self):
        from wake_detector import normalize_and_match_wake_phrase

        for phrase in (
            "Tet",
            "Tet.",
            "Tet!",
            "Tet?",
            "  tet... ",
            "Hey Tet",
            "Hey Tet.",
            "Hello Tet",
            "Hello Tet!",
        ):
            matched, trailing = normalize_and_match_wake_phrase(phrase)
            self.assertTrue(matched, f"Expected wake match for {phrase!r}")
            self.assertEqual(trailing, "")

        matched_trail, trailing = normalize_and_match_wake_phrase("Hey, Tet, open Chrome.")
        self.assertTrue(matched_trail)
        self.assertEqual(trailing, "open Chrome.")

        for non_wake in (
            "",
            "   ",
            "Tet holiday is nice.",
            "I said Tet earlier.",
            "What is Tet?",
            "Look at that tetris game.",
            "testing",
            "open tet",
            "Hey there",
            "Hello world",
        ):
            matched, trailing = normalize_and_match_wake_phrase(non_wake)
            self.assertFalse(matched, f"Unexpected wake match for {non_wake!r}")
            self.assertEqual(trailing, "")


if __name__ == "__main__":
    unittest.main()
