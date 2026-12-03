from dataclasses import dataclass
import math
import queue
import re
import threading
import time
from typing import Callable

import numpy as np

from audio_capture import CHUNK_SIZE, SAMPLE_RATE


WAKE_PHRASE_PATTERN = re.compile(
    r"(?:^|\b)(?:hey|hello)(?:[\s,.:;!?-]+)tet(?:\b|$)",
    re.IGNORECASE,
)


def normalize_and_match_wake_phrase(text: str) -> tuple[bool, str]:
    """Match 'Hey Tet' or 'Hello Tet' on word boundaries and extract trailing text."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return False, ""

    match = WAKE_PHRASE_PATTERN.search(cleaned)
    if match is None:
        return False, ""

    trailing = cleaned[match.end():].lstrip(" ,.:;!?-\t\n")
    return True, trailing


@dataclass
class SpeechSegment:
    """Finalized speech utterance ready for non-blocking transcription."""

    segment_id: int
    audio: np.ndarray
    active_chunks: int
    peak_rms: float
    duration_seconds: float


class SpeechSegmenter:
    """Lightweight RMS utterance segmenter for AudioCapture frame callbacks.

    Runs only fast array accumulation inside the audio callback and pushes
    completed utterances to a thread-safe queue so Whisper never runs in the
    microphone capture callback.
    """

    def __init__(
        self,
        preroll_provider: Callable[[], list[np.ndarray]],
        samplerate: int = SAMPLE_RATE,
        chunk_size: int = CHUNK_SIZE,
        speech_threshold: float = 0.015,
        silence_duration: float = 0.7,
        max_utterance_seconds: float = 8.0,
        min_speech_chunks: int = 3,
        max_queue_size: int = 8,
    ):
        self._preroll_provider = preroll_provider
        self.samplerate = samplerate
        self.chunk_size = chunk_size
        self.speech_threshold = speech_threshold
        self.silence_duration = silence_duration
        self.max_utterance_seconds = max_utterance_seconds
        self.min_speech_chunks = min_speech_chunks

        self._chunk_duration = chunk_size / float(samplerate)
        self._silence_chunks_needed = max(1, math.ceil(silence_duration / self._chunk_duration))

        self.utterance_queue: queue.Queue[SpeechSegment] = queue.Queue(maxsize=max_queue_size)

        self._lock = threading.Lock()
        self._segment_seq = 0
        self._speech_started = False
        self._frames: list[np.ndarray] = []
        self._active_chunks = 0
        self._silence_chunks = 0
        self._peak_rms = 0.0
        self._speech_onset_time: float | None = None

    def reset(self):
        """Discard any in-progress partial utterance."""
        with self._lock:
            self._speech_started = False
            self._frames = []
            self._active_chunks = 0
            self._silence_chunks = 0
            self._peak_rms = 0.0
            self._speech_onset_time = None

    def process_frame(self, samples: np.ndarray, rms: float):
        """Consume a single audio frame from AudioCapture without blocking."""
        segment_to_queue: SpeechSegment | None = None

        with self._lock:
            now = time.monotonic()

            if rms > self.speech_threshold:
                if not self._speech_started:
                    self._speech_started = True
                    self._speech_onset_time = now
                    self._frames = self._preroll_provider()
                    self._active_chunks = 0
                    self._silence_chunks = 0
                    self._peak_rms = 0.0

                self._frames.append(samples.copy())
                self._active_chunks += 1
                self._silence_chunks = 0
                if rms > self._peak_rms:
                    self._peak_rms = rms

            elif self._speech_started:
                self._frames.append(samples.copy())
                self._silence_chunks += 1

            if self._speech_started:
                elapsed = (now - self._speech_onset_time) if self._speech_onset_time is not None else 0.0
                silence_done = self._silence_chunks >= self._silence_chunks_needed
                timed_out = elapsed >= self.max_utterance_seconds

                if silence_done or timed_out:
                    if self._active_chunks >= self.min_speech_chunks and self._frames:
                        audio = np.concatenate(self._frames).astype(np.float32, copy=False)
                        self._segment_seq += 1
                        segment_to_queue = SpeechSegment(
                            segment_id=self._segment_seq,
                            audio=audio,
                            active_chunks=self._active_chunks,
                            peak_rms=self._peak_rms,
                            duration_seconds=len(audio) / float(self.samplerate),
                        )

                    self._speech_started = False
                    self._frames = []
                    self._active_chunks = 0
                    self._silence_chunks = 0
                    self._peak_rms = 0.0
                    self._speech_onset_time = None

        if segment_to_queue is not None:
            self._enqueue_segment(segment_to_queue)

    def _enqueue_segment(self, segment: SpeechSegment):
        try:
            self.utterance_queue.put_nowait(segment)
        except queue.Full:
            # Drop the oldest unprocessed segment rather than blocking audio capture.
            try:
                self.utterance_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.utterance_queue.put_nowait(segment)
            except queue.Full:
                pass
