from collections import deque
from dataclasses import dataclass
import math
import queue
import re
import threading
import time
from typing import Callable

import numpy as np

from audio_capture import CHUNK_SIZE, SAMPLE_RATE


DEFAULT_SPEECH_THRESHOLD = 0.0008
DEFAULT_NOISE_MULTIPLIER = 4.0
DEFAULT_MAX_THRESHOLD = 0.025
DEFAULT_SILENCE_DURATION = 0.9
DEFAULT_MIN_SPEECH_CHUNKS = 2


WAKE_PHRASE_PATTERN = re.compile(
    r"(?:^|\b)(?:hey|hello)(?:[\s,.:;!?-]+)tet(?:\b|$)",
    re.IGNORECASE,
)
STANDALONE_TET_PATTERN = re.compile(
    r"^[,.:;!?-]*tet[,.:;!?-]*$",
    re.IGNORECASE,
)


def normalize_and_match_wake_phrase(text: str) -> tuple[bool, str]:
    """Match 'Hey Tet', 'Hello Tet', or standalone 'Tet' and extract trailing text."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return False, ""

    match = WAKE_PHRASE_PATTERN.search(cleaned)
    if match is not None:
        trailing = cleaned[match.end():].lstrip(" ,.:;!?-\t\n")
        return True, trailing

    if STANDALONE_TET_PATTERN.fullmatch(cleaned) is not None:
        return True, ""

    return False, ""


@dataclass
class SpeechSegment:
    """Finalized speech utterance ready for non-blocking transcription."""

    segment_id: int
    audio: np.ndarray
    active_chunks: int
    peak_rms: float
    duration_seconds: float


class SpeechSegmenter:
    """Lightweight adaptive-RMS utterance segmenter for AudioCapture frame callbacks.

    Runs only fast array accumulation inside the audio callback and pushes
    completed utterances to a thread-safe queue so Whisper never runs in the
    microphone capture callback.
    """

    def __init__(
        self,
        preroll_provider: Callable[[], list[np.ndarray]],
        samplerate: int = SAMPLE_RATE,
        chunk_size: int = CHUNK_SIZE,
        speech_threshold: float = DEFAULT_SPEECH_THRESHOLD,
        silence_duration: float = DEFAULT_SILENCE_DURATION,
        max_utterance_seconds: float = 8.0,
        min_speech_chunks: int = DEFAULT_MIN_SPEECH_CHUNKS,
        max_queue_size: int = 8,
        adaptive_threshold: bool = True,
        noise_multiplier: float = DEFAULT_NOISE_MULTIPLIER,
        max_threshold: float = DEFAULT_MAX_THRESHOLD,
    ):
        self._preroll_provider = preroll_provider
        self.samplerate = samplerate
        self.chunk_size = chunk_size
        self.speech_threshold = speech_threshold
        self.silence_duration = silence_duration
        self.max_utterance_seconds = max_utterance_seconds
        self.min_speech_chunks = min_speech_chunks
        self.adaptive_threshold = adaptive_threshold
        self.noise_multiplier = noise_multiplier
        self.max_threshold = max(speech_threshold, max_threshold)

        self._chunk_duration = chunk_size / float(samplerate)
        self._silence_chunks_needed = max(1, math.ceil(silence_duration / self._chunk_duration))

        self.utterance_queue: queue.Queue[SpeechSegment] = queue.Queue(maxsize=max_queue_size)

        self._lock = threading.Lock()
        self._segment_seq = 0
        self._noise_floor = 0.00005
        self._recent_rms: deque[float] = deque(maxlen=32)
        self._speech_started = False
        self._frames: list[np.ndarray] = []
        self._active_chunks = 0
        self._silence_chunks = 0
        self._chunks_since_onset = 0
        self._peak_rms = 0.0
        self._speech_onset_time: float | None = None
        self._muted = False

    def is_muted(self) -> bool:
        """Return True when downstream speech segmentation is gated during TTS playback."""
        with self._lock:
            return self._muted

    def set_muted(self, muted: bool):
        """Gate or resume frame segmentation without blocking the audio callback."""
        with self._lock:
            self._muted = bool(muted)
            self._speech_started = False
            self._frames = []
            self._active_chunks = 0
            self._silence_chunks = 0
            self._chunks_since_onset = 0
            self._peak_rms = 0.0
            self._speech_onset_time = None

    @property
    def current_threshold(self) -> float:
        """Return the effective RMS threshold given the current ambient noise floor."""
        if not self.adaptive_threshold:
            return self.speech_threshold
        return min(
            self.max_threshold,
            max(self.speech_threshold, self._noise_floor * self.noise_multiplier),
        )

    def reset(self):
        """Discard any in-progress partial utterance."""
        with self._lock:
            self._speech_started = False
            self._frames = []
            self._active_chunks = 0
            self._silence_chunks = 0
            self._chunks_since_onset = 0
            self._peak_rms = 0.0
            self._speech_onset_time = None

    def process_frame(self, samples: np.ndarray, rms: float):
        """Consume a single audio frame from AudioCapture without blocking."""
        segment_to_queue: SpeechSegment | None = None

        with self._lock:
            if self._muted:
                return
            now = time.monotonic()
            self._recent_rms.append(rms)
            threshold = self.current_threshold

            if self.adaptive_threshold and not self._speech_started and rms <= threshold:
                alpha = 0.05 if rms > self._noise_floor else 0.15
                self._noise_floor = (1.0 - alpha) * self._noise_floor + alpha * rms
                threshold = self.current_threshold

            if rms > threshold:
                if not self._speech_started:
                    self._speech_started = True
                    self._speech_onset_time = now
                    self._frames = self._preroll_provider()
                    self._active_chunks = 0
                    self._silence_chunks = 0
                    self._chunks_since_onset = 0
                    self._peak_rms = 0.0

                self._frames.append(samples.copy())
                self._active_chunks += 1
                self._silence_chunks = 0
                self._chunks_since_onset += 1
                if rms > self._peak_rms:
                    self._peak_rms = rms

            elif self._speech_started:
                self._frames.append(samples.copy())
                self._silence_chunks += 1
                self._chunks_since_onset += 1

            if self._speech_started:
                wall_elapsed = (now - self._speech_onset_time) if self._speech_onset_time is not None else 0.0
                chunk_elapsed = self._chunks_since_onset * self._chunk_duration
                elapsed = max(wall_elapsed, chunk_elapsed)
                silence_done = self._silence_chunks >= self._silence_chunks_needed
                timed_out = elapsed >= self.max_utterance_seconds

                if timed_out and self.adaptive_threshold and self._recent_rms:
                    # Recalibrate if sustained background noise kept the segment open until timeout.
                    ordered = sorted(self._recent_rms)
                    self._noise_floor = ordered[int(0.20 * (len(ordered) - 1))]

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
                    self._chunks_since_onset = 0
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
