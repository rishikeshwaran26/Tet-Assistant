from collections import deque
import math
import threading
from typing import Callable

import numpy as np
import sounddevice as sd
from PySide6.QtCore import QObject, Signal


SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 1024
DEFAULT_LEVEL_GAIN = 12.0
DEFAULT_PREROLL_SECONDS = 0.7


class AudioCaptureSignals(QObject):
    """Qt signals for thread-safe audio level and stream lifecycle reporting."""

    audio_level = Signal(float)
    stream_state_changed = Signal(bool)
    error_occurred = Signal(str)


def _classify_audio_error(exc: Exception) -> str:
    """Return a clear, user-readable message for microphone/PortAudio errors."""
    text = str(exc)
    lowered = text.lower()
    if "permission" in lowered or "access" in lowered or "denied" in lowered:
        return f"Microphone permission denied or blocked: {text}"
    if "unanticipated host error" in lowered or "unavailable" in lowered or "disconnected" in lowered:
        return f"Microphone device unavailable or disconnected: {text}"
    if "invalid sample rate" in lowered or "invalid number of channels" in lowered:
        return f"Microphone device does not support 16 kHz mono capture: {text}"
    return f"Microphone stream error: {text}"


def select_input_device(
    samplerate: int = SAMPLE_RATE,
    channels: int = CHANNELS,
    dtype: str = "float32",
) -> tuple[int, str]:
    """Select the preferred Realtek microphone device supporting the capture format."""
    devices = sd.query_devices()
    host_apis = sd.query_hostapis()

    def _is_usable(idx: int) -> bool:
        try:
            sd.check_input_settings(
                device=idx,
                samplerate=samplerate,
                channels=channels,
                dtype=dtype,
            )
            return True
        except Exception:
            return False

    def _is_realtek_mic(dev: dict) -> bool:
        name = dev.get("name", "").lower()
        return (
            dev.get("max_input_channels", 0) >= channels
            and "realtek" in name
            and "stereo mix" not in name
            and "pc speaker" not in name
        )

    # 1. Prefer system default input if it is a Realtek microphone.
    default_in = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
    if isinstance(default_in, int) and 0 <= default_in < len(devices):
        default_dev = devices[default_in]
        if _is_realtek_mic(default_dev) and _is_usable(default_in):
            api_name = host_apis[default_dev["hostapi"]]["name"]
            return default_in, f"{default_dev['name']} ({api_name})"

    # 2. Otherwise search all Realtek microphones (preferring MME / DirectSound).
    realtek_candidates: list[tuple[int, int, str]] = []
    for idx, dev in enumerate(devices):
        if _is_realtek_mic(dev) and _is_usable(idx):
            api_name = host_apis[dev["hostapi"]]["name"]
            priority = 0 if "mme" in api_name.lower() else (1 if "directsound" in api_name.lower() else 2)
            realtek_candidates.append((priority, idx, f"{dev['name']} ({api_name})"))

    if realtek_candidates:
        realtek_candidates.sort(key=lambda item: (item[0], item[1]))
        _, idx, label = realtek_candidates[0]
        return idx, label

    # 3. Fallback to system default input if usable.
    if isinstance(default_in, int) and 0 <= default_in < len(devices):
        default_dev = devices[default_in]
        if default_dev.get("max_input_channels", 0) >= channels and _is_usable(default_in):
            api_name = host_apis[default_dev["hostapi"]]["name"]
            return default_in, f"{default_dev['name']} ({api_name})"

    raise RuntimeError("No usable 16 kHz mono input microphone device was found.")


class AudioCapture:
    """Single-stream background microphone manager with thread-safe UI level updates."""

    def __init__(
        self,
        samplerate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        blocksize: int = CHUNK_SIZE,
        dtype: str = "float32",
        level_gain: float = DEFAULT_LEVEL_GAIN,
        preroll_seconds: float = DEFAULT_PREROLL_SECONDS,
    ):
        self.samplerate = samplerate
        self.channels = channels
        self.blocksize = blocksize
        self.dtype = dtype
        self.level_gain = level_gain

        preroll_chunks = max(1, math.ceil((preroll_seconds * samplerate) / blocksize))
        self._preroll: deque[np.ndarray] = deque(maxlen=preroll_chunks)
        self._preroll_lock = threading.Lock()

        self._lifecycle_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream: sd.InputStream | None = None

        self._frame_callback: Callable[[np.ndarray, float], None] | None = None
        self._callback_lock = threading.Lock()

        self.signals = AudioCaptureSignals()
        self.device_index: int | None = None
        self.device_name: str | None = None
        self.current_level: float = 0.0
        self.last_error: str | None = None
        self.active_stream_count: int = 0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def set_frame_callback(self, callback: Callable[[np.ndarray, float], None] | None):
        """Register or clear a downstream consumer for captured audio chunks."""
        with self._callback_lock:
            self._frame_callback = callback

    def get_preroll_snapshot(self) -> list[np.ndarray]:
        """Return a copy of recent pre-roll audio chunks."""
        with self._preroll_lock:
            return [chunk.copy() for chunk in self._preroll]

    def clear_preroll(self):
        """Discard stale pre-roll audio chunks (e.g. after TTS speaker playback)."""
        with self._preroll_lock:
            self._preroll.clear()

    def start(self) -> bool:
        """Start the single background microphone stream if not already running."""
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return True

            self.last_error = None
            try:
                device_idx, device_label = select_input_device(
                    samplerate=self.samplerate,
                    channels=self.channels,
                    dtype=self.dtype,
                )
            except Exception as exc:
                msg = _classify_audio_error(exc)
                self.last_error = msg
                self.signals.error_occurred.emit(msg)
                self.signals.stream_state_changed.emit(False)
                return False

            self.device_index = device_idx
            self.device_name = device_label
            self._stop_event.clear()

            ready_event = threading.Event()
            start_status = {"ok": False}

            self._thread = threading.Thread(
                target=self._capture_loop,
                args=(ready_event, start_status),
                name="TetAudioCaptureThread",
                daemon=True,
            )
            self._thread.start()

            ready_event.wait(timeout=3.0)
            return start_status["ok"]

    def stop(self, timeout: float = 2.0):
        """Stop microphone capture, close the stream, and join the worker thread."""
        with self._lifecycle_lock:
            self._stop_event.set()
            stream = self._stream
            if stream is not None:
                try:
                    stream.abort(ignore_errors=True)
                except Exception:
                    pass

            thread = self._thread
            self._thread = None

        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=timeout)

        self.current_level = 0.0
        self.signals.audio_level.emit(0.0)

    def _capture_loop(self, ready_event: threading.Event, start_status: dict):
        try:
            with sd.InputStream(
                samplerate=self.samplerate,
                channels=self.channels,
                dtype=self.dtype,
                blocksize=self.blocksize,
                device=self.device_index,
            ) as stream:
                self._stream = stream
                self.active_stream_count = 1
                start_status["ok"] = True
                ready_event.set()
                self.signals.stream_state_changed.emit(True)

                while not self._stop_event.is_set():
                    audio, overflowed = stream.read(self.blocksize)
                    if self._stop_event.is_set():
                        break
                    if overflowed:
                        continue

                    samples = np.asarray(audio[:, 0], dtype=np.float32).copy()
                    rms = float(np.sqrt(np.mean(samples * samples)))
                    level = float(min(max(rms * self.level_gain, 0.0), 1.0))
                    self.current_level = level

                    with self._callback_lock:
                        cb = self._frame_callback
                    if cb is not None:
                        cb(samples, rms)

                    with self._preroll_lock:
                        self._preroll.append(samples)

                    self.signals.audio_level.emit(level)

        except Exception as exc:
            if not self._stop_event.is_set():
                msg = _classify_audio_error(exc)
                self.last_error = msg
                self.signals.error_occurred.emit(msg)
        finally:
            self._stream = None
            self.active_stream_count = 0
            self.current_level = 0.0
            if not ready_event.is_set():
                ready_event.set()
            self.signals.audio_level.emit(0.0)
            self.signals.stream_state_changed.emit(False)
