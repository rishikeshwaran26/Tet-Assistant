"""Local Windows System.Speech + sounddevice Text-to-Speech service for Tet.

Synthesizes speech offline via Windows System.Speech (`powershell` reading text
safely from UTF-8 stdin, never interpolated into script source) into a temporary
16-bit PCM WAV file and plays it in small interruptible chunks via
`sounddevice.OutputStream` while reporting RMS audio levels.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import wave
from typing import Any, Callable

import numpy as np
import sounddevice as sd


DEFAULT_TTS_VOICE = "Microsoft Zira Desktop"
ALTERNATIVE_TTS_VOICE = "Microsoft David Desktop"
DEFAULT_SYNTH_TIMEOUT_S = 15.0
DEFAULT_CHUNK_MS = 40

_RAW_JSON_PATTERN = re.compile(r"^\s*[\{\[].*[\}\]]\s*$", re.DOTALL)
_TRACEBACK_PATTERN = re.compile(r"Traceback \(most recent call last\):", re.IGNORECASE)
_INTERNAL_INTENT_PATTERN = re.compile(
    r"\b(?:OPEN_APPLICATION|CLOSE_APPLICATION|MINIMIZE_WINDOW|MAXIMIZE_WINDOW|"
    r"RESTORE_WINDOW|SWITCH_APPLICATION|SHOW_TASK_VIEW|SWITCH_VIRTUAL_DESKTOP|"
    r"NEXT_VIRTUAL_DESKTOP|PREVIOUS_VIRTUAL_DESKTOP|GENERAL_CONVERSATION)\b"
)


def sanitize_spoken_text(text: str) -> str:
    """Return clean speakable text or '' if empty, raw JSON, or debug/trace output."""
    if not text or not isinstance(text, str):
        return ""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return ""
    if _RAW_JSON_PATTERN.match(cleaned):
        return ""
    if _TRACEBACK_PATTERN.search(cleaned):
        return ""
    if _INTERNAL_INTENT_PATTERN.search(cleaned):
        return ""
    return cleaned


def load_wav_pcm_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file safely into mono float32 samples `[-1.0, 1.0]`."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = int(wf.getframerate())
        n_channels = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        n_frames = int(wf.getnframes())
        raw_frames = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes (expected 2)")
    if sr <= 0:
        raise ValueError(f"Invalid WAV sample rate: {sr}")
    if not raw_frames:
        return np.zeros(0, dtype=np.float32), sr

    pcm = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    return pcm.astype(np.float32, copy=False), sr


@dataclass(frozen=True)
class TTSSynthesisResult:
    """Result of synthesizing text into a temporary WAV file."""

    ok: bool
    wav_path: Path | None = None
    error: str | None = None


def _encode_ps(script: str) -> str:
    return base64.b64encode(script.encode("utf-16le")).decode("ascii")


def _build_voice_probe_script() -> str:
    return (
        "Add-Type -AssemblyName System.Speech\n"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
        "$names = @()\n"
        "foreach ($iv in $s.GetInstalledVoices()) { if ($iv.Enabled) { $names += $iv.VoiceInfo.Name } }\n"
        "$s.Dispose()\n"
        'Write-Output ("VOICES:" + ($names -join "|"))\n'
    )


def _build_synth_stdin_script(*, voice_name: str, out_wav: Path) -> str:
    # Voice name and temp path are validated/escaped; arbitrary spoken text is ALWAYS read from UTF-8 stdin.
    safe_voice = voice_name.replace("'", "''")
    safe_wav = str(out_wav).replace("'", "''")
    return (
        "[Console]::InputEncoding = [System.Text.Encoding]::UTF8\n"
        "$text = [Console]::In.ReadToEnd()\n"
        "if ([string]::IsNullOrWhiteSpace($text)) { exit 2 }\n"
        "Add-Type -AssemblyName System.Speech\n"
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
        "try {\n"
        f"    $synth.SelectVoice('{safe_voice}')\n"
        f"    $synth.SetOutputToWaveFile('{safe_wav}')\n"
        "    $synth.Speak($text)\n"
        "} finally {\n"
        "    $synth.SetOutputToNull()\n"
        "    $synth.Dispose()\n"
        "}\n"
    )


class TTSService:
    """Modular, interruptible local Windows System.Speech + sounddevice TTS service."""

    def __init__(
        self,
        *,
        voice_name: str = DEFAULT_TTS_VOICE,
        synth_timeout_s: float = DEFAULT_SYNTH_TIMEOUT_S,
        chunk_ms: int = DEFAULT_CHUNK_MS,
        level_gain: float = 6.0,
        runner_fn: Callable[..., subprocess.CompletedProcess] | None = None,
        stream_factory: Callable[..., Any] | None = None,
    ):
        self.voice_name = voice_name
        self.synth_timeout_s = max(1.0, float(synth_timeout_s))
        self.chunk_ms = max(10, int(chunk_ms))
        self.level_gain = float(level_gain)
        self._runner = runner_fn or subprocess.run
        self._stream_factory = stream_factory or sd.OutputStream

        self._lifecycle_lock = threading.Lock()
        self._speak_lock = threading.Lock()
        self._interrupt_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._active_thread: threading.Thread | None = None
        self._interrupt_epoch = 0
        self._available = False
        self._installed_voices: tuple[str, ...] = ()
        self.last_error: str | None = None

    def initialize(self) -> bool:
        """Probe Windows System.Speech and verify the configured voice is installed."""
        self.last_error = None
        encoded = _encode_ps(_build_voice_probe_script())
        try:
            proc = self._runner(
                ["powershell", "-NoProfile", "-EncodedCommand", encoded],
                capture_output=True,
                text=True,
                timeout=self.synth_timeout_s,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            self._available = False
            self.last_error = f"TTS probe failed: {exc}"
            return False

        if proc.returncode != 0:
            self._available = False
            err = (proc.stderr or proc.stdout or "").strip()
            self.last_error = f"TTS probe exited with code {proc.returncode}: {err}"
            return False

        voices: list[str] = []
        for line in (proc.stdout or "").splitlines():
            if line.startswith("VOICES:"):
                raw = line[len("VOICES:") :].strip()
                if raw:
                    voices = [v.strip() for v in raw.split("|") if v.strip()]
                break

        self._installed_voices = tuple(voices)
        if not voices:
            self._available = False
            self.last_error = "No enabled Windows SAPI voices found."
            return False

        if self.voice_name not in voices:
            self._available = False
            self.last_error = (
                f"Configured voice '{self.voice_name}' not found (available: {', '.join(voices)})."
            )
            return False

        self._available = True
        return True

    def is_available(self) -> bool:
        return self._available and not self._shutdown_event.is_set()

    @property
    def installed_voices(self) -> tuple[str, ...]:
        return self._installed_voices

    def _synthesize_to_wav(self, text: str, wav_path: Path) -> TTSSynthesisResult:
        encoded = _encode_ps(_build_synth_stdin_script(voice_name=self.voice_name, out_wav=wav_path))
        try:
            proc = self._runner(
                ["powershell", "-NoProfile", "-EncodedCommand", encoded],
                input=text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.synth_timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return TTSSynthesisResult(ok=False, error="TTS synthesis timed out.")
        except (OSError, subprocess.SubprocessError) as exc:
            return TTSSynthesisResult(ok=False, error=f"TTS synthesis failed: {exc}")

        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()
            return TTSSynthesisResult(
                ok=False,
                error=f"TTS synthesis error (code {proc.returncode}): {detail}",
            )

        if not wav_path.is_file() or wav_path.stat().st_size <= 44:
            return TTSSynthesisResult(ok=False, error="TTS produced empty WAV output.")

        return TTSSynthesisResult(ok=True, wav_path=wav_path)

    def _speak_worker(
        self,
        spoken_text: str,
        *,
        on_start: Callable[[], None] | None,
        on_level: Callable[[float], None] | None,
        on_complete: Callable[[bool], None] | None,
        result_holder: dict[str, bool],
    ) -> None:
        clean_completed = False
        tmp_wav: Path | None = None
        try:
            with self._speak_lock:
                if self._shutdown_event.is_set() or self._interrupt_event.is_set():
                    return

                fd, raw_path = tempfile.mkstemp(prefix="tet_tts_", suffix=".wav")
                os.close(fd)
                tmp_wav = Path(raw_path)

                synth_res = self._synthesize_to_wav(spoken_text, tmp_wav)
                if not synth_res.ok or synth_res.wav_path is None:
                    self.last_error = synth_res.error
                    return

                if self._shutdown_event.is_set() or self._interrupt_event.is_set():
                    return

                samples, sr = load_wav_pcm_float32(synth_res.wav_path)
                if samples.size == 0:
                    return

                chunk_size = max(256, int(sr * (self.chunk_ms / 1000.0)))
                if on_start is not None:
                    on_start()

                interrupted = False
                with self._stream_factory(
                    samplerate=sr,
                    channels=1,
                    dtype="float32",
                    blocksize=chunk_size,
                ) as stream:
                    for offset in range(0, len(samples), chunk_size):
                        if self._shutdown_event.is_set() or self._interrupt_event.is_set():
                            interrupted = True
                            break
                        chunk = samples[offset : offset + chunk_size]
                        if len(chunk) < chunk_size:
                            chunk = np.pad(chunk, (0, chunk_size - len(chunk)))
                        stream.write(chunk.reshape(-1, 1))
                        if on_level is not None:
                            rms = float(np.sqrt(np.mean(chunk * chunk)))
                            on_level(min(1.0, rms * self.level_gain))

                    if interrupted:
                        if hasattr(stream, "abort"):
                            stream.abort()
                    else:
                        if hasattr(stream, "stop"):
                            stream.stop()

                clean_completed = not interrupted
                result_holder["ok"] = clean_completed
        except Exception as exc:
            self.last_error = f"TTS playback error: {exc}"
            clean_completed = False
        finally:
            if not self._shutdown_event.is_set() and self._interrupt_event.is_set():
                with self._lifecycle_lock:
                    self._interrupt_event.clear()
            if tmp_wav is not None:
                try:
                    tmp_wav.unlink(missing_ok=True)
                except OSError:
                    pass
            if on_level is not None:
                on_level(0.0)
            if on_complete is not None:
                on_complete(clean_completed)

    def speak(
        self,
        text: str,
        *,
        on_start: Callable[[], None] | None = None,
        on_level: Callable[[float], None] | None = None,
        on_complete: Callable[[bool], None] | None = None,
        blocking: bool = False,
    ) -> bool:
        """Speak sanitized `text` aloud without blocking GUI; returns False if unavailable/rejected."""
        if not self.is_available():
            return False

        spoken_text = sanitize_spoken_text(text)
        if not spoken_text:
            return False

        with self._lifecycle_lock:
            prior_thread = self._active_thread
            pending_pre_interrupt = self._interrupt_event.is_set() and (
                prior_thread is None or not prior_thread.is_alive()
            )
            if pending_pre_interrupt:
                self._interrupt_event.clear()

        if pending_pre_interrupt or self._shutdown_event.is_set():
            return False

        # Cancel any prior in-flight playback cleanly so sessions never overlap.
        if prior_thread is not None and prior_thread.is_alive():
            self.interrupt(wait_timeout=1.5)
            with self._lifecycle_lock:
                self._interrupt_event.clear()
        if self._shutdown_event.is_set():
            return False

        result_holder = {"ok": False}

        if blocking:
            self._speak_worker(
                spoken_text,
                on_start=on_start,
                on_level=on_level,
                on_complete=on_complete,
                result_holder=result_holder,
            )
            return result_holder["ok"]

        worker = threading.Thread(
            target=self._speak_worker,
            args=(spoken_text,),
            kwargs={
                "on_start": on_start,
                "on_level": on_level,
                "on_complete": on_complete,
                "result_holder": result_holder,
            },
            name="TetTTSWorker",
            daemon=True,
        )
        with self._lifecycle_lock:
            self._active_thread = worker
        worker.start()
        return True

    def clear_pending_interrupt(self) -> None:
        """Clear a stale pre-playback interrupt when no playback thread is active."""
        with self._lifecycle_lock:
            if self._active_thread is None or not self._active_thread.is_alive():
                self._interrupt_event.clear()

    def interrupt(self, wait_timeout: float = 1.5) -> None:
        """Immediately stop active playback and join the active playback thread."""
        with self._lifecycle_lock:
            self._interrupt_epoch += 1
            self._interrupt_event.set()
            thread = self._active_thread
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=wait_timeout)
        with self._lifecycle_lock:
            if self._active_thread is thread and (thread is None or not thread.is_alive()):
                self._active_thread = None

    def shutdown(self) -> None:
        """Stop all TTS playback and mark service shut down."""
        self._shutdown_event.set()
        self._available = False
        self.interrupt(wait_timeout=2.0)
