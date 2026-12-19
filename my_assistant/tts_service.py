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
from typing import Any, Callable, Literal

import numpy as np
import sounddevice as sd


DEFAULT_TTS_BACKEND: Literal["sapi", "sherpa_kokoro"] = "sherpa_kokoro"
SAPI_TTS_BACKEND: Literal["sapi", "sherpa_kokoro"] = "sapi"
KOKORO_TTS_BACKEND: Literal["sapi", "sherpa_kokoro"] = "sherpa_kokoro"
DEFAULT_TTS_VOICE = "Microsoft Zira Desktop"
ALTERNATIVE_TTS_VOICE = "Microsoft David Desktop"
DEFAULT_KOKORO_VOICE_LABEL = "Female Voice 08"
DEFAULT_KOKORO_SPEAKER_NAME = "af_kore"
DEFAULT_KOKORO_SPEAKER_ID = 5
DEFAULT_SYNTH_TIMEOUT_S = 15.0
DEFAULT_CHUNK_MS = 40
DEFAULT_KOKORO_MODEL_DIR = Path(__file__).resolve().parent / "models" / "kokoro-int8-multi-lang-v1_0"
DEFAULT_KOKORO_SPEED = 1.0
DEFAULT_KOKORO_THREADS = 4


@dataclass(frozen=True)
class AuditionVoiceSpec:
    """Metadata mapping a friendly audition label to an exact Kokoro speaker ID."""

    label: str
    gender: Literal["female", "male"]
    speaker_name: str
    speaker_id: int
    accent: str
    style_note: str = ""


# Exact English speaker IDs verified from kokoro-int8-multi-lang-v1_0 model.int8.onnx metadata
KOKORO_ENGLISH_SPEAKERS: dict[str, int] = {
    "af_alloy": 0,
    "af_aoede": 1,
    "af_bella": 2,
    "af_heart": 3,
    "af_jessica": 4,
    "af_kore": 5,
    "af_nicole": 6,
    "af_nova": 7,
    "af_river": 8,
    "af_sarah": 9,
    "af_sky": 10,
    "am_adam": 11,
    "am_echo": 12,
    "am_eric": 13,
    "am_fenrir": 14,
    "am_liam": 15,
    "am_michael": 16,
    "am_onyx": 17,
    "am_puck": 18,
    "am_santa": 19,
    "bf_alice": 20,
    "bf_emma": 21,
    "bf_isabella": 22,
    "bf_lily": 23,
    "bm_daniel": 24,
    "bm_fable": 25,
    "bm_george": 26,
    "bm_lewis": 27,
}


KOKORO_AUDITION_VOICES: tuple[AuditionVoiceSpec, ...] = (
    # 10 Female English voices
    AuditionVoiceSpec("Female Voice 01", "female", "af_heart", 3, "American English", "Warm, natural companion"),
    AuditionVoiceSpec("Female Voice 02", "female", "af_bella", 2, "American English", "Expressive, welcoming"),
    AuditionVoiceSpec("Female Voice 03", "female", "af_nova", 7, "American English", "Confident, modern"),
    AuditionVoiceSpec("Female Voice 04", "female", "af_sarah", 9, "American English", "Clear, balanced"),
    AuditionVoiceSpec("Female Voice 05", "female", "af_sky", 10, "American English", "Bright, slightly energetic"),
    AuditionVoiceSpec("Female Voice 06", "female", "af_jessica", 4, "American English", "Conversational, natural"),
    AuditionVoiceSpec("Female Voice 07", "female", "af_aoede", 1, "American English", "Poised, articulate"),
    AuditionVoiceSpec("Female Voice 08", "female", "af_kore", 5, "American English", "Bold, direct"),
    AuditionVoiceSpec("Female Voice 09", "female", "bf_emma", 21, "British English", "Warm, polished"),
    AuditionVoiceSpec("Female Voice 10", "female", "bf_alice", 20, "British English", "Crisp, welcoming"),
    # 10 Male English voices
    AuditionVoiceSpec("Male Voice 01", "male", "am_michael", 16, "American English", "Confident, balanced"),
    AuditionVoiceSpec("Male Voice 02", "male", "am_fenrir", 14, "American English", "Bold, energetic"),
    AuditionVoiceSpec("Male Voice 03", "male", "am_adam", 11, "American English", "Clear, strong"),
    AuditionVoiceSpec("Male Voice 04", "male", "am_eric", 13, "American English", "Friendly, upbeat"),
    AuditionVoiceSpec("Male Voice 05", "male", "am_liam", 15, "American English", "Warm, approachable"),
    AuditionVoiceSpec("Male Voice 06", "male", "am_puck", 18, "American English", "Brisk, energetic"),
    AuditionVoiceSpec("Male Voice 07", "male", "am_onyx", 17, "American English", "Deep, grounded"),
    AuditionVoiceSpec("Male Voice 08", "male", "am_echo", 12, "American English", "Steady, clear"),
    AuditionVoiceSpec("Male Voice 09", "male", "bm_george", 26, "British English", "Warm, confident"),
    AuditionVoiceSpec("Male Voice 10", "male", "bm_daniel", 24, "British English", "Crisp, articulate"),
)


AUDITION_VOICE_BY_LABEL: dict[str, AuditionVoiceSpec] = {
    v.label: v for v in KOKORO_AUDITION_VOICES
}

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


@dataclass(frozen=True)
class PCMGenerationResult:
    """Normalized mono float32 PCM waveform ready for interruptible chunk playback."""

    ok: bool
    samples: np.ndarray | None = None
    sample_rate: int = 0
    error: str | None = None


class SherpaKokoroBackend:
    """Offline CPU TTS backend powered by sherpa-onnx + Kokoro INT8 multi-lang v1.0."""

    def __init__(
        self,
        *,
        model_dir: Path | str = DEFAULT_KOKORO_MODEL_DIR,
        speaker_id: int = DEFAULT_KOKORO_SPEAKER_ID,
        speed: float = DEFAULT_KOKORO_SPEED,
        num_threads: int = DEFAULT_KOKORO_THREADS,
        tts_factory: Callable[..., Any] | None = None,
    ):
        self.model_dir = Path(model_dir)
        self.speaker_id = int(speaker_id)
        self.speed = max(0.5, min(2.0, float(speed)))
        self.num_threads = max(1, int(num_threads))
        self._tts_factory = tts_factory
        self._engine_lock = threading.Lock()
        self._engine: Any = None
        self._num_speakers = 0
        self._sample_rate = 24000
        self.last_error: str | None = None

    @property
    def num_speakers(self) -> int:
        return self._num_speakers

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _validate_model_files(self) -> tuple[Path, Path, Path, Path, str] | tuple[None, None, None, None, str]:
        if not self.model_dir.is_dir():
            return None, None, None, None, f"Kokoro model directory not found: '{self.model_dir}'."
        model_file = self.model_dir / "model.int8.onnx"
        voices_file = self.model_dir / "voices.bin"
        tokens_file = self.model_dir / "tokens.txt"
        data_dir = self.model_dir / "espeak-ng-data"

        missing: list[str] = []
        for req_file in (model_file, voices_file, tokens_file):
            if not req_file.is_file() or req_file.stat().st_size <= 0:
                missing.append(req_file.name)
        if not data_dir.is_dir():
            missing.append("espeak-ng-data")
        if missing:
            return (
                None,
                None,
                None,
                None,
                f"Incomplete Kokoro model files in '{self.model_dir}': missing {', '.join(missing)}.",
            )

        lexicons = [
            str(self.model_dir / name)
            for name in ("lexicon-us-en.txt", "lexicon-gb-en.txt")
            if (self.model_dir / name).is_file()
        ]
        return model_file, voices_file, tokens_file, data_dir, ",".join(lexicons)

    def initialize(self) -> bool:
        """Load the offline Kokoro INT8 ONNX model onto CPU memory."""
        self.last_error = None
        with self._engine_lock:
            if self._engine is not None:
                return True

            model_file, voices_file, tokens_file, data_dir, lexicon_or_err = (
                self._validate_model_files()
            )
            if model_file is None or voices_file is None or tokens_file is None or data_dir is None:
                self.last_error = lexicon_or_err
                return False

            try:
                if self._tts_factory is not None:
                    engine = self._tts_factory(
                        model_file=model_file,
                        voices_file=voices_file,
                        tokens_file=tokens_file,
                        data_dir=data_dir,
                        lexicon=lexicon_or_err,
                        num_threads=self.num_threads,
                    )
                else:
                    import sherpa_onnx

                    kokoro_cfg = sherpa_onnx.OfflineTtsKokoroModelConfig(
                        model=str(model_file),
                        voices=str(voices_file),
                        tokens=str(tokens_file),
                        data_dir=str(data_dir),
                        lexicon=lexicon_or_err,
                    )
                    tts_cfg = sherpa_onnx.OfflineTtsConfig(
                        model=sherpa_onnx.OfflineTtsModelConfig(
                            kokoro=kokoro_cfg,
                            provider="cpu",
                            num_threads=self.num_threads,
                        )
                    )
                    engine = sherpa_onnx.OfflineTts(tts_cfg)
            except Exception as exc:
                self.last_error = f"Failed to initialize Sherpa-ONNX Kokoro model: {exc}"
                return False

            num_speakers = int(getattr(engine, "num_speakers", 0))
            if num_speakers <= 0:
                self.last_error = "Kokoro model reported 0 speakers."
                return False
            if self.speaker_id < 0 or self.speaker_id >= num_speakers:
                self.last_error = (
                    f"Configured speaker_id={self.speaker_id} out of range [0, {num_speakers - 1}]."
                )
                return False

            self._engine = engine
            self._num_speakers = num_speakers
            self._sample_rate = int(getattr(engine, "sample_rate", 24000)) or 24000
            return True

    def synthesize_pcm(
        self,
        text: str,
        *,
        speaker_id: int | None = None,
        speed: float | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> PCMGenerationResult:
        with self._engine_lock:
            engine = self._engine
            num_speakers = self._num_speakers

        if engine is None:
            return PCMGenerationResult(ok=False, error="Kokoro TTS backend is not initialized.")

        sid = self.speaker_id if speaker_id is None else int(speaker_id)
        if sid < 0 or sid >= num_speakers:
            return PCMGenerationResult(
                ok=False,
                error=f"Invalid Kokoro speaker ID {sid} (available: 0..{num_speakers - 1}).",
            )

        eff_speed = self.speed if speed is None else max(0.5, min(2.0, float(speed)))
        if should_abort is not None and should_abort():
            return PCMGenerationResult(ok=False, error="Synthesis aborted before start.")

        try:
            audio = engine.generate(text, sid=sid, speed=eff_speed)
        except Exception as exc:
            return PCMGenerationResult(ok=False, error=f"Kokoro synthesis failed: {exc}")

        if should_abort is not None and should_abort():
            return PCMGenerationResult(ok=False, error="Synthesis interrupted.")

        samples = np.asarray(getattr(audio, "samples", ()), dtype=np.float32).reshape(-1)
        sr = int(getattr(audio, "sample_rate", self._sample_rate) or self._sample_rate)
        if samples.size == 0 or sr <= 0:
            return PCMGenerationResult(ok=False, error="Kokoro produced empty audio samples.")

        return PCMGenerationResult(ok=True, samples=samples, sample_rate=sr)

    def shutdown(self) -> None:
        with self._engine_lock:
            self._engine = None
            self._num_speakers = 0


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
    """Modular, interruptible local TTS + sounddevice service (Sherpa-Kokoro default, SAPI Zira fallback)."""

    def __init__(
        self,
        *,
        voice_name: str | None = None,
        backend: Literal["sapi", "sherpa_kokoro"] | None = None,
        kokoro_backend: SherpaKokoroBackend | None = None,
        kokoro_model_dir: Path | str = DEFAULT_KOKORO_MODEL_DIR,
        speaker_id: int | None = None,
        speed: float = DEFAULT_KOKORO_SPEED,
        num_threads: int = DEFAULT_KOKORO_THREADS,
        enable_sapi_fallback: bool | None = None,
        synth_timeout_s: float = DEFAULT_SYNTH_TIMEOUT_S,
        chunk_ms: int = DEFAULT_CHUNK_MS,
        level_gain: float = 6.0,
        runner_fn: Callable[..., subprocess.CompletedProcess] | None = None,
        stream_factory: Callable[..., Any] | None = None,
    ):
        if backend is not None and backend not in ("sapi", "sherpa_kokoro"):
            raise ValueError(f"Unsupported TTS backend: {backend!r}")

        if kokoro_backend is not None:
            resolved_backend: Literal["sapi", "sherpa_kokoro"] = KOKORO_TTS_BACKEND
        elif backend is not None:
            resolved_backend = backend
        elif runner_fn is not None or (
            voice_name is not None and voice_name not in AUDITION_VOICE_BY_LABEL
        ):
            resolved_backend = SAPI_TTS_BACKEND
        else:
            resolved_backend = DEFAULT_TTS_BACKEND

        self.backend_name: Literal["sapi", "sherpa_kokoro"] = resolved_backend
        self.sapi_voice_name = (
            voice_name
            if (self.backend_name == SAPI_TTS_BACKEND and voice_name)
            else DEFAULT_TTS_VOICE
        )
        if enable_sapi_fallback is not None:
            self.enable_sapi_fallback = bool(enable_sapi_fallback)
        elif kokoro_backend is not None or backend == KOKORO_TTS_BACKEND or self.backend_name == SAPI_TTS_BACKEND:
            self.enable_sapi_fallback = False
        else:
            self.enable_sapi_fallback = True

        self.synth_timeout_s = max(1.0, float(synth_timeout_s))
        self.chunk_ms = max(10, int(chunk_ms))
        self.level_gain = float(level_gain)
        self._runner = runner_fn or subprocess.run
        self._stream_factory = stream_factory or sd.OutputStream

        if kokoro_backend is not None:
            self._kokoro_backend: SherpaKokoroBackend | None = kokoro_backend
            eff_sid = kokoro_backend.speaker_id
        elif self.backend_name == KOKORO_TTS_BACKEND:
            if speaker_id is not None:
                eff_sid = int(speaker_id)
            elif voice_name in AUDITION_VOICE_BY_LABEL:
                eff_sid = AUDITION_VOICE_BY_LABEL[voice_name].speaker_id
            else:
                eff_sid = DEFAULT_KOKORO_SPEAKER_ID
            self._kokoro_backend = SherpaKokoroBackend(
                model_dir=kokoro_model_dir,
                speaker_id=eff_sid,
                speed=speed,
                num_threads=num_threads,
            )
        else:
            self._kokoro_backend = None
            eff_sid = DEFAULT_KOKORO_SPEAKER_ID

        self.speaker_id = eff_sid
        if self.backend_name == KOKORO_TTS_BACKEND:
            spec = next((v for v in KOKORO_AUDITION_VOICES if v.speaker_id == eff_sid), None)
            if spec is not None:
                self.voice_name = f"{spec.label} ({spec.speaker_name})"
            else:
                spk_name = next(
                    (name for name, idx in KOKORO_ENGLISH_SPEAKERS.items() if idx == eff_sid),
                    f"sid={eff_sid}",
                )
                self.voice_name = spk_name
        else:
            self.voice_name = self.sapi_voice_name

        self._lifecycle_lock = threading.Lock()
        self._speak_lock = threading.Lock()
        self._interrupt_event = threading.Event()
        self._shutdown_event = threading.Event()
        self._active_thread: threading.Thread | None = None
        self._interrupt_epoch = 0
        self._available = False
        self._installed_voices: tuple[str, ...] = ()
        self.last_error: str | None = None
        self.using_sapi_fallback = False

    def initialize(self) -> bool:
        """Probe the configured local TTS backend and verify voice availability."""
        self.last_error = None
        self.using_sapi_fallback = False
        if self._kokoro_backend is not None:
            ok = self._kokoro_backend.initialize()
            if ok:
                self._installed_voices = tuple(v.label for v in KOKORO_AUDITION_VOICES)
                self._available = True
                return True
            kokoro_err = self._kokoro_backend.last_error
            if not self.enable_sapi_fallback:
                self._available = False
                self._installed_voices = ()
                self.last_error = kokoro_err
                return False

            # Fall back to Windows System.Speech Microsoft Zira Desktop cleanly
            self._kokoro_backend = None
            self.backend_name = SAPI_TTS_BACKEND
            self.voice_name = self.sapi_voice_name
            sapi_ok = self._initialize_sapi()
            if sapi_ok:
                self.using_sapi_fallback = True
                if kokoro_err:
                    self.last_error = f"Fell back to {self.voice_name}: {kokoro_err}"
            else:
                self.last_error = (
                    f"Kokoro unavailable ({kokoro_err}); SAPI fallback failed ({self.last_error})."
                )
            return sapi_ok

        return self._initialize_sapi()

    def _initialize_sapi(self) -> bool:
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

    def _synthesize_pcm(
        self,
        spoken_text: str,
        *,
        speaker_id: int | None,
        speed: float | None,
        tmp_wav_holder: list[Path | None],
    ) -> PCMGenerationResult:
        if self._kokoro_backend is not None:
            return self._kokoro_backend.synthesize_pcm(
                spoken_text,
                speaker_id=speaker_id,
                speed=speed,
                should_abort=lambda: self._shutdown_event.is_set() or self._interrupt_event.is_set(),
            )

        fd, raw_path = tempfile.mkstemp(prefix="tet_tts_", suffix=".wav")
        os.close(fd)
        tmp_wav = Path(raw_path)
        tmp_wav_holder.append(tmp_wav)

        synth_res = self._synthesize_to_wav(spoken_text, tmp_wav)
        if not synth_res.ok or synth_res.wav_path is None:
            return PCMGenerationResult(ok=False, error=synth_res.error)

        if self._shutdown_event.is_set() or self._interrupt_event.is_set():
            return PCMGenerationResult(ok=False, error="TTS synthesis interrupted.")

        samples, sr = load_wav_pcm_float32(synth_res.wav_path)
        if samples.size == 0:
            return PCMGenerationResult(ok=False, error="TTS produced empty PCM audio.")
        return PCMGenerationResult(ok=True, samples=samples, sample_rate=sr)

    def _speak_worker(
        self,
        spoken_text: str,
        *,
        on_start: Callable[[], None] | None,
        on_level: Callable[[float], None] | None,
        on_complete: Callable[[bool], None] | None,
        result_holder: dict[str, bool],
        speaker_id: int | None = None,
        speed: float | None = None,
        expected_epoch: int | None = None,
    ) -> None:
        clean_completed = False
        tmp_wavs: list[Path | None] = []
        consumed_interrupt_epoch: int | None = None

        def _is_aborted() -> bool:
            nonlocal consumed_interrupt_epoch
            if self._shutdown_event.is_set():
                return True
            if self._interrupt_event.is_set() or (
                expected_epoch is not None and self._interrupt_epoch != expected_epoch
            ):
                with self._lifecycle_lock:
                    consumed_interrupt_epoch = self._interrupt_epoch
                return True
            return False

        try:
            with self._speak_lock:
                if _is_aborted():
                    return

                pcm_res = self._synthesize_pcm(
                    spoken_text,
                    speaker_id=speaker_id,
                    speed=speed,
                    tmp_wav_holder=tmp_wavs,
                )
                if not pcm_res.ok or pcm_res.samples is None or pcm_res.sample_rate <= 0:
                    self.last_error = pcm_res.error
                    _is_aborted()
                    return

                if _is_aborted():
                    return

                samples = pcm_res.samples
                sr = pcm_res.sample_rate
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
                        if _is_aborted():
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
                    if (
                        consumed_interrupt_epoch is not None
                        and self._interrupt_epoch == consumed_interrupt_epoch
                    ):
                        self._interrupt_event.clear()
            for tmp_wav in tmp_wavs:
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
        speaker_id: int | None = None,
        speed: float | None = None,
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
            start_epoch = self._interrupt_epoch

        if pending_pre_interrupt or self._shutdown_event.is_set():
            return False

        # Cancel any prior in-flight playback cleanly so sessions never overlap.
        if prior_thread is not None and prior_thread.is_alive():
            self.interrupt(wait_timeout=1.5)
            with self._lifecycle_lock:
                self._interrupt_event.clear()
                start_epoch = self._interrupt_epoch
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
                speaker_id=speaker_id,
                speed=speed,
                expected_epoch=start_epoch,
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
                "speaker_id": speaker_id,
                "speed": speed,
                "expected_epoch": start_epoch,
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
        if self._kokoro_backend is not None:
            self._kokoro_backend.shutdown()
