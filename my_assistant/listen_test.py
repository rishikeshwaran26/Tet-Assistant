import os
import wave
import sounddevice as sd
from pathlib import Path
from faster_whisper import WhisperModel


# ─────────────────────────────────────
# CUDA DLL PATHS
# ─────────────────────────────────────

VENV = Path(__file__).resolve().parent / ".venv"

CUDA_DLL_PATHS = [
    VENV / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin",
    VENV / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin",
    VENV / "Lib" / "site-packages" / "nvidia" / "cuda_nvrtc" / "bin",
]

for path in CUDA_DLL_PATHS:
    if path.exists():
        os.add_dll_directory(str(path))

os.environ["PATH"] = (
    os.pathsep.join(
        str(path) for path in CUDA_DLL_PATHS if path.exists()
    )
    + os.pathsep
    + os.environ["PATH"]
)


# ─────────────────────────────────────
# SETTINGS
# ─────────────────────────────────────

SAMPLE_RATE = 16000
CHANNELS = 1
RECORD_SECONDS = 5


# ─────────────────────────────────────
# LOAD WHISPER
# ─────────────────────────────────────

print("Loading Whisper large-v3...")

model = WhisperModel(
    "large-v3",
    device="cuda",
    compute_type="float16"
)

print("Whisper ready.")
print()


# ─────────────────────────────────────
# RECORD
# ─────────────────────────────────────

print("Speak now...")

audio = sd.rec(
    int(RECORD_SECONDS * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype="int16"
)

sd.wait()

print("Recording finished.")


# ─────────────────────────────────────
# TRANSCRIBE DIRECTLY FROM MEMORY
# ─────────────────────────────────────

segments, info = model.transcribe(
    audio,
    language="en",
    beam_size=5
)

print()
print("You said:")

for segment in segments:
    print(segment.text)

print()
print("Done.")