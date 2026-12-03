import os
from pathlib import Path

# Project virtual environment
VENV = Path(__file__).resolve().parent / ".venv"

# NVIDIA CUDA DLL directories installed inside the venv
CUDA_DLL_PATHS = [
    VENV / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin",
    VENV / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin",
    VENV / "Lib" / "site-packages" / "nvidia" / "cuda_nvrtc" / "bin",
]

# Make CUDA DLLs visible to Windows/CTranslate2
for path in CUDA_DLL_PATHS:
    if path.exists():
        os.add_dll_directory(str(path))

# CTranslate2 may search PATH directly, so also prepend them
os.environ["PATH"] = (
    os.pathsep.join(str(path) for path in CUDA_DLL_PATHS if path.exists())
    + os.pathsep
    + os.environ["PATH"]
)

from faster_whisper import WhisperModel


print("Loading Whisper large-v3...")

model = WhisperModel(
    "large-v3",
    device="cuda",
    compute_type="float16"
)

print("Model loaded.")

segments, info = model.transcribe(
    "test_audio.wav",
    beam_size=5
)

print("\nTranscription:")

for segment in segments:
    print(segment.text)

print("\nLanguage:", info.language)
print("Probability:", info.language_probability)