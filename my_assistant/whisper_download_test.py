import os
import sys
from pathlib import Path

print("Preparing CUDA...", flush=True)

site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"

folders = [
    site / "cublas" / "bin",
    site / "cudnn" / "bin",
    site / "cuda_nvrtc" / "bin"
]

dll_handles = []

for folder in folders:
    if folder.exists():
        dll_handles.append(os.add_dll_directory(str(folder)))
        os.environ["PATH"] = (
            str(folder) + os.pathsep + os.environ.get("PATH", "")
        )

# Disable Xet downloads
os.environ["HF_HUB_DISABLE_XET"] = "1"

print("Importing Faster Whisper...", flush=True)

from faster_whisper import WhisperModel

print("Loading Whisper large-v3 on RTX 5050...", flush=True)
print("Please wait. Model files may need downloading.", flush=True)

model = WhisperModel(
    "large-v3",
    device="cuda",
    compute_type="float16"
)

print("\nSUCCESS: Whisper loaded on GPU!", flush=True)
