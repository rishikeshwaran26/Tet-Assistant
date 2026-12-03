import os
import sys
import faulthandler
import traceback
from pathlib import Path

faulthandler.enable()

log = open(
    "whisper_diagnostic_log.txt",
    "w",
    buffering=1,
    encoding="utf-8"
)

sys.stdout = log
sys.stderr = log

def report(message):
    print(message, flush=True)

try:

    report("STEP 1: Preparing CUDA DLLs")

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

    report("STEP 2: Importing Faster Whisper")

    from faster_whisper import WhisperModel

    report("STEP 3: Checking CTranslate2 CUDA")

    import ctranslate2

    report("CUDA device count: " + str(
        ctranslate2.get_cuda_device_count()
    ))

    report("STEP 4: Starting Whisper model loading")

    faulthandler.dump_traceback_later(
        45,
        repeat=True,
        file=log
    )

    model = WhisperModel(
        "large-v3",
        device="cuda",
        compute_type="float16"
    )

    faulthandler.cancel_dump_traceback_later()

    report("SUCCESS: Whisper loaded on GPU")

except BaseException:

    report("ERROR OCCURRED:")
    traceback.print_exc()

finally:

    faulthandler.cancel_dump_traceback_later()
    log.flush()
    log.close()
