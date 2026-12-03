import inspect
import os
import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_VENV = BASE_DIR / ".venv"
DEFAULT_MODEL_NAME = "tiny.en"
DEFAULT_DEVICE = "cuda"
DEFAULT_COMPUTE_TYPE = "float16"

WAKE_INITIAL_PROMPT = "Hey Tet. Hello Tet."
COMMAND_INITIAL_PROMPT = (
    "Open Chrome. Open Notepad. Open Calculator. "
    "Launch VLC. Start WhatsApp. Open Visual Studio Code. "
    "Open VS Code. Close Firefox. Exit Settings. "
    "Minimize Chrome. Maximize Notepad. Restore Calculator. Switch to Chrome. "
    "Show desktops. Show Task View. Switch to desktop 1. Next desktop. Previous desktop."
)
MAX_NO_SPEECH_PROB = 0.75
DEFAULT_TEMPERATURE = 0.0
DEFAULT_NO_REPEAT_NGRAM_SIZE = 2
NORM_TARGET_PEAK = 0.5
NORM_MAX_GAIN = 8.0
NORM_MIN_PEAK = 0.015

# Keep Windows DLL directory handles alive for the lifetime of the process.
_DLL_HANDLES: list[object] = []


def _cuda_dll_directories(venv_dir: Path | None = None) -> list[Path]:
    """Return existing NVIDIA CUDA DLL directories inside the virtual environment."""
    root = venv_dir if venv_dir is not None else (
        DEFAULT_VENV if DEFAULT_VENV.exists() else Path(sys.prefix)
    )
    candidates = [
        root / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin",
        root / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin",
        root / "Lib" / "site-packages" / "nvidia" / "cuda_nvrtc" / "bin",
    ]
    return [path for path in candidates if path.exists()]


def prepare_cuda_dlls(venv_dir: Path | None = None) -> list[Path]:
    """Register CUDA DLL paths before importing CTranslate2 or Faster-Whisper."""
    dll_dirs = _cuda_dll_directories(venv_dir)
    current_path = os.environ.get("PATH", "")
    path_entries = current_path.split(os.pathsep) if current_path else []

    new_entries: list[str] = []
    for path in dll_dirs:
        path_str = str(path)
        if hasattr(os, "add_dll_directory"):
            _DLL_HANDLES.append(os.add_dll_directory(path_str))
        if path_str not in path_entries and path_str not in new_entries:
            new_entries.append(path_str)

    if new_entries:
        os.environ["PATH"] = os.pathsep.join(new_entries + path_entries)

    return dll_dirs


def _resolve_hf_hub_cache(cache_dir: Path | None = None) -> Path:
    """Resolve the Hugging Face hub cache root directory."""
    if cache_dir is not None:
        return cache_dir
    if env_hub := os.environ.get("HF_HUB_CACHE"):
        return Path(env_hub)
    if env_home := os.environ.get("HF_HOME"):
        return Path(env_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def verify_local_whisper_cache(
    model_name: str = DEFAULT_MODEL_NAME,
    cache_dir: Path | None = None,
) -> Path:
    """Verify that a local Faster-Whisper snapshot exists and has all required files."""
    hub_cache = _resolve_hf_hub_cache(cache_dir)
    repo_folder = hub_cache / f"models--Systran--faster-whisper-{model_name}"

    if not repo_folder.exists():
        raise FileNotFoundError(
            f"Local Whisper cache not found for '{model_name}' at: {repo_folder}"
        )

    ref_main = repo_folder / "refs" / "main"
    if not ref_main.is_file():
        raise FileNotFoundError(
            f"Missing snapshot ref file for '{model_name}': {ref_main}"
        )

    commit_hash = ref_main.read_text(encoding="utf-8").strip()
    snapshot_dir = repo_folder / "snapshots" / commit_hash
    if not snapshot_dir.is_dir():
        raise FileNotFoundError(
            f"Missing snapshot directory for '{model_name}': {snapshot_dir}"
        )

    required_files = ["config.json", "model.bin", "tokenizer.json"]
    missing_or_empty: list[str] = []

    for filename in required_files:
        target = snapshot_dir / filename
        if not target.is_file() or target.stat().st_size == 0:
            missing_or_empty.append(filename)

    vocab_exists = any(
        (snapshot_dir / name).is_file() and (snapshot_dir / name).stat().st_size > 0
        for name in ("vocabulary.txt", "vocabulary.json")
    )
    if not vocab_exists:
        missing_or_empty.append("vocabulary.txt|vocabulary.json")

    if missing_or_empty:
        raise RuntimeError(
            f"Incomplete local cache for '{model_name}' at {snapshot_dir}. "
            f"Missing or empty: {', '.join(missing_or_empty)}"
        )

    return snapshot_dir


def load_whisper_model(
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = DEFAULT_DEVICE,
    compute_type: str = DEFAULT_COMPUTE_TYPE,
    local_files_only: bool = True,
    venv_dir: Path | None = None,
    cache_dir: Path | None = None,
):
    """Load Faster-Whisper on CUDA using the verified local cache without CPU fallback."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    dll_dirs = prepare_cuda_dlls(venv_dir=venv_dir)
    if device == "cuda" and not dll_dirs:
        raise RuntimeError(
            "CUDA DLL directories (cublas/cudnn/cuda_nvrtc) were not found in the virtual environment."
        )

    import ctranslate2

    if device == "cuda":
        cuda_count = ctranslate2.get_cuda_device_count()
        if cuda_count < 1:
            raise RuntimeError(
                f"CUDA device required for Whisper '{model_name}', but CTranslate2 detected {cuda_count} CUDA devices."
            )

    if local_files_only:
        verify_local_whisper_cache(model_name=model_name, cache_dir=cache_dir)

    from faster_whisper import WhisperModel

    kwargs: dict[str, object] = {
        "device": device,
        "compute_type": compute_type,
    }
    init_params = inspect.signature(WhisperModel.__init__).parameters
    if "local_files_only" in init_params:
        kwargs["local_files_only"] = local_files_only

    return WhisperModel(model_name, **kwargs)


def normalize_utterance_audio(
    audio: np.ndarray,
    target_peak: float = NORM_TARGET_PEAK,
    max_gain: float = NORM_MAX_GAIN,
    min_peak: float = NORM_MIN_PEAK,
) -> tuple[np.ndarray, float]:
    """Scale quiet segmented speech toward target_peak without amplifying silence/noise."""
    samples = np.asarray(audio, dtype=np.float32)
    if samples.size == 0:
        return samples, 1.0

    peak = float(np.max(np.abs(samples)))
    if peak < min_peak:
        return samples, 1.0

    gain = min(target_peak / peak, max_gain)
    if gain <= 1.0:
        return samples, 1.0

    scaled = np.clip(samples * gain, -1.0, 1.0).astype(np.float32, copy=False)
    return scaled, gain


def transcribe_utterance(
    model,
    audio: np.ndarray,
    initial_prompt: str | None = None,
    normalize: bool = True,
) -> str:
    """Transcribe one segmented float32 16 kHz utterance with tuned Step C settings."""
    if model is None or audio.size == 0:
        return ""

    prepared = normalize_utterance_audio(audio)[0] if normalize else audio
    kwargs: dict[str, object] = {
        "language": "en",
        "beam_size": 5,
        "vad_filter": True,
        "condition_on_previous_text": False,
        "temperature": DEFAULT_TEMPERATURE,
        "no_repeat_ngram_size": DEFAULT_NO_REPEAT_NGRAM_SIZE,
    }
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt

    segments, _info = model.transcribe(prepared, **kwargs)

    parts: list[str] = []
    for segment in segments:
        no_speech_prob = getattr(segment, "no_speech_prob", 0.0)
        if no_speech_prob is not None and no_speech_prob > MAX_NO_SPEECH_PROB:
            continue
        text = segment.text.strip()
        if text:
            parts.append(text)

    return " ".join(parts).strip()
