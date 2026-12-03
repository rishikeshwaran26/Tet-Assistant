import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
import wave

import numpy as np
import sounddevice as sd

from audio_capture import CHANNELS, CHUNK_SIZE, SAMPLE_RATE, select_input_device


BASE_DIR = Path(__file__).resolve().parent
BASELINE_DIR = BASE_DIR / "audio_samples" / "baseline"

PRE_SILENCE_CHUNKS = 10     # ~0.64 s before speech cue
SPEECH_WINDOW_CHUNKS = 38   # ~2.43 s speaking window
POST_SILENCE_CHUNKS = 16    # ~1.02 s trailing silence


@dataclass(frozen=True)
class SampleSpec:
    """Definition of one baseline voice/noise recording sample."""

    filename: str
    label: str
    expected_phrase: str
    category: str  # "wake", "command", or "noise"
    expected_command: str | None = None


BASELINE_SAMPLES: tuple[SampleSpec, ...] = (
    SampleSpec("hey_tet_01.wav", "Hey Tet", "Hey Tet", "wake"),
    SampleSpec("hey_tet_02.wav", "Hey Tet", "Hey Tet", "wake"),
    SampleSpec("hey_tet_03.wav", "Hey Tet", "Hey Tet", "wake"),
    SampleSpec("hello_tet_01.wav", "Hello Tet", "Hello Tet", "wake"),
    SampleSpec("hello_tet_02.wav", "Hello Tet", "Hello Tet", "wake"),
    SampleSpec("hello_tet_03.wav", "Hello Tet", "Hello Tet", "wake"),
    SampleSpec("open_notepad_01.wav", "Open Notepad", "Open Notepad", "command", "notepad"),
    SampleSpec("open_notepad_02.wav", "Open Notepad", "Open Notepad", "command", "notepad"),
    SampleSpec("open_notepad_03.wav", "Open Notepad", "Open Notepad", "command", "notepad"),
    SampleSpec("open_calculator_01.wav", "Open Calculator", "Open Calculator", "command", "calculator"),
    SampleSpec("open_calculator_02.wav", "Open Calculator", "Open Calculator", "command", "calculator"),
    SampleSpec("open_calculator_03.wav", "Open Calculator", "Open Calculator", "command", "calculator"),
    SampleSpec("open_chrome_01.wav", "Open Chrome", "Open Chrome", "command", "chrome"),
    SampleSpec("open_chrome_02.wav", "Open Chrome", "Open Chrome", "command", "chrome"),
    SampleSpec("open_chrome_03.wav", "Open Chrome", "Open Chrome", "command", "chrome"),
    SampleSpec("room_noise_01.wav", "Quiet room noise / no command", "", "noise"),
    SampleSpec("room_noise_02.wav", "Quiet room noise / no command", "", "noise"),
)


def save_wav_float32_as_pcm16(path: Path, audio: np.ndarray, samplerate: int = SAMPLE_RATE):
    """Save mono float32 samples in [-1.0, 1.0] as a standard 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype(np.int16)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(pcm16.tobytes())


def record_sample(
    device_index: int,
    spec: SampleSpec,
    countdown_seconds: float = 0.6,
) -> np.ndarray:
    """Record one baseline sample using float32 capture with leading and trailing silence."""
    for step in (3, 2, 1):
        print(f"  Starting in {step}...", flush=True)
        time.sleep(countdown_seconds)

    chunks: list[np.ndarray] = []

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=CHUNK_SIZE,
        device=device_index,
    ) as stream:
        print("  [Keep quiet ~0.6s before speaking...]", flush=True)
        for _ in range(PRE_SILENCE_CHUNKS):
            data, _ = stream.read(CHUNK_SIZE)
            chunks.append(np.asarray(data[:, 0], dtype=np.float32).copy())

        if spec.category == "noise":
            print("  >>> STAY QUIET (recording room noise ~2.5s) <<<", flush=True)
        else:
            print(f'  >>> SPEAK NOW: "{spec.label}" <<<', flush=True)

        for _ in range(SPEECH_WINDOW_CHUNKS):
            data, _ = stream.read(CHUNK_SIZE)
            chunks.append(np.asarray(data[:, 0], dtype=np.float32).copy())

        print("  [Finishing with ~1.0s silence...]", flush=True)
        for _ in range(POST_SILENCE_CHUNKS):
            data, _ = stream.read(CHUNK_SIZE)
            chunks.append(np.asarray(data[:, 0], dtype=np.float32).copy())

    return np.concatenate(chunks).astype(np.float32, copy=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Record baseline voice samples for Tet Phase 2.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASELINE_DIR,
        help="Destination folder for baseline WAV recordings.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip samples whose WAV file already exists.",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Record only samples whose filename contains this substring.",
    )
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    try:
        device_idx, device_name = select_input_device(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
        )
    except Exception as exc:
        print(f"[ERROR] Could not select Realtek microphone: {exc}", file=sys.stderr)
        return 1

    samples = [
        s for s in BASELINE_SAMPLES
        if not args.only or args.only.lower() in s.filename.lower()
    ]
    if not samples:
        print("No matching baseline sample specifications found.")
        return 1

    print("=" * 64)
    print("Tet Baseline Speech Recorder")
    print(f"Microphone : [{device_idx}] {device_name}")
    print(f"Format     : {SAMPLE_RATE} Hz, {CHANNELS} ch, float32 capture -> 16-bit PCM WAV")
    print(f"Output dir : {args.output_dir}")
    print(f"Samples    : {len(samples)} total")
    print("=" * 64)
    print()

    total = len(samples)
    for idx, spec in enumerate(samples, 1):
        out_path = args.output_dir / spec.filename
        if args.resume and out_path.is_file():
            print(f"[{idx}/{total}] Skipping existing {spec.filename}")
            continue

        while True:
            print("-" * 64)
            print(f"[{idx}/{total}] File: {spec.filename}")
            if spec.category == "noise":
                print("Instruction : Stay quiet (record normal room background noise)")
            else:
                print(f'Phrase      : "{spec.label}"')

            choice = input("Press [Enter] to record, [s] to skip, or [q] to quit: ").strip().lower()
            if choice == "q":
                print("Recording session stopped by user.")
                return 0
            if choice == "s":
                print(f"Skipped {spec.filename}.")
                break

            try:
                audio = record_sample(device_idx, spec)
            except Exception as exc:
                print(f"[ERROR] Recording failed: {exc}", file=sys.stderr)
                retry = input("Press [r] to retry, [s] to skip, or [q] to quit: ").strip().lower()
                if retry == "r":
                    continue
                if retry == "q":
                    return 1
                break

            save_wav_float32_as_pcm16(out_path, audio, SAMPLE_RATE)
            rms = float(np.sqrt(np.mean(audio * audio)))
            peak = float(np.max(np.abs(audio)))
            dur = len(audio) / float(SAMPLE_RATE)
            print(f"  Saved {out_path.name} ({dur:.2f}s) | peak={peak:.4f}, rms={rms:.5f}")
            if spec.category != "noise" and peak < 0.002:
                print("  [WARNING] Audio looks very quiet (peak < 0.002). Consider re-recording.")

            after = input("Press [Enter] for next sample, [r] to re-record, or [q] to quit: ").strip().lower()
            if after == "r":
                continue
            if after == "q":
                print("Recording session stopped by user.")
                return 0
            break

    print()
    print("Recording pass finished. Next, run:")
    print(r"  .\.venv\Scripts\python.exe benchmark_baseline.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
