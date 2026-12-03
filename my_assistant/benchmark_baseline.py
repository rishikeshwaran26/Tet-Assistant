import argparse
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import re
import sys
import wave

import numpy as np

from audio_capture import CHUNK_SIZE, DEFAULT_PREROLL_SECONDS, SAMPLE_RATE
from command_executor import CommandExecutor, normalize_command_text
from record_baseline_samples import BASELINE_DIR, BASELINE_SAMPLES, SampleSpec
from wake_detector import SpeechSegment, SpeechSegmenter, normalize_and_match_wake_phrase
from whisper_loader import (
    DEFAULT_COMPUTE_TYPE,
    DEFAULT_DEVICE,
    DEFAULT_MODEL_NAME,
    load_whisper_model,
)


MAX_NO_SPEECH_PROB = 0.75
WAKE_INITIAL_PROMPT = "Hey Tet. Hello Tet."
PUNCT_NORM_PATTERN = re.compile(r"[^\w\s]")


@dataclass
class SegmentTrace:
    segment: SpeechSegment
    start_sec: float
    end_sec: float
    rms: float
    peak: float
    text: str


@dataclass
class SampleEvaluation:
    spec: SampleSpec
    present: bool
    file_duration_sec: float = 0.0
    file_rms: float = 0.0
    file_peak: float = 0.0
    segments: list[SegmentTrace] | None = None
    unclosed_at_eof: bool = False
    combined_text: str = ""
    phrase_exact_match: bool = False
    wake_detected: bool = False
    command_matched: str | None = None
    false_wake_on_noise: bool = False
    false_command_on_noise: bool = False
    error: str | None = None


def normalize_phrase_for_compare(text: str) -> str:
    """Normalize punctuation, casing, and spacing for exact phrase comparison."""
    cleaned = PUNCT_NORM_PATTERN.sub(" ", text.lower())
    return " ".join(cleaned.split())


def load_wav_as_float32(path: Path) -> tuple[np.ndarray, int]:
    """Load a mono 16-bit PCM WAV file into float32 samples in [-1.0, 1.0]."""
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sampwidth * 8}-bit ({path.name})")

    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        arr = arr.reshape(-1, channels)[:, 0]

    return arr, framerate


def replay_through_segmenter(audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> tuple[list[SegmentTrace], bool]:
    """Replay audio chunks through an unmodified SpeechSegmenter with current defaults."""
    if samplerate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz WAV, got {samplerate} Hz")

    preroll_chunks = max(1, math.ceil((DEFAULT_PREROLL_SECONDS * SAMPLE_RATE) / CHUNK_SIZE))
    preroll: deque[np.ndarray] = deque(maxlen=preroll_chunks)
    segmenter = SpeechSegmenter(
        preroll_provider=lambda: [chunk.copy() for chunk in preroll],
    )

    traces: list[SegmentTrace] = []
    chunk_dur = CHUNK_SIZE / float(SAMPLE_RATE)
    onset_chunk_idx: int | None = None
    seen_count = 0

    total_chunks = math.ceil(len(audio) / float(CHUNK_SIZE))
    for idx in range(total_chunks):
        chunk = audio[idx * CHUNK_SIZE : (idx + 1) * CHUNK_SIZE]
        if len(chunk) < CHUNK_SIZE:
            chunk = np.pad(chunk, (0, CHUNK_SIZE - len(chunk)))

        rms = float(np.sqrt(np.mean(chunk * chunk)))
        was_started = segmenter._speech_started
        segmenter.process_frame(chunk, rms)
        is_started = segmenter._speech_started

        if not was_started and is_started:
            onset_chunk_idx = max(0, idx - len(preroll))

        while segmenter.utterance_queue.qsize() > seen_count:
            seg = segmenter.utterance_queue.get_nowait()
            start_idx = onset_chunk_idx if onset_chunk_idx is not None else max(0, idx - len(seg.audio) // CHUNK_SIZE)
            end_idx = idx + 1
            seg_rms = float(np.sqrt(np.mean(seg.audio * seg.audio)))
            seg_peak = float(np.max(np.abs(seg.audio)))
            traces.append(
                SegmentTrace(
                    segment=seg,
                    start_sec=start_idx * chunk_dur,
                    end_sec=end_idx * chunk_dur,
                    rms=seg_rms,
                    peak=seg_peak,
                    text="",
                )
            )
            onset_chunk_idx = None

        preroll.append(chunk)

    return traces, segmenter._speech_started


def transcribe_with_current_settings(model, audio: np.ndarray, initial_prompt: str | None) -> str:
    """Transcribe audio using Tet's exact current Whisper tiny.en settings."""
    kwargs = {
        "language": "en",
        "beam_size": 5,
        "vad_filter": True,
        "condition_on_previous_text": False,
    }
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt

    segments, _info = model.transcribe(audio, **kwargs)
    parts: list[str] = []
    for seg in segments:
        no_speech_prob = getattr(seg, "no_speech_prob", 0.0)
        if no_speech_prob is not None and no_speech_prob > MAX_NO_SPEECH_PROB:
            continue
        txt = seg.text.strip()
        if txt:
            parts.append(txt)
    return " ".join(parts).strip()


def evaluate_baseline(
    samples_dir: Path,
    model,
    sample_specs: tuple[SampleSpec, ...] = BASELINE_SAMPLES,
) -> list[SampleEvaluation]:
    """Evaluate all expected baseline recordings without launching any apps."""
    # Never allow process spawning during benchmarking.
    matcher = CommandExecutor(
        popen_fn=lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("Application launch blocked during benchmark")
        )
    )

    results: list[SampleEvaluation] = []
    for spec in sample_specs:
        wav_path = samples_dir / spec.filename
        if not wav_path.is_file():
            results.append(SampleEvaluation(spec=spec, present=False))
            continue

        try:
            audio, sr = load_wav_as_float32(wav_path)
            file_rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
            file_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
            file_dur = len(audio) / float(sr) if sr else 0.0

            traces, unclosed = replay_through_segmenter(audio, samplerate=sr)
            ev = SampleEvaluation(
                spec=spec,
                present=True,
                file_duration_sec=file_dur,
                file_rms=file_rms,
                file_peak=file_peak,
                segments=traces,
                unclosed_at_eof=unclosed,
            )

            if not traces:
                results.append(ev)
                continue

            if spec.category == "wake":
                for tr in traces:
                    tr.text = transcribe_with_current_settings(
                        model, tr.segment.audio, initial_prompt=WAKE_INITIAL_PROMPT
                    )
                ev.combined_text = " ".join(tr.text for tr in traces if tr.text).strip()
                ev.phrase_exact_match = (
                    normalize_phrase_for_compare(ev.combined_text)
                    == normalize_phrase_for_compare(spec.expected_phrase)
                )
                ev.wake_detected = any(
                    normalize_and_match_wake_phrase(tr.text)[0] for tr in traces if tr.text
                ) or normalize_and_match_wake_phrase(ev.combined_text)[0]

            elif spec.category == "command":
                for tr in traces:
                    tr.text = transcribe_with_current_settings(
                        model, tr.segment.audio, initial_prompt=None
                    )
                ev.combined_text = " ".join(tr.text for tr in traces if tr.text).strip()
                ev.phrase_exact_match = (
                    normalize_phrase_for_compare(ev.combined_text)
                    == normalize_phrase_for_compare(spec.expected_phrase)
                )
                # Match using CommandExecutor.match() directly; never execute.
                for candidate_text in [tr.text for tr in traces if tr.text] + [ev.combined_text]:
                    target = matcher.match(normalize_command_text(candidate_text))
                    if target is not None:
                        ev.command_matched = target.name
                        break

            else:
                # Noise: evaluate against both IDLE wake detection and LISTENING command matching.
                wake_texts: list[str] = []
                cmd_texts: list[str] = []
                for tr in traces:
                    w_txt = transcribe_with_current_settings(
                        model, tr.segment.audio, initial_prompt=WAKE_INITIAL_PROMPT
                    )
                    c_txt = transcribe_with_current_settings(
                        model, tr.segment.audio, initial_prompt=None
                    )
                    tr.text = w_txt or c_txt
                    if w_txt:
                        wake_texts.append(w_txt)
                    if c_txt:
                        cmd_texts.append(c_txt)
                    if w_txt and normalize_and_match_wake_phrase(w_txt)[0]:
                        ev.false_wake_on_noise = True
                    if c_txt and matcher.match(normalize_command_text(c_txt)) is not None:
                        ev.false_command_on_noise = True

                ev.combined_text = " | ".join(
                    [t for t in (" ".join(wake_texts).strip(), " ".join(cmd_texts).strip()) if t]
                )

            results.append(ev)

        except Exception as exc:
            results.append(SampleEvaluation(spec=spec, present=True, error=str(exc)))

    return results


def format_report(results: list[SampleEvaluation], samples_dir: Path) -> str:
    """Format a readable baseline voice recognition accuracy report."""
    lines: list[str] = []
    present = [r for r in results if r.present and r.error is None]
    missing = [r for r in results if not r.present]
    errored = [r for r in results if r.error is not None]

    speech = [r for r in present if r.spec.category in ("wake", "command")]
    segmented_speech = [r for r in speech if r.segments]
    dropped_speech = [r for r in speech if not r.segments]

    wake_samples = [r for r in present if r.spec.category == "wake"]
    wake_hits = [r for r in wake_samples if r.wake_detected]

    cmd_samples = [r for r in present if r.spec.category == "command"]
    cmd_hits = [r for r in cmd_samples if r.command_matched == r.spec.expected_command]

    noise_samples = [r for r in present if r.spec.category == "noise"]
    noise_segmented = [r for r in noise_samples if r.segments]
    noise_false_wake = [r for r in noise_samples if r.false_wake_on_noise]
    noise_false_cmd = [r for r in noise_samples if r.false_command_on_noise]

    lines.append("=" * 78)
    lines.append("TET PHASE 2 — BASELINE VOICE RECOGNITION BENCHMARK REPORT")
    lines.append("=" * 78)
    lines.append(f"Samples directory        : {samples_dir}")
    lines.append(f"Expected recordings      : {len(results)}")
    lines.append(f"Found recordings         : {len(present) + len(errored)}")
    lines.append(f"Missing recordings       : {len(missing)}")
    if missing:
        lines.append("  Missing files          : " + ", ".join(r.spec.filename for r in missing))
    if errored:
        lines.append(f"Read/replay errors       : {len(errored)}")

    seg_pct = (100.0 * len(segmented_speech) / len(speech)) if speech else 0.0
    lines.append(
        f"Speech segmentation rate : {len(segmented_speech)}/{len(speech)} ({seg_pct:.1f}%)"
    )
    lines.append(f"Dropped speech utterances: {len(dropped_speech)}")
    if dropped_speech:
        lines.append(
            "  Dropped files          : " + ", ".join(r.spec.filename for r in dropped_speech)
        )

    wake_pct = (100.0 * len(wake_hits) / len(wake_samples)) if wake_samples else 0.0
    lines.append(
        f"Wake detection accuracy  : {len(wake_hits)}/{len(wake_samples)} ({wake_pct:.1f}%)"
    )

    cmd_pct = (100.0 * len(cmd_hits) / len(cmd_samples)) if cmd_samples else 0.0
    lines.append(
        f"Exact command accuracy   : {len(cmd_hits)}/{len(cmd_samples)} ({cmd_pct:.1f}%)"
    )

    lines.append(
        f"Noise false triggers     : {len(noise_false_wake)} wake / {len(noise_false_cmd)} command "
        f"(segmented: {len(noise_segmented)}/{len(noise_samples)})"
    )

    lines.append("")
    lines.append("Accuracy by Phrase:")
    for phrase in ("Hey Tet", "Hello Tet", "Open Notepad", "Open Calculator", "Open Chrome"):
        group = [r for r in present if r.spec.label == phrase]
        if not group:
            lines.append(f"  {phrase:18s}: 0/0 (missing)")
            continue
        seg_ok = sum(1 for r in group if r.segments)
        exact_ok = sum(1 for r in group if r.phrase_exact_match)
        func_ok = sum(
            1
            for r in group
            if (r.wake_detected if r.spec.category == "wake" else r.command_matched == r.spec.expected_command)
        )
        lines.append(
            f"  {phrase:18s}: segmented={seg_ok}/{len(group)} | "
            f"exact_text={exact_ok}/{len(group)} | functional_match={func_ok}/{len(group)}"
        )

    lines.append("")
    lines.append("Per-Recording Details:")
    lines.append("-" * 78)
    for r in results:
        if not r.present:
            lines.append(f"{r.spec.filename:24s} | MISSING | expected={r.spec.label!r}")
            continue
        if r.error is not None:
            lines.append(f"{r.spec.filename:24s} | ERROR: {r.error}")
            continue

        segs = r.segments or []
        seg_desc = (
            ", ".join(
                f"[{s.start_sec:.2f}s-{s.end_sec:.2f}s rms={s.rms:.4f} peak={s.peak:.4f}]"
                for s in segs
            )
            if segs
            else "NONE (dropped)"
        )
        eof_note = " (unclosed at EOF)" if r.unclosed_at_eof else ""

        if r.spec.category == "wake":
            status = "PASS" if r.wake_detected else "FAIL"
        elif r.spec.category == "command":
            status = "PASS" if r.command_matched == r.spec.expected_command else "FAIL"
        else:
            status = "FAIL" if (r.false_wake_on_noise or r.false_command_on_noise) else "PASS"

        lines.append(
            f"{r.spec.filename:24s} | {status:4s} | expected={r.spec.expected_phrase!r} | "
            f"recognized={r.combined_text!r} | exact={r.phrase_exact_match}"
        )
        lines.append(
            f"  file: dur={r.file_duration_sec:.2f}s rms={r.file_rms:.5f} peak={r.file_peak:.4f} | "
            f"segments({len(segs)}): {seg_desc}{eof_note}"
        )

    lines.append("=" * 78)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline baseline voice benchmark on recorded WAVs.")
    parser.add_argument(
        "--samples-dir",
        type=Path,
        default=BASELINE_DIR,
        help="Folder containing baseline WAV files.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional output path for the text report (defaults to <samples-dir>/baseline_report.txt when recordings exist).",
    )
    args = parser.parse_args(argv)

    present_count = sum(1 for spec in BASELINE_SAMPLES if (args.samples_dir / spec.filename).is_file())
    if present_count == 0:
        print(f"No baseline recordings found in {args.samples_dir}.")
        print("Record samples first using:")
        print(r"  .\.venv\Scripts\python.exe record_baseline_samples.py")
        return 1

    print(
        f"Loading Whisper {DEFAULT_MODEL_NAME} ({DEFAULT_DEVICE}, {DEFAULT_COMPUTE_TYPE}, local_files_only=True)..."
    )
    model = load_whisper_model(
        model_name=DEFAULT_MODEL_NAME,
        device=DEFAULT_DEVICE,
        compute_type=DEFAULT_COMPUTE_TYPE,
        local_files_only=True,
    )

    results = evaluate_baseline(args.samples_dir, model)
    report = format_report(results, args.samples_dir)
    print()
    print(report)

    report_path = args.report_out or (args.samples_dir / "baseline_report.txt")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved report to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
