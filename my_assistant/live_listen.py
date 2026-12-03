import os
import time
import subprocess
from pathlib import Path

import numpy as np
import sounddevice as sd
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

CHUNK_DURATION = 0.1
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION)

SILENCE_THRESHOLD = 0.015
SILENCE_DURATION = 1.0
MAX_RECORDING_SECONDS = 15


# ─────────────────────────────────────
# LOAD WHISPER
# ─────────────────────────────────────

print("Loading Tet...")

model = WhisperModel(
    "large-v3",
    device="cuda",
    compute_type="float16"
)

print("Tet is ready.")
print()


# ─────────────────────────────────────
# LISTEN
# ─────────────────────────────────────

def listen():

    print("Listening...")

    frames = []

    speech_started = False
    silence_start = None
    start_time = time.time()

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32"
    ) as stream:

        while True:

            audio, overflowed = stream.read(CHUNK_SIZE)

            audio = audio[:, 0]

            volume = np.sqrt(np.mean(audio ** 2))

            if volume > SILENCE_THRESHOLD:

                if not speech_started:
                    print("Speech detected...")

                    speech_started = True

                silence_start = None

                frames.append(audio.copy())

            else:

                if speech_started:

                    frames.append(audio.copy())

                    if silence_start is None:
                        silence_start = time.time()

                    elif time.time() - silence_start >= SILENCE_DURATION:
                        break

            if time.time() - start_time >= MAX_RECORDING_SECONDS:
                break

    if not speech_started:
        return None

    return np.concatenate(frames)


# ─────────────────────────────────────
# TRANSCRIBE
# ─────────────────────────────────────

def transcribe(audio):

    segments, info = model.transcribe(
        audio,
        language="en",
        beam_size=5,
        vad_filter=True
    )

    text = ""

    for segment in segments:
        text += segment.text

    return text.strip()


# ─────────────────────────────────────
# COMMAND PROCESSOR
# ─────────────────────────────────────

def process_command(text):

    text = text.lower().strip()

    wake_words = [
        "hey tet",
        "hello tet",
        "hey, tet",
        "hello, tet"
    ]

    wake_word_found = False

    for wake_word in wake_words:

        if wake_word in text:

            wake_word_found = True

            command = text.replace(wake_word, "", 1).strip()

            print()
            print("Tet activated!")
            print("Command:", command)

            if "open chrome" in command:

                print("Opening Chrome...")

                subprocess.Popen(
                    r"C:\Program Files\Google\Chrome\Application\chrome.exe"
                )

            elif command:

                print("Unknown command:", command)

            break

    if not wake_word_found:

        print("Wake word not detected.")


# ─────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────

while True:

    audio = listen()

    if audio is None:
        continue

    print("Transcribing...")

    text = transcribe(audio)

    if text:

        print()
        print("Heard:", text)

        process_command(text)

        print()

    time.sleep(0.2)