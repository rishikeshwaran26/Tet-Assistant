import sounddevice as sd
import wave

SAMPLE_RATE = 16000
CHANNELS = 1
DURATION = 5
OUTPUT_FILE = "test_audio.wav"

print("Recording for 5 seconds...")
print("Speak normally now!")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=CHANNELS,
    dtype="int16"
)

sd.wait()

with wave.open(OUTPUT_FILE, "wb") as file:
    file.setnchannels(CHANNELS)
    file.setsampwidth(2)
    file.setframerate(SAMPLE_RATE)
    file.writeframes(audio.tobytes())

print(f"Recording saved as: {OUTPUT_FILE}")