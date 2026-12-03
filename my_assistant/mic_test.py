import sounddevice as sd

print("Available microphones:")
print()

devices = sd.query_devices()

for i, device in enumerate(devices):
    if device["max_input_channels"] > 0:
        print(f"[{i}] {device['name']}")

print()
print("Default input device:")
print(sd.query_devices(kind="input"))