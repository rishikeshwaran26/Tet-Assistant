import subprocess
import time


WIFI_NAME = "SREC_CAMPUS"
CREATE_NO_WINDOW = 0x08000000


def get_wifi_status():
    result = subprocess.run(
        ["netsh", "wlan", "show", "interfaces"],
        capture_output=True,
        text=True,
        creationflags=CREATE_NO_WINDOW
    )

    return result.stdout


def is_connected():
    output = get_wifi_status()

    return (
        "State" in output
        and "connected" in output.lower()
        and f"SSID                   : {WIFI_NAME}" in output
    )


def connect_wifi():
    print(f"Connecting to {WIFI_NAME}...")

    subprocess.run(
        ["netsh", "wlan", "connect", f"name={WIFI_NAME}"],
        capture_output=True,
        text=True,
        creationflags=CREATE_NO_WINDOW
    )


if is_connected():
    print(f"Already connected to {WIFI_NAME}.")
else:
    connect_wifi()

    for _ in range(10):
        time.sleep(2)

        if is_connected():
            print(f"Connected to {WIFI_NAME}.")
            break
    else:
        print("Could not connect to Wi-Fi.")