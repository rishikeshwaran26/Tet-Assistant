import time
import urllib.request

from wifi_manager import is_connected, connect_wifi
from wifi_login import login_to_sophos


WIFI_NAME = "SREC_CAMPUS"


def internet_available():
    try:
        url = "http://www.msftconnecttest.com/connecttest.txt"

        with urllib.request.urlopen(url, timeout=3) as response:
            content = response.read().decode("utf-8", errors="ignore").strip()

            return content == "Microsoft Connect Test"

    except Exception:
        return False


def wait_for_wifi():
    print(f"Checking {WIFI_NAME}...")

    if is_connected():
        print(f"{WIFI_NAME} is already connected.")
        return True

    print(f"{WIFI_NAME} is not connected.")
    connect_wifi()

    for attempt in range(15):
        time.sleep(2)

        if is_connected():
            print(f"Connected to {WIFI_NAME}.")
            return True

        print(f"Waiting for Wi-Fi... {attempt + 1}/15")

    print("Could not connect to Wi-Fi.")
    return False


def main():
    # 1. Make sure Wi-Fi is connected
    if not wait_for_wifi():
        return

    # 2. Check whether Internet is already available
    print("Checking Internet connection...")

    if internet_available():
        print("Internet is already available. Nothing to do.")
        return

    # 3. Internet isn't available, so authenticate through Sophos
    print("Internet is not available.")
    print("Starting Sophos login...")

    if login_to_sophos():
        print("Sophos login completed.")

        # Give the network a moment to update
        time.sleep(3)

        if internet_available():
            print("Internet connection confirmed. ✅")
        else:
            print("Login completed, but Internet could not be verified.")
    else:
        print("Sophos login failed.")


if __name__ == "__main__":
    main()