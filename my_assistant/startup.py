import subprocess
import sys


WIFI_SCRIPT = r"C:\Projects\Ai Agent\my_assistant\wifi\auto_connect.py"
ASSISTANT_SCRIPT = r"C:\Projects\Ai Agent\my_assistant\main.py"


CREATE_NO_WINDOW = 0x08000000


def main():

    result = subprocess.run(
        [sys.executable, WIFI_SCRIPT],
        creationflags=CREATE_NO_WINDOW,
        check=False
    )

    if result.returncode != 0:
        return

    subprocess.Popen(
        [sys.executable, ASSISTANT_SCRIPT],
        creationflags=CREATE_NO_WINDOW
    )


if __name__ == "__main__":
    main()