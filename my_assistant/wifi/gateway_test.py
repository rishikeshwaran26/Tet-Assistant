import socket
import time

HOST = "172.16.0.2"
PORT = 8090

print("Checking Sophos gateway...")

for attempt in range(30):
    try:
        with socket.create_connection((HOST, PORT), timeout=1):
            print("✅ Sophos gateway is reachable!")
            break

    except OSError:
        print(f"Not reachable yet... attempt {attempt + 1}/30")
        time.sleep(1)

else:
    print("❌ Sophos gateway did not become reachable.")