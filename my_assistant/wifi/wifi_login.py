import keyring
import socket
import time
from selenium import webdriver

SERVICE_NAME = "MyAssistant-SREC-WiFi"

HOST = "172.16.0.2"
PORT = 8090
LOGIN_URL = f"http://{HOST}:{PORT}/httpclient.html"


def wait_for_gateway():
    print("Waiting for Sophos gateway...")

    for attempt in range(30):
        try:
            with socket.create_connection((HOST, PORT), timeout=1):
                print("Sophos gateway is reachable.")
                return True
        except OSError:
            print(f"Waiting... {attempt + 1}/30")
            time.sleep(1)

    return False


def login_to_sophos():
    username = keyring.get_password(SERVICE_NAME, "username")

    if username is None:
        print("SREC username not found.")
        return False

    password = keyring.get_password(SERVICE_NAME, username)

    if password is None:
        print("SREC password not found.")
        return False

    print("Opening Sophos login page...")

    driver = webdriver.Chrome()

    try:
        driver.get(LOGIN_URL)

        driver.find_element("id", "username").send_keys(username)
        driver.find_element("id", "password").send_keys(password)
        driver.find_element("id", "loginbutton").click()

        print("Login submitted successfully.")
        time.sleep(3)

        return True

    finally:
        driver.quit()


if wait_for_gateway():
    login_to_sophos()
else:
    print("Sophos gateway could not be reached.")