import keyring
from getpass import getpass

SERVICE_NAME = "MyAssistant-SREC-WiFi"
USERNAME_KEY = "username"

username = input("Enter your SREC username: ")
password = getpass("Enter your SREC password: ")

keyring.set_password(SERVICE_NAME, USERNAME_KEY, username)
keyring.set_password(SERVICE_NAME, username, password)

print("Credentials saved.")