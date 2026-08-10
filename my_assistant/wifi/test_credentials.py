import keyring

SERVICE_NAME = "MyAssistant-SREC-WiFi"

username = keyring.get_password(SERVICE_NAME, "username")

if username:
    print("Username retrieved successfully.")
else:
    print("Username not found.")

password = keyring.get_password(SERVICE_NAME, username)

if password:
    print("Password retrieved successfully.")
else:
    print("Password not found.")