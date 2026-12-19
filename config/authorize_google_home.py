"""
One-time Google sign-in for JARVIS's Google Home control.

Run this from your project folder:
    pip install google-auth-oauthlib
    python config/authorize_google_home.py

It opens a browser, you sign in and click Allow, and it writes a fresh
config/token_google_assistant.json using the OAuth client in
config/client_secret_assistant.json.
"""
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

CONFIG_DIR = Path(__file__).resolve().parent
CLIENT_SECRET = CONFIG_DIR / "client_secret_assistant.json"
TOKEN_PATH = CONFIG_DIR / "token_google_assistant.json"
SCOPES = ["https://www.googleapis.com/auth/assistant-sdk-prototype"]


def main() -> None:
    if not CLIENT_SECRET.exists():
        raise SystemExit(f"Missing {CLIENT_SECRET}")

    flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRET), SCOPES)
    # prompt="consent" + access_type="offline" make sure Google returns a refresh token.
    creds = flow.run_local_server(
        port=0,
        access_type="offline",
        prompt="consent",
    )
    TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    print(f"Saved credentials to {TOKEN_PATH}")
    print("Refresh token present:", bool(creds.refresh_token))


if __name__ == "__main__":
    main()
