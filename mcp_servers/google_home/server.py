"""
Google Home MCP server for JARVIS.

Sends natural-language commands ("turn off the bedroom light") to the Google
Assistant Service (gRPC) using the OAuth token created by
config/authorize_google_home.py.

Install:
    pip install mcp google-assistant-grpc google-auth google-auth-oauthlib requests grpcio

Optional settings in config/api_keys.json:
    "plugin_config": {
        "google_home": {
            "device_model_id": "...",
            "device_id": "...",
            "language_code": "en-US"
        }
    }
device_model_id is optional and can override the project_id from the OAuth
client file. device_id defaults to "jarvis-pc" and language_code defaults to
"en-US".
"""
import os
import sys
import threading
import time
import base64
from importlib import import_module

# google-assistant-grpc ships old generated protobuf code that newer protobuf
# versions reject ("Descriptors cannot be created directly"). Forcing the
# pure-Python implementation fixes it without downgrading anything in your venv.
# This must run BEFORE any google.* import below.
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import json
from pathlib import Path

import google.auth.transport.requests
import google.oauth2.credentials
try:
    from mcp.server.mcpserver import MCPServer as FastMCP  # mcp 2.x
except ImportError:
    from mcp.server.fastmcp import FastMCP  # mcp 1.x

# mcp_servers/google_home/server.py -> project root is two levels up from this folder
CONFIG_DIR = Path(
    os.environ.get("JARVIS_CONFIG_DIR", Path(__file__).resolve().parents[2] / "config")
)
TOKEN_PATH = CONFIG_DIR / "token_google_assistant.json"
CLIENT_SECRET_PATH = CONFIG_DIR / "client_secret_assistant.json"
API_KEYS_PATH = CONFIG_DIR / "api_keys.json"
STATE_PATH = CONFIG_DIR.parent / "memory" / "google_home_state.json"

ENDPOINT = "embeddedassistant.googleapis.com"
SCOPES = ["https://www.googleapis.com/auth/assistant-sdk-prototype"]
DEADLINE_SECONDS = 185
CONVERSATION_TTL_SECONDS = 30 * 60
_conversation_lock = threading.Lock()

mcp = FastMCP("google_home")


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _settings() -> dict:
    cfg = _read_json(API_KEYS_PATH).get("plugin_config", {}).get("google_home", {})
    project_id = _read_json(CLIENT_SECRET_PATH).get("installed", {}).get("project_id", "")
    model_id = (cfg.get("device_model_id") or project_id or "").strip()
    if not model_id:
        raise RuntimeError(
            "Google Assistant project ID is unavailable. Add a device_model_id under "
            'plugin_config.google_home in config/api_keys.json, or restore the '
            "project_id in the installed OAuth client file."
        )
    return {
        "device_model_id": model_id,
        "device_id": (cfg.get("device_id") or "jarvis-pc").strip(),
        "language_code": (cfg.get("language_code") or "en-US").strip(),
    }


def _credentials() -> google.oauth2.credentials.Credentials:
    if not TOKEN_PATH.exists():
        raise RuntimeError(
            "No token found. Run: python config/authorize_google_home.py"
        )
    creds = google.oauth2.credentials.Credentials.from_authorized_user_file(
        str(TOKEN_PATH), SCOPES
    )
    if not creds.valid:
        creds.refresh(google.auth.transport.requests.Request())
        # Replace the token atomically so an interrupted write cannot corrupt it.
        tmp = TOKEN_PATH.with_name("token_google_assistant.tmp.json")
        tmp.write_text(creds.to_json(), encoding="utf-8")
        tmp.replace(TOKEN_PATH)
    return creds


def _load_conversation_state(settings: dict) -> bytes:
    saved = _read_json(STATE_PATH)
    if any(saved.get(k) != settings[k] for k in
           ("device_model_id", "device_id", "language_code")):
        return b""
    try:
        age = time.time() - float(saved.get("updated_at", 0))
    except (ValueError, TypeError):
        return b""
    if age > CONVERSATION_TTL_SECONDS:
        return b""
    try:
        return base64.b64decode(saved.get("conversation_state", ""), validate=True)
    except (ValueError, TypeError):
        return b""


def _save_conversation_state(settings: dict, state: bytes) -> None:
    if not state:
        STATE_PATH.unlink(missing_ok=True)
        return
    data = {
        **settings,
        "conversation_state": base64.b64encode(state).decode("ascii"),
        "updated_at": time.time(),
    }
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_name("google_home_state.tmp.json")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    tmp.replace(STATE_PATH)
    try:
        STATE_PATH.chmod(0o600)
    except OSError:
        pass  # Windows does not implement POSIX file modes.


def _ask_assistant(text: str) -> str:
    text = str(text or "").strip()
    if not text:
        raise ValueError("The Google Assistant command cannot be empty.")
    # The Assistant SDK returns opaque conversation state for follow-up turns.
    # Serialize calls so two voice commands cannot overwrite each other's state.
    with _conversation_lock:
        return _ask_assistant_locked(text)


def _ask_assistant_locked(text: str) -> str:
    s = _settings()
    creds = _credentials()
    conversation_state = _load_conversation_state(s)
    # Load generated modules dynamically so static analyzers do not require
    # the optional google-assistant-grpc package to be installed in this env.
    assistant_pb2 = import_module(
        "google.assistant.embedded.v1alpha2.embedded_assistant_pb2"
    )
    assistant_grpc = import_module(
        "google.assistant.embedded.v1alpha2.embedded_assistant_pb2_grpc"
    )
    import google.auth.transport.grpc
    http_request = google.auth.transport.requests.Request()
    channel = google.auth.transport.grpc.secure_authorized_channel(
        creds, http_request, ENDPOINT
    )
    try:
        stub = assistant_grpc.EmbeddedAssistantStub(channel)
        config = assistant_pb2.AssistConfig(
            audio_out_config=assistant_pb2.AudioOutConfig(
                # Not played aloud; full volume keeps the reply transcribable.
                encoding="LINEAR16", sample_rate_hertz=16000, volume_percentage=100
            ),
            dialog_state_in=assistant_pb2.DialogStateIn(
                language_code=s["language_code"],
                is_new_conversation=not bool(conversation_state),
                conversation_state=conversation_state,
            ),
            device_config=assistant_pb2.DeviceConfig(
                device_id=s["device_id"], device_model_id=s["device_model_id"]
            ),
            text_query=text,
        )
        request = assistant_pb2.AssistRequest(config=config)
        reply = ""
        next_state = b""
        audio = bytearray()
        follow_on = False
        for resp in stub.Assist(iter([request]), DEADLINE_SECONDS):
            if resp.audio_out.audio_data:
                audio.extend(resp.audio_out.audio_data)
            dialog = getattr(resp, "dialog_state_out", None)
            if dialog is not None:
                if dialog.supplemental_display_text:
                    reply = dialog.supplemental_display_text
                if dialog.microphone_mode == assistant_pb2.DialogStateOut.DIALOG_FOLLOW_ON:
                    follow_on = True
                state = bytes(dialog.conversation_state)
                if state:
                    next_state = state
        _save_conversation_state(s, next_state)
    finally:
        channel.close()

    # For smart-home commands the Assistant SDK almost never fills the text
    # field; the real answer ("Sorry, I can't reach Bravia 3 right now") is only
    # spoken. Transcribe it so failures are not reported as success.
    if not reply and audio:
        reply = _transcribe(bytes(audio))
    return _interpret_reply(reply, follow_on)


_FAILURE_PATTERNS = (
    (("can't reach", "couldn't reach", "not responding", "offline", "unavailable"),
     "Google Home cannot reach this device through its manufacturer's cloud. In the "
     "Google Home app, check whether the device shows Offline; if so, relink its "
     "service (Settings > Works with Google) and make sure the device is not in deep "
     "standby."),
    (("hasn't been set up", "isn't set up", "not set up"),
     "No Google Home device matches that name. Use the exact device name shown in "
     "the Google Home app."),
    (("not supported", "isn't supported", "can't do that"),
     "Google Assistant does not support this command for this device."),
    (("sorry", "something went wrong", "try again"), ""),
)


def _interpret_reply(reply: str, follow_on: bool) -> str:
    reply = (reply or "").strip()
    if not reply:
        return ("Command sent, but Google Assistant gave no confirmation, so it is "
                "unknown whether the device responded.")
    low = reply.lower()
    for needles, hint in _FAILURE_PATTERNS:
        if any(n in low for n in needles):
            msg = f'Google Home error: Google Assistant said "{reply}"'
            return f"{msg}. {hint}" if hint else msg
    if follow_on:
        return (f"Google Assistant asked a follow-up question: \"{reply}\" "
                "Ask the user and send their answer as the next command.")
    return f"Google Assistant: {reply}"


_whisper_model = None
_whisper_lock = threading.Lock()


def _transcribe(pcm16: bytes) -> str:
    """Transcribe 16 kHz mono LINEAR16 audio returned by the Assistant."""
    global _whisper_model
    try:
        import numpy as np
        from faster_whisper import WhisperModel
        with _whisper_lock:
            if _whisper_model is None:
                # CPU avoids hard failures when CUDA/cuBLAS DLLs are missing.
                _whisper_model = WhisperModel("base.en", device="cpu", compute_type="int8")
            samples = np.frombuffer(pcm16, np.int16).astype(np.float32) / 32768.0
            segments, _ = _whisper_model.transcribe(samples, language="en", beam_size=1)
            return " ".join(seg.text.strip() for seg in segments).strip()
    except Exception as exc:
        print(f"google_home: could not transcribe Assistant reply: {exc}", file=sys.stderr)
        return ""


@mcp.tool()
def google_home_command(command: str) -> str:
    """Send a command to Google Assistant to control devices and routines in the
    user's Google Home. Use this when the user asks to turn a Home device on or
    off, dim or brighten lights, set a thermostat temperature, change a device
    mode, run a Home routine, or follow up on a recent Home command. Pass one
    concise natural-language command that preserves the user's target, action,
    and value (for example, 'turn off the living room lights' or 'set the
    thermostat to 22 degrees'). Use the device name exactly as it appears in
    Google Home (for example 'Bravia 3' or 'Tata Play'). Do not guess a missing
    device or setting. If the result starts with 'Google Home error', tell the
    user the command failed and why; never claim it succeeded."""
    if not command or not command.strip():
        return "Google Home error: command is empty."
    try:
        return _ask_assistant(command)
    except Exception as exc:  # surface the real error to JARVIS instead of crashing
        return f"Google Home error: {exc}"


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--login":
        # Keep the documented login command working without importing OAuth
        # setup code into the long-running MCP server process.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from config.authorize_google_home import main as authorize
        authorize()
    elif len(sys.argv) > 1:
        # Direct command-line invocation: prints Google's reply or a traceback.
        print(_ask_assistant(" ".join(sys.argv[1:])))
    else:
        mcp.run(transport="stdio")
