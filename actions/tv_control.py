"""
Sony BRAVIA TV control: power on/off and opening apps (Netflix, YouTube, ...).

Three channels, best first:
  • Power — Sony Simple IP Control (TCP 20060, local, instant). Needs
    "IP control" and "Remote start" on in the TV's network settings. Falls back
    to Google Home ("turn on Bravia 3") through mcp_servers/google_home.
  • Apps / keys — the Google TV remote protocol (TCP 6466/6467), the same one
    the Google TV phone app uses. One-time pairing: tv_control(action="pair")
    shows a code on the TV, then tv_control(action="pair", code="XXXXXX").

Settings (optional) in config/api_keys.json:
    "plugin_config": {"tv": {"host": "192.168.50.159", "google_home_name": "Bravia 3"}}
Without a host the TV is found on the network by its name and cached.
"""
from __future__ import annotations

import asyncio
import json
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

_BASE = Path(__file__).resolve().parents[1]
_CONFIG = _BASE / "config"
_CERT_DIR = _CONFIG / "certs"                   # gitignored
_CERT = _CERT_DIR / "tv_remote.crt"
_KEY = _CERT_DIR / "tv_remote.key"
_STATE = _CERT_DIR / "tv_state.json"            # cached host, pairing flag

_DEFAULT_NAME = "Bravia 3"

# App name -> app link or Android package. The TV opens either.
_APPS: dict[str, str] = {
    "netflix":        "https://www.netflix.com/title",
    "youtube":        "https://www.youtube.com",
    "youtube music":  "com.google.android.youtube.tvmusic",
    "youtube kids":   "com.google.android.youtube.tvkids",
    "prime video":    "https://app.primevideo.com",
    "amazon prime":   "https://app.primevideo.com",
    "prime":          "https://app.primevideo.com",
    "disney+":        "https://www.disneyplus.com",
    "disney plus":    "https://www.disneyplus.com",
    "hotstar":        "in.startv.hotstar",
    "jiohotstar":     "in.startv.hotstar",
    "spotify":        "spotify://",
    "twitch":         "twitch://home",
    "plex":           "com.plexapp.android",
    "jiocinema":      "com.jio.media.stb.ondemand",
    "sonyliv":        "com.sonyliv",
    "sony liv":       "com.sonyliv",
    "zee5":           "com.graymatrix.did",
    "apple tv":       "com.apple.atve.androidtv.appletv",
    "hbo max":        "com.wbd.stream",
    "max":            "com.wbd.stream",
    "play store":     "com.android.vending",
    "google play":    "com.android.vending",
    "settings":       "com.android.tv.settings",
}

# Remote keys the model may press.
_KEYS = {
    "home": "KEYCODE_HOME", "back": "KEYCODE_BACK",
    "volume_up": "KEYCODE_VOLUME_UP", "volume_down": "KEYCODE_VOLUME_DOWN",
    "mute": "KEYCODE_VOLUME_MUTE", "play_pause": "KEYCODE_MEDIA_PLAY_PAUSE",
    "play": "KEYCODE_MEDIA_PLAY", "pause": "KEYCODE_MEDIA_PAUSE",
    "up": "KEYCODE_DPAD_UP", "down": "KEYCODE_DPAD_DOWN",
    "left": "KEYCODE_DPAD_LEFT", "right": "KEYCODE_DPAD_RIGHT",
    "ok": "KEYCODE_DPAD_CENTER", "select": "KEYCODE_DPAD_CENTER",
}


# ── settings / state ─────────────────────────────────────────────────────────
def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _cfg() -> dict:
    return _read_json(_CONFIG / "api_keys.json").get("plugin_config", {}).get("tv", {}) or {}


def _state() -> dict:
    return _read_json(_STATE)


def _save_state(**kv) -> None:
    s = _state()
    s.update(kv)
    _CERT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=2), encoding="utf-8")
    tmp.replace(_STATE)


def _tv_name() -> str:
    return (_cfg().get("google_home_name") or _DEFAULT_NAME).strip()


def _discover() -> str | None:
    """Find the TV by its Cast friendly name (SSDP), e.g. 'BRAVIA 3'."""
    import urllib.request
    want = _tv_name().lower()
    msg = (b"M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\n"
           b'MAN: "ssdp:discover"\r\nMX: 2\r\nST: ssdp:all\r\n\r\n')
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(0.5)
    s.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
    locs: dict[str, str] = {}
    try:
        for _ in range(2):
            s.sendto(msg, ("239.255.255.250", 1900))
        end = time.monotonic() + 3
        while time.monotonic() < end:
            try:
                data, addr = s.recvfrom(4096)
            except socket.timeout:
                continue
            m = re.search(rb"(?i)location:\s*(\S+:8008/\S+)", data)    # Cast description
            if m:
                locs.setdefault(addr[0], m.group(1).decode())
    finally:
        s.close()
    for ip, loc in locs.items():
        try:
            xml = urllib.request.urlopen(loc, timeout=3).read().decode(errors="ignore")
        except Exception:
            continue
        name = re.search(r"<friendlyName>([^<]*)", xml)
        if name and name.group(1).strip().lower() == want:
            return ip
    return None


def _host(refresh: bool = False) -> str:
    h = (_cfg().get("host") or "").strip()
    if h:
        return h
    if not refresh:
        h = _state().get("host", "")
        if h:
            return h
    h = _discover()
    if not h:
        raise RuntimeError(f"Could not find a TV named '{_tv_name()}' on the network. "
                           "Is it on the same Wi-Fi as this PC?")
    _save_state(host=h)
    return h


# ── Sony Simple IP Control (power) ───────────────────────────────────────────
def _sircc(host: str, kind: str, func: str, param: str = "#" * 16) -> str:
    """Send one 24-byte Simple IP Control message and return the answer's
    16-char parameter. kind: 'C' (control) or 'E' (enquiry)."""
    msg = f"*S{kind}{func}{param:<16.16}\n".encode()
    with socket.create_connection((host, 20060), timeout=4) as s:
        s.sendall(msg)
        buf = b""
        end = time.monotonic() + 4
        while time.monotonic() < end:
            chunk = s.recv(256)
            if not chunk:
                break
            buf += chunk
            # Notifications (*SN...) can arrive first; wait for the answer.
            for line in buf.split(b"\n"):
                t = line.decode(errors="ignore")
                if t.startswith(f"*SA{func}") and len(t) >= 23:
                    return t[7:23]
    raise RuntimeError("the TV did not answer over IP control")


def _ip_power_get(host: str) -> bool:
    return _sircc(host, "E", "POWR").endswith("1")


def _ip_power_set(host: str, on: bool) -> None:
    ans = _sircc(host, "C", "POWR", "0" * 15 + ("1" if on else "0"))
    if ans.startswith("F"):
        raise RuntimeError("the TV refused the power command")


# ── Google Home fallback ─────────────────────────────────────────────────────
def _google_home(command: str) -> str:
    server = _BASE / "mcp_servers" / "google_home" / "server.py"
    try:
        r = subprocess.run([sys.executable, str(server), command], cwd=str(_BASE),
                           capture_output=True, text=True, timeout=120,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception as e:
        return f"Google Home error: {e}"
    lines = [l for l in (r.stdout or "").splitlines() if l.strip()]
    return lines[-1] if lines else f"Google Home error: {(r.stderr or '').strip()[-300:]}"


# ── Google TV remote protocol (apps, keys) ───────────────────────────────────
_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()
_remote = None          # connected AndroidTVRemote
_pairing = None         # AndroidTVRemote waiting for a pairing code


def _run(coro, timeout: float = 25):
    """Run a coroutine on this module's own event loop thread, so the remote
    connection (and a pending pairing) survives between tool calls."""
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, daemon=True, name="tv-remote").start()
    return asyncio.run_coroutine_threadsafe(coro, _loop).result(timeout)


def _new_remote(host: str):
    from androidtvremote2 import AndroidTVRemote
    _CERT_DIR.mkdir(parents=True, exist_ok=True)
    return AndroidTVRemote("JARVIS", str(_CERT), str(_KEY), host)


async def _connect():
    global _remote
    if _remote is not None:
        return _remote
    from androidtvremote2 import InvalidAuth
    if not _state().get("paired"):
        raise PermissionError("not paired")
    r = _new_remote(_host())
    await r.async_generate_cert_if_missing()
    try:
        await asyncio.wait_for(r.async_connect(), 10)
    except InvalidAuth:
        _save_state(paired=False)
        raise PermissionError("not paired")
    r.keep_reconnecting()
    _remote = r
    return r


async def _start_pairing() -> None:
    global _pairing
    r = _new_remote(_host(refresh=True))
    await r.async_generate_cert_if_missing()
    await r.async_get_name_and_mac()
    await r.async_start_pairing()
    _pairing = r


async def _finish_pairing(code: str) -> None:
    global _pairing, _remote
    if _pairing is None:
        raise RuntimeError("no pairing in progress — start one first")
    await _pairing.async_finish_pairing(code)
    _pairing = None
    _save_state(paired=True)
    _remote = None
    await _connect()


def _drop_remote() -> None:
    global _remote
    r, _remote = _remote, None
    if r is not None:
        try:
            r.disconnect()
        except Exception:
            pass


def _with_remote(fn):
    """Run fn(remote) on the loop; reconnect once if the link went stale."""
    async def go():
        r = await _connect()
        return fn(r)
    try:
        return _run(go())
    except PermissionError:
        raise
    except Exception:
        _drop_remote()
        return _run(go())


_NOT_PAIRED = ("JARVIS is not paired with the TV yet, so it can't open apps. Call tv_control "
               "with action 'pair' — a code appears on the TV — then ask the user for the "
               "code and call tv_control again with action 'pair' and that code.")


# ── actions ──────────────────────────────────────────────────────────────────
def _power(on: bool) -> str:
    word = "on" if on else "off"
    err = ""
    try:
        host = _host()
        try:
            if _ip_power_get(host) == on:
                return f"The TV is already {word}."
        except OSError:
            host = _host(refresh=True)      # IP may have changed
        _ip_power_set(host, on)
        for _ in range(16):                 # confirm, up to ~8 s
            time.sleep(0.5)
            try:
                if _ip_power_get(host) == on:
                    return f"TV turned {word}."
            except Exception:
                pass
        return f"Sent the power-{word} command to the TV; it has not confirmed yet."
    except Exception as e:
        err = str(e)
    gh = _google_home(f"turn {word} {_tv_name()}")
    if gh.lower().startswith("google home error"):
        return f"Could not turn the TV {word}. IP control: {err}. {gh}"
    return f"TV turned {word} via Google Home. ({gh})"


def _is_on() -> bool | None:
    try:
        return _ip_power_get(_host())
    except Exception:
        return None


def _open_app(app: str) -> str:
    name = app.strip().lower()
    target = _APPS.get(name) or _APPS.get(name.replace(" app", "").strip())
    if not target:
        if re.fullmatch(r"[a-z][\w]*(\.[\w]+)+", name) or "://" in name:
            target = app.strip()             # a package name or link was given
        else:
            known = ", ".join(sorted({k for k in _APPS}))
            return (f"I don't know the TV app '{app}'. Known apps: {known}. "
                    "An Android package name also works.")
    if _is_on() is False:
        _power(True)
        time.sleep(4)                        # let the launcher come up
    try:
        _with_remote(lambda r: r.send_launch_app_command(target))
    except PermissionError:
        return _NOT_PAIRED
    except Exception as e:
        return f"Could not open {app} on the TV: {e}"
    return f"Opening {app} on the TV."


def _key(key: str) -> str:
    code = _KEYS.get(key.strip().lower().replace(" ", "_"))
    if not code:
        return f"Unknown key '{key}'. Keys: {', '.join(_KEYS)}."
    try:
        _with_remote(lambda r: r.send_key_command(code))
    except PermissionError:
        return _NOT_PAIRED
    except Exception as e:
        return f"Could not send {key} to the TV: {e}"
    return f"Pressed {key} on the TV."


def _pair(code: str) -> str:
    code = (code or "").strip().replace(" ", "").upper()
    try:
        if not code:
            if _is_on() is False:
                _power(True)
                time.sleep(4)
            _run(_start_pairing())
            return ("A pairing code is now showing on the TV. Ask the user to read it out, "
                    "then call tv_control with action 'pair' and that code.")
        _run(_finish_pairing(code))
        return "Paired with the TV. Apps can now be opened on it."
    except Exception as e:
        return f"TV pairing failed: {e}"


def tv_control(parameters: dict) -> str:
    p = parameters or {}
    action = str(p.get("action", "")).strip().lower()
    if action in ("on", "turn_on", "power_on"):
        return _power(True)
    if action in ("off", "turn_off", "power_off"):
        return _power(False)
    if action == "status":
        on = _is_on()
        return "The TV is unreachable." if on is None else f"The TV is {'on' if on else 'off'}."
    if action == "open_app":
        return _open_app(str(p.get("app", "")))
    if action == "key":
        return _key(str(p.get("key", "")))
    if action == "pair":
        return _pair(str(p.get("code", "")))
    return "Unknown action. Use on, off, status, open_app, key or pair."


TOOL = {
    "name": "tv_control",
    "description": (
        f"Controls the user's TV (Sony BRAVIA, called '{_DEFAULT_NAME}' in Google Home). "
        "Use for: turning the TV on or off ('turn on the TV', 'TV off'); opening an app ON THE "
        "TV ('open Netflix on the TV', 'put YouTube on the TV', 'play Netflix on Bravia'); "
        "pressing remote keys (home, back, volume, mute, play/pause, arrows, ok); and checking "
        "whether it is on. Prefer this over google_home_command for the TV. When the user "
        "asks to open an app on the TV, use this, NOT open_app (that opens apps on the PC). "
        "Opening an app turns the TV on first if needed. If the result says it is not paired, "
        "follow its pairing instructions."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {"type": "STRING",
                       "description": "on | off | status | open_app | key | pair"},
            "app":    {"type": "STRING",
                       "description": "For open_app: app name, e.g. netflix, youtube, prime video, "
                                      "disney+, hotstar, spotify (or an Android package name)."},
            "key":    {"type": "STRING",
                       "description": "For key: " + ", ".join(_KEYS)},
            "code":   {"type": "STRING",
                       "description": "For pair: the code shown on the TV (omit to start pairing)."},
        },
        "required": ["action"],
    },
    "handler": tv_control,
}


if __name__ == "__main__":
    # python actions/tv_control.py on|off|status|open_app netflix|key home|pair [CODE]
    a = sys.argv[1:] or ["status"]
    args = {"action": a[0]}
    if len(a) > 1:
        args[{"open_app": "app", "key": "key", "pair": "code"}.get(a[0], "app")] = " ".join(a[1:])
    print(tv_control(args))
