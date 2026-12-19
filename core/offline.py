"""
Offline mode — what JARVIS can still do when there is no internet.

Gemini Live is the brain and it lives in the cloud, so without a connection
there is no open conversation. Everything that runs on this machine keeps
working, though, and this module gives it a voice and ears:

  • Speech out: the Windows SAPI voices (David / Zira). Nothing to install.
  • Speech in:  the Windows built-in speech recognizer, driven from a small
    PowerShell helper with a fixed grammar of commands. A grammar is far more
    accurate offline than free dictation, and it cannot mishear a TV programme
    as an instruction it does not know.
  • Commands:   hand tracking, time, date, volume, brightness, open an app,
    system / battery status, lock the PC. Typed commands use the same table.

The helper process uses the default Windows microphone. It is started when the
connection drops and killed the moment Gemini is reachable again, so the two
never listen at once.
"""
from __future__ import annotations

import difflib
import os
import queue
import re
import socket
import subprocess
import threading
import time
from datetime import datetime
from typing import Callable

# ── Connectivity ─────────────────────────────────────────────────────────────
_PROBE_HOST = "generativelanguage.googleapis.com"


def internet_ok(timeout: float = 2.5) -> bool:
    """True if Gemini's host resolves and accepts a TCP connection."""
    try:
        with socket.create_connection((_PROBE_HOST, 443), timeout=timeout):
            return True
    except OSError:
        return False


# ── Speech out ───────────────────────────────────────────────────────────────
class LocalVoice:
    """Windows SAPI text-to-speech on its own COM thread."""

    def __init__(self, on_start: Callable[[], None], on_end: Callable[[], None]):
        self._q: queue.Queue[str | None] = queue.Queue()
        self._on_start, self._on_end = on_start, on_end
        self.speaking = False
        self.quiet_until = 0.0     # recognizer ignores results until this time
        threading.Thread(target=self._run, daemon=True, name="offline-tts").start()

    def say(self, text: str) -> None:
        if text:
            self._q.put(text)

    def _run(self) -> None:
        try:
            import pythoncom
            import win32com.client
            pythoncom.CoInitialize()
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            for v in voice.GetVoices():
                if "David" in v.GetDescription():     # the closer of the two to JARVIS
                    voice.Voice = v
                    break
        except Exception as e:
            print(f"[Offline] Voice unavailable: {e}")
            voice = None
        while True:
            text = self._q.get()
            if text is None:
                return
            if voice is None:
                continue
            self.speaking = True
            try:
                self._on_start()
            except Exception:
                pass
            try:
                voice.Speak(text)
            except Exception as e:
                print(f"[Offline] Speak failed: {e}")
            self.speaking = False
            self.quiet_until = time.monotonic() + 0.6   # let the room go quiet
            try:
                self._on_end()
            except Exception:
                pass


# ── Speech in ────────────────────────────────────────────────────────────────
# Recognizes one phrase at a time from a fixed list, optionally preceded by
# "jarvis", and prints "<confidence>|<text>" per result. It exits on its own if
# the Python process that started it goes away, so it can never keep the mic.
_RECOGNIZER_PS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$parent  = __PARENT__
$phrases = [IO.File]::ReadAllLines('__PHRASES__')
$culture = New-Object System.Globalization.CultureInfo 'en-US'
$r = New-Object System.Speech.Recognition.SpeechRecognitionEngine $culture
$gb = New-Object System.Speech.Recognition.GrammarBuilder
$gb.Culture = $culture
$gb.Append((New-Object System.Speech.Recognition.GrammarBuilder 'jarvis'), 0, 1)
$gb.Append((New-Object System.Speech.Recognition.Choices (,[string[]]$phrases)))
$r.LoadGrammar((New-Object System.Speech.Recognition.Grammar $gb))
$r.SetInputToDefaultAudioDevice()
[Console]::Out.WriteLine('READY'); [Console]::Out.Flush()
while ($true) {
    try { [void][Diagnostics.Process]::GetProcessById($parent) } catch { exit }
    $res = $r.Recognize([TimeSpan]::FromSeconds(4))
    if ($res) {
        [Console]::Out.WriteLine(('{0:0.00}|{1}' -f $res.Confidence, $res.Text))
        [Console]::Out.Flush()
    }
}
"""

MIN_CONFIDENCE = 0.6


class LocalListener:
    def __init__(self, phrases: list[str], on_phrase: Callable[[str, float], None],
                 log: Callable[[str], None]):
        self._phrases, self._on_phrase, self._log = phrases, on_phrase, log
        self._proc: subprocess.Popen | None = None
        self._tmp: str | None = None

    def start(self) -> None:
        import tempfile
        tmp = tempfile.mkdtemp(prefix="jarvis_offline_")
        phrases = os.path.join(tmp, "phrases.txt")
        with open(phrases, "w", encoding="utf-8") as f:
            f.write("\n".join(self._phrases))
        script = os.path.join(tmp, "listen.ps1")
        with open(script, "w", encoding="utf-8-sig") as f:
            f.write(_RECOGNIZER_PS.replace("__PARENT__", str(os.getpid()))
                                  .replace("__PHRASES__", phrases.replace("'", "''")))
        self._tmp = tmp
        self._proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        threading.Thread(target=self._read, args=(self._proc,), daemon=True,
                         name="offline-stt").start()

    def _read(self, proc: subprocess.Popen) -> None:
        for line in proc.stdout:
            line = line.strip()
            if line == "READY":
                print("[Offline] Listening for offline commands.")
                continue
            conf, _, text = line.partition("|")
            try:
                self._on_phrase(text, float(conf))
            except Exception as e:
                print(f"[Offline] Command failed: {e}")
        if proc is self._proc:      # died by itself, not stopped by us
            err = (proc.stderr.read() or "").strip()
            print(f"[Offline] Recognizer stopped ({proc.wait()}): {err[-400:]}")
            self._log("SYS: Offline voice commands unavailable — typed commands still work.")

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        if self._tmp:
            import shutil
            shutil.rmtree(self._tmp, ignore_errors=True)
            self._tmp = None


# ── Commands ─────────────────────────────────────────────────────────────────
_APPS = ["notepad", "calculator", "chrome", "google chrome", "edge", "file explorer",
         "settings", "task manager", "spotify", "vs code", "visual studio code",
         "word", "excel", "powerpoint", "paint", "camera", "discord", "whatsapp",
         "command prompt", "terminal", "steam", "obsidian"]


def _volume(fn_name: str) -> Callable[[], str]:
    def run() -> str:
        from actions import computer_settings as cs
        getattr(cs, fn_name)()
        return {"volume_up": "Volume up.", "volume_down": "Volume down.",
                "volume_mute": "Done."}[fn_name]
    return run


def _brightness(fn_name: str) -> Callable[[], str]:
    def run() -> str:
        from actions import computer_settings as cs
        getattr(cs, fn_name)()
        return "Brightness up." if fn_name.endswith("up") else "Brightness down."
    return run


def _time() -> str:
    return "It's " + datetime.now().strftime("%I:%M %p").lstrip("0") + "."


def _date() -> str:
    now = datetime.now()
    return f"Today is {now.strftime('%A')}, {now.strftime('%B')} {now.day}."


def _system() -> str:
    from actions.system_monitor import get_system_status
    s = get_system_status()
    return f"CPU at {s['cpu_percent']:.0f} percent, memory at {s['ram_percent']:.0f} percent."


def _battery() -> str:
    import psutil
    b = psutil.sensors_battery()
    if b is None:
        return "I can't read a battery on this machine."
    plug = "charging" if b.power_plugged else "on battery"
    return f"Battery is at {b.percent:.0f} percent, {plug}."


def _lock() -> str:
    import ctypes
    ctypes.windll.user32.LockWorkStation()
    return "Locking the computer."


def _open(app: str) -> str:
    from actions.open_app import open_app
    result = open_app({"app_name": app})
    return f"Opening {app}." if result.startswith("Opened") else result


class OfflineMode:
    """Owns the local voice, the listener and the command table.

    `ui` is the JarvisUI. All methods are safe to call from any thread."""

    def __init__(self, ui):
        self.ui = ui
        self.active = False
        self._lock = threading.Lock()
        self._voice: LocalVoice | None = None
        self._listener: LocalListener | None = None
        self._commands: dict[str, Callable[[], str]] = self._build_commands()

    # Phrase → action. Every key is also a phrase the recognizer listens for.
    def _build_commands(self) -> dict[str, Callable[[], str]]:
        def hands(on: bool) -> Callable[[], str]:
            def run() -> str:
                self.ui.set_hand_tracking(on)
                return "Hand tracking on." if on else "Hand tracking off."
            return run

        table: dict[str, Callable[[], str]] = {}
        groups = [
            (["start hand tracking", "turn on hand tracking", "enable hand tracking",
              "hand tracking on"], hands(True)),
            (["stop hand tracking", "turn off hand tracking", "disable hand tracking",
              "hand tracking off"], hands(False)),
            (["what time is it", "what's the time", "tell me the time"], _time),
            (["what's the date", "what day is it", "what's today's date"], _date),
            (["volume up", "turn the volume up", "increase volume"], _volume("volume_up")),
            (["volume down", "turn the volume down", "decrease volume"], _volume("volume_down")),
            (["mute", "unmute", "mute the volume"], _volume("volume_mute")),
            (["brightness up", "increase brightness"], _brightness("brightness_up")),
            (["brightness down", "decrease brightness"], _brightness("brightness_down")),
            (["system status", "how is the system"], _system),
            (["battery status", "how much battery", "battery level"], _battery),
            (["lock the computer", "lock my pc", "lock the pc"], _lock),
            (["are you online", "status report", "are you there"],
             lambda: "I'm here, but offline. I'll reconnect as soon as the internet is back."),
            (["what can you do", "help"], lambda: (
                "While offline I can control hand tracking, tell the time and date, "
                "change volume and brightness, open apps, report system and battery "
                "status, and lock the computer.")),
        ]
        for phrases, fn in groups:
            for p in phrases:
                table[p] = fn
        for app in _APPS:
            table[f"open {app}"] = (lambda a=app: _open(a))
        return table

    # ── Lifecycle ────────────────────────────────────────────────────────────
    def start(self, greeting: str | None = None) -> None:
        with self._lock:
            if self.active:
                return
            self.active = True
            if self._voice is None:
                self._voice = LocalVoice(
                    on_start=lambda: self.ui.set_state("SPEAKING"),
                    on_end=lambda: self.active and self.ui.set_state("LISTENING"))
            self._listener = LocalListener(list(self._commands), self._on_heard,
                                           self.ui.write_log)
            try:
                self._listener.start()
            except Exception as e:
                print(f"[Offline] Could not start recognizer: {e}")
        self.ui.set_state("LISTENING")
        if greeting:
            self.say(greeting)

    def stop(self) -> None:
        with self._lock:
            if not self.active:
                return
            self.active = False
            if self._listener:
                self._listener.stop()
                self._listener = None

    def say(self, text: str) -> None:
        self.ui.write_log(f"JARVIS: {text}")
        if self._voice:
            self._voice.say(text)

    # ── Input ────────────────────────────────────────────────────────────────
    def _on_heard(self, text: str, confidence: float) -> None:
        v = self._voice
        if not self.active or (v and (v.speaking or time.monotonic() < v.quiet_until)):
            return
        if confidence < MIN_CONFIDENCE:
            print(f"[Offline] Ignored low-confidence '{text}' ({confidence:.2f})")
            return
        self.ui.write_log(f"YOU: {text}")
        self._run(self._strip(text))

    def handle_text(self, text: str) -> None:
        """A typed command while offline."""
        phrase = self._strip(text)
        if phrase in self._commands:
            return self._run(phrase)
        m = re.match(r"(?:open|launch|start)\s+(.+)", phrase)
        if m:
            return self._reply(lambda: _open(m.group(1)))
        close = difflib.get_close_matches(phrase, self._commands, n=1, cutoff=0.75)
        if close:
            return self._run(close[0])
        self.say("I'm offline, so I can only do basic commands right now. "
                 "Say or type 'what can you do' for the list.")

    @staticmethod
    def _strip(text: str) -> str:
        t = re.sub(r"[^\w\s']", " ", text.lower())
        t = re.sub(r"^\s*(hey\s+)?jarvis\b", "", t)
        return re.sub(r"\s+", " ", t).strip()

    def _run(self, phrase: str) -> None:
        fn = self._commands.get(phrase)
        if fn:
            self._reply(fn)

    def _reply(self, fn: Callable[[], str]) -> None:
        def work():
            try:
                self.say(fn())
            except Exception as e:
                print(f"[Offline] {e}")
                self.say("Sorry, that didn't work.")
        threading.Thread(target=work, daemon=True, name="offline-cmd").start()
