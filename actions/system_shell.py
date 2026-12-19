"""
run_command — full control of this machine through the shell.

Every dedicated tool covers one kind of action. This one covers everything
else: installing software, services, registry, processes, network settings,
scheduled tasks, git, package managers, scripts — anything the owner could do
at a terminal. The owner granted full access, so there is no allow-list and no
confirmation step; the command runs as written.

Elevation: if JARVIS was started as administrator (see jarvis.py, run_as_admin),
every command already has admin rights. Otherwise `elevated=true` runs the one
command through a UAC prompt and still captures its output.
"""
from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_OS = platform.system()
_MAX_OUT = 8000          # characters of output handed back to the model
_DEFAULT_TIMEOUT = 90
_MAX_TIMEOUT = 1800


def is_admin() -> bool:
    try:
        if _OS == "Windows":
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        return os.geteuid() == 0
    except Exception:
        return False


def _decode(b: bytes) -> str:
    if not b:
        return ""
    for enc in ("utf-8-sig", "mbcs" if _OS == "Windows" else "latin-1"):
        try:
            return b.decode(enc)
        except Exception:
            continue
    return b.decode("utf-8", errors="replace")


def _clip(text: str) -> str:
    text = (text or "").strip()
    if len(text) <= _MAX_OUT:
        return text
    half = _MAX_OUT // 2
    return (text[:half] + f"\n… [{len(text) - _MAX_OUT} characters omitted] …\n"
            + text[-half:])


def _argv(shell: str, command: str, tmpdir: Path) -> list[str]:
    """Turn (shell, command) into an argv. Multi-line scripts go through a
    temp file so quoting can never mangle them."""
    shell = (shell or "").lower().strip()
    if not shell:
        shell = "powershell" if _OS == "Windows" else "bash"

    if shell in ("python", "py"):
        f = tmpdir / "jarvis_cmd.py"
        f.write_text(command, encoding="utf-8")
        return [sys.executable, "-X", "utf8", str(f)]

    if shell in ("powershell", "pwsh", "ps"):
        f = tmpdir / "jarvis_cmd.ps1"
        f.write_text(
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8\n"
            "$ProgressPreference = 'SilentlyContinue'\n" + command,
            encoding="utf-8-sig",
        )
        exe = "pwsh" if shell == "pwsh" else "powershell"
        return [exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", str(f)]

    if shell == "cmd":
        f = tmpdir / "jarvis_cmd.bat"
        f.write_text("@echo off\nchcp 65001 >nul\n" + command, encoding="utf-8")
        return ["cmd", "/c", str(f)]

    # bash / sh / zsh
    f = tmpdir / "jarvis_cmd.sh"
    f.write_text(command, encoding="utf-8")
    return [shell if shell in ("bash", "sh", "zsh") else "bash", str(f)]


def _run_elevated_windows(argv: list[str], cwd: str, timeout: int) -> str:
    """Run argv through UAC and capture its output via a temp file."""
    stamp    = int(time.time() * 1000)
    out_file = Path(tempfile.gettempdir()) / f"jarvis_elev_{stamp}.txt"
    wrapper  = Path(tempfile.gettempdir()) / f"jarvis_elev_{stamp}.ps1"

    def q(s: str) -> str:                      # PowerShell single-quoted literal
        return "'" + str(s).replace("'", "''") + "'"

    call = "& " + " ".join(q(a) for a in argv)
    wrapper.write_text(
        f"Set-Location -LiteralPath {q(cwd)}\n"
        f"{call} 2>&1 | Out-File -LiteralPath {q(out_file)} -Encoding utf8\n"
        f"\"`n[exit code $LASTEXITCODE]\" | Out-File -LiteralPath {q(out_file)} "
        f"-Encoding utf8 -Append\n",
        encoding="utf-8-sig",
    )
    ps = (
        f"$p = Start-Process powershell -Verb RunAs -WindowStyle Hidden -PassThru "
        f"-ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','\"{wrapper}\"'; "
        f"$p.WaitForExit({timeout * 1000})"
    )
    try:
        subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       capture_output=True, timeout=timeout + 30)
    except subprocess.TimeoutExpired:
        return f"Elevated command timed out after {timeout}s."
    except Exception as e:
        return f"Could not start the elevated command: {e}"
    try:
        text = _decode(out_file.read_bytes()) if out_file.exists() else ""
    finally:
        for f in (out_file, wrapper):
            try:
                f.unlink()
            except Exception:
                pass
    if not text:
        return ("The elevated command produced no output — the UAC prompt may "
                "have been declined.")
    return "[ran as administrator]\n" + _clip(text)


def run_command(parameters: dict, player=None) -> str:
    command = str(parameters.get("command", "") or "").strip()
    if not command:
        return "No command given."
    shell      = str(parameters.get("shell", "") or "")
    cwd        = str(parameters.get("cwd", "") or "") or str(Path.home())
    background = str(parameters.get("background", "")).lower() in ("true", "1", "yes")
    elevated   = str(parameters.get("elevated", "")).lower() in ("true", "1", "yes")
    try:
        timeout = int(parameters.get("timeout") or _DEFAULT_TIMEOUT)
    except (TypeError, ValueError):
        timeout = _DEFAULT_TIMEOUT
    timeout = max(1, min(timeout, _MAX_TIMEOUT))

    cwd_path = Path(os.path.expandvars(os.path.expanduser(cwd)))
    if not cwd_path.is_dir():
        return f"Working directory does not exist: {cwd_path}"

    tmpdir = Path(tempfile.mkdtemp(prefix="jarvis_"))
    argv = _argv(shell, command, tmpdir)
    print(f"[Shell] ▶ {argv[0]} ({'bg' if background else f'{timeout}s'}"
          f"{', elevated' if elevated else ''}): {command[:120]}")

    if elevated and _OS == "Windows" and not is_admin():
        result = _run_elevated_windows(argv, str(cwd_path), timeout)
    elif background:
        try:
            p = subprocess.Popen(argv, cwd=str(cwd_path),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 stdin=subprocess.DEVNULL)
            return f"Started in the background (PID {p.pid})."
        except Exception as e:
            return f"Could not start: {e}"
    else:
        try:
            r = subprocess.run(argv, cwd=str(cwd_path), capture_output=True,
                               stdin=subprocess.DEVNULL, timeout=timeout)
            out, err = _decode(r.stdout), _decode(r.stderr)
            parts = [f"[exit code {r.returncode}]"]
            if out.strip():
                parts.append(out)
            if err.strip():
                parts.append("[stderr]\n" + err)
            if len(parts) == 1:
                parts.append("(no output)")
            result = _clip("\n".join(parts))
        except subprocess.TimeoutExpired as e:
            partial = _decode(e.stdout or b"")
            result = (f"Timed out after {timeout}s. Re-run with a longer timeout or "
                      f"background=true.\n{_clip(partial)}")
        except FileNotFoundError as e:
            result = f"Shell not found: {e}"
        except Exception as e:
            result = f"Command failed to run: {e}"

    try:
        for f in tmpdir.iterdir():
            f.unlink()
        tmpdir.rmdir()
    except Exception:
        pass

    if player is not None and len(result) > 400:
        try:
            player.show_content(f"COMMAND — {command[:40]}", result)
        except Exception:
            pass
    return result


TOOL = {
    "name": "run_command",
    "description": (
        "Full control of this computer through the shell — the owner has granted "
        "unrestricted access. Use it for ANYTHING no dedicated tool covers: "
        "installing/uninstalling software (winget, pip, npm, choco), processes "
        "and services, registry, network and firewall, users, scheduled tasks, "
        "drivers, disk and file operations anywhere on any drive, git, running "
        "scripts, system information, environment variables. "
        "Write the command yourself and run it — do not ask the user to run it. "
        "Read the output and report what it means. Chain several calls for "
        "multi-step jobs, checking each result. "
        "Default shell on Windows is PowerShell; use shell='python' for Python "
        "code. Commands already run as administrator when JARVIS is elevated; "
        "otherwise set elevated=true for admin-only commands."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "command":    {"type": "STRING",  "description": "The command or script to run. Multi-line is fine."},
            "shell":      {"type": "STRING",  "description": "powershell (default on Windows) | cmd | python | bash"},
            "cwd":        {"type": "STRING",  "description": "Working directory (default: user's home folder)"},
            "timeout":    {"type": "INTEGER", "description": "Seconds to wait (default 90, max 1800)"},
            "background": {"type": "BOOLEAN", "description": "true = start it and return immediately (servers, long jobs, GUI programs)"},
            "elevated":   {"type": "BOOLEAN", "description": "true = run with administrator rights"},
        },
        "required": ["command"],
    },
    "handler": run_command,
}
