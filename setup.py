"""One-command setup script for J.A.R.V.I.S.

Creates a virtual environment, installs dependencies, downloads Playwright's
Chromium browser, ensures required directories exist, and configures
config/api_keys.json without overwriting existing secrets.

Usage:
    python setup.py
    python setup.py --optional --non-interactive
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
VENV_DIR = BASE_DIR / ".venv"
REQ_FILE = BASE_DIR / "requirements.txt"
REQ_OPT_FILE = BASE_DIR / "requirements-optional.txt"
CONFIG_DIR = BASE_DIR / "config"
API_KEYS_FILE = CONFIG_DIR / "api_keys.json"

REQUIRED_DIRS = [
    BASE_DIR / "config",
    BASE_DIR / "config" / "certs",
    BASE_DIR / "logs",
    BASE_DIR / "memory",
    BASE_DIR / "memory" / "conversations",
    BASE_DIR / "memory" / "faces" / "models",
    BASE_DIR / "memory" / "faces" / "photos",
    BASE_DIR / "memory" / "hands" / "models",
    BASE_DIR / "plugins",
]


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _run(cmd: list[str], label: str) -> bool:
    print(f"\n[*] {label}...")
    try:
        result = subprocess.run(cmd, cwd=str(BASE_DIR))
        if result.returncode != 0:
            print(f"[!] {label} exited with code {result.returncode}.")
            return False
        return True
    except FileNotFoundError as exc:
        print(f"[!] Failed to run {cmd[0]}: {exc}")
        return False


def _ensure_dirs() -> None:
    for d in REQUIRED_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    print("[+] Required directories verified.")


def _ensure_venv(skip_venv: bool) -> Path:
    if skip_venv:
        print(f"[*] Skipping venv creation; using {sys.executable}")
        return Path(sys.executable)

    vpy = _venv_python()
    if not vpy.is_file():
        print(f"[*] Creating virtual environment at {VENV_DIR} ...")
        res = subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)])
        if res.returncode != 0 or not vpy.is_file():
            print("[!] Could not create virtual environment. Falling back to current Python.")
            return Path(sys.executable)
        print("[+] Virtual environment created.")
    else:
        print(f"[+] Existing virtual environment found at {VENV_DIR}")
    return vpy


def _configure_api_keys(non_interactive: bool) -> None:
    if API_KEYS_FILE.is_file():
        print(f"[+] Found existing {API_KEYS_FILE.relative_to(BASE_DIR)} (kept unchanged).")
        return

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key and not non_interactive:
        print("\n[*] Configuration: Gemini API key")
        print("    Get a free key at https://aistudio.google.com/apikey")
        try:
            api_key = input("    Enter GEMINI_API_KEY (press Enter to configure later): ").strip()
        except EOFError:
            api_key = ""

    default_cfg = {
        "gemini_api_key": api_key,
        "os_system": platform.system(),
        "plugin_config": {},
        "camera_index": 0,
        "push_to_talk_enabled": False,
    }
    API_KEYS_FILE.write_text(json.dumps(default_cfg, indent=4), encoding="utf-8")
    if api_key:
        print(f"[+] Wrote {API_KEYS_FILE.relative_to(BASE_DIR)} with your API key.")
    else:
        print(
            f"[!] Wrote {API_KEYS_FILE.relative_to(BASE_DIR)} with an empty gemini_api_key. "
            "Add it before launching J.A.R.V.I.S."
        )


def _prompt_yes_no(question: str, default: bool = False) -> bool:
    hint = "Y/n" if default else "y/N"
    try:
        ans = input(f"{question} [{hint}]: ").strip().lower()
    except EOFError:
        return default
    if not ans:
        return default
    return ans in ("y", "yes")


def main() -> int:
    parser = argparse.ArgumentParser(description="Set up J.A.R.V.I.S. in one command.")
    parser.add_argument(
        "--optional",
        action="store_true",
        help="Install optional dependencies (mediapipe hand tracking, vosk offline STT, kokoro TTS).",
    )
    parser.add_argument(
        "--skip-playwright",
        action="store_true",
        help="Skip downloading the Playwright Chromium browser (~150 MB).",
    )
    parser.add_argument(
        "--skip-venv",
        action="store_true",
        help="Install into the current Python interpreter instead of .venv.",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Do not prompt for input (use defaults / GEMINI_API_KEY env var).",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  J.A.R.V.I.S. Setup")
    print("=" * 60)
    print(f"OS:     {platform.system()} {platform.release()}")
    print(f"Python: {platform.python_version()}")

    if sys.version_info < (3, 10):
        print("[!] Python 3.10 or newer is required (3.13 recommended).")
        return 1
    if sys.version_info[:2] != (3, 13):
        print("[i] Note: Python 3.13 is recommended for this project.")

    _ensure_dirs()
    py = _ensure_venv(args.skip_venv)

    _run([str(py), "-m", "pip", "install", "--upgrade", "pip", "--disable-pip-version-check"], "Upgrading pip")

    if REQ_FILE.is_file():
        if not _run([str(py), "-m", "pip", "install", "-r", str(REQ_FILE)], "Installing core dependencies"):
            print("[!] Core dependency installation reported an error. Check output above.")
    else:
        print(f"[!] Missing {REQ_FILE.name}; skipped core package install.")

    install_opt = args.optional
    if not install_opt and not args.non_interactive and REQ_OPT_FILE.is_file():
        install_opt = _prompt_yes_no(
            "\nInstall optional features (MediaPipe hand tracking, Vosk STT, Kokoro TTS)?",
            default=False,
        )

    if install_opt and REQ_OPT_FILE.is_file():
        _run([str(py), "-m", "pip", "install", "-r", str(REQ_OPT_FILE)], "Installing optional dependencies")

    if not args.skip_playwright:
        _run([str(py), "-m", "playwright", "install", "chromium"], "Installing Playwright Chromium browser")

    _configure_api_keys(args.non_interactive)

    print("\n" + "=" * 60)
    print("  Setup complete!")
    print("=" * 60)
    run_cmd = r".venv\Scripts\python jarvis.py" if os.name == "nt" else ".venv/bin/python jarvis.py"
    if args.skip_venv:
        run_cmd = "python jarvis.py"
    print(f"Launch J.A.R.V.I.S.:  {run_cmd}")
    print("Optional Google Home:   python config/authorize_google_home.py")
    print("Optional TV pairing:    ask JARVIS to run tv_control(action='pair')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
