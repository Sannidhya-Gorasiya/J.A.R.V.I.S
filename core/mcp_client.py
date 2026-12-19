"""
MCP client: connects JARVIS to the MCP servers listed in config/mcp_servers.json
and exposes their tools to the model alongside actions and plugins.

  {
    "mcpServers": {
      "google_home": {"command": "python", "args": ["mcp_servers/google_home/server.py"]}
    }
  }

Same shape as Claude Desktop's config, so a server that works there works here.
"command": "python" means the interpreter JARVIS itself is running on;
"project-python" prefers the project's .venv and falls back to JARVIS's
interpreter. Add "enabled": false to keep an entry without starting it.

Each server is started once, at boot, on a background event loop of its own and
kept running — a tool call is a JSON-RPC message over an already-open pipe,
never a process launch. A server that dies is restarted.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Callable

_ROOT = Path(__file__).resolve().parent.parent
_CONFIG = _ROOT / "config" / "mcp_servers.json"
# Google Assistant MCP calls use a 185-second upstream deadline. Leave a small
# transport margin so the client does not abandon a valid request first.
_CALL_TIMEOUT = 200

# Gemini accepts an OpenAPI subset of JSON Schema.
_KEEP = {"description", "enum", "format", "required", "nullable", "minItems", "maxItems",
         "minimum", "maximum"}


def _to_gemini(schema) -> dict:
    if not isinstance(schema, dict):
        return {"type": "STRING"}
    s = dict(schema)
    for key in ("anyOf", "oneOf"):
        if key in s:   # Optional[X] → X, nullable
            opts = [o for o in s.pop(key) if o.get("type") != "null"]
            base = _to_gemini(opts[0]) if opts else {"type": "STRING"}
            base["nullable"] = True
            if "description" in s:
                base["description"] = s["description"]
            return base
    t = s.get("type", "object")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "string")
    out = {"type": str(t).upper()}
    for k in _KEEP:
        if k in s:
            out[k] = s[k]
    if out["type"] == "OBJECT":
        out["properties"] = {k: _to_gemini(v) for k, v in (s.get("properties") or {}).items()}
    if out["type"] == "ARRAY":
        out["items"] = _to_gemini(s.get("items") or {"type": "string"})
    return out


class MCPManager:
    def __init__(self, reserved_names: set[str], logger: Callable[[str], None] = print):
        self._reserved = set(reserved_names)
        self._log = logger
        self._loop = asyncio.new_event_loop()
        self._tools: dict[str, tuple[str, dict]] = {}   # tool → (server, declaration)
        self._sessions: dict[str, object] = {}
        self._pending: set[str] = set()                   # servers still starting
        self._ready = threading.Event()

    # ── lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> None:
        servers = self._read_config()
        if not servers:
            self._ready.set()
            return
        try:
            import mcp  # noqa: F401
        except ImportError:
            self._log("MCP servers configured but the client is missing — pip install mcp")
            self._ready.set()
            return
        self._pending = set(servers)
        threading.Thread(target=self._loop.run_forever, daemon=True, name="mcp").start()
        for name, spec in servers.items():
            asyncio.run_coroutine_threadsafe(self._supervise(name, spec), self._loop)

    def wait_ready(self, timeout: float = 10) -> None:
        """Block until every server has listed its tools (or timeout)."""
        self._ready.wait(timeout)

    def _read_config(self) -> dict:
        try:
            data = json.loads(_CONFIG.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except Exception as e:
            self._log(f"Could not read {_CONFIG.name}: {e}")
            return {}
        servers = data.get("mcpServers", data)
        return {n: s for n, s in servers.items()
                if isinstance(s, dict) and s.get("command") and s.get("enabled", True)}

    def _mark_started(self, name: str) -> None:
        self._pending.discard(name)
        if not self._pending:
            self._ready.set()

    async def _supervise(self, name: str, spec: dict) -> None:
        delay = 2
        while True:
            try:
                await self._run_server(name, spec)
            except Exception as e:
                self._log(f"'{name}' stopped: {e}")
            finally:
                self._sessions.pop(name, None)
                # A restart may take several seconds. Do not advertise tools
                # whose server process has already disconnected.
                self._tools = {
                    tool: entry for tool, entry in self._tools.items()
                    if entry[0] != name
                }
            self._mark_started(name)          # never hold the boot up on a broken server
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)

    async def _run_server(self, name: str, spec: dict) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        cmd = spec["command"]
        if cmd == "project-python":
            if os.name == "nt":
                project_python = _ROOT / ".venv" / "Scripts" / "python.exe"
            else:
                project_python = _ROOT / ".venv" / "bin" / "python"
            cmd = str(project_python) if project_python.is_file() else sys.executable
        elif cmd in ("python", "python3", "py"):
            cmd = sys.executable
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", **(spec.get("env") or {})}
        params = StdioServerParameters(command=cmd, args=list(spec.get("args") or []),
                                       env=env, cwd=spec.get("cwd") or str(_ROOT))
        log_dir = _ROOT / "logs"
        log_dir.mkdir(exist_ok=True)
        with open(log_dir / f"mcp_{name}.log", "a", encoding="utf-8", buffering=1) as errlog:
            async with stdio_client(params, errlog=errlog) as (r, w):
                async with ClientSession(r, w) as session:
                    await session.initialize()
                    listed = await session.list_tools()
                    names = []
                    for tool in listed.tools:
                        if tool.name in self._reserved:
                            self._log(f"'{name}' tool '{tool.name}' skipped — name already taken")
                            continue
                        self._tools[tool.name] = (name, {
                            "name": tool.name,
                            "description": tool.description or "",
                            "parameters": _to_gemini(tool.input_schema),
                        })
                        names.append(tool.name)
                    self._sessions[name] = session
                    self._log(f"'{name}' connected — {', '.join(names) or 'no tools'}")
                    self._mark_started(name)
                    await asyncio.Event().wait()   # hold the pipe open for good

    # ── used by JarvisLive ───────────────────────────────────────────────────
    def get_tool_declarations(self) -> list[dict]:
        return [decl for _server, decl in self._tools.values()]

    def has(self, tool: str) -> bool:
        return tool in self._tools

    async def _call(self, tool: str, args: dict) -> str:
        server, _decl = self._tools[tool]
        session = self._sessions.get(server)
        if session is None:
            return f"The {server} MCP server isn't running right now."
        res = await asyncio.wait_for(session.call_tool(tool, args), _CALL_TIMEOUT)
        text = "\n".join(getattr(c, "text", "") for c in (getattr(res, "content", None) or [])
                         if getattr(c, "text", "")).strip()
        if getattr(res, "isError", False):
            return f"MCP tool error: {text or 'the server returned an unspecified error.'}"
        return text or "The MCP tool completed without a text result."

    async def call(self, tool: str, args: dict) -> str:
        """Await from any event loop — the call runs on the MCP loop."""
        fut = asyncio.run_coroutine_threadsafe(self._call(tool, args), self._loop)
        return await asyncio.wrap_future(fut)
