"""Built-in tools the assistant can invoke: shell commands, Claude Code, apps, URLs, time."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .config import ToolsConfig


@dataclass
class ToolResult:
    ok: bool
    output: str


@dataclass
class ToolContext:
    tools_cfg: ToolsConfig
    workspace: Path


ToolHandler = Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult]]
ToolPreview = Callable[[dict[str, Any]], str]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    preview: ToolPreview
    risk: str = "medium"  # low | medium | high

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass
class ProcessResult:
    exit_code: int | None
    output: str
    timed_out: bool
    truncated: bool


def truncate_output(text: str, max_chars: int) -> str:
    """Keep the head and tail of a long output so errors at either end survive."""

    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker_budget = 80
    head_len = int((max_chars - marker_budget) * 0.6)
    tail_len = max(0, max_chars - marker_budget - head_len)
    omitted = len(text) - head_len - tail_len
    marker = f"\n…[{omitted} characters omitted to save context]…\n"
    return text[:head_len] + marker + (text[-tail_len:] if tail_len else "")


def _kill_process_group(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def run_process(
    argv: list[str],
    *,
    cwd: Path,
    timeout: float,
    env: dict[str, str] | None = None,
    max_capture_bytes: int = 2_000_000,
) -> ProcessResult:
    """Run *argv* non-interactively with output captured to a temp file (bounded memory)."""

    with tempfile.TemporaryFile() as out:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=out,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
        timed_out = False
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            timed_out = True
            _kill_process_group(proc)
            try:
                await asyncio.wait_for(proc.wait(), timeout=5.0)
            except asyncio.TimeoutError:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()

        out.seek(0, os.SEEK_END)
        size = out.tell()
        truncated = size > max_capture_bytes
        if not truncated:
            out.seek(0)
            data = out.read(max_capture_bytes)
        else:
            head_len = max_capture_bytes // 2
            tail_len = max_capture_bytes - head_len
            out.seek(0)
            head = out.read(head_len)
            out.seek(size - tail_len)
            tail = out.read(tail_len)
            omitted = size - max_capture_bytes
            data = head + f"\n…[{omitted} bytes omitted]…\n".encode() + tail
    return ProcessResult(
        exit_code=proc.returncode,
        output=data.decode("utf-8", "replace"),
        timed_out=timed_out,
        truncated=truncated,
    )


def _child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["SUDOU"] = "1"
    # Allow child Claude Code sessions to start even when Sudou itself was
    # launched from inside a Claude Code terminal.
    env.pop("CLAUDECODE", None)
    env.pop("CLAUDE_CODE_ENTRYPOINT", None)
    if extra:
        env.update(extra)
    return env


def _resolve_cwd(ctx: ToolContext, raw: Any) -> Path:
    if raw in (None, ""):
        candidate = ctx.workspace
    else:
        text = str(raw).strip()
        if "\x00" in text:
            raise ValueError("Invalid working directory.")
        candidate = Path(text).expanduser()
        if not candidate.is_absolute():
            candidate = ctx.workspace / candidate
    candidate = candidate.resolve()
    if not candidate.exists():
        raise ValueError(f"Working directory does not exist: {candidate}")
    if not candidate.is_dir():
        raise ValueError(f"Working directory is not a directory: {candidate}")
    return candidate


def _clamp_timeout(raw: Any, default: float, maximum: float) -> float:
    try:
        value = float(raw) if raw not in (None, "") else float(default)
    except (TypeError, ValueError):
        value = float(default)
    return max(1.0, min(value, maximum))


# --------------------------------------------------------------------- handlers


async def _run_command(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        return ToolResult(False, "Error: 'command' must be a non-empty string.")
    command = command.strip()
    try:
        cwd = _resolve_cwd(ctx, args.get("cwd"))
    except ValueError as exc:
        return ToolResult(False, f"Error: {exc}")
    timeout = _clamp_timeout(args.get("timeout"), ctx.tools_cfg.command_timeout, 600.0)

    result = await run_process(["/bin/bash", "-lc", command], cwd=cwd, timeout=timeout, env=_child_env())
    output = result.output.strip("\n")
    lines: list[str] = []
    if result.timed_out:
        lines.append(f"[timed out after {timeout:.0f}s; process killed]")
    lines.append(f"exit_code: {result.exit_code}")
    lines.append(output if output.strip() else "(no output)")
    text = truncate_output("\n".join(lines), ctx.tools_cfg.max_output_chars)
    return ToolResult(ok=result.exit_code == 0 and not result.timed_out, output=text)


def _parse_claude_json(raw: str) -> dict[str, Any] | None:
    if not raw.strip():
        return None
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(raw[start : end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            return None
    return None


async def _claude_code(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    task = args.get("task")
    if not isinstance(task, str) or not task.strip():
        return ToolResult(False, "Error: 'task' must be a non-empty description of the coding task.")
    task = task.strip()
    try:
        cwd = _resolve_cwd(ctx, args.get("cwd"))
    except ValueError as exc:
        return ToolResult(False, f"Error: {exc}")
    timeout = _clamp_timeout(args.get("timeout"), ctx.tools_cfg.claude_timeout, 3600.0)

    claude_cmd = ctx.tools_cfg.claude_command or "claude"
    executable = shutil.which(claude_cmd)
    if executable is None:
        return ToolResult(
            False,
            f"Error: Claude Code CLI {claude_cmd!r} was not found on PATH. Install it or set tools.claude_command.",
        )

    argv = [executable, "-p", task, "--output-format", "json", *ctx.tools_cfg.claude_extra_args]
    result = await run_process(argv, cwd=cwd, timeout=timeout, env=_child_env(), max_capture_bytes=4_000_000)
    raw = result.output.strip()

    payload = _parse_claude_json(raw)
    if payload is not None and "result" in payload:
        message = str(payload.get("result") or "").strip() or "(no result text)"
        is_error = bool(payload.get("is_error"))
        extras: list[str] = []
        if payload.get("num_turns") is not None:
            extras.append(f"{payload['num_turns']} turns")
        cost = payload.get("total_cost_usd")
        if isinstance(cost, (int, float)) and cost > 0:
            extras.append(f"${cost:.4f}")
        header = "Claude Code reported an error" if is_error else "Claude Code finished"
        if extras:
            header += f" ({', '.join(extras)})"
        text = f"{header}:\n{message}"
        ok = (not is_error) and result.exit_code == 0 and not result.timed_out
    else:
        text = raw if raw else "(no output)"
        ok = result.exit_code == 0 and not result.timed_out

    trailers: list[str] = []
    if result.timed_out:
        trailers.append(f"[timed out after {timeout:.0f}s; process killed]")
    if result.exit_code not in (0, None) and not ok:
        trailers.append(f"[exit code {result.exit_code}]")
    if result.truncated:
        trailers.append("[output was very large and has been truncated]")
    if trailers:
        text += "\n" + "\n".join(trailers)
    return ToolResult(ok=ok, output=truncate_output(text, ctx.tools_cfg.max_output_chars))


async def _open_app(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    app = args.get("app")
    if not isinstance(app, str) or not app.strip():
        return ToolResult(False, "Error: 'app' must be a non-empty application name or desktop ID.")
    app = app.strip()
    if app.startswith("-") or "\x00" in app or any(ch in app for ch in ";&|`$()"):
        return ToolResult(False, f"Error: invalid application name {app!r}.")

    try:
        cwd = _resolve_cwd(ctx, args.get("cwd"))
    except ValueError:
        cwd = ctx.workspace

    # Try a desktop entry first when the name is a .desktop ID or no executable
    # with that name exists.
    gtk_launch = shutil.which("gtk-launch")
    looks_like_executable = bool(shutil.which(app)) or (os.path.isabs(app) and os.access(app, os.X_OK))
    if gtk_launch and (app.endswith(".desktop") or not looks_like_executable):
        desktop_id = app if app.endswith(".desktop") else f"{app}.desktop"
        try:
            proc = await asyncio.create_subprocess_exec(
                gtk_launch,
                desktop_id,
                cwd=str(cwd),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            if proc.returncode == 0:
                return ToolResult(True, f"Launched {app}.")
            gtk_error = stderr.decode("utf-8", "replace").strip()
        except (asyncio.TimeoutError, OSError) as exc:
            gtk_error = str(exc)
    else:
        gtk_error = ""

    if looks_like_executable:
        try:
            proc = subprocess.Popen(
                [app],
                cwd=str(cwd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                env=_child_env(),
            )
        except OSError as exc:
            return ToolResult(False, f"Error: failed to launch {app}: {exc}")
        await asyncio.sleep(0.25)
        code = proc.poll()
        if code not in (None, 0):
            return ToolResult(False, f"Error: {app} exited immediately with code {code}.")
        return ToolResult(True, f"Launched {app}.")

    detail = f" ({gtk_error})" if gtk_error else ""
    return ToolResult(
        False,
        f"Error: application {app!r} was not found as an executable or desktop entry{detail}.",
    )


async def _open_url(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    from urllib.parse import urlparse

    url = args.get("url")
    if not isinstance(url, str) or not url.strip():
        return ToolResult(False, "Error: 'url' must be a non-empty http(s) URL.")
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ToolResult(False, "Error: only http:// and https:// URLs can be opened.")
    opener = shutil.which("xdg-open")
    if opener is None:
        return ToolResult(False, "Error: xdg-open is not installed.")
    try:
        subprocess.Popen(
            [opener, url],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env=_child_env(),
        )
    except OSError as exc:
        return ToolResult(False, f"Error: failed to open URL: {exc}")
    return ToolResult(True, f"Opened {url} in the default browser.")


async def _get_time(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    tz_name = args.get("timezone")
    if tz_name:
        try:
            tz = ZoneInfo(str(tz_name).strip())
        except (ZoneInfoNotFoundError, ValueError):
            return ToolResult(False, f"Error: unknown timezone {tz_name!r}. Use an IANA name such as 'Asia/Tokyo'.")
        now = datetime.now(tz)
    else:
        now = datetime.now().astimezone()
    return ToolResult(
        True,
        f"{now.isoformat(timespec='seconds')} ({now.strftime('%A, %d %B %Y, %H:%M %Z')})",
    )


# -------------------------------------------------------------------- previews


def _preview_run_command(args: dict[str, Any]) -> str:
    command = str(args.get("command") or "").strip() or "(missing command)"
    cwd = args.get("cwd")
    text = f"$ {command}" + (f"   (in {cwd})" if cwd else "")
    return text if len(text) <= 500 else text[:499] + "…"


def _preview_claude(args: dict[str, Any]) -> str:
    task = str(args.get("task") or "").strip() or "(missing task)"
    cwd = args.get("cwd")
    text = f"Claude Code task: {task}" + (f"   (in {cwd})" if cwd else "")
    return text if len(text) <= 500 else text[:499] + "…"


def _preview_open_app(args: dict[str, Any]) -> str:
    return f"Open application: {args.get('app', '?')}"


def _preview_open_url(args: dict[str, Any]) -> str:
    return f"Open URL: {args.get('url', '?')}"


def _preview_get_time(args: dict[str, Any]) -> str:
    return f"Get current time ({args.get('timezone') or 'local'})"


# -------------------------------------------------------------------- registry


_TOOLS: dict[str, Tool] = {
    "run_command": Tool(
        name="run_command",
        description=(
            "Run a non-interactive shell command on the user's Linux computer with bash and return its combined "
            "output and exit code. Use for quick system queries, git commands, file inspection, package tools, "
            "opening CLI tools, or invoking programs such as 'claude -p ...'. The command runs in the workspace "
            "directory unless cwd is given (relative cwd is resolved inside the workspace). Output may be truncated. "
            "Do not use for long-running interactive or full-screen programs."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash command line to execute."},
                "cwd": {
                    "type": "string",
                    "description": "Optional working directory; relative paths are resolved under the workspace.",
                },
                "timeout": {
                    "type": "number",
                    "description": "Optional timeout in seconds (default 60, max 600).",
                },
            },
            "required": ["command"],
        },
        handler=_run_command,
        preview=_preview_run_command,
        risk="medium",
    ),
    "claude_code": Tool(
        name="claude_code",
        description=(
            "Delegate a software-engineering task to the Claude Code CLI running headlessly ('claude -p') in the "
            "workspace. Use this for coding, editing files, fixing bugs, running tests, or repository work. Give a "
            "self-contained, specific task description (what to change, where, and how to verify). Claude Code can "
            "read and write files and run commands in the working directory."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Complete, self-contained instructions for Claude Code.",
                },
                "cwd": {
                    "type": "string",
                    "description": "Optional project directory; relative paths are resolved under the workspace.",
                },
                "timeout": {
                    "type": "number",
                    "description": "Optional timeout in seconds (default 900, max 3600).",
                },
            },
            "required": ["task"],
        },
        handler=_claude_code,
        preview=_preview_claude,
        risk="high",
    ),
    "open_app": Tool(
        name="open_app",
        description=(
            "Launch a desktop application on the user's Linux desktop by executable name (for example 'firefox', "
            "'code', 'spotify', 'kitty') or by desktop entry ID (for example 'org.gnome.Nautilus.desktop')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "app": {"type": "string", "description": "Executable name or desktop ID of the app to launch."},
            },
            "required": ["app"],
        },
        handler=_open_app,
        preview=_preview_open_app,
        risk="medium",
    ),
    "open_url": Tool(
        name="open_url",
        description="Open an http:// or https:// URL in the user's default web browser.",
        parameters={
            "type": "object",
            "properties": {"url": {"type": "string", "description": "The http(s) URL to open."}},
            "required": ["url"],
        },
        handler=_open_url,
        preview=_preview_open_url,
        risk="low",
    ),
    "get_time": Tool(
        name="get_time",
        description="Get the current local date and time, optionally in a specific IANA timezone (e.g. 'Asia/Tokyo').",
        parameters={
            "type": "object",
            "properties": {
                "timezone": {"type": "string", "description": "Optional IANA timezone name."},
            },
            "required": [],
        },
        handler=_get_time,
        preview=_preview_get_time,
        risk="low",
    ),
}


def get_tool(name: str) -> Tool | None:
    return _TOOLS.get(name)


def all_tools() -> list[Tool]:
    return list(_TOOLS.values())


def tool_schemas(enabled: bool = True) -> list[dict[str, Any]]:
    if not enabled:
        return []
    return [tool.schema() for tool in _TOOLS.values()]


def preview_call(tool: Tool, args: dict[str, Any]) -> str:
    try:
        return tool.preview(args)
    except Exception:
        return f"{tool.name}({json.dumps(args, ensure_ascii=False)[:300]})"


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
