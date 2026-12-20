import asyncio
import json
import os
import time
from pathlib import Path

from sudou.config import ToolsConfig
from sudou.tools import ToolContext, get_tool, preview_call, tool_schemas, truncate_output


def run(coro):
    return asyncio.run(coro)


def make_ctx(tmp_path, **overrides):
    kwargs = {"workspace": str(tmp_path), "command_timeout": 5.0, "claude_extra_args": []}
    kwargs.update(overrides)
    cfg = ToolsConfig(**kwargs)
    return ToolContext(tools_cfg=cfg, workspace=Path(tmp_path).resolve())


def test_tool_schemas():
    schemas = tool_schemas()
    names = {s["function"]["name"] for s in schemas}
    assert names == {"run_command", "claude_code", "open_app", "open_url", "get_time"}
    for schema in schemas:
        assert schema["type"] == "function"
        assert schema["function"]["description"]
        assert schema["function"]["parameters"]["type"] == "object"
    assert tool_schemas(enabled=False) == []


def test_truncate_output_keeps_head_and_tail():
    text = "H" * 5000 + "TAIL" + "T" * 500
    out = truncate_output(text, 600)
    assert len(out) <= 600
    assert "characters omitted" in out
    assert out.startswith("HHHH")
    assert out.endswith("TTTT")
    assert truncate_output("short", 600) == "short"


def test_run_command_success_and_cwd(tmp_path):
    (tmp_path / "sub").mkdir()
    ctx = make_ctx(tmp_path)
    tool = get_tool("run_command")
    result = run(tool.handler({"command": "echo hello && pwd"}, ctx))
    assert result.ok is True
    assert "exit_code: 0" in result.output
    assert "hello" in result.output
    assert str(tmp_path.resolve()) in result.output

    result2 = run(tool.handler({"command": "pwd", "cwd": "sub"}, ctx))
    assert result2.ok is True
    assert str((tmp_path / "sub").resolve()) in result2.output


def test_run_command_nonzero_exit_and_stderr(tmp_path):
    ctx = make_ctx(tmp_path)
    tool = get_tool("run_command")
    result = run(tool.handler({"command": "echo oops >&2; exit 3"}, ctx))
    assert result.ok is False
    assert "exit_code: 3" in result.output
    assert "oops" in result.output


def test_run_command_timeout_kills_process(tmp_path):
    ctx = make_ctx(tmp_path)
    tool = get_tool("run_command")
    started = time.monotonic()
    result = run(tool.handler({"command": "sleep 10", "timeout": 1}, ctx))
    elapsed = time.monotonic() - started
    assert elapsed < 5.0
    assert result.ok is False
    assert "timed out" in result.output
    assert "exit_code: -9" in result.output or "exit_code: -15" in result.output


def test_run_command_validation_errors(tmp_path):
    ctx = make_ctx(tmp_path)
    tool = get_tool("run_command")
    assert run(tool.handler({}, ctx)).ok is False
    assert run(tool.handler({"command": "   "}, ctx)).ok is False
    missing = run(tool.handler({"command": "pwd", "cwd": "does-not-exist"}, ctx))
    assert missing.ok is False
    assert "does not exist" in missing.output


def test_run_command_truncates_long_output(tmp_path):
    ctx = make_ctx(tmp_path, max_output_chars=500)
    tool = get_tool("run_command")
    result = run(tool.handler({"command": "python3 -c \"print('A' * 6000)\""}, ctx))
    assert result.ok is True
    assert "characters omitted" in result.output
    assert len(result.output) <= 520


def _write_script(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    path.chmod(0o755)
    return path


def test_claude_code_tool_invokes_cli_and_parses_json(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    args_file = tmp_path / "args.txt"
    cwd_file = tmp_path / "cwd.txt"
    payload = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "Added tests and all pass.",
        "num_turns": 4,
        "total_cost_usd": 0.0123,
    }
    script = _write_script(
        tmp_path / "fake-claude",
        f"printf '%s\\n' \"$@\" > {json.dumps(str(args_file))}\n"
        f"pwd > {json.dumps(str(cwd_file))}\n"
        f"printf '%s\\n' {json.dumps(json.dumps(payload))}\n",
    )
    ctx = make_ctx(tmp_path, claude_command=str(script), claude_extra_args=["--permission-mode", "acceptEdits"])
    tool = get_tool("claude_code")
    result = run(tool.handler({"task": "Add tests to the project", "cwd": "project"}, ctx))
    assert result.ok is True
    assert "Claude Code finished" in result.output
    assert "4 turns" in result.output
    assert "$0.0123" in result.output
    assert "Added tests and all pass." in result.output
    args = args_file.read_text(encoding="utf-8").splitlines()
    assert args[:4] == ["-p", "Add tests to the project", "--output-format", "json"]
    assert args[-2:] == ["--permission-mode", "acceptEdits"]
    assert Path(cwd_file.read_text(encoding="utf-8").strip()).resolve() == project.resolve()


def test_claude_code_reports_error_json(tmp_path):
    script = _write_script(
        tmp_path / "fake-claude-err",
        "printf '%s\\n' '{\"is_error\": true, \"result\": \"Permission denied\", \"num_turns\": 1}'\n",
    )
    ctx = make_ctx(tmp_path, claude_command=str(script))
    result = run(get_tool("claude_code").handler({"task": "do something"}, ctx))
    assert result.ok is False
    assert "reported an error" in result.output
    assert "Permission denied" in result.output


def test_claude_code_plain_text_fallback_and_missing_binary(tmp_path):
    script = _write_script(tmp_path / "fake-claude-plain", "echo 'plain text answer'\n")
    ctx = make_ctx(tmp_path, claude_command=str(script))
    result = run(get_tool("claude_code").handler({"task": "say hi"}, ctx))
    assert result.ok is True
    assert "plain text answer" in result.output

    ctx_missing = make_ctx(tmp_path, claude_command="claude-does-not-exist-xyz")
    missing = run(get_tool("claude_code").handler({"task": "say hi"}, ctx_missing))
    assert missing.ok is False
    assert "not found on PATH" in missing.output

    empty = run(get_tool("claude_code").handler({"task": ""}, ctx))
    assert empty.ok is False


def test_open_url_validation(tmp_path):
    ctx = make_ctx(tmp_path)
    tool = get_tool("open_url")
    bad = run(tool.handler({"url": "file:///etc/passwd"}, ctx))
    assert bad.ok is False
    assert "http" in bad.output
    assert run(tool.handler({"url": "javascript:alert(1)"}, ctx)).ok is False
    assert run(tool.handler({}, ctx)).ok is False


def test_open_app_rejects_injection(tmp_path):
    ctx = make_ctx(tmp_path)
    tool = get_tool("open_app")
    for bad in ("-rf", "firefox; rm -rf /", "app$(whoami)"):
        result = run(tool.handler({"app": bad}, ctx))
        assert result.ok is False
        assert "invalid application name" in result.output
    assert run(tool.handler({}, ctx)).ok is False


def test_get_time(tmp_path):
    ctx = make_ctx(tmp_path)
    tool = get_tool("get_time")
    tokyo = run(tool.handler({"timezone": "Asia/Tokyo"}, ctx))
    assert tokyo.ok is True
    assert "+09:00" in tokyo.output
    bad = run(tool.handler({"timezone": "Mars/Olympus_Mons"}, ctx))
    assert bad.ok is False
    assert "unknown timezone" in bad.output
    local = run(tool.handler({}, ctx))
    assert local.ok is True


def test_previews():
    assert preview_call(get_tool("run_command"), {"command": "ls -la"}) == "$ ls -la"
    assert "Claude Code task: fix bug" in preview_call(get_tool("claude_code"), {"task": "fix bug"})
    assert preview_call(get_tool("open_app"), {"app": "firefox"}) == "Open application: firefox"
    assert preview_call(get_tool("open_url"), {"url": "https://example.com"}).startswith("Open URL:")
