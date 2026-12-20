import asyncio
import copy

import pytest

from sudou.agent import Agent, ConfirmationRequest
from sudou.config import Config, ContextConfig
from sudou.context import ConversationContext
from sudou.ollama_client import ChatResult, OllamaError


def run(coro):
    return asyncio.run(coro)


class FakeOllama:
    base_url = "http://fake-ollama:11434"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def chat(self, model, messages, *, tools=None, options=None, keep_alive=None, timeout=None):
        self.calls.append(
            {
                "model": model,
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "options": copy.deepcopy(options),
                "keep_alive": keep_alive,
            }
        )
        if not self.responses:
            raise AssertionError("FakeOllama ran out of scripted responses")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(messages, tools)
        return item


def make_agent(responses, **cfg_overrides):
    cfg = Config()
    cfg.ollama.profiles[0].model = "fake-model"
    cfg.tools.workspace = str(cfg_overrides.pop("workspace", "/tmp"))
    for key, value in cfg_overrides.items():
        section, _, name = key.partition("__")
        target = getattr(cfg, section) if name else cfg
        if name:
            setattr(target, name, value)
        else:
            setattr(cfg, section, value)
    ctx = ConversationContext(cfg.context)
    client = FakeOllama(responses)
    agent = Agent(cfg, ctx, client=client)
    return agent, client, ctx, cfg


async def collect(agent, text, *, confirm=None, lang_hint=None, source="text"):
    events = []

    async def emit(event):
        events.append(event)

    reply = await agent.handle_user_message(text, emit=emit, confirm=confirm, lang_hint=lang_hint, source=source)
    return reply, events


def tool_event_statuses(events):
    return [(e["name"], e["status"]) for e in events if e.get("type") == "tool_call"]


def test_simple_reply_without_tools():
    agent, client, ctx, _cfg = make_agent([ChatResult(content="Hello there!", prompt_tokens=50, eval_tokens=4)])
    reply, events = run(collect(agent, "Hi Sudou"))
    assert reply == "Hello there!"
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == "fake-model"
    assert call["tools"] is not None
    assert call["options"]["temperature"] == 0.6
    system = call["messages"][0]
    assert system["role"] == "system"
    assert "Runtime context" in system["content"]
    assert "run_command" in system["content"]
    assert call["messages"][1] == {"role": "user", "content": "Hi Sudou"}
    assert [m["role"] for m in ctx.messages] == ["user", "assistant"]
    assert ctx.display[-1]["content"] == "Hello there!"
    token_events = [e for e in events if e["type"] == "token_stats"]
    assert token_events and token_events[-1]["last_prompt_tokens"] == 50
    assert not any(e["type"] == "tool_call" for e in events)


def test_tool_call_loop_low_risk_tool_runs_without_confirmation():
    agent, client, ctx, _cfg = make_agent(
        [
            ChatResult(
                tool_calls=[{"id": "call_time", "function": {"name": "get_time", "arguments": {"timezone": "Asia/Tokyo"}}}]
            ),
            ChatResult(content="It is nine in the evening in Tokyo."),
        ]
    )
    confirmations = []

    async def confirm(req):
        confirmations.append(req)
        return True

    reply, events = run(collect(agent, "What time is it in Tokyo?", confirm=confirm))
    assert reply == "It is nine in the evening in Tokyo."
    assert confirmations == []
    assert tool_event_statuses(events) == [("get_time", "running"), ("get_time", "done")]
    finished = [e for e in events if e.get("type") == "tool_call" and e.get("status") in ("done", "error")]
    assert finished and all(e.get("ok") for e in finished)
    assert "+09:00" in finished[0]["result_preview"]

    assert len(client.calls) == 2
    second_messages = client.calls[1]["messages"]
    roles = [m["role"] for m in second_messages]
    assert roles == ["system", "user", "assistant", "tool"]
    assert second_messages[2]["tool_calls"][0]["function"]["name"] == "get_time"
    assert second_messages[3]["tool_name"] == "get_time"
    assert "+09:00" in second_messages[3]["content"]
    assert ctx.messages[-1]["content"] == "It is nine in the evening in Tokyo."


def test_run_command_requires_confirmation_and_executes_when_approved(tmp_path):
    agent, _client, ctx, _cfg = make_agent(
        [
            ChatResult(
                tool_calls=[{"id": "call_cmd", "function": {"name": "run_command", "arguments": {"command": "echo approved-ok"}}}]
            ),
            ChatResult(content="I ran the command."),
        ],
        workspace=str(tmp_path),
    )
    requests = []

    async def confirm(req: ConfirmationRequest):
        requests.append(req)
        return True

    reply, events = run(collect(agent, "Run echo", confirm=confirm))
    assert reply == "I ran the command."
    assert len(requests) == 1
    req = requests[0]
    assert req.tool == "run_command"
    assert req.preview == "$ echo approved-ok"
    assert req.risk == "medium"
    assert req.title == "Run a shell command?"
    assert req.request_id == req.to_dict()["request_id"]
    statuses = tool_event_statuses(events)
    assert statuses == [("run_command", "awaiting_approval"), ("run_command", "running"), ("run_command", "done")]
    tool_msgs = [m for m in ctx.messages if m["role"] == "tool"]
    assert "approved-ok" in tool_msgs[0]["content"]
    assert "exit_code: 0" in tool_msgs[0]["content"]


def test_denied_confirmation_does_not_execute(tmp_path):
    marker = tmp_path / "should-not-exist.txt"
    agent, client, ctx, _cfg = make_agent(
        [
            ChatResult(
                tool_calls=[
                    {
                        "id": "call_cmd",
                        "function": {"name": "run_command", "arguments": {"command": f"touch {marker}"}},
                    }
                ]
            ),
            ChatResult(content="Okay, I won't run it."),
        ],
        workspace=str(tmp_path),
    )
    requests = []

    async def confirm(req):
        requests.append(req)
        return False

    reply, events = run(collect(agent, "Create the file", confirm=confirm))
    assert reply == "Okay, I won't run it."
    assert len(requests) == 1
    assert not marker.exists()
    assert tool_event_statuses(events) == [("run_command", "awaiting_approval"), ("run_command", "denied")]
    tool_msgs = [m for m in ctx.messages if m["role"] == "tool"]
    assert "denied" in tool_msgs[0]["content"].lower()
    assert len(client.calls) == 2


def test_dangerous_command_is_blocked_even_under_trusted_policy(tmp_path):
    agent, client, ctx, _cfg = make_agent(
        [
            ChatResult(
                tool_calls=[
                    {"id": "call_bad", "function": {"name": "run_command", "arguments": {"command": "rm -rf /"}}}
                ]
            ),
            ChatResult(content="That command is blocked."),
        ],
        workspace=str(tmp_path),
    )
    agent.cfg.tools.policy = "trusted"
    called = []

    async def confirm(req):
        called.append(req)
        return True

    reply, events = run(collect(agent, "Wipe the disk", confirm=confirm))
    assert reply == "That command is blocked."
    assert called == []  # never even asks for approval
    assert tool_event_statuses(events) == [("run_command", "denied")]
    tool_msgs = [m for m in ctx.messages if m["role"] == "tool"]
    assert "Blocked by Sudou's safety policy" in tool_msgs[0]["content"]


def test_auto_policy_runs_safe_command_without_confirmation(tmp_path):
    agent, _client, _ctx, _cfg = make_agent(
        [
            ChatResult(tool_calls=[{"id": "c1", "function": {"name": "run_command", "arguments": {"command": "echo safe-auto"}}}]),
            ChatResult(content="Done."),
        ],
        workspace=str(tmp_path),
    )
    agent.cfg.tools.policy = "auto"

    async def confirm(_req):
        raise AssertionError("confirmation should not be requested for a safe read-only command")

    reply, events = run(collect(agent, "echo", confirm=confirm))
    assert reply == "Done."
    assert tool_event_statuses(events) == [("run_command", "running"), ("run_command", "done")]
    assert "safe-auto" in [e for e in events if e["type"] == "tool_call"][-1]["result_preview"]


def test_claude_code_tool_requires_confirmation(tmp_path):
    agent, client, ctx, _cfg = make_agent(
        [
            ChatResult(tool_calls=[{"id": "c1", "function": {"name": "claude_code", "arguments": {"task": "fix the failing test"}}}]),
            ChatResult(content="Claude Code says it is fixed."),
        ],
        workspace=str(tmp_path),
    )
    requests = []

    async def confirm(req):
        requests.append(req)
        return False

    reply, events = run(collect(agent, "Ask Claude Code to fix the test", confirm=confirm))
    assert reply == "Claude Code says it is fixed."
    assert len(requests) == 1
    assert requests[0].tool == "claude_code"
    assert requests[0].risk == "high"
    assert "fix the failing test" in requests[0].preview
    assert tool_event_statuses(events) == [("claude_code", "awaiting_approval"), ("claude_code", "denied")]


def test_unknown_tool_and_invalid_arguments_are_reported_to_model():
    agent, client, ctx, _cfg = make_agent(
        [
            ChatResult(
                tool_calls=[
                    {"id": "c1", "function": {"name": "no_such_tool", "arguments": {}}},
                    {"id": "c2", "function": {"name": "run_command", "arguments": {"__invalid_json__": "{oops"}}},
                ]
            ),
            ChatResult(content="Recovered."),
        ]
    )
    reply, events = run(collect(agent, "Do something odd"))
    assert reply == "Recovered."
    statuses = tool_event_statuses(events)
    assert statuses == [("no_such_tool", "error"), ("run_command", "error")]
    tool_msgs = [m for m in ctx.messages if m["role"] == "tool"]
    assert "unknown tool" in tool_msgs[0]["content"].lower()
    assert "not valid JSON" in tool_msgs[1]["content"]


def test_ollama_error_returns_error_text_and_emits_error_event():
    agent, _client, ctx, _cfg = make_agent([OllamaError("Cannot reach Ollama at http://x: refusal")])
    reply, events = run(collect(agent, "Hello?"))
    assert "couldn't reach" in reply.lower()
    assert any(e["type"] == "error" and e["where"] == "ollama" for e in events)
    # No assistant reply was added to the stored conversation on transport failure.
    assert [m["role"] for m in ctx.messages] == ["user"]


def test_tool_iteration_limit_forces_final_answer_without_tools():
    def tool_call(_messages, tools):
        if tools is None:
            return ChatResult(content="Final summary without tools.")
        return ChatResult(content="", tool_calls=[{"id": "c", "function": {"name": "get_time", "arguments": {}}}])

    agent, client, ctx, _cfg = make_agent([tool_call, tool_call, tool_call])
    agent.cfg.tools.max_tool_iterations = 2
    reply, events = run(collect(agent, "Loop forever"))
    assert reply == "Final summary without tools."
    assert len(client.calls) == 3
    assert client.calls[0]["tools"] is not None
    assert client.calls[1]["tools"] is not None
    assert client.calls[2]["tools"] is None
    assert sum(1 for e in events if e["type"] == "tool_call" and e["status"] == "done") == 2


def test_tools_disabled_pass_no_tool_schemas():
    agent, client, ctx, _cfg = make_agent([ChatResult(content="No tools for me.")])
    agent.cfg.tools.enabled = False
    reply, _events = run(collect(agent, "run ls"))
    assert reply == "No tools for me."
    assert client.calls[0]["tools"] is None
    assert "Tool use is disabled" in client.calls[0]["messages"][0]["content"]


def test_no_model_configured_returns_error_without_calling_client():
    agent, client, ctx, _cfg = make_agent([])
    agent.cfg.ollama.profiles[0].model = ""
    reply, events = run(collect(agent, "Hello"))
    assert "model" in reply.lower()
    assert client.calls == []
    assert any(e["type"] == "error" and e["where"] == "config" for e in events)


def test_compression_runs_before_model_call_and_emits_event():
    cfg = Config()
    cfg.ollama.profiles[0].model = "fake-model"
    cfg.context = ContextConfig(max_tokens=1024, trigger_ratio=0.75, summarize=True, max_summary_tokens=200, prune_tool_outputs_after=0)
    ctx = ConversationContext(cfg.context)
    for i in range(8):
        ctx.add_user(f"old user {i} " + "x" * 400)
        ctx.add_assistant(f"old assistant {i} " + "y" * 400)

    def responder(messages, tools):
        last = messages[-1]
        if "EXISTING SUMMARY" in (last.get("content") or ""):
            return ChatResult(content="COMPACT SUMMARY of earlier turns.")
        return ChatResult(content="Fresh answer.")

    client = FakeOllama([responder, responder])
    agent = Agent(cfg, ctx, client=client)
    reply, events = run(collect(agent, "New question?"))
    assert reply == "Fresh answer."
    compressions = [e for e in events if e["type"] == "compression"]
    assert len(compressions) == 1
    comp = compressions[0]
    assert comp["before"] > comp["after"]
    assert "summarized" in comp["methods"]
    assert ctx.summary == "COMPACT SUMMARY of earlier turns."
    assert ctx.estimate_total_tokens() <= ctx.token_limit()
    # First call is the summary request, second is the actual chat call.
    assert len(client.calls) == 2
    assert "EXISTING SUMMARY" in client.calls[0]["messages"][-1]["content"]
    chat_call = client.calls[1]
    assert chat_call["messages"][1]["role"] == "system" and "COMPACT SUMMARY" in chat_call["messages"][1]["content"]
    assert chat_call["messages"][-1]["content"] == "New question?"
    assert chat_call["tools"] is not None


def test_japanese_user_message_gets_japanese_reply_hint():
    agent, client, _ctx, _cfg = make_agent([ChatResult(content="こんにちは！何をお手伝いしましょうか？")])
    reply, _events = run(collect(agent, "こんにちは", lang_hint="ja"))
    assert reply.startswith("こんにちは")
    system = client.calls[0]["messages"][0]["content"]
    assert "Japanese (ja)" in system
    assert "こんにちは" in client.calls[0]["messages"][1]["content"]
