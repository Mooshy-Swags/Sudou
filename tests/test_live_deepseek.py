"""Optional live checks against the configured Ollama endpoint (DeepSeek by default).

Run with:  SUDOU_RUN_LIVE=1 .venv/bin/python -m pytest -q tests/test_live_deepseek.py
Skipped by default so the normal test suite needs no network or Ollama.
"""

import asyncio
import os

import pytest

from sudou.agent import Agent
from sudou.config import Config, ContextConfig
from sudou.context import ConversationContext

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.environ.get("SUDOU_RUN_LIVE") != "1", reason="set SUDOU_RUN_LIVE=1 to run live Ollama tests"),
]


def _cfg() -> Config:
    cfg = Config()
    model = os.environ.get("SUDOU_LIVE_MODEL")
    if model:
        cfg.ollama.profiles[0].model = model
    return cfg


def test_live_chat_japanese_tool_and_command_approval(tmp_path):
    cfg = _cfg()
    cfg.tools.workspace = str(tmp_path)
    ctx = ConversationContext(cfg.context)
    agent = Agent(cfg, ctx)

    async def confirm(request):
        assert request.tool == "run_command"
        return True

    async def scenario():
        events = []

        async def emit(event):
            events.append(event)

        reply = await agent.handle_user_message(
            "今何時ですか？ get_time ツールを使って、日本語で短く答えてください。", emit=emit
        )
        assert reply.strip()
        assert any(e["type"] == "tool_call" and e["name"] == "get_time" and e["status"] == "done" for e in events)

        events.clear()
        reply = await agent.handle_user_message(
            "Run the shell command `echo live-ok` using the run_command tool, then tell me its output.",
            emit=emit,
            confirm=confirm,
        )
        assert "live-ok" in reply
        assert any(e["type"] == "tool_call" and e["name"] == "run_command" and e["status"] == "done" for e in events)

    asyncio.run(scenario())


def test_live_compression_keeps_facts_in_rolling_summary():
    cfg = _cfg()
    cfg.context = ContextConfig(
        max_tokens=1024, trigger_ratio=0.75, summarize=True, max_summary_tokens=220, prune_tool_outputs_after=0
    )
    ctx = ConversationContext(cfg.context)
    agent = Agent(cfg, ctx)
    filler = "We also talked about ordinary daily topics and scheduling details without any special decisions. " * 3
    turns = [
        ("Remember these facts: my favourite number is 42 and my cat's name is Mochi. " + filler,
         "Got it — I'll remember that your favourite number is 42 and your cat is called Mochi. " + filler),
        ("Tell me a bit about how databases work. " + filler,
         "Databases store and index data so it can be queried reliably. " + filler),
        ("What is a good way to learn Rust? " + filler,
         "Practise small projects and read the official book. " + filler),
        ("Any tips for staying focused while working from home? " + filler,
         "Keep a dedicated workspace and take short breaks. " + filler),
        ("What should I cook for dinner tonight? " + filler,
         "Maybe a simple pasta with seasonal vegetables. " + filler),
        ("Thanks! Anything else I should know? " + filler,
         "Nothing urgent — just ask whenever you need help. " + filler),
    ]
    for user, assistant in turns:
        ctx.add_user(user)
        ctx.add_assistant(assistant)
    assert ctx.estimate_total_tokens() > ctx.token_limit()

    async def scenario():
        events = []

        async def emit(event):
            events.append(event)

        reply = await agent.handle_user_message(
            "What is my favourite number and what is my cat's name? Answer in one short sentence.", emit=emit
        )
        compressions = [e for e in events if e["type"] == "compression"]
        assert compressions and "summarized" in compressions[0]["methods"], compressions
        assert ctx.estimate_total_tokens() <= ctx.token_limit()
        assert ctx.summary.strip()
        assert "42" in reply and "Mochi" in reply

    asyncio.run(scenario())
