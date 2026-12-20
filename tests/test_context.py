import asyncio
import json

from sudou.config import ContextConfig
from sudou.context import (
    ConversationContext,
    estimate_tokens,
    extractive_summary,
    message_tokens,
    truncated_estimate,
)


def run(coro):
    return asyncio.run(coro)


def add_turn(ctx, i, u_len=400, a_len=400, u_char="x", a_char="y"):
    ctx.add_user(f"u{i} " + u_char * u_len)
    ctx.add_assistant(f"a{i} " + a_char * a_len)


def test_estimate_tokens_basic():
    assert estimate_tokens("") == 0
    assert estimate_tokens(None) == 0
    assert estimate_tokens("hello world") == 3  # ceil(11/4)
    assert estimate_tokens("あいうえお") == 5
    assert estimate_tokens("日本語のテキスト") == 8
    # Japanese is counted far more heavily per character than Latin.
    assert estimate_tokens("あ" * 40) > estimate_tokens("a" * 40)
    long_text = "hello world " * 100
    assert estimate_tokens(truncated_estimate(long_text, 50)) <= 50
    assert truncated_estimate(long_text, 50).endswith("…")
    assert message_tokens({"role": "user", "content": "hi"}) >= 5


def test_add_messages_and_display():
    ctx = ConversationContext(ContextConfig())
    ctx.add_user("Hello", lang="en", source="voice")
    ctx.add_assistant("Hi there", lang="en")
    ctx.add_assistant("", tool_calls=[{"id": "c1", "function": {"name": "get_time", "arguments": {}}}])
    ctx.add_tool_result("get_time", "12:00")
    ctx.add_assistant("It is noon", lang="en")
    assert [m["role"] for m in ctx.messages] == ["user", "assistant", "assistant", "tool", "assistant"]
    assert ctx.messages[2]["tool_calls"][0]["function"]["name"] == "get_time"
    assert ctx.messages[2]["tool_calls"][0]["id"] == "c1"
    # Display shows only the user-visible conversation.
    assert [d["role"] for d in ctx.display] == ["user", "assistant", "assistant"]
    assert ctx.display[-1]["content"] == "It is noon"

    prompt = ctx.prompt_messages("SYSTEM")
    assert prompt[0] == {"role": "system", "content": "SYSTEM"}
    assert prompt[1]["role"] == "user"
    # prompt_messages returns a copy; mutating it must not touch stored state.
    prompt[-1]["content"] = "mutated"
    assert ctx.messages[-1]["content"] == "It is noon"


def test_prune_old_tool_outputs_first():
    cfg = ContextConfig(max_tokens=1024, trigger_ratio=0.75, summarize=False, prune_tool_outputs_after=2)
    ctx = ConversationContext(cfg)
    ctx.add_user("run things")
    big = "z" * 400
    for i in range(8):
        ctx.add_assistant("", tool_calls=[{"id": f"c{i}", "function": {"name": "run_command", "arguments": {"command": f"echo {i}"}}}])
        ctx.add_tool_result("run_command", big)
    ctx.add_assistant("all done")
    before = ctx.estimate_total_tokens()
    assert before > ctx.token_limit()

    event = run(ctx.compress_if_needed(None))
    assert event is not None
    assert "pruned_tool_outputs" in event["methods"]
    assert "hard_trim" not in event["methods"]
    assert event["saved"] > 0
    assert ctx.estimate_total_tokens() <= ctx.token_limit()
    assert event["after"] == ctx.estimate_total_tokens()
    tools = [m for m in ctx.messages if m["role"] == "tool"]
    assert tools[0]["content"].startswith("[output of run_command omitted")
    # The newest messages (within prune_tool_outputs_after) keep their output.
    assert tools[-1]["content"] == big
    # All messages remain; pruning only shrinks content.
    assert len(ctx.messages) == len(ctx.display) + 2 * 8 - 0  # display has user + final assistant
    assert ctx.compressions == 1


def test_no_compression_below_threshold():
    ctx = ConversationContext(ContextConfig(max_tokens=8192))
    add_turn(ctx, 0, 100, 100)
    assert run(ctx.compress_if_needed(None)) is None
    assert ctx.compressions == 0


def test_rolling_summary_compression():
    cfg = ContextConfig(max_tokens=1024, trigger_ratio=0.75, summarize=True, max_summary_tokens=200, prune_tool_outputs_after=0)
    ctx = ConversationContext(cfg)
    for i in range(8):
        add_turn(ctx, i)
    before = ctx.estimate_total_tokens()
    limit = ctx.token_limit()
    assert before > limit
    prompts = []

    async def fake_summarize(prompt: str) -> str:
        prompts.append(prompt)
        return "SUMMARY-1: six earlier turns about x and y."

    event = run(ctx.compress_if_needed(fake_summarize))
    assert event is not None
    assert "summarized" in event["methods"]
    assert event["summary_active"] is True
    assert ctx.summary.startswith("SUMMARY-1")
    assert ctx.estimate_total_tokens() <= limit
    assert event["after"] <= limit
    assert len(prompts) == 1
    assert "EXISTING SUMMARY" in prompts[0]
    assert "NEW TRANSCRIPT" in prompts[0]
    assert "u0 " in prompts[0]
    assert "u7 " not in prompts[0]  # recent turns remain verbatim, not summarized
    assert ctx.messages[0]["role"] == "user"
    assert ctx.messages[0]["content"].startswith("u")
    # Display transcript is never truncated by compression.
    assert len(ctx.display) == 16
    assert ctx.display[0]["content"].startswith("u0 ")

    prompt = ctx.prompt_messages("SYSTEM")
    assert prompt[0]["content"] == "SYSTEM"
    assert "SUMMARY-1" in prompt[1]["content"]
    assert prompt[2]["role"] == "user"

    # Trigger a second compression; the previous summary must be carried forward.
    for i in range(8, 14):
        add_turn(ctx, i)
    assert ctx.estimate_total_tokens() > limit

    async def fake_summarize_2(prompt: str) -> str:
        prompts.append(prompt)
        return "SUMMARY-2: merged earlier and newer turns."

    event2 = run(ctx.compress_if_needed(fake_summarize_2))
    assert event2 is not None
    assert "summarized" in event2["methods"]
    assert ctx.summary.startswith("SUMMARY-2")
    assert ctx.compressions == 2
    assert "SUMMARY-1" in prompts[1]
    assert "EXISTING SUMMARY" in prompts[1]
    assert ctx.estimate_total_tokens() <= limit


def test_summary_falls_back_to_extractive_when_llm_fails():
    cfg = ContextConfig(max_tokens=1024, trigger_ratio=0.75, summarize=True, max_summary_tokens=200, prune_tool_outputs_after=0)
    ctx = ConversationContext(cfg)
    for i in range(8):
        add_turn(ctx, i)
    limit = ctx.token_limit()

    async def broken(_prompt: str) -> str:
        raise RuntimeError("ollama down")

    event = run(ctx.compress_if_needed(broken))
    assert event is not None
    assert "summarized" in event["methods"]
    assert ctx.summary  # extractive fallback produced something
    assert "User:" in ctx.summary or "Assistant:" in ctx.summary
    assert ctx.estimate_total_tokens() <= limit


def test_extractive_summary_respects_budget():
    prefix = [
        {"role": "user", "content": "Please check " + "α" * 500},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "function": {"name": "run_command", "arguments": {"command": "ls"}}}]},
        {"role": "tool", "tool_name": "run_command", "content": "file1\nfile2\n"},
        {"role": "assistant", "content": "There are two files. " + "β" * 500},
    ]
    text = extractive_summary("Previous fact.", prefix, 120)
    assert "Previous fact." in text
    assert estimate_tokens(text) <= 120


def test_hard_trim_drops_oldest_turns():
    cfg = ContextConfig(max_tokens=1024, trigger_ratio=0.75, summarize=False, max_summary_tokens=100)
    ctx = ConversationContext(cfg)
    for i in range(6):
        add_turn(ctx, i, 600, 600)
    limit = ctx.token_limit()
    assert ctx.estimate_total_tokens() > limit
    event = run(ctx.compress_if_needed(None))
    assert event is not None
    assert "hard_trim" in event["methods"]
    assert ctx.estimate_total_tokens() <= limit
    # Oldest turns were dropped at a user boundary until the remaining turns fit.
    assert len(ctx.messages) == 4
    assert [m["role"] for m in ctx.messages] == ["user", "assistant", "user", "assistant"]
    assert ctx.messages[0]["content"].startswith("u4 ")
    assert ctx.messages[-1]["content"].startswith("a5 ")
    assert len(ctx.display) == 12  # display keeps everything


def test_hard_trim_preserves_tool_call_pairing():
    cfg = ContextConfig(max_tokens=1024, trigger_ratio=0.75, summarize=False, max_summary_tokens=100)
    ctx = ConversationContext(cfg)
    for i in range(7):
        ctx.add_user(f"turn {i} " + "q" * 500)
        ctx.add_assistant("", tool_calls=[{"id": f"c{i}", "function": {"name": "run_command", "arguments": {"command": "ls"}}}])
        ctx.add_tool_result("run_command", "r" * 500)
        ctx.add_assistant("done " + "a" * 300)
    assert ctx.estimate_total_tokens() > ctx.token_limit()
    run(ctx.compress_if_needed(None))
    assert ctx.estimate_total_tokens() <= ctx.token_limit()
    assert ctx.messages[0]["role"] == "user"
    # Every assistant tool-call message still has its tool result and vice versa.
    for i, msg in enumerate(ctx.messages):
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            assert ctx.messages[i + 1]["role"] == "tool"
        if msg["role"] == "tool":
            assert ctx.messages[i - 1]["role"] == "assistant"


def test_hard_trim_truncates_single_oversized_turn():
    cfg = ContextConfig(max_tokens=1024, trigger_ratio=0.75, summarize=False, max_summary_tokens=100)
    ctx = ConversationContext(cfg)
    ctx.add_user("q" * 8000)
    ctx.add_assistant("short answer")
    limit = ctx.token_limit()
    run(ctx.compress_if_needed(None))
    assert ctx.estimate_total_tokens() <= limit
    assert ctx.messages[0]["role"] == "user"
    assert ctx.messages[0]["content"].endswith("…")
    assert ctx.messages[-1]["content"] == "short answer"


def test_persistence_roundtrip(tmp_path):
    cfg = ContextConfig(max_tokens=1024, max_summary_tokens=200)
    ctx = ConversationContext(cfg)
    for i in range(6):
        add_turn(ctx, i)
    run(ctx.compress_if_needed(lambda p: _async_return("SUMMARY")))
    path = tmp_path / "conv.json"
    ctx.save(path)

    loaded = ConversationContext.load(path, cfg)
    assert loaded.summary == ctx.summary
    assert loaded.messages == ctx.messages
    assert loaded.display == ctx.display
    assert loaded.compressions == ctx.compressions
    assert loaded.total_saved_tokens == ctx.total_saved_tokens

    # Missing or corrupt files yield an empty conversation rather than crashing.
    assert ConversationContext.load(tmp_path / "nope.json", cfg).messages == []
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert ConversationContext.load(bad, cfg).messages == []


async def _async_return(value):
    return value


def test_saving_empty_history_removes_log_file(tmp_path):
    path = tmp_path / "conv.json"
    ctx = ConversationContext(ContextConfig())
    ctx.add_user("hello")
    ctx.save(path)
    assert path.exists()
    ctx.clear()
    ctx.save(path)  # empty conversation -> delete instead of writing an empty file
    assert not path.exists()
    # A stray temp file is removed too.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("partial", encoding="utf-8")
    ctx.save(path)
    assert not tmp.exists()


def test_clear_resets_everything():
    ctx = ConversationContext(ContextConfig())
    ctx.add_user("hi")
    ctx.add_assistant("hello")
    ctx.summary = "sum"
    ctx.compressions = 3
    ctx.clear()
    assert ctx.messages == [] and ctx.display == [] and ctx.summary == "" and ctx.compressions == 0
    data = json.loads(json.dumps(ctx.to_dict()))
    assert data["messages"] == []
