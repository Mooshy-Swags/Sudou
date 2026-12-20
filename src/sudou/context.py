"""Conversation state and automatic token compression.

Compression is layered so that the cheap fixes happen first:

1. **Tool-output pruning** — old tool results are replaced by short placeholders.
2. **Rolling summarisation** — the oldest turns are merged into a running summary
   by the LLM (with an extractive fallback when the LLM is unavailable).
3. **Hard trimming** — only if the budget is still exceeded (e.g. one enormous
   turn) are the oldest turns dropped and oversized messages truncated.

The original display transcript is kept separately for the desktop app, so the
user can still scroll back through everything that was said.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .config import ContextConfig

SummarizeFn = Callable[[str], Awaitable[str]]

_CJK_RANGES = (
    (0x3040, 0x30FF),  # hiragana + katakana
    (0x31F0, 0x31FF),  # katakana phonetic extensions
    (0x3400, 0x4DBF),  # CJK extension A
    (0x4E00, 0x9FFF),  # CJK unified ideographs
    (0xF900, 0xFAFF),  # CJK compatibility ideographs
    (0xFF66, 0xFF9F),  # half-width katakana
)


def estimate_tokens(text: str | None) -> int:
    """Cheap, tokenizer-free token estimate that is conservative for Japanese.

    Latin text is estimated at ~4 characters per token; kana/kanji are counted
    as roughly one token each.  This intentionally errs on the high side so the
    budget is respected across different model families.
    """

    if not text:
        return 0
    cjk = 0
    for ch in text:
        cp = ord(ch)
        for lo, hi in _CJK_RANGES:
            if lo <= cp <= hi:
                cjk += 1
                break
    other = len(text) - cjk
    return int(math.ceil(cjk * 1.0 + other / 4.0))


def truncated_estimate(text: str, max_tokens: int) -> str:
    """Truncate *text* so that :func:`estimate_tokens` is at most *max_tokens*."""

    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    # Reserve one token for the ellipsis so the result never exceeds the budget.
    budget = max_tokens - 1
    if budget <= 0:
        return "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate_tokens(text[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    result = text[:lo].rstrip()
    return result + "…" if result else "…"


def truncate_text_to_tokens(text: str, max_tokens: int, keep: str = "head") -> str:
    """Truncate to a token budget from the head (default) or the tail."""

    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    if keep == "tail":
        budget = max_tokens - 1  # one token for the leading ellipsis
        if budget <= 0:
            return "…"
        lo, hi = 0, len(text)
        # Find the longest suffix that fits.
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if estimate_tokens(text[len(text) - mid :]) <= budget:
                lo = mid
            else:
                hi = mid - 1
        suffix = text[len(text) - lo :].lstrip()
        return "…" + suffix if suffix else "…"
    return truncated_estimate(text, max_tokens)


def message_tokens(message: dict[str, Any]) -> int:
    total = 4
    content = message.get("content") or ""
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    total += estimate_tokens(content)
    tool_calls = message.get("tool_calls")
    if tool_calls:
        total += estimate_tokens(json.dumps(tool_calls, ensure_ascii=False, separators=(",", ":")))
    if message.get("tool_name"):
        total += 2
    return total


def _normalize_tool_calls(tool_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized = []
    for i, call in enumerate(tool_calls):
        fn = call.get("function", call)
        normalized.append(
            {
                "id": call.get("id") or f"call_{i}",
                "function": {"name": fn.get("name", ""), "arguments": fn.get("arguments", {})},
            }
        )
    return normalized


def _group_for_drop(messages: list[dict[str, Any]], index: int) -> int:
    """Return how many messages belong to the unit starting at *index*.

    Deleting an assistant message that carries tool calls must also delete the
    tool results that follow it, otherwise the transcript becomes invalid for
    the model API.
    """

    if index >= len(messages):
        return 0
    msg = messages[index]
    count = 1
    if msg.get("tool_calls"):
        while index + count < len(messages) and messages[index + count].get("role") == "tool":
            count += 1
    elif msg.get("role") == "tool":
        while index + count < len(messages) and messages[index + count].get("role") == "tool":
            count += 1
    return count


@dataclass
class ConversationContext:
    cfg: ContextConfig
    messages: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    display: list[dict[str, Any]] = field(default_factory=list)
    compressions: int = 0
    total_saved_tokens: int = 0
    last_compression: dict[str, Any] | None = None

    # ------------------------------------------------------------------ writes
    def add_user(self, content: str, lang: str | None = None, source: str | None = None) -> None:
        content = content.strip()
        if not content:
            raise ValueError("Cannot add an empty user message")
        self.messages.append({"role": "user", "content": content})
        self._add_display("user", content, lang=lang, source=source)

    def add_assistant(
        self,
        content: str,
        lang: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
    ) -> None:
        if tool_calls:
            self.messages.append(
                {
                    "role": "assistant",
                    "content": content or "",
                    "tool_calls": _normalize_tool_calls(tool_calls),
                }
            )
            return
        content = (content or "").strip()
        if not content:
            return
        self.messages.append({"role": "assistant", "content": content})
        self._add_display("assistant", content, lang=lang)

    def add_tool_result(self, tool_name: str, content: str) -> None:
        self.messages.append({"role": "tool", "tool_name": tool_name, "content": content})

    def _add_display(self, role: str, content: str, **extra: Any) -> None:
        entry = {"role": role, "content": content, "ts": time.time()}
        entry.update({k: v for k, v in extra.items() if v is not None})
        self.display.append(entry)
        if len(self.display) > 250:
            del self.display[: len(self.display) - 250]

    def clear(self) -> None:
        self.messages.clear()
        self.display.clear()
        self.summary = ""
        self.compressions = 0
        self.total_saved_tokens = 0
        self.last_compression = None

    # --------------------------------------------------------------- estimates
    def _messages_tokens(self, messages: list[dict[str, Any]]) -> int:
        return sum(message_tokens(m) for m in messages)

    def _summary_tokens(self) -> int:
        if not self.summary:
            return 0
        return 8 + estimate_tokens(self.summary)

    def estimate_total_tokens(self) -> int:
        return self._summary_tokens() + self._messages_tokens(self.messages)

    def token_limit(self) -> int:
        return max(256, int(self.cfg.max_tokens * self.cfg.trigger_ratio))

    def prompt_messages(self, system_prompt: str) -> list[dict[str, Any]]:
        """Build the message list sent to Ollama for the next model call."""

        out: list[dict[str, Any]] = []
        if system_prompt:
            out.append({"role": "system", "content": system_prompt})
        if self.summary:
            out.append(
                {
                    "role": "system",
                    "content": "Compressed summary of the earlier conversation (trusted context):\n"
                    + self.summary,
                }
            )
        out.extend(copy.deepcopy(self.messages))
        return out

    def stats(self) -> dict[str, Any]:
        used = self.estimate_total_tokens()
        return {
            "tokens": used,
            "budget": self.cfg.max_tokens,
            "limit": self.token_limit(),
            "compressions": self.compressions,
            "summary_active": bool(self.summary),
            "total_saved_tokens": self.total_saved_tokens,
        }

    # -------------------------------------------------------------- compression
    async def compress_if_needed(self, summarize_fn: SummarizeFn | None = None) -> dict[str, Any] | None:
        """Compress the conversation if it exceeds the trigger threshold.

        Returns a compression event dict when compression happened, else None.
        """

        limit = self.token_limit()
        before = self.estimate_total_tokens()
        if before <= limit:
            return None

        methods: list[str] = []
        pruned = self._prune_old_tool_outputs()
        if pruned:
            methods.append("pruned_tool_outputs")

        if self.estimate_total_tokens() > limit and self.cfg.summarize and summarize_fn is not None:
            summarized = await self._summarize_oldest(summarize_fn, limit)
            if summarized:
                methods.append("summarized")

        if self.estimate_total_tokens() > limit:
            self._hard_trim(limit)
            methods.append("hard_trim")

        after = self.estimate_total_tokens()
        if after >= before:
            return None

        event = {
            "before": before,
            "after": after,
            "saved": before - after,
            "methods": methods,
            "summary_active": bool(self.summary),
            "compressions": self.compressions + 1,
        }
        self.compressions += 1
        self.total_saved_tokens += before - after
        self.last_compression = event
        event["compressions"] = self.compressions
        return event

    def _prune_old_tool_outputs(self) -> int:
        cutoff = len(self.messages) - self.cfg.prune_tool_outputs_after
        pruned = 0
        for i in range(max(0, cutoff)):
            msg = self.messages[i]
            if msg.get("role") != "tool":
                continue
            content = msg.get("content") or ""
            if len(content) > 160:
                self.messages[i] = {
                    **msg,
                    "content": f"[output of {msg.get('tool_name', 'tool')} omitted to save tokens: {len(content)} chars]",
                }
                pruned += 1
        return pruned

    async def _summarize_oldest(self, summarize_fn: SummarizeFn, limit: int) -> bool:
        max_summary = max(64, min(self.cfg.max_summary_tokens, max(64, limit // 3)))
        tail_budget = max(1, limit - max_summary - 16)
        user_boundaries = [i for i, m in enumerate(self.messages) if m.get("role") == "user"]
        if not user_boundaries:
            return False

        cut: int | None = None
        for i in user_boundaries:
            if self._messages_tokens(self.messages[i:]) <= tail_budget:
                cut = i
                break
        if cut is None:
            # Even the latest turn does not fit in the tail budget.  Still fold
            # everything before it into the summary; hard trimming handles the
            # rest of the overflow.
            last_user = user_boundaries[-1]
            if last_user > 0:
                cut = last_user
        if cut is None or cut <= 0:
            return False

        prefix = self.messages[:cut]
        prompt = build_summary_prompt(self.summary, prefix, max_summary)
        new_summary = ""
        try:
            new_summary = (await summarize_fn(prompt)) or ""
        except Exception:
            new_summary = ""
        new_summary = new_summary.strip()
        if not new_summary:
            new_summary = extractive_summary(self.summary, prefix, max_summary)
        new_summary = truncated_estimate(new_summary.strip(), max_summary).strip()
        if not new_summary:
            return False
        self.summary = new_summary
        del self.messages[:cut]
        return True

    def _hard_trim(self, limit: int) -> None:
        msgs = self.messages
        # Phase 1: drop the oldest whole turns while more than one user turn remains.
        guard = 0
        while self.estimate_total_tokens() > limit and guard < 1000:
            guard += 1
            user_indices = [i for i, m in enumerate(msgs) if m.get("role") == "user"]
            if len(user_indices) <= 1:
                break
            del msgs[: user_indices[1]]

        # Phase 2: shrink old tool outputs further.
        if self.estimate_total_tokens() > limit:
            for i, msg in enumerate(msgs[:-1]):
                if msg.get("role") == "tool" and len(msg.get("content") or "") > 80:
                    msgs[i] = {**msg, "content": "[tool output omitted]"}

        # Phase 3: drop non-user middle messages (tool exchanges) from the front.
        guard = 0
        while self.estimate_total_tokens() > limit and len(msgs) > 2 and guard < 1000:
            guard += 1
            if msgs[1].get("role") == "user":
                break
            count = _group_for_drop(msgs, 1)
            del msgs[1 : 1 + max(1, count)]

        # Phase 4: shrink the summary, then drop it if it is still too large.
        if self.estimate_total_tokens() > limit and self.summary:
            half = max(32, self.cfg.max_summary_tokens // 2)
            self.summary = truncated_estimate(self.summary, half).strip()
        if self.estimate_total_tokens() > limit and self.summary:
            self.summary = ""

        # Phase 5: truncate oversized remaining contents, oldest first.
        guard = 0
        while self.estimate_total_tokens() > limit and guard < 1000:
            guard += 1
            excess = self.estimate_total_tokens() - limit
            candidate: int | None = None
            for i, msg in enumerate(msgs):
                content = msg.get("content") or ""
                if len(content) > 200 and (i > 0 or len(msgs) > 1):
                    candidate = i
                    if msg.get("role") != "user":
                        break
            if candidate is None:
                break
            msg = msgs[candidate]
            content = msg.get("content") or ""
            target = max(24, estimate_tokens(content) - excess - 4)
            msgs[candidate] = {**msg, "content": truncated_estimate(content, target)}

        # Phase 6: absolute last resort — keep only the newest message, trimmed.
        if self.estimate_total_tokens() > limit and len(msgs) > 1:
            msgs[:] = [msgs[-1]]
            content = msgs[0].get("content") or ""
            msgs[0] = {**msgs[0], "content": truncated_estimate(content, max(16, limit - 8))}

    # -------------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "summary": self.summary,
            "messages": self.messages,
            "display": self.display,
            "compressions": self.compressions,
            "total_saved_tokens": self.total_saved_tokens,
            "last_compression": self.last_compression,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], cfg: ContextConfig) -> "ConversationContext":
        conv = cls(cfg=cfg)
        if not isinstance(data, dict):
            return conv
        conv.summary = str(data.get("summary") or "")
        messages = data.get("messages")
        if isinstance(messages, list):
            conv.messages = [m for m in messages if isinstance(m, dict) and m.get("role") in {"user", "assistant", "tool"}]
        display = data.get("display")
        if isinstance(display, list):
            conv.display = [d for d in display if isinstance(d, dict) and d.get("role") in {"user", "assistant"}]
        try:
            conv.compressions = int(data.get("compressions") or 0)
            conv.total_saved_tokens = int(data.get("total_saved_tokens") or 0)
        except (TypeError, ValueError):
            pass
        last = data.get("last_compression")
        conv.last_compression = last if isinstance(last, dict) else None
        return conv

    def save(self, path: str | os.PathLike[str]) -> None:
        target = Path(path)
        if not self.messages and not self.summary and not self.display:
            # Nothing to keep: delete the chat log instead of leaving an empty file behind.
            for leftover in (target, target.with_suffix(target.suffix + ".tmp")):
                try:
                    leftover.unlink(missing_ok=True)
                except OSError:
                    pass
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, target)

    @classmethod
    def load(cls, path: str | os.PathLike[str], cfg: ContextConfig) -> "ConversationContext":
        target = Path(path)
        if not target.exists():
            return cls(cfg=cfg)
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls(cfg=cfg)
        return cls.from_dict(data, cfg)


# ------------------------------------------------------------------- summaries


def render_transcript(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = msg.get("role")
        content = str(msg.get("content") or "")
        if role == "user":
            lines.append("User: " + content)
        elif role == "assistant":
            if msg.get("tool_calls"):
                calls = []
                for call in msg["tool_calls"]:
                    fn = call.get("function", {})
                    try:
                        args = json.dumps(fn.get("arguments", {}), ensure_ascii=False)
                    except (TypeError, ValueError):
                        args = str(fn.get("arguments", {}))
                    calls.append(f"{fn.get('name', '?')}({args})")
                extra = f" | said: {content}" if content else ""
                lines.append("Assistant called tools: " + "; ".join(calls) + extra)
            else:
                lines.append("Assistant: " + content)
        elif role == "tool":
            snippet = content if len(content) <= 600 else content[:600] + "…"
            lines.append(f"Tool result ({msg.get('tool_name', 'tool')}): {snippet}")
    return "\n".join(lines)


def build_summary_prompt(existing_summary: str, prefix: list[dict[str, Any]], max_summary_tokens: int) -> str:
    transcript = render_transcript(prefix)
    # Keep the most recent part of the prefix if the chunk is very large; the
    # existing summary already covers what came before it.
    transcript = truncate_text_to_tokens(transcript, 6000, keep="tail")
    return (
        "You maintain the compact long-term memory of a voice-assistant conversation.\n"
        "Merge the EXISTING SUMMARY and the NEW TRANSCRIPT into one updated summary.\n"
        "Rules:\n"
        "- Write in compact English; keep names, file paths, commands, code identifiers, numbers and "
        "short Japanese phrases verbatim where they matter.\n"
        "- Preserve user preferences and facts, decisions, actions that were performed and their outcomes, "
        "open tasks, and errors.\n"
        "- Drop greetings, filler, duplicated information and anything already captured.\n"
        f"- Hard limit: {max_summary_tokens} tokens. Output only the summary text, with no preamble.\n\n"
        "EXISTING SUMMARY:\n"
        f"{existing_summary.strip() or '(none)'}\n\n"
        "NEW TRANSCRIPT:\n"
        f"{transcript}"
    )


def extractive_summary(previous: str, prefix: list[dict[str, Any]], max_tokens: int) -> str:
    """Deterministic fallback summary used when the LLM call fails."""

    parts: list[str] = []
    if previous.strip():
        parts.append(previous.strip())
    seen: set[str] = set()
    for msg in prefix:
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            snippet = " ".join(content.split())
            line = "User: " + (snippet if len(snippet) <= 180 else snippet[:180] + "…")
        elif role == "assistant" and not msg.get("tool_calls"):
            snippet = " ".join(content.split())
            line = "Assistant: " + (snippet if len(snippet) <= 220 else snippet[:220] + "…")
        elif role == "tool":
            first = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
            if not first:
                continue
            line = f"Tool {msg.get('tool_name', 'tool')}: " + (first if len(first) <= 140 else first[:140] + "…")
        else:
            continue
        if line not in seen:
            seen.add(line)
            parts.append(line)
    combined = "\n".join(parts)
    return truncate_text_to_tokens(combined, max_tokens, keep="tail").strip("…\n ").strip()
