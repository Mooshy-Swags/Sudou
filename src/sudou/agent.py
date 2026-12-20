"""The LLM agent loop: prompt assembly, tool calls, approvals and compression."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Awaitable, Callable

from .config import Config, DEFAULT_SYSTEM_PROMPT, Profile
from .context import ConversationContext
from .ollama_client import ChatResult, OllamaClient, OllamaError
from .policy import DANGEROUS_DENY_MESSAGE, evaluate_tool
from .tools import ToolContext, ToolResult, get_tool, preview_call, tool_schemas
from .wake import detect_text_language, language_name

log = logging.getLogger("sudou.agent")

EmitFn = Callable[[dict[str, Any]], Awaitable[None]]
ConfirmFn = Callable[["ConfirmationRequest"], Awaitable[bool]]


async def _noop_emit(_event: dict[str, Any]) -> None:
    return None


async def _deny_all(_request: "ConfirmationRequest") -> bool:
    return False


@dataclass
class ConfirmationRequest:
    request_id: str
    tool: str
    title: str
    preview: str
    reason: str
    risk: str
    cwd: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Agent:
    """Runs one user turn at a time against Ollama, executing tools as needed."""

    def __init__(
        self,
        cfg: Config,
        context: ConversationContext,
        client: OllamaClient | None = None,
    ) -> None:
        self.cfg = cfg
        self.context = context
        # Optional injected client (used by tests); when None a client is built
        # from the active profile on every turn so endpoint changes apply live.
        self.client = client

    # ------------------------------------------------------------------ helpers
    def _client_for(self, profile: Profile) -> OllamaClient:
        if self.client is not None:
            return self.client
        return OllamaClient(
            profile.normalized_base_url(),
            api_key=profile.resolved_api_key(),
            verify_ssl=profile.verify_ssl,
            timeout=profile.timeout,
        )

    def _options(self) -> dict[str, Any]:
        options: dict[str, Any] = {"temperature": self.cfg.ollama.temperature}
        if self.cfg.ollama.num_ctx > 0:
            options["num_ctx"] = self.cfg.ollama.num_ctx
        if self.cfg.ollama.max_tokens > 0:
            options["num_predict"] = self.cfg.ollama.max_tokens
        return options

    def _build_system_prompt(self, client: OllamaClient, profile: Profile, user_lang: str) -> str:
        cfg = self.cfg
        base = (cfg.ollama.system_prompt or "").strip() or DEFAULT_SYSTEM_PROMPT
        now = datetime.now().astimezone()
        lines = [
            base,
            "",
            "Runtime context:",
            f"- Current date/time: {now.strftime('%A, %d %B %Y, %H:%M %Z')}",
            f"- OS: Linux. Endpoint: {client.base_url} (model: {profile.model or '(unset)'}).",
            f"- Workspace directory: {cfg.workspace_path()}",
            f"- User's current language: {language_name(user_lang)} ({user_lang}). Reply in this language unless the user clearly switches.",
            f"- Tool policy: {cfg.tools.policy}.",
        ]
        if cfg.tools.enabled:
            lines.append(
                "- Tools are available: run_command, claude_code, open_app, open_url, get_time. Use them when the "
                "user asks you to do something on the computer. Prefer claude_code for multi-step coding work on a "
                "repository, and run_command for quick shell tasks. Some actions require the user's approval; if an "
                "action is denied, respect the decision and explain briefly. After a tool runs, summarise the result "
                "in one or two spoken sentences instead of reading long output aloud."
            )
        else:
            lines.append("- Tool use is disabled for this session; do not claim to run commands or open apps.")
        return "\n".join(lines)

    def _summarizer(self, client: OllamaClient, profile: Profile, model: str, emit: EmitFn):
        max_summary = self.cfg.context.max_summary_tokens

        async def summarize(prompt: str) -> str:
            try:
                result = await client.chat(
                    model,
                    [{"role": "user", "content": prompt}],
                    options={"temperature": 0.2, "num_predict": max_summary + 150},
                    keep_alive=self.cfg.ollama.keep_alive,
                    timeout=min(profile.timeout, 90.0),
                )
                return (result.content or "").strip()
            except OllamaError as exc:
                log.warning("Summary call failed, using extractive fallback: %s", exc)
                return ""

        return summarize

    async def _emit_token_stats(
        self,
        emit: EmitFn,
        usage: tuple[int, int] | None = None,
    ) -> None:
        stats = self.context.stats()
        if usage is not None:
            stats["last_prompt_tokens"] = usage[0]
            stats["last_eval_tokens"] = usage[1]
        await emit({"type": "token_stats", **stats})

    # ---------------------------------------------------------------- main loop
    async def handle_user_message(
        self,
        text: str,
        *,
        lang_hint: str | None = None,
        emit: EmitFn | None = None,
        confirm: ConfirmFn | None = None,
        source: str = "text",
        chat_id: str | None = None,
    ) -> str:
        emit = emit or _noop_emit
        confirm_fn = confirm or _deny_all
        cfg = self.cfg
        profile = cfg.active_profile()
        if not profile.model:
            await emit(
                {
                    "type": "error",
                    "where": "config",
                    "message": "No model is configured for the active Ollama profile. Choose a model in Settings.",
                }
            )
            return self._error_text(detect_text_language(text, lang_hint), "No model is configured for the active Ollama profile.")

        client = self._client_for(profile)
        model = profile.model
        user_text = text.strip()
        if not user_text:
            return ""
        user_lang = detect_text_language(user_text, lang_hint)
        self.context.add_user(user_text, lang=user_lang, source=source)
        await self._emit_token_stats(emit)

        tools_enabled = cfg.tools.enabled
        schemas = tool_schemas(tools_enabled)
        max_iters = max(1, int(cfg.tools.max_tool_iterations))
        summarize = self._summarizer(client, profile, model, emit)

        for iteration in range(max_iters + 1):
            compression = await self.context.compress_if_needed(summarize)
            if compression:
                await emit({"type": "compression", **compression})
                await self._emit_token_stats(emit)
                log.info(
                    "Context compressed: %s -> %s tokens (%s)",
                    compression["before"],
                    compression["after"],
                    ", ".join(compression["methods"]),
                )

            allow_tools = tools_enabled and iteration < max_iters
            system_prompt = self._build_system_prompt(client, profile, user_lang)
            messages = self.context.prompt_messages(system_prompt)

            try:
                result: ChatResult = await client.chat(
                    model,
                    messages,
                    tools=schemas if allow_tools else None,
                    options=self._options(),
                    keep_alive=cfg.ollama.keep_alive,
                    timeout=profile.timeout,
                )
            except OllamaError as exc:
                log.warning("Ollama request failed: %s", exc)
                await emit({"type": "error", "where": "ollama", "message": str(exc)})
                return self._error_text(user_lang, "I couldn't reach the language model. " + str(exc))

            if result.tool_calls and allow_tools:
                await self._run_tool_calls(result, emit, confirm_fn)
                await self._emit_token_stats(emit, (result.prompt_tokens, result.eval_tokens))
                continue

            content = (result.content or "").strip()
            if result.tool_calls and not allow_tools:
                # The model still wants tools after the iteration limit: make one
                # last tool-less call asking for a plain-text wrap-up.
                content = content or ""
            if not content:
                await emit(
                    {
                        "type": "error",
                        "where": "ollama",
                        "message": "The model returned an empty response.",
                    }
                )
                content = self._error_text(user_lang, "I didn't get a response from the model. Please try again.")
                return content

            reply_lang = detect_text_language(content, hint=user_lang)
            self.context.add_assistant(content, lang=reply_lang)
            await self._emit_token_stats(emit, (result.prompt_tokens, result.eval_tokens))
            return content

        # Unreachable: the final iteration runs without tools and returns.
        return self._error_text(user_lang, "I stopped because the task took too many steps.")

    async def _run_tool_calls(self, result: ChatResult, emit: EmitFn, confirm_fn: ConfirmFn) -> None:
        cfg = self.cfg
        calls = result.tool_calls[:12]  # defensive cap on calls per model turn
        self.context.add_assistant(result.content or "", tool_calls=calls)

        for call in calls:
            call_id = call.get("id") or f"call_{uuid.uuid4().hex[:8]}"
            fn = call.get("function", {})
            tool_name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            args: dict[str, Any] = raw_args if isinstance(raw_args, dict) else {}
            tool = get_tool(tool_name)
            base_event = {"type": "tool_call", "id": call_id, "name": tool_name or "(unknown)", "arguments": args}

            if "__invalid_json__" in args:
                await emit({**base_event, "status": "error", "ok": False, "result_preview": "Invalid JSON arguments from the model."})
                self.context.add_tool_result(tool_name or "unknown", "Error: the tool arguments were not valid JSON. Call the tool again with valid JSON.")
                continue
            if tool is None:
                await emit({**base_event, "status": "error", "ok": False, "result_preview": f"Unknown tool: {tool_name}"})
                self.context.add_tool_result(tool_name or "unknown", f"Error: unknown tool {tool_name!r}. Available tools: run_command, claude_code, open_app, open_url, get_time.")
                continue

            preview = preview_call(tool, args)
            decision = evaluate_tool(tool.name, args, tool.risk, cfg.tools.policy)

            if decision.action == "deny":
                await emit(
                    {
                        **base_event,
                        "status": "denied",
                        "ok": False,
                        "preview": preview,
                        "reason": decision.reason,
                        "result_preview": decision.reason,
                    }
                )
                self.context.add_tool_result(
                    tool.name,
                    f"{DANGEROUS_DENY_MESSAGE}\nReason: {decision.reason}. Tell the user this action was blocked and why.",
                )
                continue

            if decision.action == "confirm":
                cwd_display = str(args.get("cwd") or cfg.tools.workspace)
                request = ConfirmationRequest(
                    request_id=uuid.uuid4().hex[:10],
                    tool=tool.name,
                    title=self._confirmation_title(tool.name),
                    preview=preview,
                    reason=decision.reason,
                    risk=decision.risk,
                    cwd=cwd_display,
                )
                await emit({**base_event, "status": "awaiting_approval", "preview": preview, "risk": decision.risk, "reason": decision.reason})
                try:
                    approved = await confirm_fn(request)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # never let a broken UI callback crash the turn
                    log.warning("Confirmation callback failed: %s", exc)
                    approved = False
                if not approved:
                    await emit({**base_event, "status": "denied", "ok": False, "preview": preview, "reason": "Denied by user"})
                    self.context.add_tool_result(
                        tool.name,
                        "The user denied this action. Do not retry it; briefly acknowledge and ask what they would like instead.",
                    )
                    continue

            await emit({**base_event, "status": "running", "preview": preview, "risk": decision.risk, "reason": decision.reason})
            ctx = ToolContext(tools_cfg=cfg.tools, workspace=cfg.workspace_path())
            started = time.monotonic()
            try:
                result_obj: ToolResult = await tool.handler(args, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.exception("Tool %s crashed", tool.name)
                result_obj = ToolResult(False, f"Error: the tool crashed: {exc}")
            elapsed = time.monotonic() - started
            preview_text = result_obj.output if len(result_obj.output) <= 700 else result_obj.output[:700] + "…"
            await emit(
                {
                    **base_event,
                    "status": "done" if result_obj.ok else "error",
                    "ok": result_obj.ok,
                    "preview": preview,
                    "result_preview": preview_text,
                    "elapsed": round(elapsed, 2),
                }
            )
            self.context.add_tool_result(tool.name, result_obj.output)

    @staticmethod
    def _confirmation_title(tool_name: str) -> str:
        return {
            "run_command": "Run a shell command?",
            "claude_code": "Run Claude Code on this task?",
            "open_app": "Launch an application?",
        }.get(tool_name, "Run this action?")

    @staticmethod
    def _error_text(lang: str, english_message: str) -> str:
        if lang == "ja":
            if "reach" in english_message.lower() or "言語モデル" in english_message:
                return "言語モデルに接続できませんでした。設定で Ollama の接続を確認してください。"
            return "エラーが発生しました。もう一度お試しください。"
        return english_message
