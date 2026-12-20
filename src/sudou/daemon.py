"""The Sudou daemon: IPC server, conversation worker, voice lifecycle and approvals.

Clients (the desktop app, ``sudou ask``, scripts) connect over a Unix domain
socket and exchange newline-delimited JSON objects.  A client sends a request
object (``hello``, ``chat``, ``confirm``, ``control``, ``update_settings``,
``test_connection``, ``get_state``); the daemon answers with a full state
snapshot for that client and broadcasts events (transcripts, messages,
tool-call updates, compression events, token stats, health) to everyone.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import __version__
from .agent import Agent, ConfirmationRequest
from .audio import VoiceSession, list_input_devices
from .config import (
    Config,
    apply_settings,
    data_dir,
    default_config_path,
    env_locked_keys,
    load_config,
    public_config,
    save_config,
    socket_path as resolve_socket_path,
)
from .context import ConversationContext
from .ollama_client import OllamaClient
from .stt import WhisperSTT
from .tts import PREVIEW_TEXTS, TTSEngine, voice_catalog
from .wake import classify_confirmation, detect_text_language

log = logging.getLogger("sudou.daemon")

CLIENT_LINE_LIMIT = 1_048_576
CONFIRM_TIMEOUT = 120.0
UI_SPAWN_COOLDOWN = 20.0


@dataclass
class ChatRequest:
    chat_id: str
    text: str
    source: str = "ui"  # ui | cli | voice
    lang: str | None = None


@dataclass(eq=False)
class ClientConn:
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    role: str = "unknown"


@dataclass
class PendingConfirm:
    request: ConfirmationRequest
    future: asyncio.Future[bool]
    prompt_task: asyncio.Task[Any] | None = None


class SudouDaemon:
    def __init__(
        self,
        cfg: Config,
        config_path: str | os.PathLike[str] | None = None,
        *,
        agent: Agent | None = None,
        tts: Any | None = None,
        stt: Any | None = None,
        socket_override: str | os.PathLike[str] | None = None,
        conversation_path: str | os.PathLike[str] | None = None,
        health_check_interval: float = 180.0,
    ) -> None:
        self.cfg = cfg
        self.config_path = Path(config_path).expanduser() if config_path else default_config_path()
        self.conversation_path = (
            Path(conversation_path).expanduser()
            if conversation_path
            else data_dir() / "conversations" / "default.json"
        )
        self.socket_path = (
            Path(socket_override).expanduser() if socket_override else resolve_socket_path(cfg)
        )
        if agent is not None:
            self.agent = agent
            self.context: ConversationContext = agent.context
        else:
            self.context = ConversationContext.load(self.conversation_path, cfg.context)
            self.agent = Agent(cfg, self.context)
        self.tts = tts if tts is not None else TTSEngine(cfg.tts)
        # TTS implementations may report a live speech-loudness envelope (0..1);
        # forward it to clients for the app's particle visualisation.
        if hasattr(self.tts, "level_callback") or isinstance(self.tts, TTSEngine):
            try:
                self.tts.level_callback = self._on_tts_level
            except Exception:
                pass
        if hasattr(self.tts, "status_callback") or isinstance(self.tts, TTSEngine):
            try:
                self.tts.status_callback = self._on_tts_status_change
            except Exception:
                pass
        self.stt = stt
        self.health_check_interval = float(health_check_interval)

        self.loop: asyncio.AbstractEventLoop | None = None
        self.server: asyncio.AbstractServer | None = None
        self.clients: set[ClientConn] = set()
        self.chat_queue: asyncio.Queue[ChatRequest | None] = asyncio.Queue()
        self.worker_task: asyncio.Task[Any] | None = None
        self.health_task: asyncio.Task[Any] | None = None
        self.audio_loader_task: asyncio.Task[Any] | None = None
        self.audio: VoiceSession | None = None
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._health_checking = False
        self._stop_event = asyncio.Event()
        self._started = False

        self.agent_status = "idle"  # idle | thinking | speaking | awaiting_confirmation
        self._preview_token: object | None = None
        self.audio_status = "starting" if cfg.audio.enabled else "disabled"
        self.ollama_health: dict[str, Any] = {
            "reachable": None,
            "version": "",
            "error": None,
            "models": [],
            "base_url": cfg.active_profile().base_url,
            "checked_at": None,
        }
        self.pending_confirms: dict[str, PendingConfirm] = {}
        self.user_paused = False
        self.last_lang = "en"
        self._last_ui_spawn = 0.0

    # ================================================================== state
    def _pending_list(self) -> list[PendingConfirm]:
        return [p for p in self.pending_confirms.values() if not p.future.done()]

    def _active_pending(self) -> PendingConfirm | None:
        pending = self._pending_list()
        return pending[0] if pending else None

    def ui_count(self) -> int:
        return sum(1 for c in self.clients if c.role == "ui")

    def _status_payload(self) -> dict[str, Any]:
        return {
            "type": "status",
            "agent": self.agent_status,
            "audio": self.audio_status,
            "confirmation_pending": bool(self._pending_list()),
            "paused": self.user_paused,
        }

    def snapshot(self) -> dict[str, Any]:
        cfg = self.cfg
        pending = self._active_pending()
        return {
            "type": "state",
            "version": __version__,
            "status": {
                "agent": self.agent_status,
                "audio": self.audio_status,
                "confirmation_pending": bool(pending),
            },
            "pending_confirmation": pending.request.to_dict() if pending is not None else None,
            "paused": self.user_paused,
            "last_lang": self.last_lang,
            "config": public_config(cfg, self.config_path),
            "health": dict(self.ollama_health),
            "token_stats": self.context.stats(),
            "history": list(self.context.display),
            "tts": self.tts.status() if hasattr(self.tts, "status") else {},
            "voices": voice_catalog(),
            "ui_sessions": self.ui_count(),
        }

    def _config_event(self) -> dict[str, Any]:
        snap = self.snapshot()
        snap["type"] = "config"
        snap.pop("history", None)
        return snap

    # ============================================================== lifecycle
    async def start(self) -> None:
        if self._started:
            return
        self.loop = asyncio.get_running_loop()
        if not self.config_path.exists():
            # Make sure there is a config file on disk to edit/reload even when
            # the daemon was started programmatically rather than via `sudou init`.
            with suppress(Exception):
                save_config(self.cfg, self.config_path)
        sock = self.socket_path
        sock.parent.mkdir(parents=True, exist_ok=True)
        if sock.exists():
            live = False
            try:
                _reader, writer = await asyncio.open_unix_connection(str(sock))
                writer.close()
                with suppress(Exception):
                    await writer.wait_closed()
                live = True
            except (ConnectionRefusedError, FileNotFoundError, ConnectionError, OSError):
                live = False
            if live:
                raise RuntimeError(f"Another Sudou daemon is already listening on {sock}")
            with suppress(OSError):
                sock.unlink()

        self.server = await asyncio.start_unix_server(self._handle_client, path=str(sock), limit=CLIENT_LINE_LIMIT)
        with suppress(OSError):
            os.chmod(sock, 0o600)

        self._started = True
        self.worker_task = asyncio.create_task(self._chat_worker(), name="sudou-chat-worker")
        if self.health_check_interval > 0:
            self.health_task = asyncio.create_task(self._health_loop(), name="sudou-health")
        if self.cfg.tts.enabled and hasattr(self.tts, "prepare"):
            self._spawn_bg(self._warmup_tts(), name="sudou-tts-warmup")
        if self.cfg.audio.enabled:
            self._start_audio_loader()
        else:
            self.audio_status = "disabled"
        log.info("Sudou daemon %s listening on %s", __version__, sock)

    async def wait_closed(self) -> None:
        await self._stop_event.wait()

    def request_stop(self) -> None:
        self._stop_event.set()

    async def stop(self) -> None:
        self._stop_event.set()
        # Deny anything still waiting for approval so the worker can unwind.
        for pending in self._pending_list():
            if not pending.future.done():
                pending.future.set_result(False)

        audio = self.audio
        self.audio = None
        if audio is not None:
            with suppress(Exception):
                await asyncio.to_thread(audio.stop)

        tasks: list[asyncio.Task[Any]] = []
        if self.audio_loader_task is not None:
            tasks.append(self.audio_loader_task)
        if self.health_task is not None:
            tasks.append(self.health_task)
        tasks.extend(self._bg_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        if self.worker_task is not None:
            self.worker_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self.worker_task
            self.worker_task = None

        if hasattr(self.tts, "shutdown"):
            with suppress(Exception):
                await asyncio.to_thread(self.tts.shutdown)
        elif hasattr(self.tts, "stop"):
            with suppress(Exception):
                self.tts.stop()

        # Close connected clients *before* waiting for the server: on Python
        # 3.12 Server.wait_closed() also waits for active connection handlers,
        # which would otherwise block forever on open clients.
        for client in list(self.clients):
            self._drop_client(client)
        if self.server is not None:
            self.server.close()
            with suppress(Exception):
                await asyncio.wait_for(self.server.wait_closed(), timeout=2.0)
            self.server = None
        # Any client that connected during shutdown is dropped as well.
        for client in list(self.clients):
            self._drop_client(client)

        with suppress(Exception):
            self.save_context()
        if self.socket_path.exists():
            with suppress(OSError):
                self.socket_path.unlink()
        self._started = False
        log.info("Sudou daemon stopped")

    # ================================================================ helpers
    def _spawn_bg(self, coro: Any, name: str | None = None) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro, name=name)
        self._bg_tasks.add(task)

        def _done(t: asyncio.Task[Any]) -> None:
            self._bg_tasks.discard(t)
            if t.cancelled():
                return
            exc = t.exception()
            if exc is not None:
                log.warning("Background task %s failed: %s", t.get_name(), exc)

        task.add_done_callback(_done)
        return task

    def _schedule(self, fn: Any, *args: Any) -> None:
        """Schedule ``fn(*args)`` (an async function or coroutine factory) on the loop from any thread."""

        loop = self.loop
        if loop is None or loop.is_closed():
            return

        def _runner() -> None:
            if self._stop_event.is_set():
                return
            self._spawn_bg(fn(*args))

        try:
            loop.call_soon_threadsafe(_runner)
        except RuntimeError:
            pass

    def save_context(self) -> None:
        try:
            self.context.save(self.conversation_path)
        except Exception as exc:
            log.warning("Could not save conversation: %s", exc)

    def delete_conversation_file(self) -> list[str]:
        """Remove the persisted chat log (and any temp file); returns paths removed."""

        target = self.conversation_path
        removed: list[str] = []
        for candidate in (target, target.with_suffix(target.suffix + ".tmp")):
            try:
                if candidate.exists():
                    candidate.unlink()
                    removed.append(str(candidate))
            except OSError as exc:
                log.warning("Could not remove conversation log %s: %s", candidate, exc)
        return removed

    # ====================================================================== IPC
    async def _send(self, client: ClientConn, event: dict[str, Any]) -> bool:
        try:
            data = (json.dumps(event, ensure_ascii=False, default=str) + "\n").encode("utf-8")
            client.writer.write(data)
            await asyncio.wait_for(client.writer.drain(), timeout=3.0)
            return True
        except Exception:
            self._drop_client(client)
            return False

    def _drop_client(self, client: ClientConn) -> None:
        self.clients.discard(client)
        with suppress(Exception):
            client.writer.close()

    async def broadcast(self, event: dict[str, Any]) -> None:
        if not self.clients:
            return
        data = (json.dumps(event, ensure_ascii=False, default=str) + "\n").encode("utf-8")
        dead: list[ClientConn] = []
        for client in list(self.clients):
            try:
                client.writer.write(data)
                await asyncio.wait_for(client.writer.drain(), timeout=3.0)
            except Exception:
                dead.append(client)
        for client in dead:
            self._drop_client(client)

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        client = ClientConn(reader=reader, writer=writer)
        self.clients.add(client)
        try:
            while True:
                try:
                    line = await reader.readline()
                except (ValueError, asyncio.LimitOverrunError):
                    await self._send(client, {"type": "error", "message": "Request too large."})
                    break
                if not line:
                    break
                if len(line) > CLIENT_LINE_LIMIT:
                    await self._send(client, {"type": "error", "message": "Request too large."})
                    break
                try:
                    message = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    await self._send(client, {"type": "error", "message": "Invalid JSON request."})
                    continue
                if not isinstance(message, dict):
                    continue
                try:
                    await self._dispatch(client, message)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.exception("Error handling request %r", message.get("type"))
                    await self._send(client, {"type": "error", "message": f"Daemon error: {exc}"})
        except (ConnectionError, asyncio.IncompleteReadError, asyncio.CancelledError):
            pass
        finally:
            was_ui = client.role == "ui"
            self._drop_client(client)
            if was_ui:
                await self.broadcast({"type": "presence", "ui_sessions": self.ui_count()})

    async def _dispatch(self, client: ClientConn, message: dict[str, Any]) -> None:
        mtype = message.get("type")
        if mtype == "hello":
            role = message.get("role")
            client.role = role if role in ("ui", "cli") else "client"
            await self._send(client, self.snapshot())
            if client.role == "ui":
                await self.broadcast({"type": "presence", "ui_sessions": self.ui_count()})
            return
        if mtype == "get_state":
            await self._send(client, self.snapshot())
            return
        if mtype == "chat":
            await self._handle_chat_request(client, message)
            return
        if mtype == "confirm":
            request_id = str(message.get("request_id") or "")
            approved = self.resolve_confirmation(request_id, bool(message.get("approve")))
            if not approved:
                await self._send(
                    client,
                    {"type": "error", "message": "That confirmation request is no longer active.", "request_id": request_id},
                )
            return
        if mtype == "control":
            await self._handle_control(client, message)
            return
        if mtype == "update_settings":
            await self._handle_update_settings(client, message)
            return
        if mtype == "test_connection":
            await self._handle_test_connection(client, message)
            return
        if mtype == "preview_voice":
            # Run in the background so the same connection can still deliver a
            # stop_speaking control (Ctrl+C) while the preview is playing.
            self._spawn_bg(self._handle_preview_voice(client, message), name="sudou-voice-preview")
            return
        if mtype == "list_audio_devices":
            await self._handle_list_audio_devices(client, message)
            return
        await self._send(client, {"type": "error", "message": f"Unknown request type: {mtype!r}"})

    async def _handle_chat_request(self, client: ClientConn, message: dict[str, Any]) -> None:
        text = str(message.get("text") or "").strip()
        chat_id = str(message.get("chat_id") or uuid.uuid4().hex[:12])
        if not text:
            await self._send(client, {"type": "error", "chat_id": chat_id, "message": "Message is empty."})
            return
        pending = self._active_pending()
        if pending is not None:
            verdict = classify_confirmation(text)
            if verdict is not None:
                self.resolve_confirmation(pending.request.request_id, verdict)
                await self._send(
                    client,
                    {"type": "turn_complete", "chat_id": chat_id, "ok": True, "text": "", "resolved_confirmation": True},
                )
            else:
                await self._send(
                    client,
                    {
                        "type": "error",
                        "chat_id": chat_id,
                        "message": "A confirmation is pending. Say yes or no, or approve/deny it first.",
                    },
                )
            return
        source = message.get("source")
        if source not in ("ui", "cli", "voice"):
            source = "cli" if client.role == "cli" else "ui"
        lang = message.get("lang") if message.get("lang") in ("en", "ja") else None
        await self._enqueue_chat(ChatRequest(chat_id=chat_id, text=text, source=source, lang=lang))

    async def _enqueue_chat(self, request: ChatRequest) -> None:
        lang = detect_text_language(request.text, request.lang)
        await self.broadcast(
            {
                "type": "message",
                "id": uuid.uuid4().hex[:12],
                "chat_id": request.chat_id,
                "role": "user",
                "content": request.text,
                "lang": lang,
                "source": request.source,
                "ts": time.time(),
            }
        )
        await self.chat_queue.put(request)

    # ============================================================== controls
    async def _handle_control(self, client: ClientConn, message: dict[str, Any]) -> None:
        action = message.get("action")
        if action == "pause":
            self.user_paused = True
            log.info("Listening paused by user")
            if self.audio is not None:
                self.audio.pause()
                self.audio_status = "paused"
            elif self.cfg.audio.enabled and not self._stop_event.is_set():
                self.audio_status = "paused"
            await self.broadcast(self._status_payload())
            return
        if action == "resume":
            self.user_paused = False
            log.info("Listening resumed by user")
            if self.audio is not None:
                self.audio.resume()
                self.audio_status = "listening"
            elif self.cfg.audio.enabled and not self._stop_event.is_set():
                self._start_audio_loader()
            else:
                self.audio_status = "disabled"
            await self.broadcast(self._status_payload())
            return
        if action == "clear_history":
            if self.agent_status != "idle" or self._pending_list():
                await self._send(
                    client,
                    {
                        "type": "error",
                        "where": "history",
                        "message": "Wait until Sudou finishes the current turn before deleting chat history.",
                    },
                )
                return
            self.context.clear()
            removed = self.delete_conversation_file()
            log.info("Chat history deleted (%d log file(s) removed)", len(removed))
            await self.broadcast({"type": "history_cleared", "removed_files": removed})
            await self.broadcast({"type": "token_stats", **self.context.stats()})
            return
        if action == "reload_config":
            new_cfg = load_config(self.config_path) if self.config_path.exists() else copy.deepcopy(self.cfg)
            await self._apply_config(new_cfg, save=False)
            return
        if action == "stop_speaking":
            await self._stop_speech()
            return
        if action == "toggle_listening":
            if self.agent_status == "speaking":
                await self._stop_speech()
                return
            if (
                self.agent_status != "idle"
                or self.user_paused
                or not self.cfg.audio.enabled
                or self.audio_status not in ("listening", "awake")
            ):
                return
            audio = self.audio
            if audio is None or not hasattr(audio, "toggle_listening"):
                return
            try:
                target = audio.toggle_listening()
            except Exception:
                log.debug("Error toggling listening mode", exc_info=True)
                return
            if target not in ("listening", "awake"):
                return
            log.info("Listening mode toggled manually (%s)", target)
            self.audio_status = target
            await self.broadcast(self._status_payload())
            return
        if action == "show_ui":
            await self._maybe_autostart_ui("manual", force=True)
            return
        await self._send(client, {"type": "error", "message": f"Unknown control action: {action!r}"})

    async def _stop_speech(self) -> bool:
        stopped = False
        if hasattr(self.tts, "stop"):
            try:
                stopped = bool(self.tts.stop())
            except Exception:
                log.debug("Error stopping speech", exc_info=True)
        if stopped:
            log.info("Speech stopped by user")
        if hasattr(self.tts, "status"):
            with suppress(Exception):
                await self.broadcast({"type": "tts_status", **self.tts.status()})
        return stopped

    async def _handle_update_settings(self, client: ClientConn, message: dict[str, Any]) -> None:
        patch = message.get("settings")
        if not isinstance(patch, dict):
            await self._send(client, {"type": "error", "message": "settings must be an object."})
            return
        new_cfg = copy.deepcopy(self.cfg)
        try:
            apply_settings(new_cfg, patch, env_locked=env_locked_keys())
        except Exception as exc:
            await self._send(client, {"type": "error", "message": f"Could not apply settings: {exc}"})
            return
        await self._apply_config(new_cfg, save=True)
        await self._send(client, {"type": "settings_saved", "ok": True, "config": public_config(self.cfg, self.config_path)})

    async def _apply_config(self, new_cfg: Config, *, save: bool) -> None:
        old_cfg = self.cfg
        if save:
            try:
                save_config(new_cfg, self.config_path)
            except Exception as exc:
                log.warning("Could not write config: %s", exc)
                await self.broadcast({"type": "error", "where": "config", "message": f"Could not save settings: {exc}"})
                return
        self.cfg = new_cfg
        if hasattr(self.agent, "cfg"):
            self.agent.cfg = new_cfg
        self.context.cfg = new_cfg.context
        if hasattr(self.tts, "cfg"):
            self.tts.cfg = new_cfg.tts
        if self.audio is not None:
            self.audio.cfg = new_cfg

        # Settings that are baked into the capture/segmenter/Whisper setup need a
        # pipeline restart; others (language hint, wake words, voices, timing
        # windows) are read live from the shared config object.
        stt_changed = any(
            getattr(old_cfg.stt, key) != getattr(new_cfg.stt, key)
            for key in (
                "wake_model",
                "command_model",
                "command_model_ja",
                "device",
                "compute_type",
                "cpu_threads",
                "language",
                "wake_prompt",
                "wake_prompt_ja",
            )
        )
        pipeline_changed = any(
            getattr(old_cfg.audio, key) != getattr(new_cfg.audio, key)
            for key in ("input_device", "backend", "vad_threshold", "end_silence_ms", "max_utterance_seconds", "min_utterance_ms")
        ) or any(
            getattr(old_cfg.stt, key) != getattr(new_cfg.stt, key)
            for key in ("wake_beam_size", "command_beam_size")
        )
        if stt_changed:
            self.stt = None  # reload Whisper with the new model/device settings

        if not new_cfg.audio.enabled:
            audio = self.audio
            self.audio = None
            if audio is not None:
                with suppress(Exception):
                    await asyncio.to_thread(audio.stop)
            self.audio_status = "disabled"
        elif self._started and (pipeline_changed or stt_changed or self.audio is None):
            audio = self.audio
            self.audio = None
            if audio is not None:
                with suppress(Exception):
                    await asyncio.to_thread(audio.stop)
            self.audio_status = "starting"
            self._start_audio_loader()

        if new_cfg.tts.enabled and hasattr(self.tts, "prepare"):
            self._spawn_bg(self._warmup_tts(), name="sudou-tts-warmup")
        elif not new_cfg.tts.enabled and hasattr(self.tts, "stop"):
            with suppress(Exception):
                self.tts.stop()

        await self.broadcast(self._config_event())
        await self.broadcast({"type": "status", **self._status_payload()})
        await self._spawn_bg_health_check()

    async def _handle_test_connection(self, client: ClientConn, message: dict[str, Any]) -> None:
        request_id = message.get("request_id")
        profile = self.cfg.active_profile()
        base_url = str(message.get("base_url") or profile.base_url).strip() or profile.base_url
        typed_key = message.get("api_key")
        same_endpoint = base_url.rstrip("/") == profile.base_url.rstrip("/")
        if isinstance(typed_key, str) and typed_key.strip():
            api_key = typed_key.strip()
        elif same_endpoint:
            api_key = profile.resolved_api_key()
        else:
            # For a not-yet-saved profile, honour the API-key environment variable
            # (e.g. OLLAMA_API_KEY) so remote/cloud endpoints can be tested before saving.
            env_name = message.get("api_key_env")
            api_key = os.environ.get(str(env_name), "") if env_name else ""
        verify_ssl = message.get("verify_ssl")
        verify_ssl = verify_ssl if isinstance(verify_ssl, bool) else profile.verify_ssl
        try:
            timeout = float(message.get("timeout") or 20.0)
        except (TypeError, ValueError):
            timeout = 20.0
        timeout = max(3.0, min(timeout, 30.0))
        probe = OllamaClient(base_url, api_key=api_key, verify_ssl=verify_ssl, timeout=timeout)
        result = await probe.test_connection()
        await self._send(client, {"type": "connection_test", "request_id": request_id, **result})

    async def _handle_list_audio_devices(self, client: ClientConn, message: dict[str, Any]) -> None:
        """Enumerate PortAudio inputs for the Settings microphone picker."""

        devices = await asyncio.to_thread(list_input_devices)
        await self._send(
            client,
            {"type": "audio_devices", "request_id": message.get("request_id"), "devices": devices},
        )

    async def _handle_preview_voice(self, client: ClientConn, message: dict[str, Any]) -> None:
        """Play a short sample with a specific Kokoro voice without changing settings."""

        request_id = message.get("request_id")
        voice = str(message.get("voice") or "").strip()
        lang = "ja" if message.get("lang") == "ja" else "en"
        base_reply = {"type": "voice_preview_result", "request_id": request_id, "voice": voice, "lang": lang}
        if not (self.cfg.tts.enabled and self.cfg.tts.engine != "none" and hasattr(self.tts, "speak")):
            await self._send(client, {**base_reply, "ok": False, "error": "Spoken replies (TTS) are disabled."})
            return
        if self._active_pending() is not None or self.agent_status != "idle":
            await self._send(client, {**base_reply, "ok": False, "error": "Sudou is busy — try the preview again in a moment."})
            return
        text = PREVIEW_TEXTS.get(lang, PREVIEW_TEXTS["en"])
        token = object()
        self._preview_token = token
        if self.audio is not None:
            self.audio.set_muted(True)
        await self._set_agent_status("speaking")
        if self._preview_token is not token:
            # A chat turn pre-empted the preview while the status was being
            # broadcast; leave all agent/mute state to that turn.
            await self._send(client, {**base_reply, "ok": False, "error": "Sudou is busy — try the preview again in a moment."})
            return
        ok = False
        error: str | None = None
        owned = False
        preview_spoken = False
        try:
            try:
                ok = bool(await self.tts.speak(text, lang, voice=voice))
            except TypeError:
                # Test doubles / custom TTS engines may not accept the voice kwarg.
                ok = bool(await self.tts.speak(text, lang))
            preview_spoken = ok or bool(getattr(self.tts, "last_stopped", False))
            if not ok:
                error = getattr(self.tts, "last_error", None) or "Could not play the preview."
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("Voice preview failed: %s", exc)
            error = str(exc)
            ok = False
        finally:
            if self._preview_token is token and preview_spoken:
                await self._wait_post_speech_buffer()
            owned = self._preview_token is token
            if owned:
                self._preview_token = None
                if self.audio is not None and self.cfg.audio.enabled and not self.user_paused:
                    self.audio.set_muted(False, "conversation")
                await self._set_agent_status("idle")
        stopped = False
        if not owned:
            # A chat turn pre-empted the preview; treat it as interrupted.
            ok = False
            error = None
            stopped = True
        elif not ok and bool(getattr(self.tts, "last_stopped", False)):
            error = None
            stopped = True
        result = {**base_reply, "ok": ok, "error": error}
        if stopped:
            result["stopped"] = True
        await self._send(client, result)

    # ============================================================ confirmations
    def resolve_confirmation(self, request_id: str, approve: bool) -> bool:
        pending = self.pending_confirms.get(request_id)
        if pending is None or pending.future.done():
            return False
        pending.future.set_result(bool(approve))
        return True

    async def _request_confirmation(self, request: ConfirmationRequest) -> bool:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        pending = PendingConfirm(request=request, future=future)
        self.pending_confirms[request.request_id] = pending
        await self._set_agent_status("awaiting_confirmation")
        await self.broadcast({"type": "confirm_request", **request.to_dict()})
        self._spawn_bg(self._maybe_autostart_ui("confirm"), name="sudou-ui-autostart")
        pending.prompt_task = self._spawn_bg(self._confirmation_prompt(pending, reask=False), name="sudou-confirm-prompt")
        approved = False
        try:
            approved = await asyncio.wait_for(future, timeout=CONFIRM_TIMEOUT)
        except asyncio.TimeoutError:
            approved = False
            await self.broadcast(
                {"type": "error", "where": "confirm", "message": "Confirmation timed out; the action was denied."}
            )
        finally:
            self.pending_confirms.pop(request.request_id, None)
            prompt_task = pending.prompt_task
            if prompt_task is not None and not prompt_task.done():
                if hasattr(self.tts, "stop"):
                    with suppress(Exception):
                        self.tts.stop()
                prompt_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await prompt_task
            if self.audio is not None:
                self.audio.set_muted(True)
            await self.broadcast(
                {"type": "confirm_resolved", "request_id": request.request_id, "approved": bool(approved)}
            )
            await self._set_agent_status("thinking")
        return bool(approved)

    async def _confirmation_prompt(self, pending: PendingConfirm, *, reask: bool) -> None:
        request = pending.request
        lang = self.last_lang if self.last_lang in ("en", "ja") else "en"
        tts_enabled = bool(
            self.cfg.tts.enabled and self.cfg.tts.engine != "none" and hasattr(self.tts, "speak")
        )
        if self.audio is not None:
            self.audio.set_muted(True)
        if tts_enabled:
            if reask:
                text = (
                    "Please say yes or no. You can also use the app."
                    if lang == "en"
                    else "はい、またはいいえで答えてください。アプリでも承認できます。"
                )
            else:
                preview = request.preview
                if lang == "ja":
                    text = (
                        f"実行してもいいですか。{preview}。はい、またはいいえと言ってください。"
                        if len(preview) <= 120
                        else "実行には承認が必要です。アプリで承認してください。"
                    )
                else:
                    text = (
                        f"May I run this? {preview}. Say yes or no, or use the app."
                        if len(preview) <= 120
                        else "I need your approval in the app to run this action."
                    )
            prompt_spoken = False
            try:
                prompt_spoken = bool(await self.tts.speak(text, lang)) or bool(
                    getattr(self.tts, "last_stopped", False)
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("Confirmation prompt speech failed: %s", exc)
            if prompt_spoken:
                await self._wait_post_speech_buffer()
        if (
            self.pending_confirms.get(request.request_id) is pending
            and not pending.future.done()
            and not self.user_paused
        ):
            if self.audio is not None:
                self.audio.set_muted(False, "confirm")

    # ============================================================ health checks
    async def _spawn_bg_health_check(self) -> None:
        self._spawn_bg(self._run_health_check(), name="sudou-health-check")

    async def _run_health_check(self) -> None:
        if self._health_checking:
            return
        self._health_checking = True
        try:
            profile = self.cfg.active_profile()
            probe = OllamaClient(
                profile.normalized_base_url(),
                api_key=profile.resolved_api_key(),
                verify_ssl=profile.verify_ssl,
                timeout=min(profile.timeout, 15.0),
            )
            result = await probe.test_connection()
            self.ollama_health = {
                "reachable": bool(result.get("ok")),
                "version": str(result.get("version") or ""),
                "error": result.get("error") or result.get("warning"),
                "models": list(result.get("models") or []),
                "base_url": profile.base_url,
                "checked_at": time.time(),
            }
            await self.broadcast({"type": "health", **self.ollama_health})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("Health check failed: %s", exc)
        finally:
            self._health_checking = False

    async def _health_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                await self._run_health_check()
                await asyncio.sleep(self.health_check_interval)
        except asyncio.CancelledError:
            raise

    # ================================================================== status
    async def _set_agent_status(self, status: str) -> None:
        if self.agent_status == status:
            return
        self.agent_status = status
        await self.broadcast(self._status_payload())

    # ==================================================================== audio
    def _start_audio_loader(self) -> None:
        if self.audio_loader_task is not None and not self.audio_loader_task.done():
            return
        self.audio_status = "starting"
        self.audio_loader_task = asyncio.create_task(self._load_and_start_audio(), name="sudou-audio-loader")

    async def _load_and_start_audio(self) -> None:
        try:
            await self.broadcast(self._status_payload())
            stt = self.stt
            if stt is None:
                stt = WhisperSTT(self.cfg.stt, data_dir() / "models" / "whisper")
                await asyncio.to_thread(stt.load)
                self.stt = stt
            if self._stop_event.is_set() or not self.cfg.audio.enabled:
                return
            session = VoiceSession(
                self.cfg,
                stt,
                on_status=self._audio_status_cb,
                on_wake=self._audio_wake_cb,
                on_command=self._audio_command_cb,
                on_error=self._audio_error_cb,
                on_heard=self._audio_heard_cb,
                on_level=self._audio_level_cb,
            )
            self.audio = session
            session.start()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("Failed to start voice session")
            self.audio_status = "error"
            await self.broadcast(
                {
                    "type": "error",
                    "where": "audio",
                    "message": f"Voice assistant unavailable: {exc}. Text chat and the desktop app still work.",
                }
            )
            await self.broadcast(self._status_payload())

    def _audio_status_cb(self, status: str) -> None:
        self._schedule(self._handle_audio_status, status)

    def _audio_wake_cb(self, lang: str) -> None:
        self._schedule(self._handle_audio_wake, lang)

    def _audio_command_cb(self, text: str, lang: str) -> None:
        self._schedule(self._handle_audio_command, text, lang)

    def _audio_error_cb(self, message: str) -> None:
        self._schedule(self._handle_audio_error, message)

    def _audio_heard_cb(self, text: str, lang: str) -> None:
        self._schedule(self._handle_audio_heard, text, lang)

    def _audio_level_cb(self, level: float) -> None:
        self._schedule(self._handle_input_level, level)

    async def _handle_input_level(self, level: float) -> None:
        try:
            value = max(0.0, min(1.0, float(level)))
        except (TypeError, ValueError):
            return
        await self.broadcast({"type": "input_level", "level": value, "ts": time.time()})

    async def _handle_audio_heard(self, text: str, lang: str) -> None:
        if not self.cfg.audio.debug_hear_all:
            return
        await self.broadcast({"type": "heard", "text": text, "lang": lang, "ts": time.time()})

    def _on_tts_level(self, level: float) -> None:
        """Called by TTSEngine during playback (daemon event loop thread)."""

        self._schedule(self._handle_voice_level, float(level))

    async def _handle_voice_level(self, level: float) -> None:
        await self.broadcast({"type": "voice_level", "level": max(0.0, min(1.0, level)), "ts": time.time()})

    def _on_tts_status_change(self) -> None:
        """Called by TTSEngine when an utterance starts or stops (any thread)."""

        self._schedule(self._broadcast_tts_status)

    async def _broadcast_tts_status(self) -> None:
        if not hasattr(self.tts, "status"):
            return
        with suppress(Exception):
            await self.broadcast({"type": "tts_status", **self.tts.status()})

    async def _handle_audio_status(self, status: str) -> None:
        self.audio_status = status
        if status == "paused":
            self.user_paused = True
        await self.broadcast(self._status_payload())

    async def _handle_audio_error(self, message: str) -> None:
        self.audio_status = "error"
        await self.broadcast({"type": "error", "where": "audio", "message": message})
        await self.broadcast(self._status_payload())

    async def _handle_audio_wake(self, lang: str) -> None:
        lang = lang if lang in ("en", "ja") else "en"
        self.last_lang = lang
        await self.broadcast({"type": "wake", "lang": lang, "ts": time.time()})
        if self.cfg.tts.chime and self.cfg.tts.enabled and hasattr(self.tts, "play_chime"):
            self._spawn_bg(self.tts.play_chime(), name="sudou-chime")
        self._spawn_bg(self._maybe_autostart_ui("wake"), name="sudou-ui-autostart")

    async def _handle_audio_command(self, text: str, lang: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        if lang not in ("en", "ja"):
            lang = detect_text_language(text)
        pending = self._active_pending()
        if pending is not None:
            await self.broadcast(
                {"type": "transcript", "text": text, "lang": lang, "source": "voice", "final": True, "ts": time.time()}
            )
            verdict = classify_confirmation(text)
            if verdict is None:
                self._spawn_bg(self._confirmation_prompt(pending, reask=True), name="sudou-confirm-prompt")
            else:
                self.resolve_confirmation(pending.request.request_id, verdict)
            return
        await self.broadcast(
            {"type": "transcript", "text": text, "lang": lang, "source": "voice", "final": True, "ts": time.time()}
        )
        await self._enqueue_chat(
            ChatRequest(chat_id=uuid.uuid4().hex[:12], text=text, source="voice", lang=lang)
        )

    async def _maybe_autostart_ui(self, reason: str, *, force: bool = False) -> None:
        if not force:
            if not self.cfg.ui.autostart or os.environ.get("SUDOU_NO_UI"):
                return
            if reason == "wake" and not self.cfg.ui.open_on_wake:
                return
        if self.ui_count() > 0:
            return
        now = time.monotonic()
        if not force and now - self._last_ui_spawn < UI_SPAWN_COOLDOWN:
            return
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            log.debug("No graphical session detected; not autostarting the desktop app")
            return
        self._last_ui_spawn = now
        cmd = [sys.executable, "-m", "sudou", "app", "--attach", "--socket", str(self.socket_path)]
        try:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                env=os.environ.copy(),
            )
            log.info("Launched desktop app (%s)", reason)
        except Exception as exc:
            log.debug("Could not launch desktop app: %s", exc)

    # ============================================================== agent turns
    async def _on_agent_event(self, event: dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "compression":
            self.save_context()
        if etype == "error" and event.get("where") == "ollama":
            self.ollama_health = {**self.ollama_health, "reachable": False, "error": event.get("message")}
            await self.broadcast({"type": "health", **self.ollama_health})
            self._spawn_bg(self._run_health_check(), name="sudou-health-check")
        await self.broadcast(event)

    async def _chat_worker(self) -> None:
        try:
            while True:
                request = await self.chat_queue.get()
                if request is None:
                    break
                await self._process_chat(request)
        except asyncio.CancelledError:
            raise

    def _post_speech_buffer_seconds(self) -> float:
        if self.audio is None or not self.cfg.audio.enabled or self.user_paused:
            return 0.0
        try:
            ms = float(getattr(self.cfg.audio, "post_speech_buffer_ms", 1000))
        except (TypeError, ValueError):
            ms = 1000.0
        return max(0.0, min(ms / 1000.0, 5.0))

    async def _wait_post_speech_buffer(self) -> None:
        """Keep the microphone muted/draining after speech before reopening it.

        This lets the TTS output buffer, speaker tail and room echo decay so the
        end of Sudou's own reply is never captured as the next voice command.
        """

        delay = self._post_speech_buffer_seconds()
        if delay <= 0:
            return
        log.debug("Post-speech buffer: keeping microphone muted for %.2fs", delay)
        await asyncio.sleep(delay)

    async def _process_chat(self, request: ChatRequest) -> None:
        # Starting a chat turn pre-empts any voice preview still playing in the
        # background; invalidate its ownership token so its cleanup cannot reset
        # our agent status or unmute the microphone mid-turn.
        if self._preview_token is not None:
            self._preview_token = None
            if hasattr(self.tts, "stop"):
                with suppress(Exception):
                    self.tts.stop()
        if self.audio is not None:
            self.audio.set_muted(True)
        await self._set_agent_status("thinking")
        reply = ""
        ok = False
        try:
            reply = await self.agent.handle_user_message(
                request.text,
                lang_hint=request.lang,
                emit=self._on_agent_event,
                confirm=self._request_confirmation,
                source=request.source,
                chat_id=request.chat_id,
            )
            ok = bool(reply)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("Agent turn failed")
            await self.broadcast({"type": "error", "where": "agent", "message": f"Agent error: {exc}"})

        reply_lang = detect_text_language(reply, hint=request.lang) if reply else (request.lang or self.last_lang)
        played_speech = False
        if reply:
            self.last_lang = reply_lang
            if request.source != "cli" and self.cfg.tts.enabled and self.cfg.tts.engine != "none":
                await self._set_agent_status("speaking")
                if self.audio is not None:
                    self.audio.set_muted(True)
                try:
                    spoke = bool(await self.tts.speak(reply, reply_lang))
                    played_speech = spoke or bool(getattr(self.tts, "last_stopped", False))
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    log.warning("TTS failed: %s", exc)
            await self.broadcast(
                {
                    "type": "message",
                    "id": uuid.uuid4().hex[:12],
                    "chat_id": request.chat_id,
                    "role": "assistant",
                    "content": reply,
                    "lang": reply_lang,
                    "ts": time.time(),
                }
            )

        self.save_context()
        if played_speech:
            # Keep the microphone muted and draining through the audio tail and
            # room echo so Sudou's own final words never become a voice command.
            await self._wait_post_speech_buffer()
        # Re-open the microphone for a follow-up unless the user paused us, then
        # report idle so the UI only shows Listening… once the buffer has passed.
        if self.audio is not None and self.cfg.audio.enabled and not self.user_paused:
            self.audio.set_muted(False, "conversation")
        await self._set_agent_status("idle")
        await self.broadcast(
            {
                "type": "turn_complete",
                "chat_id": request.chat_id,
                "ok": ok,
                "text": reply,
                "lang": reply_lang,
            }
        )

    async def _warmup_tts(self) -> None:
        if not hasattr(self.tts, "prepare"):
            return
        try:
            await self.tts.prepare()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("TTS warm-up failed: %s", exc)
        if hasattr(self.tts, "last_error"):
            await self.broadcast({"type": "tts_status", **self.tts.status()})
