import asyncio
import json
import shutil
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from sudou.agent import ConfirmationRequest
from sudou.config import Config, load_config
from sudou.context import ConversationContext
from sudou.daemon import SudouDaemon


class FakeAgent:
    def __init__(self, cfg: Config, context: ConversationContext) -> None:
        self.cfg = cfg
        self.context = context
        self.mode = "reply"
        self.reply = "Hello from fake"
        self.calls = []

    async def handle_user_message(self, text, *, lang_hint=None, emit=None, confirm=None, source="text", chat_id=None):
        self.calls.append({"text": text, "lang_hint": lang_hint, "source": source, "chat_id": chat_id})
        self.context.add_user(text, lang=lang_hint or "en", source=source)
        if emit:
            await emit({"type": "token_stats", **self.context.stats()})
        if self.mode == "raise":
            raise RuntimeError("agent exploded")
        if self.mode == "confirm":
            request = ConfirmationRequest(
                request_id=uuid.uuid4().hex[:10],
                tool="run_command",
                title="Run a shell command?",
                preview="$ echo hi",
                reason="test confirmation",
                risk="medium",
            )
            approved = await confirm(request)
            reply = "approved" if approved else "denied"
        else:
            reply = self.reply
        self.context.add_assistant(reply, lang=lang_hint or "en")
        return reply


class FakeTTS:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.spoken = []
        self.previews = []
        self.chimes = 0
        self.stopped = False
        self.speaking = False
        self.last_stopped = False
        self.hold: asyncio.Event | None = None  # set to keep speak() "playing"
        self.prepared = False
        self.last_error = None
        self.status_callback = None  # wired by SudouDaemon to broadcast tts_status

    def status(self):
        return {"enabled": True, "ready": True, "engine": "fake", "speaking": self.speaking, "error": None}

    async def prepare(self):
        self.prepared = True
        return True

    async def speak(self, text, lang="en", voice=None):
        self.spoken.append((text, lang))
        if voice:
            self.previews.append((voice, lang, text))
        self.speaking = True
        self.last_stopped = False
        try:
            hold = self.hold
            if hold is not None:
                await hold.wait()
        finally:
            self.speaking = False
        return not self.last_stopped

    def stop(self):
        self.stopped = True
        was_speaking = self.speaking
        if was_speaking:
            self.last_stopped = True
            if self.hold is not None:
                self.hold.set()
        self.speaking = False
        return was_speaking

    async def play_chime(self):
        self.chimes += 1


class FakeAudio:
    """Minimal VoiceSession stand-in for manual listening toggles and mute tracking."""

    def __init__(self) -> None:
        self.toggles = 0
        self._mode = "wake"
        self.muted = False
        self.mute_calls: list[tuple[bool, str | None]] = []

    def toggle_listening(self) -> str:
        self.toggles += 1
        if self._mode == "wake":
            self._mode = "await"
            return "awake"
        self._mode = "wake"
        return "listening"

    def set_muted(self, muted: bool, mode: str | None = None) -> None:
        self.muted = bool(muted)
        self.mute_calls.append((bool(muted), mode))

    def stop(self) -> None:
        pass


class AsyncClient:
    def __init__(self, reader, writer):
        self.reader = reader
        self.writer = writer

    @classmethod
    async def connect(cls, socket_path, role="ui"):
        reader, writer = await asyncio.open_unix_connection(str(socket_path))
        client = cls(reader, writer)
        await client.send({"type": "hello", "role": role})
        return client

    async def send(self, obj):
        self.writer.write((json.dumps(obj) + "\n").encode("utf-8"))
        await self.writer.drain()

    async def recv(self, timeout=3.0):
        line = await asyncio.wait_for(self.reader.readline(), timeout=timeout)
        if not line:
            raise ConnectionError("daemon closed the connection")
        return json.loads(line.decode("utf-8"))

    async def until(self, predicate, timeout=4.0, collect=None):
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise AssertionError("Timed out waiting for matching event")
            event = await self.recv(timeout=remaining)
            if collect is not None:
                collect.append(event)
            if predicate(event):
                return event

    async def close(self):
        self.writer.close()
        try:
            await self.writer.wait_closed()
        except Exception:
            pass


@asynccontextmanager
async def running_daemon(tmp_path, monkeypatch, agent_mode="reply"):
    monkeypatch.setenv("SUDOU_NO_UI", "1")
    cfg = Config()
    cfg.audio.enabled = False
    cfg.audio.followup_seconds = 1.0
    cfg.tts.enabled = True
    cfg.tts.engine = "kokoro"
    cfg.ollama.profiles[0].model = "fake-model"
    cfg.context.max_tokens = 4096
    context = ConversationContext(cfg.context)
    agent = FakeAgent(cfg, context)
    agent.mode = agent_mode
    tts = FakeTTS(cfg)
    sockdir = tempfile.mkdtemp(prefix="sd-", dir="/tmp")
    sock_path = Path(sockdir) / "s.sock"
    cfg_path = tmp_path / "config.toml"
    conv_path = tmp_path / "conv" / "default.json"
    daemon = SudouDaemon(
        cfg,
        cfg_path,
        agent=agent,
        tts=tts,
        socket_override=sock_path,
        conversation_path=conv_path,
        health_check_interval=0,
    )
    await daemon.start()
    try:
        yield SimpleNamespace(
            daemon=daemon,
            agent=agent,
            tts=tts,
            socket=sock_path,
            config_path=cfg_path,
            conv_path=conv_path,
            context=context,
        )
    finally:
        await daemon.stop()
        shutil.rmtree(sockdir, ignore_errors=True)


def test_hello_chat_flow_and_persistence(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            state = await client.recv()
            assert state["type"] == "state"
            assert state["version"]
            assert state["config"]["profile"]["model"] == "fake-model"
            assert state["token_stats"]["budget"] == 4096
            assert state["history"] == []
            assert state["status"] == {"agent": "idle", "audio": "disabled", "confirmation_pending": False}

            await client.send({"type": "chat", "text": "Hi Sudou", "chat_id": "c1", "source": "ui"})
            collected = []
            done = await client.until(lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "c1", collect=collected)
            assert done["ok"] is True
            assert done["text"] == "Hello from fake"

            user_msgs = [e for e in collected if e["type"] == "message" and e["role"] == "user"]
            assistant_msgs = [e for e in collected if e["type"] == "message" and e["role"] == "assistant"]
            assert len(user_msgs) == 1 and user_msgs[0]["content"] == "Hi Sudou" and user_msgs[0]["chat_id"] == "c1"
            assert len(assistant_msgs) == 1 and assistant_msgs[0]["content"] == "Hello from fake"
            assert any(e["type"] == "status" and e.get("agent") == "thinking" for e in collected)
            assert any(e["type"] == "token_stats" for e in collected)
            assert any(e["type"] == "status" and e.get("agent") == "idle" for e in collected)
            assert env.tts.spoken == [("Hello from fake", "en")]
            assert env.agent.calls[0]["source"] == "ui"
            assert env.daemon.agent_status == "idle"
            # Conversation persisted to disk.
            assert env.conv_path.exists()
            saved = json.loads(env.conv_path.read_text(encoding="utf-8"))
            assert saved["display"][-1]["content"] == "Hello from fake"
            await client.close()

    asyncio.run(scenario())


def test_japanese_reply_uses_japanese_voice_and_cli_source_does_not_speak(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            env.agent.reply = "こんにちは、スドウです。"
            ui = await AsyncClient.connect(env.socket, "ui")
            await ui.recv()  # state
            cli = await AsyncClient.connect(env.socket, "cli")
            await cli.recv()

            await ui.send({"type": "chat", "text": "こんにちは", "chat_id": "jp", "source": "ui"})
            collected = []
            done = await ui.until(lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "jp", collect=collected)
            assert done["lang"] == "ja"
            assert env.tts.spoken[-1] == ("こんにちは、スドウです。", "ja")
            assistant = [e for e in collected if e["type"] == "message" and e["role"] == "assistant"][0]
            assert assistant["lang"] == "ja"
            # The CLI client receives the same broadcast events.
            assert any(e.get("type") == "message" for e in collected)

            spoken_before = len(env.tts.spoken)
            await cli.send({"type": "chat", "text": "hello from cli", "chat_id": "cli1", "source": "cli"})
            await cli.until(lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "cli1")
            assert len(env.tts.spoken) == spoken_before  # CLI replies are not spoken
            await cli.close()
            await ui.close()

    asyncio.run(scenario())


def test_confirmation_approve_via_ipc(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch, agent_mode="confirm") as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            await client.send({"type": "chat", "text": "run echo hi", "chat_id": "c2", "source": "ui"})
            confirm = await client.until(lambda e: e.get("type") == "confirm_request")
            assert confirm["preview"] == "$ echo hi"
            assert confirm["title"] == "Run a shell command?"
            assert confirm["risk"] == "medium"
            assert env.daemon.agent_status == "awaiting_confirmation"

            await client.send({"type": "confirm", "request_id": confirm["request_id"], "approve": True})
            collected = []
            done = await client.until(lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "c2", collect=collected)
            assert done["ok"] is True and done["text"] == "approved"
            resolved = [e for e in collected if e["type"] == "confirm_resolved"]
            assert resolved and resolved[0]["approved"] is True
            assert any(e["type"] == "confirm_request" and e["request_id"] == confirm["request_id"] for e in collected) is False
            assert env.daemon.agent_status == "idle"
            assert env.tts.spoken[-1] == ("approved", "en")
            # Answering after the request is resolved returns an error, not a crash.
            await client.send({"type": "confirm", "request_id": confirm["request_id"], "approve": False})
            error = await client.until(lambda e: e.get("type") == "error")
            assert "no longer active" in error["message"]
            await client.close()

    asyncio.run(scenario())


def test_voice_style_confirmation_yes_no_and_unclear_reply(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch, agent_mode="confirm") as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            await client.send({"type": "chat", "text": "run echo hi", "chat_id": "c3", "source": "ui"})
            confirm = await client.until(lambda e: e.get("type") == "confirm_request")

            # Unclear reply: gets an error for that chat id and leaves the request pending.
            await client.send({"type": "chat", "text": "maybe later", "chat_id": "vc0"})
            err = await client.until(lambda e: e.get("type") == "error" and e.get("chat_id") == "vc0")
            assert "confirmation is pending" in err["message"]
            assert len(env.agent.calls) == 1  # unclear text was not queued as a new chat

            # A fresh UI connecting while a confirmation is pending sees it in state.
            watcher = await AsyncClient.connect(env.socket, "ui")
            state = await watcher.recv()
            assert state["pending_confirmation"]["request_id"] == confirm["request_id"]
            await watcher.close()

            # A yes/no style chat message resolves the pending confirmation without entering the chat queue.
            await client.send({"type": "chat", "text": "yes please", "chat_id": "vc1"})
            collected = []
            done = await client.until(lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "c3", collect=collected)
            assert done["text"] == "approved"
            ack = [e for e in collected if e.get("type") == "turn_complete" and e.get("chat_id") == "vc1"]
            assert ack and ack[0]["resolved_confirmation"] is True
            assert len(env.agent.calls) == 1
            assert not any(e.get("type") == "message" and e.get("role") == "user" for e in collected)

            # Deny path via spoken-style "no" on a second request.
            await client.send({"type": "chat", "text": "run echo hi again", "chat_id": "c4", "source": "ui"})
            confirm2 = await client.until(lambda e: e.get("type") == "confirm_request")
            await client.send({"type": "chat", "text": "no", "chat_id": "vc2"})
            done2 = await client.until(lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "c4")
            assert confirm2["request_id"] != confirm["request_id"]
            assert done2["text"] == "denied"
            assert env.tts.spoken[-1] == ("denied", "en")
            await client.close()

    asyncio.run(scenario())


def test_update_settings_persists_applies_and_hides_secret(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            await client.send(
                {
                    "type": "update_settings",
                    "settings": {
                        "profile_name": "remote",
                        "base_url": "https://ollama.example.com",
                        "model": "qwen3:32b",
                        "api_key": "top-secret-key",
                        "verify_ssl": False,
                        "timeout": 90,
                        "policy": "auto",
                        "temperature": 0.25,
                        "context_max_tokens": 12288,
                        "system_prompt": "Be very terse.",
                        "tts_voice_ja": "jf_alpha",
                        "followup_seconds": 5,
                        "workspace": str(tmp_path),
                    },
                }
            )
            collected = []
            saved = await client.until(lambda e: e.get("type") == "settings_saved", collect=collected)
            assert saved["ok"] is True
            assert saved["config"]["profile"]["name"] == "remote"
            assert saved["config"]["profile"]["base_url"] == "https://ollama.example.com"
            assert saved["config"]["profile"]["has_api_key"] is True
            assert "top-secret-key" not in json.dumps(collected)
            assert any(e["type"] == "config" for e in collected)

            disk = load_config(env.config_path)
            profile = disk.active_profile()
            assert profile.name == "remote"
            assert profile.base_url == "https://ollama.example.com"
            assert profile.model == "qwen3:32b"
            assert profile.resolved_api_key() == "top-secret-key"
            assert profile.verify_ssl is False
            assert disk.tools.policy == "auto"
            assert disk.context.max_tokens == 12288
            assert disk.ollama.temperature == 0.25
            assert disk.ollama.system_prompt == "Be very terse."
            assert disk.audio.followup_seconds == 5.0
            assert disk.tools.workspace == str(tmp_path)
            # File permissions restrict the inline API key to the owner.
            assert (env.config_path.stat().st_mode & 0o777) == 0o600

            # Live config was pushed into the agent, context and TTS.
            assert env.agent.cfg is env.daemon.cfg
            assert env.agent.cfg.ollama.active_profile == "remote"
            assert env.context.cfg.max_tokens == 12288
            assert env.tts.cfg.voice_ja == "jf_alpha"

            # A second update without a key keeps the stored key and adds no new profile.
            await client.send({"type": "update_settings", "settings": {"profile_name": "remote", "model": "other:model"}})
            saved2 = await client.until(lambda e: e.get("type") == "settings_saved")
            assert saved2["config"]["profile"]["model"] == "other:model"
            disk2 = load_config(env.config_path)
            assert len(disk2.ollama.profiles) == 2
            assert disk2.active_profile().resolved_api_key() == "top-secret-key"

            # Invalid patch type produces an error instead of crashing.
            await client.send({"type": "update_settings", "settings": "nope"})
            err = await client.until(lambda e: e.get("type") == "error")
            assert "settings must be an object" in err["message"]
            await client.close()

    asyncio.run(scenario())


def test_pause_resume_clear_history_and_reload(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            state = await client.recv()
            assert state["status"]["audio"] == "disabled"
            await client.send({"type": "chat", "text": "remember this", "chat_id": "c1"})
            await client.until(lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "c1")
            assert len(env.context.messages) == 2

            await client.send({"type": "control", "action": "pause"})
            status = await client.until(lambda e: e.get("type") == "status" and e.get("paused") is True)
            assert env.daemon.user_paused is True
            await client.send({"type": "control", "action": "resume"})
            await client.until(lambda e: e.get("type") == "status" and e.get("paused") is False)
            assert env.daemon.user_paused is False

            # Stopping speech while nothing is speaking is a harmless no-op.
            await client.send({"type": "control", "action": "stop_speaking"})
            tts_event = await client.until(lambda e: e.get("type") == "tts_status")
            assert tts_event["speaking"] is False

            assert env.conv_path.exists()
            await client.send({"type": "control", "action": "clear_history"})
            cleared = await client.until(lambda e: e.get("type") == "history_cleared")
            assert cleared["removed_files"] == [str(env.conv_path)]
            stats = await client.until(lambda e: e.get("type") == "token_stats")
            assert stats["tokens"] == 0 and stats["compressions"] == 0
            assert env.context.messages == [] and env.context.display == []
            assert not env.conv_path.exists()  # the saved chat log is deleted, not left empty

            # Reload from disk picks up hand edits.
            env.config_path.write_text(
                env.config_path.read_text(encoding="utf-8").replace('policy = "ask"', 'policy = "trusted"'),
                encoding="utf-8",
            )
            await client.send({"type": "control", "action": "reload_config"})
            cfg_event = await client.until(lambda e: e.get("type") == "config")
            assert cfg_event["config"]["tools"]["policy"] == "trusted"
            assert env.agent.cfg.tools.policy == "trusted"

            await client.send({"type": "control", "action": "bogus"})
            err = await client.until(lambda e: e.get("type") == "error")
            assert "Unknown control action" in err["message"]
            await client.close()

    asyncio.run(scenario())


def test_clear_history_refused_while_agent_busy(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            env.context.add_user("keep this", lang="en")
            env.daemon.save_context()
            assert env.conv_path.exists()
            env.daemon.agent_status = "thinking"
            await client.send({"type": "control", "action": "clear_history"})
            error = await client.until(lambda e: e.get("type") == "error")
            assert error.get("where") == "history"
            assert "finishes the current turn" in error["message"]
            assert [m["content"] for m in env.context.messages] == ["keep this"]
            assert env.conv_path.exists()
            env.daemon.agent_status = "idle"
            await client.close()

    asyncio.run(scenario())


def test_cleared_chat_log_stays_deleted_after_daemon_stop(tmp_path, monkeypatch):
    async def scenario():
        conv_path = None
        async with running_daemon(tmp_path, monkeypatch) as env:
            await env.daemon._enqueue_chat(td_chat("temporary message"))
            await env.daemon._process_chat(await env.daemon.chat_queue.get())
            assert env.context.display and env.conv_path.exists()
            await env.daemon._handle_control(
                SimpleNamespace(role="cli", writer=None), {"type": "control", "action": "clear_history"}
            )
            assert not env.conv_path.exists()
            conv_path = env.conv_path
        # daemon.stop() called save_context(); an empty history must not recreate the file.
        assert conv_path is not None and not conv_path.exists()

    asyncio.run(scenario())


def td_chat(text):
    from sudou.daemon import ChatRequest

    return ChatRequest(chat_id="td1", text=text, source="cli")


def test_agent_exception_is_reported_and_daemon_stays_alive(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch, agent_mode="raise") as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            await client.send({"type": "chat", "text": "boom", "chat_id": "bad"})
            collected = []
            done = await client.until(lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "bad", collect=collected)
            assert done["ok"] is False
            assert any(e["type"] == "error" and e.get("where") == "agent" for e in collected)
            assert env.daemon.agent_status == "idle"

            env.agent.mode = "reply"
            await client.send({"type": "chat", "text": "still there?", "chat_id": "good"})
            done2 = await client.until(lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "good")
            assert done2["ok"] is True and done2["text"] == "Hello from fake"
            await client.close()

    asyncio.run(scenario())


def test_second_daemon_on_same_socket_is_refused(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            cfg2 = Config()
            cfg2.audio.enabled = False
            second = SudouDaemon(
                cfg2,
                env.config_path,
                agent=FakeAgent(cfg2, ConversationContext(cfg2.context)),
                tts=FakeTTS(cfg2),
                socket_override=env.socket,
                conversation_path=tmp_path / "conv2.json",
                health_check_interval=0,
            )
            try:
                await second.start()
                raise AssertionError("second daemon should not start on a live socket")
            except RuntimeError as exc:
                assert "already listening" in str(exc)
            # The original daemon is still serving.
            client = await AsyncClient.connect(env.socket, "ui")
            state = await client.recv()
            assert state["type"] == "state"
            await client.close()

    asyncio.run(scenario())


def test_daemon_creates_socket_with_owner_only_permissions(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            mode = env.socket.stat().st_mode & 0o777
            assert mode == 0o600
            await env.daemon.stop()
            assert not env.socket.exists()

    asyncio.run(scenario())


def test_snapshot_exposes_voice_catalog(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            state = await client.recv()
            voices = state["voices"]
            assert len(voices) == 53
            keys = [v["key"] for v in voices]
            assert len(set(keys)) == 53
            assert {"af_heart", "af_bella", "bf_emma", "am_michael", "jf_alpha", "jm_kumo", "vv_metan_normal", "vv_takehiro_normal"} <= set(keys)
            assert sum(1 for v in voices if v["lang"] == "en") == 28
            assert sum(1 for v in voices if v["lang"] == "ja") == 25
            assert sum(1 for v in voices if v.get("engine") == "voicevox") == 20
            assert sum(1 for v in voices if v["lang"] == "ja" and v["gender"] == "male") >= 5
            assert all(v["name"] and v["note"] for v in voices)
            assert all(v["grade"] for v in voices if v.get("engine", "kokoro") == "kokoro")
            await client.close()

    asyncio.run(scenario())


def test_voice_preview_rpc_plays_requested_voice_and_restores_state(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            await client.send({"type": "preview_voice", "request_id": "pv1", "voice": "bf_emma", "lang": "en"})
            result = await client.until(lambda e: e.get("type") == "voice_preview_result")
            assert result == {
                "type": "voice_preview_result",
                "request_id": "pv1",
                "voice": "bf_emma",
                "lang": "en",
                "ok": True,
                "error": None,
            }
            assert env.tts.previews and env.tts.previews[-1][0] == "bf_emma"
            assert env.tts.previews[-1][1] == "en"
            assert "sound like" in env.tts.previews[-1][2]
            assert env.daemon.agent_status == "idle"
            # The configured voice is unchanged by a preview.
            assert env.daemon.cfg.tts.voice_en == "af_heart"

            await client.send({"type": "preview_voice", "request_id": "pv2", "voice": "jm_kumo", "lang": "ja"})
            result2 = await client.until(lambda e: e.get("type") == "voice_preview_result" and e.get("request_id") == "pv2")
            assert result2["ok"] is True and result2["lang"] == "ja"
            assert env.tts.previews[-1][0] == "jm_kumo"
            assert "こんにちは" in env.tts.previews[-1][2]

            # Preview is refused while TTS is disabled.
            env.daemon.cfg.tts.enabled = False
            await client.send({"type": "preview_voice", "request_id": "pv3", "voice": "af_heart", "lang": "en"})
            result3 = await client.until(lambda e: e.get("type") == "voice_preview_result" and e.get("request_id") == "pv3")
            assert result3["ok"] is False and "disabled" in result3["error"]
            await client.close()

    asyncio.run(scenario())


def test_stop_speaking_control_interrupts_reply_speech(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            env.tts.hold = asyncio.Event()
            await client.send({"type": "chat", "text": "tell me something long", "chat_id": "stop1", "source": "ui"})
            for _ in range(200):
                if env.tts.speaking:
                    break
                await asyncio.sleep(0.01)
            assert env.tts.speaking is True
            assert env.daemon.agent_status == "speaking"

            await client.send({"type": "control", "action": "stop_speaking"})
            tts_event = await client.until(lambda e: e.get("type") == "tts_status" and e.get("speaking") is False)
            assert tts_event["type"] == "tts_status"
            assert env.tts.stopped is True

            # The turn still finishes cleanly: the reply appears in chat and the daemon goes idle.
            collected = []
            done = await client.until(
                lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "stop1", collect=collected
            )
            assert done["ok"] is True and done["text"] == "Hello from fake"
            assert any(e["type"] == "message" and e["role"] == "assistant" for e in collected)
            assert env.daemon.agent_status == "idle"
            await client.close()

    asyncio.run(scenario())


def test_stop_speaking_control_marks_preview_stopped_not_failed(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            env.tts.hold = asyncio.Event()
            await client.send({"type": "preview_voice", "request_id": "pv-stop", "voice": "bf_emma", "lang": "en"})
            for _ in range(200):
                if env.tts.speaking:
                    break
                await asyncio.sleep(0.01)
            assert env.tts.speaking is True

            await client.send({"type": "control", "action": "stop_speaking"})
            result = await client.until(
                lambda e: e.get("type") == "voice_preview_result" and e.get("request_id") == "pv-stop"
            )
            assert result["stopped"] is True
            assert result["error"] is None
            assert result["ok"] is False
            assert env.daemon.agent_status == "idle"
            await client.close()

    asyncio.run(scenario())


def test_tts_status_callback_broadcasts_speaking_changes(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            assert callable(env.tts.status_callback)  # daemon wired the engine callback
            env.tts.speaking = True
            env.tts.status_callback()
            started = await client.until(lambda e: e.get("type") == "tts_status" and e.get("speaking") is True)
            assert started["speaking"] is True
            env.tts.speaking = False
            env.tts.status_callback()
            ended = await client.until(lambda e: e.get("type") == "tts_status" and e.get("speaking") is False)
            assert ended["speaking"] is False
            await client.close()

    asyncio.run(scenario())


def test_toggle_listening_control_switches_wake_and_listen(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            fake_audio = FakeAudio()
            env.daemon.cfg.audio.enabled = True
            env.daemon.audio = fake_audio
            env.daemon.audio_status = "listening"

            await client.send({"type": "control", "action": "toggle_listening"})
            awake = await client.until(lambda e: e.get("type") == "status" and e.get("audio") == "awake")
            assert awake["audio"] == "awake"
            assert fake_audio.toggles == 1
            assert env.daemon.audio_status == "awake"

            await client.send({"type": "control", "action": "toggle_listening"})
            listening = await client.until(lambda e: e.get("type") == "status" and e.get("audio") == "listening")
            assert listening["audio"] == "listening"
            assert fake_audio.toggles == 2
            assert env.daemon.audio_status == "listening"

            # Paused or busy states are ignored.
            env.daemon.user_paused = True
            await client.send({"type": "control", "action": "toggle_listening"})
            await asyncio.sleep(0.05)
            assert fake_audio.toggles == 2
            env.daemon.user_paused = False
            env.daemon.agent_status = "thinking"
            await client.send({"type": "control", "action": "toggle_listening"})
            await asyncio.sleep(0.05)
            assert fake_audio.toggles == 2
            await client.close()

    asyncio.run(scenario())


def test_chat_preempts_background_preview_without_clobbering_turn_state(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            env.tts.hold = asyncio.Event()
            await client.send({"type": "preview_voice", "request_id": "pv-bg", "voice": "bf_emma", "lang": "en"})
            for _ in range(200):
                if env.tts.speaking:
                    break
                await asyncio.sleep(0.01)
            assert env.tts.speaking is True
            assert env.daemon.agent_status == "speaking"

            # Send a chat turn while the preview is still playing in the background.
            collected = []
            await client.send({"type": "chat", "text": "hello after preview", "chat_id": "pre1", "source": "ui"})
            done = await client.until(
                lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "pre1", collect=collected
            )
            assert done["ok"] is True and done["text"] == "Hello from fake"
            preview = [e for e in collected if e.get("type") == "voice_preview_result" and e.get("request_id") == "pv-bg"]
            if not preview:
                preview = [await client.until(lambda e: e.get("type") == "voice_preview_result" and e.get("request_id") == "pv-bg")]
            assert preview[0].get("stopped") is True
            # The preview's cleanup must not emit an idle status before the turn finishes.
            assistant_idx = next(
                i for i, e in enumerate(collected) if e.get("type") == "message" and e.get("role") == "assistant"
            )
            idle_indices = [
                i for i, e in enumerate(collected) if e.get("type") == "status" and e.get("agent") == "idle"
            ]
            assert idle_indices and min(idle_indices) > assistant_idx
            assert env.daemon.agent_status == "idle"
            assert env.daemon._preview_token is None
            await client.close()

    asyncio.run(scenario())


def test_post_speech_buffer_keeps_mic_muted_before_reopening_followup(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            env.daemon.cfg.audio.enabled = True
            env.daemon.cfg.audio.post_speech_buffer_ms = 120
            fake_audio = FakeAudio()
            env.daemon.audio = fake_audio
            env.daemon.audio_status = "listening"

            marks: dict[str, float] = {}
            original_speak = env.tts.speak

            async def timed_speak(*args, **kwargs):
                result = await original_speak(*args, **kwargs)
                marks["speech_end"] = time.monotonic()
                return result

            env.tts.speak = timed_speak

            original_set_muted = fake_audio.set_muted

            def timed_set_muted(muted, mode=None):
                original_set_muted(muted, mode)
                if not muted:
                    marks["unmute"] = time.monotonic()

            fake_audio.set_muted = timed_set_muted

            await client.send({"type": "chat", "text": "hello", "chat_id": "buf1", "source": "ui"})
            done = await client.until(lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "buf1")
            assert done["ok"] is True
            assert fake_audio.mute_calls[0] == (True, None)
            assert fake_audio.mute_calls[-1] == (False, "conversation")
            # The mic stays muted for the configured buffer after speech ends.
            assert "speech_end" in marks and "unmute" in marks
            assert marks["unmute"] - marks["speech_end"] >= 0.09
            assert env.daemon.agent_status == "idle"
            await client.close()

    asyncio.run(scenario())


def test_post_speech_buffer_disabled_by_zero_or_paused(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            env.daemon.cfg.audio.enabled = True
            fake_audio = FakeAudio()
            env.daemon.audio = fake_audio
            # Audio disabled pipeline: no delay.
            env.daemon.cfg.audio.enabled = False
            assert env.daemon._post_speech_buffer_seconds() == 0.0
            env.daemon.cfg.audio.enabled = True
            env.daemon.cfg.audio.post_speech_buffer_ms = 0
            assert env.daemon._post_speech_buffer_seconds() == 0.0
            env.daemon.cfg.audio.post_speech_buffer_ms = 1500
            assert env.daemon._post_speech_buffer_seconds() == pytest.approx(1.5)
            env.daemon.user_paused = True
            assert env.daemon._post_speech_buffer_seconds() == 0.0
            # Extreme values are bounded when read at runtime too.
            env.daemon.user_paused = False
            env.daemon.cfg.audio.post_speech_buffer_ms = 999999
            assert env.daemon._post_speech_buffer_seconds() == 5.0
            env.daemon.cfg.audio.post_speech_buffer_ms = -50
            assert env.daemon._post_speech_buffer_seconds() == 0.0

    asyncio.run(scenario())


def test_input_level_events_are_broadcast(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            await env.daemon._handle_input_level(0.42)
            event = await client.until(lambda e: e.get("type") == "input_level")
            assert event["level"] == pytest.approx(0.42)
            assert event["ts"] > 0
            await env.daemon._handle_input_level(4.0)
            clamped = await client.until(lambda e: e.get("type") == "input_level")
            assert clamped["level"] == 1.0
            await client.close()

    asyncio.run(scenario())


def test_list_audio_devices_rpc(tmp_path, monkeypatch):
    fake_devices = [
        {"index": 2, "name": "Built-in Analog Stereo", "channels": 2, "default": True},
        {"index": 5, "name": "USB Webcam Mic", "channels": 1, "default": False},
    ]
    monkeypatch.setattr("sudou.daemon.list_input_devices", lambda: fake_devices)

    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            await client.send({"type": "list_audio_devices", "request_id": "ad1"})
            event = await client.until(lambda e: e.get("type") == "audio_devices")
            assert event["request_id"] == "ad1"
            assert event["devices"] == fake_devices
            await client.close()

    asyncio.run(scenario())


def test_heard_diagnostics_events_respect_debug_flag(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            env.daemon.cfg.audio.debug_hear_all = False
            await env.daemon._handle_audio_heard("sue toe", "en")
            await client.send({"type": "get_state"})
            # No "heard" event should be queued before the state snapshot.
            events = []
            await client.until(lambda e: e.get("type") == "state", collect=events)
            assert not any(e.get("type") == "heard" for e in events)

            env.daemon.cfg.audio.debug_hear_all = True
            await env.daemon._handle_audio_heard("sue toe", "en")
            heard = await client.until(lambda e: e.get("type") == "heard")
            assert heard["text"] == "sue toe" and heard["lang"] == "en"
            await client.close()

    asyncio.run(scenario())


def test_update_settings_can_change_mic_sensitivity_and_device_without_audio_restart_when_disabled(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            await client.send(
                {
                    "type": "update_settings",
                    "settings": {"input_device": "5", "vad_threshold": 0.35, "debug_hear_all": True, "wake_fuzzy": False},
                }
            )
            saved = await client.until(lambda e: e.get("type") == "settings_saved")
            audio = saved["config"]["audio"]
            assert audio["input_device"] == "5"
            assert audio["vad_threshold"] == 0.35
            assert audio["debug_hear_all"] is True
            assert audio["wake_fuzzy"] is False
            disk = load_config(env.config_path)
            assert disk.audio.input_device == "5"
            assert disk.audio.vad_threshold == 0.35
            assert disk.audio.debug_hear_all is True
            assert disk.audio.wake_fuzzy is False
            assert env.daemon.audio is None  # audio disabled in tests: no pipeline started
            await client.close()

    asyncio.run(scenario())


def test_voice_level_events_are_broadcast(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            client = await AsyncClient.connect(env.socket, "ui")
            await client.recv()
            await env.daemon._handle_voice_level(0.62)
            event = await client.until(lambda e: e.get("type") == "voice_level")
            assert event["level"] == pytest.approx(0.62)
            # Out-of-range values are clamped.
            await env.daemon._handle_voice_level(3.0)
            event2 = await client.until(lambda e: e.get("type") == "voice_level")
            assert event2["level"] == 1.0
            await client.close()

    asyncio.run(scenario())


def test_broadcast_multiple_clients_and_ui_presence(tmp_path, monkeypatch):
    async def scenario():
        async with running_daemon(tmp_path, monkeypatch) as env:
            ui1 = await AsyncClient.connect(env.socket, "ui")
            await ui1.recv()
            ui2 = await AsyncClient.connect(env.socket, "ui")
            await ui2.recv()
            presence = await ui1.until(lambda e: e.get("type") == "presence" and e.get("ui_sessions") == 2)
            assert presence["ui_sessions"] == 2
            await ui1.send({"type": "chat", "text": "hello all", "chat_id": "b1"})
            for client in (ui1, ui2):
                await client.until(lambda e: e.get("type") == "turn_complete" and e.get("chat_id") == "b1")
            await ui2.close()
            presence2 = await ui1.until(lambda e: e.get("type") == "presence" and e.get("ui_sessions") == 1)
            assert presence2["ui_sessions"] == 1
            await ui1.close()

    asyncio.run(scenario())
