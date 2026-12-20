import asyncio
import threading

import numpy as np

from sudou.config import TTSConfig
from sudou.tts import TTSEngine


class _ControllableProc:
    """Stand-in for the external audio player (paplay/pw-play/aplay)."""

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False
        self._done = asyncio.Event()

    async def communicate(self):
        await self._done.wait()
        return b"", b""

    def terminate(self) -> None:
        self.terminated = True
        if self.returncode is None:
            self.returncode = -15
        self._done.set()

    def kill(self) -> None:
        self.killed = True
        if self.returncode is None:
            self.returncode = -9
        self._done.set()

    async def wait(self):
        await self._done.wait()
        return self.returncode


class _ImmediateProc:
    """Player process that finishes cleanly right away."""

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.terminated = False

    async def communicate(self):
        self.returncode = 0
        return b"", b""

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.returncode = -9

    async def wait(self):
        return self.returncode


class _ToneBackend:
    def synthesize(self, text, lang, voice=None):
        sr = 24000
        t = np.arange(int(sr * 0.5), dtype=np.float32) / sr
        return (0.2 * np.sin(2 * np.pi * 330 * t)).astype(np.float32), sr


def _engine_with_backend(backend) -> TTSEngine:
    engine = TTSEngine(TTSConfig(enabled=True, engine="kokoro"))
    engine._ensure_backend_sync = lambda: backend
    engine._player = lambda: "fake-player"  # type: ignore[assignment]
    return engine


def test_stop_interrupts_active_playback_without_error(monkeypatch):
    engine = _engine_with_backend(_ToneBackend())
    procs = []

    async def fake_exec(*args, **kwargs):
        proc = _ControllableProc()
        procs.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    async def scenario():
        levels = []
        engine.level_callback = levels.append
        statuses = []
        engine.status_callback = lambda: statuses.append(engine.is_speaking)
        task = asyncio.create_task(engine.speak("Let me read this reply out loud to you.", "en"))
        for _ in range(400):
            if procs:
                break
            await asyncio.sleep(0.005)
        assert procs, "audio player never started"
        assert engine.is_speaking is True
        assert engine.status()["speaking"] is True
        assert statuses and statuses[0] is True

        # Simulates Ctrl+C / the Stop speaking button while audio is playing.
        assert engine.stop() is True
        # The status flips to not-speaking immediately (before the player is reaped).
        assert engine.is_speaking is False
        assert engine.status()["speaking"] is False
        assert statuses[-1] is False
        ok = await asyncio.wait_for(task, timeout=3.0)
        assert ok is False
        assert engine.last_stopped is True
        assert engine.last_error is None
        assert procs[0].terminated is True
        assert engine.is_speaking is False
        assert statuses[-1] is False
        assert levels and levels[-1] == 0.0
        assert all(0.0 <= value <= 1.0 for value in levels)
        # A second stop with nothing active is a harmless no-op.
        assert engine.stop() is False

    asyncio.run(scenario())


def test_stop_during_synthesis_skips_playback(monkeypatch):
    engine = TTSEngine(TTSConfig(enabled=True, engine="kokoro"))
    started = threading.Event()
    release = threading.Event()

    class SlowBackend:
        def synthesize(self, text, lang, voice=None):
            started.set()
            release.wait(timeout=5.0)
            sr = 24000
            t = np.arange(sr // 4, dtype=np.float32) / sr
            return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr

    engine._ensure_backend_sync = lambda: SlowBackend()
    engine._player = lambda: "fake-player"  # type: ignore[assignment]
    spawned = []

    async def fake_exec(*args, **kwargs):
        spawned.append(True)
        raise AssertionError("player must not start after a stop during synthesis")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    async def scenario():
        statuses = []
        engine.status_callback = lambda: statuses.append(engine.is_speaking)
        task = asyncio.create_task(engine.speak("Please stop me while synthesising.", "en"))
        for _ in range(400):
            if started.is_set():
                break
            await asyncio.sleep(0.005)
        assert started.is_set()
        # Speech counts as active while the audio is still being synthesised.
        assert engine.is_speaking is True
        assert statuses and statuses[0] is True
        try:
            assert engine.stop() is True
            assert engine.is_speaking is False
            assert statuses[-1] is False
            # speak() must finish promptly even though the synthesis thread is
            # still blocked here; the cleanup task waits for it in the background.
            ok = await asyncio.wait_for(task, timeout=1.0)
            assert ok is False
            assert engine.last_stopped is True
            assert engine.last_error is None
            assert spawned == []
            assert engine.is_speaking is False
            assert statuses[-1] is False
        finally:
            release.set()
        for _ in range(200):
            if not engine._cleanup_tasks and not engine._speak_lock.locked():
                break
            await asyncio.sleep(0.005)
        assert not engine._cleanup_tasks
        assert engine._speak_lock is not None and not engine._speak_lock.locked()

        # The next utterance synthesises and plays normally once the abandoned
        # worker has finished and released the lock.
        engine._ensure_backend_sync = lambda: _ToneBackend()

        async def play_exec(*args, **kwargs):
            return _ImmediateProc()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", play_exec)
        ok2 = await asyncio.wait_for(engine.speak("Next reply.", "en"), timeout=3.0)
        assert ok2 is True
        assert engine.last_stopped is False

    try:
        asyncio.run(scenario())
    finally:
        release.set()


def test_speak_after_stop_plays_normally_and_clears_flag(monkeypatch):
    engine = _engine_with_backend(_ToneBackend())

    async def fake_exec(*args, **kwargs):
        return _ImmediateProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    async def scenario():
        engine.last_stopped = True  # stale flag from an earlier interrupted utterance
        ok = await asyncio.wait_for(engine.speak("Short reply.", "en"), timeout=3.0)
        assert ok is True
        assert engine.last_stopped is False
        assert engine.last_error is None
        assert engine.is_speaking is False

    asyncio.run(scenario())
