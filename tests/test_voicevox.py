import asyncio
import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from sudou.config import TTSConfig
from sudou.tts import TTSEngine
from sudou.voicevox import VoicevoxEngine, VoicevoxError, voicevox_run_path, wav_bytes_to_samples


def make_wav(samples: np.ndarray, sample_rate: int = 24000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def test_wav_bytes_to_samples_mono_and_stereo():
    t = np.arange(2400, dtype=np.float32) / 24000.0
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    samples, sr = wav_bytes_to_samples(make_wav(tone, 24000, 1))
    assert sr == 24000 and samples.dtype == np.float32
    assert len(samples) == 2400
    assert 0.45 < float(np.max(samples)) <= 0.51

    stereo = np.repeat(tone, 2)
    samples2, sr2 = wav_bytes_to_samples(make_wav(stereo, 24000, 2))
    assert sr2 == 24000 and len(samples2) == 2400
    assert np.allclose(samples2, samples, atol=1e-3)


def test_voicevox_run_path_detection_and_default(tmp_path):
    cfg = TTSConfig(voicevox_dir=str(tmp_path))
    assert voicevox_run_path(cfg) is None
    (tmp_path / "run").write_text("#!/bin/sh\n")
    assert voicevox_run_path(cfg) == tmp_path / "run"

    nested = tmp_path / "linux-cpu-x64"
    nested.mkdir()
    (nested / "run").write_text("#!/bin/sh\n")
    assert voicevox_run_path(TTSConfig(voicevox_dir=str(tmp_path))).name == "run"


class _State:
    def __init__(self):
        self.requests = []
        self.speakers = [
            {"name": "四国めたん", "styles": [{"name": "ノーマル", "id": 2}, {"name": "あまあま", "id": 0}]},
            {"name": "玄野武宏", "styles": [{"name": "ノーマル", "id": 11}]},
        ]
        self.wav = make_wav((0.3 * np.sin(2 * np.pi * 330 * np.arange(2400) / 24000)).astype(np.float32), 24000)


class _Handler(BaseHTTPRequestHandler):
    state: _State

    def log_message(self, *args):
        return

    def _json(self, payload, code=200):
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        self.state.requests.append(("GET", path, None))
        if path == "/version":
            self._json({"version": "0.26.2-test"})
        elif path == "/speakers":
            self._json(self.state.speakers)
        else:
            self._json({"detail": "not found"}, 404)

    def do_POST(self):  # noqa: N802
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        query = parse_qs(parsed.query)
        self.state.requests.append(("POST", parsed.path, {"query": query, "body": body}))
        if parsed.path == "/audio_query":
            self._json({"speedScale": 1.0, "accent_phrases": [], "text": query.get("text", [""])[0]})
        elif parsed.path == "/synthesis":
            wav = self.state.wav
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav)))
            self.end_headers()
            self.wfile.write(wav)
        else:
            self._json({"detail": "not found"}, 404)


@pytest.fixture()
def vv_server():
    state = _State()

    class Handler(_Handler):
        pass

    Handler.state = state
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    try:
        yield f"http://{host}:{port}", state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_voicevox_engine_reuses_running_server_and_synthesizes(vv_server):
    url, state = vv_server
    engine = VoicevoxEngine(TTSConfig(voicevox_url=url))
    assert engine.is_running() is True
    samples, sr = engine.synthesize_sync("マスター、こんにちは。", "四国めたん", "あまあま", speed=1.1)
    assert sr == 24000 and len(samples) == 2400
    assert float(np.max(samples)) > 0.25

    audio_query_calls = [r for r in state.requests if r[0] == "POST" and r[1] == "/audio_query"]
    synthesis_calls = [r for r in state.requests if r[0] == "POST" and r[1] == "/synthesis"]
    assert len(audio_query_calls) == 1 and len(synthesis_calls) == 1
    assert audio_query_calls[0][2]["query"]["text"] == ["マスター、こんにちは。"]
    assert audio_query_calls[0][2]["query"]["speaker"] == ["0"]  # あまあま
    sent_query = json.loads(synthesis_calls[0][2]["body"].decode("utf-8"))
    assert sent_query["speedScale"] == pytest.approx(1.1)
    assert synthesis_calls[0][2]["query"]["speaker"] == ["0"]

    # An external (already running) engine must not be killed on shutdown.
    engine.shutdown()
    assert engine.is_running() is True


def test_voicevox_style_fallback_and_unknown_speaker(vv_server):
    url, state = vv_server
    engine = VoicevoxEngine(TTSConfig(voicevox_url=url))
    samples, _sr = engine.synthesize_sync("テスト", "四国めたん", "存在しないスタイル", speed=1.0)
    assert len(samples) == 2400
    query_call = [r for r in state.requests if r[0] == "POST" and r[1] == "/audio_query"][-1]
    assert query_call[2]["query"]["speaker"] == ["2"]  # falls back to the speaker's first style

    with pytest.raises(VoicevoxError) as excinfo:
        engine.synthesize_sync("テスト", "存在しない話者", "ノーマル")
    assert "not available" in str(excinfo.value)


def test_voicevox_http_error_is_reported(vv_server):
    url, _state = vv_server
    engine = VoicevoxEngine(TTSConfig(voicevox_url=url))
    engine.ensure_running_sync()
    with pytest.raises(VoicevoxError):
        engine._request("GET", "/does-not-exist")


def test_tts_engine_routes_voicevox_voice_and_emits_levels(monkeypatch):
    cfg = TTSConfig(enabled=True, engine="kokoro", speed=1.05)
    engine = TTSEngine(cfg)
    calls = []

    class FakeVoicevox:
        cfg = None

        def __init__(self):
            self.cfg = cfg

        def synthesize_sync(self, text, name, style, speed):
            calls.append((text, name, style, speed))
            sr = 24000
            t = np.arange(sr // 10, dtype=np.float32) / sr  # 0.1s tone
            return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sr

        def shutdown(self):
            calls.append(("shutdown",))

    fake_vv = FakeVoicevox()
    monkeypatch.setattr(engine, "_ensure_voicevox_sync", lambda: fake_vv)
    played = []

    async def fake_play(wav_bytes):
        played.append(len(wav_bytes))

    monkeypatch.setattr(engine, "_play_wav_bytes", fake_play)
    levels = []
    engine.level_callback = levels.append

    ok = asyncio.run(engine.speak("マスター、こんにちは。", "ja", voice="vv_metan_normal"))
    assert ok is True
    assert calls and calls[-1] == ("マスター、こんにちは。", "四国めたん", "ノーマル", 1.05)
    assert played and played[-1] > 44  # a real WAV was rendered
    assert len(levels) >= 2
    assert max(levels) > 0.3
    assert levels[-1] == 0.0  # always returns to silence at the end
    assert all(0.0 <= v <= 1.0 for v in levels)

    # shutdown() also shuts down a VOICEVOX engine owned by the TTS engine.
    engine._voicevox = fake_vv
    engine.shutdown()
    assert ("shutdown",) in calls
