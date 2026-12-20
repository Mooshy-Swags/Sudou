import os
import stat
import tomllib
from pathlib import Path

import pytest

from sudou.config import (
    Config,
    apply_settings,
    ensure_config,
    load_config,
    public_config,
    save_config,
    socket_path,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for key in list(os.environ):
        if key.startswith("SUDOU_") or key in ("OLLAMA_HOST", "OLLAMA_API_KEY"):
            monkeypatch.delenv(key, raising=False)


def test_defaults_when_file_missing(tmp_path):
    cfg = load_config(tmp_path / "missing.toml")
    assert isinstance(cfg, Config)
    assert cfg.active_profile().name == "default"
    assert cfg.ollama.active_profile == "default"
    assert cfg.context.max_tokens == 8192
    assert cfg.tools.policy == "ask"
    assert cfg.audio.enabled is True
    assert cfg.tts.enabled is True
    assert cfg.stt.language == "auto"


def test_ensure_config_creates_file_and_roundtrips(tmp_path):
    path = tmp_path / "config" / "config.toml"
    cfg, cfg_path, created = ensure_config(path)
    assert created is True
    assert cfg_path == path
    assert cfg_path.exists()
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600

    # TOML is valid on its own terms.
    parsed = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert parsed["tools"]["policy"] == "ask"
    assert parsed["ollama"]["profiles"][0]["name"] == "default"

    again, _, created_again = ensure_config(path)
    assert created_again is False
    assert again.ollama.profiles[0].model == cfg.ollama.profiles[0].model


def test_ensure_config_does_not_persist_env_overrides(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    monkeypatch.setenv("SUDOU_NO_TTS", "1")
    monkeypatch.setenv("SUDOU_NO_AUDIO", "1")
    monkeypatch.setenv("SUDOU_OLLAMA_API_KEY", "env-secret")
    monkeypatch.setenv("SUDOU_OLLAMA_MODEL", "env-model")
    cfg, _, created = ensure_config(path)
    assert created is True
    # The live process sees the overrides...
    assert cfg.tts.enabled is False
    assert cfg.audio.enabled is False
    assert cfg.active_profile().model == "env-model"
    assert cfg.active_profile().resolved_api_key() == "env-secret"
    # ...but the file holds clean defaults without secrets.
    text = path.read_text(encoding="utf-8")
    assert "env-secret" not in text
    assert "env-model" not in text
    raw = tomllib.loads(text)
    assert raw["tts"]["enabled"] is True
    assert raw["audio"]["enabled"] is True
    assert raw["ollama"]["profiles"][0]["model"] != "env-model"


def test_roundtrip_preserves_unicode_and_multiline_prompt(tmp_path):
    path = tmp_path / "config.toml"
    cfg = Config()
    cfg.ollama.system_prompt = 'You are "Sudou".\nAlways say こんにちは when greeted.\nUse \\n carefully.'
    cfg.ollama.temperature = 0.35
    cfg.ollama.profiles.append(
        cfg.ollama.profiles[0].__class__(
            name="remote",
            base_url="https://ollama.example.com/api/",
            model="qwen3:14b",
            api_key="secret-key",
            verify_ssl=False,
            timeout=240.0,
        )
    )
    cfg.ollama.active_profile = "remote"
    save_config(cfg, path)

    loaded = load_config(path)
    assert loaded.ollama.active_profile == "remote"
    assert loaded.ollama.system_prompt == cfg.ollama.system_prompt
    assert loaded.ollama.temperature == 0.35
    remote = loaded.active_profile()
    assert remote.name == "remote"
    assert remote.base_url == "https://ollama.example.com/api/"
    assert remote.resolved_api_key() == "secret-key"
    assert remote.verify_ssl is False
    assert remote.timeout == 240.0
    assert remote.normalized_base_url() == "https://ollama.example.com"


def test_profile_normalization_and_switching():
    cfg = Config()
    cfg.ollama.profiles.append(cfg.ollama.profiles[0].__class__(name="cloud", base_url="https://ollama.com/api/chat/"))
    cfg.set_active_profile("cloud")
    assert cfg.active_profile().normalized_base_url() == "https://ollama.com"
    with pytest.raises(KeyError):
        cfg.set_active_profile("nope")


def test_env_overrides(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    save_config(Config(), path)
    monkeypatch.setenv("SUDOU_OLLAMA_URL", "http://10.0.0.5:11434")
    monkeypatch.setenv("SUDOU_OLLAMA_MODEL", "remote-model")
    monkeypatch.setenv("SUDOU_OLLAMA_API_KEY", "env-secret")
    monkeypatch.setenv("SUDOU_POLICY", "auto")
    monkeypatch.setenv("SUDOU_WORKSPACE", "/tmp/work")
    monkeypatch.setenv("SUDOU_NO_AUDIO", "1")
    monkeypatch.setenv("SUDOU_NO_TTS", "true")
    monkeypatch.setenv("SUDOU_LANGUAGE", "ja")

    cfg = load_config(path)
    profile = cfg.active_profile()
    assert profile.base_url == "http://10.0.0.5:11434"
    assert profile.model == "remote-model"
    assert profile.resolved_api_key() == "env-secret"
    assert cfg.tools.policy == "auto"
    assert cfg.tools.workspace == "/tmp/work"
    assert cfg.audio.enabled is False
    assert cfg.tts.enabled is False
    assert cfg.stt.language == "ja"


def test_env_api_key_fallback_for_profile(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    cfg = Config()
    cfg.ollama.profiles[0].api_key_env = "OLLAMA_API_KEY"
    save_config(cfg, path)
    monkeypatch.setenv("OLLAMA_API_KEY", "from-ollama-env")
    loaded = load_config(path)
    assert loaded.active_profile().resolved_api_key() == "from-ollama-env"


def test_apply_settings_creates_new_remote_profile_and_keeps_secret_private():
    cfg = Config()
    apply_settings(
        cfg,
        {
            "profile_name": "work-remote",
            "base_url": "https://gpu.example.com/",
            "model": "qwen3:32b",
            "api_key": "super-secret",
            "verify_ssl": False,
            "timeout": 300,
            "temperature": 0.2,
            "context_max_tokens": 16384,
            "policy": "auto",
            "workspace": "/tmp/project",
            "tts_voice_ja": "jf_gongitsune",
            "followup_seconds": 12,
            "language": "ja",
        },
    )
    assert cfg.ollama.active_profile == "work-remote"
    remote = cfg.active_profile()
    assert remote.base_url == "https://gpu.example.com/"
    assert remote.model == "qwen3:32b"
    assert remote.resolved_api_key() == "super-secret"
    assert remote.verify_ssl is False
    assert remote.timeout == 300
    assert len(cfg.ollama.profiles) == 2
    assert cfg.context.max_tokens == 16384
    assert cfg.tools.policy == "auto"
    assert cfg.tts.voice_ja == "jf_gongitsune"
    assert cfg.audio.followup_seconds == 12
    assert cfg.stt.language == "ja"

    view = public_config(cfg)
    assert view["profile"]["name"] == "work-remote"
    assert view["profile"]["has_api_key"] is True
    assert "api_key" not in view["profile"]
    assert "super-secret" not in str(view)

    # Updating the existing profile preserves its key when no new key is sent.
    apply_settings(cfg, {"profile_name": "work-remote", "model": "other:model"})
    assert cfg.active_profile().model == "other:model"
    assert cfg.active_profile().resolved_api_key() == "super-secret"
    assert len(cfg.ollama.profiles) == 2

    apply_settings(cfg, {"clear_api_key": True})
    assert cfg.active_profile().resolved_api_key() == ""


def test_apply_settings_switches_between_profiles():
    cfg = Config()
    cfg.ollama.profiles.append(cfg.ollama.profiles[0].__class__(name="cloud", base_url="https://ollama.com", model="cloud-model"))
    apply_settings(cfg, {"profile_name": "cloud", "temperature": 0.4})
    assert cfg.ollama.active_profile == "cloud"
    assert cfg.active_profile().model == "cloud-model"
    assert cfg.active_profile().base_url == "https://ollama.com"
    apply_settings(cfg, {"profile_name": "default"})
    assert cfg.active_profile().name == "default"


def test_apply_settings_pause_before_reply_and_timing():
    cfg = Config()
    assert cfg.audio.end_silence_ms == 1200
    assert cfg.audio.post_speech_buffer_ms == 1000
    assert cfg.audio.max_utterance_seconds == 25.0
    assert cfg.audio.wake_ack_seconds == 10.0
    assert cfg.audio.two_step_wake is True
    apply_settings(
        cfg,
        {
            "end_silence_seconds": 2.4,
            "post_speech_buffer_seconds": 1.6,
            "wake_ack_seconds": 15,
            "max_utterance_seconds": 30,
            "two_step_wake": False,
        },
    )
    assert cfg.audio.end_silence_ms == 2400
    assert cfg.audio.post_speech_buffer_ms == 1600
    assert cfg.audio.wake_ack_seconds == 15.0
    assert cfg.audio.max_utterance_seconds == 30.0
    assert cfg.audio.two_step_wake is False
    view = public_config(cfg)
    assert view["audio"]["end_silence_ms"] == 2400
    assert view["audio"]["post_speech_buffer_ms"] == 1600
    assert view["audio"]["wake_ack_seconds"] == 15.0
    assert view["audio"]["max_utterance_seconds"] == 30.0
    assert view["audio"]["two_step_wake"] is False
    # Out-of-range values are clamped to the supported range.
    apply_settings(cfg, {"end_silence_seconds": 99})
    assert cfg.audio.end_silence_ms == 8000
    apply_settings(cfg, {"end_silence_seconds": 0.01})
    assert cfg.audio.end_silence_ms == 200
    apply_settings(cfg, {"post_speech_buffer_seconds": 99})
    assert cfg.audio.post_speech_buffer_ms == 5000
    apply_settings(cfg, {"post_speech_buffer_seconds": -1})
    assert cfg.audio.post_speech_buffer_ms == 0
    apply_settings(cfg, {"post_speech_buffer_seconds": 1.0})
    apply_settings(cfg, {"bad": "ignored", "end_silence_seconds": "not-a-number", "post_speech_buffer_seconds": "nope"})
    assert cfg.audio.end_silence_ms == 200
    assert cfg.audio.post_speech_buffer_ms == 1000


def test_apply_settings_respects_env_locks():
    cfg = Config()
    apply_settings(cfg, {"model": "ui-model", "policy": "trusted"}, env_locked={"model", "policy"})
    assert cfg.active_profile().model != "ui-model"
    assert cfg.tools.policy != "trusted"


def test_apply_settings_clamps_values():
    cfg = Config()
    apply_settings(
        cfg,
        {
            "temperature": 99,
            "context_max_tokens": 50,
            "tts_speed": 99,
            "followup_seconds": -5,
            "policy": "bogus",
            "language": "fr",
            "num_ctx": -10,
        },
    )
    assert cfg.ollama.temperature == 2.0
    assert cfg.context.max_tokens == 1024
    assert cfg.tts.speed == 2.0
    assert cfg.audio.followup_seconds == 0.0
    assert cfg.tools.policy == "ask"
    assert cfg.stt.language == "auto"
    assert cfg.ollama.num_ctx == 0


def test_socket_path_override(tmp_path, monkeypatch):
    cfg = Config()
    cfg.daemon.socket = str(tmp_path / "custom.sock")
    assert socket_path(cfg) == tmp_path / "custom.sock"
    monkeypatch.setenv("SUDOU_SOCKET", str(tmp_path / "env.sock"))
    assert socket_path(cfg) == tmp_path / "env.sock"


def test_example_config_is_valid_and_matches_schema():
    example = Path(__file__).resolve().parent.parent / "config.example.toml"
    cfg = load_config(example)
    names = [p.name for p in cfg.ollama.profiles]
    assert {"local", "cloud", "home-server", "remote-https"} <= set(names)
    assert any(p.base_url.startswith("https://") for p in cfg.ollama.profiles)
    assert any("192.168." in p.base_url for p in cfg.ollama.profiles)
    assert cfg.ollama.active_profile in names
    assert cfg.context.max_tokens > 0
    assert cfg.tools.policy in ("ask", "auto", "trusted")
