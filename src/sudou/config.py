"""Configuration loading, saving and environment overrides for Sudou.

The configuration lives in a single TOML file (``~/.config/sudou/config.toml`` by
default).  Ollama connection details are stored as named *profiles* so the same
daemon can talk to a local Ollama, a cloud endpoint, or a self-hosted server on
another machine without code changes.
"""

from __future__ import annotations

import copy
import json
import os
import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

APP_DIR_NAME = "sudou"

DEFAULT_SYSTEM_PROMPT = (
    "You are Sudou, a helpful voice-first AI assistant running on the user's Linux computer. "
    "You are speaking with the user by voice, so keep answers concise and natural: usually one to three "
    "sentences. Avoid markdown formatting, tables, emoji and long code blocks unless the user explicitly "
    "asks for them. Always reply in the same language as the user's most recent message: if they speak "
    "English, reply in English; if they speak Japanese, reply in Japanese. "
    "When you use a tool, briefly tell the user what you did or found. You can run shell commands, "
    "launch applications, open URLs, and delegate coding tasks to Claude Code when the user asks. "
    "Never claim an action succeeded unless the tool result confirms it."
)

DEFAULT_MODEL = "deepseek-v4.1-flash:1214-cloud"


# --------------------------------------------------------------------------- paths


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / APP_DIR_NAME


def data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / APP_DIR_NAME


def runtime_dir() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR")
    path = Path(base) if base else Path("/tmp")
    return path


def default_config_path() -> Path:
    override = os.environ.get("SUDOU_CONFIG")
    if override:
        return Path(override).expanduser()
    return config_dir() / "config.toml"


def default_socket_path() -> Path:
    override = os.environ.get("SUDOU_SOCKET")
    if override:
        return Path(override).expanduser()
    runtime = runtime_dir()
    uid = os.getuid() if hasattr(os, "getuid") else 0
    if runtime == Path("/tmp"):
        return runtime / f"sudou-{uid}.sock"
    return runtime / "sudou.sock"


def parse_env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# ----------------------------------------------------------------------- sections


@dataclass
class Profile:
    """One Ollama endpoint: local daemon, Ollama Cloud, or a remote/self-hosted server."""

    name: str = "default"
    base_url: str = "http://127.0.0.1:11434"
    model: str = DEFAULT_MODEL
    api_key: str = ""
    api_key_env: str = "OLLAMA_API_KEY"
    verify_ssl: bool = True
    timeout: float = 180.0

    def resolved_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "")
        return ""

    def normalized_base_url(self) -> str:
        url = (self.base_url or "http://127.0.0.1:11434").strip().rstrip("/")
        for suffix in ("/api/chat", "/api"):
            if url.endswith(suffix):
                url = url[: -len(suffix)]
        return url or "http://127.0.0.1:11434"


@dataclass
class OllamaConfig:
    active_profile: str = "default"
    profiles: list[Profile] = field(default_factory=lambda: [Profile()])
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    temperature: float = 0.6
    num_ctx: int = 0
    max_tokens: int = 0
    keep_alive: str = "5m"


@dataclass
class ContextConfig:
    max_tokens: int = 8192
    trigger_ratio: float = 0.75
    summarize: bool = True
    max_summary_tokens: int = 700
    prune_tool_outputs_after: int = 6


@dataclass
class AudioConfig:
    enabled: bool = True
    backend: str = "auto"  # auto | sounddevice | parecord
    input_device: str = ""
    followup_seconds: float = 25.0
    # How long Listening mode waits in *silence* for you to start speaking after
    # saying only "Sudou".  The countdown pauses while an utterance is in progress,
    # so the green Listening mode is never lost mid-sentence.
    wake_ack_seconds: float = 10.0
    # How long Sudou waits in silence after speech stops before it decides you
    # are finished and sends the request.  Longer values suit slower speakers.
    end_silence_ms: int = 1200
    # Guard time after Sudou finishes speaking before the microphone is reopened
    # for a follow-up.  The mic stays muted and drained during this buffer so the
    # audio tail / room echo of Sudou's own voice is never captured as a command.
    post_speech_buffer_ms: int = 1000
    max_utterance_seconds: float = 25.0
    min_utterance_ms: int = 250
    vad_threshold: float = 0.5
    wake_words: list[str] = field(default_factory=list)
    # Phonetic fuzzy matching for the wake word (covers "Sue toe", "sew do", ...).
    wake_fuzzy: bool = True
    # Two-step wake: saying "Sudou" always activates Listening mode (chime + awake
    # state) and the command is spoken as the next utterance; any words spoken in
    # the same breath as the wake word are ignored.  False = allow wake+command in
    # a single utterance (faster, but no clear "wake word worked" moment).
    two_step_wake: bool = True
    # Diagnostics: send ignored wake-mode transcripts to the app caption ("Heard: ...").
    debug_hear_all: bool = False


@dataclass
class STTConfig:
    # "small" is noticeably better than "base" at recognising the unusual wake
    # word (especially in Japanese).  Using the same model for both roles also
    # means only one Whisper model is loaded.  Set "base" for faster, less
    # accurate wake checks if you prefer.
    wake_model: str = "small"
    command_model: str = "small"
    # Japanese-specialised command model (kotoba-whisper v2.0, CTranslate2). Used
    # for Japanese commands (forced "ja" or auto-detected), giving lower error
    # rates on Japanese than the multilingual small model. Empty disables it.
    command_model_ja: str = "kotoba-whisper-v2.0-faster"
    # auto = use CUDA when available (with venv nvidia-* libs), else CPU int8.
    device: str = "auto"
    compute_type: str = "int8"  # on CUDA "int8" maps to int8_float16
    cpu_threads: int = field(default_factory=lambda: max(2, min(8, os.cpu_count() or 4)))
    language: str = "auto"  # auto | en | ja
    # Prompt used only for the wake-word transcription pass.  Whisper has a strong
    # prior toward common words ("sit up", "zero", "sudo" commands) for a rare name;
    # this context biases it to spell the wake word "Sudou" (English and Japanese).
    wake_prompt: str = "The user says the wake word Sudou, then a request. Sudou, what time is it?"
    # Japanese equivalent used for wake checks when the language is Japanese.
    wake_prompt_ja: str = "ユーザーはウェイクワード「スドウ」を言ってから依頼を述べます。スドウ、今何時ですか？"
    # Beam size 3 gives noticeably better transcripts for the rare wake word than
    # greedy decoding (beam 1).  With both at 3 and the same model, a combined
    # "Sudou, <command>" utterance needs only one transcription pass.
    wake_beam_size: int = 3
    command_beam_size: int = 3


@dataclass
class TTSConfig:
    enabled: bool = True
    engine: str = "kokoro"  # kokoro | none
    voice_en: str = "af_heart"
    voice_ja: str = "jf_alpha"
    speed: float = 1.05
    chime: bool = True
    model_dir: str = ""
    auto_download: bool = True
    max_chars: int = 600
    # Optional VOICEVOX engine for additional (high-quality) Japanese voices.
    # Sudou starts a local engine automatically if it is installed in voicevox_dir.
    voicevox_url: str = "http://127.0.0.1:50021"
    voicevox_dir: str = ""


@dataclass
class ToolsConfig:
    enabled: bool = True
    policy: str = "ask"  # ask | auto | trusted
    workspace: str = "~/Documents"
    command_timeout: float = 60.0
    claude_timeout: float = 900.0
    claude_command: str = "claude"
    claude_extra_args: list[str] = field(
        default_factory=lambda: ["--permission-mode", "acceptEdits"]
    )
    max_tool_iterations: int = 10
    max_output_chars: int = 8000


@dataclass
class UIConfig:
    autostart: bool = True
    open_on_wake: bool = True


@dataclass
class DaemonConfig:
    socket: str = ""
    log_level: str = "INFO"


@dataclass
class Config:
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    daemon: DaemonConfig = field(default_factory=DaemonConfig)

    # -- profile helpers -------------------------------------------------
    def active_profile(self) -> Profile:
        for profile in self.ollama.profiles:
            if profile.name == self.ollama.active_profile:
                return profile
        if not self.ollama.profiles:
            self.ollama.profiles.append(Profile())
        self.ollama.active_profile = self.ollama.profiles[0].name
        return self.ollama.profiles[0]

    def get_profile(self, name: str) -> Profile | None:
        for profile in self.ollama.profiles:
            if profile.name == name:
                return profile
        return None

    def set_active_profile(self, name: str) -> Profile:
        profile = self.get_profile(name)
        if profile is None:
            raise KeyError(f"Unknown Ollama profile: {name!r}")
        self.ollama.active_profile = name
        return profile

    def workspace_path(self) -> Path:
        return Path(self.tools.workspace).expanduser().resolve()


# ------------------------------------------------------------------------ loading


def _section_from_dict(cls: type, data: Any) -> Any:
    """Build a dataclass from a dict, ignoring unknown keys and keeping defaults."""

    if not isinstance(data, dict):
        return cls()
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if f.name == "profiles":
            profiles: list[Profile] = []
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        profiles.append(_profile_from_dict(item))
            kwargs[f.name] = profiles or [Profile()]
        elif f.default_factory is list:  # type: ignore[comparison-overlap]
            if isinstance(value, list):
                kwargs[f.name] = [str(v) for v in value]
        elif isinstance(value, bool):
            kwargs[f.name] = value
        elif f.name == "input_device" and value is None:
            kwargs[f.name] = ""
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            default = f.default
            kwargs[f.name] = type(default)(value) if isinstance(default, (int, float)) and not isinstance(default, bool) else value
        elif isinstance(value, str):
            kwargs[f.name] = value
    return cls(**kwargs)


def _profile_from_dict(data: dict[str, Any]) -> Profile:
    profile = Profile()
    for f in fields(Profile):
        if f.name in data:
            value = data[f.name]
            if f.name == "verify_ssl":
                profile.verify_ssl = bool(value)
            elif f.name == "timeout":
                try:
                    profile.timeout = float(value)
                except (TypeError, ValueError):
                    pass
            else:
                setattr(profile, f.name, str(value))
    return profile


def _apply_env_overrides(cfg: Config) -> None:
    if parse_env_bool("SUDOU_NO_AUDIO"):
        cfg.audio.enabled = False
    if parse_env_bool("SUDOU_NO_TTS"):
        cfg.tts.enabled = False
        cfg.tts.chime = False
    if parse_env_bool("SUDOU_NO_UI"):
        cfg.ui.autostart = False
    if parse_env_bool("SUDOU_NO_TOOLS"):
        cfg.tools.enabled = False

    profile = cfg.active_profile()
    if os.environ.get("SUDOU_OLLAMA_URL"):
        profile.base_url = os.environ["SUDOU_OLLAMA_URL"]
    if os.environ.get("SUDOU_OLLAMA_MODEL"):
        profile.model = os.environ["SUDOU_OLLAMA_MODEL"]
    if os.environ.get("SUDOU_OLLAMA_API_KEY"):
        profile.api_key = os.environ["SUDOU_OLLAMA_API_KEY"]
        profile.api_key_env = ""
    if os.environ.get("SUDOU_POLICY"):
        cfg.tools.policy = os.environ["SUDOU_POLICY"]
    if os.environ.get("SUDOU_WORKSPACE"):
        cfg.tools.workspace = os.environ["SUDOU_WORKSPACE"]
    if os.environ.get("SUDOU_LANGUAGE"):
        cfg.stt.language = os.environ["SUDOU_LANGUAGE"]
    if os.environ.get("SUDOU_LOG_LEVEL"):
        cfg.daemon.log_level = os.environ["SUDOU_LOG_LEVEL"]
    _normalize(cfg)


def _normalize(cfg: Config) -> None:
    """Clamp values into sane ranges and repair referential integrity."""

    if not cfg.ollama.profiles:
        cfg.ollama.profiles = [Profile()]
    names = {p.name for p in cfg.ollama.profiles}
    if cfg.ollama.active_profile not in names:
        cfg.ollama.active_profile = cfg.ollama.profiles[0].name
    for p in cfg.ollama.profiles:
        if not p.name.strip():
            p.name = "default"
        p.base_url = p.base_url.strip() or "http://127.0.0.1:11434"
        p.model = p.model.strip()
        p.timeout = max(5.0, min(float(p.timeout), 3600.0))
    cfg.ollama.temperature = max(0.0, min(cfg.ollama.temperature, 2.0))
    cfg.ollama.num_ctx = max(0, int(cfg.ollama.num_ctx))
    cfg.ollama.max_tokens = max(0, int(cfg.ollama.max_tokens))

    cfg.context.max_tokens = max(1024, min(int(cfg.context.max_tokens), 1_000_000))
    cfg.context.trigger_ratio = max(0.3, min(float(cfg.context.trigger_ratio), 0.95))
    cfg.context.max_summary_tokens = max(64, min(int(cfg.context.max_summary_tokens), cfg.context.max_tokens // 2))
    cfg.context.prune_tool_outputs_after = max(0, int(cfg.context.prune_tool_outputs_after))

    cfg.audio.backend = cfg.audio.backend if cfg.audio.backend in {"auto", "sounddevice", "parecord"} else "auto"
    cfg.audio.followup_seconds = max(0.0, min(float(cfg.audio.followup_seconds), 300.0))
    cfg.audio.wake_ack_seconds = max(1.0, min(float(cfg.audio.wake_ack_seconds), 120.0))
    cfg.audio.end_silence_ms = max(200, min(int(cfg.audio.end_silence_ms), 8000))
    cfg.audio.post_speech_buffer_ms = max(0, min(int(cfg.audio.post_speech_buffer_ms), 5000))
    cfg.audio.max_utterance_seconds = max(2.0, min(float(cfg.audio.max_utterance_seconds), 120.0))
    cfg.audio.min_utterance_ms = max(64, min(int(cfg.audio.min_utterance_ms), 3000))
    cfg.audio.vad_threshold = max(0.1, min(float(cfg.audio.vad_threshold), 0.95))

    cfg.stt.language = cfg.stt.language if cfg.stt.language in {"auto", "en", "ja"} else "auto"
    cfg.stt.device = cfg.stt.device if cfg.stt.device in {"auto", "cpu", "cuda"} else "auto"
    cfg.stt.cpu_threads = max(1, int(cfg.stt.cpu_threads))
    cfg.stt.wake_beam_size = max(1, min(int(cfg.stt.wake_beam_size), 5))
    cfg.stt.command_beam_size = max(1, min(int(cfg.stt.command_beam_size), 5))

    cfg.tts.engine = cfg.tts.engine if cfg.tts.engine in {"kokoro", "none"} else "kokoro"
    cfg.tts.speed = max(0.5, min(float(cfg.tts.speed), 2.0))
    cfg.tts.max_chars = max(100, min(int(cfg.tts.max_chars), 3000))

    cfg.tools.policy = cfg.tools.policy if cfg.tools.policy in {"ask", "auto", "trusted"} else "ask"
    cfg.tools.command_timeout = max(1.0, min(float(cfg.tools.command_timeout), 600.0))
    cfg.tools.claude_timeout = max(10.0, min(float(cfg.tools.claude_timeout), 3600.0))
    cfg.tools.max_tool_iterations = max(1, min(int(cfg.tools.max_tool_iterations), 30))
    cfg.tools.max_output_chars = max(500, min(int(cfg.tools.max_output_chars), 100_000))

    cfg.daemon.log_level = cfg.daemon.log_level.upper()


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Load configuration from *path* (or the default location), applying env overrides."""

    cfg_path = Path(path).expanduser() if path else default_config_path()
    if cfg_path.exists():
        raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        cfg = Config(
            ollama=_section_from_dict(OllamaConfig, raw.get("ollama")),
            context=_section_from_dict(ContextConfig, raw.get("context")),
            audio=_section_from_dict(AudioConfig, raw.get("audio")),
            stt=_section_from_dict(STTConfig, raw.get("stt")),
            tts=_section_from_dict(TTSConfig, raw.get("tts")),
            tools=_section_from_dict(ToolsConfig, raw.get("tools")),
            ui=_section_from_dict(UIConfig, raw.get("ui")),
            daemon=_section_from_dict(DaemonConfig, raw.get("daemon")),
        )
    else:
        cfg = Config()
    _apply_env_overrides(cfg)
    return cfg


def ensure_config(path: str | os.PathLike[str] | None = None) -> tuple[Config, Path, bool]:
    """Load the config, creating a default file if it does not exist yet."""

    cfg_path = Path(path).expanduser() if path else default_config_path()
    created = False
    if not cfg_path.exists():
        # Write clean defaults to disk; environment overrides (secrets, flags)
        # apply only to the running process and are never persisted.
        base = Config()
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        save_config(base, cfg_path)
        cfg = copy.deepcopy(base)
        _apply_env_overrides(cfg)
        created = True
    else:
        cfg = load_config(cfg_path)
    return cfg, cfg_path, created


# ------------------------------------------------------------------------ writing


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        # JSON string escapes are compatible with TOML basic strings.
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"Unsupported TOML value: {type(value)!r}")


_SECTION_ORDER = ("ollama", "context", "audio", "stt", "tts", "tools", "ui", "daemon")


def dumps_config(cfg: Config) -> str:
    lines: list[str] = [
        "# Sudou configuration — generated by Sudou. Edit via the desktop app or by hand.",
        "# Environment overrides: SUDOU_OLLAMA_URL, SUDOU_OLLAMA_MODEL, SUDOU_OLLAMA_API_KEY,",
        "# SUDOU_POLICY, SUDOU_WORKSPACE, SUDOU_NO_AUDIO, SUDOU_NO_TTS, SUDOU_NO_UI, SUDOU_SOCKET.",
        "",
    ]
    for section_name in _SECTION_ORDER:
        section = getattr(cfg, section_name)
        assert is_dataclass(section)
        lines.append(f"[{section_name}]")
        nested: list[tuple[str, list[Any]]] = []
        for f in fields(section):
            value = getattr(section, f.name)
            if f.name == "profiles":
                nested.append((f.name, list(value)))
                continue
            lines.append(f"{f.name} = {_toml_value(value)}")
        lines.append("")
        for key, items in nested:
            for item in items:
                lines.append(f"[[{section_name}.{key}]]")
                for f in fields(item):
                    lines.append(f"{f.name} = {_toml_value(getattr(item, f.name))}")
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def save_config(cfg: Config, path: str | os.PathLike[str] | None = None) -> Path:
    cfg_path = Path(path).expanduser() if path else default_config_path()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    text = dumps_config(cfg)
    tmp = cfg_path.with_suffix(cfg_path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)  # the file may contain an inline API key
    except OSError:
        pass
    os.replace(tmp, cfg_path)
    return cfg_path


# --------------------------------------------------------------------- public view


def public_config(cfg: Config, path: Path | None = None) -> dict[str, Any]:
    """A secret-free snapshot for the desktop app and status displays."""

    active = cfg.active_profile()
    workspace = cfg.tools.workspace
    profiles = []
    for p in cfg.ollama.profiles:
        profiles.append(
            {
                "name": p.name,
                "base_url": p.base_url,
                "model": p.model,
                "verify_ssl": p.verify_ssl,
                "api_key_env": p.api_key_env,
                "has_api_key": bool(p.resolved_api_key()),
                "timeout": p.timeout,
            }
        )
    return {
        "config_path": str(path) if path else str(default_config_path()),
        "profile": {
            "name": active.name,
            "base_url": active.base_url,
            "model": active.model,
            "verify_ssl": active.verify_ssl,
            "api_key_env": active.api_key_env,
            "has_api_key": bool(active.resolved_api_key()),
            "timeout": active.timeout,
        },
        "profiles": profiles,
        "system_prompt": cfg.ollama.system_prompt,
        "temperature": cfg.ollama.temperature,
        "num_ctx": cfg.ollama.num_ctx,
        "max_tokens": cfg.ollama.max_tokens,
        "context": {
            "max_tokens": cfg.context.max_tokens,
            "trigger_ratio": cfg.context.trigger_ratio,
            "summarize": cfg.context.summarize,
            "max_summary_tokens": cfg.context.max_summary_tokens,
        },
        "audio": {
            "enabled": cfg.audio.enabled,
            "backend": cfg.audio.backend,
            "input_device": cfg.audio.input_device,
            "vad_threshold": cfg.audio.vad_threshold,
            "wake_fuzzy": cfg.audio.wake_fuzzy,
            "two_step_wake": cfg.audio.two_step_wake,
            "debug_hear_all": cfg.audio.debug_hear_all,
            "followup_seconds": cfg.audio.followup_seconds,
            "wake_ack_seconds": cfg.audio.wake_ack_seconds,
            "end_silence_ms": cfg.audio.end_silence_ms,
            "post_speech_buffer_ms": cfg.audio.post_speech_buffer_ms,
            "max_utterance_seconds": cfg.audio.max_utterance_seconds,
            "wake_words": list(cfg.audio.wake_words),
        },
        "stt": {
            "wake_model": cfg.stt.wake_model,
            "command_model": cfg.stt.command_model,
            "command_model_ja": cfg.stt.command_model_ja,
            "device": cfg.stt.device,
            "language": cfg.stt.language,
            "wake_prompt": cfg.stt.wake_prompt,
            "wake_prompt_ja": cfg.stt.wake_prompt_ja,
        },
        "tts": {
            "enabled": cfg.tts.enabled,
            "engine": cfg.tts.engine,
            "voice_en": cfg.tts.voice_en,
            "voice_ja": cfg.tts.voice_ja,
            "speed": cfg.tts.speed,
            "chime": cfg.tts.chime,
        },
        "tools": {
            "enabled": cfg.tools.enabled,
            "policy": cfg.tools.policy,
            "workspace": cfg.tools.workspace,
            "command_timeout": cfg.tools.command_timeout,
            "claude_timeout": cfg.tools.claude_timeout,
        },
        "ui": {"autostart": cfg.ui.autostart, "open_on_wake": cfg.ui.open_on_wake},
        "workspace": workspace,
    }


def socket_path(cfg: Config) -> Path:
    override = os.environ.get("SUDOU_SOCKET")
    if override:
        return Path(override).expanduser()
    if cfg.daemon.socket:
        return Path(cfg.daemon.socket).expanduser()
    return default_socket_path()


def apply_settings(cfg: Config, settings: dict[str, Any], *, env_locked: set[str] | None = None) -> None:
    """Apply a flat settings patch from the desktop app to *cfg* in place."""

    env_locked = env_locked or set()

    def locked(key: str) -> bool:
        return key in env_locked

    # --- profile --------------------------------------------------------
    profile = cfg.active_profile()
    profile_name = settings.get("profile_name")
    if isinstance(profile_name, str) and profile_name.strip():
        profile_name = profile_name.strip()
        existing = cfg.get_profile(profile_name)
        if existing is None:
            if profile.name == cfg.ollama.active_profile and profile_name != profile.name:
                # Treat as creating/switching to a new profile seeded from the active one.
                existing = Profile(
                    name=profile_name,
                    base_url=profile.base_url,
                    model=profile.model,
                    api_key=profile.api_key,
                    api_key_env=profile.api_key_env,
                    verify_ssl=profile.verify_ssl,
                    timeout=profile.timeout,
                )
                cfg.ollama.profiles.append(existing)
            else:
                existing = profile
        cfg.ollama.active_profile = existing.name
        profile = existing
    if isinstance(settings.get("base_url"), str) and settings["base_url"].strip() and not locked("base_url"):
        profile.base_url = settings["base_url"].strip()
    if isinstance(settings.get("model"), str) and settings["model"].strip() and not locked("model"):
        profile.model = settings["model"].strip()
    if isinstance(settings.get("api_key"), str) and settings["api_key"].strip() and not locked("api_key"):
        profile.api_key = settings["api_key"].strip()
        profile.api_key_env = ""
    if settings.get("clear_api_key") is True:
        profile.api_key = ""
    if "verify_ssl" in settings and isinstance(settings["verify_ssl"], bool) and not locked("verify_ssl"):
        profile.verify_ssl = settings["verify_ssl"]
    if "timeout" in settings and not locked("timeout"):
        try:
            profile.timeout = float(settings["timeout"])
        except (TypeError, ValueError):
            pass

    # --- model behaviour -------------------------------------------------
    if isinstance(settings.get("system_prompt"), str):
        cfg.ollama.system_prompt = settings["system_prompt"]
    for key in ("temperature", "num_ctx", "max_tokens"):
        if key in settings:
            try:
                setattr(cfg.ollama, key, type(getattr(cfg.ollama, key))(settings[key]))
            except (TypeError, ValueError):
                pass
    if isinstance(settings.get("context_max_tokens"), (int, float)):
        cfg.context.max_tokens = int(settings["context_max_tokens"])
    if isinstance(settings.get("context_summarize"), bool):
        cfg.context.summarize = settings["context_summarize"]

    # --- voice ------------------------------------------------------------
    for key in ("tts_enabled", "tts_chime", "audio_enabled"):
        if key in settings and isinstance(settings[key], bool):
            target = "enabled"
            section = cfg.tts if key.startswith("tts") else cfg.audio
            setattr(section, target, settings[key])
    if isinstance(settings.get("tts_voice_en"), str) and settings["tts_voice_en"].strip():
        cfg.tts.voice_en = settings["tts_voice_en"].strip()
    if isinstance(settings.get("tts_voice_ja"), str) and settings["tts_voice_ja"].strip():
        cfg.tts.voice_ja = settings["tts_voice_ja"].strip()
    if "tts_speed" in settings:
        try:
            cfg.tts.speed = float(settings["tts_speed"])
        except (TypeError, ValueError):
            pass
    if "followup_seconds" in settings:
        try:
            cfg.audio.followup_seconds = float(settings["followup_seconds"])
        except (TypeError, ValueError):
            pass
    if "end_silence_seconds" in settings:
        try:
            cfg.audio.end_silence_ms = int(round(float(settings["end_silence_seconds"]) * 1000.0))
        except (TypeError, ValueError):
            pass
    if "post_speech_buffer_seconds" in settings:
        try:
            cfg.audio.post_speech_buffer_ms = int(round(float(settings["post_speech_buffer_seconds"]) * 1000.0))
        except (TypeError, ValueError):
            pass
    if "wake_ack_seconds" in settings:
        try:
            cfg.audio.wake_ack_seconds = float(settings["wake_ack_seconds"])
        except (TypeError, ValueError):
            pass
    if "max_utterance_seconds" in settings:
        try:
            cfg.audio.max_utterance_seconds = float(settings["max_utterance_seconds"])
        except (TypeError, ValueError):
            pass
    if isinstance(settings.get("language"), str) and settings["language"] in {"auto", "en", "ja"}:
        if not locked("language"):
            cfg.stt.language = settings["language"]
    if isinstance(settings.get("input_device"), str):
        cfg.audio.input_device = settings["input_device"].strip()
    if "vad_threshold" in settings:
        try:
            cfg.audio.vad_threshold = float(settings["vad_threshold"])
        except (TypeError, ValueError):
            pass
    for key in ("debug_hear_all", "wake_fuzzy", "two_step_wake"):
        if key in settings and isinstance(settings[key], bool):
            setattr(cfg.audio, key, settings[key])

    # --- tools ------------------------------------------------------------
    if isinstance(settings.get("policy"), str) and settings["policy"] in {"ask", "auto", "trusted"} and not locked("policy"):
        cfg.tools.policy = settings["policy"]
    if isinstance(settings.get("workspace"), str) and settings["workspace"].strip() and not locked("workspace"):
        cfg.tools.workspace = settings["workspace"].strip()
    if "tools_enabled" in settings and isinstance(settings["tools_enabled"], bool):
        cfg.tools.enabled = settings["tools_enabled"]
    if isinstance(settings.get("ui_autostart"), bool):
        cfg.ui.autostart = settings["ui_autostart"]
    if isinstance(settings.get("ui_open_on_wake"), bool):
        cfg.ui.open_on_wake = settings["ui_open_on_wake"]

    _normalize(cfg)


def env_locked_keys() -> set[str]:
    mapping = {
        "SUDOU_OLLAMA_URL": "base_url",
        "SUDOU_OLLAMA_MODEL": "model",
        "SUDOU_OLLAMA_API_KEY": "api_key",
        "SUDOU_POLICY": "policy",
        "SUDOU_WORKSPACE": "workspace",
        "SUDOU_LANGUAGE": "language",
    }
    return {key for env, key in mapping.items() if os.environ.get(env)}
