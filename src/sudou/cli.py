"""Command-line entry points for Sudou."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from . import __version__
from .client import DaemonNotRunning, SudouClient
from .config import (
    Config,
    data_dir,
    default_config_path,
    default_socket_path,
    ensure_config,
    load_config,
    save_config,
    socket_path as resolve_socket_path,
)
from .ollama_client import OllamaClient, OllamaError
from .tts import kokoro_model_dir

log = logging.getLogger("sudou.cli")


# ----------------------------------------------------------------------- helpers


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


def _socket_for_cli(args: argparse.Namespace) -> Path:
    explicit = getattr(args, "socket", None)
    if explicit:
        return Path(explicit).expanduser()
    config_arg = getattr(args, "config", None)
    path = Path(config_arg).expanduser() if config_arg else default_config_path()
    if path.exists():
        try:
            return resolve_socket_path(load_config(path))
        except Exception:
            pass
    if os.environ.get("SUDOU_SOCKET"):
        return Path(os.environ["SUDOU_SOCKET"]).expanduser()
    return default_socket_path()


def _print_state(state: dict) -> None:
    cfg = state.get("config", {})
    profile = cfg.get("profile", {})
    status = state.get("status", {})
    health = state.get("health", {})
    tokens = state.get("token_stats", {})
    tts = state.get("tts", {})
    print(f"Sudou daemon: running (v{state.get('version', '?')})")
    print(f"Profile: {profile.get('name')} — model {profile.get('model')} @ {profile.get('base_url')}")
    if health.get("reachable") is True:
        print(f"Ollama: reachable (version {health.get('version') or '?'}), {len(health.get('models') or [])} model(s)")
    elif health.get("reachable") is False:
        print(f"Ollama: UNREACHABLE — {health.get('error')}")
    else:
        print("Ollama: not checked yet")
    print(f"Status: agent={status.get('agent')} audio={status.get('audio')} paused={state.get('paused')}")
    print(
        f"Context: {tokens.get('tokens', 0)} / {tokens.get('budget', 0)} tokens "
        f"(compress at {tokens.get('limit', 0)}; {tokens.get('compressions', 0)} compression(s); "
        f"summary={'yes' if tokens.get('summary_active') else 'no'})"
    )
    print(f"TTS: engine={tts.get('engine')} ready={tts.get('ready')} speaking={tts.get('speaking')}")
    print(f"Desktop app sessions: {state.get('ui_sessions', 0)}")
    print(f"Config: {cfg.get('config_path', '?')}")
    pending = state.get("pending_confirmation")
    if pending:
        print(f"Pending approval: {pending.get('title')} — {pending.get('preview')}")


# ------------------------------------------------------------------------ daemon


async def _run_daemon(args: argparse.Namespace) -> int:
    from .daemon import SudouDaemon

    cfg, cfg_path, created = ensure_config(args.config)
    if args.no_audio:
        cfg.audio.enabled = False
    if args.text_only:
        cfg.audio.enabled = False
        cfg.tts.enabled = False
        cfg.tts.chime = False
    if args.no_tts:
        cfg.tts.enabled = False
    if args.log_level:
        cfg.daemon.log_level = args.log_level.upper()
    _configure_logging(cfg.daemon.log_level)
    if created:
        log.info("Created default configuration at %s", cfg_path)

    daemon = SudouDaemon(
        cfg,
        cfg_path,
        socket_override=args.socket,
        health_check_interval=args.health_interval,
    )
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, daemon.request_stop)
        except (NotImplementedError, RuntimeError):
            pass

    try:
        await daemon.start()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    profile = cfg.active_profile()
    print(
        f"Sudou daemon {__version__} listening on {daemon.socket_path} "
        f"(model {profile.model} @ {profile.normalized_base_url()})",
        flush=True,
    )
    try:
        await daemon.wait_closed()
    finally:
        await daemon.stop()
    return 0


def cmd_daemon(args: argparse.Namespace) -> int:
    return asyncio.run(_run_daemon(args))


# --------------------------------------------------------------------------- ask


def cmd_ask(args: argparse.Namespace) -> int:
    text = " ".join(args.text).strip()
    if not text:
        print("error: no message given", file=sys.stderr)
        return 2
    sock = _socket_for_cli(args)
    client = SudouClient(str(sock), role="cli")
    try:
        client.connect()
        state = client.recv(timeout=10.0)
        while state is not None and state.get("type") != "state":
            state = client.recv(timeout=10.0)
    except (DaemonNotRunning, ConnectionError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if state is None:
        print("error: daemon did not return its state", file=sys.stderr)
        return 1
    if args.new_conversation:
        client.send({"type": "control", "action": "clear_history"})

    chat_id = uuid.uuid4().hex[:12]
    client.send({"type": "chat", "text": text, "chat_id": chat_id, "source": "cli"})
    exit_code = 0
    try:
        while True:
            event = client.recv(timeout=args.timeout)
            if event is None:
                print(f"error: timed out after {args.timeout:.0f}s waiting for the daemon", file=sys.stderr)
                exit_code = 1
                break
            etype = event.get("type")
            if etype == "confirm_request":
                print(f"\n[approval needed] {event.get('title', 'Run action?')}", file=sys.stderr)
                print(f"  {event.get('preview', '')}", file=sys.stderr)
                if event.get("reason"):
                    print(f"  reason: {event['reason']} (risk: {event.get('risk', '?')})", file=sys.stderr)
                approved = False
                if args.yes:
                    approved = True
                elif sys.stdin.isatty():
                    try:
                        answer = input("  Approve? [y/N] ").strip().lower()
                        approved = answer in ("y", "yes")
                    except (EOFError, KeyboardInterrupt):
                        approved = False
                else:
                    print("  Non-interactive session: denying by default (use --yes to approve).", file=sys.stderr)
                client.send({"type": "confirm", "request_id": event.get("request_id"), "approve": approved})
            elif etype == "tool_call":
                status = event.get("status")
                if status == "running":
                    print(f"[tool] {event.get('preview', event.get('name'))}", file=sys.stderr)
                elif status in ("done", "error") and not event.get("ok"):
                    preview = (event.get("result_preview") or "").replace("\n", " ")[:200]
                    print(f"[tool {status}] {preview}", file=sys.stderr)
                elif status == "denied":
                    print(f"[tool denied] {event.get('preview', event.get('name'))}", file=sys.stderr)
            elif etype == "compression":
                methods = ", ".join(event.get("methods") or [])
                print(
                    f"[context compressed: {event.get('before')} -> {event.get('after')} tokens ({methods})]",
                    file=sys.stderr,
                )
            elif etype == "message" and event.get("chat_id") == chat_id and event.get("role") == "assistant":
                print(event.get("content", ""))
                sys.stdout.flush()
            elif etype == "turn_complete" and event.get("chat_id") == chat_id:
                if event.get("resolved_confirmation"):
                    continue
                if not event.get("ok"):
                    exit_code = 1
                    if not event.get("text"):
                        print("error: the request failed", file=sys.stderr)
                break
            elif etype == "error":
                if event.get("chat_id") in (None, chat_id):
                    print(f"error: {event.get('message')}", file=sys.stderr)
                    if event.get("where") == "confirm":
                        continue
    except ConnectionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        exit_code = 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        exit_code = 130
    finally:
        client.close()
    return exit_code


# ------------------------------------------------------------------------ status


def cmd_status(args: argparse.Namespace) -> int:
    sock = _socket_for_cli(args)
    client = SudouClient(str(sock), role="cli")
    try:
        client.connect()
        state = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            event = client.recv(timeout=max(0.1, deadline - time.monotonic()))
            if event is None:
                break
            if event.get("type") == "state":
                state = event
                break
    except (DaemonNotRunning, ConnectionError, OSError) as exc:
        print(f"Sudou daemon: not running ({exc})")
        return 1
    finally:
        client.close()
    if state is None:
        print("Sudou daemon: no state received")
        return 1
    _print_state(state)
    return 0


# ------------------------------------------------------------------------- clear


def cmd_clear(args: argparse.Namespace) -> int:
    """Ask the running daemon to delete all chat history and the saved log file."""

    sock = _socket_for_cli(args)
    client = SudouClient(str(sock), role="cli")
    try:
        client.connect()
        state = client.recv(timeout=10.0)
        if state is None:
            print("error: daemon did not return its state", file=sys.stderr)
            return 1
        client.send({"type": "control", "action": "clear_history"})
        while True:
            event = client.recv(timeout=10.0)
            if event is None:
                print("error: timed out waiting for the daemon", file=sys.stderr)
                return 1
            etype = event.get("type")
            if etype == "history_cleared":
                removed = event.get("removed_files") or []
                print("Chat history deleted — conversation, summary and saved log removed.")
                if removed:
                    print("Removed: " + ", ".join(str(path) for path in removed))
                return 0
            if etype == "error" and event.get("where") == "history":
                print(f"error: {event.get('message')}", file=sys.stderr)
                return 1
            if etype == "error" and event.get("where") != "history":
                print(f"error: {event.get('message')}", file=sys.stderr)
                return 1
    except (DaemonNotRunning, ConnectionError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()


# -------------------------------------------------------------------------- init


def cmd_init(args: argparse.Namespace) -> int:
    cfg, cfg_path, created = ensure_config(args.config)
    profile = cfg.active_profile()
    detected: str | None = None
    env_overridden = any(
        os.environ.get(name) for name in ("SUDOU_OLLAMA_URL", "SUDOU_OLLAMA_MODEL", "SUDOU_OLLAMA_API_KEY")
    )
    # Never save env-derived endpoint values or secrets into the config file.
    if created and not args.no_detect and not env_overridden:
        try:
            probe = OllamaClient(profile.normalized_base_url(), profile.resolved_api_key(), profile.verify_ssl, 8.0)
            models = asyncio.run(probe.list_models())
            names = [m["name"] for m in models]
            if names and profile.model not in names:
                with_tools = [m["name"] for m in models if "tools" in (m.get("capabilities") or [])]
                detected = (with_tools or names)[0]
                profile.model = detected
                save_config(cfg, cfg_path)
        except Exception as exc:
            log.debug("Model auto-detection failed: %s", exc)
    if created:
        print(f"Created configuration at {cfg_path}")
    else:
        print(f"Configuration already exists at {cfg_path}")
    print(f"Active profile: {profile.name} — model {profile.model} @ {profile.base_url}")
    if detected:
        print(f"Detected installed model and selected: {detected}")
    print("Next steps:")
    print("  sudou doctor            # check Ollama, audio, TTS and tools")
    print("  sudou daemon            # run the always-listening daemon in the foreground")
    print("  sudou app               # open the desktop app")
    print("  sudou install-service --enable   # run the daemon at login (systemd --user)")
    return 0


# ------------------------------------------------------------------------ models


def cmd_models(args: argparse.Namespace) -> int:
    config_path = Path(args.config).expanduser() if args.config else default_config_path()
    cfg = load_config(config_path) if config_path.exists() else Config()
    try:
        profile = cfg.set_active_profile(args.profile) if args.profile else cfg.active_profile()
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    client = OllamaClient(
        profile.normalized_base_url(),
        api_key=profile.resolved_api_key(),
        verify_ssl=profile.verify_ssl,
        timeout=profile.timeout,
    )
    try:
        models = asyncio.run(client.list_models())
    except OllamaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if not models:
        print(f"No models found at {client.base_url}.")
        return 0
    print(f"Models on {client.base_url} (profile {profile.name}):")
    for model in models:
        caps = ",".join(model.get("capabilities") or []) or "-"
        params = model.get("parameter_size") or "-"
        remote = f" via {model['remote_host']}" if model.get("remote_host") else ""
        print(f"  {model['name']:<40} {params:>8}  [{caps}]{remote}")
    return 0


# ------------------------------------------------------------------------ doctor


def _source_volume_percent() -> int | None:
    """Current default microphone volume from PulseAudio/PipeWire, if available."""

    try:
        proc = subprocess.run(
            ["pactl", "get-source-volume", "@DEFAULT_SOURCE@"],
            capture_output=True,
            text=True,
            timeout=3,
        )
    except Exception:
        return None
    match = re.search(r"/\s*(\d+)%", (proc.stdout or "") + (proc.stderr or ""))
    return int(match.group(1)) if match else None


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg, cfg_path, created = ensure_config(args.config)
    profile = cfg.active_profile()
    results: list[tuple[str, str, str]] = []

    def add(level: str, label: str, detail: str = "") -> None:
        results.append((level, label, detail))

    add("ok", "config", f"{cfg_path}" + (" (created)" if created else ""))
    add("info", "Python", f"{sys.version.split()[0]} ({sys.executable})")
    add("info", "Active profile", f"{profile.name}: model={profile.model} base_url={profile.base_url}")

    has_key = bool(profile.resolved_api_key())
    add("ok" if has_key or not profile.api_key_env else "info", "API key", "configured" if has_key else "not set (fine for local Ollama)")

    if profile.verify_ssl:
        add("ok", "TLS verification", "enabled")
    else:
        add("warn", "TLS verification", "DISABLED for the active profile (self-signed certificates only)")

    workspace = cfg.workspace_path()
    add("ok" if workspace.is_dir() else "fail", "Workspace", f"{workspace}" + ("" if workspace.is_dir() else " (does not exist)"))

    probe = OllamaClient(profile.normalized_base_url(), profile.resolved_api_key(), profile.verify_ssl, min(profile.timeout, 12.0))
    try:
        result = asyncio.run(probe.test_connection())
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    if result.get("ok"):
        add("ok", "Ollama", f"v{result.get('version')} at {probe.base_url}")
        models = result.get("models") or []
        if profile.model in models:
            add("ok", "Model", f"{profile.model} is available ({len(models)} model(s) on endpoint)")
        elif models:
            add("warn", "Model", f"{profile.model!r} is not in the endpoint's model list ({len(models)} found); it may be pulled on first use")
        else:
            add("warn", "Model", "endpoint returned no models")
        if result.get("warning"):
            add("warn", "Model listing", str(result["warning"]))
    else:
        add("fail", "Ollama", str(result.get("error") or "unreachable"))

    # Speech recognition
    for module_name, label in (("faster_whisper", "faster-whisper"), ("onnxruntime", "onnxruntime"), ("sounddevice", "sounddevice")):
        present = importlib.util.find_spec(module_name) is not None
        add("ok" if present else "fail", label, "installed" if present else "missing")
    whisper_dir = Path(os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")) / "sudou" / "models" / "whisper"
    cached = whisper_dir.exists() and any(whisper_dir.rglob("model.bin"))
    ja_model = (getattr(cfg.stt, "command_model_ja", "") or "").strip()
    model_desc = f"{cfg.stt.wake_model} (wake) + {cfg.stt.command_model} (EN/auto commands)"
    if ja_model:
        model_desc += f" + {ja_model} (Japanese commands)"
    add("ok" if cached else "info", "Whisper models", model_desc + " — " + ("cached" if cached else "download on first use"))
    if ja_model and not (whisper_dir / ja_model).exists():
        add("info", "Japanese STT model", f"{ja_model} is not downloaded yet (about 1.5 GB on first Japanese use)")
    try:
        from .stt import cuda_available

        has_cuda = cuda_available()
    except Exception:
        has_cuda = False
    if cfg.stt.device == "cuda" and not has_cuda:
        add("warn", "STT acceleration", "CUDA requested but no usable GPU/CUDA runtime was found — falls back to CPU")
    elif has_cuda:
        add("ok", "STT acceleration", "CUDA GPU available (models run on the GPU automatically with device=auto)")
    else:
        add("info", "STT acceleration", "CPU only (install nvidia-cublas-cu12 + nvidia-cudnn-cu12 for GPU transcription)")

    # Microphone / playback
    mic_detail = ""
    mic_ok = False
    try:
        import sounddevice as sd

        default_device = sd.query_devices(kind="input")
        mic_detail = f"sounddevice default input: {default_device.get('name', '?')}"
        mic_ok = True
    except Exception as exc:
        mic_detail = f"sounddevice unavailable: {exc}"
    if shutil.which("parecord"):
        mic_detail += "; parecord available"
        mic_ok = mic_ok or cfg.audio.backend in ("auto", "parecord")
    add("ok" if mic_ok and cfg.audio.enabled else ("warn" if not cfg.audio.enabled else "fail"), "Microphone", mic_detail + ("" if cfg.audio.enabled else " (audio disabled in config)"))
    volume = _source_volume_percent()
    if volume is not None:
        if cfg.audio.enabled and volume < 50:
            add(
                "warn",
                "Mic source volume",
                f"{volume}% — quiet; raise it to about 80–100% (e.g. `wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 0.8` or pavucontrol) for reliable wake detection",
            )
        else:
            add("ok", "Mic source volume", f"{volume}%")
    player = next((shutil.which(n) for n in ("paplay", "pw-play", "aplay") if shutil.which(n)), None)
    add("ok" if player else "warn", "Audio player", player or "none found (paplay recommended)")
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        add("warn", "Display", "DISPLAY/WAYLAND_DISPLAY not set in this environment (desktop app unavailable here)")

    # TTS
    if cfg.tts.enabled and cfg.tts.engine == "kokoro":
        tts_dir = kokoro_model_dir(cfg.tts)
        model_ok = (tts_dir / "kokoro-v1.0.onnx").exists()
        voices_ok = (tts_dir / "voices-v1.0.bin").exists()
        if model_ok and voices_ok:
            add("ok", "Kokoro TTS", f"models present in {tts_dir}")
        else:
            add("warn" if cfg.tts.auto_download else "fail", "Kokoro TTS", f"models missing in {tts_dir} (auto-download on first start)" if cfg.tts.auto_download else f"models missing in {tts_dir}")
        if importlib.util.find_spec("misaki"):
            try:
                import unidic

                dicdir = Path(unidic.DICDIR)
                has_unidic = (dicdir / "mecabrc").exists() and (dicdir / "sys.dic").exists()
            except Exception:
                has_unidic = False
            if has_unidic:
                add("ok", "Japanese G2P", "misaki + Cutlet (unidic dictionary present) — native Japanese phonemes")
            else:
                add(
                    "warn",
                    "Japanese G2P",
                    "misaki installed but the unidic dictionary is missing — run `.venv/bin/python -m unidic download` "
                    "(otherwise Japanese speech uses a distorted fallback)",
                )
        else:
            add("warn", "Japanese G2P", "misaki missing — Japanese TTS quality will be poor")
    else:
        add("info", "TTS", "disabled")
    try:
        from .voicevox import voicevox_run_path

        vv_run = voicevox_run_path(cfg.tts)
    except Exception:
        vv_run = None
    if vv_run is not None:
        add("ok", "VOICEVOX engine", f"{vv_run.parent} (extra Japanese male/female voices; started on demand)")
    else:
        add("info", "VOICEVOX engine", "not installed (optional extra Japanese male/female voices)")

    # Tools
    claude_path = shutil.which(cfg.tools.claude_command)
    add("ok" if claude_path else "warn", "Claude Code CLI", claude_path or f"{cfg.tools.claude_command!r} not found on PATH (claude_code tool will not work)")
    add("info", "Tool policy", cfg.tools.policy)
    for helper in ("xdg-open", "gtk-launch"):
        found = shutil.which(helper)
        add("ok" if found else "warn", helper, found or "not found")

    width = max(len(label) for _level, label, _detail in results)
    symbols = {"ok": "[ ok ]", "warn": "[warn]", "fail": "[FAIL]", "info": "[info]"}
    print(f"Sudou doctor — version {__version__}")
    for level, label, detail in results:
        print(f"{symbols[level]} {label:<{width}}  {detail}")
    failures = sum(1 for level, _l, _d in results if level == "fail")
    print(f"\n{len(results)} checks, {failures} failure(s).")
    return 1 if failures else 0


# ---------------------------------------------------------------------- mic-test


def cmd_mic_test(args: argparse.Namespace) -> int:
    """Capture from the microphone locally, show what Whisper hears and whether
    the wake word matches.  Nothing is sent to Ollama and nothing is saved."""

    import numpy as np

    from .audio import SAMPLE_RATE, AudioCaptureError, UtteranceSegmenter, make_frame_vad, open_capture
    from .stt import WhisperSTT
    from .wake import match_wake_word

    config_path = Path(args.config).expanduser() if args.config else default_config_path()
    cfg = load_config(config_path) if config_path.exists() else Config()
    cfg.audio.enabled = True
    print("Loading speech recognition model…", flush=True)
    try:
        stt = WhisperSTT(cfg.stt, data_dir() / "models" / "whisper")
        stt.load()
    except Exception as exc:
        print(f"error: could not load Whisper: {exc}", file=sys.stderr)
        return 1
    try:
        source = open_capture(cfg.audio)
    except AudioCaptureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    segmenter = UtteranceSegmenter(
        make_frame_vad(),
        start_threshold=cfg.audio.vad_threshold,
        end_silence_ms=cfg.audio.end_silence_ms,
        min_speech_ms=cfg.audio.min_utterance_ms,
        max_utterance_s=cfg.audio.max_utterance_seconds,
    )
    print(
        f'Listening for {args.seconds:.0f}s via {type(source).__name__} — say "Sudou, what time is it?" '
        "or 「スドウ、今何時？」 (Ctrl+C to stop). Nothing is sent anywhere.\n",
        flush=True,
    )
    lang_hint = cfg.stt.language if cfg.stt.language in ("en", "ja") else None
    deadline = time.monotonic() + max(1.0, args.seconds)
    started = time.monotonic()
    levels: list[float] = []
    utterance_count = 0
    try:
        while time.monotonic() < deadline:
            block = source.read(min(0.25, max(0.01, deadline - time.monotonic())))
            if block is None or len(block) == 0:
                continue
            block_f = block.astype(np.float32) / 32768.0
            levels.append(float(np.sqrt(np.mean(block_f * block_f))))
            for utterance in segmenter.feed(block):
                utterance_count += 1
                utt_f = utterance.astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(utt_f * utt_f)))
                peak = float(np.max(np.abs(utt_f)))
                transcript = stt.transcribe("wake", utterance, language=lang_hint)
                matched, remainder = match_wake_word(
                    transcript.text,
                    cfg.audio.wake_words,
                    fuzzy=cfg.audio.wake_fuzzy,
                )
                print(f"● Utterance {utterance_count}: {len(utterance) / SAMPLE_RATE:.2f}s, level RMS {rms:.3f} / peak {peak:.2f}")
                print(f"  Heard: {transcript.text!r}  [lang={transcript.language}]")
                if matched:
                    note = "" if remainder else "  (wake-only: the next utterance would be the command)"
                    print(f"  ✓ Wake word MATCHED — command: {remainder!r}{note}")
                    if remainder:
                        command_tr = stt.transcribe("command", utterance, language=lang_hint)
                        print(f"  Command transcript: {command_tr.text!r}  [lang={command_tr.language}]")
                else:
                    print(
                        "  ✗ No wake word matched. If that was you saying “Sudou”, add the spelling Whisper "
                        "used to audio.wake_words in config.toml (or check the mic level)."
                    )
                print(flush=True)
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    except AudioCaptureError as exc:
        print(f"\nerror: {exc}", file=sys.stderr)
        return 1
    finally:
        source.close()
    overall = sum(levels) / len(levels) if levels else 0.0
    print(f"\nSummary: {utterance_count} utterance(s) in {time.monotonic() - started:.1f}s; average input RMS {overall:.4f}.")
    if utterance_count == 0:
        print("No speech segments were detected. Try:")
        print("  • raise the microphone source volume: pactl get-source-volume @DEFAULT_SOURCE@")
        print("  • pick the right input: sudou doctor, or Settings → Voice → Microphone input")
        print(f"  • lower the detection threshold (audio.vad_threshold, currently {cfg.audio.vad_threshold}) or speak closer to the mic")
    return 0


# ----------------------------------------------------------------------- service


def cmd_install_service(args: argparse.Namespace) -> int:
    from .service import install_service

    config_path = str(Path(args.config).expanduser()) if args.config else None
    try:
        result = install_service(sys.executable, config_path=config_path, enable=args.enable)
    except Exception as exc:
        print(f"error: could not install service: {exc}", file=sys.stderr)
        return 1
    print(f"systemd unit : {result['unit']}")
    print(f"desktop entry: {result['desktop']}")
    print(f"icon         : {result['icon']}")
    for message in result["messages"]:  # type: ignore[index]
        print(message)
    if args.enable:
        enable_msg = next((m for m in result["messages"] if "enable --now" in m), "")  # type: ignore[index]
        if "-> 0" not in enable_msg:
            print("warning: enabling the service failed; check the message above", file=sys.stderr)
            return 1
    print("\nThe daemon is always-listening and starts the desktop app when needed.")
    print("Check it with: sudou status")
    return 0


def cmd_uninstall_service(args: argparse.Namespace) -> int:
    from .service import uninstall_service

    result = uninstall_service(disable=args.disable)
    for path in result["removed"]:  # type: ignore[index]
        print(f"removed {path}")
    for message in result["messages"]:  # type: ignore[index]
        print(message)
    return 0


# --------------------------------------------------------------------------- app


def cmd_app(args: argparse.Namespace) -> int:
    from .ui import run_app

    sock = _socket_for_cli(args)
    try:
        return run_app(socket_path=str(sock))
    except ImportError as exc:
        print(f"error: the desktop app needs PySide6 ({exc}). Install with: uv pip install PySide6-Essentials", file=sys.stderr)
        return 1


# ------------------------------------------------------------------------ parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sudou",
        description="Sudou — voice-first, bilingual (English/Japanese) AI assistant on Linux with Ollama and Claude Code.",
    )
    parser.add_argument("--version", action="version", version=f"sudou {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("daemon", help="Run the always-listening daemon in the foreground")
    p.add_argument("--config", help="Path to config.toml (default: ~/.config/sudou/config.toml)")
    p.add_argument("--socket", help="Unix socket path")
    p.add_argument("--no-audio", action="store_true", help="Disable microphone capture (text chat/TTS still work)")
    p.add_argument("--no-tts", action="store_true", help="Disable spoken replies")
    p.add_argument("--text-only", action="store_true", help="Disable microphone and TTS (debugging/remote use)")
    p.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    p.add_argument("--health-interval", type=float, default=180.0, help="Seconds between Ollama health checks (0 disables)")
    p.set_defaults(func=cmd_daemon)

    p = sub.add_parser("app", help="Open the Sudou desktop app")
    p.add_argument("--attach", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--config", help="Path to config.toml")
    p.add_argument("--socket", help="Unix socket path")
    p.set_defaults(func=cmd_app)

    p = sub.add_parser("ask", help="Send one message to the running daemon and print the reply")
    p.add_argument("text", nargs="+", help="Message to send")
    p.add_argument("--socket", help="Unix socket path")
    p.add_argument("--config", help="Path to config.toml")
    p.add_argument("--timeout", type=float, default=900.0, help="Seconds to wait for each daemon event (default 900)")
    p.add_argument("--new-conversation", action="store_true", help="Clear the conversation before asking")
    p.add_argument("--yes", action="store_true", help="Approve tool actions without prompting (use with care)")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("status", help="Show daemon status, model, context and health")
    p.add_argument("--socket", help="Unix socket path")
    p.add_argument("--config", help="Path to config.toml")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("clear", help="Delete all chat history, the compressed summary and the saved chat log file")
    p.add_argument("--socket", help="Unix socket path")
    p.add_argument("--config", help="Path to config.toml")
    p.set_defaults(func=cmd_clear)

    p = sub.add_parser("init", help="Create the default config file and detect an installed model")
    p.add_argument("--config", help="Path to config.toml")
    p.add_argument("--no-detect", action="store_true", help="Do not probe Ollama to choose a model")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("doctor", help="Check Ollama, model, microphone, TTS, Claude Code and desktop prerequisites")
    p.add_argument("--config", help="Path to config.toml")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("mic-test", help="Test microphone + wake-word recognition locally and print what Sudou hears")
    p.add_argument("--seconds", type=float, default=8.0, help="How long to listen (default 8)")
    p.add_argument("--config", help="Path to config.toml")
    p.set_defaults(func=cmd_mic_test)

    p = sub.add_parser("models", help="List models available on an Ollama profile")
    p.add_argument("--config", help="Path to config.toml")
    p.add_argument("--profile", help="Profile name (default: active profile)")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser("install-service", help="Install the systemd user unit and desktop launcher")
    p.add_argument("--config", help="Path to config.toml to pass to the service/app")
    p.add_argument("--enable", action="store_true", help="Also enable and start the service now")
    p.set_defaults(func=cmd_install_service)

    p = sub.add_parser("uninstall-service", help="Remove the systemd user unit and desktop launcher")
    p.add_argument("--disable", action="store_true", help="Also stop and disable the running service")
    p.set_defaults(func=cmd_uninstall_service)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
