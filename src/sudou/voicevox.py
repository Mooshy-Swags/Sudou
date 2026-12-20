"""Optional VOICEVOX engine backend for high-quality Japanese TTS.

VOICEVOX is a separate local HTTP server (https://voicevox.hiroshiba.jp/).
Sudou starts a bundled/installed engine on demand (127.0.0.1:50021 by default)
and talks to its public HTTP API:

    POST /audio_query?text=...&speaker=<style id>
    POST /synthesis?speaker=<style id>   (JSON body -> WAV)

If an engine is already running at the configured URL, it is reused and not
stopped when the daemon exits.  Only an engine process started by Sudou is
terminated on shutdown.
"""

from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .config import TTSConfig, data_dir

log = logging.getLogger("sudou.voicevox")

DEFAULT_URL = "http://127.0.0.1:50021"


class VoicevoxError(RuntimeError):
    pass


def _voicevox_base(cfg: TTSConfig) -> Path:
    if getattr(cfg, "voicevox_dir", ""):
        return Path(cfg.voicevox_dir).expanduser()
    return data_dir() / "models" / "voicevox" / "engine"


def voicevox_engine_dir(cfg: TTSConfig) -> Path:
    base = _voicevox_base(cfg)
    if base.is_file():
        return base.parent
    # Allow pointing at either the engine directory or its parent/extracted folder.
    for candidate in (base, base / "linux-cpu-x64", base / "engine"):
        if (candidate / "run").is_file():
            return candidate
    return base


def voicevox_run_path(cfg: TTSConfig) -> Path | None:
    base = _voicevox_base(cfg)
    if base.is_file():
        return base if base.name == "run" else None
    for candidate in (base, base / "linux-cpu-x64", base / "engine"):
        if (candidate / "run").is_file():
            return candidate / "run"
    return None


class VoicevoxEngine:
    """Lazily starts and talks to a VOICEVOX engine."""

    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        self.url = (getattr(cfg, "voicevox_url", "") or DEFAULT_URL).rstrip("/")
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._owns_process = False
        self._speakers: dict[str, dict[str, int]] | None = None
        self._log_handle: Any = None

    # ------------------------------------------------------------------ HTTP
    def _request(self, method: str, path: str, body: bytes | None = None, timeout: float = 15.0) -> bytes:
        request = urllib.request.Request(f"{self.url}{path}", data=body, method=method)
        if body is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - local URL
                return response.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:300]
            except Exception:
                pass
            raise VoicevoxError(f"VOICEVOX returned HTTP {exc.code}: {detail or exc.reason}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise VoicevoxError(f"Cannot reach VOICEVOX at {self.url}: {exc}") from exc

    def _get_json(self, path: str, timeout: float = 3.0) -> Any:
        return json.loads(self._request("GET", path, timeout=timeout).decode("utf-8"))

    def is_running(self) -> bool:
        try:
            self._get_json("/version", timeout=1.5)
            return True
        except Exception:
            return False

    # --------------------------------------------------------------- process
    def _log_tail(self, limit: int = 500) -> str:
        try:
            text = self._log_path.read_text(encoding="utf-8", errors="replace")
            return text[-limit:].strip()
        except Exception:
            return ""

    def _find_engine_log(self) -> Path:
        return data_dir() / "models" / "voicevox" / "engine.log"

    def _start_engine(self) -> None:
        run_path = voicevox_run_path(self.cfg)
        if run_path is None:
            raise VoicevoxError(
                "VOICEVOX engine is not installed. Install it into "
                f"{voicevox_engine_dir(self.cfg)} (or set tts.voicevox_dir / tts.voicevox_url)."
            )
        parsed = urllib.parse.urlparse(self.url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 50021
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise VoicevoxError(
                f"VOICEVOX at {self.url} is not running and only local engines can be started automatically."
            )
        log_path = self._find_engine_log()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_path = log_path
        try:
            self._log_handle = open(log_path, "ab")
        except OSError:
            self._log_handle = subprocess.DEVNULL
        log.info("Starting VOICEVOX engine: %s (port %s)", run_path, port)
        try:
            self._proc = subprocess.Popen(
                [str(run_path), "--host", host, "--port", str(port)],
                cwd=str(run_path.parent),
                stdin=subprocess.DEVNULL,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as exc:
            raise VoicevoxError(f"Could not start VOICEVOX engine at {run_path}: {exc}") from exc
        self._owns_process = True
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if self.is_running():
                log.info("VOICEVOX engine is ready at %s", self.url)
                return
            if self._proc.poll() is not None:
                tail = self._log_tail()
                self._owns_process = False
                raise VoicevoxError(f"VOICEVOX engine exited with code {self._proc.returncode}. {tail}")
            time.sleep(0.4)
        self._terminate_owned()
        raise VoicevoxError(f"VOICEVOX engine did not become ready within 60s. {self._log_tail()}")

    def ensure_running_sync(self) -> None:
        with self._lock:
            if self.is_running():
                return
            self._start_engine()

    def _terminate_owned(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and self._owns_process and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._owns_process = False
        handle = self._log_handle
        self._log_handle = None
        if handle not in (None, subprocess.DEVNULL):
            try:
                handle.close()
            except Exception:
                pass

    def shutdown(self) -> None:
        with self._lock:
            self._terminate_owned()
            self._speakers = None

    # ---------------------------------------------------------------- voices
    def speakers_sync(self, refresh: bool = False) -> list[dict[str, Any]]:
        self.ensure_running_sync()
        try:
            speakers = self._get_json("/speakers", timeout=8.0)
        except VoicevoxError:
            raise
        except Exception as exc:
            raise VoicevoxError(f"Invalid /speakers response from VOICEVOX: {exc}") from exc
        if not isinstance(speakers, list):
            raise VoicevoxError("Unexpected /speakers response from VOICEVOX")
        mapping: dict[str, dict[str, int]] = {}
        for speaker in speakers:
            if not isinstance(speaker, dict) or not speaker.get("name"):
                continue
            styles: dict[str, int] = {}
            for style in speaker.get("styles") or []:
                if isinstance(style, dict) and style.get("name") is not None and style.get("id") is not None:
                    styles[str(style["name"])] = int(style["id"])
            mapping[str(speaker["name"])] = styles
        self._speakers = mapping
        return speakers

    def style_id(self, speaker_name: str, style_name: str) -> int:
        if self._speakers is None:
            self.speakers_sync()
        styles = (self._speakers or {}).get(speaker_name)
        if not styles:
            raise VoicevoxError(
                f"VOICEVOX speaker {speaker_name!r} is not available in this engine version. "
                "Choose another voice in Settings → Voice."
            )
        if style_name in styles:
            return styles[style_name]
        # Fall back to the speaker's first style if the named style is missing.
        return next(iter(styles.values()))

    # ------------------------------------------------------------ synthesis
    def synthesize_sync(self, text: str, speaker_name: str, style_name: str, speed: float = 1.0) -> tuple[np.ndarray, int]:
        self.ensure_running_sync()
        style_id = self.style_id(speaker_name, style_name)
        query_params = urllib.parse.urlencode({"text": text, "speaker": style_id})
        try:
            query = json.loads(self._request("POST", f"/audio_query?{query_params}", body=b"", timeout=20.0).decode("utf-8"))
            if not isinstance(query, dict):
                raise VoicevoxError("Unexpected audio_query response from VOICEVOX")
            query["speedScale"] = max(0.5, min(2.0, float(speed)))
            synthesis_params = urllib.parse.urlencode({"speaker": style_id})
            wav_bytes = self._request(
                "POST",
                f"/synthesis?{synthesis_params}",
                body=json.dumps(query, ensure_ascii=False).encode("utf-8"),
                timeout=60.0,
            )
        except VoicevoxError:
            raise
        except Exception as exc:
            raise VoicevoxError(f"VOICEVOX synthesis failed: {exc}") from exc
        samples, sample_rate = wav_bytes_to_samples(wav_bytes)
        if samples.size == 0:
            raise VoicevoxError("VOICEVOX produced empty audio")
        return samples, sample_rate


def wav_bytes_to_samples(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode 16-bit PCM WAV bytes into mono float32 samples."""

    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if width != 2:
        raise VoicevoxError(f"Unsupported WAV sample width from VOICEVOX: {width * 8} bit")
    data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, int(sample_rate)
