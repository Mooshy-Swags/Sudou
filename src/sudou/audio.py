"""Always-listening voice pipeline: microphone capture, VAD, endpointing and wake-word flow.

Threading model
---------------
One background thread per :class:`VoiceSession` reads 16 kHz mono PCM from
sounddevice (or ``parecord`` as a fallback), runs a stateful Silero VAD over
512-sample frames, cuts utterances at pauses, and transcribes them with
faster-whisper:

* In **wake** mode only the fast wake model listens.  An utterance must contain
  the wake word ("Sudou" in English or Japanese spellings); otherwise it is
  discarded and never leaves the machine.
* Saying just the wake word opens an **await** window for a follow-up command.
  Saying "Sudou, open Firefox" handles both in one utterance (re-transcribed with
  the larger command model for accuracy).
* After a reply the daemon un-mutes into **followup** mode, so follow-up
  questions work without repeating the wake word until the window expires.
* While the assistant thinks or speaks (and while the user has paused it) the
  capture queue is drained and ignored, which also prevents the assistant from
  hearing its own text-to-speech output.

Callbacks are invoked from the pipeline thread; the daemon marshals them onto
its asyncio loop.
"""

from __future__ import annotations

import logging
import math
import os
import queue
import select
import subprocess
import threading
import time
from collections import deque
from typing import Any, Callable, Protocol

import numpy as np

from .config import AudioConfig, Config
from .stt import STTError, WhisperSTT
from .wake import detect_text_language, is_cancel_phrase, match_wake_word

log = logging.getLogger("sudou.audio")

SAMPLE_RATE = 16000
FRAME_SAMPLES = 512
FRAME_MS = 1000.0 * FRAME_SAMPLES / SAMPLE_RATE  # 32 ms


class AudioCaptureError(RuntimeError):
    pass


# ------------------------------------------------------------------------- VAD


class SileroFrameVAD:
    """Stateful frame-level Silero VAD (v6 ONNX model bundled with faster-whisper)."""

    def __init__(self) -> None:
        import onnxruntime as ort
        from faster_whisper.utils import get_assets_path

        model_path = os.path.join(get_assets_path(), "silero_vad_v6.onnx")
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 4
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"], sess_options=options)
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((1, 64), dtype=np.float32)

    def feed(self, frame: np.ndarray) -> float:
        x = np.asarray(frame, dtype=np.float32).reshape(1, FRAME_SAMPLES)
        inp = np.concatenate([self._ctx, x], axis=1)
        out, self._h, self._c = self.session.run(None, {"input": inp, "h": self._h, "c": self._c})
        self._ctx = x[:, -64:].copy()
        return float(np.asarray(out).reshape(-1)[0])


class EnergyFrameVAD:
    """Fallback VAD using an adaptive noise floor (used only if Silero can't load)."""

    def __init__(self) -> None:
        self._noise = 0.006

    def reset(self) -> None:
        # Keep the learned noise floor across utterances.
        return None

    def feed(self, frame: np.ndarray) -> float:
        x = np.asarray(frame, dtype=np.float32)
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        if rms < self._noise * 2.2:
            self._noise = 0.97 * self._noise + 0.03 * rms
        threshold = max(0.012, self._noise * 3.5)
        return 1.0 if rms > threshold else 0.0


def make_frame_vad() -> Any:
    try:
        return SileroFrameVAD()
    except Exception as exc:  # pragma: no cover - depends on optional onnxruntime
        log.warning("Silero VAD unavailable (%s); using energy VAD fallback", exc)
        return EnergyFrameVAD()


# ------------------------------------------------------------------- segmenter


class UtteranceSegmenter:
    """Cuts a continuous PCM stream into utterances using frame-level speech probabilities."""

    def __init__(
        self,
        vad: Any,
        *,
        start_threshold: float = 0.5,
        end_threshold: float = 0.35,
        end_silence_ms: int = 650,
        min_speech_ms: int = 250,
        max_utterance_s: float = 15.0,
        pre_roll_ms: int = 300,
        start_frames: int = 2,
    ) -> None:
        self.vad = vad
        self.start_threshold = float(start_threshold)
        self.end_threshold = float(min(end_threshold, start_threshold))
        self.end_silence_frames = max(1, int(round(end_silence_ms / FRAME_MS)))
        self.min_voiced_frames = max(1, int(round(min_speech_ms / FRAME_MS)) - start_frames)
        self.max_frames = max(2, int(max_utterance_s * 1000 / FRAME_MS))
        self.start_frames = max(1, int(start_frames))
        self.pre_roll_frames = max(0, int(round(pre_roll_ms / FRAME_MS)))
        self._preroll: deque[np.ndarray] = deque(maxlen=self.pre_roll_frames)
        self._buf: list[np.ndarray] = []
        self._active = False
        self._start_count = 0
        self._voiced_frames = 0
        self._silence_frames = 0
        self._leftover = np.zeros(0, dtype=np.int16)
        self._vad = vad

    @property
    def active(self) -> bool:
        return self._active

    @property
    def capturing(self) -> bool:
        """True while speech is being collected (including the onset frames)."""

        return self._active or self._start_count > 0

    def reset(self) -> None:
        self._preroll.clear()
        self._buf = []
        self._active = False
        self._start_count = 0
        self._voiced_frames = 0
        self._silence_frames = 0
        self._leftover = np.zeros(0, dtype=np.int16)
        self._vad.reset()

    def feed(self, pcm: np.ndarray) -> list[np.ndarray]:
        """Feed int16 samples at 16 kHz; returns zero or more complete utterances."""

        if pcm is None or len(pcm) == 0:
            return []
        pcm = np.asarray(pcm)
        if pcm.dtype != np.int16:
            pcm = pcm.astype(np.int16)
        if pcm.ndim > 1:
            pcm = pcm.reshape(-1)
        data = np.concatenate([self._leftover, pcm]) if self._leftover.size else pcm
        n_frames = len(data) // FRAME_SAMPLES
        self._leftover = data[n_frames * FRAME_SAMPLES :].copy()
        utterances: list[np.ndarray] = []
        for i in range(n_frames):
            frame = data[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES]
            done = self._process_frame(frame)
            if done is not None:
                utterances.append(done)
        return utterances

    def _process_frame(self, frame: np.ndarray) -> np.ndarray | None:
        prob = float(self._vad.feed(frame.astype(np.float32) / 32768.0))
        if not self._active:
            if self.pre_roll_frames > 0:
                self._preroll.append(frame.copy())
            if prob >= self.start_threshold:
                self._start_count += 1
            else:
                self._start_count = 0
            if self._start_count >= self.start_frames:
                self._active = True
                self._buf = [f.copy() for f in self._preroll]
                self._preroll.clear()
                self._voiced_frames = self.start_frames
                self._silence_frames = 0
                self._start_count = 0
            return None

        self._buf.append(frame.copy())
        if prob >= self.end_threshold:
            self._silence_frames = 0
            self._voiced_frames += 1
        else:
            self._silence_frames += 1

        end_by_silence = self._silence_frames >= self.end_silence_frames
        end_by_length = len(self._buf) >= self.max_frames
        if not (end_by_silence or end_by_length):
            return None

        if end_by_silence and self._silence_frames:
            keep = self._buf[: max(0, len(self._buf) - self._silence_frames)]
        else:
            keep = self._buf
        voiced = self._voiced_frames
        utterance = np.concatenate(keep) if keep else np.zeros(0, dtype=np.int16)

        # Reset for the next utterance.
        self._active = False
        self._buf = []
        self._preroll.clear()
        self._voiced_frames = 0
        self._silence_frames = 0
        self._start_count = 0
        self._vad.reset()

        if voiced >= self.min_voiced_frames and len(utterance) >= int(SAMPLE_RATE * 0.1):
            return utterance
        return None


# --------------------------------------------------------------- audio capture


class CaptureSource(Protocol):
    def start(self) -> None: ...
    def read(self, timeout: float) -> np.ndarray | None: ...
    def drain(self) -> None: ...
    def close(self) -> None: ...


class SoundDeviceSource:
    def __init__(self, device: str = "") -> None:
        import sounddevice as sd

        self._sd = sd
        self._device: int | str | None = None
        if device.strip():
            text = device.strip()
            self._device = int(text) if text.isdigit() else text
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=256)
        self._stream: Any = None

    def _callback(self, indata: Any, frames: int, time_info: Any, status: Any) -> None:
        try:
            self._queue.put_nowait(np.asarray(indata[:, 0], dtype=np.int16).copy())
        except queue.Full:
            pass

    def start(self) -> None:
        self._stream = self._sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_SAMPLES,
            device=self._device,
            callback=self._callback,
        )
        self._stream.start()

    def read(self, timeout: float) -> np.ndarray | None:
        try:
            return self._queue.get(timeout=max(0.001, timeout))
        except queue.Empty:
            return None

    def drain(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def close(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass


class ParecordSource:
    """Fallback capture using PulseAudio/PipeWire's ``parecord`` CLI."""

    def __init__(self, device: str = "") -> None:
        self._device = device.strip()
        self._proc: subprocess.Popen[bytes] | None = None
        self._carry = b""

    def start(self) -> None:
        cmd = ["parecord", "--raw", "--format=s16le", "--rate=16000", "--channels=1"]
        if self._device:
            cmd.append(f"--device={self._device}")
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        if self._proc.stdout is None:
            raise AudioCaptureError("parecord did not provide a stdout pipe")

    def read(self, timeout: float) -> np.ndarray | None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise AudioCaptureError("parecord is not running")
        fd = proc.stdout.fileno()
        ready, _, _ = select.select([fd], [], [], max(0.0, timeout))
        if not ready:
            return None
        data = os.read(fd, FRAME_SAMPLES * 2 * 8)
        if not data:
            detail = ""
            if proc.stderr is not None:
                try:
                    detail = proc.stderr.read().decode("utf-8", "replace").strip()
                except Exception:
                    pass
            raise AudioCaptureError("parecord stopped unexpectedly" + (f": {detail}" if detail else ""))
        data = self._carry + data
        usable = len(data) - (len(data) % 2)
        self._carry = data[usable:]
        return np.frombuffer(data[:usable], dtype=np.int16).copy()

    def drain(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        fd = proc.stdout.fileno()
        while True:
            ready, _, _ = select.select([fd], [], [], 0)
            if not ready:
                return
            if not os.read(fd, 65536):
                return

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def list_input_devices() -> list[dict[str, Any]]:
    """Enumerate PortAudio input devices for the microphone picker in Settings."""

    try:
        import sounddevice as sd
    except Exception as exc:  # pragma: no cover - depends on host libs
        log.warning("Could not import sounddevice to list inputs: %s", exc)
        return []
    devices: list[dict[str, Any]] = []
    try:
        default_device = sd.default.device
        default_in = default_device[0] if isinstance(default_device, (list, tuple)) else default_device
    except Exception:
        default_in = -1
    try:
        for index, dev in enumerate(sd.query_devices()):
            channels = int(dev.get("max_input_channels") or 0)
            if channels <= 0:
                continue
            devices.append(
                {
                    "index": int(index),
                    "name": str(dev.get("name") or f"Device {index}"),
                    "channels": channels,
                    "default": index == default_in,
                }
            )
    except Exception as exc:  # pragma: no cover - depends on host libs
        log.warning("Could not enumerate audio input devices: %s", exc)
    return devices


def open_capture(cfg: AudioConfig) -> CaptureSource:
    order = ["sounddevice", "parecord"] if cfg.backend == "auto" else [cfg.backend]
    errors: list[str] = []
    for backend in order:
        source: CaptureSource | None = None
        try:
            source = SoundDeviceSource(cfg.input_device) if backend == "sounddevice" else ParecordSource(cfg.input_device)
            source.start()
            return source
        except Exception as exc:
            errors.append(f"{backend}: {exc}")
            if source is not None:
                try:
                    source.close()
                except Exception:
                    pass
    raise AudioCaptureError("Could not open the microphone (" + "; ".join(errors) + ")")


# ----------------------------------------------------------------- voice session


StatusCb = Callable[[str], None]
LangCb = Callable[[str], None]
CommandCb = Callable[[str, str], None]
ErrorCb = Callable[[str], None]
HeardCb = Callable[[str, str], None]
LevelCb = Callable[[float], None]


def pcm_input_level(block: np.ndarray) -> float:
    """Perceptual 0..1 loudness for a block of 16 kHz int16 microphone audio.

    Maps roughly -55..-15 dBFS to 0..1 so normal speech reads clearly while a
    quiet room stays near zero.  Used for the app's reactive visualisations.
    """

    if block is None or len(block) == 0:
        return 0.0
    x = np.asarray(block, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean((x / 32768.0) ** 2)))
    db = 20.0 * math.log10(max(rms, 1e-6))
    return max(0.0, min(1.0, (db + 55.0) / 40.0))


class VoiceSession:
    """Runs the microphone pipeline in a background thread."""

    def __init__(
        self,
        cfg: Config,
        stt: WhisperSTT,
        *,
        on_status: StatusCb,
        on_wake: LangCb,
        on_command: CommandCb,
        on_error: ErrorCb,
        on_heard: HeardCb | None = None,
        on_level: LevelCb | None = None,
    ) -> None:
        self.cfg = cfg
        self.stt = stt
        self._on_status = on_status
        self._on_wake = on_wake
        self._on_command = on_command
        self._on_error = on_error
        self._on_heard = on_heard
        self._on_level = on_level
        self._last_level_ts = 0.0

        self._stop = threading.Event()
        self._paused = threading.Event()
        self._muted = threading.Event()
        self._lock = threading.Lock()
        self._pending_mode: str | None = "wake"
        self._thread: threading.Thread | None = None
        self._source: CaptureSource | None = None
        self._segmenter: UtteranceSegmenter | None = None
        self._mode = "wake"
        self._deadline: float | None = None
        self.status = "starting"

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._emit_status("starting")
        self._thread = threading.Thread(target=self._run, name="sudou-voice", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=4.0)
        source = self._source
        if source is not None:
            try:
                source.close()
            except Exception:
                pass

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------- control API
    def set_muted(self, muted: bool, mode: str | None = None) -> None:
        """Mute the pipeline, or un-mute it into ``mode`` ("wake", "conversation", "confirm")."""

        with self._lock:
            if muted:
                self._muted.set()
                self._pending_mode = None
            else:
                self._pending_mode = mode or "wake"
                self._muted.clear()

    def pause(self) -> None:
        self._paused.set()

    def resume(self) -> None:
        # Resuming must also clear an automatic mute that was applied while
        # Sudou was thinking/speaking (e.g. when Pause was pressed mid-turn);
        # otherwise the voice thread would stay stuck in the muted branch.
        with self._lock:
            self._muted.clear()
            self._pending_mode = "wake"
        self._paused.clear()

    def toggle_listening(self) -> str | None:
        """Toggle between wake-word mode and Listening mode (manual activation).

        Returns the resulting status (``"awake"`` when entering Listening mode,
        ``"listening"`` when returning to wake-word mode), or ``None`` if the
        pipeline is paused/muted or busy with a command.
        """

        if self._paused.is_set() or self._stop.is_set() or self._muted.is_set():
            return None
        with self._lock:
            pending = self._pending_mode
            if pending is not None:
                if pending == "listen":
                    self._pending_mode = "wake"
                    return "listening"
                if pending == "wake":
                    self._pending_mode = "listen"
                    return "awake"
                if pending == "conversation":
                    self._pending_mode = "wake"
                    return "listening"
                return None
            if self._mode == "wake":
                self._pending_mode = "listen"
                return "awake"
            if self._mode in ("await", "followup"):
                self._pending_mode = "wake"
                return "listening"
            return None

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    # ----------------------------------------------------------------- helpers
    def _emit_status(self, status: str) -> None:
        if status == self.status:
            return
        self.status = status
        try:
            self._on_status(status)
        except Exception:  # pragma: no cover - callback safety
            log.exception("on_status callback failed")

    def _lang_hint(self) -> str | None:
        language = getattr(self.cfg.stt, "language", "auto")
        return language if language in ("en", "ja") else None

    def _take_pending(self) -> str | None:
        with self._lock:
            pending = self._pending_mode
            self._pending_mode = None
            return pending

    def _mode_window(self, mode: str) -> float:
        if mode == "followup":
            return max(0.0, float(self.cfg.audio.followup_seconds))
        if mode == "confirm":
            return 300.0
        return max(0.0, float(self.cfg.audio.wake_ack_seconds))

    def _check_deadlines(self, segmenter: Any, now: float | None = None) -> None:
        """Expire awake windows only after a period of *silence*.

        A listening/follow-up/confirmation window must never close while the
        user is still speaking.  While the segmenter is collecting speech we
        restart the idle countdown, so ``wake_ack_seconds`` effectively means
        "how long to wait for the user to start speaking"; once speech begins,
        the utterance is allowed to finish (up to ``max_utterance_seconds``)
        and is handled as the command under Listening mode.
        """

        if self._deadline is None or self._mode not in ("await", "followup", "confirm"):
            return
        now = time.monotonic() if now is None else now
        if bool(getattr(segmenter, "capturing", False)):
            self._deadline = now + self._mode_window(self._mode)
            return
        if now >= self._deadline:
            self._mode = "wake"
            self._deadline = None
            self._emit_status("listening")

    def _enter_mode(self, request: str, source: CaptureSource, segmenter: UtteranceSegmenter) -> None:
        now = time.monotonic()
        if request == "conversation":
            self._mode = "followup"
            self._deadline = now + self._mode_window("followup")
            status = "awake"
        elif request == "confirm":
            self._mode = "confirm"
            self._deadline = now + self._mode_window("confirm")
            status = "awake"
        elif request == "listen":
            # Manual activation (clicking the orb): behave like a wake-only
            # utterance and wait for the next utterance as the command.
            self._mode = "await"
            self._deadline = now + self._mode_window("await")
            status = "awake"
        else:
            self._mode = "wake"
            self._deadline = None
            status = "listening"
        segmenter.reset()
        source.drain()
        self._emit_status(status)

    @staticmethod
    def _discard(source: CaptureSource, timeout: float) -> None:
        try:
            source.read(timeout)
        except AudioCaptureError:
            raise
        except Exception:
            pass

    # --------------------------------------------------------------- main loop
    def _run(self) -> None:
        source: CaptureSource | None = None
        try:
            source = open_capture(self.cfg.audio)
            self._source = source
            segmenter = UtteranceSegmenter(
                make_frame_vad(),
                start_threshold=self.cfg.audio.vad_threshold,
                end_silence_ms=self.cfg.audio.end_silence_ms,
                min_speech_ms=self.cfg.audio.min_utterance_ms,
                max_utterance_s=self.cfg.audio.max_utterance_seconds,
            )
            self._segmenter = segmenter
            self._enter_mode("wake", source, segmenter)
            was_muted = False

            while not self._stop.is_set():
                if self._paused.is_set():
                    self._emit_status("paused")
                    self._discard(source, 0.1)
                    segmenter.reset()
                    self._mode = "wake"
                    self._deadline = None
                    with self._lock:
                        self._pending_mode = None
                    was_muted = True
                    continue

                if self._muted.is_set():
                    self._discard(source, 0.05)
                    segmenter.reset()
                    self._mode = "wait"
                    self._deadline = None
                    was_muted = True
                    continue

                pending = self._take_pending()
                if was_muted or pending is not None:
                    self._enter_mode(pending or "wake", source, segmenter)
                    was_muted = False

                if self._mode == "wait":
                    # A command was handed to the daemon; ignore audio until it
                    # mutes us or explicitly re-arms a mode.  Do not flip
                    # ``was_muted`` here: only an actual mute/un-mute (or an
                    # explicit re-arm) should start listening again.
                    self._discard(source, 0.05)
                    segmenter.reset()
                    continue

                self._check_deadlines(segmenter)

                timeout = 0.05 if self._mode in ("await", "followup", "confirm") else 0.25
                block = source.read(timeout)
                if block is None or len(block) == 0:
                    continue
                if self._on_level is not None:
                    now_level = time.monotonic()
                    if now_level - self._last_level_ts >= 0.05:
                        self._last_level_ts = now_level
                        try:
                            self._on_level(pcm_input_level(block))
                        except Exception:  # pragma: no cover - observer safety
                            log.debug("Input-level callback failed", exc_info=True)
                for utterance in segmenter.feed(block):
                    self._handle_utterance(utterance)
                    if self._mode == "wait":
                        break

        except AudioCaptureError as exc:
            log.error("Audio capture failed: %s", exc)
            self._emit_status("error")
            self._notify_error(str(exc))
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("Voice pipeline crashed")
            self._emit_status("error")
            self._notify_error(f"Voice pipeline error: {exc}")
        finally:
            if source is not None:
                try:
                    source.close()
                except Exception:
                    pass
            self._source = None

    def _notify_error(self, message: str) -> None:
        try:
            self._on_error(message)
        except Exception:
            log.exception("on_error callback failed")

    # ------------------------------------------------------------- utterances
    def _handle_utterance(self, utterance: np.ndarray) -> None:
        mode = self._mode
        lang_hint = self._lang_hint()
        try:
            if mode == "wake":
                transcript = self.stt.transcribe("wake", utterance, language=lang_hint)
                text = transcript.text.strip()
                if not text:
                    log.debug("Utterance of %.2fs produced no transcript", len(utterance) / SAMPLE_RATE)
                    return
                log.debug("Heard in wake mode (%.2fs, %s): %r", len(utterance) / SAMPLE_RATE, transcript.language, text)
                matched, remainder = match_wake_word(
                    text,
                    self.cfg.audio.wake_words,
                    fuzzy=bool(getattr(self.cfg.audio, "wake_fuzzy", True)),
                )
                if not matched:
                    log.debug("Ignoring utterance without wake word: %r", text)
                    if bool(getattr(self.cfg.audio, "debug_hear_all", False)):
                        # Diagnostics mode: keep the local transcript visible in the
                        # journal and app caption so wake-word tuning is possible.
                        log.info("Heard without wake word (lang=%s): %r", transcript.language, text)
                        if self._on_heard is not None:
                            try:
                                self._on_heard(text, transcript.language)
                            except Exception:  # pragma: no cover - callback safety
                                log.exception("on_heard callback failed")
                    return

                two_step = bool(getattr(self.cfg.audio, "two_step_wake", True))
                lang = detect_text_language(text, hint=transcript.language)
                if not remainder:
                    # Wake-only utterance: enter Listening (green/awake) mode as
                    # soon as the wake word is recognised and wait for the next
                    # utterance as the command.
                    log.info("Wake word detected (lang=%s, wake-only; entering listening mode)", lang)
                    self._mode = "await"
                    self._deadline = time.monotonic() + self._mode_window("await")
                    self._emit_status("awake")
                    self._on_wake(lang)
                    return

                # Wake word plus words in the same utterance.  Always switch into
                # Listening mode first (green status + chime + wake event), then
                # treat the remaining words as the command so nothing spoken after
                # "Sudou" is dropped — whether or not two-step wake is enabled.
                if two_step:
                    log.info(
                        "Wake word detected (lang=%s, entering listening mode and handling %d same-utterance chars)",
                        lang,
                        len(remainder),
                    )
                    self._mode = "await"
                    self._deadline = time.monotonic() + self._mode_window("await")
                    self._emit_status("awake")
                    self._on_wake(lang)

                # Re-transcribe with the command model for accuracy when it is a
                # different model (or when in one-breath mode).
                used = transcript
                ja_command_model = (getattr(self.cfg.stt, "command_model_ja", "") or "").strip()
                command_model_for_lang = (
                    ja_command_model if lang_hint == "ja" and ja_command_model else self.cfg.stt.command_model
                )
                needs_retranscribe = (
                    self.cfg.stt.wake_model != command_model_for_lang
                    or self.cfg.stt.wake_beam_size != self.cfg.stt.command_beam_size
                    or (lang_hint is None and bool(ja_command_model) and ja_command_model != self.cfg.stt.wake_model)
                )
                if needs_retranscribe:
                    try:
                        command_transcript = self.stt.transcribe("command", utterance, language=lang_hint)
                        if command_transcript.text.strip():
                            matched_again, remainder_again = match_wake_word(
                                command_transcript.text, self.cfg.audio.wake_words
                            )
                            if matched_again and remainder_again:
                                used = command_transcript
                                remainder = remainder_again
                    except STTError as exc:
                        log.warning("Command-model transcription failed, using wake transcript: %s", exc)
                if not two_step:
                    log.info("Wake word detected (lang=%s, command=yes, %d chars)", used.language, len(remainder))
                    self._on_wake(used.language)
                self._mode = "wait"
                self._on_command(remainder, used.language)
                return

            if mode == "confirm":
                transcript = self.stt.transcribe("command", utterance, language=lang_hint)
                text = transcript.text.strip()
                if not text:
                    return
                self._mode = "wait"
                self._on_command(text, transcript.language)
                return

            if mode in ("await", "followup"):
                transcript = self.stt.transcribe("command", utterance, language=lang_hint)
                text = transcript.text.strip()
                if not text:
                    return
                matched, remainder = match_wake_word(text, self.cfg.audio.wake_words)
                if matched and not remainder:
                    # Wake word repeated while awake: acknowledge and refresh timer.
                    lang = detect_text_language(text, hint=transcript.language)
                    window = (
                        float(self.cfg.audio.followup_seconds)
                        if mode == "followup"
                        else float(self.cfg.audio.wake_ack_seconds)
                    )
                    self._deadline = time.monotonic() + window
                    self._emit_status("awake")
                    self._on_wake(lang)
                    return
                if matched and remainder:
                    text = remainder
                if is_cancel_phrase(text):
                    self._mode = "wake"
                    self._deadline = None
                    self._emit_status("listening")
                    return
                self._mode = "wait"
                self._on_command(text, transcript.language)
        except STTError as exc:
            log.warning("Transcription error: %s", exc)
            self._notify_error(f"Transcription failed: {exc}")
            if self._mode == "wait":
                self._mode = "wake"
                self._deadline = None
                self._emit_status("listening")
