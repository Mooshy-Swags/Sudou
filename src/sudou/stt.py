"""Speech-to-text with faster-whisper (multilingual + Japanese-specialised).

* The wake-word pass uses the multilingual ``wake_model`` (``small``) with a
  prompt that biases Whisper toward spelling the wake word "Sudou"; a Japanese
  prompt is used when the language is Japanese.
* Command passes use ``command_model`` for English/auto detection and switch to
  the Japanese-specialised ``command_model_ja`` (kotoba-whisper) for Japanese.
  In auto mode, a quick multilingual pass detects Japanese and then re-runs the
  Japanese model on the same audio.
* If CUDA is available (GPU + the CUDA runtime libraries in the venv), models
  run on the GPU (kotoba-whisper transcribes ~2 s of audio in ~0.3–0.4 s on an
  RTX 3060); otherwise they fall back to CPU int8.
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import STTConfig
from .wake import normalize_whisper_language

log = logging.getLogger("sudou.stt")

SAMPLE_RATE = 16000

_CUDA_PRELOAD_DONE = False
_CUDA_PRELOAD_OK = False


def _preload_cuda_libs() -> bool:
    """Load cuBLAS/cuDNN bundled in the venv via pip ``nvidia-*`` packages.

    CTranslate2 loads these lazily with dlopen; preloading them with
    RTLD_GLOBAL is the standard way to make GPU inference work without
    touching the system's LD_LIBRARY_PATH.
    """

    global _CUDA_PRELOAD_DONE, _CUDA_PRELOAD_OK
    if _CUDA_PRELOAD_DONE:
        return _CUDA_PRELOAD_OK
    _CUDA_PRELOAD_DONE = True
    try:
        spec = importlib.util.find_spec("nvidia")
        if spec is None or not spec.submodule_search_locations:
            _CUDA_PRELOAD_OK = False
            return False
        base = Path(list(spec.submodule_search_locations)[0])
        loaded_any = False
        for sub in ("cublas", "cudnn"):
            lib_dir = base / sub / "lib"
            if not lib_dir.is_dir():
                continue
            for library in sorted(lib_dir.glob("*.so*")):
                if not library.is_file():
                    continue
                try:
                    ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)
                    loaded_any = True
                except OSError as exc:
                    log.debug("Could not preload %s: %s", library.name, exc)
        _CUDA_PRELOAD_OK = loaded_any
    except Exception as exc:  # pragma: no cover - depends on host packages
        log.debug("CUDA library preload failed: %s", exc)
        _CUDA_PRELOAD_OK = False
    return _CUDA_PRELOAD_OK


def cuda_available() -> bool:
    """True if CTranslate2 can see a CUDA device with its runtime libraries loaded."""

    if not _preload_cuda_libs():
        return False
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


class STTError(RuntimeError):
    pass


@dataclass
class Transcript:
    text: str = ""
    language: str = "en"
    language_probability: float = 0.0
    model: str = ""
    duration: float = 0.0


class WhisperSTT:
    """Lazily loads the faster-whisper models selected by the configuration."""

    def __init__(self, cfg: STTConfig, model_root: Path) -> None:
        self.cfg = cfg
        self.model_root = Path(model_root)
        self._models: dict[str, Any] = {}
        self._lock = threading.Lock()
        self.device_used = ""
        self.compute_type_used = ""

    # ------------------------------------------------------------------ loading
    def _choose_device(self) -> tuple[str, str]:
        requested = getattr(self.cfg, "device", "auto")
        compute_type = (self.cfg.compute_type or "int8").strip()
        if requested in ("auto", "cuda") and cuda_available():
            cuda_compute = {
                "int8": "int8_float16",
                "auto": "int8_float16",
                "int8_float16": "int8_float16",
                "float16": "float16",
                "float32": "float32",
                "int8_float32": "int8_float32",
            }.get(compute_type, "int8_float16")
            return "cuda", cuda_compute
        if requested == "cuda":
            log.warning("CUDA requested for STT but no usable GPU/CUDA runtime was found; falling back to CPU")
        cpu_compute = compute_type if compute_type in ("int8", "float32", "int8_float32") else "int8"
        return "cpu", cpu_compute

    def _resolve_model_ref(self, name: str) -> str:
        """Locate a locally installed CTranslate2 model directory.

        faster-whisper only accepts a fixed set of short model names (tiny, small,
        large-v3, ...) or Hugging Face repo ids; a custom name like
        ``kotoba-whisper-v2.0-faster`` must be passed as a filesystem path.
        """

        name = name.strip()
        local_dir = Path(name).expanduser()
        if not local_dir.is_absolute():
            local_dir = self.model_root / local_dir
        if (local_dir / "model.bin").is_file():
            return str(local_dir.resolve())
        return name

    def _get_model(self, name: str) -> Any:
        existing = self._models.get(name)
        if existing is not None:
            return existing
        from faster_whisper import WhisperModel

        self.model_root.mkdir(parents=True, exist_ok=True)
        model_ref = self._resolve_model_ref(name)
        device, compute = self._choose_device()
        try:
            model = WhisperModel(
                model_ref,
                device=device,
                compute_type=compute,
                cpu_threads=self.cfg.cpu_threads,
                download_root=str(self.model_root),
                num_workers=1,
            )
        except Exception as exc:
            if device == "cuda":
                log.warning("Failed to load %s on CUDA (%s); retrying on CPU", name, exc)
                device, compute = "cpu", "int8"
                model = WhisperModel(
                    model_ref,
                    device=device,
                    compute_type=compute,
                    cpu_threads=self.cfg.cpu_threads,
                    download_root=str(self.model_root),
                    num_workers=1,
                )
            else:
                raise STTError(f"Could not load Whisper model {name!r}: {exc}") from exc
        self._models[name] = model
        self.device_used = device
        self.compute_type_used = compute
        log.info("Loaded Whisper model %s on %s (%s)", name, device, compute)
        return model

    def _ja_command_model(self) -> str:
        return (getattr(self.cfg, "command_model_ja", "") or "").strip()

    def load(self) -> None:
        """Load the models needed at startup (blocking).

        With language = "ja", the wake model and the Japanese command model are
        loaded; otherwise the multilingual wake/command models are loaded and
        the Japanese-specialised command model is loaded lazily on first use.
        """

        with self._lock:
            self._get_model(self.cfg.wake_model)
            if getattr(self.cfg, "language", "auto") == "ja" and self._ja_command_model():
                self._get_model(self._ja_command_model())
            else:
                self._get_model(self.cfg.command_model)

    @property
    def loaded(self) -> bool:
        return bool(self._models)

    def describe(self) -> str:
        if not self._models:
            return "not loaded"
        return f"{', '.join(self._models)} on {self.device_used} ({self.compute_type_used})"

    # --------------------------------------------------------------- transcribe
    def _wake_prompt(self, lang_arg: str | None) -> str | None:
        prompt = getattr(self.cfg, "wake_prompt", None)
        if lang_arg == "ja":
            ja_prompt = getattr(self.cfg, "wake_prompt_ja", None)
            if isinstance(ja_prompt, str) and ja_prompt.strip():
                prompt = ja_prompt
        if isinstance(prompt, str) and prompt.strip():
            return prompt.strip()
        return None

    def _run_once(
        self,
        model_name: str,
        audio: np.ndarray,
        beam_size: int,
        lang_arg: str | None,
        prompt: str | None,
        duration: float,
    ) -> Transcript:
        with self._lock:
            try:
                model = self._get_model(model_name)
                segments, info = model.transcribe(
                    audio,
                    language=lang_arg,
                    beam_size=beam_size,
                    best_of=1,
                    temperature=0.0,
                    condition_on_previous_text=False,
                    vad_filter=False,
                    without_timestamps=True,
                    word_timestamps=False,
                    initial_prompt=prompt,
                )
                parts: list[str] = []
                for seg in segments:
                    # Drop obvious non-speech hallucinations (background noise etc.).
                    if seg.no_speech_prob > 0.85 and seg.avg_logprob < -0.9:
                        continue
                    piece = (seg.text or "").strip()
                    if piece:
                        parts.append(piece)
            except STTError:
                raise
            except Exception as exc:
                raise STTError(f"Transcription failed: {exc}") from exc

        text = re.sub(r"\s+", " ", " ".join(parts)).strip()
        if not text:
            return Transcript(text="", language=lang_arg or "en", model=model_name, duration=duration)

        whisper_lang = getattr(info, "language", None) or lang_arg
        language = normalize_whisper_language(whisper_lang, text, hint=lang_arg)
        return Transcript(
            text=text,
            language=language,
            language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
            model=model_name,
            duration=duration,
        )

    def transcribe(
        self,
        kind: str,
        audio_i16: np.ndarray,
        language: str | None = None,
    ) -> Transcript:
        """Transcribe 16 kHz mono int16 PCM.

        ``kind`` is ``"wake"`` (wake-word pass with prompt bias) or ``"command"``
        (command transcription, using the Japanese-specialised model when the
        language is Japanese).  ``language`` may be ``"en"``, ``"ja"`` or None
        for automatic detection per utterance.
        """

        if audio_i16.size == 0:
            return Transcript()
        if audio_i16.dtype != np.int16:
            audio_i16 = np.asarray(audio_i16, dtype=np.int16)
        audio = audio_i16.astype(np.float32) / 32768.0
        duration = len(audio) / SAMPLE_RATE
        lang_arg = language if language in ("en", "ja") else None

        if kind == "wake":
            model_name = self.cfg.wake_model
            beam_size = max(1, int(self.cfg.wake_beam_size))
            return self._run_once(
                model_name,
                audio,
                beam_size,
                lang_arg,
                self._wake_prompt(lang_arg),
                duration,
            )

        beam_size = max(1, int(self.cfg.command_beam_size))
        ja_model = self._ja_command_model()
        if lang_arg == "ja" and ja_model:
            return self._run_once(ja_model, audio, beam_size, "ja", None, duration)

        model_name = self.cfg.command_model
        result = self._run_once(model_name, audio, beam_size, lang_arg, None, duration)
        # Auto language mode: if the multilingual pass detected Japanese, re-run
        # the Japanese-specialised model for a more accurate transcript.
        if lang_arg is None and ja_model and ja_model != model_name and result.text and result.language == "ja":
            try:
                refined = self._run_once(ja_model, audio, beam_size, "ja", None, duration)
                if refined.text:
                    return refined
            except STTError as exc:
                log.warning("Japanese model %s failed (%s); keeping %s result", ja_model, exc, model_name)
        return result
