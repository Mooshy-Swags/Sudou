"""Text-to-speech: local Kokoro (English + Japanese) with desktop audio playback."""

from __future__ import annotations

import asyncio
import io
import logging
import math
import os
import re
import shutil
import tempfile
import threading
import urllib.request
import wave
from contextlib import suppress
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .config import TTSConfig, data_dir

log = logging.getLogger("sudou.tts")

KOKORO_VERSION = "model-files-v1.1"
KOKORO_FILES = {
    "kokoro-v1.0.onnx": f"https://github.com/thewh1teagle/kokoro-onnx/releases/download/{KOKORO_VERSION}/kokoro-v1.0.onnx",
    "voices-v1.0.bin": f"https://github.com/thewh1teagle/kokoro-onnx/releases/download/{KOKORO_VERSION}/voices-v1.0.bin",
}

# ---------------------------------------------------------------------- voices
# Kokoro-82M v1.0 ships 54 voice styles across 9 languages.  Sudou's bilingual
# mode speaks English and Japanese, so all 33 English/Japanese voices are
# offered here.  Quality grades come from the official Kokoro-82M VOICES.md
# (A/A- are best; some voices had very little training audio, which the grade
# reflects).  Keys are the identifiers stored in config.toml.
VOICE_CATALOG: list[dict[str, str]] = [
    # American English — female
    {"key": "af_heart", "name": "Heart", "lang": "en", "accent": "US", "gender": "female", "grade": "A", "note": "Warm and clear — top-rated voice"},
    {"key": "af_bella", "name": "Bella", "lang": "en", "accent": "US", "gender": "female", "grade": "A-", "note": "Expressive, energetic; large training set"},
    {"key": "af_nicole", "name": "Nicole", "lang": "en", "accent": "US", "gender": "female", "grade": "B-", "note": "Soft, breathy, audiobook style"},
    {"key": "af_sarah", "name": "Sarah", "lang": "en", "accent": "US", "gender": "female", "grade": "C+", "note": "Clear and friendly"},
    {"key": "af_aoede", "name": "Aoede", "lang": "en", "accent": "US", "gender": "female", "grade": "C+", "note": "Bright, youthful"},
    {"key": "af_kore", "name": "Kore", "lang": "en", "accent": "US", "gender": "female", "grade": "C+", "note": "Calm and steady"},
    {"key": "af_alloy", "name": "Alloy", "lang": "en", "accent": "US", "gender": "female", "grade": "C", "note": "Neutral, balanced"},
    {"key": "af_nova", "name": "Nova", "lang": "en", "accent": "US", "gender": "female", "grade": "C", "note": "Crisp, modern"},
    {"key": "af_sky", "name": "Sky", "lang": "en", "accent": "US", "gender": "female", "grade": "C-", "note": "Light, youthful"},
    {"key": "af_jessica", "name": "Jessica", "lang": "en", "accent": "US", "gender": "female", "grade": "D", "note": "Expressive; little training data"},
    {"key": "af_river", "name": "River", "lang": "en", "accent": "US", "gender": "female", "grade": "D", "note": "Calm, lower-pitched; little training data"},
    # American English — male
    {"key": "am_fenrir", "name": "Fenrir", "lang": "en", "accent": "US", "gender": "male", "grade": "C+", "note": "Confident and resonant"},
    {"key": "am_michael", "name": "Michael", "lang": "en", "accent": "US", "gender": "male", "grade": "C+", "note": "Warm, mature"},
    {"key": "am_puck", "name": "Puck", "lang": "en", "accent": "US", "gender": "male", "grade": "C+", "note": "Upbeat, playful"},
    {"key": "am_echo", "name": "Echo", "lang": "en", "accent": "US", "gender": "male", "grade": "D", "note": "Smooth, neutral"},
    {"key": "am_eric", "name": "Eric", "lang": "en", "accent": "US", "gender": "male", "grade": "D", "note": "Friendly, casual"},
    {"key": "am_liam", "name": "Liam", "lang": "en", "accent": "US", "gender": "male", "grade": "D", "note": "Young, relaxed"},
    {"key": "am_onyx", "name": "Onyx", "lang": "en", "accent": "US", "gender": "male", "grade": "D", "note": "Deep, authoritative"},
    {"key": "am_adam", "name": "Adam", "lang": "en", "accent": "US", "gender": "male", "grade": "F+", "note": "Standard male; limited training data"},
    {"key": "am_santa", "name": "Santa", "lang": "en", "accent": "US", "gender": "male", "grade": "D-", "note": "Cheerful; very little training data"},
    # British English — female
    {"key": "bf_emma", "name": "Emma", "lang": "en", "accent": "UK", "gender": "female", "grade": "B-", "note": "Soft British; best UK voice"},
    {"key": "bf_isabella", "name": "Isabella", "lang": "en", "accent": "UK", "gender": "female", "grade": "C", "note": "Polished British"},
    {"key": "bf_alice", "name": "Alice", "lang": "en", "accent": "UK", "gender": "female", "grade": "D", "note": "Gentle British; little training data"},
    {"key": "bf_lily", "name": "Lily", "lang": "en", "accent": "UK", "gender": "female", "grade": "D", "note": "Light British; little training data"},
    # British English — male
    {"key": "bm_fable", "name": "Fable", "lang": "en", "accent": "UK", "gender": "male", "grade": "C", "note": "Storyteller British"},
    {"key": "bm_george", "name": "George", "lang": "en", "accent": "UK", "gender": "male", "grade": "C", "note": "Classic British"},
    {"key": "bm_lewis", "name": "Lewis", "lang": "en", "accent": "UK", "gender": "male", "grade": "D+", "note": "Mature British"},
    {"key": "bm_daniel", "name": "Daniel", "lang": "en", "accent": "UK", "gender": "male", "grade": "D", "note": "Neutral British"},
    # Japanese
    {"key": "jf_alpha", "name": "Alpha", "lang": "ja", "accent": "JP", "gender": "female", "grade": "C+", "note": "Clear; best Japanese voice"},
    {"key": "jf_gongitsune", "name": "Gongitsune", "lang": "ja", "accent": "JP", "gender": "female", "grade": "C", "note": "Storyteller style, gentle"},
    {"key": "jf_tebukuro", "name": "Tebukuro", "lang": "ja", "accent": "JP", "gender": "female", "grade": "C", "note": "Gentle, soft-spoken"},
    {"key": "jf_nezumi", "name": "Nezumi", "lang": "ja", "accent": "JP", "gender": "female", "grade": "C-", "note": "Light, youthful"},
    {"key": "jm_kumo", "name": "Kumo", "lang": "ja", "accent": "JP", "gender": "male", "grade": "C-", "note": "Calm male Japanese"},
    # ------------------------------------------------------------------------
    # VOICEVOX voices (engine="voicevox"): optional, higher-quality Japanese
    # voices with several male and female characters.  Requires the VOICEVOX
    # engine (Sudou starts it on demand; see README).  Keys map to
    # (speaker name, style name) resolved through the engine's /speakers API.
    # --- female -----------------------------------------------------------
    {"key": "vv_metan_normal", "name": "四国めたん (ノーマル)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · bright, standard", "engine": "voicevox", "vv_name": "四国めたん", "vv_style": "ノーマル"},
    {"key": "vv_metan_amaama", "name": "四国めたん (あまあま)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · sweet", "engine": "voicevox", "vv_name": "四国めたん", "vv_style": "あまあま"},
    {"key": "vv_metan_tsuntsun", "name": "四国めたん (ツンツン)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · tsundere, crisp", "engine": "voicevox", "vv_name": "四国めたん", "vv_style": "ツンツン"},
    {"key": "vv_metan_sasayaki", "name": "四国めたん (ささやき)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · whisper", "engine": "voicevox", "vv_name": "四国めたん", "vv_style": "ささやき"},
    {"key": "vv_tsumugi_normal", "name": "春日部つむぎ (ノーマル)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · cheerful, friendly", "engine": "voicevox", "vv_name": "春日部つむぎ", "vv_style": "ノーマル"},
    {"key": "vv_hau_normal", "name": "雨晴はう (ノーマル)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · soft, gentle", "engine": "voicevox", "vv_name": "雨晴はう", "vv_style": "ノーマル"},
    {"key": "vv_himari_normal", "name": "冥鳴ひまり (ノーマル)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · calm, composed", "engine": "voicevox", "vv_name": "冥鳴ひまり", "vv_style": "ノーマル"},
    {"key": "vv_sora_normal", "name": "九州そら (ノーマル)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · gentle and clear", "engine": "voicevox", "vv_name": "九州そら", "vv_style": "ノーマル"},
    {"key": "vv_sora_sasayaki", "name": "九州そら (ささやき)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · whisper", "engine": "voicevox", "vv_name": "九州そら", "vv_style": "ささやき"},
    {"key": "vv_ritsu_normal", "name": "波音リツ (ノーマル)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · cool, clear", "engine": "voicevox", "vv_name": "波音リツ", "vv_style": "ノーマル"},
    {"key": "vv_zundamon_normal", "name": "ずんだもん (ノーマル)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · cute mascot voice", "engine": "voicevox", "vv_name": "ずんだもん", "vv_style": "ノーマル"},
    {"key": "vv_zundamon_amaama", "name": "ずんだもん (あまあま)", "lang": "ja", "accent": "JP", "gender": "female", "grade": "", "note": "VOICEVOX · extra sweet mascot", "engine": "voicevox", "vv_name": "ずんだもん", "vv_style": "あまあま"},
    # --- male -------------------------------------------------------------
    {"key": "vv_takehiro_normal", "name": "玄野武宏 (ノーマル)", "lang": "ja", "accent": "JP", "gender": "male", "grade": "", "note": "VOICEVOX · young, clear male", "engine": "voicevox", "vv_name": "玄野武宏", "vv_style": "ノーマル"},
    {"key": "vv_takehiro_yorokobi", "name": "玄野武宏 (喜び)", "lang": "ja", "accent": "JP", "gender": "male", "grade": "", "note": "VOICEVOX · upbeat male", "engine": "voicevox", "vv_name": "玄野武宏", "vv_style": "喜び"},
    {"key": "vv_takehiro_tsungire", "name": "玄野武宏 (ツンギレ)", "lang": "ja", "accent": "JP", "gender": "male", "grade": "", "note": "VOICEVOX · blunt male", "engine": "voicevox", "vv_name": "玄野武宏", "vv_style": "ツンギレ"},
    {"key": "vv_kotaro_normal", "name": "白上虎太郎 (ふつう)", "lang": "ja", "accent": "JP", "gender": "male", "grade": "", "note": "VOICEVOX · boyish, lively male", "engine": "voicevox", "vv_name": "白上虎太郎", "vv_style": "ふつう"},
    {"key": "vv_ryusei_normal", "name": "青山龍星 (ノーマル)", "lang": "ja", "accent": "JP", "gender": "male", "grade": "", "note": "VOICEVOX · deep, calm male", "engine": "voicevox", "vv_name": "青山龍星", "vv_style": "ノーマル"},
    {"key": "vv_ryusei_shittori", "name": "青山龍星 (しっとり)", "lang": "ja", "accent": "JP", "gender": "male", "grade": "", "note": "VOICEVOX · low, soothing male", "engine": "voicevox", "vv_name": "青山龍星", "vv_style": "しっとり"},
    {"key": "vv_ryusei_sasayaki", "name": "青山龍星 (囁き)", "lang": "ja", "accent": "JP", "gender": "male", "grade": "", "note": "VOICEVOX · whispered male", "engine": "voicevox", "vv_name": "青山龍星", "vv_style": "囁き"},
    {"key": "vv_chibishikiji_normal", "name": "ちび式じい (ノーマル)", "lang": "ja", "accent": "JP", "gender": "male", "grade": "", "note": "VOICEVOX · elderly male", "engine": "voicevox", "vv_name": "ちび式じい", "vv_style": "ノーマル"},
]

PREVIEW_TEXTS = {
    "en": "Hi, I'm Sudou, your voice assistant. This is what I sound like. How do you like this voice?",
    "ja": "こんにちは、スドウです。この声はどうですか？",
}

# English words that commonly appear inside Japanese replies; converted to
# katakana before Japanese phonemisation (Cutlet otherwise leaves raw Latin
# letters, which are not in Kokoro's vocabulary and get silently dropped).
_ENGLISH_KATAKANA = {
    "firefox": "ファイアフォックス",
    "chrome": "クローム",
    "chromium": "クロミウム",
    "github": "ギットハブ",
    "git": "ギット",
    "youtube": "ユーチューブ",
    "discord": "ディスコード",
    "spotify": "スポティファイ",
    "linux": "リナックス",
    "claude": "クロード",
    "code": "コード",
    "vscode": "ブイエスコード",
    "ok": "オーケー",
    "okay": "オーケー",
    "ai": "エーアイ",
    "pc": "ピーシー",
    "url": "ユーアールエル",
    "app": "アプリ",
    "wifi": "ワイファイ",
    "wi-fi": "ワイファイ",
    "email": "イーメール",
    "e-mail": "イーメール",
}


def _english_word_to_katakana(word: str) -> str:
    mapped = _ENGLISH_KATAKANA.get(word.lower())
    if mapped:
        return mapped
    try:
        import pyopenjtalk

        kana = pyopenjtalk.g2p(word, kana=True) or ""
        # pyopenjtalk spells unknown letter sequences one letter at a time;
        # still better than dropping the word, but skip obvious failures.
        if kana and "?" not in kana:
            return kana
    except Exception:
        pass
    return word


def voice_catalog(lang: str | None = None) -> list[dict[str, str]]:
    """All selectable voices (optionally only for one language: "en" or "ja")."""

    return [dict(v) for v in VOICE_CATALOG if lang is None or v["lang"] == lang]


def voice_keys_for(lang: str) -> list[str]:
    return [v["key"] for v in VOICE_CATALOG if v["lang"] == lang]


def voice_info(key: str) -> dict[str, str] | None:
    for voice in VOICE_CATALOG:
        if voice["key"] == key:
            return dict(voice)
    return None


def voice_display(key: str) -> str:
    info = voice_info(key)
    if info is None:
        return key
    if info.get("engine") == "voicevox":
        return f"{info['name']} — {info['accent']} {info['gender']} · VOICEVOX ({key})"
    grade = f" · grade {info['grade']}" if info.get("grade") else ""
    return f"{info['name']} — {info['accent']} {info['gender']}{grade} ({key})"


class TTSUnavailable(RuntimeError):
    pass


def kokoro_model_dir(cfg: TTSConfig) -> Path:
    if cfg.model_dir:
        return Path(cfg.model_dir).expanduser()
    return data_dir() / "models" / "kokoro"


def clean_text_for_speech(text: str, max_chars: int = 600) -> str:
    """Turn a chat reply into something that sounds natural when spoken."""

    if not text:
        return ""
    s = text
    # Fenced code blocks are read as a short note instead of symbol soup.
    s = re.sub(r"```.*?```", " (code block omitted) ", s, flags=re.DOTALL)
    # Markdown links -> label; bare URLs -> "link".
    s = re.sub(r"\[([^\]]+)\]\((?:https?://)[^)]+\)", r"\1", s)
    s = re.sub(r"https?://\S+", "link", s)
    # Headings, bullets, emphasis, inline code.
    s = re.sub(r"^\s{0,3}#{1,6}\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*[-*+]\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"[*_`~#>|]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) <= max_chars:
        return s
    clipped = s[:max_chars]
    cut = max(clipped.rfind("。"), clipped.rfind("！"), clipped.rfind("？"), clipped.rfind(". "), clipped.rfind("! "), clipped.rfind("? "))
    if cut >= max_chars * 0.5:
        return clipped[: cut + 1].strip()
    return clipped.rsplit(" ", 1)[0].strip() + "…"


def speech_envelope(samples: np.ndarray, sample_rate: int, fps: float = 30.0) -> list[float]:
    """Loudness envelope (0..1) of synthesized speech, one value per video frame.

    Used by the desktop app's particle visualisation so the animation follows
    what Sudou is actually saying (including pauses between words).
    """

    data = np.asarray(samples, dtype=np.float32).reshape(-1)
    if data.size == 0 or sample_rate <= 0:
        return []
    hop = max(1, int(sample_rate / max(1.0, fps)))
    n_frames = int(math.ceil(data.size / hop))
    pad = n_frames * hop - data.size
    if pad:
        data = np.pad(data, (0, pad))
    frames = data.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    reference = float(np.percentile(rms, 97)) if n_frames > 1 else float(rms[0])
    reference = max(reference * 0.85, 1e-4)
    env = np.clip(rms / reference, 0.0, 1.0) ** 0.65
    smoothed: list[float] = []
    current = 0.0
    for value in env:
        v = float(value)
        # fast attack, slower release — keeps the visuals lively but not jittery
        current = current * 0.45 + v * 0.55 if v > current else current * 0.75 + v * 0.25
        smoothed.append(max(0.0, min(1.0, current)))
    return smoothed


def samples_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    pcm = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm16.tobytes())
    return buffer.getvalue()


def make_chime_wav() -> bytes:
    """A clear two-note wake acknowledgement (about a quarter of a second)."""

    rate = 24000
    parts: list[np.ndarray] = []
    for freq, duration in ((880.0, 0.09), (1318.5, 0.14)):
        n = int(rate * duration)
        t = np.arange(n, dtype=np.float32) / rate
        tone = 0.32 * np.sin(2 * math.pi * freq * t)
        fade = max(1, int(rate * 0.012))
        envelope = np.ones(n, dtype=np.float32)
        envelope[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        envelope[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
        parts.append(tone * envelope)
        parts.append(np.zeros(int(rate * 0.02), dtype=np.float32))
    return samples_to_wav_bytes(np.concatenate(parts), rate)


class KokoroBackend:
    """Wraps kokoro-onnx with a Japanese G2P path (misaki + pyopenjtalk/Cutlet)."""

    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        self.model_dir = kokoro_model_dir(cfg)
        self._ja_g2p: Any = None
        self._ja_g2p_failed = False
        self.ja_backend = "espeak"
        model_path = self._ensure_file("kokoro-v1.0.onnx")
        voices_path = self._ensure_file("voices-v1.0.bin")

        from kokoro_onnx import Kokoro

        self.kokoro = Kokoro(str(model_path), str(voices_path))
        self.voices = set(self.kokoro.voices.keys())
        if not self.voices:
            raise TTSUnavailable("Kokoro voices file contains no voices")

    def _ensure_file(self, filename: str) -> Path:
        target = self.model_dir / filename
        if target.exists() and target.stat().st_size > 1000:
            return target
        if not self.cfg.auto_download:
            raise TTSUnavailable(f"Missing Kokoro model file {target} (auto_download is disabled)")
        url = KOKORO_FILES[filename]
        self.model_dir.mkdir(parents=True, exist_ok=True)
        part = target.with_suffix(target.suffix + ".part")
        log.info("Downloading Kokoro %s -> %s", filename, target)
        try:
            with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as handle:  # noqa: S310
                total = int(response.headers.get("Content-Length") or 0)
                done = 0
                last_logged = 0
                while True:
                    chunk = response.read(1024 * 256)
                    if not chunk:
                        break
                    handle.write(chunk)
                    done += len(chunk)
                    if done - last_logged >= 20 * 1024 * 1024:
                        last_logged = done
                        pct = f" ({done * 100 // total}%)" if total else ""
                        log.info("Kokoro %s: %.0f MB%s", filename, done / 1e6, pct)
            os.replace(part, target)
        except Exception as exc:
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass
            raise TTSUnavailable(f"Failed to download Kokoro model {filename}: {exc}") from exc
        return target

    def _pick_voice(self, lang: str, voice: str | None = None) -> str:
        if voice and voice in self.voices:
            return voice
        preferred = self.cfg.voice_ja if lang == "ja" else self.cfg.voice_en
        if preferred in self.voices:
            return preferred
        if voice:
            # Unknown override (e.g. saved from another voice pack): fall through
            # to a sensible voice for the language, with a trace in the log.
            log.warning("Requested voice %r is not in the voices file", voice)
        prefixes = ("jf_", "jm_", "af_", "am_", "bf_", "bm_") if lang == "ja" else ("af_", "am_", "bf_", "bm_")
        for candidate in sorted(self.voices):
            if candidate.startswith(prefixes):
                log.warning("Voice %r not available; using %r", voice or preferred, candidate)
                return candidate
        raise TTSUnavailable(f"No {lang} voice available in Kokoro voices file")

    def _get_ja_g2p(self) -> Any:
        if self._ja_g2p is not None:
            return self._ja_g2p
        if self._ja_g2p_failed:
            return None
        try:
            from misaki import ja

            # Official Kokoro path: Cutlet (with the unidic dictionary).  Its
            # IPA output matches Kokoro's vocabulary exactly (zero dropped
            # phonemes); the pyopenjtalk fallback emits ASCII 'g', 'ᶉ' and
            # pitch markers that Kokoro silently drops, which badly distorts
            # the speech.
            try:
                self._ja_g2p = ja.JAG2P()  # Cutlet
                self.ja_backend = "cutlet"
                return self._ja_g2p
            except Exception as exc:
                log.warning("Cutlet Japanese G2P unavailable (%s); falling back to pyopenjtalk", exc)
            self._ja_g2p = ja.JAG2P(version="pyopenjtalk")
            self.ja_backend = "pyopenjtalk"
            return self._ja_g2p
        except Exception as exc:  # pragma: no cover - optional dependency path
            log.warning("Japanese G2P unavailable (%s); trying espeak fallback", exc)
            self._ja_g2p_failed = True
            return None

    @staticmethod
    def _prepare_ja_text(text: str) -> str:
        """Convert embedded English words to katakana so the Japanese voice
        actually pronounces them instead of dropping the letters."""

        return re.sub(r"[A-Za-z][A-Za-z0-9_.+-]*", lambda m: _english_word_to_katakana(m.group(0)), text)

    def synthesize(self, text: str, lang: str, voice: str | None = None) -> tuple[np.ndarray, int]:
        voice = self._pick_voice(lang, voice)
        speed = self.cfg.speed
        if lang == "ja":
            g2p = self._get_ja_g2p()
            if g2p is not None:
                try:
                    ja_text = self._prepare_ja_text(text)
                    phonemes, _tokens = g2p(ja_text)
                    samples, sr = self.kokoro.create(phonemes, voice=voice, speed=speed, is_phonemes=True)
                    if len(samples) > 0:
                        return samples, sr
                except Exception as exc:
                    log.warning("misaki Japanese G2P failed (%s); using espeak tokenizer", exc)
            samples, sr = self.kokoro.create(text, voice=voice, speed=speed, lang="ja")
        else:
            samples, sr = self.kokoro.create(text, voice=voice, speed=speed, lang="en-us")
        if len(samples) == 0:
            raise TTSUnavailable("Kokoro produced empty audio")
        return samples, sr


class TTSEngine:
    """High-level TTS facade used by the daemon.

    * ``speak()`` synthesises in a worker thread and plays through paplay/pw-play/aplay.
    * Playback is serialised; ``stop()`` interrupts the current utterance, whether it
      is still being synthesised or already playing.  ``last_stopped`` tells callers
      a ``False`` return was a deliberate interruption rather than a failure.
    * Failures never propagate to the conversation: they are logged and exposed via ``last_error``.
    """

    def __init__(self, cfg: TTSConfig) -> None:
        self.cfg = cfg
        self._backend: Any = None
        self._backend_lock = threading.Lock()
        self._voicevox: Any = None
        self._voicevox_lock = threading.Lock()
        self._speak_lock: asyncio.Lock | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._state_lock = threading.Lock()
        self._active_stop: threading.Event | None = None
        self._active_stop_async: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None
        self._cleanup_tasks: set[asyncio.Task[Any]] = set()
        self._chime_wav = make_chime_wav()
        self.last_error: str | None = None
        self.last_stopped = False
        self.ready = False
        # Optional observer for live speech levels (0..1) while speaking; used by
        # the daemon to stream voice_level events to the app's particle mode.
        self.level_callback: Callable[[float], None] | None = None
        # Optional notifier invoked whenever an utterance starts or stops, so
        # clients can keep "speaking" controls in sync (including confirmation
        # prompts that run while the agent status is awaiting_confirmation).
        self.status_callback: Callable[[], None] | None = None

    # ------------------------------------------------------------------ backend
    def _ensure_backend_sync(self) -> Any:
        with self._backend_lock:
            if self._backend is not None:
                return self._backend
            if not self.cfg.enabled or self.cfg.engine == "none":
                raise TTSUnavailable("TTS is disabled")
            self._backend = KokoroBackend(self.cfg)
            return self._backend

    def _ensure_voicevox_sync(self) -> Any:
        from .voicevox import VoicevoxEngine

        with self._voicevox_lock:
            if self._voicevox is not None and getattr(self._voicevox, "cfg", None) is not self.cfg:
                try:
                    self._voicevox.shutdown()
                except Exception:
                    pass
                self._voicevox = None
            if self._voicevox is None:
                self._voicevox = VoicevoxEngine(self.cfg)
            return self._voicevox

    async def prepare(self) -> bool:
        """Load (and if needed download) the Kokoro TTS backend. Returns True on success."""

        if not self.cfg.enabled or self.cfg.engine == "none":
            return False
        if self._backend is not None:
            return True
        try:
            await asyncio.to_thread(self._ensure_backend_sync)
            self.ready = True
            self.last_error = None
            log.info("Kokoro TTS ready (%d voices)", len(getattr(self._backend, "voices", ())))
            return True
        except Exception as exc:
            self.ready = False
            self.last_error = str(exc)
            log.warning("TTS unavailable: %s", exc)
            return False

    @property
    def is_speaking(self) -> bool:
        with self._state_lock:
            event = self._active_stop
        # True from the moment synthesis starts until playback finishes or a
        # stop is requested; once stop() sets the event it is immediately False
        # even if the player process has not been reaped yet.
        return event is not None and not event.is_set()

    # ----------------------------------------------------------------- playback
    @staticmethod
    def _player() -> str | None:
        for name in ("paplay", "pw-play", "aplay"):
            path = shutil.which(name)
            if path:
                return path
        return None

    async def _play_wav_bytes(self, wav_bytes: bytes) -> None:
        with self._state_lock:
            stop_event = self._active_stop
        if stop_event is not None and stop_event.is_set():
            return  # interrupted before playback began
        player = self._player()
        if player is None:
            raise TTSUnavailable("No audio player found (install pulseaudio-utils/pipewire-audio for paplay)")
        fd, path = tempfile.mkstemp(prefix="sudou-tts-", suffix=".wav")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(wav_bytes)
            proc = await asyncio.create_subprocess_exec(
                player,
                path,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
            self._proc = proc
            # stop() may have run while the player process was spawning.
            if stop_event is not None and stop_event.is_set() and proc.returncode is None:
                with suppress(ProcessLookupError):
                    proc.terminate()
            try:
                _out, err = await proc.communicate()
            except asyncio.CancelledError:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
                raise
            finally:
                if self._proc is proc:
                    self._proc = None
            stopped = stop_event is not None and stop_event.is_set()
            if proc.returncode not in (0, None) and not stopped:
                detail = err.decode("utf-8", "replace").strip() if err else ""
                raise TTSUnavailable(f"Audio playback failed ({os.path.basename(player)} exited {proc.returncode}): {detail}")
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def _emit_level(self, level: float) -> None:
        callback = self.level_callback
        if callback is None:
            return
        try:
            callback(max(0.0, min(1.0, float(level))))
        except Exception:  # pragma: no cover - observer must never break speech
            log.debug("Speech-level callback failed", exc_info=True)

    def _notify_status(self) -> None:
        callback = self.status_callback
        if callback is None:
            return
        try:
            callback()
        except Exception:  # pragma: no cover - observer must never break speech
            log.debug("TTS status callback failed", exc_info=True)

    def _hand_off_speak_lock(self, lock: asyncio.Lock, synth_task: asyncio.Task[Any]) -> None:
        """Release *lock* only after an abandoned synthesis worker has finished.

        The worker thread running ONNX or the VOICEVOX HTTP call cannot be
        cancelled, so a cleanup task keeps the speak lock occupied until it
        returns.  The stopped utterance can finish immediately while any next
        ``speak()`` waits safely instead of racing the backend.
        """

        async def release_when_done() -> None:
            try:
                await synth_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                log.warning("TTS synthesis failed after stop: %s", exc)
            finally:
                lock.release()

        task = asyncio.create_task(release_when_done(), name="sudou-tts-stop-cleanup")
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    async def _play_with_envelope(self, wav_bytes: bytes, envelope: list[float], fps: float = 30.0) -> None:
        """Play audio while emitting its loudness envelope at *fps* for the UI."""

        play_task = asyncio.create_task(self._play_wav_bytes(wav_bytes))
        loop = asyncio.get_running_loop()
        interval = 1.0 / max(1.0, fps)
        started = loop.time()
        try:
            for index, level in enumerate(envelope):
                if play_task.done():
                    break
                delay = started + index * interval - loop.time()
                if delay > 0:
                    await asyncio.sleep(delay)
                self._emit_level(level)
            await play_task
        except asyncio.CancelledError:
            if not play_task.done():
                play_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await play_task
            raise
        except Exception:
            if not play_task.done():
                play_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await play_task
            raise
        finally:
            self._emit_level(0.0)

    def _speak_lock_for_loop(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._speak_lock is None or self._loop is not loop:
            self._speak_lock = asyncio.Lock()
            self._loop = loop
        return self._speak_lock

    async def speak(self, text: str, lang: str = "en", voice: str | None = None) -> bool:
        """Speak *text* (optionally with a specific Kokoro *voice* key).
        Returns True if audio was played, False if skipped/failed."""

        if not self.cfg.enabled or self.cfg.engine == "none":
            return False
        lang = "ja" if lang == "ja" else "en"
        clean = clean_text_for_speech(text, self.cfg.max_chars)
        if not clean:
            return False
        chosen_voice = str(voice) if voice else (self.cfg.voice_ja if lang == "ja" else self.cfg.voice_en)
        info = voice_info(chosen_voice) or {}
        lock = self._speak_lock_for_loop()
        await lock.acquire()
        lock_handed_off = False
        stop_event = threading.Event()
        stop_async = asyncio.Event()
        loop = asyncio.get_running_loop()
        with self._state_lock:
            self._active_stop = stop_event
            self._active_stop_async = (loop, stop_async)
        self.last_stopped = False
        self._notify_status()
        try:
            async def synthesize() -> tuple[Any, int]:
                if info.get("engine") == "voicevox":
                    # VOICEVOX voices are Japanese only; use the optional engine backend.
                    engine = await asyncio.to_thread(self._ensure_voicevox_sync)
                    result = await asyncio.to_thread(
                        engine.synthesize_sync,
                        clean,
                        str(info.get("vv_name") or ""),
                        str(info.get("vv_style") or "ノーマル"),
                        float(self.cfg.speed),
                    )
                else:
                    backend = await asyncio.to_thread(self._ensure_backend_sync)
                    result = await asyncio.to_thread(backend.synthesize, clean, lang, voice)
                self.ready = True
                return result

            synth_task = asyncio.create_task(synthesize(), name="sudou-tts-synth")
            stop_wait = asyncio.create_task(stop_async.wait(), name="sudou-tts-stop-wait")
            try:
                done, _pending = await asyncio.wait({synth_task, stop_wait}, return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                if not stop_wait.done():
                    stop_wait.cancel()
                if not synth_task.done():
                    synth_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await stop_wait
                with suppress(asyncio.CancelledError, Exception):
                    await synth_task
                raise
            finally:
                if not stop_wait.done():
                    stop_wait.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await stop_wait

            if stop_wait.done() and stop_async.is_set() and not synth_task.done():
                # Interrupted while the worker thread is still synthesising.
                # Return promptly so the conversation can finish and the mic
                # reopens; the cleanup task holds the speak lock until the
                # worker finishes so the next utterance cannot race the backend.
                self.last_stopped = True
                self.last_error = None
                lock_handed_off = True
                self._hand_off_speak_lock(lock, synth_task)
                return False

            if not synth_task.done():
                synth_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await synth_task
                raise TTSUnavailable("Speech synthesis was interrupted")
            samples, sr = synth_task.result()
            if stop_event.is_set():
                self.last_stopped = True
                self.last_error = None
                return False
            wav = samples_to_wav_bytes(samples, sr)
            envelope = speech_envelope(samples, sr)
            await self._play_with_envelope(wav, envelope)
            if stop_event.is_set():
                self.last_stopped = True
                self.last_error = None
                return False
            self.last_error = None
            return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if stop_event.is_set():
                # Terminating the player makes communicate() exit non-zero;
                # that is a deliberate stop, not a playback error.
                self.last_stopped = True
                self.last_error = None
                return False
            self.last_error = str(exc)
            log.warning("TTS speak failed: %s", exc)
            return False
        finally:
            with self._state_lock:
                if self._active_stop is stop_event:
                    self._active_stop = None
                    self._active_stop_async = None
            self._notify_status()
            if not lock_handed_off:
                lock.release()

    async def play_chime(self) -> None:
        if not self.cfg.chime:
            return
        lock = self._speak_lock_for_loop()
        async with lock:
            try:
                await self._play_wav_bytes(self._chime_wav)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.debug("Chime could not play: %s", exc)

    def stop(self) -> bool:
        """Interrupt the current utterance (synthesis or playback).

        Safe to call from the event loop or another thread.  Returns True if an
        utterance was active and has been asked to stop.
        """

        stopped = False
        with self._state_lock:
            event = self._active_stop
            waiter = self._active_stop_async
        if event is not None and not event.is_set():
            event.set()
            stopped = True
            if waiter is not None:
                loop, async_event = waiter
                try:
                    loop.call_soon_threadsafe(async_event.set)
                except RuntimeError:
                    pass
            self._notify_status()
        proc = self._proc
        if proc is not None and proc.returncode is None:
            try:
                proc.terminate()
                stopped = True
            except ProcessLookupError:
                pass
            except Exception:
                log.debug("Could not terminate audio player", exc_info=True)
        return stopped

    def shutdown(self) -> None:
        """Stop playback and shut down any VOICEVOX engine started by Sudou."""

        self.stop()
        engine = self._voicevox
        self._voicevox = None
        if engine is not None:
            try:
                engine.shutdown()
            except Exception:
                log.debug("Error shutting down VOICEVOX engine", exc_info=True)

    def status(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.cfg.enabled and self.cfg.engine != "none"),
            "ready": self.ready,
            "speaking": self.is_speaking,
            "engine": self.cfg.engine,
            "error": self.last_error,
        }
