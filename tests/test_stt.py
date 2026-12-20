import numpy as np
import pytest

from sudou.config import STTConfig
from sudou.stt import STTError, WhisperSTT


class FakeSegment:
    def __init__(self, text, no_speech_prob=0.1, avg_logprob=-0.2):
        self.text = text
        self.no_speech_prob = no_speech_prob
        self.avg_logprob = avg_logprob


class FakeInfo:
    def __init__(self, language="en", probability=0.95):
        self.language = language
        self.language_probability = probability


class FakeModel:
    def __init__(self, segments, language="en", error=None):
        self.segments = segments
        self.info = FakeInfo(language)
        self.error = error
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return iter(self.segments), self.info

    @property
    def kwargs(self):
        return self.calls[-1] if self.calls else None


def audio():
    return np.zeros(16000, dtype=np.int16)


def make_stt(tmp_path, segments=None, language="en", **cfg_kwargs):
    defaults = dict(command_model_ja="", wake_prompt_ja="", wake_model="small", command_model="small")
    defaults.update(cfg_kwargs)
    cfg = STTConfig(**defaults)
    stt = WhisperSTT(cfg, tmp_path)
    model = FakeModel(segments or [FakeSegment(" hello")], language=language)
    stt._models[cfg.wake_model] = model
    return stt, model, cfg


def test_wake_pass_uses_prompt_and_command_pass_does_not(tmp_path):
    stt, model, cfg = make_stt(tmp_path, [FakeSegment(" Sudou, what time is it?")])
    wake = stt.transcribe("wake", audio(), language=None)
    assert wake.text == "Sudou, what time is it?"
    assert wake.language == "en"
    assert model.kwargs["initial_prompt"] == cfg.wake_prompt
    assert model.kwargs["beam_size"] == cfg.wake_beam_size
    assert model.kwargs["language"] is None

    command = stt.transcribe("command", audio(), language="ja")
    assert model.kwargs["initial_prompt"] is None
    assert model.kwargs["beam_size"] == cfg.command_beam_size
    assert model.kwargs["language"] == "ja"
    assert command.language == "en"  # FakeInfo says en, hint does not override an explicit 'en'


def test_empty_wake_prompt_disables_biasing(tmp_path):
    stt, model, _cfg = make_stt(tmp_path, [FakeSegment("hello")], wake_prompt="   ")
    stt.transcribe("wake", audio())
    assert model.kwargs["initial_prompt"] is None


def test_low_confidence_no_speech_segments_are_filtered(tmp_path):
    stt, _model, _cfg = make_stt(
        tmp_path,
        [
            FakeSegment(" thanks for watching", no_speech_prob=0.95, avg_logprob=-1.5),
            FakeSegment(" what time is it?"),
        ],
    )
    result = stt.transcribe("command", audio())
    assert result.text == "what time is it?"
    assert result.duration == 1.0


def test_empty_audio_returns_empty_transcript(tmp_path):
    stt, _model, _cfg = make_stt(tmp_path, [FakeSegment("should not be used")])
    result = stt.transcribe("wake", np.zeros(0, dtype=np.int16))
    assert result.text == ""


def test_forced_japanese_uses_ja_wake_prompt_and_ja_command_model(tmp_path):
    cfg = STTConfig(
        wake_model="wake-model",
        command_model="cmd-model",
        command_model_ja="ja-model",
        wake_prompt="English wake prompt",
        wake_prompt_ja="スドウのウェイクプロンプト",
        language="ja",
    )
    stt = WhisperSTT(cfg, tmp_path)
    wake_model = FakeModel([FakeSegment(" スドウ、今何時ですか？")], language="ja")
    ja_model = FakeModel([FakeSegment(" 今何時ですか？")], language="ja")
    en_model = FakeModel([FakeSegment(" what time is it?")], language="en")
    stt._models.update({"wake-model": wake_model, "ja-model": ja_model, "cmd-model": en_model})

    wake = stt.transcribe("wake", audio(), language="ja")
    assert wake_model.kwargs["initial_prompt"] == "スドウのウェイクプロンプト"
    assert wake_model.kwargs["language"] == "ja"
    assert wake.language == "ja"

    command = stt.transcribe("command", audio(), language="ja")
    assert command.text == "今何時ですか？"
    assert command.model == "ja-model"
    assert ja_model.kwargs["language"] == "ja"
    assert ja_model.kwargs["initial_prompt"] is None
    assert en_model.calls == []  # multilingual command model is not used for forced Japanese

    english = stt.transcribe("command", audio(), language="en")
    assert english.text == "what time is it?"
    assert english.model == "cmd-model"
    assert en_model.kwargs["language"] == "en"
    assert len(ja_model.calls) == 1


def test_auto_language_detects_japanese_then_refines_with_ja_model(tmp_path):
    cfg = STTConfig(wake_model="small", command_model="small", command_model_ja="ja-model")
    stt = WhisperSTT(cfg, tmp_path)
    base_model = FakeModel([FakeSegment(" 今日は")], language="ja")
    ja_model = FakeModel([FakeSegment(" 今日はいい天気ですね")], language="ja")
    stt._models.update({"small": base_model, "ja-model": ja_model})

    result = stt.transcribe("command", audio(), language=None)
    assert result.text == "今日はいい天気ですね"
    assert result.model == "ja-model"
    assert result.language == "ja"
    assert len(base_model.calls) == 1 and base_model.calls[0]["language"] is None
    assert len(ja_model.calls) == 1 and ja_model.calls[0]["language"] == "ja"
    assert ja_model.calls[0]["initial_prompt"] is None


def test_auto_language_english_does_not_call_ja_model(tmp_path):
    cfg = STTConfig(wake_model="small", command_model="small", command_model_ja="ja-model")
    stt = WhisperSTT(cfg, tmp_path)
    base_model = FakeModel([FakeSegment(" what time is it?")], language="en")
    ja_model = FakeModel([FakeSegment(" 何時ですか")], language="ja")
    stt._models.update({"small": base_model, "ja-model": ja_model})

    result = stt.transcribe("command", audio(), language=None)
    assert result.text == "what time is it?"
    assert result.model == "small"
    assert ja_model.calls == []


def test_auto_language_falls_back_when_ja_model_fails_or_is_empty(tmp_path):
    cfg = STTConfig(wake_model="small", command_model="small", command_model_ja="ja-model")
    for ja_model in (FakeModel([FakeSegment("x")], language="ja", error=RuntimeError("boom")), FakeModel([FakeSegment("")], language="ja")):
        stt = WhisperSTT(cfg, tmp_path)
        base_model = FakeModel([FakeSegment(" 今日は")], language="ja")
        stt._models.update({"small": base_model, "ja-model": ja_model})
        result = stt.transcribe("command", audio(), language=None)
        assert result.text == "今日は"  # keeps the multilingual result instead of failing/returning empty
        assert result.model == "small"


def test_load_selects_models_by_configured_language(tmp_path, monkeypatch):
    loaded = []

    def fake_get_model(self, name):
        loaded.append(name)
        return object()

    monkeypatch.setattr(WhisperSTT, "_get_model", fake_get_model)

    ja_cfg = STTConfig(language="ja", wake_model="wake-m", command_model="cmd-m", command_model_ja="ja-m")
    WhisperSTT(ja_cfg, tmp_path).load()
    assert loaded == ["wake-m", "ja-m"]

    loaded.clear()
    auto_cfg = STTConfig(language="auto", wake_model="wake-m", command_model="cmd-m", command_model_ja="ja-m")
    WhisperSTT(auto_cfg, tmp_path).load()
    assert loaded == ["wake-m", "cmd-m"]  # ja model is lazy in auto mode

    loaded.clear()
    ja_cfg2 = STTConfig(language="ja", wake_model="wake-m", command_model="cmd-m", command_model_ja="")
    WhisperSTT(ja_cfg2, tmp_path).load()
    assert loaded == ["wake-m", "cmd-m"]  # disabled ja model falls back to multilingual command model


def test_custom_model_name_resolves_to_local_install_directory(tmp_path):
    model_dir = tmp_path / "kotoba-whisper-v2.0-faster"
    model_dir.mkdir()
    (model_dir / "model.bin").write_bytes(b"fake")
    stt = WhisperSTT(STTConfig(), tmp_path)
    assert stt._resolve_model_ref("kotoba-whisper-v2.0-faster") == str(model_dir.resolve())
    # Built-in names without a local directory are passed through to faster-whisper.
    assert stt._resolve_model_ref("small") == "small"
    # A Hugging Face repo id is passed through unchanged (auto-download).
    assert stt._resolve_model_ref("org/some-model") == "org/some-model"


def test_device_selection_prefers_cuda_when_available(tmp_path, monkeypatch):
    monkeypatch.setattr("sudou.stt.cuda_available", lambda: True)
    stt = WhisperSTT(STTConfig(device="auto", compute_type="int8"), tmp_path)
    assert stt._choose_device() == ("cuda", "int8_float16")
    stt16 = WhisperSTT(STTConfig(device="cuda", compute_type="float16"), tmp_path)
    assert stt16._choose_device() == ("cuda", "float16")

    monkeypatch.setattr("sudou.stt.cuda_available", lambda: False)
    cpu = WhisperSTT(STTConfig(device="auto", compute_type="int8"), tmp_path)
    assert cpu._choose_device() == ("cpu", "int8")
    requested = WhisperSTT(STTConfig(device="cuda", compute_type="int8"), tmp_path)
    assert requested._choose_device() == ("cpu", "int8")
