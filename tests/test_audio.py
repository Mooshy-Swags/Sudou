import io
import threading
import time
import wave
from collections import deque

import numpy as np
import pytest

import sudou.audio as audio_mod
from sudou.audio import (
    FRAME_SAMPLES,
    EnergyFrameVAD,
    SileroFrameVAD,
    UtteranceSegmenter,
    VoiceSession,
    pcm_input_level,
)
from sudou.config import Config
from sudou.stt import STTError, Transcript
from sudou.tts import (
    VOICE_CATALOG,
    clean_text_for_speech,
    make_chime_wav,
    samples_to_wav_bytes,
    speech_envelope,
    voice_catalog,
    voice_display,
    voice_keys_for,
)


class ScriptedVAD:
    def __init__(self, probs):
        self.probs = list(probs)
        self.index = 0
        self.resets = 0

    def reset(self):
        self.resets += 1

    def feed(self, frame):
        value = self.probs[self.index]
        self.index += 1
        return value


def frames(n, start=0):
    return np.concatenate([np.full(FRAME_SAMPLES, start + i + 1, dtype=np.int16) for i in range(n)])


def seg_for(probs, **kwargs):
    defaults = dict(
        start_threshold=0.5,
        end_threshold=0.35,
        end_silence_ms=96,
        min_speech_ms=128,
        max_utterance_s=5.0,
        pre_roll_ms=64,
        start_frames=2,
    )
    defaults.update(kwargs)
    vad = ScriptedVAD(probs)
    return UtteranceSegmenter(vad, **defaults), vad


def test_segmenter_extracts_utterance_and_trims_trailing_silence():
    probs = [0.1, 0.9, 0.9, 0.8, 0.8, 0.8, 0.1, 0.1, 0.1]
    seg, vad = seg_for(probs)
    utterances = seg.feed(frames(len(probs)))
    assert len(utterances) == 1
    # active buffer: pre-roll frame (1) + trigger (2) + 3 voiced frames = 5 frames; 3 silent tails trimmed.
    assert len(utterances[0]) == 5 * FRAME_SAMPLES
    assert utterances[0][0] == 2  # pre-roll frame 1 (value = index+1)
    assert not seg.active
    assert vad.resets >= 1


def test_segmenter_includes_pre_roll_when_starting_immediately():
    probs = [0.1, 0.1, 0.9, 0.8, 0.8, 0.1, 0.1, 0.1]
    seg, _vad = seg_for(probs, start_frames=1, min_speech_ms=64)
    utterances = seg.feed(frames(len(probs)))
    assert len(utterances) == 1
    # frames 1 (pre-roll) + 2 (trigger) + 3,4 = 4 frames; trailing 3 silent frames trimmed.
    assert len(utterances[0]) == 4 * FRAME_SAMPLES
    assert utterances[0][0] == 2  # frame index 1 (pre-roll) comes first


def test_end_silence_patience_bridges_slow_pauses():
    # Speech, a 1.28 s mid-sentence pause, then more speech, then silence.
    probs = [0.9, 0.9, 0.8, 0.8, 0.8] + [0.1] * 40 + [0.9, 0.9, 0.8, 0.8] + [0.1] * 70
    pcm = frames(len(probs))

    # Patient setting (2.0 s of silence): the pause does not split the utterance.
    patient, _ = seg_for(probs, end_silence_ms=2000, min_speech_ms=128, pre_roll_ms=64, start_frames=2)
    utterances = patient.feed(pcm)
    assert len(utterances) == 1
    # The whole phrase, including both speech runs and the pause, is in one piece.
    assert len(utterances[0]) >= 49 * FRAME_SAMPLES

    # Quick setting (650 ms): the same pause splits it into two utterances.
    quick, _ = seg_for(probs, end_silence_ms=650, min_speech_ms=128, pre_roll_ms=64, start_frames=2)
    assert len(quick.feed(pcm)) == 2


def test_segmenter_rejects_too_short_blips():
    probs = [0.9, 0.9, 0.9, 0.1, 0.1, 0.1]
    seg, _vad = seg_for(probs, min_speech_ms=250)
    assert seg.feed(frames(len(probs))) == []


def test_segmenter_ignores_silence():
    seg, _vad = seg_for([0.05] * 50)
    assert seg.feed(frames(50)) == []
    assert not seg.active


def test_segmenter_cuts_at_max_utterance_length():
    probs = [0.9] * 20
    seg, _vad = seg_for(probs, max_utterance_s=0.256, end_silence_ms=1000)  # 8 frames
    utterances = seg.feed(frames(20))
    assert len(utterances) >= 1
    assert len(utterances[0]) == 8 * FRAME_SAMPLES


def test_segmenter_handles_arbitrary_chunk_sizes_and_multiple_utterances():
    probs = [0.1, 0.9, 0.9, 0.8, 0.8, 0.8, 0.1, 0.1, 0.1, 0.9, 0.9, 0.8, 0.8, 0.8, 0.1, 0.1, 0.1]
    seg, _vad = seg_for(probs, pre_roll_ms=32, min_speech_ms=64)
    pcm = frames(len(probs))
    out = []
    pos = 0
    for chunk in (100, 700, 1000, 1500, 3000, 10_000):
        if pos >= len(pcm):
            break
        out.extend(seg.feed(pcm[pos : pos + chunk]))
        pos += chunk
    if pos < len(pcm):
        out.extend(seg.feed(pcm[pos:]))
    assert len(out) == 2
    assert all(len(u) == 4 * FRAME_SAMPLES for u in out)
    assert [int(u[0]) for u in out] == [3, 11]


def test_pcm_input_level_maps_mic_loudness_perceptually():
    assert pcm_input_level(np.zeros(1600, dtype=np.int16)) == 0.0
    assert pcm_input_level(np.zeros(0, dtype=np.int16)) == 0.0
    quiet = pcm_input_level(np.full(1600, 300, dtype=np.int16))
    normal = pcm_input_level(np.full(1600, 1200, dtype=np.int16))
    loud = pcm_input_level(np.full(1600, 6000, dtype=np.int16))
    assert 0.0 < quiet < normal < loud <= 1.0
    assert loud == pytest.approx(1.0)


def test_energy_vad_distinguishes_silence_from_loud_frames():
    vad = EnergyFrameVAD()
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    for _ in range(20):
        assert vad.feed(silence) < 0.5
    t = np.arange(FRAME_SAMPLES) / 16000.0
    loud = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    assert vad.feed(loud) >= 0.5


def test_silero_vad_loads_and_scores_silence_below_threshold():
    vad = SileroFrameVAD()
    silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    probs = [vad.feed(silence) for _ in range(10)]
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert max(probs) < 0.5
    vad.reset()
    assert vad.feed(silence) < 0.5


def test_silero_segmenter_does_not_trigger_on_silence():
    seg = UtteranceSegmenter(SileroFrameVAD())
    pcm = np.zeros(16000 * 2, dtype=np.int16)
    assert seg.feed(pcm) == []
    assert not seg.active


# ------------------------------------------------------------------ TTS helpers


def test_clean_text_for_speech():
    assert clean_text_for_speech("Hello **world**!") == "Hello world!"
    assert clean_text_for_speech("[docs](https://example.com/a)") == "docs"
    assert "link" in clean_text_for_speech("See https://example.com/very/long/path for details")
    assert "code block omitted" in clean_text_for_speech("Here:\n```python\nprint(1)\n```\nDone.")
    cleaned = clean_text_for_speech("# Title\n- item one\n- item two")
    assert "#" not in cleaned and "- item" not in cleaned
    long_text = "This is a sentence. " * 80
    short = clean_text_for_speech(long_text, max_chars=120)
    assert len(short) <= 121
    assert clean_text_for_speech("") == ""


def test_voice_catalog_lists_bundled_kokoro_voices():
    kokoro = [v for v in VOICE_CATALOG if v.get("engine", "kokoro") == "kokoro"]
    voicevox = [v for v in VOICE_CATALOG if v.get("engine") == "voicevox"]
    assert len(kokoro) == 33
    assert len(voicevox) == 20
    assert len(VOICE_CATALOG) == 53
    keys = [v["key"] for v in VOICE_CATALOG]
    assert len(set(keys)) == 53
    assert len(voice_keys_for("en")) == 28
    ja_keys = voice_keys_for("ja")
    assert ja_keys[:5] == ["jf_alpha", "jf_gongitsune", "jf_tebukuro", "jf_nezumi", "jm_kumo"]
    assert len(ja_keys) == 25
    assert len(voice_catalog("en")) == 28 and len(voice_catalog("ja")) == 25 and len(voice_catalog()) == 53
    assert voice_display("af_heart") == "Heart — US female · grade A (af_heart)"
    assert voice_display("jm_kumo") == "Kumo — JP male · grade C- (jm_kumo)"
    assert voice_display("vv_metan_normal") == "四国めたん (ノーマル) — JP female · VOICEVOX (vv_metan_normal)"
    assert voice_display("unknown_key") == "unknown_key"
    # Both male and female voices exist for Japanese and English.
    for lang in ("en", "ja"):
        genders = {v["gender"] for v in VOICE_CATALOG if v["lang"] == lang}
        assert genders == {"female", "male"}
    # VOICEVOX entries carry the speaker/style names the engine resolves at runtime.
    assert all(v.get("vv_name") and v.get("vv_style") for v in voicevox)
    assert {"vv_metan_normal", "vv_tsumugi_normal", "vv_takehiro_normal", "vv_ryusei_normal"} <= set(keys)
    # Returned copies cannot mutate the catalog.
    copy_list = voice_catalog()
    copy_list[0]["name"] = "Hacked"
    assert voice_catalog()[0]["name"] == "Heart"
    assert all(v["lang"] in ("en", "ja") for v in VOICE_CATALOG)
    assert all(v["gender"] in ("female", "male") for v in VOICE_CATALOG)
    assert all(v["accent"] in ("US", "UK", "JP") for v in VOICE_CATALOG)


def test_voice_catalog_matches_installed_voices_file_if_present():
    from pathlib import Path

    path = Path.home() / ".local/share/sudou/models/kokoro/voices-v1.0.bin"
    if not path.exists():
        pytest.skip("Kokoro voices file not downloaded")
    import numpy as np

    installed = set(np.load(path).files)
    keys = {v["key"] for v in VOICE_CATALOG if v.get("engine", "kokoro") == "kokoro"}
    assert keys <= installed


def test_speech_envelope_for_particle_animation():
    # 1 second at 30 fps -> 30 frames, all zero for silence.
    env = speech_envelope(np.zeros(24000, dtype=np.float32), 24000, fps=30)
    assert len(env) == 30
    assert max(env) == 0.0 and min(env) == 0.0

    t = np.arange(24000, dtype=np.float32) / 24000.0
    tone = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    env = speech_envelope(tone, 24000, fps=30)
    assert 29 <= len(env) <= 31
    assert all(0.0 <= v <= 1.0 for v in env)
    assert max(env) > 0.5
    assert env[-1] > 0.1  # tone continues to the end

    gated = tone.copy()
    gated[:12000] = 0.0          # half a second of silence first
    gated[-6000:] = 0.0          # then a quarter-second pause at the end
    env2 = speech_envelope(gated, 24000, fps=30)
    assert env2[0] < 0.05
    assert max(env2[15:22]) > 0.5
    assert env2[-1] < 0.5  # decays during the trailing pause

    assert speech_envelope(np.zeros(0, dtype=np.float32), 24000) == []


def test_wav_helpers():
    samples = np.zeros(2400, dtype=np.float32)
    wav_bytes = samples_to_wav_bytes(samples, 24000)
    with wave.open(io.BytesIO(wav_bytes)) as wav:
        assert wav.getnchannels() == 1
        assert wav.getframerate() == 24000
        assert wav.getnframes() == 2400
        assert wav.getsampwidth() == 2
    chime = make_chime_wav()
    with wave.open(io.BytesIO(chime)) as wav:
        assert wav.getnframes() > 1000
        assert wav.getframerate() == 24000


# ------------------------------------------------------------ session state machine


class FakeSTT:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def transcribe(self, kind, audio, language=None):
        self.calls.append((kind, language))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        text, lang = item
        return Transcript(text=text, language=lang, model=kind)


def make_session(script, configure=None):
    cfg = Config()
    if configure:
        configure(cfg)
    events = {"status": [], "wake": [], "command": [], "error": [], "heard": []}
    stt = FakeSTT(script)
    session = VoiceSession(
        cfg,
        stt,
        on_status=events["status"].append,
        on_wake=events["wake"].append,
        on_command=lambda text, lang: events["command"].append((text, lang)),
        on_error=events["error"].append,
        on_heard=lambda text, lang: events["heard"].append((text, lang)),
    )
    return session, stt, events


def utterance():
    return np.zeros(16000, dtype=np.int16)


def test_session_wake_only_then_command_then_followup_cancel():
    session, stt, events = make_session(
        [("Sudou", "en"), ("What time is it?", "en"), ("never mind", "en")]
    )
    session.status = "listening"
    session._mode = "wake"
    session._handle_utterance(utterance())
    assert events["wake"] == ["en"]
    assert events["command"] == []
    assert session._mode == "await"
    assert session.status == "awake"
    assert session._deadline is not None

    session._handle_utterance(utterance())
    assert events["command"] == [("What time is it?", "en")]
    assert session._mode == "wait"
    assert stt.calls == [("wake", None), ("command", None)]

    # Follow-up mode: cancel phrase returns to wake mode without sending a command.
    session._mode = "followup"
    session._handle_utterance(utterance())
    assert events["command"] == [("What time is it?", "en")]
    assert session._mode == "wake"
    assert session.status == "listening"
    assert session._deadline is None


def test_session_two_step_wake_enters_listening_mode_then_handles_same_utterance_command():
    # Default mode: hearing "Sudou ..." switches straight into Listening (green/awake)
    # mode, and the words spoken after the wake word in the same utterance are
    # handled as the command instead of being dropped.
    session, stt, events = make_session([("Sudou, open Firefox", "en"), ("open Firefox", "en")])
    session.status = "listening"
    session._mode = "wake"
    session._handle_utterance(utterance())
    assert events["status"] == ["awake"]  # toggled to Listening mode first
    assert events["wake"] == ["en"]
    assert events["command"] == [("open Firefox", "en")]
    assert session._mode == "wait"
    assert session.status == "awake"
    assert session._deadline is not None
    assert [c[0] for c in stt.calls] == ["wake", "command"]  # command-model verification pass


def test_session_wake_only_still_waits_for_next_utterance_in_two_step_mode():
    session, stt, events = make_session([("Sudou", "en"), ("open Firefox", "en")])
    session.status = "listening"
    session._mode = "wake"
    session._handle_utterance(utterance())
    assert events["status"] == ["awake"]
    assert events["wake"] == ["en"]
    assert events["command"] == []
    assert session._mode == "await"
    assert session._deadline is not None
    # Next utterance completes the command without repeating the wake word.
    session._handle_utterance(utterance())
    assert events["command"] == [("open Firefox", "en")]
    assert session._mode == "wait"


def test_session_listening_window_stays_open_while_speech_is_in_progress():
    class DummySource:
        def drain(self):
            pass

    class DummySegmenter:
        capturing = False

        def reset(self):
            pass

    class SpeakingSegmenter:
        capturing = True

        def reset(self):
            pass

    session, _stt, events = make_session([])
    session.status = "listening"
    session._mode = "wake"
    session._enter_mode("listen", DummySource(), DummySegmenter())
    assert session._mode == "await" and session.status == "awake"

    # Deadline has passed, but the user is still speaking: do not drop out of
    # Listening mode; restart the idle countdown instead.
    session._deadline = 100.0
    session._check_deadlines(SpeakingSegmenter(), now=250.0)
    assert session._mode == "await"
    assert session.status == "awake"
    assert session._deadline > 250.0
    assert events["status"] == ["awake"]

    # Once no speech is in progress and the idle window has elapsed, return to wake mode.
    session._deadline = 100.0
    session._check_deadlines(DummySegmenter(), now=250.0)
    assert session._mode == "wake"
    assert session.status == "listening"
    assert events["status"][-1] == "listening"


def test_run_keeps_listening_mode_until_long_command_utterance_finishes(monkeypatch):
    """Regression: a long sentence spoken in Listening mode must not time out mid-utterance."""

    loud = np.full(FRAME_SAMPLES, 6000, dtype=np.int16)
    silent = np.zeros(FRAME_SAMPLES, dtype=np.int16)
    chunks = deque([silent] * 2 + [loud] * 4 + [silent] * 4 + [loud] * 18 + [silent] * 4)

    class ScriptedSource:
        def __init__(self):
            self.closed = False

        def read(self, timeout):
            if not chunks:
                time.sleep(min(float(timeout), 0.02))
                return None
            time.sleep(0.02)  # real time passes while speech is being fed
            return chunks.popleft()

        def drain(self):
            pass

        def close(self):
            self.closed = True

    class AmplitudeVAD:
        def reset(self):
            pass

        def feed(self, frame):
            return 0.9 if float(np.abs(frame).mean()) > 0.001 else 0.05

    class OneScriptSTT:
        def __init__(self):
            self.script = [("Sudou", "en"), ("long slow command", "en")]
            self.calls = []

        def transcribe(self, kind, audio, language=None):
            self.calls.append(kind)
            text, lang = self.script.pop(0)
            return Transcript(text=text, language=lang, model=kind)

    def configure(cfg):
        cfg.audio.two_step_wake = True
        cfg.audio.wake_ack_seconds = 0.12  # expires while the second utterance is still being spoken
        cfg.audio.end_silence_ms = 128
        cfg.audio.min_utterance_ms = 64
        cfg.audio.max_utterance_seconds = 5.0

    cfg = Config()
    configure(cfg)
    events = {"status": [], "wake": [], "command": [], "error": [], "heard": [], "level": []}
    got_command = threading.Event()
    session = VoiceSession(
        cfg,
        OneScriptSTT(),
        on_status=events["status"].append,
        on_wake=events["wake"].append,
        on_command=lambda text, lang: (events["command"].append((text, lang)), got_command.set()),
        on_error=events["error"].append,
        on_heard=lambda text, lang: events["heard"].append((text, lang)),
        on_level=events["level"].append,
    )
    monkeypatch.setattr(audio_mod, "open_capture", lambda cfg: ScriptedSource())
    monkeypatch.setattr(audio_mod, "make_frame_vad", lambda: AmplitudeVAD())
    session.start()
    try:
        assert got_command.wait(timeout=4.0), f"command never arrived; events={events}"
    finally:
        session.stop()
    assert events["wake"] == ["en"]
    assert events["command"] == [("long slow command", "en")]  # handled as command, not dropped
    assert events["heard"] == []
    # It entered green Listening mode and did not fall back to wake-word listening mid-sentence.
    assert events["status"] == ["listening", "awake"]
    assert session._mode == "wait"
    # The mic loudness stream used by the reactive particle field is emitted
    # while listening, with perceptual values in range.
    assert events["level"] and all(0.0 <= level <= 1.0 for level in events["level"])
    assert max(events["level"]) > 0.2


def test_segmenter_capturing_covers_speech_onset_and_active_utterance():
    probs = [0.9, 0.9, 0.8, 0.8, 0.1, 0.1, 0.1]
    seg, _vad = seg_for(probs, end_silence_ms=64, min_speech_ms=64, pre_roll_ms=64)
    assert seg.capturing is False
    assert seg.feed(frames(1)) == []
    assert seg.capturing is True  # first onset frame counted, not active yet
    seg.feed(frames(2))
    assert seg.active is True and seg.capturing is True
    out = seg.feed(frames(len(probs) - 3))
    assert len(out) == 1
    assert seg.active is False and seg.capturing is False


def test_session_wake_and_command_in_one_utterance_when_two_step_disabled():
    def configure(cfg):
        cfg.stt.wake_model = "base"
        cfg.stt.command_model = "small"
        cfg.audio.two_step_wake = False

    session, stt, events = make_session(
        [("Sudou, open Firefox", "en"), ("Sue dough open Firefox", "en")],
        configure=configure,
    )
    session.status = "listening"
    session._mode = "wake"
    session._handle_utterance(utterance())
    assert events["wake"] == ["en"]
    assert events["command"] == [("open Firefox", "en")]
    assert session._mode == "wait"
    assert [c[0] for c in stt.calls] == ["wake", "command"]


def test_session_falls_back_to_wake_transcript_when_command_model_drops_wake_word():
    def configure(cfg):
        cfg.audio.two_step_wake = False

    session, _stt, events = make_session(
        [("Sudou, run git status", "en"), ("run git status", "en")],
        configure=configure,
    )
    session._mode = "wake"
    session._handle_utterance(utterance())
    assert events["command"] == [("run git status", "en")]


def test_session_japanese_flow():
    session, _stt, events = make_session([("スドウ", "ja"), ("今何時？", "ja")])
    session.status = "listening"
    session._mode = "wake"
    session._handle_utterance(utterance())
    assert events["wake"] == ["ja"]
    assert session._mode == "await"
    session._handle_utterance(utterance())
    assert events["command"] == [("今何時？", "ja")]
    assert session._mode == "wait"


def test_session_confirm_mode_passes_everything_to_callback():
    session, _stt, events = make_session([("キャンセル", "ja"), ("yes", "en")])
    session._mode = "confirm"
    session._handle_utterance(utterance())
    assert events["command"] == [("キャンセル", "ja")]
    assert session._mode == "wait"
    session._mode = "confirm"
    session._handle_utterance(utterance())
    assert events["command"][-1] == ("yes", "en")


def test_session_repeated_wake_word_while_awaiting_stays_awake():
    session, _stt, events = make_session([("Sudou", "en")])
    session._mode = "await"
    session._deadline = 0.0
    session._handle_utterance(utterance())
    assert events["wake"] == ["en"]
    assert events["command"] == []
    assert session._mode == "await"
    assert session._deadline > 0


def test_session_reports_stt_errors():
    session, _stt, events = make_session([STTError("model crashed")])
    session.status = "listening"
    session._mode = "wake"
    session._handle_utterance(utterance())
    assert events["error"] and "model crashed" in events["error"][0]


def test_session_reports_heard_only_when_debug_enabled_and_honours_fuzzy_setting():
    # Unmatched utterance: never forwarded as a command, only reported when debug_hear_all is on.
    session, _stt, events = make_session(
        [("hello there", "en"), ("hello there", "en"), ("soo toe what time is it?", "en")]
    )
    session.status = "listening"
    session._mode = "wake"
    session._handle_utterance(utterance())
    assert events["wake"] == [] and events["command"] == [] and events["heard"] == []

    session.cfg.audio.debug_hear_all = True
    session._handle_utterance(utterance())
    assert events["wake"] == [] and events["command"] == []
    assert events["heard"] == [("hello there", "en")]

    # With fuzzy matching switched off, a phonetic mishearing no longer wakes Sudou...
    session.cfg.audio.wake_fuzzy = False
    session._handle_utterance(utterance())
    assert events["wake"] == [] and events["command"] == []
    assert events["heard"][-1] == ("soo toe what time is it?", "en")

    # With fuzzy enabled (default), the same phonetic phrase wakes Sudou and is not "heard"-reported.
    # One-breath mode is used here so the command remainder is verified in the same utterance.
    session2, _stt2, events2 = make_session(
        [("soo toe what time is it?", "en"), ("soo toe what time is it?", "en")],
        configure=lambda cfg: setattr(cfg.audio, "two_step_wake", False),
    )
    session2._mode = "wake"
    session2._handle_utterance(utterance())
    assert events2["wake"] == ["en"]
    assert events2["command"] == [("what time is it?", "en")]
    assert events2["heard"] == []


def test_session_mute_pause_state_helpers():
    session, _stt, _events = make_session([])
    session.set_muted(True)
    assert session._muted.is_set()
    session.set_muted(False, "confirm")
    assert not session._muted.is_set()
    assert session._pending_mode == "confirm"
    session.pause()
    assert session.paused is True
    session.resume()
    assert session.paused is False
    assert session._pending_mode == "wake"

    # Regression: pausing while the mic is auto-muted (during thinking/speaking)
    # and then resuming must clear the mute flag, not leave the voice thread stuck.
    session.set_muted(True)
    session.pause()
    session.resume()
    assert session.paused is False
    assert session._muted.is_set() is False
    assert session._pending_mode == "wake"


def test_session_toggle_listening_enters_listening_mode_and_back():
    class DummySource:
        drained = 0

        def drain(self):
            self.drained += 1

    class DummySegmenter:
        resets = 0

        def reset(self):
            self.resets += 1

    session, _stt, events = make_session([])
    session.status = "listening"
    session._mode = "wake"
    session._pending_mode = None
    source = DummySource()
    segmenter = DummySegmenter()

    # Waiting for the wake word -> manual click enters Listening mode.
    assert session.toggle_listening() == "awake"
    assert session._pending_mode == "listen"
    session._enter_mode("listen", source, segmenter)
    assert session._mode == "await"
    assert session.status == "awake"
    assert events["status"][-1] == "awake"
    assert session._deadline is not None and session._deadline > 0
    assert source.drained == 1 and segmenter.resets == 1

    # Listening mode -> click again returns to wake-word mode.
    assert session.toggle_listening() == "listening"
    assert session._pending_mode == "wake"
    session._enter_mode("wake", source, segmenter)
    assert session._mode == "wake"
    assert session.status == "listening"
    assert events["status"][-1] == "listening"

    # A rapid double click before the voice loop consumes the pending mode still toggles.
    session._pending_mode = None
    assert session.toggle_listening() == "awake"
    assert session._pending_mode == "listen"
    assert session.toggle_listening() == "listening"
    assert session._pending_mode == "wake"

    # Follow-up window counts as awake; toggling leaves it for wake-word mode.
    session._pending_mode = None
    session._mode = "followup"
    assert session.toggle_listening() == "listening"
    assert session._pending_mode == "wake"

    # Paused, muted, or busy-with-command sessions reject toggles.
    session._pending_mode = None
    session._mode = "wake"
    session.set_muted(True)
    assert session.toggle_listening() is None
    session.set_muted(False, "wake")
    session._pending_mode = None
    session.pause()
    assert session.toggle_listening() is None
    session.resume()
    session._pending_mode = None
    session._mode = "wait"
    assert session.toggle_listening() is None
