import pytest

from sudou.wake import (
    classify_confirmation,
    detect_text_language,
    is_cancel_phrase,
    match_wake_word,
    normalize_text,
    normalize_whisper_language,
)


@pytest.mark.parametrize(
    "text, expected_remainder",
    [
        ("Sudou, what time is it?", "what time is it?"),
        ("Hey Sudou open firefox", "open firefox"),
        ("OK Sudou, run git status", "run git status"),
        ("Sue dough, run git status", "run git status"),
        ("Soo doe what's the weather", "what's the weather"),
        ("Su dou, tell me a joke", "tell me a joke"),
        ("Sudou-san, open the browser", "open the browser"),
        ("sudo", ""),
        ("Sudo, open spotify.", "open spotify."),
        ("Sudou", ""),
        ("Sudou.", ""),
        ("すどう、今何時ですか？", "今何時ですか?"),
        ("スドウさん、ブラウザを開いて", "ブラウザを開いて"),
        ("須藤、天気は？", "天気は?"),
        ("スドウ", ""),
        ("すどうさん", ""),
        ("スドウって呼んで", ""),
        ("ねえスドウ、何してるの", "何してるの"),
        ("Ｓｕｄｏｕ，　ｏｐｅｎ　Ｆｉｒｅｆｏｘ", "open Firefox"),
        # Whisper mishearings of the rare name (found in real synthesized-speech tests)
        ("So do what time is it.", "what time is it."),
        ("SUDU Open Firefox", "Open Firefox"),
        ("pseudo", ""),
        ("すどい", ""),
        ("スドイ。", ""),
        ("スドーを今何時ですかいい", "今何時ですかいい"),
        ("都道今何時ですかいい", "今何時ですかいい"),
        ("スドウは何時ですか", "何時ですか"),
        # Bare "sudo" without a comma, but followed by natural language (not a shell command)
        ("Sudo what time is it?", "what time is it?"),
        ("sudo open firefox", "open firefox"),
        ("Sudo, run git status", "run git status"),
        # Phonetic / fuzzy tolerance (real-voice mishearings)
        ("Sue toe, what time is it?", "what time is it?"),
        ("sew do open firefox", "open firefox"),
        ("sew dough, tell me a joke", "tell me a joke"),
        ("sue doh, open the browser", "open the browser"),
        ("soo toe what time is it?", "what time is it?"),
        ("すどい、今何時", "今何時"),
        ("すどうい", ""),
        # Real-voice report: Whisper transcribed "Sudou" as "Sit up."
        ("Sit up.", ""),
        ("Sit up what time is it?", "what time is it?"),
        ("sit up, open firefox", "open firefox"),
        ("Situp", ""),
        # Real-voice report: Whisper transcribed "Sudou, what time is it?" as "zero. What time is it?"
        ("Zero. What time is it?", "What time is it?"),
        ("zero, open firefox", "open firefox"),
        ("Zero.", ""),
        ("See do what time is it?", "what time is it?"),
        ("Say do open Firefox", "open Firefox"),
        # Whisper romaji/kanji renderings seen in acoustic tests with a wake prompt
        ("Budou, 今何時ですか？", "今何時ですか?"),
        ("部道を今何時ですか?", "今何時ですか?"),
    ],
)
def test_wake_word_matches(text, expected_remainder):
    matched, remainder = match_wake_word(text)
    assert matched is True
    assert remainder == expected_remainder


@pytest.mark.parametrize(
    "text",
    [
        "sudo apt install htop",
        "sudo systemctl restart ollama",
        "sudo rm -rf build",
        "sudo -i",
        "sudo ls -la",
        "sudo pacman -Syu",
        "So do I.",
        "So do they.",
        "So do it.",
        "都道府県について教えて",
        "ストーブをつけて",
        "soda what time is it?",
        "see do it",
        "See, do it like this",
        "say do it",
        "suede shoes are nice",
        "suit up",
        "sooty the cat",
        "Sadie is here",
        "すごい、今何時",
        "水道の場所は",
        "Sit up straight.",
        "Sit down.",
        "sit up there",
        "Zero is a number.",
        "Zero degrees outside.",
        "zero divided by five",
        "See, do it like this.",
        "see do that",
        "ぶどうを食べた",  # grapes (kana) is an ordinary word and is not a wake variant
        "sudoku is fun",
        "I said sudo yesterday",
        "What time is it?",
        "Hello, how are you?",
        "こんにちは",
        "",
        "   ",
        "pseudo science",
    ],
)
def test_wake_word_does_not_false_trigger(text):
    matched, remainder = match_wake_word(text)
    assert matched is False
    assert remainder == ""


def test_wake_word_extra_variants():
    assert match_wake_word("Hey スドゥ、open the terminal", extra_variants=["スドゥ"]) == (True, "open the terminal")
    assert match_wake_word("Soodo, open the terminal", extra_variants=["soodo"]) == (True, "open the terminal")


def test_wake_fuzzy_can_be_disabled():
    # "soo toe" is only recognised via the phonetic fuzzy fallback.
    assert match_wake_word("soo toe what time is it?") == (True, "what time is it?")
    assert match_wake_word("soo toe what time is it?", fuzzy=False) == (False, "")
    # Explicit variants keep working with fuzzy off.
    assert match_wake_word("Sudou, what time is it?", fuzzy=False) == (True, "what time is it?")
    # Soundex helper sanity.
    from sudou.wake import _edit_distance, _soundex

    assert _soundex("sudou") == "S300" == _soundex("suetoe") == _soundex("sewdo")
    assert _soundex("soda") == "S300"  # excluded by the word list
    assert _soundex("bob") == "B100"
    assert _edit_distance("sudou", "sudoh") == 1
    assert _edit_distance("kitten", "sitting") == 3


def test_normalize_text_folds_width_and_katakana():
    assert normalize_text("ＳＵＤＯＵ！") == "sudou"
    assert normalize_text("スドウ、") == "すどう"
    assert normalize_text("  Hello,   WORLD! ") == "hello world"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("yes", True),
        ("Yes, please.", True),
        ("go ahead", True),
        ("do it", True),
        ("はい", True),
        ("はい、お願いします", True),
        ("お願いします", True),
        ("オッケー", True),
        ("Yes, go ahead.", True),
        ("はい、やってください", True),
        ("はい、大丈夫です", True),
        ("はい おねあいします いい", True),  # Whisper mishearing + trailing filler
        ("はい、お願いしますいい", True),
        ("no", False),
        ("Nope.", False),
        ("No thanks", False),
        ("No, cancel it.", False),
        ("No, don't do it.", False),
        ("cancel", False),
        ("いいえ", False),
        ("いいえ、やめてください", False),
        ("家やめてください", False),  # Whisper mishearing of "いいえ、やめてください"
        ("やめて", False),
        ("キャンセル", False),
        ("キャンセルしてください", False),
        ("だめ", False),
    ],
)
def test_classify_confirmation(text, expected):
    assert classify_confirmation(text) is expected


@pytest.mark.parametrize("text", ["maybe later", "yes but wait", "", "what time is it"])
def test_classify_confirmation_unclear(text):
    assert classify_confirmation(text) is None


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Never mind.", True),
        ("nevermind", True),
        ("cancel", True),
        ("stop", True),
        ("キャンセル", True),
        ("やめて", True),
        ("何でもない", True),
        ("cancel that meeting", False),
        ("stop the music", False),
        ("what time is it", False),
    ],
)
def test_cancel_phrases(text, expected):
    assert is_cancel_phrase(text) is expected


@pytest.mark.parametrize(
    "text, hint, expected",
    [
        ("What time is it?", None, "en"),
        ("今何時？", None, "ja"),
        ("今日はいい天気", None, "ja"),
        ("今日はいい天気", "ja", "ja"),
        ("はい", None, "ja"),
        ("hello", "en", "en"),
        ("2026 年の予定", "en", "ja"),
    ],
)
def test_detect_text_language(text, hint, expected):
    assert detect_text_language(text, hint) == expected


def test_normalize_whisper_language():
    assert normalize_whisper_language("ja", "こんにちは") == "ja"
    assert normalize_whisper_language("en", "こんにちは") == "ja"  # kana is decisive
    assert normalize_whisper_language("ja", "open firefox") == "en"  # mislabel on ASCII text
    assert normalize_whisper_language("ja", "open firefox", hint="ja") == "ja"
    assert normalize_whisper_language("zh", "open firefox", hint="en") == "en"
    assert normalize_whisper_language("de", "hello world") == "en"
