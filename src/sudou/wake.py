"""Wake-word matching, language detection and short-phrase classifiers.

Sudou's wake word is "Sudou" (スドウ / 須藤).  Because the wake word is checked on
Whisper transcripts rather than a fixed acoustic template, the matcher accepts
the spellings Whisper realistically produces in English and Japanese, including
mishearings such as "Sue dough" or "ストウ".
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

# Punctuation removed before matching (replaced with a space).
_PUNCT_RE = re.compile(
    r"[.,!?;:\"'`´’‘“”()\[\]{}<>。、…‥「」『』！？・〜～♪★☆/\\|@#%^&*+=~—–\-_]+"
)
_SPACE_RE = re.compile(r"\s+")
_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff\uff66-\uff9f]")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")

# Latin spellings, written against text that has already been lower-cased and
# had punctuation replaced by spaces.  `su\s*dou` covers "sudou" and "su dou".
# Whisper also mishears the rare name as "SUDU", "Sue dough", "Sudo", "pseudo"
# or "So do" — all of those are covered (bare "sudo" and "so do" have their own
# safeguards below so real `sudo ...` commands never wake the assistant).
_LATIN_VARIANTS = [
    r"su\s*dou",
    r"su\s*doh",
    r"su\s*doe",
    r"su\s*doo",
    r"su\s*dough",
    r"su\s*due",
    r"sue\s*dough",
    r"sue\s*doe?",
    r"sue\s*doh?",
    r"sue\s*doo",
    r"sue\s*due",
    r"sue\s*toe?",
    r"sew\s*dough",
    r"sew\s*doe?",
    r"sew\s*doh?",
    r"sew\s*doo?",
    r"soo\s*doe?",
    r"soo\s*doh?",
    r"soo\s*doo",
    r"sou\s*dou",
    r"sou\s*dough",
    r"sou\s*doe?",
    r"sou\s*doh?",
    r"so\s*dough",
    r"so\s*doe",
    r"so\s*doo",
    r"sudow",
    r"sudouh",
    r"su\s*du+",
    r"bu\s*dou",
]
# Japanese spellings after katakana→hiragana folding plus the kanji forms.
# These are distinctive enough that no word boundary is needed in Japanese
# (which has no spaces), e.g. "スドーを今何時…" or "須藤さん、…".
_JA_OPEN_VARIANTS = [r"すどう", r"すどー", r"すどお", r"すどぅ", r"須藤", r"首藤", r"部道"]
# 都道 is how Whisper sometimes renders "Sudou"; exclude the ordinary word 都道府県.
_JA_NEG_VARIANTS = [r"都道(?!府|県|市|区|町|村)"]
# Slightly farther mishearings only count at a boundary (or as a whole utterance).
_JA_BOUNDED_VARIANTS = [r"すどい", r"すとー", r"すとう"]
_SOFT_LATIN_VARIANTS = [r"so+\s*do+"]
_JA_BOUNDARY_AFTER = r"(?=$|\s|さん|ちゃん|くん|君|さま|様|って|を|が|は|に|で|と|も|ね|よ|な)"

# Whole-utterance mishearings of the wake word alone (no command attached).
# Real-user reports: Whisper transcribed "Sudou" as "Sit up." (alone) and
# "zero" ("Sudou, what time is it?" -> "zero. What time is it?").
_WHOLE_UTTERANCE_WAKE = {"pseudo", "psuedo", "situp", "sit-up", "zero", "すどい", "すどぃ", "そど", "すど"}

_PREFIXES = r"(?:(?:hey|hi|ok|okay|yo|oh)\s+)?(?:(?:ねえ|ねぇ|もしもし)\s*)?"

# Confusable Latin phrases that are usually the wake word when followed by a
# request, but are ordinary English when followed by these words.
_CONFUSABLE_LATIN_VARIANTS = [
    r"sit\s*up",
    r"sit\s*do+",
    r"sit\s*oh?",
    r"sit\s*oo",
    r"seat\s*do+",
    r"zero",
    r"see\s*do+",
    r"say\s*do+",
    r"si\s*do+",
]
_CONFUSABLE_CONTINUATIONS = re.compile(
    r"^(?:straight|down|there|here|zero|is|are|was|were|divided|times|plus|minus|degrees?|point|to|and|or|in|on|it|that|this|like|the|a|an)\b"
)
_CONFUSABLE_RE = re.compile(
    rf"^{_PREFIXES}(?:{'|'.join(_CONFUSABLE_LATIN_VARIANTS)})(?=$|\s)"
)

# --- phonetic fallback for unusual English spellings of "Sudou" -------------
# Handles cases like "Sue toe", "sew do", "Sue doe", "soo dough" without
# matching ordinary words ("soda", "see do", "so do I", a real `sudo ...`).
_SUDOU_SOUNDEX = "S300"
_FUZZY_CANONICAL = ("sudou", "sudoh", "sudu", "sudue", "sudough", "suedoe", "suedough", "sudow")
_FUZZY_EXCLUDES = {
    "sudo", "sodo", "soda", "sudoku", "sadie", "sued", "suede", "seedy", "sooty", "suit", "suite",
    "sudden", "susan", "suzanne", "sues", "suds", "seedo", "saydo", "sudeep",
}
_JA_FUZZY_EXCLUDES = {"すいどう", "すいとう"}
_SOUNDEX_CODES = {
    "b": "1", "f": "1", "p": "1", "v": "1",
    "c": "2", "g": "2", "j": "2", "k": "2", "q": "2", "s": "2", "x": "2", "z": "2",
    "d": "3", "t": "3",
    "l": "4",
    "m": "5", "n": "5",
    "r": "6",
}


def _soundex(word: str) -> str:
    word = word.lower()
    letters = [c for c in word if "a" <= c <= "z"]
    if not letters:
        return "0000"
    first = letters[0]
    code = first.upper()
    prev = _SOUNDEX_CODES.get(first, "")
    for ch in letters[1:]:
        if ch in "hw":
            continue
        digit = _SOUNDEX_CODES.get(ch, "")
        if digit:
            if digit != prev:
                code += digit
            prev = digit
        else:
            prev = ""
        if len(code) == 4:
            break
    return code.ljust(4, "0")


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

# "So do I" / "so do they" are ordinary English, not an activation.
_SOFT_CONTINUATIONS = re.compile(
    r"^(?:i|i do|they|they do|we|we do|you|you do|it|it does|that|that does|this|this does|too|as well|the same)\b"
)

# Commands commonly run through `sudo`; used to tell "sudo apt install ..." apart
# from the wake word "Sudo, what time is it?" when Whisper omits the comma.
_SUDO_COMMAND_WORDS = (
    "apt apt-get aptitude dpkg pacman yay paru dnf yum zypper snap flatpak brew nix nixos-rebuild "
    "pip pip3 npm npx yarn pnpm cargo rustup go gem composer bundle "
    "systemctl service journalctl mount umount chmod chown chgrp rm mv cp mkdir rmdir touch tee dd "
    "mkfs fdisk parted wipefs shred kill pkill killall useradd usermod userdel groupadd passwd visudo "
    "docker podman kubectl helm git make cmake ninja meson firewall-cmd ufw iptables nft modprobe udevadm "
    "dmesg swapoff swapon crontab timedatectl hostnamectl locale-gen updatedb ldconfig su bash sh zsh fish "
    "python python3 node vim nano emacs less cat tail head grep find curl wget ssh scp rsync tar unzip "
    "openvt setcap sysctl lsof netstat tcpdump nmap htop iotop gcc g++ javac java id whoami ls cd echo "
    "printf source export env ln xdg-open"
)
_SUDO_COMMAND_RE = re.compile(
    r"^(?:-[\w-]*|(?:" + "|".join(re.escape(word) for word in _SUDO_COMMAND_WORDS.split()) + r"))(?:\s|$)"
)


def _katakana_to_hiragana(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        elif ch == "ヽ":
            out.append("ゝ")
        elif ch == "ヾ":
            out.append("ゞ")
        else:
            out.append(ch)
    return "".join(out)


def normalize_text(text: str) -> str:
    """NFKC, case-fold, fold katakana to hiragana, strip punctuation, collapse spaces."""

    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text).lower()
    text = _katakana_to_hiragana(text)
    text = _PUNCT_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def _wake_regex(extra: Iterable[str] | None = None, *, soft: bool = False) -> re.Pattern[str]:
    extras: list[str] = []
    for word in extra or ():
        norm = normalize_text(word)
        if norm:
            extras.append(r"\s*".join(re.escape(part) for part in norm.split(" ")))
    if soft:
        groups = [f"(?:{'|'.join(_SOFT_LATIN_VARIANTS)})(?=$|\\s)"]
    else:
        groups = [
            f"(?:{'|'.join(_LATIN_VARIANTS)})(?=$|\\s)",
            f"(?:{'|'.join(_JA_OPEN_VARIANTS)})",
            f"(?:{'|'.join(_JA_NEG_VARIANTS)})",
            f"(?:{'|'.join(_JA_BOUNDED_VARIANTS)}){_JA_BOUNDARY_AFTER}",
        ]
        if extras:
            groups.append(f"(?:{'|'.join(sorted(set(extras), key=len, reverse=True))}){_JA_BOUNDARY_AFTER}")
    return re.compile(rf"^{_PREFIXES}(?:{'|'.join(groups)})")


def _looks_like_sudo_command(remainder: str) -> bool:
    norm = normalize_text(remainder)
    if not norm:
        return False
    if _SUDO_COMMAND_RE.match(norm):
        return True
    # A single bare word after "sudo" (e.g. "sudo foo", "sudo ls -la" is caught
    # above) is far more likely to be a shell command than a request to Sudou.
    return " " not in norm


def _remainder_after(raw: str, ends: list[int], end_index: int) -> str:
    raw_start = ends[end_index - 1] if end_index > 0 else 0
    return _clean_remainder(raw[raw_start:])


def _fuzzy_match(raw: str, normalized: str, ends: list[int]) -> tuple[bool, str]:
    """Phonetic/spelling tolerance for the wake word when fixed variants miss.

    English: try the first 1–3 words (e.g. "sue toe" -> "suetoe") against
    canonical spellings with edit distance 1, or an equal Soundex code, while
    excluding ordinary words and real sudo commands.  Japanese: compare the
    leading kana run (e.g. "すどい", "すどうい") with the core spellings.
    """

    tokens = normalized.split(" ")
    for n in (1, 2):
        if len(tokens) < n:
            break
        phrase = "".join(tokens[:n])
        if not phrase.isascii() or not phrase.isalpha():
            continue
        if not (4 <= len(phrase) <= 9) or phrase[0] != "s" or phrase in _FUZZY_EXCLUDES:
            continue
        close_spelling = any(_edit_distance(phrase, canonical) <= 1 for canonical in _FUZZY_CANONICAL)
        phonetic = _soundex(phrase) == _SUDOU_SOUNDEX and len(phrase) <= 7
        if close_spelling or phonetic:
            end_idx = sum(len(t) for t in tokens[:n]) + (n - 1)
            if 0 < end_idx <= len(ends):
                return True, _remainder_after(raw, ends, end_idx)

    kana = re.match(r"^[ぁ-ゖー]+", normalized)
    if kana:
        run = kana.group(0)
        if 3 <= len(run) <= 6 and run not in _JA_FUZZY_EXCLUDES:
            if min(_edit_distance(run, target) for target in ("すどう", "すどー", "すどお")) <= 1:
                return True, _remainder_after(raw, ends, len(run))
    return False, ""


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Normalize like :func:`normalize_text` while mapping each normalized character
    back to the index in *text* just past the source character that produced it."""

    chars: list[str] = []
    ends: list[int] = []
    for i, ch in enumerate(text):
        folded = unicodedata.normalize("NFKC", ch).lower()
        folded = _katakana_to_hiragana(folded)
        folded = _PUNCT_RE.sub(" ", folded)
        for c in folded:
            if c.isspace():
                if not chars or chars[-1] == " ":
                    continue
                chars.append(" ")
                ends.append(i + 1)
            else:
                chars.append(c)
                ends.append(i + 1)
    while chars and chars[-1] == " ":
        chars.pop()
        ends.pop()
    return "".join(chars), ends


_HONORIFIC_AFTER = r"(?=$|[\s,，、.!?;:。！？…\-—])"
_LEADING_PUNCT = r"^[\s,，、.!?;:。！？…「」『』\"'“”\-—–_]+"
_EMPTY_REMAINDERS = {
    "",
    "い",
    "いー",
    "ぃ",
    "って",
    "は",
    "が",
    "ね",
    "よ",
    "な",
    "って呼んで",
    "ってよんで",
    "って呼んでください",
    "って呼び出し",
}


def _clean_remainder(remainder: str) -> str:
    """Clean a raw remainder slice, preserving the speaker's casing and script."""

    text = unicodedata.normalize("NFKC", remainder).strip()
    text = re.sub(_LEADING_PUNCT, "", text)
    # Drop honorifics / vocative suffixes directly after the name (Sudou-san, スドウさん、...).
    text = re.sub(
        r"^(?:さん|ちゃん|くん|君|さま|様|san|chan|kun|sama)" + _HONORIFIC_AFTER + r"[\s,，、.!?;:。！？…\-—]*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Drop a leading Japanese particle left over from "スドーを今何時…".
    text = re.sub(r"^[をがはにでともの](?=\S)", "", text)
    text = text.strip()
    if normalize_text(text) in _EMPTY_REMAINDERS:
        return ""
    return text


def match_wake_word(
    text: str,
    extra_variants: Iterable[str] | None = None,
    *,
    fuzzy: bool = True,
) -> tuple[bool, str]:
    """Return ``(matched, remainder)`` for a transcript.

    ``remainder`` is the command spoken in the same utterance (original
    casing/script kept, leading punctuation and honorifics removed), or ``""``
    if only the wake word was spoken.  ``fuzzy=False`` restricts matching to
    the explicit spelling/kana variants.
    """

    if not text or not text.strip():
        return False, ""

    raw = unicodedata.normalize("NFKC", text).strip()

    # Bare "sudo" is a common Whisper transcription of "Sudou".  Treat it as the
    # wake word unless what follows looks like an actual sudo shell command
    # ("sudo apt install ...", "sudo systemctl ...", "sudo -i"), which must
    # never activate the assistant.
    bare_sudo = re.match(
        r"^(?:(?:hey|hi|ok|okay|yo)\s+)?sudo(?=$|\s|[,，、.!?:;。！？])",
        raw,
        flags=re.IGNORECASE,
    )
    if bare_sudo:
        remainder = _clean_remainder(raw[bare_sudo.end() :])
        if remainder and _looks_like_sudo_command(remainder):
            return False, ""
        return True, remainder

    normalized, ends = _normalize_with_map(raw)
    if not normalized:
        return False, ""
    # Isolated wake word misheard as an entirely different-looking token.
    if normalized.replace(" ", "") in _WHOLE_UTTERANCE_WAKE:
        return True, ""
    pattern = _wake_regex(extra_variants)
    match = pattern.match(normalized)
    if match:
        # Slice the remainder from the original text so casing, punctuation and
        # katakana are preserved for the command model / LLM.
        return True, _remainder_after(raw, ends, match.end())

    # Soft match: "So do what time is it?" (but never "So do I").
    soft = _wake_regex(extra_variants, soft=True).match(normalized)
    if soft:
        remainder = _remainder_after(raw, ends, soft.end())
        norm_remainder = normalize_text(remainder)
        if not norm_remainder or not _SOFT_CONTINUATIONS.match(norm_remainder):
            return True, remainder

    # Confusable phrases: "Sit up, what time is it?" is the wake word, while
    # "Sit up straight" / "sit down" is ordinary English and must not wake Sudou.
    confusable = _CONFUSABLE_RE.match(normalized)
    if confusable:
        remainder = _remainder_after(raw, ends, confusable.end())
        norm_remainder = normalize_text(remainder)
        if not norm_remainder or not _CONFUSABLE_CONTINUATIONS.match(norm_remainder):
            return True, remainder

    if fuzzy:
        matched, remainder = _fuzzy_match(raw, normalized, ends)
        if matched:
            return True, remainder
    return False, ""


_CANCEL_PHRASES = {
    # English
    "never mind",
    "nevermind",
    "cancel",
    "cancel that",
    "stop",
    "forget it",
    "nothing",
    "no thanks",
    "no thank you",
    "dismiss",
    # Japanese (normalize_text folds katakana to hiragana, so include hiragana forms)
    "きゃんせる",
    "キャンセル",
    "やめて",
    "やめます",
    "やめてください",
    "何でもない",
    "なんでもない",
    "なんでもないです",
    "やっぱりいい",
    "やっぱりやめる",
    "取り消して",
    "いいえ",
}


def is_cancel_phrase(text: str) -> bool:
    norm = normalize_text(text)
    compact = norm.replace(" ", "")
    if norm in _CANCEL_PHRASES or compact in _CANCEL_PHRASES:
        return True
    return False


def _compact(text: str) -> str:
    return normalize_text(text).replace(" ", "")


_APPROVE_RE = re.compile(
    r"^(?:"
    r"(?:yes|yeah|yep|yup|sure|ok|okay|go ahead|do it|approve|approved|run it|proceed|confirm|"
    r"allowed|affirmative|go for it|yes please|please do)"
    r"(?:\s+(?:please|go ahead|do it|thanks|thank you|sure))*"
    r"|(?:はい|ええ|うん|いいよ|いいですよ|お願いします|おねがいします|おねあいします|やって|実行して|実行してください|"
    r"どうぞ|おっけー|おーけー|許可|認めます|大丈夫(?:です)?)"
    r"(?:\s*(?:はい|ええ|うん|いいよ|いいですよ|お願いします|おねがいします|おねあいします|やって(?:ください)?|"
    r"実行して(?:ください)?|どうぞ|おっけー|おーけー|大丈夫(?:です)?))*"
    r")$"
)

_DENY_RE = re.compile(
    r"^(?:"
    r"(?:no|nope|nah|cancel|stop|deny|denied|don\s*t|dont|do not|negative|reject)"
    r"(?:\s+(?:thanks|thank you|stop|do it|cancel|it|that|this|please|don\s*t|do not|no))*"
    r"|(?:いいえ|いや|やめて|やめてください|きゃんせる|だめ|しないで|しなくていい|実行しないで|"
    r"許可しない|結構です|けっこうです)"
    r"(?:\s*(?:やめて(?:ください)?|きゃんせる(?:して(?:ください)?)?|して(?:ください)?|しないで(?:ください)?|"
    r"結構です|けっこうです|大丈夫(?:です)?))*"
    r")$"
)


def classify_confirmation(text: str) -> bool | None:
    """Classify a spoken reply to a yes/no confirmation.

    Returns True for approval, False for denial, and None when unclear.
    """

    norm = normalize_text(text)
    if not norm:
        return None
    # Whisper occasionally appends a filler "いい" / "い" to short Japanese replies.
    candidates = [norm]
    stripped = re.sub(r"(?:\s*いい|\s*いー|\s*い)+$", "", norm).strip()
    if stripped and stripped != norm:
        candidates.append(stripped)
    for candidate in candidates:
        if _APPROVE_RE.match(candidate):
            return True
        if _DENY_RE.match(candidate):
            return False
    # Tolerate a garbled word before an unambiguous trailing Japanese yes/no verb,
    # e.g. Whisper hearing "いいえ、やめてください" as "家やめてください".
    if re.search(r"(?:やめて(?:ください)?|きゃんせる(?:して(?:ください)?)?|しないで(?:ください)?|結構です)$", norm):
        return False
    if re.search(
        r"(?:お願いします|おねがいします|おねあいします|おっけー|おーけー|いいよ|いいですよ|やって(?:ください)?|実行して(?:ください)?|どうぞ)$",
        norm,
    ):
        return True
    return None


def detect_text_language(text: str, hint: str | None = None) -> str:
    """Pick the reply/TTS language ("en" or "ja") for a piece of text.

    Kana is decisive for Japanese.  Otherwise an STT language hint is trusted
    when it agrees with the script; pure-kanji or ambiguous text follows the
    hint (or defaults to Japanese when kanji are present without a hint).
    """

    if not text:
        return hint if hint in ("en", "ja") else "en"
    has_kana = bool(_KANA_RE.search(text))
    has_cjk = bool(_CJK_RE.search(text))
    if has_kana:
        return "ja"
    if hint in ("en", "ja"):
        if hint == "ja" and has_cjk:
            return "ja"
        return hint
    if has_cjk:
        return "ja"
    return "en"


def normalize_whisper_language(language: str | None, text: str, hint: str | None = None) -> str:
    """Map Whisper's detected language to one of Sudou's supported languages."""

    if _KANA_RE.search(text):
        return "ja"
    if language == "en":
        return "en"
    if language == "ja":
        # Whisper sometimes labels short English utterances as Japanese; only
        # trust it when kanji (or a user hint) backs it up.
        if _CJK_RE.search(text) or hint == "ja":
            return "ja"
        return "en"
    if hint in ("ja", "en"):
        return hint
    if _CJK_RE.search(text):
        return "ja"
    return "en"


_LANG_NAMES = {"en": "English", "ja": "Japanese"}


def language_name(code: str) -> str:
    return _LANG_NAMES.get(code, "English")
