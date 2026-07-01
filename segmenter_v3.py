
"""
segmenter.py

Hard language/script segmentation for Indic Parler-TTS preprocessing.

The splitter keeps contiguous runs of one script/language together and treats
digits, whitespace and punctuation as neutral glue. Latin-script text is tagged
as English; native Indic scripts are tagged by Unicode block.

Romanized Indic words (no native script present) are detected via a per-
language hint vocabulary. This is inherently a leaky heuristic -- any
colloquial word missing from the hint set contributes nothing, and the
"winning" language is whichever hint set happens to have more matches. To
reduce silent misrouting:
  - hint matching is now WEIGHTED (longer / more distinctive words count for
    more than short, common ones like "la", "ku", "um", which overlap across
    languages and previously diluted the vote),
  - ties are resolved by `default_lang` instead of arbitrary dict ordering,
  - `detect_lang` returns a confidence score so callers (e.g. number
    normalization) can choose to fall back to `default_lang` rather than
    trust a low-confidence guess.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from logging_config import get_logger

log = get_logger(__name__)


# SCRIPT_RANGES = {
#     "hi": (0x0900, 0x097F),
#     "ta": (0x0B80, 0x0BFF),
#     "te": (0x0C00, 0x0C7F),
#     "kn": (0x0C80, 0x0CFF),
#     "ml": (0x0D00, 0x0D7F),
# }

SCRIPT_RANGES = {
    # --- Devanagari Script Block (0x0900 - 0x097F) ---
    "hi": (0x0900, 0x097F),   # Hindi
    "mr": (0x0900, 0x097F),   # Marathi
    "sa": (0x0900, 0x097F),   # Sanskrit
    "ne": (0x0900, 0x097F),   # Nepali
    "kok": (0x0900, 0x097F),  # Konkani
    "brx": (0x0900, 0x097F),  # Bodo
    "doi": (0x0900, 0x097F),  # Dogri
    "mai": (0x0900, 0x097F),  # Maithili

    # --- Bengali-Assamese Script Block (0x0980 - 0x09FF) ---
    "bn": (0x0980, 0x09FF),   # Bengali
    "as": (0x0980, 0x09FF),   # Assamese

    # --- Gurmukhi Script Block ---
    "pa": (0x0A00, 0x0A7F),   # Punjabi

    # --- Gujarati Script Block ---
    "gu": (0x0A80, 0x0AFF),   # Gujarati

    # --- Odia Script Block ---
    "or": (0x0B00, 0x0B7F),   # Odia (Oriya)

    # --- Tamil Script Block ---
    "ta": (0x0B80, 0x0BFF),   # Tamil

    # --- Telugu Script Block ---
    "te": (0x0C00, 0x0C7F),   # Telugu

    # --- Kannada Script Block ---
    "kn": (0x0C80, 0x0CFF),   # Kannada

    # --- Malayalam Script Block ---
    "ml": (0x0D00, 0x0D7F),   # Malayalam

    # --- Arabic Script Block (Used for Nastaliq/Perso-Arabic) ---
    "ur": (0x0600, 0x06FF),   # Urdu
    "ks": (0x0600, 0x06FF),   # Kashmiri
    "sd": (0x0600, 0x06FF),   # Sindhi

    # --- Ol Chiki Script Block ---
    "sat": (0x1C50, 0x1C7F),  # Santali

    # --- Meetei Mayek Script Block ---
    "mni": (0xABC0, 0xABFF),  # Manipuri (Meitei)
}

# Weighted hints: short/common suffixes ("la", "ku", "um", "a") are kept but
# down-weighted, since they overlap across Tamil/Malayalam/Hindi colloquial
# Romanization and previously caused false positives. Distinctive multi-
# syllable words get full weight.
ROMANIZED_HINTS = {
    "hi": {
        "namaste": 3, "main": 1, "aapka": 3, "aapne": 3, "lekin": 3,
        "nahi": 2, "hume": 2, "humein": 3, "chahiye": 3, "kariye": 3,
        "andar": 2, "agar": 2, "koi": 1, "toh": 1, "sakte": 2,
        "hoon": 2, "hai": 1, "ke": 1, "se": 1, "baat": 2, "raha": 2,
        "kya": 1, "nahin": 2, "abhi": 2, "bhi": 1,
    },
    "ta": {
        "vanakkam": 3, "naan": 2, "irundhu": 3, "ungaloda": 3,
        "innum": 2, "irukku": 3, "indha": 2, "seyyanum": 3,
        "illa": 1, "prakaram": 3, "aagum": 2, "aagalam": 3,
        "pannuren": 3, "pannanum": 3, "pannunga": 3, "intha": 2,
        "aagiduchu": 3, "adhu": 2, "naangal": 2, "ungalukku": 3,
        "namba": 2, "irundha": 2, "la": 0.3, "ku": 0.3, "um": 0.2,
        "oda": 0.3, "a": 0.1,
    },
    "ml": {
        "namaskaram": 3, "ithu": 2, "ninnaanu": 3, "ningalude": 3,
        "sambandhichu": 3, "prakaaram": 3, "kaaryam": 2,
        "cheyyappedum": 3, "ethenkilum": 3, "samshayam": 3,
        "undenkil": 3, "dayavaayi": 3, "numberil": 2, "bandhappeduka": 3,
    },
}

# Minimum total weighted score before we trust a romanized-hint verdict at
# all. Below this, detect_lang falls back to default_lang rather than guess.
HINT_CONFIDENCE_FLOOR = 1.5


@dataclass(frozen=True)
class TextSegment:
    text: str
    lang: str


def char_language(ch: str) -> str | None:
    """Return a script language tag for a character, or None for neutral."""
    code = ord(ch)
    for lang, (lo, hi) in SCRIPT_RANGES.items():
        if lo <= code <= hi:
            return lang
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
        return "en"
    return None


def detect_lang_scored(text: str, default: str = "en") -> tuple[str, float]:
    """
    Detect the dominant script language and return (lang, confidence).
    confidence is 1.0 for any native-script detection (unambiguous), or the
    winning weighted hint score for romanized-only text (0.0 if no hints
    matched at all, meaning `default` was used blind).
    """
    script_counts: dict[str, int] = {}
    for ch in text:
        lang = char_language(ch)
        if lang:
            script_counts[lang] = script_counts.get(lang, 0) + 1

    native_counts = {lang: count for lang, count in script_counts.items() if lang != "en"}
    if native_counts:
        return max(native_counts, key=native_counts.get), 1.0

    hint_scores: dict[str, float] = {}
    tokens = re.findall(r"[A-Za-z]+", text.lower())
    for token in tokens:
        for lang, hints in ROMANIZED_HINTS.items():
            if token in hints:
                hint_scores[lang] = hint_scores.get(lang, 0.0) + hints[token]

    if hint_scores:
        best = max(hint_scores, key=hint_scores.get)
        best_score = hint_scores[best]
        # Require a clear margin over the runner-up, not just "more than zero
        # competitors" -- prevents one stray short hint from winning a tie.
        runner_up = max((v for k, v in hint_scores.items() if k != best), default=0.0)
        if best_score >= HINT_CONFIDENCE_FLOOR and best_score > runner_up * 1.3:
            return best, best_score

    return default, 0.0


def detect_lang(text: str, default: str = "en") -> str:
    """Backward-compatible wrapper returning only the language tag."""
    lang, _ = detect_lang_scored(text, default=default)
    return lang


def _append_segment(segments: list[TextSegment], text: str, lang: str) -> None:
    text = text.strip()
    if not text:
        return
    if lang == "en":
        lang = detect_lang(text, default="en")
    if segments and segments[-1].lang == lang:
        prev = segments.pop()
        segments.append(TextSegment(f"{prev.text} {text}".strip(), lang))
    else:
        segments.append(TextSegment(text, lang))


def _split_long_run(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces = re.split(r"(?<=[,;:.!?।])\s+", text)
    out: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 1 + len(piece) > max_chars:
            out.append(current)
            current = piece
        else:
            current = f"{current} {piece}".strip()
    if current:
        out.append(current)
    return out


def segment_by_language(text: str, default_lang: str = "en", max_chars: int = 240) -> list[TextSegment]:
    """
    Split text into contiguous single-language/script runs.

    Neutral characters are attached to the active run. When a new script starts,
    trailing whitespace/punctuation stays with the previous run, while leading
    neutral text before the first script-bearing token uses `default_lang`.
    """
    text = text.strip()
    if not text:
        return []

    segments: list[TextSegment] = []
    current: list[str] = []
    current_lang: str | None = None

    for ch in text:
        lang = char_language(ch)
        if lang is None:
            current.append(ch)
            continue
        if current_lang is None:
            current_lang = lang
            current.append(ch)
            continue
        if lang == current_lang:
            current.append(ch)
            continue

        _append_segment(segments, "".join(current), current_lang)
        current = [ch]
        current_lang = lang

    if current:
        _append_segment(segments, "".join(current), current_lang or default_lang)

    bounded: list[TextSegment] = []
    for segment in segments:
        for piece in _split_long_run(segment.text, max_chars=max_chars):
            _append_segment(bounded, piece, segment.lang)
    return bounded