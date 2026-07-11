"""
Language-request routing for multi-language queries.

A single spoken query can ask for different topics in different output
languages — e.g. "explain GST in Tamil, sales tax in Telugu, and how to start
a company in Malayalam". `detect_requested_languages` scans the transcript for
explicit language-name mentions (in English names or native scripts) and
returns them in the order they were requested.

This is used to:
  1. build a routing hint for the LLM ("answer GST in Tamil, ..."), so the
     reply itself comes back with each topic in its requested language, and
  2. log/verify what the user actually asked for.

The heavy lifting of producing multi-language text is done by the LLM (it is
far more robust at "answer this topic in Tamil, that one in Telugu" than any
hand-written topic splitter would be); the existing script-based segmenter
(`segmenter_v3.segment_by_language`) then routes each already-correct-language
run of the reply to the right TTS voice automatically. This module only needs
to detect *which* languages were requested, not split the topics itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from logging_config import get_logger

log = get_logger(__name__)


# Surface form (lowercased) -> ISO-ish language code used across this repo
# (matches speakers.json keys and segmenter_v3.SCRIPT_RANGES). Covers the
# English name, the native-script endonym, and common romanized variants for
# each supported language. Extend freely — longer/more-specific keys are
# matched first so "tamil" can't shadow nothing and native names win cleanly.
LANGUAGE_NAME_TO_CODE: dict[str, str] = {
    # English + native + romanized
    "tamil": "ta", "tamizh": "ta", "தமிழ்": "ta", "தமிழ": "ta",
    "telugu": "te", "telegu": "te", "తెలుగు": "te",
    "malayalam": "ml", "malayaalam": "ml", "മലയാളം": "ml",
    "kannada": "kn", "kannad": "kn", "ಕನ್ನಡ": "kn",
    "hindi": "hi", "हिंदी": "hi", "हिन्दी": "hi",
    "english": "en", "englipsh": "en", "ஆங்கிலம்": "en", "अंग्रेजी": "en",
    "bengali": "bn", "bangla": "bn", "বাংলা": "bn",
    "gujarati": "gu", "ગુજરાતી": "gu",
    "marathi": "mr", "मराठी": "mr",
    "punjabi": "pa", "panjabi": "pa", "ਪੰਜਾਬੀ": "pa",
    "odia": "or", "oriya": "or", "ଓଡ଼ିଆ": "or",
    "assamese": "as", "অসমীয়া": "as",
    "sanskrit": "sa", "संस्कृतम्": "sa", "संस्कृत": "sa",
    "nepali": "ne", "नेपाली": "ne",
}


@dataclass(frozen=True)
class RequestedLanguage:
    code: str          # e.g. "ta"
    surface: str       # the actual matched text, e.g. "Tamil" / "தமிழ்"
    position: int      # character offset in the transcript (request order)


def detect_requested_languages(transcript: str) -> list[RequestedLanguage]:
    """Find explicit output-language requests in the transcript, in order.

    Returns one entry per distinct language, ordered by first appearance, so a
    routing hint can be built that preserves the topic->language order the user
    spoke. Case-insensitive; matches whole words for Latin names (so "english"
    inside a longer token doesn't false-match) and raw substrings for native
    scripts.
    """
    if not transcript:
        return []

    found: list[RequestedLanguage] = []
    seen: set[str] = set()
    lowered = transcript.lower()

    # Longest surface forms first so multi-word / more specific names win.
    for surface in sorted(LANGUAGE_NAME_TO_CODE, key=len, reverse=True):
        code = LANGUAGE_NAME_TO_CODE[surface]
        if surface.isascii() and surface.isalpha():
            # Whole-word match for Latin names.
            m = re.search(rf"\b{re.escape(surface)}\b", lowered)
            pos = m.start() if m else -1
        else:
            pos = lowered.find(surface)
        if pos != -1:
            found.append(RequestedLanguage(code=code, surface=surface, position=pos))

    # Keep the first mention of each distinct language, in request order.
    ordered: list[RequestedLanguage] = []
    for req in sorted(found, key=lambda r: r.position):
        if req.code not in seen:
            seen.add(req.code)
            ordered.append(req)
    return ordered


# Human-readable names for building the LLM hint (code -> English name).
CODE_TO_ENGLISH_NAME = {
    "ta": "Tamil", "te": "Telugu", "ml": "Malayalam", "kn": "Kannada",
    "hi": "Hindi", "en": "English", "bn": "Bengali", "gu": "Gujarati",
    "mr": "Marathi", "pa": "Punjabi", "or": "Odia", "as": "Assamese",
    "sa": "Sanskrit", "ne": "Nepali",
}


def build_routing_hint(transcript: str) -> str | None:
    """Build an LLM system-hint when 2+ output languages are requested.

    Returns None when fewer than two distinct languages are detected (nothing
    to route — the normal single-language behavior applies).
    """
    requested = detect_requested_languages(transcript)
    if len(requested) < 2:
        return None
    names = [CODE_TO_ENGLISH_NAME.get(r.code, r.code) for r in requested]
    listed = ", ".join(names)
    hint = (
        "The user's message asks for different topics in different languages. "
        f"Detected requested output languages, in order: {listed}. "
        "Answer EACH topic in the specific language the user requested for it "
        "(match each topic to its language by what the user said). Do not put "
        "the whole answer in one language. Keep each topic's answer in its own "
        "requested language and script."
    )
    log.info("Multi-language request detected: %s", listed)
    return hint
