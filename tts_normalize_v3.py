"""
tts_normalize.py

Text preprocessing for Indic Parler-TTS:
  - expand_acronyms : spell out uppercase acronyms (KYC -> kay why see)
  - normalize_entities : numbers / currency / dates / IDs / phones -> words
  - split_turns : split into conversational segments + pause durations

All steps run BEFORE synthesis. Indian-language number words use
indic_numtowords (en/hi/ta/ml/te/kn) with correct lakh/crore grouping.

Number-language routing now uses segmenter.detect_lang_scored() so a
LOW-CONFIDENCE romanized guess (e.g. a short clause with only weak hint
words) falls back to the segment's own default_lang instead of letting a
shaky tie-break silently route a number to the wrong language. This is the
direct fix for the "Tamil sentence speaks numbers in Hindi" failure mode.
"""

import json
import re
from pathlib import Path

from indic_numtowords import num2words as _inum

from segmenter_v3 import detect_lang, detect_lang_scored, segment_by_language, SCRIPT_RANGES
from logging_config import get_logger

log = get_logger(__name__)

_DATA_DIR = Path(__file__).resolve().parent
_LEXICON_PATH = _DATA_DIR / "pronunciation_lexicon.json"
_TRANSLIT_PATH = _DATA_DIR / "transliteration_map.json"


# ------------------------------------------------------------------
# Acronyms
# ------------------------------------------------------------------

LETTER_NAMES = {
    "A": "ay", "B": "bee", "C": "see", "D": "dee", "E": "ee",
    "F": "eff", "G": "jee", "H": "aitch", "I": "eye", "J": "jay",
    "K": "kay", "L": "el", "M": "em", "N": "en", "O": "oh",
    "P": "pee", "Q": "cue", "R": "aar", "S": "ess", "T": "tee",
    "U": "you", "V": "vee", "W": "double you", "X": "ex",
    "Y": "why", "Z": "zed",
}

# Space is safest for Indic Parler-TTS: it discourages fused readings like
# "otapee" while keeping the letters close enough for acronym prosody.
LETTER_SEP = " "

# Tokens that must NEVER be letter-spelled, because they're real words/units
# in their own right (time-of-day markers), not acronyms. Kept as a separate
# explicit set rather than the previous "override value == token" trick,
# which worked but wasn't self-explanatory to a future editor.
ACRONYM_PASSTHROUGH = {"AM", "PM"}

ACRONYM_OVERRIDES = {
    "OTP": "oh tee pee",
    "KYC": "kay why see",
    "PAN": "pee ay en",
    "NEFT": "neft",
    "IFSC": "eye eff ess see",
    "RBI": "aar bee eye",
    "GST": "jee ess tee",
    "SMS": "ess em ess",
    "IRDAI": "eye aar dee ay eye",
    # Vakilsearch legal/tax/registration vocabulary — the acronyms customers
    # and advocates actually use (frequencies mined from the call-transcript
    # corpus: GST 1246, registration 1106, trademark 1009, PAN 272, DIN 204,
    # ITR 199, MSME 199, ROC 160, LLP 123, MCA 117, TDS 68, TAN 33, ESI 25 …).
    # Letter-by-letter spellings keep TTS from mangling them; word-pronounced
    # ones (MSME, GSTIN, FSSAI, DIN, ESI) are given their spoken form.
    "GSTIN": "jee ess tee eye en",
    "ITR": "eye tee aar",
    "TAN": "tee ay en",
    "TDS": "tee dee ess",
    "DIN": "din",
    "DSC": "dee ess see",
    "LLP": "el el pee",
    "ROC": "aar oh see",
    "MCA": "em see ay",
    "MSME": "em ess em ee",
    "AOA": "ay oh ay",
    "MOA": "em oh ay",
    "NOC": "en oh see",
    "IEC": "eye ee see",
    "ESI": "ee ess eye",
    "PF": "pee eff",
    "HUF": "aitch you eff",
    "FSSAI": "eff ess ess ay eye",
    "UPI": "you pee eye",
    "EMI": "ee em eye",
    "NRI": "en aar eye",
    "TCS": "tee see ess",
    "CIN": "see eye en",
    "UDIN": "you din",
    "AADHAAR": "aadhaar",
    "AADHAR": "aadhaar",
}

# A2 (Round 3): romanized Hindi spelling variants that should resolve to the
# same Devanagari target before segmentation, so the model gets the correct
# native form (and language routing) instead of a Latin-script guess. Both
# "hume" and "humein" are colloquial spellings of हमें ("to us").
ROMANIZED_WORD_OVERRIDES = {
    "hume": "हमें",
    "humein": "हमें",
}

ABBREVIATION_OVERRIDES = {
    "hrs": "hours",
    "hr": "hour",
    "Govt": "Government",
    "govt": "government",
    "Ltd": "Limited",
    "ltd": "limited",
    "Pvt": "Private",
    "pvt": "private",
}

_ACRONYM_RE = re.compile(r"\b[A-Z](?:\.?[A-Z]){1,}\b")
_ABBREVIATION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(ABBREVIATION_OVERRIDES, key=len, reverse=True)) + r")\.?\b"
)
# "No"/"No." -> "number" ONLY as the numbering abbreviation, i.e. when a number
# follows ("No. 5", "Flat No 12"). Bare "No" (negation) and phrases like "No
# Objection Certificate" must be left alone — the old unconditional rule voiced
# them as "number Objection Certificate".
_NO_NUMBER_RE = re.compile(r"\b[Nn]o\.?(?=\s*\d)")


_ROMANIZED_OVERRIDE_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(ROMANIZED_WORD_OVERRIDES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def apply_romanized_overrides(text: str) -> str:
    """Replace known romanized spelling variants with their native-script form.

    A2 (Round 3): runs BEFORE segmentation so the substituted Devanagari drives
    both pronunciation and language routing. Whole-word and case-insensitive.
    """
    return _ROMANIZED_OVERRIDE_RE.sub(
        lambda m: ROMANIZED_WORD_OVERRIDES[m.group(1).lower()], text
    )


def spell_acronym(token: str, sep: str = LETTER_SEP) -> str:
    """Convert one acronym token to its spoken letter names."""
    if token.upper() in ACRONYM_OVERRIDES:
        return ACRONYM_OVERRIDES[token.upper()]
    letters = re.sub(r"[^A-Z]", "", token.upper())
    return sep.join(LETTER_NAMES.get(ch, ch) for ch in letters)


def expand_acronyms(text: str, sep: str = LETTER_SEP) -> str:
    """Spell out standalone uppercase acronyms and common abbreviations."""
    def _sub(match: "re.Match[str]") -> str:
        token = match.group(0)
        if token.upper() in ACRONYM_PASSTHROUGH:
            return token
        letters = re.sub(r"[^A-Z]", "", token.upper())
        if len(letters) < 2:
            return token
        return spell_acronym(token, sep=sep)

    text = _ACRONYM_RE.sub(_sub, text)
    text = _ABBREVIATION_RE.sub(lambda m: ABBREVIATION_OVERRIDES[m.group(1)], text)
    return _NO_NUMBER_RE.sub("number ", text)


# Positional list connectors per language (first, middle, last), so a numbered
# list ("1. 2. 3.") is read as natural flowing speech ("முதலாவது… அடுத்தது…
# கடைசியா…") instead of robotic digits — AND each item is TERMINATED so the
# sentence chunker splits between items and the pause falls between them (Task 2).
_LIST_CONNECTORS = {  # (first, middle, last)
    "ta": ("முதலாவது", "அடுத்தது", "கடைசியா"),
    "hi": ("पहले", "फिर", "और आख़िर में"),
    "te": ("మొదట", "తర్వాత", "చివరగా"),
    "kn": ("ಮೊದಲು", "ನಂತರ", "ಕೊನೆಯದಾಗಿ"),
    "ml": ("ആദ്യം", "പിന്നെ", "അവസാനം"),
    "en": ("First,", "then", "and finally"),
}
_SENT_END = ".!?।"  # sentence terminators (incl. Devanagari danda)
# A list marker: 1-2 digit number followed by '.' or ')' at a token boundary,
# then whitespace. Anchored so it won't touch "No. 5", "63-21", "2 months", etc.
_ENUM_MARKER_RE = re.compile(r"(?:(?<=^)|(?<=\s))(\d{1,2})[.)](\s+)")


def speak_enumerations(text: str, lang: str) -> str:
    """Turn a numbered list ("1. … 2. … 3. …") into flowing, TERMINATED speech
    with positional connectors in `lang` ("முதலாவது … . அடுத்தது … . கடைசியா …
    ."), so it doesn't sound like digits AND each item ends in a full stop — that
    lets the sentence chunker split between items so the pause lands between them,
    not after a number. Runs BEFORE number normalization. Non-list numbers (no
    markers) and unknown languages are returned unchanged."""
    conn = _LIST_CONNECTORS.get(lang)
    if not conn:
        return text
    matches = list(_ENUM_MARKER_RE.finditer(text))
    if not matches:
        return text
    first, mid, last = conn
    n = len(matches)

    intro = text[:matches[0].start()].rstrip()
    if intro and intro[-1] not in _SENT_END + ":":
        intro += "."
    parts = [intro] if intro else []
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < n else len(text)
        item = text[start:end].strip().rstrip(",;" + _SENT_END).strip()
        if not item:
            continue
        connector = first if i == 0 else (last if i == n - 1 else mid)
        parts.append(f"{connector} {item}.")
    return " ".join(p for p in parts if p).strip()


# ------------------------------------------------------------------
# Language-keyed normalization: pronunciation lexicon, Latin->native
# transliteration, unsupported-char stripping, residual validation.
#
# Design: every function here takes a target `lang` code and applies THAT
# language's script/rules. The per-segment voice language (from segmentation +
# lang_router routing) selects the ruleset, so a multi-language reply is
# normalized segment-by-segment, each in its own language. Data lives in
# editable JSON (pronunciation_lexicon.json / transliteration_map.json) so
# non-coders can tune pronunciations per language without touching this logic.
# ------------------------------------------------------------------

# Languages we render into native script. Anything else (incl. "en") keeps the
# Latin/English path (English letter-name acronym spelling, no transliteration).
# Covers every language Indic Parler-TTS has a voice for (see speakers.json).
INDIC_TTS_LANGS = {
    "ta", "hi", "te", "ml", "kn", "bn", "gu", "mr", "pa", "or", "as",
    "sa", "ne", "brx", "doi", "mni",
}

# Virama / halant / pulli code points across the Indic scripts we render into.
# Used to strip a pure consonant's virama before attaching a vowel sign, so the
# abugida transliterator works for every script, not just Tamil (U+0BCD).
_INDIC_VIRAMAS = (
    "्"  # Devanagari
    "্"  # Bengali-Assamese
    "੍"  # Gurmukhi
    "્"  # Gujarati
    "୍"  # Odia
    "்"  # Tamil
    "్"  # Telugu
    "್"  # Kannada
    "്"  # Malayalam
)

# Punctuation that maps to natural speech pauses and is allowed to remain in the
# TTS-bound text of any language (everything else non-script is a residual).
_ALLOWED_PUNCT = set(" \t\n.,!?;:'\"()-–—…।‌‍")

_lexicon_cache: dict | None = None
_translit_cache: dict | None = None


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_lexicon(path: Path | str = _LEXICON_PATH) -> dict:
    """Load (and cache) the language-keyed acronym pronunciation lexicon."""
    global _lexicon_cache
    if _lexicon_cache is None:
        _lexicon_cache = _load_json(Path(path))
    return _lexicon_cache


def load_translit_map(path: Path | str = _TRANSLIT_PATH) -> dict:
    """Load (and cache) the language-keyed transliteration/spell-out data."""
    global _translit_cache
    if _translit_cache is None:
        _translit_cache = _load_json(Path(path))
    return _translit_cache


# Markdown / formatting / symbol characters that break TTS and carry no speech
# value. Stripped (replaced with a space) regardless of language.
_UNSUPPORTED_RE = re.compile(r"[*_#`~>|\[\]{}<>^=\\/@+•·►▪◦●]+")
# Emoji / pictographs / symbol blocks — removed outright.
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\U00002190-\U000021FF\U00002B00-\U00002BFF️]"
)


def strip_unsupported(text: str) -> str:
    """Remove markdown, emoji and stray symbols that garble TTS (Req 4).

    Language-agnostic: keeps letters (any script), digits and speech-mapping
    punctuation; drops formatting characters and pictographs. Collapses the
    whitespace it introduces.
    """
    text = _EMOJI_RE.sub(" ", text)
    text = _UNSUPPORTED_RE.sub(" ", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def _lexicon_for(lang: str) -> dict:
    entries = load_lexicon().get(lang, {})
    # Skip metadata keys (leading underscore) so they never match a token.
    return {k: v for k, v in entries.items() if not k.startswith("_")}


def apply_pronunciation_lexicon(text: str, lang: str) -> str:
    """Replace curated acronyms/terms with their native-script pronunciation (Req 3).

    Whole-word, case-insensitive match on the lexicon keys for `lang`. Each
    entry's `text` is the exact native rendering (letters pre-spelled for
    say='letters', a single word for say='word'). Runs BEFORE automatic
    transliteration so curated terms bypass the rough auto path. Longest keys
    first so e.g. GSTIN wins over GST.
    """
    entries = _lexicon_for(lang)
    if not entries:
        return text
    keys = sorted(entries, key=len, reverse=True)
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b", re.IGNORECASE
    )
    # Map upper-cased key -> replacement for case-insensitive lookup.
    upper = {k.upper(): v["text"] for k, v in entries.items()}
    return pattern.sub(lambda m: upper[m.group(1).upper()], text)


def _spell_letters_native(token: str, lang: str) -> str:
    """Spell an all-caps token letter-by-letter using `lang`'s letter names."""
    letters = load_translit_map().get(lang, {}).get("letters", {})
    if not letters:
        return token
    out = [letters.get(ch.upper()) for ch in token if ch.isalpha()]
    return " ".join(p for p in out if p)


def _translit_word_native(word: str, lang: str) -> str:
    """Character-level abugida transliteration of one lowercase Latin word.

    Greedy: match a consonant (digraph first) then an optional following vowel,
    combining C+V into a single akshara; a bare consonant keeps its virama; a
    bare vowel uses its independent form. Returns "" if the language's translit
    rules aren't seeded yet (caller then falls back to letter-spelling).
    """
    rules = load_translit_map().get(lang, {}).get("translit", {})
    cons = {**rules.get("consonants", {}), **rules.get("digraph_consonants", {})}
    vsign = rules.get("vowel_signs", {})
    ivow = rules.get("independent_vowels", {})
    if not cons or not vsign:
        return ""
    # Virama (pulli/halant) differs per script; strip whichever this script uses
    # when attaching a vowel sign. `virama` may be set explicitly in the rules;
    # otherwise fall back to the set of Indic viramas so any script works.
    virama = rules.get("virama") or _INDIC_VIRAMAS

    w = word.lower()
    # Longest-match key lists (digraphs before singles).
    cons_keys = sorted(cons, key=len, reverse=True)
    vow_keys = sorted(set(vsign) | set(ivow), key=len, reverse=True)

    out: list[str] = []
    i = 0
    n = len(w)
    while i < n:
        # try consonant (+ optional vowel)
        ck = next((k for k in cons_keys if w.startswith(k, i)), None)
        if ck:
            base = cons[ck]
            i += len(ck)
            vk = next((k for k in vow_keys if w.startswith(k, i)), None)
            if vk is not None and vk in vsign:
                # strip the pure-consonant virama, attach the vowel sign
                out.append(base.rstrip(virama) + vsign[vk])
                i += len(vk)
            else:
                out.append(base)  # bare consonant keeps virama
            continue
        # try standalone vowel
        vk = next((k for k in vow_keys if w.startswith(k, i)), None)
        if vk is not None and vk in ivow:
            out.append(ivow[vk])
            i += len(vk)
            continue
        # unknown char (shouldn't happen for pure Latin words): skip it
        i += 1
    return "".join(out)


_LATIN_TOKEN_RE = re.compile(r"[A-Za-z]+")


def transliterate_latin(text: str, lang: str) -> str:
    """Render any remaining Latin word into `lang`'s native script (Req 1).

    Order per token: curated loanword -> (all-caps leftover) native letter
    spell-out -> automatic abugida transliteration -> native letter spell-out
    fallback. Non-Latin text is untouched. For non-Indic `lang` (e.g. "en")
    this is a no-op. Guarantees no bare Latin word survives for an Indic voice.
    """
    if lang not in INDIC_TTS_LANGS:
        return text
    words = load_translit_map().get(lang, {}).get("words", {})
    words = {k.lower(): v for k, v in words.items() if not k.startswith("_")}

    def _sub(m: "re.Match[str]") -> str:
        tok = m.group(0)
        low = tok.lower()
        if low in words:
            return words[low]
        # An all-caps leftover (acronym not in the lexicon) reads best spelled.
        if tok.isupper() and len(tok) >= 2:
            spelled = _spell_letters_native(tok, lang)
            if spelled:
                return spelled
        auto = _translit_word_native(tok, lang)
        if auto:
            return auto
        return _spell_letters_native(tok, lang) or tok

    return _LATIN_TOKEN_RE.sub(_sub, text)


def _script_range_for(lang: str):
    return SCRIPT_RANGES.get(lang)


class ResidualLatinError(ValueError):
    """Raised when Latin text would reach an Indic TTS voice — which can't
    pronounce it, producing garbled audio. This should be impossible after
    `normalize_for_voice` (transliterate_latin guarantees no bare Latin), so it
    firing means the transliteration pipeline regressed or was bypassed."""


def validate_normalized(text: str, lang: str) -> list[str]:
    """Return residual tokens NOT in `lang`'s script/allowed punctuation (Req 6).

    Residuals are runs of Latin letters, runs of digits, or individual stray
    symbols — anything the Indic voice can't pronounce in-language.

    FAILS LOUDLY (Task 1): residual **Latin** raises `ResidualLatinError` — an
    Indic voice reading Latin is the exact garbled-audio bug, and since
    normalization guarantees no Latin survives, its presence is a real
    regression that must not be spoken. Residual digits/symbols are logged at
    ERROR (they degrade rather than crash). Always returns [] for non-Indic
    `lang`.
    """
    rng = _script_range_for(lang)
    if lang not in INDIC_TTS_LANGS or rng is None:
        return []
    lo, hi = rng
    residuals: list[str] = []
    buf = ""
    buf_kind = None  # "latin" | "digit"

    def flush():
        nonlocal buf, buf_kind
        if buf:
            residuals.append(buf)
        buf, buf_kind = "", None

    for ch in text:
        code = ord(ch)
        if lo <= code <= hi or ch in _ALLOWED_PUNCT:
            flush()
            continue
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            if buf_kind != "latin":
                flush()
                buf_kind = "latin"
            buf += ch
        elif ch.isdigit():
            if buf_kind != "digit":
                flush()
                buf_kind = "digit"
            buf += ch
        else:
            flush()
            residuals.append(ch)
    flush()

    if residuals:
        latin = [r for r in residuals if r and ("a" <= r[0].lower() <= "z")]
        other = [r for r in residuals if r not in latin]
        if other:
            log.error(
                "residual non-%s tokens after normalization (digits/symbols reach "
                "the Indic voice): %r | text=%r", lang, other, text[:120],
            )
        if latin:
            raise ResidualLatinError(
                f"Latin text {latin!r} would reach the {lang!r} voice — it cannot "
                f"pronounce Latin. Normalization/transliteration failed. text={text[:120]!r}"
            )
    return residuals


def warn_uncovered_acronyms(text: str, lang: str) -> list[str]:
    """Log a warning for any uppercase acronym in `text` that has no curated
    pronunciation for `lang`.

    Rationale: an acronym not in the lexicon falls through to a generic
    letter-spell or, worse, is voiced as a word (e.g. "AI" -> "ayee"). This
    guard surfaces such gaps in the LOGS the moment new copy introduces an
    unknown acronym, instead of them being discovered by ear in production.
    "Covered" = present in this language's pronunciation lexicon, or in the
    English acronym/passthrough overrides. Returns the list of uncovered tokens.
    """
    lex = {k.upper() for k in _lexicon_for(lang)}
    uncovered = []
    for m in re.finditer(r"\b[A-Z]{2,}\b", text):
        tok = m.group(0)
        if tok in lex or tok in ACRONYM_OVERRIDES or tok in ACRONYM_PASSTHROUGH:
            continue
        uncovered.append(tok)
    if uncovered:
        log.warning(
            "TTS acronym-coverage: %r not in the %s pronunciation lexicon — it "
            "will be rough letter-spelled; add a curated entry. text=%r",
            sorted(set(uncovered)), lang, text[:120],
        )
    return uncovered


_SPACED_ACRONYM_RE = re.compile(r"(?<![A-Za-z])(?:[A-Z]\s+){1,}[A-Z](?![A-Za-z])")


def collapse_spaced_acronyms(text: str) -> str:
    """Collapse a run of single capital letters separated by spaces ("G S T",
    "N O C", "T M") into one token ("GST", "NOC", "TM").

    The pronunciation lexicon is keyed on the unspaced form (GST -> "ஜி எஸ் டி",
    NOC -> "என் ஓ சி"). A spaced acronym misses that key and falls through to
    rough PER-LETTER abugida transliteration — "N O C" -> "ன் ஒ க்", "G S T" ->
    "க் ஸ் ட்" — which Parler renders as gibberish (the doc-list distortion).
    Collapsing first lets the curated spelling win. Single stray capitals ("I",
    "A") are left alone (the run must be 2+ letters).
    """
    return _SPACED_ACRONYM_RE.sub(lambda m: re.sub(r"\s+", "", m.group(0)), text)


def normalize_for_voice(text: str, lang: str) -> str:
    """Full per-segment normalization keyed on the segment's VOICE language.

    This is the safety net applied just before synthesis, once the target
    language of a segment is known:
      1. strip markdown/emoji/symbols (Req 4),
      2. collapse spaced acronyms so curated spellings match (G S T -> GST),
      3. for an Indic voice: pronunciation lexicon (Req 3) then Latin->native
         transliteration (Req 1), then residual validation/logging (Req 6),
      4. for the English voice: pronunciation lexicon first too (e.g. PAN said
         as the word "pan", not letter-spelled "pee ay en" — matching how
         every Indic language already treats it), then expand_acronyms() for
         anything not curated.
    Numbers/currency/dates are already expanded upstream per segment language,
    so they are not repeated here.
    """
    text = strip_unsupported(text)
    text = collapse_spaced_acronyms(text)
    # Coverage guard: warn (don't fail) on any acronym without a curated
    # pronunciation for this voice language, before it's spelled/synthesized.
    warn_uncovered_acronyms(text, lang)
    if lang in INDIC_TTS_LANGS:
        text = apply_pronunciation_lexicon(text, lang)
        text = transliterate_latin(text, lang)
        validate_normalized(text, lang)
    else:
        text = apply_pronunciation_lexicon(text, lang)
        text = expand_acronyms(text)
    return re.sub(r"\s{2,}", " ", text).strip()


# ------------------------------------------------------------------
# Numbers / currency / dates / IDs / phones
# ------------------------------------------------------------------

ENGLISH_DIGITS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
}
_MONTH_NAMES = {v: k.capitalize() for k, v in _MONTHS.items()}

_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth",
    15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
    19: "nineteenth", 20: "twentieth", 21: "twenty first",
    22: "twenty second", 23: "twenty third", 24: "twenty fourth",
    25: "twenty fifth", 26: "twenty sixth", 27: "twenty seventh",
    28: "twenty eighth", 29: "twenty ninth", 30: "thirtieth",
    31: "thirty first",
}

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?\u0964])\s+")


# def _cardinal(value: int | str, lang: str) -> str:
#     if isinstance(value, str) and not value.strip():
#         return _inum(0, lang=lang)
#     try:
#         return _inum(int(value), lang=lang)
#     except Exception:
#         return _inum(int(value), lang="en")

def _native_digits_fallback(n: int, lang: str) -> str | None:
    """Read an integer digit-by-digit using the per-language `digits` map.

    Req 2 fallback: when indic_numtowords doesn't support `lang`, this still
    yields NATIVE-script output (digit-by-digit, no lakh/crore grouping — the
    library handles grouping for the languages it supports) instead of silently
    dropping to English. Returns None if the language has no seeded digit map.
    """
    digits = load_translit_map().get(lang, {}).get("digits", {})
    digits = {k: v for k, v in digits.items() if not k.startswith("_")}
    if not digits:
        return None
    out = [digits.get(ch) for ch in str(abs(n))]
    if any(p is None for p in out):
        return None
    return " ".join(out)


def _cardinal(value: int | str, lang: str) -> str:
    if isinstance(value, str) and not value.strip():
        return _inum(0, lang=lang)
    try:
        n = int(value)
    except (ValueError, TypeError):
        # Not a clean integer after all the regex work upstream — treat as
        # zero rather than crashing the whole pipeline on one bad token.
        return _inum(0, lang=lang)
    try:
        return _inum(n, lang=lang)
    except Exception:
        # Library lacks this language: prefer a NATIVE digit-by-digit reading
        # over an English fallback, so the number still matches the voice.
        native = _native_digits_fallback(n, lang)
        return native if native is not None else _inum(n, lang="en")


def _digit_word(digit: str, lang: str) -> str:
    if lang == "en":
        return ENGLISH_DIGITS[digit]
    try:
        return _inum(int(digit), lang=lang)
    except Exception:
        digits = load_translit_map().get(lang, {}).get("digits", {})
        val = digits.get(digit)
        return val if val and not val.startswith("_") else ENGLISH_DIGITS[digit]


def _say_digits(digits: str, lang: str = "en") -> str:
    """Read a digit string one digit at a time in the segment language."""
    return " ".join(_digit_word(d, lang) for d in digits if d.isdigit())


def _number_words(num_str: str, lang: str) -> str:
    """Convert a (possibly comma-grouped, possibly decimal) number to words."""
    num_str = num_str.replace(",", "")
    if "." in num_str:
        intp, decp = num_str.split(".", 1)
        words = _cardinal(intp or "0", lang)
        return f"{words} point {_say_digits(decp, lang)}"
    return _cardinal(num_str, lang)


def _spell_id(token: str, lang: str = "en") -> str:
    """Spell an alphanumeric ID: letters by name, digits one-by-one.

    A1 (Round 3): every unit is comma-separated so the model reads each
    letter individually (e.g. "A" "B" -> "ay, bee") instead of fusing
    adjacent letters into a single word ("eyeB"). Structural separators
    (/ - _ .) become a stronger period break.
    """
    groups: list[list[str]] = [[]]
    for ch in token:
        if ch.isalpha():
            groups[-1].append(LETTER_NAMES.get(ch.upper(), ch))
        elif ch.isdigit():
            groups[-1].append(_digit_word(ch, lang))
        elif ch in "/-_.":
            groups.append([])
    spoken = ". ".join(", ".join(g) for g in groups if g)
    return spoken.strip(" ,.")


# Per-language spoken word for the rupee, so a currency amount inside a native
# sentence is fully in-language (Req 2). Falls back to English "rupees".
CURRENCY_WORDS = {
    "ta": "ரூபாய்", "hi": "रुपये", "te": "రూపాయలు", "ml": "രൂപ",
    "kn": "ರೂಪಾಯಿ", "bn": "টাকা", "gu": "રૂપિયા", "mr": "रुपये", "en": "rupees",
}

_ID_RE = re.compile(
    r"\b(?=[A-Z0-9/_.-]*[A-Z])(?=[A-Z0-9/_.-]*[0-9])"
    r"[A-Z0-9]+(?:[/_.-][A-Z0-9]+)*\b"
)
_MONTH_DATE_RE = re.compile(
    r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b",
    re.IGNORECASE,
)
_NUM_DATE_RE = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b")
_CURRENCY_RE = re.compile(r"(?:Rs\.?|rupees|₹)\s*(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_PERCENT_RE = re.compile(r"([\d,]+(?:\.\d+)?)\s*(?:percent\b|%)", re.IGNORECASE)
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_PHONE_RE = re.compile(r"\b\+?\d[\d-]{5,}\d\b")
_DECIMAL_RE = re.compile(r"\b(\d+)\.(\d+)\b")
_INT_RE = re.compile(r"\b\d[\d,]*\b")
_CLAUSE_RE = re.compile(r"\bclause\s+(\d+)\.(\d+)\(([A-Za-z])\)", re.IGNORECASE)
# A1 (Round 3): bare "4.2(b)" style refs without the literal word "clause".
# Parentheses are removed and spoken out so the "(b)" token isn't dropped.
_SUBCLAUSE_RE = re.compile(r"\b(\d+)\.(\d+)\(([A-Za-z])\)")


def _normalize_sentence(sentence: str, lang: str) -> str:
    s = sentence

    # NOTE on ordering: substitutions run most-specific-first (clause refs,
    # then dates, then IDs) so a generic later regex (_INT_RE) never gets a
    # chance to mis-consume digits that a more specific pattern should have
    # claimed. This ordering is load-bearing -- if you add a new pattern,
    # insert it ABOVE _INT_RE and verify with test_normalize.py that it
    # doesn't get partially consumed by an earlier rule first.
    def clause_ref(m):
        return (
            f"clause {_cardinal(m.group(1), lang)} point {_cardinal(m.group(2), lang)}, "
            f"sub-clause {m.group(3).lower()}"
        )

    s = _CLAUSE_RE.sub(clause_ref, s)

    def subclause_ref(m):
        return (
            f"{_cardinal(m.group(1), lang)} point {_cardinal(m.group(2), lang)}, "
            f"sub-clause {m.group(3).lower()}"
        )

    s = _SUBCLAUSE_RE.sub(subclause_ref, s)

    def month_date(m):
        month = _MONTH_NAMES[_MONTHS[m.group(1).lower()]]
        day = int(m.group(2))
        year = _cardinal(m.group(3), "en")
        return f"{month} {_ORDINALS.get(day, _cardinal(day, 'en'))}, {year}"

    s = _MONTH_DATE_RE.sub(month_date, s)

    def num_date(m):
        day, month, year = int(m.group(1)), int(m.group(2)), m.group(3)
        month_name = _MONTH_NAMES.get(month, _cardinal(month, "en"))
        return f"{_ORDINALS.get(day, _cardinal(day, 'en'))} of {month_name}, {_cardinal(year, 'en')}"

    s = _NUM_DATE_RE.sub(num_date, s)
    s = _ID_RE.sub(lambda m: _spell_id(m.group(0), lang), s)

    def currency(m):
        amount = m.group(1)
        if "." in amount:
            intp, decp = amount.replace(",", "").split(".", 1)
            paise = _cardinal(decp.ljust(2, "0")[:2], lang)
            return f"{_cardinal(intp, lang)} rupees and {paise} paise"
        return f"{_number_words(amount, lang)} rupees"

    s = _CURRENCY_RE.sub(currency, s)
    s = _PERCENT_RE.sub(lambda m: f"{_number_words(m.group(1), lang)} percent", s)

    def time_words(m):
        hour, minute = int(m.group(1)), int(m.group(2))
        h = _cardinal(hour, lang)
        if minute == 0:
            return f"{h} o'clock"
        if minute < 10:
            return f"{h} oh {_cardinal(minute, lang)}"
        return f"{h} {_cardinal(minute, lang)}"

    s = _TIME_RE.sub(time_words, s)

    def phone(m):
        token = m.group(0)
        groups = token.split("-")
        return ", ".join(_say_digits(g, lang) for g in groups if g)

    s = _PHONE_RE.sub(phone, s)
    s = _DECIMAL_RE.sub(
        lambda m: f"{_cardinal(m.group(1), lang)} point {_say_digits(m.group(2), lang)}", s
    )

    def integer(m):
        raw = m.group(0).replace(",", "")
        if len(raw) >= 5:
            return _say_digits(raw, lang)
        return _cardinal(raw, lang)

    s = _INT_RE.sub(integer, s)
    return s


def normalize_entities(text: str, default_lang: str | None = None) -> str:
    """
    Normalize numbers, currency, dates, times, percentages, IDs and phone
    numbers to spoken words. Quantity numbers use each sentence's detected
    context language, falling back to `default_lang` (or "en" if that is
    also None) whenever script/hint detection has LOW CONFIDENCE -- this is
    the fix for numbers silently defaulting to whichever language's hint
    words happen to tie-break first.
    """
    text = re.sub(r"\bRs\.\s*", "Rs ", text)
    result = []
    for sent in _SENT_SPLIT_RE.split(text):
        if not sent.strip():
            continue
        if default_lang:
            lang = default_lang
        else:
            lang, confidence = detect_lang_scored(sent, default="en")
            if confidence == 0.0:
                lang = "en"
        result.append(_normalize_sentence(sent, lang))
    return " ".join(result)


_CURRENCY_PRE_RE = re.compile(
    r"(?:Rs\.?|₹)\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:rupees|rs\b)",
    re.IGNORECASE,
)


def _expand_currency_in_lang(text: str, lang: str) -> str:
    """Expand 'Rs 2500' / '₹2500' / '2500 rupees' into spoken words in `lang`.

    Runs BEFORE language segmentation so the Latin currency marker ('Rs') can't
    carve the amount into its own English segment — which is what made a rupee
    amount inside a Tamil sentence come out in English (Req 2). The rupee word
    is taken from CURRENCY_WORDS per language.
    """
    rupees_word = CURRENCY_WORDS.get(lang, CURRENCY_WORDS["en"])

    def _sub(m: "re.Match[str]") -> str:
        amount = m.group(1) or m.group(2)
        if "." in amount:
            intp, decp = amount.replace(",", "").split(".", 1)
            paise = _cardinal(decp.ljust(2, "0")[:2], lang)
            paise_word = "paise" if lang == "en" else "பைசா" if lang == "ta" else "paise"
            return f"{_number_words(intp, lang)} {rupees_word} {paise_word} {paise}"
        return f"{_number_words(amount, lang)} {rupees_word}"

    return _CURRENCY_PRE_RE.sub(_sub, text)


def normalize_currency_pre(text: str) -> str:
    """Per-sentence currency expansion keyed on each sentence's detected language.

    Native script wins (confidence 1.0), so a Tamil sentence's rupee amount is
    spoken in Tamil; a purely English/romanized sentence falls back to English.
    """
    # Collapse "Rs." -> "Rs " first: otherwise the trailing period makes the
    # sentence splitter orphan the amount ("...Rs." | "2500 ...").
    text = re.sub(r"\bRs\.\s*", "Rs ", text)
    out = []
    for sent in _SENT_SPLIT_RE.split(text):
        if not sent.strip():
            continue
        lang = detect_lang(sent, default="en")
        out.append(_expand_currency_in_lang(sent, lang))
    return " ".join(out) if out else text


def normalize_by_language_segments(text: str, default_lang: str = "en") -> str:
    """
    Segment first, then normalize entities in each segment's language. This is
    the structural path used by the full Indic Parler preprocessing pipeline.
    Each segment's OWN detected language is passed through directly as
    `default_lang` to `normalize_entities`, since segmentation already ran
    detect_lang_scored once for the segment -- this avoids re-deriving
    confidence per-sentence inside a segment that segmenter.py already
    classified with full script-based certainty (native-script segments are
    always confidence 1.0; only romanized segments carry residual risk, and
    that risk was already filtered by HINT_CONFIDENCE_FLOOR at segmentation
    time).
    """
    parts: list[str] = []
    for segment in segment_by_language(text, default_lang=default_lang):
        parts.append(normalize_entities(segment.text, default_lang=segment.lang))
    return " ".join(parts)


# ------------------------------------------------------------------
# Conversational turn splitting (Problem 3)
# ------------------------------------------------------------------

def _split_long(sentence: str, max_chars: int) -> list[str]:
    pieces = re.split(r"(?<=[,;:])\s+", sentence)
    out: list[str] = []
    cur = ""
    for piece in pieces:
        if cur and len(cur) + 1 + len(piece) > max_chars:
            out.append(cur)
            cur = piece
        else:
            cur = f"{cur} {piece}".strip()
    if cur:
        out.append(cur)
    return out


def split_turns(
    text: str,
    max_chars: int = 240,
    sentence_gap: float = 0.18,
    turn_gap: float = 0.55,
) -> list[tuple[str, float]]:
    """
    Split text into synthesis segments, each paired with the silence (in
    seconds) to append after it. A larger `turn_gap` is used after a
    sentence ending in '?' or '!' (an implied speaker-turn change), and a
    smaller `sentence_gap` between ordinary sentences.
    """
    text = text.strip()
    if not text:
        return []
    segments: list[tuple[str, float]] = []
    sentences = [s for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    for sentence in sentences:
        sentence = sentence.strip()
        gap = turn_gap if sentence.endswith(("?", "!", "?\"", "!\"")) else sentence_gap
        if len(sentence) > max_chars:
            pieces = _split_long(sentence, max_chars)
            for j, piece in enumerate(pieces):
                segments.append((piece, gap if j == len(pieces) - 1 else sentence_gap))
        else:
            segments.append((sentence, gap))
    return segments


def preprocess(
    text: str,
    expand_acronyms_flag: bool = False,
    normalize_numbers: bool = True,
    letter_sep: str = LETTER_SEP,
    default_lang: str = "en",
    segment_before_numbers: bool = True,
) -> str:
    """
    Language-agnostic text-stage preprocessing: strip unsupported characters,
    apply romanized-word overrides, then expand numbers/currency/dates per
    segment language.

    Acronyms/loanwords are NO LONGER spelled here by default: the correct
    spelling depends on the VOICE that will speak each segment (an English
    voice wants "pee ay en", a Tamil voice wants "பான்"), which is only known
    at synthesis time. `code_switch_tts_v3.synthesize()` calls
    `normalize_for_voice()` per segment keyed on the resolved voice language.
    Pass `expand_acronyms_flag=True` for the legacy English-only spell-out
    (used when there is no per-voice synthesis stage downstream).
    """
    text = strip_unsupported(text)
    text = apply_romanized_overrides(text)
    if normalize_numbers:
        # Currency first, keyed on each sentence's own language, so the Latin
        # "Rs"/"₹" marker doesn't split a native amount into an English segment.
        text = normalize_currency_pre(text)
        if segment_before_numbers:
            text = normalize_by_language_segments(text, default_lang=default_lang)
        else:
            text = normalize_entities(text, default_lang=None if default_lang == "auto" else default_lang)
    if expand_acronyms_flag:
        text = expand_acronyms(text, sep=letter_sep)
    return text
