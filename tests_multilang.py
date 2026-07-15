"""
Model-free tests for the multi-language routing + voice-toggle features.

Covers the pure logic of all three tasks so each fix can be verified without
loading Whisper or Indic Parler-TTS (no GPU, no network, no API key):

  Task 1 — lang_router.detect_requested_languages / build_routing_hint
  Task 2 — code_switch_tts_v3.plan_segment_voices (unified vs per-language)
  Task 3 — code_switch_tts_v3 speaker name-index / resolve-by-name logic

Run:
    python tests_multilang.py
Exits non-zero if any assertion fails; prints PASS/FAIL per case.
"""

from __future__ import annotations

import sys

from lang_router import detect_requested_languages, build_routing_hint
from code_switch_tts_v3 import (
    plan_segment_voices, load_speakers_registry, merge_tiny_segments, _norm_ws,
    _token_budget, _is_meaningful_segment, TTS_TOKENS_CAP, TTS_TOKENS_FLOOR,
)
import tts_normalize_v3 as tts_normalize
from segmenter_v3 import segment_by_language


_failures = 0


def check(name: str, got, expected) -> None:
    global _failures
    ok = got == expected
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        _failures += 1
        print(f"        expected: {expected!r}")
        print(f"        got:      {got!r}")


# ---------------------------------------------------------------------------
# Task 1 — per-segment requested-language detection
# ---------------------------------------------------------------------------
def test_task1_language_detection() -> None:
    print("Task 1 — detect_requested_languages / build_routing_hint")

    codes = lambda t: [r.code for r in detect_requested_languages(t)]

    check(
        "English-phrased 3-language request keeps request order",
        codes("explain GST in Tamil, sales tax in Telugu, and starting a company in Malayalam"),
        ["ta", "te", "ml"],
    )
    check(
        "Tanglish-phrased 3-language request",
        codes("GST-a Tamil-la sollu, sales tax Telugu-la, company Malayalam-la"),
        ["ta", "te", "ml"],
    )
    check(
        "native-script language names detected",
        codes("GST பற்றி தமிழ் ல, sales tax తెలుగు లో"),
        ["ta", "te"],
    )
    check(
        "single-language request -> one code",
        codes("just explain GST in Hindi"),
        ["hi"],
    )
    check(
        "no explicit language request -> empty",
        codes("company puthusa arambika enna document venum"),
        [],
    )
    # build_routing_hint returns a hint only for 2+ languages.
    check(
        "hint is None for single-language",
        build_routing_hint("explain GST in Tamil") is None,
        True,
    )
    check(
        "hint is produced for multi-language",
        build_routing_hint("GST in Tamil and sales tax in Telugu") is not None,
        True,
    )
    hint = build_routing_hint("GST in Tamil, sales tax in Telugu, company in Malayalam") or ""
    check(
        "hint names all requested languages in order",
        ("Tamil, Telugu, Malayalam" in hint),
        True,
    )


# ---------------------------------------------------------------------------
# Task 2 — unified vs per-language code-switch voice planning
# ---------------------------------------------------------------------------
def test_task2_voice_continuity() -> None:
    print("Task 2 — plan_segment_voices")

    # Inline English inside Tamil ("GST", "pay") — normalized/segmented form.
    code_switched = [("GST", "en"), ("கட்டணம்", "ta"), ("pay", "en"), ("பண்ணுங்க", "ta")]
    check(
        "per-language keeps each segment's own voice (old behavior)",
        plan_segment_voices(code_switched, mode="per-language"),
        ["en", "ta", "en", "ta"],
    )
    check(
        "unified folds inline English into the surrounding Tamil voice",
        plan_segment_voices(code_switched, mode="unified"),
        ["ta", "ta", "ta", "ta"],
    )

    # Task 1 co-existence: three substantial topic blocks each a different
    # language, with a short inline English acronym inside the Telugu block.
    LONG_TA = "GST is a tax explanation in tamil that runs well over the short threshold length"
    LONG_TE = "telugu sales tax explanation that is also clearly longer than the short threshold"
    LONG_ML = "malayalam company procedure explanation which is likewise a long substantial block"
    multi = [(LONG_TA, "ta"), (LONG_TE, "te"), ("PAN", "en"), (LONG_ML, "ml")]
    check(
        "unified keeps distinct long topic blocks in their own voice; inline "
        "English borrows its Telugu neighbour",
        plan_segment_voices(multi, mode="unified"),
        ["ta", "te", "te", "ml"],
    )

    # Regression: a short Tamil fragment + a longer English fragment (both short)
    # must NOT flip the Tamil text onto the English voice (the "No Objection
    # Certificate" overlap). Native script always keeps its own voice.
    noc = [("பிசினஸ் முகவரிக்கான", "ta"), ("No Objection Certificate", "en")]
    check(
        "native Tamil never voiced by English; inline English folds into Tamil",
        plan_segment_voices(noc, mode="unified"),
        ["ta", "ta"],
    )

    # Regression: a SUBSTANTIAL English phrase inside a Hindi reply must also fold
    # into the Hindi voice (zero Latin reaches TTS), not stay on the English voice.
    LONG_HI = "यह हिंदी में एक लंबा वाक्य है जो छोटी सीमा से काफ़ी अधिक लंबा है और मुख्य है"
    subst = [(LONG_HI, "hi"), ("No Objection Certificate for the business address", "en")]
    check(
        "substantial English folds into the dominant Hindi voice",
        plan_segment_voices(subst, mode="unified"),
        ["hi", "hi"],
    )

    check(
        "empty input -> empty plan",
        plan_segment_voices([], mode="unified"),
        [],
    )


# ---------------------------------------------------------------------------
# Task 3 — named-speaker resolution / speakers.json as source of truth
# ---------------------------------------------------------------------------
def test_task3_speaker_index() -> None:
    print("Task 3 — named-speaker index from speakers.json")

    registry = load_speakers_registry()

    # Build the same name->entry index the engine builds, from the registry.
    name_index: dict[str, dict] = {}
    for _lang, genders in registry.items():
        for _gender, entry in genders.items():
            if not isinstance(entry, dict) or "name" not in entry:
                continue  # skip metadata keys like "_note"
            name_index.setdefault(entry["name"], entry)

    # A few known speakers from the model card must be resolvable by name.
    for name in ("Rohit", "Divya", "Kavitha", "Mary"):
        check(f"named speaker {name!r} resolvable from registry", name in name_index, True)

    check(
        "resolved entry carries a description",
        bool(name_index.get("Rohit", {}).get("description")),
        True,
    )
    # No name should be hardcoded outside speakers.json — sanity: index is
    # non-trivial and every entry has name+description.
    check(
        "every registry speaker entry has name + description",
        all("name" in e and "description" in e
            for genders in registry.values() for k, e in genders.items()
            if not k.startswith("_")),  # skip metadata keys like "_note"
        True,
    )
    # Task 5: Tamil has no male speaker (not fabricated); requesting male falls
    # back to its female voice, never the English one.
    check("Tamil has no male voice in the registry", "male" in registry["ta"], False)


# ---------------------------------------------------------------------------
# Bug 1 — no Tamil word dropped: coverage + tiny-fragment merge
# ---------------------------------------------------------------------------
def _plan_segments(raw: str) -> list[tuple[str, str, float]]:
    """Reproduce the synthesize() text pipeline: normalize -> split -> segment
    -> merge tiny fragments."""
    p = tts_normalize.preprocess(
        raw, expand_acronyms_flag=True, normalize_numbers=True,
        default_lang="en", segment_before_numbers=True,
    )
    turns = tts_normalize.split_turns(p, max_chars=240, sentence_gap=0.18, turn_gap=0.55) or [(p, 0.0)]
    segs: list[tuple[str, str, float]] = []
    for turn_text, _gap in turns:
        for s in segment_by_language(turn_text, max_chars=240):
            segs.append((s.text, s.lang, 0.0))
    return p, merge_tiny_segments(segs)


def test_bug1_coverage() -> None:
    print("Bug 1 — every word survives to TTS (coverage + tiny-fragment merge)")

    # English at start / middle / end, plus the exact reported example.
    cases = [
        "GST என்பது Goods and Services Tax ஆகும்.",      # english start + sandwiched Tamil
        "Goods and Services Tax ஆகும் இது.",              # english start
        "இது ஒரு GST ஆகும்.",                             # english middle
        "இந்த வரி முறை Goods and Services Tax",           # english end
        "நீங்க GST கட்டணும்",                             # common: one embedded English word
        "GST rate is 18% for this. நன்றி.",               # numbers + punctuation + Tamil tail
    ]
    for raw in cases:
        normalized, merged = _plan_segments(raw)
        recon = _norm_ws("".join(s for s, _l, _g in merged))
        check(f"coverage: no chars dropped for {raw[:32]!r}", recon, _norm_ws(normalized))

    # The reported failure: the Tamil particles must be present after planning.
    _norm, merged = _plan_segments("GST என்பது Goods and Services Tax ஆகும்.")
    joined = "".join(s for s, _l, _g in merged)
    check("Tamil 'என்பது' present in planned audio segments", "என்பது" in joined, True)
    check("Tamil 'ஆகும்' present in planned audio segments", "ஆகும்" in joined, True)

    # No planned segment is an ultra-short isolated fragment any more.
    check(
        "no isolated tiny (<12 char, whitespace-stripped) segment remains",
        all(len(_norm_ws(s)) >= 12 or len(merged) == 1 for s, _l, _g in merged),
        True,
    )


# ---------------------------------------------------------------------------
# Issue 1 — end-of-audio runaway guards (token budget + empty-segment filter)
# ---------------------------------------------------------------------------
def test_issue1_runaway_guards() -> None:
    print("Issue 1 — token budget scaling + empty-segment guard")

    # Budget scales with length, but is clamped to [FLOOR, CAP] — never the
    # model's huge default (which is what lets it babble to ~30s).
    check("tiny segment gets the floor budget", _token_budget("ஆகும்"), TTS_TOKENS_FLOOR)
    check("very long segment is capped", _token_budget("x" * 500), TTS_TOKENS_CAP)
    check(
        "budget is monotonic in length",
        _token_budget("x" * 20) < _token_budget("x" * 120) <= TTS_TOKENS_CAP,
        True,
    )

    # Empty / whitespace / punctuation-only fragments are not meaningful (they
    # must be dropped before TTS so the model never gets junk as a last input).
    for junk in (".", "…", "   ", "!!", "-", "  . "):
        check(f"junk {junk!r} is dropped", _is_meaningful_segment(junk), False)
    for real in ("ஆகும்", "GST", "123", "hello"):
        check(f"real content {real!r} kept", _is_meaningful_segment(real), True)


# ---------------------------------------------------------------------------
# Language-keyed normalization — acronym lexicon, transliteration, currency,
# residual validation (all keyed on the target/voice language)
# ---------------------------------------------------------------------------
def test_language_keyed_normalization() -> None:
    print("Language-keyed normalization — lexicon / translit / currency / validation")

    nfv = tts_normalize.normalize_for_voice

    # Acronyms resolve to native script per language (say=word vs say=letters).
    check("Tamil PAN -> word form", nfv("PAN", "ta"), "பான்")
    check("Tamil DSC -> letters form", nfv("DSC", "ta"), "டி எஸ் சி")
    check("Tamil GST -> letters form", nfv("GST", "ta"), "ஜி எஸ் டி")
    check("Hindi PAN -> native word (cross-language)", nfv("PAN", "hi"), "पैन")
    check("Hindi GST -> native letters (cross-language)", nfv("GST", "hi"), "जी एस टी")
    # English voice now also consults the lexicon: PAN/TAN are said as words
    # (matching every Indic language's convention), genuine initialisms are
    # still letter-spelled.
    check("English PAN said as a word", nfv("PAN", "en"), "pan")
    check("English TAN said as a word", nfv("TAN", "en"), "tan")
    check("English GST still letter-spelled", nfv("GST", "en"), "jee ess tee")
    check("English OPC (newly covered) letter-spelled", nfv("OPC", "en"), "oh pee see")

    # Spaced acronyms ("G S T", "N O C") must collapse to the curated key so
    # they get the correct spelling — not fall through to rough per-letter
    # abugida ("N O C" -> "ன் ஒ க்" gibberish). Regression guard for the
    # doc-list distortion fix.
    check("Tamil spaced 'G S T' -> curated GST", nfv("G S T", "ta"), "ஜி எஸ் டி")
    check("Tamil spaced 'N O C' -> curated NOC", nfv("N O C", "ta"), "என் ஓ சி")
    check("Tamil spaced 'T M' -> curated TM", nfv("T M", "ta"), "டி எம்")
    check("Spaced acronym collapses inline",
          tts_normalize.collapse_spaced_acronyms("ஒரு N O C, மற்றும்"), "ஒரு NOC, மற்றும்")
    check("Single stray capital left alone",
          tts_normalize.collapse_spaced_acronyms("I have a PAN"), "I have a PAN")

    # "No" is only the numbering abbreviation before a number — never in "No
    # Objection Certificate" (which used to be voiced as "number Objection...").
    check("No Objection Certificate keeps 'No'", nfv("A No Objection Certificate", "en"),
          "A No Objection Certificate")
    check("No. before a number still -> number", nfv("Door No. 63", "en"), "Door number 63")

    # Lexicon runs before auto-translit: GSTIN must beat GST (longest key first).
    check(
        "GSTIN wins over GST",
        tts_normalize.apply_pronunciation_lexicon("GSTIN", "ta"),
        "ஜி எஸ் டி ஐ என்",
    )

    # Curated loanwords -> native; unknown all-caps -> native letter spell-out;
    # unknown word -> abugida transliteration (never left as bare Latin).
    check("curated loanword company -> native", nfv("company", "ta"), "கம்பெனி")
    check("curated loanword registration -> native", nfv("registration", "ta"), "ரெஜிஸ்ட்ரேஷன்")
    check("unknown all-caps -> native letters", nfv("XYZ", "ta"), "எக்ஸ் வை செட்")
    check(
        "no bare Latin left for an Indic voice",
        any("a" <= c <= "z" or "A" <= c <= "Z" for c in nfv("hello world", "ta")),
        False,
    )

    # strip_unsupported removes markdown/emoji but keeps letters + speech punct.
    check("markdown stripped", tts_normalize.strip_unsupported("**GST** _ok_"), "GST ok")
    check("emoji stripped", tts_normalize.strip_unsupported("நன்றி 😊"), "நன்றி")

    # Residual validation now FAILS LOUDLY (Task 1): Latin destined for an Indic
    # voice raises; digits/symbols are error-logged and returned.
    raised = False
    try:
        tts_normalize.validate_normalized("இது test123", "ta")
    except tts_normalize.ResidualLatinError:
        raised = True
    check("residual Latin raises ResidualLatinError", raised, True)
    check("residual digits/symbols returned (no raise, error-logged)",
          tts_normalize.validate_normalized("இது 123", "ta"), ["123"])
    check("clean native text has no residuals", tts_normalize.validate_normalized("இது நன்று", "ta"), [])

    # Currency expands in the sentence's own language (Rs doesn't force English).
    check(
        "Tamil rupee amount stays Tamil",
        "ரூபாய்" in tts_normalize.preprocess("இந்த சர்வீஸ் Rs. 2500 ஆகும்.", default_lang="en"),
        True,
    )
    check(
        "English rupee amount stays English",
        "rupees" in tts_normalize.preprocess("The fee is Rs. 2500 only.", default_lang="en"),
        True,
    )


# ---------------------------------------------------------------------------
# Multi-language pronunciation data — every TTS language covered
# ---------------------------------------------------------------------------
def test_all_language_pronunciation_data() -> None:
    print("Multi-language coverage — lexicon + transliteration_map for all TTS langs")

    import json
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    lex = json.load(open(os.path.join(here, "pronunciation_lexicon.json"), encoding="utf-8"))
    tr = json.load(open(os.path.join(here, "transliteration_map.json"), encoding="utf-8"))
    nfv = tts_normalize.normalize_for_voice

    # Every Indic TTS language must be present in BOTH data files with letters.
    for lang in sorted(tts_normalize.INDIC_TTS_LANGS):
        check(f"{lang}: in lexicon", lang in lex, True)
        check(f"{lang}: in transliteration_map", lang in tr, True)
        check(f"{lang}: has A-Z letters", len(tr.get(lang, {}).get("letters", {})) == 26, True)

    # Flagged fixes: Tamil TDS no longer fuses (comma-separated), SMS has virama.
    check("Tamil TDS comma-separated", nfv("TDS", "ta"), "டி, டி, எஸ்")
    check("Tamil SMS has final virama", nfv("SMS", "ta"), "எஸ் எம் எஸ்")

    # TDS distinguishes T from D wherever the script allows (all but Tamil).
    check("Hindi TDS T/D distinct", nfv("TDS", "hi"), "टी डी एस")
    check("Telugu TDS T/D distinct", nfv("TDS", "te"), "టి డి ఎస్")

    # Word-type acronyms render in each script's conventional form.
    check("Hindi PAN", nfv("PAN", "hi"), "पैन")
    check("Telugu PAN", nfv("PAN", "te"), "పాన్")
    check("Bengali AADHAAR", nfv("AADHAAR", "bn"), "আধার")

    # No bare Latin survives for any Indic voice (acronyms + loanword).
    for lang in ("hi", "te", "kn", "ml", "bn", "gu", "pa", "or", "mr", "as"):
        out = nfv("GST registration DSC document", lang)
        has_latin = any("a" <= c <= "z" or "A" <= c <= "Z" for c in out)
        check(f"{lang}: no bare Latin", has_latin, False)

    # Regression (Task 1): the real garbled GST-documents sample must leave ZERO
    # Latin for the Tamil voice, and validate_normalized must RAISE on any Latin.
    gst_sample = ("சிம்பிளா சொல்லணும்னா, G S T registration-க்கு உங்களுக்கு சில டாக்குமெண்ட்ஸ் தேவை. "
                  "விண்ணப்பதாரரின் PAN கார்ட், Aadhaar கார்ட், ஒரு passport-size photo, "
                  "incorporation certificate அல்லது partnership deed, No Objection Certificate, "
                  "ஒரு bank statement. இந்த documents upload பண்ண ஒரு secure link அனுப்புகிறேன்.")
    out = nfv(gst_sample, "ta")
    check("GST sample: zero Latin reaches the Tamil voice",
          any("a" <= c.lower() <= "z" for c in out), False)
    raised = False
    try:
        tts_normalize.validate_normalized("please upload வணக்கம்", "ta")
    except tts_normalize.ResidualLatinError:
        raised = True
    check("validate_normalized raises on residual Latin for an Indic voice", raised, True)

    # "AI" is said as letters (A-I), never the word "ayee". Covered per language.
    check("English AI -> letters", nfv("AI", "en"), "ay eye")
    check("Tamil AI -> letters", nfv("AI", "ta"), "ஏ ஐ")
    # Acronym-coverage guard: flags an unknown acronym, passes covered ones.
    check("coverage guard flags unknown XYZ",
          tts_normalize.warn_uncovered_acronyms("Send your XYZ now", "en"), ["XYZ"])
    check("coverage guard clears covered GST/AI/PAN",
          tts_normalize.warn_uncovered_acronyms("GST AI PAN", "en"), [])

    # Task 3: pinned document-flow vocabulary renders as curated loanwords, not
    # IndicXlit's rough guess. "cancelled cheque" was the item-7 garble source.
    check("Tamil 'cancelled cheque' curated", nfv("cancelled cheque", "ta"), "கேன்சல்ட் செக்")
    check("Tamil 'No Objection Certificate' curated",
          nfv("No Objection Certificate", "ta"), "நோ ஆப்ஜெக்ஷன் சர்டிஃபிகேட்")
    check("Tamil 'upload' curated", nfv("upload", "ta"), "அப்லோட்")

    # Numbered lists become flowing, TERMINATED speech with positional connectors
    # (so the chunker splits between items and pauses fall between them, not after
    # a digit); non-list numbers (No. 5, "2 months") are left untouched.
    check("Tamil list -> terminated connectors",
          tts_normalize.speak_enumerations("தேவை: 1. PAN 2. Aadhaar 3. photo", "ta"),
          "தேவை: முதலாவது PAN. அடுத்தது Aadhaar. கடைசியா photo.")
    check("English list -> terminated connectors",
          tts_normalize.speak_enumerations("You need: 1. a 2. b", "en"),
          "You need: First, a. and finally b.")
    check("non-list numbers untouched",
          tts_normalize.speak_enumerations("Door No. 5, not older than 2 months", "ta"),
          "Door No. 5, not older than 2 months")

    # Gap-driven loanwords (identity/proof/passport/voter/mobile/photo/driving/
    # licence/signature) found in a real logged conversation with no curated
    # form previously — now render naturally instead of falling through to
    # rough auto-transliteration.
    gap_words = {
        "identity": ("ஐடெண்டிட்டி", "ऐडेन्टिटि"),
        "proof": ("ப்ரூஃப்", "प्रुउफ़्"),
        "passport": ("பாஸ்போர்ட்", "पास्पोर्ट्"),
        "voter": ("வோட்டர்", "वोटर्"),
        "mobile": ("மொபைல்", "मोबैल्"),
        "photo": ("போட்டோ", "फोटो"),
        "driving": ("டிரைவிங்", "ड्राइविङ्"),
        "licence": ("லைசென்ஸ்", "लाइसेन्स्"),
        "signature": ("சிக்னேச்சர்", "सिग्नॅचर्"),
    }
    for word, (ta_expected, hi_expected) in gap_words.items():
        check(f"Tamil loanword '{word}'", nfv(word, "ta"), ta_expected)
        check(f"Hindi loanword '{word}'", nfv(word, "hi"), hi_expected)

    # Real problematic sentence from a logged conversation: previously "photo"
    # and friends fell through to rough auto-transliteration; now natural.
    real_sentence = "proof எது? passport, voter ID, அல்லது driving licence?"
    out = nfv(real_sentence, "ta")
    has_latin = any("a" <= c <= "z" or "A" <= c <= "Z" for c in out)
    check("Tamil real conversation sentence: no bare Latin", has_latin, False)
    check(
        "Tamil real conversation sentence: natural rendering",
        out,
        "ப்ரூஃப் எது? பாஸ்போர்ட், வோட்டர் ஐ டி, அல்லது டிரைவிங் லைசென்ஸ்?",
    )


def test_service_documents() -> None:
    print("Service documents — verified data validates, malformed fails loudly")
    import document_delivery as dd
    data = dd.load_service_documents()
    check("all services have non-empty document lists",
          all(d.get("documents") for d in data.values()), True)
    check("GST has 7 documents", len(data["gst"]["documents"]), 7)
    for bad, why in [
        ({"x": {"display": "X", "documents": []}}, "empty list"),
        ({"x": {"display": "", "documents": ["PAN card"]}}, "empty display"),
        ({"x": {"display": "X", "documents": ["PAN", ""]}}, "empty item"),
    ]:
        raised = False
        try:
            dd._validate_service_documents(bad)
        except dd.MalformedServiceData:
            raised = True
        check(f"malformed data raises ({why})", raised, True)


def main() -> int:
    test_task1_language_detection()
    test_task2_voice_continuity()
    test_task3_speaker_index()
    test_bug1_coverage()
    test_issue1_runaway_guards()
    test_language_keyed_normalization()
    test_all_language_pronunciation_data()
    test_service_documents()
    print()
    if _failures:
        print(f"FAILED: {_failures} check(s) failed.")
        return 1
    print("ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
