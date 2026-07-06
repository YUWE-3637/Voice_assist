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
from code_switch_tts_v3 import plan_segment_voices, load_speakers_registry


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
        "every registry entry has name + description",
        all("name" in e and "description" in e
            for genders in registry.values() for e in genders.values()),
        True,
    )


def main() -> int:
    test_task1_language_detection()
    test_task2_voice_continuity()
    test_task3_speaker_index()
    print()
    if _failures:
        print(f"FAILED: {_failures} check(s) failed.")
        return 1
    print("ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
