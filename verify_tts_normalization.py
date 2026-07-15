"""
Verification for the language-keyed TTS normalization + acronym lexicon.

Runs the required 5-case Tamil audio test (inline English, rupee amount, year,
acronym GSTIN/PAN/DSC, long answer) plus one cross-language sanity check (the
acronym test in Hindi with a seeded Hindi lexicon), through the REAL
IndicParlerEngine so the per-segment normalization is exercised end-to-end.

For each case it prints the raw text, then the engine logs (per segment) the
raw->spoken normalization, token budget, and pre/post-trim duration; residual
non-native tokens are logged as WARNINGs by validate_normalized(). Output WAVs
go to pipeline_outputs/verify_*.wav and each case's total audio duration is
printed so runaway (bloated) durations are visible.

Run:
    /shared/zolvit-env/bin/python verify_tts_normalization.py
"""

from __future__ import annotations

import time
from pathlib import Path

import soundfile as sf

import tts_normalize_v3 as tts_normalize
from code_switch_tts_v3 import IndicParlerEngine
from logging_config import setup_logging

setup_logging()

OUT = Path("pipeline_outputs") / "verify"
OUT.mkdir(parents=True, exist_ok=True)
OUT.mkdir(exist_ok=True)

# (label, raw_text, default_lang) — default_lang seeds number/segment language.
CASES = [
    ("ta_inline_english", "உங்க GST registration முடிஞ்சது, இப்போ PAN card apply பண்ணுங்க.", "en"),
    ("ta_rupee_amount",   "இந்த சர்வீஸுக்கு Rs. 2500 ஆகும், ஜிஎஸ்டி எக்ஸ்ட்ரா.", "en"),
    ("ta_year",           "உங்க கம்பெனி 2026 ல ரெஜிஸ்டர் ஆனது, அடுத்த ரெனீவல் 2027.", "en"),
    ("ta_acronyms",       "GSTIN, PAN, DSC எல்லாம் தேவை. TAN இல்லைனாலும் OK.", "en"),
    ("ta_long",
     "நீங்க புது கம்பெனி ஸ்டார்ட் பண்ணணும்னா, முதல்ல ஒரு நல்ல பேரு யோசிச்சு "
     "வைக்கணும். அப்புறம் PAN, TAN, DSC மாதிரி டாக்குமெண்ட்ஸ் தேவைப்படும். "
     "GST registration வேணும்னா அதுக்கு தனியா அப்ளை பண்ணணும். எல்லாம் முடிய "
     "பத்து நாள் ஆகும், சர்டிஃபிகேட் உங்க இமெயில் ல வந்துடும்.", "en"),
    # Cross-language sanity: same acronym path, Hindi voice + Hindi lexicon.
    ("hi_acronyms",       "आपका GST रजिस्ट्रेशन के लिए PAN और DSC ज़रूरी है।", "hi"),
]


def main() -> None:
    print("Loading Indic Parler-TTS…")
    engine = IndicParlerEngine()
    sr = engine.model.config.sampling_rate

    results = []
    for label, raw, default_lang in CASES:
        norm = tts_normalize.preprocess(
            raw, expand_acronyms_flag=False, normalize_numbers=True,
            default_lang=default_lang, segment_before_numbers=True,
        )
        out_path = OUT / f"verify_{label}.wav"
        print("\n" + "=" * 78)
        print(f"CASE: {label}")
        print(f"RAW:  {raw}")
        print(f"NORM: {norm}")
        t0 = time.time()
        engine.synthesize(norm, str(out_path), gender="female",
                          code_switch_voice_mode="unified")
        synth = time.time() - t0
        info = sf.info(str(out_path))
        dur = info.frames / info.samplerate if info.samplerate else 0.0
        results.append((label, len(norm), dur, synth))
        print(f"AUDIO: {dur:.2f}s  (synth {synth:.1f}s)  -> {out_path}")

    print("\n" + "=" * 78)
    print(f"{'case':22} {'norm_chars':>10} {'audio_s':>8} {'synth_s':>8}  ~s/char")
    for label, nchars, dur, synth in results:
        print(f"{label:22} {nchars:>10} {dur:>8.2f} {synth:>8.1f}  {dur/max(nchars,1):.3f}")
    print("\nSanity: audio_s should scale with norm_chars (no ~30s runaway on "
          "short cases). Check the per-segment logs above for raw->spoken "
          "renderings and any 'residual non-XX tokens' warnings.")


if __name__ == "__main__":
    main()
