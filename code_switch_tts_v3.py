"""
code_switch_tts.py

Single-backbone approach for code-switched Indian language TTS.

Indic Parler-TTS natively covers 21 languages (incl. Tamil, Telugu,
Malayalam, Hindi, English) and auto-detects language from the input text.
This wrapper now preprocesses text before synthesis so the model sees clean,
expanded, single-language runs rather than raw digits, raw acronyms, or script
switches mid-generation.

CLI lets you switch the synthesis backend between:
  - indic_parler   (AI4Bharat Indic Parler-TTS, default)
  - custom_stack   (your own FastPitch -> HiFi-GAN checkpoints)

Usage:
  uv run code_switch_tts.py --engine indic_parler --text "Aapka KYC pending hai, ஒரு notification அனுப்புவோம்"
  uv run code_switch_tts.py --engine custom_stack --text "..." --lang ta

Install (Indic Parler-TTS path):
  uv pip install git+https://github.com/huggingface/parler-tts.git --system
  uv pip install torch torchaudio soundfile --system
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import tts_normalize_v3 as tts_normalize
from segmenter_v3 import segment_by_language, _split_long_run
from logging_config import get_logger
from stage_timing import TURN

log = get_logger(__name__)


SPEAKERS_JSON_PATH = Path(__file__).resolve().parent / "speakers.json"
FALLBACK_LANG = "en"
FALLBACK_GENDER = "female"

# Voice continuity modes for code-switched text (Task 2):
#   "unified"      – a short embedded fragment in a different language borrows
#                    its nearest substantial neighbour's voice, so inline
#                    English inside a Tamil sentence is spoken by the Tamil
#                    voice (no jarring mid-sentence voice switch). Distinct,
#                    substantial language blocks each keep their own voice, so
#                    a genuinely multi-language reply (Task 1) is unaffected.
#   "per-language" – every segment strictly uses its own language's voice
#                    (the pre-Task-2 behaviour).
VOICE_MODE_UNIFIED = "unified"
VOICE_MODE_PER_LANGUAGE = "per-language"
DEFAULT_CODE_SWITCH_VOICE_MODE = VOICE_MODE_UNIFIED
SHORT_SEGMENT_CHARS = 45

# Fixed RNG seed re-applied before every Parler decode so a given speaker
# description always samples the SAME voice — see IndicParlerEngine.__init__ for
# why this is required (do_sample=true + streaming per-sentence generation).
GENERATION_SEED = 42

_speakers_cache: dict | None = None


def _is_short_segment(text: str) -> bool:
    """A fragment short enough to fold into the surrounding voice (inline word,
    acronym, ID). Also treats explicit pacing-cue words as short."""
    return len(text) <= SHORT_SEGMENT_CHARS or any(
        word in text.lower() for word in ("point", "sub-clause")
    )


# Minimum characters for a segment to be synthesized as its own TTS call.
# Parler-TTS can emit near-silence for an isolated ultra-short fragment (a
# single grammatical particle like Tamil "ஆகும்"), which drops that word from
# the audio even though it's in the text. Fragments below this are merged into
# an adjacent segment's call so every word is spoken (Bug 1).
MIN_TTS_SEGMENT_CHARS = 12

# --- Issue 1: prevent end-of-audio runaway/babble --------------------------
# Parler's decoder defaults to max_length=2610 frames (~30s at 86 frames/s) with
# do_sample=True, so past EOS it can hallucinate babble to fill the budget. We
# scale max_new_tokens to each segment's length (measured real rate ≈ 7.5
# frames/char for Tamil; we allow ~1.6x headroom so speech is never cut) and
# cap it well under the default, which shrinks the window any runaway can fill.
TTS_TOKENS_PER_CHAR = 12
TTS_TOKENS_BASE = 80
TTS_TOKENS_FLOOR = 150
TTS_TOKENS_CAP = 1500
# Keep each TTS generation sentence-sized so no single decode runs long enough
# to degrade.
TTS_MAX_SEGMENT_CHARS = 180

# A segment that is dense with Latin (English document terms transliterated into
# native script — "photo, proof of business, address proof, ஒரு N O C, மற்றும்")
# degrades into babble well before the 180-char cap: measured, a ~67-char dense
# run comes out as gibberish while ~43-char runs of the same kind are clean.
# Such segments are split to this tighter cap so each decode stays in the clean
# zone. Pure-native runs keep the 180 cap. Density = share of alphabetic chars
# that are Latin (they become the hardest, least-in-distribution phonemes for an
# Indic voice).
TTS_MAX_TRANSLIT_CHARS = 42
TTS_TRANSLIT_DENSITY = 0.30


def _translit_density(text: str) -> float:
    """Fraction of a segment's alphabetic characters that are Latin (0..1)."""
    latin = sum(1 for c in text if ("A" <= c <= "Z") or ("a" <= c <= "z"))
    alpha = sum(1 for c in text if c.isalpha())
    return latin / alpha if alpha else 0.0


def _segment_char_cap(text: str) -> int:
    """Tighter split cap for transliteration-dense segments, else the default."""
    if _translit_density(text) >= TTS_TRANSLIT_DENSITY:
        return TTS_MAX_TRANSLIT_CHARS
    return TTS_MAX_SEGMENT_CHARS


def _token_budget(text: str) -> int:
    """Scale max_new_tokens to the segment's character length (Issue 1)."""
    return max(TTS_TOKENS_FLOOR, min(TTS_TOKENS_CAP, len(text) * TTS_TOKENS_PER_CHAR + TTS_TOKENS_BASE))


def _is_meaningful_segment(text: str) -> bool:
    """True if the segment has real speakable content (Issue 1).

    Drops empty, whitespace-only, or punctuation/symbol-only fragments so the
    model is never handed junk (a stray "." or "…") as an input — a common
    trigger for tail hallucination when it's the last segment.
    """
    return any(ch.isalnum() for ch in text)


def _norm_ws(text: str) -> str:
    """Whitespace-insensitive form for coverage comparisons."""
    return re.sub(r"\s+", "", text)


def merge_tiny_segments(
    segments: list[tuple[str, str, float]],
    min_chars: int = MIN_TTS_SEGMENT_CHARS,
) -> list[tuple[str, str, float]]:
    """Merge ultra-short fragments into an adjacent segment (Bug 1).

    `segments` are (text, lang, gap). A fragment shorter than `min_chars` is
    appended to the PREVIOUS segment's text (keeping the previous segment's
    language/voice and adopting the tiny fragment's trailing gap). A tiny FIRST
    fragment is instead prepended to the next segment. Text is never dropped —
    it is moved into a neighbouring TTS call so it is never synthesized in
    isolation. Returns segments whose concatenated text (ignoring added spaces)
    exactly equals the input's.
    """
    if not segments:
        return []
    out: list[list] = []
    for text, lang, gap in segments:
        if out and len(text.strip()) < min_chars:
            prev_text, prev_lang, _prev_gap = out[-1]
            out[-1] = [f"{prev_text} {text}".strip(), prev_lang, gap]
        else:
            out.append([text, lang, gap])
    # Tiny leading fragment: fold it into the following segment.
    if len(out) > 1 and len(out[0][0].strip()) < min_chars:
        t0, _l0, _g0 = out[0]
        t1, l1, g1 = out[1]
        out[1] = [f"{t0} {t1}".strip(), l1, g1]
        out = out[1:]
    return [tuple(s) for s in out]


def plan_segment_voices(
    segments: list[tuple[str, str]],
    mode: str = DEFAULT_CODE_SWITCH_VOICE_MODE,
    fallback_lang: str = FALLBACK_LANG,
) -> list[str]:
    """Decide which *language's voice* narrates each segment (pure logic).

    `segments` is a list of (text, detected_language). Returns a parallel list
    of language codes — the voice to use for each segment.

    - "per-language": voice language == segment language for every segment.
    - "unified": a *short* segment whose language differs from its neighbours
      borrows the language of its nearest *substantial* (non-short) neighbour
      (previous preferred, then next); if the whole utterance is short
      fragments, it falls back to the dominant language (most segments, then
      most characters). Substantial segments always keep their own language.

    Kept model-free so it is unit-testable without loading Indic Parler-TTS.
    """
    if not segments:
        return []
    if mode == VOICE_MODE_PER_LANGUAGE:
        return [lang for _text, lang in segments]

    shorts = [_is_short_segment(text) for text, _lang in segments]

    # Dominant language, preferring an INDIC language when the reply mixes Indic
    # + English: native-script text must never be voiced by the English speaker
    # (it comes out as gibberish), and a mixed reply is overwhelmingly the Indic
    # one. Only used when a short English fragment has no substantial neighbour.
    seg_counts: dict[str, int] = {}
    char_totals: dict[str, int] = {}
    for text, lang in segments:
        seg_counts[lang] = seg_counts.get(lang, 0) + 1
        char_totals[lang] = char_totals.get(lang, 0) + len(text)
    indic_counts = {l: c for l, c in seg_counts.items() if l != FALLBACK_LANG}
    if indic_counts:
        dominant_lang = max(indic_counts, key=lambda l: (indic_counts[l], char_totals[l]))
    elif seg_counts:
        dominant_lang = max(seg_counts, key=lambda l: (seg_counts[l], char_totals[l]))
    else:
        dominant_lang = fallback_lang

    n = len(segments)
    voices: list[str] = []
    for i, (_text, lang) in enumerate(segments):
        # An Indic segment (any length) ALWAYS keeps its own language — native
        # script spoken by the English voice is gibberish.
        if lang != FALLBACK_LANG:
            voices.append(lang)
            continue
        # An ENGLISH segment folds into the nearest substantial neighbour, else
        # the (Indic-preferring) dominant language — regardless of the English
        # segment's own length. Folding only SHORT English left a longer English
        # phrase ("No Objection Certificate for the business address") on the
        # English voice as raw Latin inside an otherwise-Hindi reply; now every
        # English run in an Indic-dominant reply is voiced by (and transliterated
        # into) that Indic voice, so zero Latin reaches TTS. A genuinely English
        # reply still stays English (its neighbours/dominant are English).
        borrowed = None
        for d in range(1, n):
            prev_i, next_i = i - d, i + d
            if prev_i >= 0 and not shorts[prev_i]:
                borrowed = segments[prev_i][1]
                break
            if next_i < n and not shorts[next_i]:
                borrowed = segments[next_i][1]
                break
        voices.append(borrowed if borrowed is not None else dominant_lang)
    return voices


def load_speakers_registry(path: Path | str = SPEAKERS_JSON_PATH) -> dict:
    """Load (and cache) the {lang: {gender: {name, description}}} speaker registry.

    This file is the single source of truth for speaker names/descriptions —
    no speaker names are hardcoded in this module.
    """
    global _speakers_cache
    if _speakers_cache is not None:
        return _speakers_cache
    with open(path, "r", encoding="utf-8") as f:
        _speakers_cache = json.load(f)
    return _speakers_cache


def load_speakers_registry(path: Path | str = SPEAKERS_JSON_PATH) -> dict:
    """Load (and cache) the {lang: {gender: {name, description}}} speaker registry.

    This file is the single source of truth for speaker names/descriptions —
    no speaker names are hardcoded in this module.
    """
    global _speakers_cache
    if _speakers_cache is not None:
        return _speakers_cache
    with open(path, "r", encoding="utf-8") as f:
        _speakers_cache = json.load(f)
    return _speakers_cache


# ------------------------------------------------------------------
# ENGINE 1 — Indic Parler-TTS (default backbone)
# ------------------------------------------------------------------

class IndicParlerEngine:
    """
    Wraps AI4Bharat's Indic Parler-TTS. The full preprocessing path splits
    mixed-script text into stable single-language calls before stitching audio.
    """

    @staticmethod
    def _auto_device(torch) -> str:
        """Pick the fastest available backend: CUDA > Apple MPS > CPU."""
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"

    def __init__(
        self,
        device: str | None = None,
        attn_implementation: str | None = None,
        dtype: str | None = None,
        speakers_path: str | Path | None = None,
    ):
        # Let unsupported MPS ops silently fall back to CPU instead of crashing.
        # Must be set before any MPS tensor work; safe no-op on non-Mac.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        self.speakers = load_speakers_registry(speakers_path or SPEAKERS_JSON_PATH)

        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer
        import torch

        self.torch = torch
        self.device = device or self._auto_device(torch)

        # Half precision helps on CUDA (matmul-bound) but NOT on Apple MPS, where
        # Parler's autoregressive decode is dominated by per-step kernel-launch +
        # CPU fallback overhead (benchmarked: fp16 15.4s vs fp32 14.6s on MPS). So
        # we keep float32 on MPS/CPU and use bfloat16 on CUDA. bfloat16 (not
        # float16) is required: Parler mixes Half activations with Float buffers
        # during generate(), which raises "expected scalar type Float but found
        # Half" under float16; bfloat16's float32 exponent range avoids this.
        if dtype:
            self.torch_dtype = getattr(torch, dtype)
        elif self.device == "cuda":
            self.torch_dtype = torch.bfloat16
        else:
            self.torch_dtype = torch.float32

        model_name = "ai4bharat/indic-parler-tts"

        # Attention backend. Indic Parler-TTS is a composite model (T5 text
        # encoder + DAC audio encoder + a separate causal decoder); only the
        # decoder is the autoregressive hot path that benefits from
        # flash-attention-2, and T5/DAC don't support it at all (raises
        # ValueError if requested uniformly). Request it as a per-component
        # dict so only the decoder gets flash-attention-2, matching how this
        # library's own from_pretrained/_autoset_attn_implementation resolves
        # dict-valued attn_implementation per sub-config.
        FLASH_ATTN_2_PER_COMPONENT = {
            "text_encoder": "eager", "audio_encoder": "eager", "decoder": "flash_attention_2",
        }
        if attn_implementation == "flash_attention_2":
            attn_candidates = [FLASH_ATTN_2_PER_COMPONENT]
        elif attn_implementation:
            attn_candidates = [attn_implementation]
        elif self.device == "cuda":
            attn_candidates = [FLASH_ATTN_2_PER_COMPONENT, "sdpa", None]
        else:
            attn_candidates = [None]

        self.model = None
        self.attn_used = None
        last_err = None
        for attn in attn_candidates:
            kw = {"torch_dtype": self.torch_dtype}
            if attn:
                kw["attn_implementation"] = attn
            try:
                print(f"Loading {model_name} on {self.device} "
                      f"(attn={attn or 'default'}, dtype={self.torch_dtype})...")
                self.model = ParlerTTSForConditionalGeneration.from_pretrained(
                    model_name, **kw
                ).to(self.device)
                self.attn_used = attn or "default"
                break
            except Exception as exc:  # this backend isn't supported here; try next
                last_err = exc
                print(f"  attn={attn} unavailable ({type(exc).__name__}); trying next…")
        if self.model is None:
            raise last_err
        self.model.eval()  # inference only: disables dropout
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.description_tokenizer = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)

        # Voice consistency: indic-parler-tts ships generation_config with
        # do_sample=true, so every generate() call SAMPLES a fresh voice
        # realization from the speaker description. model.eval() only disables
        # dropout — it does NOT make sampling deterministic. Without a fixed
        # seed, the same speaker (e.g. the Tamil female voice) drifts audibly
        # between independent calls: in the streaming assistant each sentence is
        # its own synthesize() -> its own generate(), so a pure-Tamil reply
        # would flip timbre sentence-to-sentence ("the speaker keeps changing").
        # Re-seeding to the SAME value before every decode pins each speaker
        # description to one stable voice, while different descriptions still
        # sound different. Override per instance only if deliberate variation is
        # wanted.
        self.generation_seed = GENERATION_SEED

    def _speaker_by_name(self) -> dict:
        """Lazily build a {speaker_name: entry} index from speakers.json.

        speakers.json stays the single source of truth — this is just a
        reverse lookup so a chosen named speaker (VOICE mode) can be resolved
        to its {name, description} entry regardless of language.
        """
        if getattr(self, "_name_index", None) is None:
            index: dict[str, dict] = {}
            for _lang, genders in self.speakers.items():
                for _gender, entry in genders.items():
                    # Skip metadata keys (e.g. "_note") and any non-speaker value.
                    if not isinstance(entry, dict) or "name" not in entry:
                        continue
                    index.setdefault(entry["name"], entry)
            self._name_index = index
        return self._name_index

    def resolve_speaker(self, lang: str, gender: str, speaker_name: str | None = None) -> dict:
        """Look up a {name, description} speaker entry from speakers.json.

        VOICE mode (`speaker_name` set): return that specific named speaker,
        used regardless of language. Falls back to gender/language resolution
        if the name isn't found.

        GENDER mode (default): look up by (language, gender), falling back to
        the English female speaker if the language has no speaker for that
        gender. speakers.json is the single source of truth — no speaker names
        are hardcoded here.
        """
        if speaker_name:
            entry = self._speaker_by_name().get(speaker_name)
            if entry is not None:
                return entry
            log.warning(
                "Named speaker %r not found in speakers.json; falling back to "
                "gender/language resolution.", speaker_name,
            )

        entry = self.speakers.get(lang, {}).get(gender)
        if entry is not None:
            return entry

        # Requested gender doesn't exist for this language (e.g. no male Tamil
        # speaker). NEVER fabricate a voice — fall back to the SAME language's
        # available gender first (e.g. Tamil male -> Tamil female), and only jump
        # to the English fallback if the language has no named speaker at all.
        same_lang = {
            g: e for g, e in self.speakers.get(lang, {}).items()
            if isinstance(e, dict) and "name" in e
        }
        if same_lang:
            g, entry = next(iter(same_lang.items()))
            log.info("No %s voice for %s; using its %s voice (%s) — no fabrication.",
                     gender, lang, g, entry.get("name"))
            return entry

        fallback = self.speakers.get(FALLBACK_LANG, {}).get(FALLBACK_GENDER)
        if fallback is None:
            raise KeyError(
                f"No speaker for lang={lang!r} gender={gender!r}, and no "
                f"fallback ({FALLBACK_LANG}/{FALLBACK_GENDER}) in speakers.json"
            )
        log.warning("No speaker for lang=%s at all; falling back to %s/%s",
                    lang, FALLBACK_LANG, FALLBACK_GENDER)
        return fallback

    def available_genders(self, lang: str) -> list[str]:
        """Genders that actually have a named speaker for `lang` (for the UI to
        surface when a requested gender isn't available)."""
        return [g for g, e in self.speakers.get(lang, {}).items()
                if isinstance(e, dict) and "name" in e]

    @staticmethod
    def short_segment_description(base_description: str) -> str:
        """Pacing safeguard for isolated numbers, IDs, acronyms and tiny runs."""
        return (
            f"{base_description} The speaker enunciates this short phrase slowly "
            "and clearly, with steady pacing."
        )

    def _generate_array(self, segment: str, description: str, max_new_tokens: int | None = None):
        # inference_mode() drops autograd tracking: lower latency and ~half the
        # activation memory for this autoregressive decode on CUDA.
        if max_new_tokens is None:
            max_new_tokens = _token_budget(segment)
        # Pin the sampling RNG to a fixed seed before every decode so the same
        # speaker description yields a consistent voice across all segments and
        # (crucially) across the separate per-sentence generate() calls the
        # streaming assistant makes — otherwise do_sample=true lets the voice
        # drift sentence-to-sentence. manual_seed seeds CUDA too when available.
        self.torch.manual_seed(self.generation_seed)
        with self.torch.inference_mode():
            desc_inputs = self.description_tokenizer(description, return_tensors="pt").to(self.device)
            prompt_inputs = self.tokenizer(segment, return_tensors="pt").to(self.device)
            # max_new_tokens (not the model's large default max_length) bounds the
            # decode to just above the expected content length, so a runaway
            # can't fill 30s of babble past EOS (Issue 1).
            generation = self.model.generate(
                input_ids=desc_inputs.input_ids,
                attention_mask=desc_inputs.attention_mask,
                prompt_input_ids=prompt_inputs.input_ids,
                prompt_attention_mask=prompt_inputs.attention_mask,
                max_new_tokens=max_new_tokens,
            )
        # Cast to float32 in torch BEFORE .numpy(): NumPy has no bfloat16 dtype,
        # so converting a bf16/fp16 generation tensor directly raises
        # "Got unsupported ScalarType BFloat16".
        # squeeze(0) only drops the batch dim: unconditional squeeze() can also
        # collapse the audio/time dimension to a 0-d scalar for very short
        # generations (e.g. "Hello."), which crashes downstream len(audio) calls.
        return generation.to(self.torch.float32).cpu().numpy().squeeze(0)

    @staticmethod
    def _trim_trailing(audio, sampling_rate: int, tail_margin_ms: int = 120,
                       win_ms: int = 20, rms_threshold: float = 0.02):
        """Trim trailing low-energy tail after the last speech (Issue 1).

        Scans backward in short windows and cuts everything after the last
        window whose RMS exceeds `rms_threshold`, keeping a small `tail_margin`
        for natural decay. This removes trailing silence and the low-energy
        babble/noise Parler tends to append at the very end of a clip, without
        touching the actual speech.
        """
        import numpy as np

        if audio.size == 0:
            return audio
        win = max(1, int(sampling_rate * win_ms / 1000))
        last_voiced_end = 0
        for start in range(0, len(audio) - win + 1, win):
            w = audio[start:start + win]
            if float(np.sqrt(np.mean(np.square(w)))) >= rms_threshold:
                last_voiced_end = start + win
        if last_voiced_end == 0:
            return audio  # nothing crossed the threshold; leave as-is
        keep = min(len(audio), last_voiced_end + int(sampling_rate * tail_margin_ms / 1000))
        return audio[:keep]

    @staticmethod
    def _edge_fade(audio, sampling_rate: int, fade_ms: int = 5):
        import numpy as np

        fade_len = min(len(audio) // 3, int(sampling_rate * fade_ms / 1000))
        if fade_len <= 1:
            return audio
        faded = audio.copy()
        ramp = np.linspace(0.0, 1.0, fade_len, dtype=faded.dtype)
        faded[:fade_len] *= ramp
        faded[-fade_len:] *= ramp[::-1]
        return faded

    @staticmethod
    def _join_segments(seg_audio, seg_gap, sampling_rate: int, crossfade_ms: int = 0):
        """Concatenate segments, with an optional equal-power crossfade.

        A5 (Round 3): at code-switch boundaries where no silence gap is
        requested (gap == 0) and `crossfade_ms` > 0, the tail of the previous
        segment is overlap-added with the head of the next so the voice
        doesn't restart cold ("stumble") at the language switch. Boundaries
        that still ask for a silence gap (sentence/turn ends) keep the gap.
        """
        import numpy as np

        if not seg_audio:
            return np.zeros(0, dtype=np.float32)
        fade = int(sampling_rate * crossfade_ms / 1000)
        out = seg_audio[0]
        for seg, gap in zip(seg_audio[1:], seg_gap[:-1]):
            if gap > 0:
                out = np.concatenate([out, np.zeros(int(gap * sampling_rate), dtype=np.float32), seg])
            elif crossfade_ms > 0 and fade > 1 and len(out) > fade and len(seg) > fade:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                blended = out[-fade:] * (1.0 - ramp) + seg[:fade] * ramp
                out = np.concatenate([out[:-fade], blended, seg[fade:]])
            else:
                out = np.concatenate([out, seg])
        return out

    def _synthesis_plan(
        self,
        text: str,
        max_chars: int,
        sentence_gap: float,
        turn_gap: float,
        segment_gap: float,
        hard_segment: bool,
    ) -> list[tuple[str, str, float]]:
        turns = tts_normalize.split_turns(
            text, max_chars=max_chars, sentence_gap=sentence_gap, turn_gap=turn_gap
        ) or [(text, 0.0)]
        if not hard_segment:
            return [(segment, tts_normalize.detect_lang(segment), gap) for segment, gap in turns]

        planned: list[tuple[str, str, float]] = []
        for turn_text, final_gap in turns:
            lang_segments = segment_by_language(turn_text, max_chars=max_chars)
            if not lang_segments:
                continue
            for i, segment in enumerate(lang_segments):
                gap = final_gap if i == len(lang_segments) - 1 else segment_gap
                planned.append((segment.text, segment.lang, gap))
        return planned

    def synthesize(
        self,
        text: str,
        out_path: str,
        gender: str = "female",
        speaker_name: str | None = None,
        description: str | None = None,
        code_switch_voice_mode: str = DEFAULT_CODE_SWITCH_VOICE_MODE,
        sentence_gap: float = 0.18,
        turn_gap: float = 0.55,
        segment_gap: float = 0.22,
        max_chars: int = 240,
        hard_segment: bool = True,
        crossfade_ms: int = 0,
        normalize: bool = True,
    ):
        """
        text: the transcript to speak (already preprocessed/normalized).
        gender: "male" or "female" — used in GENDER mode. The matching named
            speaker for each segment's voice-language is resolved from
            speakers.json.
        speaker_name: a specific named speaker (VOICE mode). When set, that one
            named voice narrates the whole utterance regardless of language,
            overriding gender-based per-language resolution.
        description: explicit voice/style description override. When set, it's
            used for every segment, overriding both gender and speaker_name.
        code_switch_voice_mode: "unified" (default) folds short inline
            fragments into the surrounding language's voice; "per-language"
            uses each segment's own language voice. See `plan_segment_voices`.
        hard_segment: synthesize each language/script run as a separate TTS call.
        segment_gap: short silence (seconds) between mid-sentence language runs.
        crossfade_ms: when > 0, code-switch boundaries with a zero gap are
            overlap-added by this many ms instead of hard-cut (A5). Pair with
            `--segment-gap 0` to smooth intra-sentence language switches.
        """
        import soundfile as sf

        sampling_rate = self.model.config.sampling_rate
        segments = self._synthesis_plan(
            text=text,
            max_chars=max_chars,
            sentence_gap=sentence_gap,
            turn_gap=turn_gap,
            segment_gap=segment_gap,
            hard_segment=hard_segment,
        )

        # Bug 1 — merge ultra-short fragments into an adjacent call so no word
        # is synthesized in isolation (Parler emits near-silence for a lone
        # 1-particle fragment, dropping it from the audio). Text is moved, never
        # dropped.
        segments = merge_tiny_segments(segments)

        # Issue 1 — drop empty / whitespace / punctuation-only segments so the
        # model is never handed junk (a stray "." or "…") as an input, a common
        # trigger for tail hallucination.
        segments = [(s, l, g) for s, l, g in segments if _is_meaningful_segment(s)]

        # Issue 1 — keep each TTS generation sentence-sized so no single decode
        # runs long enough to degrade into babble.
        split: list[tuple[str, str, float]] = []
        for seg_text, seg_lang, seg_gap in segments:
            pieces = _split_long_run(seg_text, max_chars=_segment_char_cap(seg_text))
            for j, piece in enumerate(pieces):
                # only the last piece keeps the segment's trailing gap
                split.append((piece, seg_lang, seg_gap if j == len(pieces) - 1 else 0.0))
        segments = split

        # Re-detect each planned segment's language from its ACTUAL text. After
        # merging/splitting, a segment can hold mixed scripts (e.g. a tiny Tamil
        # word folded into an English-tagged run -> "உங்க GST registration").
        # detect_lang lets any native script win (confidence 1.0), so such a
        # segment is correctly voiced in its Indic language and its embedded
        # Latin is transliterated by normalize_for_voice — instead of an Indic
        # word being handed to the English voice (a gibberish trigger). Pure-
        # Latin segments stay "en".
        segments = [
            (seg_text, tts_normalize.detect_lang(seg_text, default=seg_lang), gap)
            for seg_text, seg_lang, gap in segments
        ]

        # Coverage assertion (Bug 1): the ordered concatenation of all segment
        # texts MUST reconstruct every SPEAKABLE character (letters/digits, in
        # any script) of the input. Punctuation/whitespace are ignored (they are
        # not spoken and punctuation-only fragments are intentionally dropped
        # above). If any speakable character is missing, fail loudly rather than
        # silently drop words from the audio.
        speakable = lambda s: "".join(c for c in s if c.isalnum())
        planned_chars = speakable("".join(seg for seg, _l, _g in segments))
        expected_chars = speakable(text)
        if planned_chars != expected_chars:
            missing = "".join(c for c in expected_chars if c not in planned_chars)
            log.error(
                "TTS coverage check FAILED: segments dropped characters. "
                "expected=%r planned=%r missing=%r",
                expected_chars, planned_chars, missing,
            )
            raise AssertionError(
                "TTS segment coverage lost characters from the input text "
                f"(missing: {missing!r}). Refusing to synthesize incomplete audio."
            )

        # Decide which language's voice narrates each segment (Task 2). In
        # "unified" mode a short inline fragment borrows its neighbour's voice
        # so it doesn't switch speakers mid-sentence; substantial blocks keep
        # their own voice so a genuine multi-language reply (Task 1) is intact.
        voice_langs = plan_segment_voices(
            [(seg_text, seg_lang) for seg_text, seg_lang, _gap in segments],
            mode=code_switch_voice_mode,
        )

        seg_audio: list = []
        seg_gap: list = []
        for i, (segment, lang, gap) in enumerate(segments):
            is_short = _is_short_segment(segment)
            speaker_lang = voice_langs[i]
            # Voice selection precedence: explicit description > named speaker
            # (voice mode) > gender+language lookup (gender mode).
            if description:
                base_description = description
                voice_name = "(custom description)"
            elif speaker_name:
                entry = self.resolve_speaker(speaker_lang, gender, speaker_name=speaker_name)
                base_description = entry["description"]
                voice_name = entry["name"]
            else:
                entry = self.resolve_speaker(speaker_lang, gender)
                base_description = entry["description"]
                voice_name = entry["name"]
            desc = base_description
            if is_short:
                desc = self.short_segment_description(base_description)
            # Language-keyed normalization safety net, keyed on the VOICE
            # language this segment will actually be spoken in: curated acronym
            # pronunciation (native script) + Latin->native transliteration for
            # an Indic voice, or English letter-name spelling for the English
            # voice. This is what stops "PAN" -> "paan" and stray English tokens
            # coming out as gibberish when voiced by an Indic speaker.
            # normalize=False: pinned, hand-tuned text (e.g. fillers) is spoken
            # verbatim — never run through the lexicon/IndicXlit transliteration.
            with TURN.track("tts_norm"):  # lexicon + Latin->native xlit (Bridge B)
                spoken = tts_normalize.normalize_for_voice(segment, speaker_lang) if normalize else segment
            if not _is_meaningful_segment(spoken):
                # Normalization emptied the segment (was pure symbols) — skip so
                # the model is never handed junk as its last input (Issue 1).
                log.info("segment %d/%d skipped (no speakable content after "
                         "normalization): %r", i + 1, len(segments), segment[:60])
                continue
            # Issue 1: scale the decode budget to the SPOKEN text's length, then
            # trim any trailing low-energy babble the model appends at the end.
            budget = _token_budget(spoken)
            with TURN.track("tts_gen"):  # Parler autoregressive decode (the hot path)
                raw = self._generate_array(spoken, desc, max_new_tokens=budget)
            trimmed = self._trim_trailing(raw, sampling_rate)
            audio = self._edge_fade(trimmed, sampling_rate)
            seg_audio.append(audio)
            seg_gap.append(gap if i != len(segments) - 1 else 0.0)
            # Per-segment debug log: detected language, routed voice-language,
            # resolved speaker name (Task 1), token budget + trim (Issue 1), and
            # the raw->spoken normalization so residual-token issues are visible.
            log.info(
                "segment %d/%d: text_lang=%s -> voice_lang=%s speaker=%s "
                "(%d chars, budget=%d tok, %.2fs->%.2fs after trim, gap %.2fs): "
                "%r -> %r",
                i + 1, len(segments), lang, speaker_lang, voice_name,
                len(spoken), budget, len(raw) / sampling_rate,
                len(trimmed) / sampling_rate, gap, segment[:70], spoken[:70],
            )

        full_audio = self._join_segments(seg_audio, seg_gap, sampling_rate, crossfade_ms)
        sf.write(out_path, full_audio, sampling_rate)
        return out_path


# ------------------------------------------------------------------
# ENGINE 2 — Your custom FastPitch -> HiFi-GAN stack
# ------------------------------------------------------------------

class CustomStackEngine:
    """
    Placeholder wrapper for your existing FastPitch (text -> mel)
    -> HiFi-GAN (mel -> audio) pipeline. Fill in with your actual
    checkpoint loading / inference calls.
    """

    def __init__(self, checkpoint_dir: str, device: str | None = None):
        import torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_dir = checkpoint_dir
        print(f"[custom_stack] checkpoint dir set to {checkpoint_dir} (loading not yet wired up)")

    def synthesize(self, text: str, out_path: str, lang: str):
        if lang is None:
            raise ValueError(
                "custom_stack requires --lang (per-language checkpoints, "
                "no auto-detection like Indic Parler-TTS)"
            )
        raise NotImplementedError(
            "Wire up your FastPitch/HiFi-GAN inference calls here. "
            f"Would synthesize lang={lang}, text='{text}' -> {out_path}"
        )


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Code-switched Indian language TTS")
    parser.add_argument(
        "--engine",
        choices=["indic_parler", "custom_stack"],
        default="indic_parler",
        help="Synthesis backend to use (default: indic_parler)",
    )
    parser.add_argument("--text", required=True, help="Text to synthesize (can be code-switched)")
    parser.add_argument("--out", default="output.wav", help="Output wav path")
    parser.add_argument(
        "--lang",
        default=None,
        help="Required only for --engine custom_stack (e.g. ta, hi, te, ml). "
             "Ignored for indic_parler, which auto-detects from text.",
    )
    parser.add_argument(
        "--description",
        default=None,
        help="Full voice style description, indic_parler only. Overrides "
             "--gender-based speaker resolution (e.g. \"Divya's voice is calm, "
             "Indian accent, very clear audio\").",
    )
    parser.add_argument(
        "--gender",
        choices=["male", "female"],
        default="female",
        help="Voice gender, indic_parler only. The matching named speaker for "
             "each segment's language is resolved from speakers.json (falls "
             "back to the English female speaker if a language/gender combo "
             "isn't in the registry).",
    )
    parser.add_argument(
        "--speaker-name",
        default=None,
        help="Voice mode, indic_parler only: a specific named speaker from "
             "speakers.json used for the whole utterance regardless of "
             "language (overrides --gender).",
    )
    parser.add_argument(
        "--code-switch-voice-mode",
        choices=["unified", "per-language"],
        default="unified",
        help="unified (default): inline foreign fragments borrow the "
             "surrounding language's voice; per-language: each run uses its "
             "own language's voice.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="./checkpoints",
        help="Path to your FastPitch/HiFi-GAN checkpoints, custom_stack only",
    )
    parser.add_argument(
        "--no-expand-acronyms",
        dest="expand_acronyms",
        action="store_false",
        help="Disable spelling out uppercase acronyms (e.g. keep 'KYC' as-is)",
    )
    parser.add_argument(
        "--no-normalize-numbers",
        dest="normalize_numbers",
        action="store_false",
        help="Disable number/currency/date/ID/phone normalization to words",
    )
    parser.add_argument(
        "--letter-sep",
        default=tts_normalize.LETTER_SEP,
        help="Separator between spelled-out fallback acronym letters. Default is a space.",
    )
    parser.add_argument(
        "--normalization-lang",
        choices=["auto", "en", "hi", "ta", "ml", "te", "kn"],
        default="auto",
        help="Force number/entity language when script detection is insufficient. "
             "Default auto uses the surrounding hard segment's script.",
    )
    parser.set_defaults(expand_acronyms=True, normalize_numbers=True)
    parser.add_argument(
        "--sentence-gap", type=float, default=0.18,
        help="Silence (s) between ordinary sentences, indic_parler only.",
    )
    parser.add_argument(
        "--turn-gap", type=float, default=0.55,
        help="Silence (s) after a turn-ending sentence (?/!), indic_parler only.",
    )
    parser.add_argument(
        "--segment-gap", type=float, default=0.22,
        help="Silence (s) between hard language/script segments, indic_parler only.",
    )
    parser.add_argument(
        "--max-chars", type=int, default=240,
        help="Max characters per synthesis chunk (avoids muffled long audio).",
    )
    parser.add_argument(
        "--no-hard-segment",
        dest="hard_segment",
        action="store_false",
        help="Disable separate TTS calls at language/script boundaries.",
    )
    parser.add_argument(
        "--crossfade-ms", type=int, default=0,
        help="Crossfade (ms) at zero-gap code-switch boundaries instead of a "
             "hard cut, indic_parler only (A5). Pair with --segment-gap 0 to "
             "smooth intra-sentence language switches (try 50-150).",
    )
    parser.add_argument(
        "--attn-implementation", default=None, choices=["eager", "flash_attention_2"],
        help="Attention backend, indic_parler only (default: library default).",
    )
    parser.set_defaults(hard_segment=True)
    args = parser.parse_args()

    default_lang = "en" if args.normalization_lang == "auto" else args.normalization_lang
    # For the indic_parler engine, acronym/loanword spelling is done per segment
    # at synthesis time (keyed on each segment's voice language), so we do NOT
    # pre-expand here. custom_stack has no such stage, so honor the CLI flag.
    pre_expand = args.expand_acronyms and args.engine != "indic_parler"
    text = tts_normalize.preprocess(
        args.text,
        expand_acronyms_flag=pre_expand,
        normalize_numbers=args.normalize_numbers,
        letter_sep=args.letter_sep,
        default_lang=default_lang,
        segment_before_numbers=args.normalization_lang == "auto",
    )
    if text != args.text:
        print(f"Normalized text:\n  {text}\n")

    start = time.time()

    if args.engine == "indic_parler":
        engine = IndicParlerEngine(attn_implementation=args.attn_implementation)
        out_path = engine.synthesize(
            text,
            args.out,
            description=args.description,
            gender=args.gender,
            speaker_name=args.speaker_name,
            code_switch_voice_mode=args.code_switch_voice_mode,
            sentence_gap=args.sentence_gap,
            turn_gap=args.turn_gap,
            segment_gap=args.segment_gap,
            max_chars=args.max_chars,
            hard_segment=args.hard_segment,
            crossfade_ms=args.crossfade_ms,
        )
    else:
        engine = CustomStackEngine(checkpoint_dir=args.checkpoint_dir)
        out_path = engine.synthesize(text, args.out, lang=args.lang)

    elapsed = time.time() - start
    print(f"Engine: {args.engine}")
    print(f"Output: {out_path}")
    print(f"Time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
