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
import time
from pathlib import Path

import tts_normalize_v3 as tts_normalize
from segmenter_v3 import segment_by_language
from logging_config import get_logger

log = get_logger(__name__)


SPEAKERS_JSON_PATH = Path(__file__).resolve().parent / "speakers.json"
FALLBACK_LANG = "en"
FALLBACK_GENDER = "female"

_speakers_cache: dict | None = None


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
        self.model.eval()  # inference only: disables dropout so synthesis is deterministic
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.description_tokenizer = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)

    def resolve_speaker(self, lang: str, gender: str) -> dict:
        """Look up (name, description) for a language + gender from speakers.json.

        Falls back to the English female speaker if the language isn't in the
        registry or doesn't have that gender. speakers.json is the single
        source of truth — no speaker names are hardcoded here.
        """
        entry = self.speakers.get(lang, {}).get(gender)
        if entry is None:
            fallback = self.speakers.get(FALLBACK_LANG, {}).get(FALLBACK_GENDER)
            if fallback is None:
                raise KeyError(
                    f"No speaker for lang={lang!r} gender={gender!r}, and no "
                    f"fallback ({FALLBACK_LANG}/{FALLBACK_GENDER}) in speakers.json"
                )
            log.warning(
                "No speaker for lang=%s gender=%s; falling back to %s/%s",
                lang, gender, FALLBACK_LANG, FALLBACK_GENDER,
            )
            return fallback
        return entry

    @staticmethod
    def short_segment_description(base_description: str) -> str:
        """Pacing safeguard for isolated numbers, IDs, acronyms and tiny runs."""
        return (
            f"{base_description} The speaker enunciates this short phrase slowly "
            "and clearly, with steady pacing."
        )

    def _generate_array(self, segment: str, description: str):
        # inference_mode() drops autograd tracking: lower latency and ~half the
        # activation memory for this autoregressive decode on CUDA.
        with self.torch.inference_mode():
            desc_inputs = self.description_tokenizer(description, return_tensors="pt").to(self.device)
            prompt_inputs = self.tokenizer(segment, return_tensors="pt").to(self.device)
            generation = self.model.generate(
                input_ids=desc_inputs.input_ids,
                attention_mask=desc_inputs.attention_mask,
                prompt_input_ids=prompt_inputs.input_ids,
                prompt_attention_mask=prompt_inputs.attention_mask,
            )
        # Cast to float32 in torch BEFORE .numpy(): NumPy has no bfloat16 dtype,
        # so converting a bf16/fp16 generation tensor directly raises
        # "Got unsupported ScalarType BFloat16".
        # squeeze(0) only drops the batch dim: unconditional squeeze() can also
        # collapse the audio/time dimension to a 0-d scalar for very short
        # generations (e.g. "Hello."), which crashes downstream len(audio) calls.
        return generation.to(self.torch.float32).cpu().numpy().squeeze(0)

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
        description: str | None = None,
        sentence_gap: float = 0.18,
        turn_gap: float = 0.55,
        segment_gap: float = 0.22,
        max_chars: int = 240,
        hard_segment: bool = True,
        crossfade_ms: int = 0,
    ):
        """
        text: the transcript to speak (already preprocessed/normalized).
        gender: "male" or "female" — resolved per-segment against speakers.json
            using that segment's detected language, so a code-switched sentence
            gets the right-language speaker for each run while keeping a
            consistent gender throughout.
        description: explicit voice/style description override. When set, it's
            used for every segment instead of the gender/language lookup
            (matches the previous single-description behavior).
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

        # Voice continuity: a short embedded segment in a different language
        # (e.g. an English acronym like "GST" inside an otherwise-Tamil
        # sentence) keeps the surrounding sentence's DOMINANT-language speaker
        # instead of switching to a different named voice for just that one
        # word — resolving every segment independently made the voice
        # flip-flop between speakers on every short code-switch interjection,
        # which sounds broken rather than natural code-switching. Only short
        # segments borrow the dominant voice; a genuinely long run in another
        # language still gets its own correctly-matched speaker. The model
        # still reads each segment's actual text/script — this only changes
        # which named voice/accent narrates it.
        # Segment COUNT is the primary signal, not character count: acronym
        # expansion ("GST" -> "jee ess tee") can make a short embedded English
        # term outweigh the surrounding native-language words by raw length,
        # which would otherwise misidentify a mostly-Hindi/Tamil sentence as
        # dominant-English just because one acronym expanded to more letters.
        # Character count is only the tiebreaker when segment counts are equal.
        lang_seg_counts: dict[str, int] = {}
        lang_char_totals: dict[str, int] = {}
        for segment, lang, _gap in segments:
            lang_seg_counts[lang] = lang_seg_counts.get(lang, 0) + 1
            lang_char_totals[lang] = lang_char_totals.get(lang, 0) + len(segment)
        dominant_lang = (
            max(lang_seg_counts, key=lambda l: (lang_seg_counts[l], lang_char_totals[l]))
            if lang_seg_counts else FALLBACK_LANG
        )

        seg_audio: list = []
        seg_gap: list = []
        for i, (segment, lang, gap) in enumerate(segments):
            is_short = len(segment) <= 45 or any(word in segment.lower() for word in ("point", "sub-clause"))
            speaker_lang = dominant_lang if (is_short and lang != dominant_lang) else lang
            if description:
                base_description = description
            else:
                base_description = self.resolve_speaker(speaker_lang, gender)["description"]
            desc = base_description
            if is_short:
                desc = self.short_segment_description(base_description)
            audio = self._edge_fade(self._generate_array(segment, desc), sampling_rate)
            seg_audio.append(audio)
            seg_gap.append(gap if i != len(segments) - 1 else 0.0)
            print(
                f"  segment {i + 1}/{len(segments)} "
                f"(lang={lang}, voice={speaker_lang}, {len(segment)} chars, gap {gap:.2f}s): {segment[:90]}"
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
    text = tts_normalize.preprocess(
        args.text,
        expand_acronyms_flag=args.expand_acronyms,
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
