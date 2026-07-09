"""
IndicXlit-based text normalization layer for the ASR -> LLM -> TTS pipeline.

This wraps AI4Bharat's `ai4bharat.transliteration.XlitEngine` (IndicXlit) and
exposes it as a small, dependency-light preprocessing utility with two pipeline
"bridge" entry points:

  * Bridge A (post-ASR / pre-LLM) — `normalize_for_llm`:
        colloquial romanized input (Tanglish / Hinglish, e.g.
        "enna document venum") is converted to clean native script before it
        reaches the LLM.

  * Bridge B (post-LLM / pre-TTS) — `normalize_for_tts`:
        mixed-script LLM output (English words embedded inside an Indic
        sentence, e.g. "இந்த registration முடிஞ்சது") is flattened into a
        single, uniform native script so the TTS front-end never has to switch
        scripts mid-utterance (which is what causes audio stuttering).

Design notes
------------
* The heavy `XlitEngine` (downloads ~model weights on first use) is loaded
  lazily and only once (module-level singleton). If the engine can't be
  loaded (offline / missing weights), the utility degrades gracefully by
  returning the text unchanged — the pipeline keeps working.
* Only Latin-script runs are transliterated; text already in a native Indic
  script, digits and punctuation are preserved verbatim.
* By default, ALL-CAPS acronyms (GST, PAN, DSC, ...) are preserved as-is so the
  downstream per-voice pronunciation lexicon in `tts_normalize_v3` still
  resolves them to their curated native spelling. Set `preserve_acronyms=False`
  to transliterate them too.
* The target language is either passed in explicitly or detected from the
  text's dominant script (reusing `segmenter_v3.detect_lang_scored`), falling
  back to a configurable default.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

from logging_config import get_logger
from segmenter_v3 import detect_lang_scored

log = get_logger(__name__)


# Languages IndicXlit is loaded for here (the pipeline's Dravidian/Indic set).
DEFAULT_LANGS: tuple[str, ...] = ("ta", "hi", "te", "kn", "ml")

# Maximal runs of Latin words (letters, optionally joined by ' - between them).
_LATIN_RUN = re.compile(r"[A-Za-z]+(?:['\u2019][A-Za-z]+)*")


class IndicTransliterator:
    """Lazy IndicXlit wrapper that flattens code-mixed text to native script."""

    def __init__(
        self,
        langs: Iterable[str] = DEFAULT_LANGS,
        beam_width: int = 4,
        rescore: bool = True,
        default_lang: str = "ta",
        preserve_acronyms: bool = True,
        enabled: bool = True,
    ) -> None:
        self.langs = tuple(langs)
        self.beam_width = beam_width
        self.rescore = rescore
        self.default_lang = default_lang
        self.preserve_acronyms = preserve_acronyms
        self.enabled = enabled

        self._engine = None          # lazily constructed XlitEngine
        self._engine_failed = False  # don't retry a load that already failed
        self._word_cache: dict[tuple[str, str], str] = {}

    # ------------------------------------------------------------------ engine
    def _get_engine(self):
        """Construct the XlitEngine once; return None if it can't be loaded."""
        if self._engine is not None or self._engine_failed:
            return self._engine
        try:
            import argparse
            import torch.serialization
            from ai4bharat.transliteration import XlitEngine

            # PyTorch >=2.6 defaults torch.load(...) to weights_only=True, which
            # refuses to unpickle the non-tensor Python objects fairseq's
            # checkpoint format embeds (e.g. the training argparse.Namespace).
            # fairseq-fixed's checkpoint_utils still calls torch.load() with no
            # weights_only argument, so we narrowly allowlist just the classes
            # the checkpoint actually needs — not a global weights_only=False,
            # which would accept arbitrary pickled code from the checkpoint.
            torch.serialization.add_safe_globals([argparse.Namespace])

            log.info(
                "Loading IndicXlit XlitEngine for %s (beam_width=%d, rescore=%s)...",
                ",".join(self.langs), self.beam_width, self.rescore,
            )
            self._engine = XlitEngine(
                list(self.langs), beam_width=self.beam_width, rescore=self.rescore
            )
        except Exception as exc:  # offline / missing weights / import failure
            self._engine_failed = True
            log.warning(
                "IndicXlit unavailable (%s); transliteration is a no-op this run.",
                exc,
            )
        return self._engine

    # ------------------------------------------------------------ target lang
    def resolve_target_lang(self, text: str, target_lang: Optional[str]) -> Optional[str]:
        """Pick the native target language for `text`.

        Explicit `target_lang` wins (if supported); otherwise the dominant
        script/romanized language is detected, falling back to `default_lang`.
        Returns None when no supported target can be determined (=> no-op).
        """
        if target_lang and target_lang in self.langs:
            return target_lang
        detected, _score = detect_lang_scored(text, default="en")
        if detected in self.langs:
            return detected
        if self.default_lang in self.langs:
            return self.default_lang
        return None

    # --------------------------------------------------------------- transliterate
    def _translit_run(self, run: str, lang_code: str) -> str:
        engine = self._get_engine()
        if engine is None:
            return run
        cache_key = (lang_code, run)
        cached = self._word_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            out = engine.translit_sentence(run, lang_code=lang_code)
            # translit_sentence returns a str for a single lang_code; guard anyway.
            if isinstance(out, dict):
                out = out.get(lang_code, run)
            result = out or run
        except Exception as exc:
            log.warning("IndicXlit failed on %r (%s): %s", run, lang_code, exc)
            result = run
        self._word_cache[cache_key] = result
        return result

    def flatten_to_native(self, text: str, lang_code: str) -> str:
        """Transliterate every Latin run in `text` into `lang_code`'s script.

        Native-script text, digits and punctuation are left untouched. ALL-CAPS
        acronyms are preserved when `preserve_acronyms` is set.
        """
        if not text or lang_code not in self.langs:
            return text

        def _sub(match: re.Match) -> str:
            token = match.group(0)
            if self.preserve_acronyms and len(token) >= 2 and token.isupper():
                return token  # let the downstream pronunciation lexicon handle it
            return self._translit_run(token, lang_code)

        return _LATIN_RUN.sub(_sub, text)

    # ----------------------------------------------------------------- bridges
    def normalize(self, text: str, target_lang: Optional[str] = None) -> str:
        """Core entry: flatten code-mixed `text` to a single native script."""
        if not self.enabled or not text or not text.strip():
            return text
        # Nothing to do if there's no Latin at all.
        if not _LATIN_RUN.search(text):
            return text
        lang_code = self.resolve_target_lang(text, target_lang)
        if not lang_code:
            return text
        return self.flatten_to_native(text, lang_code)

    def normalize_for_llm(self, text: str, target_lang: Optional[str] = None) -> str:
        """Bridge A: clean romanized ASR output into native script pre-LLM."""
        normalized = self.normalize(text, target_lang=target_lang)
        if normalized != text:
            log.info("Bridge A (pre-LLM) transliteration: %r -> %r", text, normalized)
        return normalized

    def normalize_for_tts(self, text: str, target_lang: Optional[str] = None) -> str:
        """Bridge B: flatten mixed-script LLM output into one native script pre-TTS."""
        normalized = self.normalize(text, target_lang=target_lang)
        if normalized != text:
            log.debug("Bridge B (pre-TTS) transliteration: %r -> %r", text, normalized)
        return normalized


# Module-level singleton so the (heavy) engine is built at most once per process.
_DEFAULT: Optional[IndicTransliterator] = None


def get_transliterator(
    langs: Iterable[str] = DEFAULT_LANGS,
    beam_width: int = 4,
    rescore: bool = True,
    default_lang: str = "ta",
    preserve_acronyms: bool = True,
    enabled: bool = True,
) -> IndicTransliterator:
    """Return the shared IndicTransliterator, constructing it on first call."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = IndicTransliterator(
            langs=langs,
            beam_width=beam_width,
            rescore=rescore,
            default_lang=default_lang,
            preserve_acronyms=preserve_acronyms,
            enabled=enabled,
        )
    return _DEFAULT
