from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import soundfile as sf

import tts_normalize_v3 as tts_normalize
from code_switch_tts_v3 import IndicParlerEngine
from logging_config import get_logger

log = get_logger(__name__)


class CodeSwitchTTS:
    """Adapter around this repo's code_switch_tts_v3.IndicParlerEngine."""

    def __init__(
        self,
        gender: str = "female",
        speaker_name: Optional[str] = None,
        description: Optional[str] = None,
        code_switch_voice_mode: str = "unified",
        attn_implementation: Optional[str] = None,
        segment_gap: float = 0.0,
        crossfade_ms: int = 80,
        output_dir: Path = Path("pipeline_outputs"),
    ) -> None:
        self.engine = IndicParlerEngine(attn_implementation=attn_implementation)
        self.gender = gender
        # speaker_name set => VOICE mode (one named speaker for everything);
        # None => GENDER mode (per-language gendered speaker).
        self.speaker_name = speaker_name
        self.description = description
        self.code_switch_voice_mode = code_switch_voice_mode
        self.segment_gap = segment_gap
        self.crossfade_ms = crossfade_ms
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[tuple, str] = {}  # (text, voice params) -> wav path

    def synthesize(self, text: str, index: int, raw: bool = False) -> tuple[Path, float, float]:
        # Cache by the exact text + voice params: repeated phrases (fillers,
        # "which entity type…", confirmations) come back instantly (synth_sec=0)
        # instead of paying ~10s of Parler synthesis again.
        cache_key = (
            text, self.gender, self.speaker_name, self.description,
            self.code_switch_voice_mode, self.segment_gap, self.crossfade_ms, raw,
        )
        cached = self._cache.get(cache_key)
        if cached and Path(cached).exists():
            info = sf.info(cached)
            dur = info.frames / info.samplerate if info.samplerate else 0.0
            return Path(cached), 0.0, dur

        if raw:
            # Pinned, hand-tuned text (fillers): speak verbatim — no enumeration
            # rewrite, no number/acronym normalization, no IndicXlit transliteration.
            normalized = text
        else:
            # Speak any numbered list ("1. 2. 3.") as natural ordinals in the text's
            # language BEFORE number normalization turns the bare digits into cardinals
            # (Task 4). Keyed on the detected language of this text/chunk.
            text = tts_normalize.speak_enumerations(text, tts_normalize.detect_lang(text, default="en"))
            # expand_acronyms_flag=False: acronym/loanword spelling now happens
            # per segment inside the engine, keyed on each segment's VOICE language
            # (English letters for the English voice, native script for an Indic
            # voice). Pre-spelling here would force the English form on every voice.
            normalized = tts_normalize.preprocess(
                text,
                expand_acronyms_flag=False,
                normalize_numbers=True,
                default_lang="en",
                segment_before_numbers=True,
            )
        out_path = self.output_dir / f"turn_audio_{int(time.time())}_{index:02d}.wav"

        start = time.perf_counter()
        self.engine.synthesize(
            normalized,
            str(out_path),
            gender=self.gender,
            speaker_name=self.speaker_name,
            description=self.description,
            code_switch_voice_mode=self.code_switch_voice_mode,
            segment_gap=self.segment_gap,
            crossfade_ms=self.crossfade_ms,
            normalize=not raw,
        )
        synth_sec = time.perf_counter() - start

        audio_info = sf.info(str(out_path))
        audio_duration = audio_info.frames / audio_info.samplerate if audio_info.samplerate else 0.0
        self._cache[cache_key] = str(out_path)
        return out_path, synth_sec, audio_duration
