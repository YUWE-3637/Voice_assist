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
        speaker: str = "Rohit",
        description: Optional[str] = None,
        attn_implementation: Optional[str] = None,
        segment_gap: float = 0.0,
        crossfade_ms: int = 80,
        output_dir: Path = Path("pipeline_outputs"),
    ) -> None:
        self.engine = IndicParlerEngine(attn_implementation=attn_implementation)
        self.speaker = speaker
        self.description = description
        self.segment_gap = segment_gap
        self.crossfade_ms = crossfade_ms
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[tuple, str] = {}  # (text, voice params) -> wav path

    def synthesize(self, text: str, index: int) -> tuple[Path, float, float]:
        # Cache by the exact text + voice params: repeated phrases (fillers,
        # "which entity type…", confirmations) come back instantly (synth_sec=0)
        # instead of paying ~10s of Parler synthesis again.
        cache_key = (text, self.speaker, self.description, self.segment_gap, self.crossfade_ms)
        cached = self._cache.get(cache_key)
        if cached and Path(cached).exists():
            info = sf.info(cached)
            dur = info.frames / info.samplerate if info.samplerate else 0.0
            return Path(cached), 0.0, dur

        normalized = tts_normalize.preprocess(
            text,
            expand_acronyms_flag=True,
            normalize_numbers=True,
            default_lang="en",
            segment_before_numbers=True,
        )
        out_path = self.output_dir / f"turn_audio_{int(time.time())}_{index:02d}.wav"

        start = time.perf_counter()
        self.engine.synthesize(
            normalized,
            str(out_path),
            description=self.description,
            speaker=self.speaker,
            segment_gap=self.segment_gap,
            crossfade_ms=self.crossfade_ms,
        )
        synth_sec = time.perf_counter() - start

        audio_info = sf.info(str(out_path))
        audio_duration = audio_info.frames / audio_info.samplerate if audio_info.samplerate else 0.0
        self._cache[cache_key] = str(out_path)
        return out_path, synth_sec, audio_duration
