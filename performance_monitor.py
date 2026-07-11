from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from logging_config import get_logger

log = get_logger(__name__)


@dataclass
class TurnMetrics:
    audio_duration_sec: float = 0.0
    asr_time_sec: float = 0.0
    asr_rtf: float = 0.0
    llm_ttft_sec: Optional[float] = None
    llm_total_sec: float = 0.0
    tts_first_synthesis_sec: Optional[float] = None
    tts_total_synthesis_sec: float = 0.0
    tts_audio_duration_sec: float = 0.0
    playback_ttfb_sec: Optional[float] = None
    end_to_end_sec: float = 0.0
    chunks_synthesized: int = 0
    errors: list[str] = field(default_factory=list)


class PerformanceMonitor:
    """Collects per-turn timestamps and prints a compact latency dashboard."""

    def __init__(self) -> None:
        self.turn_started_at = time.perf_counter()
        self.metrics = TurnMetrics()

    def mark_user_stopped_speaking(self) -> None:
        self.turn_started_at = time.perf_counter()

    def set_asr(self, processing_sec: float, audio_duration_sec: float) -> None:
        self.metrics.audio_duration_sec = audio_duration_sec
        self.metrics.asr_time_sec = processing_sec
        self.metrics.asr_rtf = processing_sec / audio_duration_sec if audio_duration_sec > 0 else 0.0

    def set_llm(self, ttft_sec: Optional[float], total_sec: float) -> None:
        self.metrics.llm_ttft_sec = ttft_sec
        self.metrics.llm_total_sec = total_sec

    def add_tts_chunk(self, synthesis_sec: float, audio_duration_sec: float) -> None:
        if self.metrics.tts_first_synthesis_sec is None:
            self.metrics.tts_first_synthesis_sec = synthesis_sec
        self.metrics.tts_total_synthesis_sec += synthesis_sec
        self.metrics.tts_audio_duration_sec += audio_duration_sec
        self.metrics.chunks_synthesized += 1

    def mark_first_playback(self) -> None:
        if self.metrics.playback_ttfb_sec is None:
            self.metrics.playback_ttfb_sec = time.perf_counter() - self.turn_started_at

    def add_error(self, error: str) -> None:
        self.metrics.errors.append(error)

    def finish(self) -> None:
        self.metrics.end_to_end_sec = time.perf_counter() - self.turn_started_at

    @staticmethod
    def _fmt(value: Optional[float], suffix: str = "s") -> str:
        if value is None:
            return "n/a"
        return f"{value:.3f}{suffix}"

    def print_summary(self, transcript: str, response: str) -> None:
        m = self.metrics
        rtf_label = "OK" if m.asr_rtf < 1.0 else "SLOW"
        print("\n" + "=" * 72)
        print("TURN PERFORMANCE")
        print("=" * 72)
        print(f"Transcript          : {transcript or '[empty]'}")
        print(f"Assistant           : {response or '[empty]'}")
        print("-" * 72)
        print(f"Audio duration      : {m.audio_duration_sec:.3f}s")
        print(f"ASR time            : {m.asr_time_sec:.3f}s")
        print(f"ASR RTF             : {m.asr_rtf:.3f} ({rtf_label}; <1.0 is faster than real-time)")
        print(f"LLM TTFT            : {self._fmt(m.llm_ttft_sec)}")
        print(f"LLM total           : {m.llm_total_sec:.3f}s")
        print(f"TTS first chunk     : {self._fmt(m.tts_first_synthesis_sec)}")
        print(f"TTS total synth     : {m.tts_total_synthesis_sec:.3f}s")
        print(f"TTS audio duration  : {m.tts_audio_duration_sec:.3f}s")
        print(f"TTS chunks          : {m.chunks_synthesized}")
        print(f"Playback TTFB       : {self._fmt(m.playback_ttfb_sec)}")
        print(f"End-to-end latency  : {m.end_to_end_sec:.3f}s")
        if m.errors:
            print("-" * 72)
            print("Errors:")
            for error in m.errors:
                print(f"  - {error}")
        print("=" * 72 + "\n")
