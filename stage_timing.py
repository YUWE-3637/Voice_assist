"""Per-turn pipeline stage timing.

A single process-wide accumulator that every pipeline component records into,
so one compact log line per turn shows where the time actually goes — VAD, ASR,
routing, transliteration (xlit), text normalization, LLM, TTS generate, merge —
and nothing is left unattributed when hunting a latency bottleneck.

SUMS repeated calls within a turn (a stage like `tts_gen` runs once per segment,
several times per turn) and is thread-safe, because the TTS producer runs on a
background thread while the main thread records routing/LLM/merge. Reset once at
the start of each turn; read the snapshot when the turn's log line is emitted.

Cost is a dict update under a lock (sub-microsecond) — negligible next to any
stage it measures, so instrumentation never distorts what it reports.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from contextlib import contextmanager


class TurnStages:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._acc: "OrderedDict[str, float]" = OrderedDict()

    def reset(self) -> None:
        """Start a new turn — clear all accumulated stage times."""
        with self._lock:
            self._acc = OrderedDict()

    def add(self, stage: str, seconds: float) -> None:
        """Add `seconds` to a stage's running total for this turn."""
        with self._lock:
            self._acc[stage] = self._acc.get(stage, 0.0) + seconds

    @contextmanager
    def track(self, stage: str):
        """Time a block and add it to `stage`."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(stage, time.perf_counter() - t0)

    def snapshot(self) -> "OrderedDict[str, float]":
        with self._lock:
            return OrderedDict(self._acc)

    @staticmethod
    def fmt(seconds: float) -> str:
        """Human-scale a duration: ms below 1s, else seconds."""
        return f"{seconds * 1000:.0f}ms" if seconds < 1.0 else f"{seconds:.2f}s"

    def format_line(self, order: "list[str] | None" = None) -> str:
        """Compact `stage Xms stage Ys ...` string, in `order` if given."""
        snap = self.snapshot()
        keys = [k for k in order if k in snap] if order else list(snap)
        keys += [k for k in snap if k not in keys]  # any extras not in `order`
        return " ".join(f"{k} {self.fmt(snap[k])}" for k in keys)


# Process-wide singleton — imported by every instrumented component.
TURN = TurnStages()
