"""Lightweight CPU + GPU resource monitor and per-stage timing.

Two independent, cheap primitives usable from both the CLI pipeline and the
Streamlit app:

* ``ResourceMonitor`` — samples CPU %, RAM, and (via NVML) GPU utilisation,
  VRAM and temperature. A background thread can log a one-line summary every N
  seconds. Designed to be cheap: the NVML handle and psutil process handle are
  created once and reused, CPU % uses the non-blocking delta form, and nothing
  is imported per sample.

* ``StageTimer`` — accumulates per-stage wall-clock time (ASR / LLM / TTS …)
  so it's visible which stage dominates a turn. Use ``with timer.track("ASR")``.

Neither primitive pulls in Streamlit; the optional ``render_sidebar`` helper
lazy-imports it so CLI use has no Streamlit dependency.

Run ``python resource_monitor.py --interval 2`` for a standalone smoke test.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional

from logging_config import get_logger

log = get_logger(__name__)

_BYTES_PER_GB = 1024 ** 3


# ---------------------------------------------------------------------------
# Per-stage timing
# ---------------------------------------------------------------------------
@dataclass
class StageTimer:
    """Accumulate per-stage durations (ASR/LLM/TTS) across a run.

    Thread-safe; ``track`` is a context manager. ``last`` holds the most recent
    duration per stage, ``totals``/``counts`` the running sums so an average is
    available. Cheap — just time arithmetic under a lock.
    """

    last: "OrderedDict[str, float]" = field(default_factory=OrderedDict)
    totals: "OrderedDict[str, float]" = field(default_factory=OrderedDict)
    counts: "OrderedDict[str, int]" = field(default_factory=OrderedDict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, stage: str, seconds: float) -> None:
        with self._lock:
            self.last[stage] = seconds
            self.totals[stage] = self.totals.get(stage, 0.0) + seconds
            self.counts[stage] = self.counts.get(stage, 0) + 1

    @contextmanager
    def track(self, stage: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.record(stage, time.perf_counter() - t0)

    def format_last(self) -> str:
        """One-liner of the most recent duration per stage (empty if none yet)."""
        with self._lock:
            if not self.last:
                return ""
            return " ".join(f"{s} {d:.2f}s" for s, d in self.last.items())

    def snapshot(self) -> "OrderedDict[str, float]":
        with self._lock:
            return OrderedDict(self.last)


@dataclass
class ResourceSample:
    cpu_pct: float
    ram_used_gb: float
    ram_total_gb: float
    ram_pct: float
    gpu_ok: bool
    gpu_util: Optional[float] = None
    vram_used_gb: Optional[float] = None
    vram_total_gb: Optional[float] = None
    gpu_temp_c: Optional[float] = None

    def format_line(self, stage_note: str = "") -> str:
        cpu = f"CPU {self.cpu_pct:4.0f}%"
        ram = f"RAM {self.ram_used_gb:4.1f}/{self.ram_total_gb:.0f}GB"
        if self.gpu_ok:
            gpu = (
                f"GPU {self.gpu_util:3.0f}% "
                f"VRAM {self.vram_used_gb:4.1f}/{self.vram_total_gb:.0f}GB "
                f"{self.gpu_temp_c:.0f}C"
            )
        else:
            gpu = "GPU n/a"
        line = f"{cpu} | {ram} | {gpu}"
        if stage_note:
            line += f" | {stage_note}"
        return line


# ---------------------------------------------------------------------------
# Resource sampler
# ---------------------------------------------------------------------------
class ResourceMonitor:
    """Cheap CPU/GPU sampler with an optional background logging thread.

    Parameters
    ----------
    interval : float
        Seconds between background-thread samples (also the CPU %% window).
    gpu_index : int
        Which GPU to read via NVML.
    stage_timer : StageTimer | None
        If given, the background log line appends its ``format_last()`` so
        per-stage timing shows up alongside CPU/GPU.
    """

    def __init__(self, interval: float = 2.0, gpu_index: int = 0,
                 stage_timer: Optional[StageTimer] = None) -> None:
        self.interval = max(0.5, float(interval))
        self.gpu_index = gpu_index
        self.stage_timer = stage_timer

        import psutil  # declared dependency; import once
        self._psutil = psutil
        self._proc = psutil.Process()
        # Prime the non-blocking cpu_percent counters so the first real sample
        # reflects a delta rather than 0.0 / a blocking call.
        psutil.cpu_percent(interval=None)

        self._nvml = None
        self._gpu_handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        except Exception as exc:  # no GPU / driver / library — degrade gracefully
            log.info("ResourceMonitor: GPU metrics unavailable (%s)", exc)

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # -- sampling -----------------------------------------------------------
    def sample(self) -> ResourceSample:
        vm = self._psutil.virtual_memory()
        cpu_pct = self._psutil.cpu_percent(interval=None)  # non-blocking delta
        s = ResourceSample(
            cpu_pct=cpu_pct,
            ram_used_gb=vm.used / _BYTES_PER_GB,
            ram_total_gb=vm.total / _BYTES_PER_GB,
            ram_pct=vm.percent,
            gpu_ok=False,
        )
        if self._gpu_handle is not None:
            try:
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._gpu_handle)
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
                temp = self._nvml.nvmlDeviceGetTemperature(
                    self._gpu_handle, self._nvml.NVML_TEMPERATURE_GPU)
                s.gpu_ok = True
                s.gpu_util = float(util.gpu)
                s.vram_used_gb = mem.used / _BYTES_PER_GB
                s.vram_total_gb = mem.total / _BYTES_PER_GB
                s.gpu_temp_c = float(temp)
            except Exception as exc:
                log.debug("ResourceMonitor: GPU read failed (%s)", exc)
        return s

    # -- background thread --------------------------------------------------
    def start(self) -> "ResourceMonitor":
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="resource-monitor", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                note = self.stage_timer.format_last() if self.stage_timer else ""
                log.info("[resources] %s", self.sample().format_line(note))
            except Exception as exc:
                log.debug("ResourceMonitor loop error (%s)", exc)

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval + 0.5)
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def __enter__(self) -> "ResourceMonitor":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# Streamlit sidebar (lazy import so CLI use needs no Streamlit)
# ---------------------------------------------------------------------------
def render_sidebar(sample: ResourceSample, container=None, stage_note: str = "") -> None:
    """Render a compact metrics panel into a Streamlit container.

    Call periodically from the app with a fresh ``sample()``. Uses st.metric in
    columns for a tight panel; ``container`` lets the caller pin it to a fixed
    slot (e.g. ``st.sidebar.empty()``) so it refreshes in place.
    """
    import streamlit as st
    target = container if container is not None else st.sidebar
    with target.container():
        c1, c2 = st.columns(2)
        c1.metric("CPU", f"{sample.cpu_pct:.0f}%")
        c2.metric("RAM", f"{sample.ram_used_gb:.1f}/{sample.ram_total_gb:.0f}GB")
        if sample.gpu_ok:
            c3, c4 = st.columns(2)
            c3.metric("GPU", f"{sample.gpu_util:.0f}%")
            c4.metric("VRAM", f"{sample.vram_used_gb:.1f}/{sample.vram_total_gb:.0f}GB")
            st.caption(f"GPU temp {sample.gpu_temp_c:.0f}°C")
        else:
            st.caption("GPU metrics unavailable")
        if stage_note:
            st.caption(f"last turn — {stage_note}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="CPU+GPU resource monitor smoke test")
    ap.add_argument("--interval", type=float, default=2.0, help="seconds between samples")
    ap.add_argument("--count", type=int, default=5, help="number of samples to print")
    args = ap.parse_args()

    mon = ResourceMonitor(interval=args.interval)
    try:
        for _ in range(args.count):
            print(mon.sample().format_line())
            time.sleep(args.interval)
    finally:
        mon.stop()
