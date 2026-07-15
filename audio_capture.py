"""Decoupled audio capture: trivial producer, VAD endpointing, background ASR.

This replaces the old design where the WebRTC frame loop ran ASR (and, worse,
LLM+TTS) inline — a slow consumer against a fixed-rate producer, so the
receiver queue overflowed and frames were dropped mid-utterance (see
BASELINE_AUDIT.md). Here the pieces are separated:

  producer (WebRTC thread)  ->  RingBuffer  ->  CaptureWorker (bg thread)
                                                   |-- VADEndpointer
                                                   |-- ASR
                                                   v
                                              results queue  ->  main thread
                                                                 (LLM + TTS + UI)

* ``RingBuffer`` is bounded (``deque(maxlen=N)``): under load it drops the
  OLDEST frames and counts the drops, so overload is intentional and logged
  instead of a silent, unbounded backlog.
* ``VADEndpointer`` runs webrtcvad (default) or silero (optional) to detect
  speech and endpoint utterances, with a pre-roll so the onset of speech isn't
  clipped, and never emits pure silence.
* ``CaptureWorker`` consumes complete utterances off the ring buffer, runs ASR,
  logs consumer latency (ASR time vs audio duration / real-time factor), and
  pushes transcripts to a results queue. LLM/TTS stay out of this path entirely.

The pure-logic parts (RingBuffer, VADEndpointer) take plain numpy and are unit
tested without a browser or GPU; the WebRTC glue lives in live_assistant.py.
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from logging_config import get_logger

log = get_logger(__name__)

DEFAULT_SR = 16000


# ---------------------------------------------------------------------------
# Bounded ring buffer (drop-oldest, counted)
# ---------------------------------------------------------------------------
class RingBuffer:
    """Thread-safe bounded buffer of audio chunks that drops the OLDEST chunk
    when full, counting drops so overload is observable, not silent."""

    def __init__(self, maxlen: int = 400) -> None:
        self._dq: "deque[np.ndarray]" = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self.dropped = 0
        self.maxlen = maxlen

    def push(self, chunk: np.ndarray) -> None:
        with self._lock:
            if len(self._dq) == self.maxlen:
                # deque(maxlen) will evict the oldest on append; count it.
                self.dropped += 1
            self._dq.append(chunk)

    def drain(self) -> list[np.ndarray]:
        with self._lock:
            items = list(self._dq)
            self._dq.clear()
            return items

    def clear(self) -> None:
        with self._lock:
            self._dq.clear()


# ---------------------------------------------------------------------------
# VAD backends (common interface: frame_samples + is_speech(frame))
# ---------------------------------------------------------------------------
class _WebrtcVadBackend:
    """webrtcvad — a tiny, near-zero-cost C VAD. Operates on 10/20/30 ms frames
    of 16-bit mono PCM at 8/16/32/48 kHz."""

    name = "webrtcvad"

    def __init__(self, sample_rate: int = DEFAULT_SR, aggressiveness: int = 2,
                 frame_ms: int = 20) -> None:
        import webrtcvad
        if frame_ms not in (10, 20, 30):
            frame_ms = 20
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self._vad = webrtcvad.Vad(aggressiveness)

    def is_speech(self, frame_f32: np.ndarray) -> bool:
        pcm16 = np.clip(frame_f32 * 32768.0, -32768, 32767).astype(np.int16).tobytes()
        return self._vad.is_speech(pcm16, self.sample_rate)


class _SileroVadBackend:
    """silero-vad — a small neural VAD, more robust in noise. Lazily loaded.
    Uses 512-sample windows at 16 kHz (the model's native frame)."""

    name = "silero"

    def __init__(self, sample_rate: int = DEFAULT_SR, threshold: float = 0.5) -> None:
        if sample_rate not in (8000, 16000):
            raise ValueError("silero VAD supports 8 kHz or 16 kHz only")
        import torch
        from silero_vad import load_silero_vad
        self._torch = torch
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.frame_samples = 512 if sample_rate == 16000 else 256
        self.frame_ms = int(self.frame_samples / sample_rate * 1000)
        self._model = load_silero_vad()
        self._model.reset_states()

    def is_speech(self, frame_f32: np.ndarray) -> bool:
        with self._torch.no_grad():
            t = self._torch.from_numpy(frame_f32.astype(np.float32))
            prob = float(self._model(t, self.sample_rate).item())
        return prob >= self.threshold


def make_vad_backend(backend: str = "webrtcvad", sample_rate: int = DEFAULT_SR,
                     aggressiveness: int = 2, silero_threshold: float = 0.5):
    if backend == "silero":
        return _SileroVadBackend(sample_rate=sample_rate, threshold=silero_threshold)
    return _WebrtcVadBackend(sample_rate=sample_rate, aggressiveness=aggressiveness)


# ---------------------------------------------------------------------------
# VAD endpointer
# ---------------------------------------------------------------------------
class VADEndpointer:
    """Feed arbitrary-length float32 mono @ ``sample_rate``; get back complete,
    VAD-endpointed utterances. Never emits silence; includes a pre-roll so the
    onset of speech isn't clipped (directly addresses the baseline bug where
    the start of each utterance was lost)."""

    def __init__(self, sample_rate: int = DEFAULT_SR, backend: str = "webrtcvad",
                 aggressiveness: int = 2, silero_threshold: float = 0.5,
                 silence_timeout_s: float = 0.8, min_speech_s: float = 0.3,
                 max_utterance_s: float = 15.0, preroll_ms: int = 300,
                 start_frames: int = 3) -> None:
        self.sr = sample_rate
        self.vad = make_vad_backend(backend, sample_rate, aggressiveness, silero_threshold)
        self.frame_samples = self.vad.frame_samples
        self.frame_s = self.frame_samples / sample_rate
        self.silence_timeout_s = silence_timeout_s
        self.min_speech_s = min_speech_s
        self.max_utterance_s = max_utterance_s
        self.start_frames = max(1, start_frames)
        preroll_frames = max(0, int(preroll_ms / 1000 / self.frame_s))

        self._residual = np.zeros(0, dtype=np.float32)
        self._preroll: "deque[np.ndarray]" = deque(maxlen=preroll_frames)
        self._in_speech = False
        self._voiced_run = 0
        self._utt: list[np.ndarray] = []
        self._speech_s = 0.0
        self._silence_s = 0.0
        # VAD compute accumulated over the CURRENT utterance; snapshotted into
        # last_vad_s when the utterance completes, so the worker can attribute it
        # to that turn's latency breakdown.
        self._vad_s = 0.0
        self.last_vad_s = 0.0

    def _reset_utt(self) -> None:
        self._in_speech = False
        self._voiced_run = 0
        self._utt = []
        self._speech_s = 0.0
        self._silence_s = 0.0
        self._vad_s = 0.0
        self._preroll.clear()

    def feed(self, samples: np.ndarray) -> list[np.ndarray]:
        """Return a list (possibly empty) of completed utterances."""
        if samples.dtype != np.float32:
            samples = samples.astype(np.float32)
        buf = np.concatenate([self._residual, samples]) if self._residual.size else samples
        n_full = len(buf) // self.frame_samples
        completed: list[np.ndarray] = []

        for i in range(n_full):
            frame = buf[i * self.frame_samples:(i + 1) * self.frame_samples]
            _t_vad = time.perf_counter()
            speech = self.vad.is_speech(frame)
            self._vad_s += time.perf_counter() - _t_vad

            if not self._in_speech:
                self._preroll.append(frame)
                if speech:
                    self._voiced_run += 1
                    if self._voiced_run >= self.start_frames:
                        # Enter speech: seed with the pre-roll so the onset is intact.
                        self._in_speech = True
                        self._utt = list(self._preroll)
                        self._speech_s = len(self._utt) * self.frame_s
                        self._silence_s = 0.0
                        self._preroll.clear()
                else:
                    self._voiced_run = 0
                continue

            # in speech
            self._utt.append(frame)
            self._speech_s += self.frame_s
            self._silence_s = 0.0 if speech else self._silence_s + self.frame_s

            hit_cap = self._speech_s >= self.max_utterance_s
            ended = self._speech_s >= self.min_speech_s and self._silence_s >= self.silence_timeout_s
            if ended or hit_cap:
                utt = np.concatenate(self._utt) if self._utt else np.zeros(0, dtype=np.float32)
                completed.append(utt)
                self.last_vad_s = self._vad_s  # snapshot before reset for this turn
                self._reset_utt()

        self._residual = buf[n_full * self.frame_samples:].copy()
        return completed

    def flush(self) -> Optional[np.ndarray]:
        """Return the in-progress utterance if it already meets min_speech
        (e.g. on stop), else None. Clears state."""
        out = None
        if self._in_speech and self._speech_s >= self.min_speech_s and self._utt:
            out = np.concatenate(self._utt)
        self.last_vad_s = self._vad_s  # snapshot before reset
        self._reset_utt()
        self._residual = np.zeros(0, dtype=np.float32)
        return out


# ---------------------------------------------------------------------------
# Background capture worker
# ---------------------------------------------------------------------------
@dataclass
class CaptureState:
    """Shared state between the WebRTC producer, the worker, and the main thread."""
    ring: RingBuffer
    results: "queue.Queue" = field(default_factory=queue.Queue)
    paused: threading.Event = field(default_factory=threading.Event)  # set == mic muted (TTS playing)
    worker: "Optional[CaptureWorker]" = None

    def push_samples(self, samples: np.ndarray) -> None:
        """Called from the WebRTC thread. Drops frames while paused (TTS
        playing) so the assistant never transcribes its own voice."""
        if self.paused.is_set():
            return
        self.ring.push(samples)


class CaptureWorker(threading.Thread):
    """Consumes the ring buffer, endpoints utterances, runs ASR off the audio
    path, and pushes ``(samples, transcript, asr_seconds)`` to ``state.results``.
    Logs the real-time factor per ASR call so a slower-than-real-time consumer
    is visible."""

    def __init__(self, state: CaptureState, endpointer: VADEndpointer,
                 asr_fn: Callable[[np.ndarray], str], poll_s: float = 0.05,
                 sample_rate: int = DEFAULT_SR) -> None:
        super().__init__(name="capture-worker", daemon=True)
        self.state = state
        self.endpointer = endpointer
        self.asr_fn = asr_fn
        self.poll_s = poll_s
        self.sr = sample_rate
        self._stop = threading.Event()
        self._last_dropped = 0

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        while not self._stop.is_set():
            chunks = self.state.ring.drain()
            if not chunks:
                time.sleep(self.poll_s)
                continue

            # Report any producer-side drops since last check (overload is logged).
            if self.state.ring.dropped != self._last_dropped:
                log.warning("RingBuffer dropped %d chunk(s) (overload) — total %d",
                            self.state.ring.dropped - self._last_dropped, self.state.ring.dropped)
                self._last_dropped = self.state.ring.dropped

            for chunk in chunks:
                for utt in self.endpointer.feed(chunk):
                    self._handle_utterance(utt)

    def _handle_utterance(self, utt: np.ndarray) -> None:
        audio_s = len(utt) / self.sr
        t0 = time.perf_counter()
        try:
            text = self.asr_fn(utt)
        except Exception as exc:
            log.exception("ASR failed on a %.1fs utterance: %s", audio_s, exc)
            return
        asr_s = time.perf_counter() - t0
        rtf = asr_s / audio_s if audio_s > 0 else 0.0
        flag = "  ⚠ slower-than-real-time" if rtf > 1.0 else ""
        log.info("[capture] utterance %.1fs -> ASR %.2fs (RTF %.2f)%s: %r",
                 audio_s, asr_s, rtf, flag, (text or "")[:60])
        if text and text.strip():
            self.state.results.put((utt, text.strip(), asr_s, self.endpointer.last_vad_s))
