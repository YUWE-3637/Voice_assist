"""
Audio I/O utilities for recording and playing back audio.

This module provides utilities for recording audio from a microphone and playing back audio files.
"""

# audio_io.py

from __future__ import annotations

import logging
import time
from pathlib import Path

import soundfile as sf


log = logging.getLogger("voice_pipeline.audio")


class AudioIO:
    """Microphone recording and WAV playback helpers."""

    def __init__(self, sample_rate: int = 16000, playback: bool = True) -> None: 
        # sample rate for audio recording and playback 
        # default is 16kHz which is good for most voice applications
        self.sample_rate = sample_rate
        # whether to enable playback
        # default is True to enable playback
        self.playback = playback

    def record_to_file(self, seconds: float, out_path: Path) -> tuple[Path, float]:
        """Record audio for a fixed duration and save to file."""
        if seconds <= 0:
            raise ValueError("Recording duration must be > 0")
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("Install sounddevice to use microphone mode: uv pip install sounddevice") from exc

        print(f"Recording {seconds:.1f}s... speak now.")
        audio = sd.rec(int(seconds * self.sample_rate), samplerate=self.sample_rate, channels=1, dtype="float32")
        sd.wait()
        if audio.size == 0:
            raise RuntimeError("Recorded empty audio chunk")
        sf.write(str(out_path), audio, self.sample_rate)
        return out_path, seconds

    def record_until_silence(
        self,
        out_path: Path,
        silence_timeout: float = 0.8,
        speech_threshold: float = 0.012,
        max_seconds: float = 20.0,
        max_wait_seconds: float = 30.0,
        min_speech_seconds: float = 0.25,
        chunk_ms: int = 100,
    ) -> tuple[Path, float]:
        """Record a single utterance, stopping after trailing silence.

        The detector uses chunk RMS energy. It is intentionally simple so the
        live loop works without adding a VAD dependency; tune
        `speech_threshold` for your microphone/noise floor.
        """
        if silence_timeout <= 0:
            raise ValueError("silence_timeout must be > 0")
        if max_seconds <= 0:
            raise ValueError("max_seconds must be > 0")
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be > 0")

        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError("Install sounddevice and numpy to use live mode: uv pip install sounddevice numpy") from exc

        chunk_frames = int(self.sample_rate * chunk_ms / 1000)
        if chunk_frames <= 0:
            raise ValueError("chunk_ms is too small for the configured sample rate")

        chunks = []
        speech_started = False
        speech_started_at = 0.0
        last_voice_at = 0.0
        listen_started_at = time.perf_counter()
        recorded_started_at = listen_started_at

        print("Listening... start speaking. Press Ctrl+C to stop.")

        with sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32") as stream:
            while True:
                audio_chunk, overflowed = stream.read(chunk_frames)
                now = time.perf_counter()
                if overflowed:
                    log.warning("Input stream overflowed; audio chunk may be incomplete")

                rms = float(np.sqrt(np.mean(np.square(audio_chunk)))) if audio_chunk.size else 0.0
                is_voice = rms >= speech_threshold

                if is_voice and not speech_started:
                    speech_started = True
                    speech_started_at = now
                    recorded_started_at = now
                    last_voice_at = now
                    print("Speech detected.")

                if speech_started:
                    chunks.append(audio_chunk.copy())
                    if is_voice:
                        last_voice_at = now

                    speech_duration = now - speech_started_at
                    silence_duration = now - last_voice_at
                    if speech_duration >= min_speech_seconds and silence_duration >= silence_timeout:
                        break
                    if now - recorded_started_at >= max_seconds:
                        log.warning("Max utterance duration reached; forcing end of turn")
                        break
                elif now - listen_started_at >= max_wait_seconds:
                    raise TimeoutError("No speech detected before max_wait_seconds")

        if not chunks:
            raise RuntimeError("Recorded empty audio chunk")

        audio = np.concatenate(chunks, axis=0)
        if audio.size == 0:
            raise RuntimeError("Recorded empty audio chunk")

        sf.write(str(out_path), audio, self.sample_rate)
        duration = len(audio) / self.sample_rate
        print(f"User stopped speaking. Captured {duration:.2f}s.")
        return out_path, duration

    def play_wav(self, wav_path: Path, on_first_byte=None) -> None:
        if not self.playback:
            if on_first_byte:
                on_first_byte()
            return

        try:
            import sounddevice as sd
        except ImportError:
            log.warning("sounddevice is not installed; audio saved but not played: %s", wav_path)
            if on_first_byte:
                on_first_byte()
            return

        audio, sample_rate = sf.read(str(wav_path), dtype="float32")
        if audio.size == 0:
            raise RuntimeError(f"Empty synthesized audio: {wav_path}")
        if on_first_byte:
            on_first_byte()
        sd.play(audio, sample_rate)
        sd.wait()
