from __future__ import annotations

import time
import torch
from pathlib import Path
from typing import Optional

import soundfile as sf

from logging_config import get_logger

log = get_logger(__name__)


# The only languages this assistant serves. Used as the ASR candidate set in
# BOTH the live/WebRTC path and the CLI pipeline (parity). Deliberately EXCLUDES
# Urdu ("ur"): we don't serve it, and because Hindi/Urdu are acoustically
# near-identical, leaving it in makes Whisper coin-flip Hindi speech into
# Urdu-script output. Excluding it (plus the session lock below) stops the drift.
SERVED_LANGUAGES = {"en", "hi", "ta", "te", "kn", "ml"}


# Phrases Whisper notoriously hallucinates from silence/noise (it memorized them
# from training data). If the WHOLE transcript is just one of these, it's noise.
HALLUCINATION_BLOCKLIST = {
    "thank you", "thank you.", "thanks", "thank you very much",
    "thank you for watching", "thanks for watching", "please subscribe",
    "you", "okay", "ok", "bye", "i never speak with you",
    "subtitles by the amara.org community", ".",
}


class WhisperASR:
    """Whisper ASR wrapper with audio-duration-aware timing.

    `allowed_languages` restricts detection to a set (e.g. English + Hindi +
    South-Indian). When set and no explicit language is given, the language is
    detected but constrained to the best option WITHIN that set — which kills
    out-of-domain hallucinations like Whisper transcribing silence as Japanese
    ("ご視聴ありがとうございました") or Korean.
    """

    def __init__(
        self,
        model_name: str = "large-v3",
        device: Optional[str] = None,
        allowed_languages: Optional[set[str]] = None,
    ) -> None:
        try:
            import whisper
        except ImportError as exc:
            raise RuntimeError("Install openai-whisper to use ASR: uv pip install openai-whisper") from exc
        if not hasattr(whisper, "load_model"):
            raise RuntimeError(
                "Imported a non-OpenAI `whisper` package. Install `openai-whisper` "
                "and remove the unrelated `whisper` package from the environment."
            )

        self.model_name = model_name
        self.allowed_languages = allowed_languages
        # Session language lock: detected once from an early, confident utterance
        # and then passed explicitly to Whisper every subsequent turn, so it
        # can't re-detect and drift (e.g. Tamil -> Hindi) mid-conversation.
        self.session_language: Optional[str] = None
        self.model = whisper.load_model(model_name, device=device)
        self.model.eval()  # disable dropout etc.; each transcribe() is pure inference
        # fp16 is much faster on CUDA; MPS/CPU need fp32 (fp16 there is slow/unstable).
        try:
            self._fp16 = False  # forced off: T4 + this torch build promotes fp16->bf16 internally
        except StopIteration:
            self._fp16 = False

    @staticmethod
    def audio_duration(audio_path: Path) -> float:
        info = sf.info(str(audio_path))
        return float(info.frames) / float(info.samplerate) if info.samplerate else 0.0

    def reset_session(self) -> None:
        """Clear the session language lock (call at the start of a new session)."""
        self.session_language = None

    def _detect_allowed_language(self, audio_path: Path) -> tuple[Optional[str], float]:
        """Detect the language constrained to `allowed_languages`; return
        (best_language, confidence) where confidence is the model's probability
        for the winning allowed language."""
        import whisper

        audio = whisper.load_audio(str(audio_path))
        audio = whisper.pad_or_trim(audio)
        n_mels = getattr(self.model.dims, "n_mels", 80)
        mel = whisper.log_mel_spectrogram(audio, n_mels=n_mels).to(self.model.device, dtype=torch.float32)
        with torch.inference_mode():
            _, probs = self.model.detect_language(mel)
        best = max(self.allowed_languages, key=lambda lang: probs.get(lang, 0.0))
        return best, float(probs.get(best, 0.0))

    def transcribe(self, audio_path: Path, language: Optional[str] = None,
                   lock_session: bool = False, conf_floor: float = 0.5,
                   min_lock_seconds: float = 1.0) -> tuple[str, float, float]:
        """Transcribe one clip.

        With `lock_session=True` the language is detected once from an early,
        confident, long-enough utterance and then reused (locked) on every later
        turn instead of re-detecting — so it can't drift between acoustically
        similar languages (Tamil<->Hindi, Hindi<->Urdu). On a short (<
        `min_lock_seconds`) or low-confidence (< `conf_floor`) clip we prefer the
        already-locked language rather than trusting a shaky fresh detection.
        """
        duration = self.audio_duration(audio_path)
        start = time.perf_counter()
        detect_note = "explicit"
        if language is None and self.allowed_languages:
            if lock_session and self.session_language is not None:
                language = self.session_language
                detect_note = f"locked={language}"
            else:
                try:
                    det, conf = self._detect_allowed_language(audio_path)
                except Exception:
                    det, conf = None, 0.0
                weak = duration < min_lock_seconds or conf < conf_floor
                if lock_session and self.session_language is not None and weak:
                    # Short/uncertain clip: trust the lock, not this detection.
                    language = self.session_language
                    detect_note = f"fallback->locked={language} (det={det},conf={conf:.2f},dur={duration:.1f}s)"
                else:
                    # Never fall through to Whisper's UNCONSTRAINED detection
                    # (that's how Urdu/Punjabi/etc. leaked in) — default to en.
                    language = det or "en"
                    if lock_session and not weak and det is not None:
                        self.session_language = det
                        detect_note = f"detected+LOCKED={det} (conf={conf:.2f})"
                    else:
                        detect_note = f"detected={language} (conf={conf:.2f},dur={duration:.1f}s,unlocked)"
        log.info("ASR language: using=%s [%s]", language, detect_note)
        # condition_on_previous_text=False stops the runaway repetition/hallucination
        # Whisper produces on noisy or near-silent input (each turn is independent anyway).
        # inference_mode() drops autograd tracking for lower latency/memory; .float() is
        # kept deliberately (fixes a bf16 dtype conflict — see git history).
        with torch.inference_mode():
            result = self.model.float().transcribe(
                str(audio_path),
                language=language,
                fp16=self._fp16,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                logprob_threshold=-1.0,
            )
        elapsed = time.perf_counter() - start
        text = (result.get("text") or "").strip()

        # No-speech guard: if Whisper itself flags the audio as non-speech (high
        # no_speech_prob + low confidence), or the transcript is just a known
        # phantom phrase, treat it as silence and drop the turn.
        segments = result.get("segments") or []
        if segments:
            n = len(segments)
            avg_nsp = sum(s.get("no_speech_prob", 0.0) for s in segments) / n
            avg_lp = sum(s.get("avg_logprob", 0.0) for s in segments) / n
            if avg_nsp > 0.6 and avg_lp < -0.5:
                return "", elapsed, duration
        if text.lower().strip(" .!?,") in HALLUCINATION_BLOCKLIST:
            return "", elapsed, duration

        return text, elapsed, duration


class FasterWhisperASR:
    """faster-whisper (CTranslate2) ASR — same interface as WhisperASR, ~4x faster.

    CTranslate2 has no Metal/MPS backend, so on Apple Silicon it runs on CPU with
    int8 quantization — still markedly faster than openai-whisper. Keeps Whisper's
    full multilingual coverage (Hindi/Tamil/etc.) and code-switching.
    """

    def __init__(
        self,
        model_name: str = "small",
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        beam_size: int = 1,          # greedy: lowest latency for a real-time agent
        vad_filter: bool = True,
        cpu_threads: int = 0,        # 0 = CTranslate2 default; set higher to use more cores
    ) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("Install faster-whisper: uv add faster-whisper") from exc

        import os
        dev = device or "cpu"  # no MPS in CTranslate2; CPU int8 is the fast path on Mac
        ctype = compute_type or ("int8" if dev == "cpu" else "float16")
        threads = cpu_threads or max(4, (os.cpu_count() or 8) - 2)
        self.model_name = model_name
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.model = WhisperModel(model_name, device=dev, compute_type=ctype, cpu_threads=threads)

    @staticmethod
    def audio_duration(audio_path: Path) -> float:
        info = sf.info(str(audio_path))
        return float(info.frames) / float(info.samplerate) if info.samplerate else 0.0

    def transcribe(self, audio_path: Path, language: Optional[str] = None) -> tuple[str, float, float]:
        duration = self.audio_duration(audio_path)
        start = time.perf_counter()
        segments, _info = self.model.transcribe(
            str(audio_path),
            language=language,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
        )
        text = "".join(seg.text for seg in segments).strip()  # generator: runs here
        elapsed = time.perf_counter() - start
        return text, elapsed, duration
