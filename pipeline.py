"""
Voice assistant orchestrator.

This file intentionally coordinates only the turn lifecycle:
ASR -> LLM stream -> sentence chunks -> TTS -> playback -> telemetry.
The implementation details live in the small modules next to it.
"""

from __future__ import annotations

import argparse
import logging
import os
import tempfile
from pathlib import Path

# Load .env early so CLI argument defaults (e.g. VALIDATION_AGENT_MODEL) resolve.
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

from asr_engine import WhisperASR, SERVED_LANGUAGES
from audio_io import AudioIO
from code_switch_tts_v3 import load_speakers_registry
from indic_transliteration import get_transliterator
from lang_router import build_routing_hint
from performance_monitor import PerformanceMonitor
from text_chunker import SentenceChunker
from tts_adapter import CodeSwitchTTS


log = logging.getLogger("voice_pipeline")


def build_llm(args: argparse.Namespace):
    """Construct the LLM backend selected on the CLI.

    openai   -> OpenAIChat (VALIDATION_AGENT_API_KEY in .env) — default.
    groq     -> GroqChat (OPEN_SOURCE_VALIDATION_AGENT_API_KEY / GROQ_API_KEY
                in .env) — fast, low-cost alternative; self-contained (does
                NOT need the external VoiceAI_Pipeline2 repo).
    external -> the original VoiceAI_Pipeline2 llm_engine adapter.
    echo     -> repeats the transcript (ASR+TTS only, no LLM).
    """
    backend = getattr(args, "llm_backend", "openai")
    register = getattr(args, "register", "modern")
    if backend == "openai":
        from openai_llm import OpenAIChat

        kwargs = {"model": args.openai_model, "window_size": args.window_size, "register": register}
        if getattr(args, "system_prompt", None):
            kwargs["system_prompt"] = args.system_prompt
        for attr in ("temperature", "top_p", "max_tokens"):
            val = getattr(args, f"llm_{attr}", None)
            if val is not None:
                kwargs[attr] = val
        return OpenAIChat(**kwargs)
    if backend == "groq":
        from groq_llm import GroqChat

        kwargs = {"model": args.groq_model, "window_size": args.window_size, "register": register}
        if getattr(args, "system_prompt", None):
            kwargs["system_prompt"] = args.system_prompt
        for attr in ("temperature", "top_p", "max_tokens"):
            val = getattr(args, f"llm_{attr}", None)
            if val is not None:
                kwargs[attr] = val
        return GroqChat(**kwargs)
    if backend == "echo":
        from openai_llm import EchoLLM

        return EchoLLM()
    from llm_adapter import VoiceAIEngine

    return VoiceAIEngine(model_key=args.llm_model, window_size=args.window_size)


class VoiceAssistantPipeline:
    def __init__(self, args: argparse.Namespace) -> None:
        # Constrain auto-detection to the languages we actually SERVE (parity with
        # the live/WebRTC path). The old set (all speakers.json keys) was far too
        # broad — it let spoken Tamil come back as Punjabi/Assamese/etc., and
        # Hindi as Urdu. SERVED_LANGUAGES excludes Urdu entirely; session-locking
        # (below) then keeps the language stable across turns.
        self.asr = WhisperASR(
            model_name=args.whisper_model, device=args.whisper_device,
            allowed_languages=set(SERVED_LANGUAGES),
        )
        self.llm = build_llm(args)
        self.tts = CodeSwitchTTS(
            gender=args.gender,
            speaker_name=getattr(args, "speaker_name", None),
            description=args.description,
            code_switch_voice_mode=getattr(args, "code_switch_voice_mode", "unified"),
            attn_implementation=args.attn_implementation,
            segment_gap=args.segment_gap,
            crossfade_ms=args.crossfade_ms,
            output_dir=Path(args.output_dir),
        )
        self.audio = AudioIO(sample_rate=args.sample_rate, playback=not args.no_playback)
        # IndicXlit normalization layer used at both pipeline bridges (post-ASR
        # and pre-TTS). Constructed lazily; a load failure degrades to a no-op.
        self.transliterator = get_transliterator(
            default_lang=getattr(args, "translit_default_lang", "ta"),
            enabled=not getattr(args, "no_transliterate", False),
        )
        self.asr_language = args.asr_language
        self.chunk_chars = args.chunk_chars
        self.live_silence_timeout = args.live_silence_timeout
        self.live_speech_threshold = args.live_speech_threshold
        self.live_max_seconds = args.live_max_seconds
        self.live_max_wait_seconds = args.live_max_wait_seconds

    def run_turn(self, audio_path: Path, user_stopped_at_now: bool = True) -> None:
        monitor = PerformanceMonitor()
        if user_stopped_at_now:
            monitor.mark_user_stopped_speaking()

        transcript = ""
        response_text = ""

        try:
            transcript, asr_sec, audio_duration = self.asr.transcribe(
                audio_path, language=self.asr_language, lock_session=self.asr_language is None)
            monitor.set_asr(asr_sec, audio_duration)
            if not transcript:
                monitor.add_error("ASR returned an empty transcript; skipping LLM/TTS.")
                return

            # Routing hint is derived from the ORIGINAL transcript (it looks for
            # spoken language names like "Tamil"/"Telugu", which transliteration
            # would obscure), then Bridge A cleans romanized input to native
            # script before it reaches the LLM.
            routing_hint = build_routing_hint(transcript)
            llm_input = self.transliterator.normalize_for_llm(transcript)
            llm_chunks, llm_metrics = self.llm.stream_chat(llm_input, routing_hint=routing_hint)
            chunker = SentenceChunker(max_chars=self.chunk_chars)
            tts_index = 0

            for token_chunk in llm_chunks:
                response_text += token_chunk
                for tts_text in chunker.push(token_chunk):
                    tts_index += 1
                    self._synthesize_and_play(tts_text, tts_index, monitor)

            for tts_text in chunker.flush():
                tts_index += 1
                self._synthesize_and_play(tts_text, tts_index, monitor)

            monitor.set_llm(llm_metrics["ttft_sec"], llm_metrics["total_sec"] or 0.0)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            log.exception("Turn failed")
            monitor.add_error(str(exc))
        finally:
            monitor.finish()
            monitor.print_summary(transcript, response_text)

    def _synthesize_and_play(self, text: str, index: int, monitor: PerformanceMonitor) -> None:
        if not text.strip():
            return
        # Bridge B: flatten any mixed-script LLM output to one native script so
        # the TTS front-end never switches scripts mid-utterance (stuttering).
        text = self.transliterator.normalize_for_tts(text)
        wav_path, synth_sec, audio_duration = self.tts.synthesize(text, index=index)
        monitor.add_tts_chunk(synth_sec, audio_duration)
        self.audio.play_wav(wav_path, on_first_byte=monitor.mark_first_playback)

    def loop(self, record_seconds: float) -> None:
        print("Voice assistant loop started. Press Ctrl+C to stop.")
        while True:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                audio_path = Path(f.name)
            try:
                self.audio.record_to_file(record_seconds, audio_path)
                self.run_turn(audio_path, user_stopped_at_now=True)
            except KeyboardInterrupt:
                print("\nStopping voice assistant loop.")
                return
            except Exception as exc:
                log.exception("Loop iteration failed: %s", exc)

    def live_loop(self) -> None:
        print("Live conversation mode started. Press Ctrl+C to stop.")
        while True:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                audio_path = Path(f.name)
            try:
                self.audio.record_until_silence(
                    audio_path,
                    silence_timeout=self.live_silence_timeout,
                    speech_threshold=self.live_speech_threshold,
                    max_seconds=self.live_max_seconds,
                    max_wait_seconds=self.live_max_wait_seconds,
                )
                self.run_turn(audio_path, user_stopped_at_now=True)
            except TimeoutError as exc:
                log.info("%s; continuing to listen", exc)
            except KeyboardInterrupt:
                print("\nStopping live conversation mode.")
                return
            except Exception as exc:
                log.exception("Live loop iteration failed: %s", exc)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ASR -> LLM -> TTS voice assistant pipeline with latency telemetry")
    parser.add_argument("--audio-file", type=Path, default=None, help="Run one turn from an existing WAV/FLAC/MP3 file")
    parser.add_argument("--live-conversation", action="store_true", help="Listen until speech ends, then run each turn")
    parser.add_argument("--record-seconds", type=float, default=6.0, help="Microphone recording duration per turn")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Microphone recording sample rate")
    parser.add_argument("--whisper-model", default="large-v3", help="Whisper model name")
    parser.add_argument("--whisper-device", default=None, help="Whisper device override, e.g. cpu/cuda/mps")
    parser.add_argument("--asr-language", default=None, help="Optional Whisper language hint, e.g. en/hi/ta")
    parser.add_argument("--llm-backend", choices=["openai", "groq", "external", "echo"], default="openai",
                        help="LLM backend: openai (VALIDATION_AGENT_API_KEY), groq "
                             "(OPEN_SOURCE_VALIDATION_AGENT_API_KEY/GROQ_API_KEY, self-contained), "
                             "external (needs the sibling VoiceAI_Pipeline2 repo), echo")
    parser.add_argument("--openai-model", default=os.getenv("VALIDATION_AGENT_MODEL", "gpt-4o-mini"),
                        help="OpenAI model id when --llm-backend openai")
    parser.add_argument("--groq-model", default="70b",
                        help="Groq model when --llm-backend groq: 8b/70b/scout preset, or any full Groq model id")
    parser.add_argument("--register", choices=["modern", "formal"], default="modern",
                        help="Tamil/output register: modern (conversational, default) or formal (literary/bookish)")
    parser.add_argument("--system-prompt", default=None, help="Override the LLM system prompt (openai/groq backends; overrides --register)")
    parser.add_argument("--llm-temperature", type=float, default=None, help="Sampling temperature (openai/groq backends; lower = more consistent)")
    parser.add_argument("--llm-top-p", type=float, default=None, help="Nucleus sampling top_p (openai/groq backends)")
    parser.add_argument("--llm-max-tokens", type=int, default=None, help="Max tokens per reply (openai/groq backends; caps reply length)")
    parser.add_argument("--llm-model", default="8b", help="VoiceAI_Pipeline2 LLM model key (external backend): 8b/70b/scout/openai")
    parser.add_argument("--window-size", type=int, default=10, help="LLM sliding memory window in turns")
    parser.add_argument("--gender", choices=["male", "female"], default="female",
                        help="Voice gender (gender mode); the matching per-language speaker is resolved from speakers.json")
    parser.add_argument("--speaker-name", default=None,
                        help="Voice mode: a specific named speaker from speakers.json, used for the whole reply "
                             "regardless of language (overrides --gender)")
    parser.add_argument("--code-switch-voice-mode", choices=["unified", "per-language"], default="unified",
                        help="unified: inline foreign words borrow the surrounding voice; per-language: each run uses its own voice")
    parser.add_argument("--description", default=None, help="Optional full TTS voice description")
    parser.add_argument("--segment-gap", type=float, default=0.0, help="TTS language-segment gap in seconds")
    parser.add_argument("--crossfade-ms", type=int, default=80, help="TTS crossfade at zero-gap language boundaries")
    parser.add_argument("--attn-implementation", choices=["eager", "flash_attention_2"], default=None)
    parser.add_argument("--no-transliterate", action="store_true",
                        help="Disable the IndicXlit normalization layer at the ASR->LLM and LLM->TTS bridges")
    parser.add_argument("--translit-default-lang", default="ta",
                        help="Fallback target language for IndicXlit when the script can't be detected (default: ta)")
    parser.add_argument("--chunk-chars", type=int, default=220, help="Max LLM text chars before forcing a TTS chunk")
    parser.add_argument("--output-dir", default="pipeline_outputs", help="Directory for synthesized WAV chunks")
    parser.add_argument("--no-playback", action="store_true", help="Synthesize WAVs without playing them")
    parser.add_argument("--live-silence-timeout", type=float, default=0.8, help="Seconds of silence that ends a live utterance")
    parser.add_argument("--live-speech-threshold", type=float, default=0.012, help="RMS threshold for speech detection")
    parser.add_argument("--live-max-seconds", type=float, default=20.0, help="Maximum live utterance duration")
    parser.add_argument("--live-max-wait-seconds", type=float, default=30.0, help="Maximum wait for speech before retrying")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--monitor-interval", type=float, default=0.0,
                        help="If > 0, log a CPU/GPU resource summary every N seconds during the run "
                             "(0 disables). Per-stage ASR/LLM/TTS timing is already reported per turn.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [PIPELINE] %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )

    pipeline = VoiceAssistantPipeline(args)

    # Optional CPU/GPU resource monitor: a cheap background thread that logs a
    # one-line CPU/RAM/GPU-util/VRAM/temp summary every N seconds. Per-stage
    # ASR/LLM/TTS timing is already produced per turn by PerformanceMonitor.
    res_monitor = None
    if args.monitor_interval and args.monitor_interval > 0:
        from resource_monitor import ResourceMonitor
        res_monitor = ResourceMonitor(interval=args.monitor_interval).start()

    try:
        if args.audio_file:
            pipeline.run_turn(args.audio_file, user_stopped_at_now=True)
        elif args.live_conversation:
            pipeline.live_loop()
        else:
            pipeline.loop(record_seconds=args.record_seconds)
    finally:
        if res_monitor is not None:
            res_monitor.stop()


if __name__ == "__main__":
    main()
