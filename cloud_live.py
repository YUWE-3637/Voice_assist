"""
Hands-free continuous voice conversation daemon — 100% OpenAI cloud.

Start it once and just talk. It listens, auto-detects when you stop speaking
(silence-based VAD), transcribes, streams a reply, speaks it back, then loops
straight back to listening. Speak -> it replies -> speak -> it replies, with no
buttons and no local models.

Pipeline per turn:
    mic (record until you pause)  ->  gpt-4o-mini-transcribe
    -> gpt-4o-mini (streamed, chunked by sentence)
    -> gpt-4o-mini-tts (each sentence spoken as soon as it's ready)

Run:
    uv run python cloud_live.py
    uv run python cloud_live.py --voice nova --silence-timeout 1.2
Press Ctrl+C to stop.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import tempfile
import time

from audio_io import AudioIO
from text_chunker import SentenceChunker
from logging_config import get_logger, setup_logging

setup_logging()
log = get_logger(__name__)


SYSTEM_PROMPT = (
    "You are a knowledgeable legal and accounting advisor for Indian individuals "
    "and small businesses (like a Vakilsearch consultant). You advise on GST "
    "registration and returns, income tax and ITR filing, company and LLP "
    "incorporation, ROC/MCA compliance, trademarks, licenses, and bookkeeping. "
    "This is a voice conversation: reply in 1-3 short, clear, natural spoken sentences. "
    "LANGUAGE RULE (critical): reply ENTIRELY in the SAME language the user used. If "
    "they speak Tamil, answer only in Tamil; if Hindi, only in Hindi; if English, only "
    "in English. Never switch to English or mix languages unless the user did. Keep only "
    "standard acronyms (GST, PAN, ITR, TDS, ROC, GSTIN) as-is. The input comes from "
    "speech-to-text and may contain errors, so interpret likely mis-hearings of Indian "
    "tax or legal terms sensibly (e.g. 'GHT' or 'GSD' almost certainly means GST). Be "
    "accurate and practical: give the key steps or a direct answer, and if it needs "
    "case-specific detail, briefly suggest confirming with a professional. Plain spoken "
    "words only — no markdown, lists, or emojis."
)


def load_key() -> str:
    key = os.getenv("VALIDATION_AGENT_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key and pathlib.Path(".env").exists():
        env = dict(re.findall(r"^(\w+)=(.*)$", pathlib.Path(".env").read_text(), re.M))
        key = env.get("VALIDATION_AGENT_API_KEY") or env.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("No OpenAI key. Set VALIDATION_AGENT_API_KEY in .env.")
    return key


def transcribe(client, wav_path: pathlib.Path, model: str) -> str:
    with open(wav_path, "rb") as f:
        out = client.audio.transcriptions.create(model=model, file=f)
    return (out.text or "").strip()


def speak(client, text: str, voice: str, model: str, audio: AudioIO) -> None:
    """Synthesize one sentence to WAV and play it (blocking)."""
    resp = client.audio.speech.create(model=model, voice=voice, input=text, response_format="wav")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(resp.read())
        out = pathlib.Path(f.name)
    audio.play_wav(out)


def converse(client, args, audio: AudioIO) -> None:
    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("\n🎙️  Live conversation started — just start talking. (Ctrl+C to stop)\n")

    while True:
        # 1) Listen until you pause (records in chunks, ends on trailing silence).
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            in_path = pathlib.Path(f.name)
        try:
            audio.record_until_silence(
                in_path,
                silence_timeout=args.silence_timeout,
                speech_threshold=args.speech_threshold,
                max_seconds=args.max_seconds,
                max_wait_seconds=args.max_wait_seconds,
            )
        except TimeoutError:
            continue  # no speech yet; keep listening

        # 2) Transcribe.
        t = time.perf_counter()
        text = transcribe(client, in_path, args.asr_model)
        asr_sec = time.perf_counter() - t
        if not text:
            continue
        print(f"🧑 You ({asr_sec:.1f}s): {text}")
        history.append({"role": "user", "content": text})

        # 3) Stream the reply, speaking each sentence as soon as it completes.
        chunker = SentenceChunker(max_chars=args.chunk_chars)
        reply = ""
        first_audio_at = None
        t = time.perf_counter()
        stream = client.chat.completions.create(model=args.llm_model, messages=history, stream=True)
        print("🤖 Bot: ", end="", flush=True)
        for ev in stream:
            if not ev.choices:
                continue
            delta = ev.choices[0].delta.content
            if not delta:
                continue
            reply += delta
            print(delta, end="", flush=True)
            for sentence in chunker.push(delta):
                if first_audio_at is None:
                    first_audio_at = time.perf_counter() - t
                speak(client, sentence, args.voice, args.tts_model, audio)
        for sentence in chunker.flush():
            if first_audio_at is None:
                first_audio_at = time.perf_counter() - t
            speak(client, sentence, args.voice, args.tts_model, audio)

        print(f"\n   ⏱ ASR {asr_sec:.1f}s · first-reply-audio {first_audio_at or 0:.1f}s · "
              f"reply total {time.perf_counter() - t:.1f}s\n")
        history.append({"role": "assistant", "content": reply})

        # Keep the context window bounded.
        if len(history) > 1 + 2 * args.window:
            history = [history[0]] + history[-2 * args.window:]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Hands-free cloud voice conversation daemon")
    p.add_argument("--llm-model", default=os.getenv("VALIDATION_AGENT_MODEL", "gpt-4o-mini"))
    p.add_argument("--asr-model", default="gpt-4o-mini-transcribe")
    p.add_argument("--tts-model", default="gpt-4o-mini-tts")
    p.add_argument("--voice", default="alloy",
                   choices=["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"])
    p.add_argument("--sample-rate", type=int, default=16000)
    p.add_argument("--silence-timeout", type=float, default=1.0, help="Seconds of silence that ends your turn")
    p.add_argument("--speech-threshold", type=float, default=0.012, help="RMS threshold for speech (tune to your mic)")
    p.add_argument("--max-seconds", type=float, default=30.0, help="Max length of one utterance")
    p.add_argument("--max-wait-seconds", type=float, default=60.0, help="Max wait for speech before re-arming")
    p.add_argument("--chunk-chars", type=int, default=160, help="Speak after this many chars if no sentence end")
    p.add_argument("--window", type=int, default=10, help="Conversation memory in turns")
    return p


def main() -> None:
    args = build_parser().parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass

    from openai import OpenAI

    client = OpenAI(api_key=load_key())
    audio = AudioIO(sample_rate=args.sample_rate, playback=True)
    try:
        converse(client, args, audio)
    except KeyboardInterrupt:
        print("\n👋 Conversation ended.")


if __name__ == "__main__":
    main()
