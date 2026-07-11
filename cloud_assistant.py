"""
Streaming voice chat assistant — 100% OpenAI cloud, no local models.

Runs immediately with just the OpenAI key in .env (VALIDATION_AGENT_API_KEY):
  speak or type  ->  transcribe (gpt-4o-mini-transcribe)
                 ->  chat reply STREAMED token-by-token (gpt-4o-mini)
                 ->  spoken back (gpt-4o-mini-tts)

This sidesteps the heavy local stack (Whisper + 2GB Indic Parler-TTS) entirely.
It is multilingual (handles Hindi / Tamil / Tanglish / English code-switching).
Per-turn latency is shown so you can benchmark the cloud path.

Run:
    uv run streamlit run cloud_assistant.py --server.port 8502
"""

from __future__ import annotations

import re
import time
import pathlib

import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import os
from openai import OpenAI

from logging_config import get_logger, setup_logging

setup_logging()
log = get_logger(__name__)


TTS_VOICES = ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"]
DEFAULT_SYSTEM = (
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


def _api_key() -> str | None:
    key = os.getenv("VALIDATION_AGENT_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not key and pathlib.Path(".env").exists():
        env = dict(re.findall(r"^(\w+)=(.*)$", pathlib.Path(".env").read_text(), re.M))
        key = env.get("VALIDATION_AGENT_API_KEY") or env.get("OPENAI_API_KEY")
    return key


@st.cache_resource
def get_client() -> OpenAI:
    return OpenAI(api_key=_api_key())


def transcribe(client: OpenAI, audio_bytes: bytes, model: str) -> tuple[str, float]:
    tmp = pathlib.Path("/tmp/cloud_in.wav")
    tmp.write_bytes(audio_bytes)
    t = time.perf_counter()
    with open(tmp, "rb") as f:
        out = client.audio.transcriptions.create(model=model, file=f)
    return out.text.strip(), time.perf_counter() - t


def synthesize(client: OpenAI, text: str, voice: str, model: str) -> tuple[bytes, float]:
    t = time.perf_counter()
    resp = client.audio.speech.create(model=model, voice=voice, input=text, response_format="mp3")
    return resp.read(), time.perf_counter() - t


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------

st.set_page_config(page_title="Cloud Voice Assistant", page_icon="💬", layout="centered")
st.title("💬 Streaming Voice Chat Assistant")
st.caption("OpenAI cloud: transcribe → streamed reply → spoken. No local models.")

if not _api_key():
    st.error("No OpenAI key found. Set VALIDATION_AGENT_API_KEY in .env.")
    st.stop()

client = get_client()

with st.sidebar:
    st.header("⚙️ Settings")
    llm_model = st.text_input("Chat model", value=os.getenv("VALIDATION_AGENT_MODEL", "gpt-4o-mini"))
    asr_model = st.selectbox("Transcribe model", ["gpt-4o-mini-transcribe", "whisper-1"], index=0)
    tts_model = st.selectbox("TTS model", ["gpt-4o-mini-tts", "tts-1", "tts-1-hd"], index=0)
    voice = st.selectbox("Voice", TTS_VOICES, index=0)
    speak_replies = st.toggle("Speak replies (TTS)", value=True)
    autoplay = st.toggle("Auto-play reply audio", value=True)
    system_prompt = st.text_area("System prompt", value=DEFAULT_SYSTEM, height=140)
    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {role, content, audio?, meta?}

# Replay existing conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/mp3")
        if msg.get("meta"):
            st.caption(msg["meta"])

# Inputs: voice (record) + text
audio_in = st.audio_input("🎤 Speak") if hasattr(st, "audio_input") else None
typed = st.chat_input("Type a message…")

user_text = None
asr_sec = 0.0
if audio_in is not None and audio_in.getvalue() != st.session_state.get("_last_audio"):
    st.session_state["_last_audio"] = audio_in.getvalue()
    with st.spinner("Transcribing…"):
        user_text, asr_sec = transcribe(client, audio_in.getvalue(), asr_model)
elif typed:
    user_text = typed

if user_text:
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    # Build the message list for the model from the running history.
    api_messages = [{"role": "system", "content": system_prompt}]
    api_messages += [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    timing = {"ttft": None, "t0": time.perf_counter()}

    def token_stream():
        stream = client.chat.completions.create(model=llm_model, messages=api_messages, stream=True)
        for ev in stream:
            if not ev.choices:
                continue
            delta = ev.choices[0].delta.content
            if delta:
                if timing["ttft"] is None:
                    timing["ttft"] = time.perf_counter() - timing["t0"]
                yield delta

    with st.chat_message("assistant"):
        reply = st.write_stream(token_stream())
        llm_total = time.perf_counter() - timing["t0"]

        audio_bytes = None
        tts_sec = 0.0
        if speak_replies and reply.strip():
            with st.spinner("Synthesizing voice…"):
                audio_bytes, tts_sec = synthesize(client, reply, voice, tts_model)
            st.audio(audio_bytes, format="audio/mp3", autoplay=autoplay)

        meta = (
            f"⏱ ASR {asr_sec:.2f}s · LLM TTFT {timing['ttft'] or 0:.2f}s / total "
            f"{llm_total:.2f}s · TTS {tts_sec:.2f}s · "
            f"end-to-end {asr_sec + llm_total + tts_sec:.2f}s"
        )
        st.caption(meta)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "audio": audio_bytes, "meta": meta}
    )
