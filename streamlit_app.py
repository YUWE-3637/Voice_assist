"""
Streamlit test bench for the multilingual Indian-language voice assistant.

End-to-end turn:  audio -> ASR (Whisper) -> LLM (OpenAI / echo / external)
                  -> sentence chunks -> code-switched TTS (Indic Parler) -> audio

The page reuses the pipeline's own modules (WhisperASR, CodeSwitchTTS,
SentenceChunker, PerformanceMonitor) without modifying them, serves synthesized
audio in the browser (no sounddevice), and reports per-stage latency so you can
compare model configurations.

Run:
    uv run streamlit run streamlit_app.py
"""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

# Load .env (HF_TOKEN, VALIDATION_AGENT_API_KEY, VALIDATION_AGENT_MODEL).
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional
    pass

import os
import threading

from performance_monitor import PerformanceMonitor
from text_chunker import SentenceChunker
from logging_config import get_logger, setup_logging

setup_logging()
log = get_logger(__name__)


OUTPUT_DIR = Path("pipeline_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
GREETING_DIR = OUTPUT_DIR / "cache"
GREETING_DIR.mkdir(parents=True, exist_ok=True)

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
SPEAKERS = ["Rohit", "Divya", "Karan", "Leela", "Maya", "Sita"]

# Default config the background warmer preloads at server start.
WARM_WHISPER = "small"
WARM_ATTN: str | None = None
WELCOME_TEXT = "Hello! I am your voice assistant. How can I help you today?"
FILLER_TEXT = "One moment, let me check that for you."


# ----------------------------------------------------------------------------
# Process-global model registry + background warmer
#
# Models are loaded ONCE per process and kept resident in memory, so the 4-min
# first load (mostly weight downloads + MPS kernel compile) happens in the
# background at startup instead of on the first click. A throwaway warm-up
# synth pre-compiles Metal kernels, and a welcome/filler line is pre-rendered
# so there is an instant spoken response available.
# ----------------------------------------------------------------------------

_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()
WARM = {"status": "starting", "ready": False, "error": None,
        "greeting_wav": None, "filler_wav": None}


def _get_asr(model_name: str, device: str | None):
    key = ("asr", model_name, device)
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
    from asr_engine import WhisperASR
    obj = WhisperASR(model_name=model_name, device=device or None)
    with _CACHE_LOCK:
        _CACHE[key] = obj
    return obj


def _get_tts(attn_implementation: str | None):
    key = ("tts", attn_implementation)
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
    from tts_adapter import CodeSwitchTTS
    obj = CodeSwitchTTS(attn_implementation=attn_implementation or None, output_dir=OUTPUT_DIR)
    with _CACHE_LOCK:
        _CACHE[key] = obj
    return obj


def _warm_up() -> None:
    try:
        WARM["status"] = f"Loading Whisper ({WARM_WHISPER})…"
        _get_asr(WARM_WHISPER, None)

        WARM["status"] = "Loading Indic Parler-TTS (downloads ~2GB on first run)…"
        tts = _get_tts(WARM_ATTN)

        WARM["status"] = "Warming up TTS (compiling MPS kernels)…"
        tts.synthesize("Hello.", index=0)  # throwaway pass kills first-inference penalty

        WARM["status"] = "Caching greeting + filler audio…"
        g_wav, _, _ = tts.synthesize(WELCOME_TEXT, index=9001)
        f_wav, _, _ = tts.synthesize(FILLER_TEXT, index=9002)
        WARM["greeting_wav"], WARM["filler_wav"] = str(g_wav), str(f_wav)

        WARM["ready"] = True
        WARM["status"] = "Ready ✅"
    except Exception as exc:  # surfaced in the UI banner
        log.exception("Background warmer failed")
        WARM["error"] = f"{type(exc).__name__}: {exc}"
        WARM["status"] = "Error ❌"


@st.cache_resource(show_spinner=False)
def start_warmer():
    """Start the background warmer exactly once per server process."""
    t = threading.Thread(target=_warm_up, name="model-warmer", daemon=True)
    t.start()
    return t


@st.cache_resource(show_spinner="Connecting OpenAI backend…")
def load_openai_llm(model: str, system_prompt: str):
    from openai_llm import OpenAIChat

    return OpenAIChat(model=model, system_prompt=system_prompt)


def get_echo_llm():
    from openai_llm import EchoLLM

    return EchoLLM()


def load_external_llm(model_key: str, window: int):
    from llm_adapter import VoiceAIEngine

    return VoiceAIEngine(model_key=model_key, window_size=window)


# ----------------------------------------------------------------------------
# Turn orchestration (no playback — audio is returned for browser rendering)
# ----------------------------------------------------------------------------

def merge_wavs(paths: list[Path], gap_s: float = 0.25) -> Path | None:
    import numpy as np
    import soundfile as sf

    if not paths:
        return None
    blocks: list = []
    sr = None
    for p in paths:
        audio, sr = sf.read(str(p), dtype="float32")
        blocks.append(audio)
        blocks.append(np.zeros(int(sr * gap_s), dtype="float32"))
    merged = np.concatenate(blocks[:-1]) if len(blocks) > 1 else blocks[0]
    out = OUTPUT_DIR / f"merged_{int(time.time())}.wav"
    sf.write(str(out), merged, sr)
    return out


def run_turn(asr, llm, tts, audio_path: Path, language: str | None, chunk_chars: int):
    """Run one ASR->LLM->TTS turn, returning transcript, reply, wavs, metrics."""
    monitor = PerformanceMonitor()
    monitor.mark_user_stopped_speaking()

    transcript, asr_sec, audio_duration = asr.transcribe(audio_path, language=language)
    monitor.set_asr(asr_sec, audio_duration)
    if not transcript:
        monitor.add_error("ASR returned an empty transcript.")
        monitor.finish()
        return "", "", [], monitor.metrics

    chunks_gen, llm_metrics = llm.stream_chat(transcript)
    chunker = SentenceChunker(max_chars=chunk_chars)
    response_text = ""
    wavs: list[Path] = []
    index = 0

    def synth(text: str):
        nonlocal index
        if not text.strip():
            return
        index += 1
        wav_path, synth_sec, adur = tts.synthesize(text, index=index)
        monitor.add_tts_chunk(synth_sec, adur)
        monitor.mark_first_playback()  # time-to-first-audio proxy
        wavs.append(Path(wav_path))

    for token in chunks_gen:
        response_text += token
        for tts_text in chunker.push(token):
            synth(tts_text)
    for tts_text in chunker.flush():
        synth(tts_text)

    monitor.set_llm(llm_metrics.get("ttft_sec"), llm_metrics.get("total_sec") or 0.0)
    monitor.finish()
    monitor.metrics.completion_tokens = llm_metrics.get("completion_tokens")
    return transcript, response_text, wavs, monitor.metrics


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------

st.set_page_config(page_title="Voice Pipeline Test Bench", page_icon="🎙️", layout="wide")
st.title("🎙️ Multilingual Voice Assistant — Test Bench")
st.caption("ASR → LLM → code-switched TTS, with per-stage latency telemetry.")

# Kick the background warmer once; models load while the page is interactive.
start_warmer()


@st.fragment(run_every="2s")
def warm_banner():
    if WARM["ready"]:
        st.success(
            f"✅ Models warm and resident in memory (Whisper `{WARM_WHISPER}` + Indic Parler-TTS). "
            "First click will be instant."
        )
        cols = st.columns([1, 1, 4])
        if WARM["greeting_wav"]:
            cols[0].caption("Cached greeting")
            cols[0].audio(WARM["greeting_wav"])
        if WARM["filler_wav"]:
            cols[1].caption("Cached filler")
            cols[1].audio(WARM["filler_wav"])
    elif WARM["error"]:
        st.error(f"Warm-up failed: {WARM['error']}")
    else:
        st.info(f"⏳ Warming models in the background — **{WARM['status']}** "
                "You can configure settings meanwhile; first run waits for this to finish.")


warm_banner()

if "runs" not in st.session_state:
    st.session_state.runs = []

with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("ASR — Whisper")
    whisper_model = st.selectbox("Model", WHISPER_MODELS, index=WHISPER_MODELS.index("small"))
    whisper_device = st.selectbox("Device", ["auto", "cpu", "cuda"], index=0)
    asr_language = st.text_input("Language hint (blank = auto)", value="")

    st.subheader("LLM")
    default_model = os.getenv("VALIDATION_AGENT_MODEL", "gpt-4o-mini")
    llm_backend = st.radio(
        "Backend",
        ["OpenAI", "Echo (ASR+TTS only)", "External VoiceAI_Pipeline2"],
        index=0,
        help="OpenAI uses VALIDATION_AGENT_API_KEY from .env. Echo skips the LLM "
        "to benchmark ASR+TTS. External requires the ../VoiceAI_Pipeline2 repo.",
    )
    openai_model = st.text_input("OpenAI model", value=default_model)
    system_prompt = st.text_area(
        "System prompt",
        value=(
            "You are a friendly voice assistant for Indian users. Reply in 1-3 "
            "short spoken sentences, mirroring the user's language and code-"
            "switching. Plain words only — no markdown, emojis, or stage directions."
        ),
        height=120,
    )
    external_model_key = st.selectbox("External model key", ["8b", "70b", "scout", "openai"], index=0)

    st.subheader("TTS — Indic Parler")
    speaker = st.selectbox("Speaker", SPEAKERS, index=0)
    description = st.text_area("Voice description (blank = default)", value="", height=70)
    segment_gap = st.slider("Segment gap (s)", 0.0, 0.5, 0.0, 0.02)
    crossfade_ms = st.slider("Crossfade (ms)", 0, 200, 80, 10)
    attn = st.selectbox("Attention impl", ["default", "eager", "flash_attention_2"], index=0)
    chunk_chars = st.slider("Max chars per TTS chunk", 80, 320, 220, 10)

st.subheader("1 · Provide input audio")
col_up, col_rec = st.columns(2)
with col_up:
    uploaded = st.file_uploader("Upload audio", type=["wav", "mp3", "m4a", "flac", "ogg"])
with col_rec:
    recorded = None
    if hasattr(st, "audio_input"):
        recorded = st.audio_input("…or record from mic")
    else:
        st.info("Upgrade Streamlit (≥1.31) to enable in-browser mic recording.")

audio_blob = recorded or uploaded
if audio_blob is not None:
    st.audio(audio_blob)

run = st.button("▶️ Run pipeline", type="primary", disabled=audio_blob is None)

if run and audio_blob is not None:
    suffix = Path(getattr(audio_blob, "name", "rec.wav")).suffix or ".wav"
    in_path = OUTPUT_DIR / f"input_{int(time.time())}{suffix}"
    in_path.write_bytes(audio_blob.getvalue())

    try:
        with st.spinner("Loading models (instant if already warm)…"):
            asr = _get_asr(whisper_model, None if whisper_device == "auto" else whisper_device)
            tts = _get_tts(None if attn == "default" else attn)
        # Per-run TTS params (cheap attributes — no model reload).
        tts.speaker = speaker
        tts.description = description or None
        tts.segment_gap = segment_gap
        tts.crossfade_ms = crossfade_ms

        if llm_backend == "OpenAI":
            llm = load_openai_llm(openai_model, system_prompt)
        elif llm_backend.startswith("Echo"):
            llm = get_echo_llm()
        else:
            llm = load_external_llm(external_model_key, 10)

        with st.spinner("Running ASR → LLM → TTS…"):
            transcript, reply, wavs, m = run_turn(
                asr, llm, tts, in_path,
                language=asr_language or None,
                chunk_chars=chunk_chars,
            )
    except Exception as exc:
        log.exception("Pipeline failed")
        st.error(f"Pipeline failed: {exc}")
        st.stop()

    st.subheader("2 · Results")
    c1, c2 = st.columns(2)
    c1.markdown("**Transcript (ASR)**")
    c1.write(transcript or "_[empty]_")
    c2.markdown("**Assistant reply (LLM)**")
    c2.write(reply or "_[empty]_")

    if m.errors:
        for e in m.errors:
            st.warning(e)

    if wavs:
        merged = merge_wavs(wavs)
        st.markdown("**Synthesized speech (TTS)**")
        if merged:
            st.audio(str(merged))
        with st.expander(f"Per-chunk audio ({len(wavs)} chunks)"):
            for i, w in enumerate(wavs, 1):
                st.caption(f"Chunk {i}: {w.name}")
                st.audio(str(w))

    st.subheader("3 · Latency telemetry")
    rtf_label = "faster than real-time ✅" if m.asr_rtf and m.asr_rtf < 1.0 else "slower ⚠️"
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("ASR time", f"{m.asr_time_sec:.2f}s", f"RTF {m.asr_rtf:.2f} · {rtf_label}")
    g2.metric("LLM TTFT", "n/a" if m.llm_ttft_sec is None else f"{m.llm_ttft_sec:.2f}s",
              f"total {m.llm_total_sec:.2f}s")
    g3.metric("TTS 1st chunk",
              "n/a" if m.tts_first_synthesis_sec is None else f"{m.tts_first_synthesis_sec:.2f}s",
              f"total {m.tts_total_synthesis_sec:.2f}s · {m.chunks_synthesized} chunks")
    g4.metric("End-to-end", f"{m.end_to_end_sec:.2f}s",
              "n/a" if m.playback_ttfb_sec is None else f"1st audio {m.playback_ttfb_sec:.2f}s")

    tok_per_s = None
    if m.completion_tokens and m.llm_total_sec:
        tok_per_s = m.completion_tokens / m.llm_total_sec

    st.session_state.runs.append({
        "whisper": whisper_model,
        "llm": openai_model if llm_backend == "OpenAI" else llm_backend,
        "speaker": speaker,
        "audio_s": round(m.audio_duration_sec, 2),
        "asr_s": round(m.asr_time_sec, 2),
        "asr_rtf": round(m.asr_rtf, 2),
        "llm_ttft_s": None if m.llm_ttft_sec is None else round(m.llm_ttft_sec, 2),
        "llm_total_s": round(m.llm_total_sec, 2),
        "llm_tok_s": None if tok_per_s is None else round(tok_per_s, 1),
        "tts_1st_s": None if m.tts_first_synthesis_sec is None else round(m.tts_first_synthesis_sec, 2),
        "tts_total_s": round(m.tts_total_synthesis_sec, 2),
        "ttfa_s": None if m.playback_ttfb_sec is None else round(m.playback_ttfb_sec, 2),
        "e2e_s": round(m.end_to_end_sec, 2),
    })

if st.session_state.runs:
    st.subheader("📊 Run history (compare configs)")
    st.dataframe(st.session_state.runs, use_container_width=True)
    if st.button("Clear history"):
        st.session_state.runs = []
        st.rerun()
