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
from typing import Callable, Optional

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
from segmenter_v3 import detect_lang
from code_switch_tts_v3 import load_speakers_registry, FALLBACK_LANG, FALLBACK_GENDER
from indic_transliteration import get_transliterator
from lang_router import build_routing_hint
from system_prompts import build_system_prompt, REGISTER_MODERN, REGISTER_FORMAL

setup_logging()
log = get_logger(__name__)


OUTPUT_DIR = Path("pipeline_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# Role-sorted subdirs: user input -> input/, synthesized TTS -> output/.
INPUT_DIR = OUTPUT_DIR / "input"
TTS_OUT_DIR = OUTPUT_DIR / "output"
INPUT_DIR.mkdir(parents=True, exist_ok=True)
TTS_OUT_DIR.mkdir(parents=True, exist_ok=True)
GREETING_DIR = OUTPUT_DIR / "cache"
GREETING_DIR.mkdir(parents=True, exist_ok=True)

WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3"]
GENDERS = ["female", "male"]
SPEAKER_MODES = ["Gender-based", "Voice-based (named speaker)"]
CODE_SWITCH_VOICE_MODES = ["unified", "per-language"]
REGISTER_LABELS = ["Modern / Conversational (பேச்சு வழக்கு)", "Formal / Bookish (எழுத்து வழக்கு)"]


def named_speaker_options() -> list[str]:
    """All named speakers from speakers.json, as 'Name (lang, gender)' labels.

    Built from the registry so speakers.json stays the single source of truth.
    """
    registry = load_speakers_registry()
    opts: list[str] = []
    for lang, genders in registry.items():
        for gender, entry in genders.items():
            opts.append(f"{entry['name']} ({lang}, {gender})")
    return sorted(opts)


# Default config the background warmer preloads at server start.
WARM_WHISPER = "small"
WARM_ATTN: str | None = None
WELCOME_TEXT = "Hello! I am your voice assistant. How can I help you today?"


def _default_filler_text() -> str:
    """Warm-up filler, sourced from the shared fillers.json (single source of
    truth) rather than a hardcoded English string. The English variant is used
    here since this app warms up before any language is known; the live app plays
    the per-language native fillers per turn."""
    try:
        import json
        from pathlib import Path
        data = json.load(open(Path(__file__).resolve().parent / "fillers.json", encoding="utf-8"))
        return data["en"][0]
    except Exception:
        return "One moment please."


FILLER_TEXT = _default_filler_text()

# Stage labels shown in the live status indicator, in pipeline order.
STAGE_LISTENING = "Listening"
STAGE_TRANSCRIBING = "Transcribing"
STAGE_THINKING = "Thinking"
STAGE_SPEAKING = "Speaking"
STAGE_DONE = "Done"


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


def _asr_allowed_languages() -> set[str]:
    """Languages Whisper's auto-detect is constrained to.

    Derived from speakers.json (the languages this app can actually voice)
    rather than a second hardcoded list, so they can't drift out of sync.
    Constraining detection matters: unconstrained, Whisper can transcribe
    spoken Hindi using Urdu script (the two are phonetically close and Whisper
    supports both as separate language/script codes) — restricting the
    candidate set to what we actually support forces the correct one.
    """
    return set(load_speakers_registry().keys())


def _get_asr(model_name: str, device: str | None):
    key = ("asr", model_name, device)
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
    from asr_engine import WhisperASR
    obj = WhisperASR(model_name=model_name, device=device or None, allowed_languages=_asr_allowed_languages())
    with _CACHE_LOCK:
        _CACHE[key] = obj
    return obj


def _get_tts(attn_implementation: str | None):
    key = ("tts", attn_implementation)
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
    from tts_adapter import CodeSwitchTTS
    obj = CodeSwitchTTS(attn_implementation=attn_implementation or None, output_dir=TTS_OUT_DIR)
    with _CACHE_LOCK:
        _CACHE[key] = obj
    return obj


def _warm_up() -> None:
    try:
        WARM["status"] = f"Loading Whisper ({WARM_WHISPER})…"
        _get_asr(WARM_WHISPER, None)

        WARM["status"] = "Loading Indic Parler-TTS (downloads ~4GB on first run)…"
        tts = _get_tts(WARM_ATTN)

        WARM["status"] = "Warming up TTS (compiling kernels)…"
        tts.synthesize("Hello.", index=0)  # throwaway pass kills first-inference penalty

        WARM["status"] = "Caching greeting + filler audio…"
        g_wav, _, _ = tts.synthesize(WELCOME_TEXT, index=9001)
        f_wav, _, _ = tts.synthesize(FILLER_TEXT, index=9002)
        WARM["greeting_wav"], WARM["filler_wav"] = str(g_wav), str(f_wav)

        WARM["ready"] = True
        WARM["status"] = "Ready"
    except Exception as exc:  # surfaced in the UI banner
        log.exception("Background warmer failed")
        WARM["error"] = f"{type(exc).__name__}: {exc}"
        WARM["status"] = "Error"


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


@st.cache_resource(show_spinner="Connecting Groq backend…")
def load_groq_llm(model: str, system_prompt: str):
    from groq_llm import GroqChat

    return GroqChat(model=model, system_prompt=system_prompt)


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
    out = TTS_OUT_DIR / f"merged_{int(time.time())}.wav"
    sf.write(str(out), merged, sr)
    return out


def resolve_display_speaker(
    text: str, gender: str, speaker_name: str | None = None
) -> tuple[str, str, str, bool]:
    """Best-effort (language, speaker name, actual gender, fell_back) the TTS
    engine will use for `text`.

    In VOICE mode (`speaker_name` set) that one named speaker narrates the
    whole reply, so we show it directly with the language/gender it was
    trained for. In GENDER mode this is a single approximation (primary
    detected language of the whole reply) — synthesis itself resolves
    per-segment for code-switched text. Returns the ACTUAL gender used: a
    language with no speaker for the requested gender falls back to the
    English female speaker.
    """
    registry = load_speakers_registry()

    if speaker_name:
        for slang, genders in registry.items():
            for sgender, entry in genders.items():
                if entry["name"] == speaker_name:
                    return slang, entry["name"], sgender, False
        # Named speaker not found — fall through to gender resolution below.

    lang = detect_lang(text) if text else FALLBACK_LANG
    entry = registry.get(lang, {}).get(gender)
    if entry is not None:
        return lang, entry["name"], gender, False
    entry = registry.get(FALLBACK_LANG, {}).get(FALLBACK_GENDER)
    if entry is not None:
        return FALLBACK_LANG, entry["name"], FALLBACK_GENDER, True
    return lang, "unknown", gender, True


def run_turn(
    asr, llm, tts, audio_path: Path, language: str | None, chunk_chars: int,
    status_cb: Optional[Callable[[str], None]] = None,
):
    """Run one ASR->LLM->TTS turn, returning transcript, reply, wavs, metrics."""
    monitor = PerformanceMonitor()
    monitor.mark_user_stopped_speaking()

    def stage(label: str) -> None:
        if status_cb:
            status_cb(label)

    stage(STAGE_TRANSCRIBING)
    transcript, asr_sec, audio_duration = asr.transcribe(audio_path, language=language)
    monitor.set_asr(asr_sec, audio_duration)
    if not transcript:
        monitor.add_error("ASR returned an empty transcript — no speech detected in the recording.")
        monitor.finish()
        return "", "", [], monitor.metrics

    stage(STAGE_THINKING)
    # Multi-language routing: if the user asked for different topics in
    # different languages, hint the LLM to answer each in its requested
    # language (see lang_router). None for ordinary single-language turns.
    # Routing hint uses the ORIGINAL transcript (spoken language names would be
    # obscured by transliteration); Bridge A then cleans romanized input to
    # native script before it reaches the LLM.
    routing_hint = build_routing_hint(transcript)
    transliterator = get_transliterator()
    llm_input = transliterator.normalize_for_llm(transcript)
    chunks_gen, llm_metrics = llm.stream_chat(llm_input, routing_hint=routing_hint)
    chunker = SentenceChunker(max_chars=chunk_chars)
    response_text = ""
    wavs: list[Path] = []
    index = 0
    spoken_yet = False

    def synth(text: str):
        nonlocal index, spoken_yet
        if not text.strip():
            return
        # Bridge B: flatten mixed-script LLM output to one native script so the
        # TTS front-end never switches scripts mid-utterance (stuttering).
        text = transliterator.normalize_for_tts(text)
        if not spoken_yet:
            stage(STAGE_SPEAKING)
            spoken_yet = True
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
    stage(STAGE_DONE)
    return transcript, response_text, wavs, monitor.metrics


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------

st.set_page_config(page_title="Voice Pipeline Test Bench", page_icon="🎙️", layout="wide")
st.title("🎙️ Multilingual Voice Assistant — Test Bench")
st.caption("ASR → LLM → code-switched TTS, with per-stage latency telemetry and live status.")

# Kick the background warmer once; models load while the page is interactive.
start_warmer()


@st.fragment(run_every="2s")
def warm_banner():
    if WARM["ready"]:
        st.success(
            f"Models warm and resident in memory (Whisper `{WARM_WHISPER}` + Indic Parler-TTS). "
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
        st.info(f"Warming models in the background — **{WARM['status']}** "
                "You can configure settings meanwhile; first run waits for this to finish.")


warm_banner()

if "conversation" not in st.session_state:
    st.session_state.conversation = []  # per-turn chat history (transcript/reply/voice used)
if "runs" not in st.session_state:
    st.session_state.runs = []  # latency comparison table, one row per run

with st.sidebar:
    st.header("Configuration")

    with st.expander("Microphone / ASR — Whisper", expanded=True):
        whisper_model = st.selectbox(
            "Model size", WHISPER_MODELS, index=WHISPER_MODELS.index("small"),
            help="Bigger models are more accurate but slower. `small` is a good "
                 "balance for real-time use; use `large-v3` for best accuracy.",
        )
        whisper_device = st.selectbox(
            "Device", ["auto", "cpu", "cuda"], index=0,
            help="`auto` picks CUDA if a GPU is available, otherwise CPU. Whisper "
                 "runs on either — CPU is just slower.",
        )
        asr_language = st.text_input(
            "Language hint", value="",
            help="Optional ISO code (e.g. en, hi, ta) to skip language "
                 "auto-detection. Leave blank to auto-detect.",
            placeholder="blank = auto-detect",
        )

    with st.expander("Brain — LLM", expanded=True):
        default_model = os.getenv("VALIDATION_AGENT_MODEL", "gpt-4o-mini")
        llm_backend = st.radio(
            "Backend",
            ["OpenAI", "Groq", "Echo (ASR+TTS only)", "External VoiceAI_Pipeline2"],
            index=0,
            help="OpenAI uses VALIDATION_AGENT_API_KEY from .env — the default, "
                 "recommended choice. Groq uses OPEN_SOURCE_VALIDATION_AGENT_API_KEY "
                 "(or GROQ_API_KEY) — fast and self-contained, no sibling repo "
                 "needed. Echo skips the LLM entirely, replying with the "
                 "transcript verbatim, to benchmark ASR+TTS in isolation. "
                 "External requires a sibling ../VoiceAI_Pipeline2 checkout — "
                 "only pick this if you have that repo; otherwise it will fail.",
        )
        if llm_backend == "Groq" and not (
            os.getenv("OPEN_SOURCE_VALIDATION_AGENT_API_KEY") or os.getenv("GROQ_API_KEY")
        ):
            st.warning(
                "No Groq key found. Set OPEN_SOURCE_VALIDATION_AGENT_API_KEY "
                "(or GROQ_API_KEY) in .env — this backend will fail otherwise."
            )
        if llm_backend == "External VoiceAI_Pipeline2":
            from pathlib import Path as _P
            if not (_P(__file__).resolve().parents[1] / "VoiceAI_Pipeline2").exists():
                st.warning(
                    "../VoiceAI_Pipeline2 was not found next to this project. "
                    "This backend will fail — pick OpenAI, Groq, or Echo instead."
                )
        openai_model = st.text_input(
            "OpenAI model", value=default_model,
            help="Any OpenAI chat-completions model id, e.g. gpt-4o-mini, gpt-4o. "
                 "Only used when Backend is OpenAI.",
        )
        groq_model = st.selectbox(
            "Groq model", ["70b", "8b", "scout"], index=0,
            help="70b = llama-3.3-70b-versatile (best quality). "
                 "8b = llama-3.1-8b-instant (fastest). "
                 "scout = meta-llama/llama-4-scout-17b-16e-instruct. "
                 "Only used when Backend is Groq.",
        )
        register_label = st.radio(
            "Tamil register", REGISTER_LABELS, key="register",
            help="Modern / Conversational (பேச்சு வழக்கு): natural everyday "
                 "spoken Tamil with English loanwords, colloquial and friendly "
                 "— the default. Formal / Bookish (எழுத்து வழக்கு): literary "
                 "written Tamil, proper native vocabulary, respectful complete "
                 "sentences. Applies to whatever language the reply is in; Tamil "
                 "is the primary target.",
        )
        register = REGISTER_MODERN if register_label.startswith("Modern") else REGISTER_FORMAL
        prompt_override = st.text_area(
            "System prompt override (advanced)",
            value="",
            height=90,
            help="Leave blank to use the register-based prompt above. Any text "
                 "here fully replaces the system prompt for this session.",
        )
        # The register selects the actual system prompt unless explicitly overridden.
        system_prompt = prompt_override.strip() or build_system_prompt(register)
        external_model_key = st.selectbox(
            "External model key", ["8b", "70b", "scout", "openai"], index=0,
            help="Only used when Backend is External VoiceAI_Pipeline2.",
        )

    with st.expander("Voice — Indic Parler TTS", expanded=True):
        speaker_mode = st.radio(
            "Speaker selection", SPEAKER_MODES, key="speaker_mode",
            help="Gender-based: pick male/female and the right named speaker "
                 "per language is resolved automatically from speakers.json. "
                 "Voice-based: pick one specific named speaker, used for the "
                 "whole reply regardless of language.",
        )
        gender = "female"
        speaker_name = None
        if speaker_mode == "Gender-based":
            gender = st.radio(
                "Voice gender", GENDERS, index=0, horizontal=True, key="voice_gender",
                help="The matching named speaker for each detected language is "
                     "resolved automatically from speakers.json — applies across "
                     "the whole session, even when the reply code-switches "
                     "languages mid-sentence.",
            )
        else:
            picked = st.selectbox(
                "Named speaker", named_speaker_options(), key="named_speaker",
                help="One specific speaker from speakers.json, used for the "
                     "entire reply. The label shows (language, gender) that "
                     "speaker was trained for.",
            )
            speaker_name = picked.split(" (")[0]  # extract the bare name
        code_switch_voice_mode = st.selectbox(
            "Code-switch voice mode", CODE_SWITCH_VOICE_MODES, index=0,
            key="code_switch_voice_mode",
            help="unified (default): inline English words inside a native "
                 "sentence are spoken by the surrounding language's voice — no "
                 "jarring mid-sentence voice switch. per-language: every "
                 "language run uses its own language's voice. (Gender mode only; "
                 "voice mode already uses one voice throughout.)",
        )
        description = st.text_area(
            "Voice description override", value="", height=70,
            help="Advanced: a full Parler-TTS style description (accent, tone, "
                 "pacing). Overrides both speaker selection modes for every "
                 "segment when non-empty. Leave blank to use the selection above.",
        )
        segment_gap = st.slider(
            "Segment gap (s)", 0.0, 0.5, 0.0, 0.02,
            help="Silence inserted between mid-sentence language switches.",
        )
        crossfade_ms = st.slider(
            "Crossfade (ms)", 0, 200, 80, 10,
            help="Blends the audio at zero-gap language switches instead of a "
                 "hard cut, so code-switching sounds less abrupt.",
        )
        attn = st.selectbox(
            "Attention backend", ["default", "eager", "flash_attention_2"], index=0,
            help="`default` auto-picks the fastest backend available and falls "
                 "back gracefully. Only force flash_attention_2 if you've "
                 "confirmed it's installed — otherwise this will error.",
        )
        chunk_chars = st.slider(
            "Max chars per TTS chunk", 80, 320, 220, 10,
            help="How much LLM text accumulates before a TTS chunk is spoken. "
                 "Smaller = TTS starts sooner but sounds choppier.",
        )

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
    in_path = INPUT_DIR / f"input_{int(time.time())}{suffix}"
    in_path.write_bytes(audio_blob.getvalue())

    status_box = st.status(f"{STAGE_LISTENING} — audio captured", expanded=True)

    def report_stage(label: str) -> None:
        status_box.update(label=label, state="running")

    try:
        with st.spinner("Loading models (instant if already warm)…"):
            asr = _get_asr(whisper_model, None if whisper_device == "auto" else whisper_device)
            tts = _get_tts(None if attn == "default" else attn)
        # Per-run TTS params (cheap attributes — no model reload).
        tts.gender = gender
        tts.speaker_name = speaker_name
        tts.code_switch_voice_mode = code_switch_voice_mode
        tts.description = description or None
        tts.segment_gap = segment_gap
        tts.crossfade_ms = crossfade_ms

        if llm_backend == "OpenAI":
            llm = load_openai_llm(openai_model, system_prompt)
        elif llm_backend == "Groq":
            llm = load_groq_llm(groq_model, system_prompt)
        elif llm_backend.startswith("Echo"):
            llm = get_echo_llm()
        else:
            llm = load_external_llm(external_model_key, 10)

        transcript, reply, wavs, m = run_turn(
            asr, llm, tts, in_path,
            language=asr_language or None,
            chunk_chars=chunk_chars,
            status_cb=report_stage,
        )
        status_box.update(label=STAGE_DONE, state="complete", expanded=False)
    except FileNotFoundError as exc:
        status_box.update(label="Failed", state="error")
        st.error(
            "Couldn't find a required file or model checkpoint. If you selected "
            "External VoiceAI_Pipeline2, that sibling repo is missing — pick "
            "OpenAI or Echo instead."
        )
        log.exception("Pipeline failed: missing file")
        st.stop()
    except Exception as exc:
        status_box.update(label="Failed", state="error")
        st.error(
            "Something went wrong running the pipeline. The full error has been "
            "logged to the server console for debugging."
        )
        with st.expander("Technical details"):
            st.code(f"{type(exc).__name__}: {exc}")
        log.exception("Pipeline failed")
        st.stop()

    st.subheader("2 · Results")
    c1, c2 = st.columns(2)
    c1.markdown("**Transcript (ASR)**")
    c1.write(transcript or "_[empty — no speech detected]_")
    c2.markdown("**Assistant reply (LLM)**")
    c2.write(reply or "_[empty]_")

    if m.errors:
        for e in m.errors:
            st.warning(e)

    turn_lang, turn_speaker, turn_actual_gender, turn_fell_back = (None, None, gender, False)
    if wavs:
        turn_lang, turn_speaker, turn_actual_gender, turn_fell_back = resolve_display_speaker(
            reply, gender, speaker_name=speaker_name)
        merged = merge_wavs(wavs)
        voice_line = f"**Synthesized speech (TTS)** — voice: `{turn_speaker}` ({turn_lang}, {turn_actual_gender})"
        if turn_fell_back:
            voice_line += f" — *no {gender} speaker for this language, fell back to English {turn_actual_gender}*"
        st.markdown(voice_line)
        if merged:
            st.audio(str(merged))
        with st.expander(f"Per-chunk audio ({len(wavs)} chunks)"):
            for i, w in enumerate(wavs, 1):
                st.caption(f"Chunk {i}: {w.name}")
                st.audio(str(w))

    st.subheader("3 · Latency telemetry")
    rtf_label = "faster than real-time" if m.asr_rtf and m.asr_rtf < 1.0 else "slower"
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

    st.session_state.conversation.append({
        "time": time.strftime("%H:%M:%S"),
        "transcript": transcript,
        "reply": reply,
        "gender": gender,
        "actual_gender": turn_actual_gender,
        "fell_back": turn_fell_back,
        "lang": turn_lang,
        "speaker": turn_speaker,
        "e2e_s": round(m.end_to_end_sec, 2),
    })

    st.session_state.runs.append({
        "whisper": whisper_model,
        "llm": openai_model if llm_backend == "OpenAI" else (
            f"groq/{groq_model}" if llm_backend == "Groq" else llm_backend
        ),
        "gender": gender,
        "voice": turn_speaker,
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

if st.session_state.conversation:
    st.subheader("Conversation history")
    for turn in reversed(st.session_state.conversation):
        if turn["speaker"]:
            voice_note = f"{turn['speaker']} · {turn['lang']}, {turn['actual_gender']}"
            if turn.get("fell_back"):
                voice_note += f" (requested {turn['gender']}, no match — fell back)"
        else:
            voice_note = "n/a"
        with st.expander(f"{turn['time']} — {turn['transcript'][:60] or '[no speech]'}", expanded=False):
            st.markdown(f"**You said:** {turn['transcript'] or '_[empty]_'}")
            st.markdown(f"**Assistant:** {turn['reply'] or '_[empty]_'}")
            st.caption(f"Voice used: {voice_note} · {turn['e2e_s']}s end-to-end")
    if st.button("Clear conversation history"):
        st.session_state.conversation = []
        st.rerun()

if st.session_state.runs:
    st.subheader("Run history (compare configs)")
    st.dataframe(st.session_state.runs, width="stretch")
    if st.button("Clear run history"):
        st.session_state.runs = []
        st.rerun()
