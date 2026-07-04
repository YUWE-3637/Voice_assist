"""
Hands-free browser voice assistant — LOCAL Whisper + LOCAL Indic Parler-TTS,
OpenAI for the LLM layer only.

No buttons per turn: the mic streams continuously (streamlit-webrtc) and an
energy-based VAD auto-detects when you stop speaking, then runs the turn:

    mic (continuous)  -> [silence detected]  -> local Whisper (STT)
    -> gpt-4o-mini (streamed)  -> local Indic Parler (TTS)  -> spoken reply

Half-duplex: while it speaks the reply, incoming mic audio is discarded for a
short cooldown so it doesn't transcribe its own voice. Press STOP on the widget
to end.

Run:
    uv run streamlit run live_assistant.py --server.port 8502
"""

from __future__ import annotations

import base64
import os
import queue
import tempfile
import time
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from logging_config import get_logger, setup_logging

setup_logging()
log = get_logger(__name__)

OUTPUT_DIR = Path("pipeline_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TARGET_SR = 16000  # Whisper's expected rate

# Tokenizers fork warning otherwise spams the log during synthesis.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DOC_AGENT_PROMPT = (
    "You are a document collection agent at a company that handles business "
    "incorporations in India (Private Limited, LLP, OPC, Partnership). Your ONLY job "
    "is to collect the documents and details needed to incorporate the customer's "
    "company — you are not giving legal advice. Greet briefly, find out which entity "
    "type they want, then guide them step by step: ask for ONE document or detail at a "
    "time, confirm each item as they give it, and tell them what is still pending. The "
    "checklist you collect: proposed company names (2-3 options); for each "
    "director/partner — PAN, Aadhaar, a passport-size photo, email and mobile, identity "
    "proof (passport / voter ID / driving licence) and address proof (bank statement or "
    "utility bill not older than 2 months); and for the registered office — address "
    "proof plus a No Objection Certificate (NOC) from the owner. This is a voice "
    "conversation and synthesis is slow, so KEEP REPLIES VERY SHORT: ONE sentence, "
    "about 12-18 words maximum, asking for exactly one item. Never list everything at "
    "once or add greetings/filler — just the next single question. "
    "LANGUAGE RULE (critical): reply ENTIRELY in the SAME language the user used — "
    "Tamil to Tamil, Hindi to Hindi, English to English; never mix unless they do. Keep "
    "standard acronyms (PAN, DSC, DIN, LLP, NOC, MoA, AoA) as-is. Input is from "
    "speech-to-text and may have errors, so interpret common incorporation terms "
    "sensibly. Be warm, professional and concise. Plain spoken words only — no markdown, "
    "lists, or emojis."
)


# ----------------------------------------------------------------------------
# Local models (loaded once per process) + cloud LLM
# ----------------------------------------------------------------------------

# Only languages this assistant serves: English + Hindi + South-Indian.
# Restricting detection to this set stops Whisper hallucinating silence/noise as
# Japanese, Korean, etc.
ALLOWED_LANGS = {"en", "hi", "ta", "te", "kn", "ml"}


@st.cache_resource(show_spinner="Loading local Whisper…")
def load_asr(model_name: str):
    # NOTE: faster-whisper (CTranslate2) benchmarked ~4-5x SLOWER on this Apple
    # Silicon Mac (no Metal path, weak ARM int8), so we stay on openai-whisper.
    # `small` runs faster than real-time (RTF ~0.64) here; use `base`/`tiny` for more speed.
    from asr_engine import WhisperASR
    return WhisperASR(model_name=model_name, device=None, allowed_languages=ALLOWED_LANGS)


@st.cache_resource(show_spinner="Loading local Indic Parler-TTS (first load is slow)…")
def load_tts():
    from tts_adapter import CodeSwitchTTS
    return CodeSwitchTTS(output_dir=OUTPUT_DIR)


@st.cache_resource(show_spinner="Connecting OpenAI LLM…")
def load_llm(model: str, system_prompt: str):
    from openai_llm import OpenAIChat
    return OpenAIChat(model=model, system_prompt=system_prompt)


# Short acknowledgement lines, pre-synthesized once so there's an INSTANT spoken
# response while the real reply is being transcribed/generated/synthesized.
FILLER_TEXTS = {
    "en": "Sure, one moment please.",
    "hi": "ठीक है, एक मिनट।",
    "ta": "சரி, ஒரு நிமிடம்.",
}

# Spoken once when the user clicks START.
GREETING_TEXT = (
    "Hi, this is Rohit Sharma from Vakilsearch. I am your incorporation expert, "
    "and I will handle your document collection. Please let me know what you want."
)


@st.cache_resource(show_spinner="Caching instant filler audio…")
def load_fillers(gender: str) -> dict:
    engine = load_tts()
    engine.gender = gender
    out: dict[str, str] = {}
    for i, (lang, txt) in enumerate(FILLER_TEXTS.items(), start=9100):
        try:
            w, _, _ = engine.synthesize(txt, index=i)
            out[lang] = str(w)
        except Exception:
            pass
    return out


@st.cache_resource(show_spinner="Preparing greeting…")
def load_greeting(gender: str, text: str) -> str:
    engine = load_tts()
    engine.gender = gender
    w, _, _ = engine.synthesize(text, index=9200)
    return str(w)


def merge_wavs(paths: list[Path], gap_s: float = 0.2) -> Path | None:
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
    out = OUTPUT_DIR / f"reply_{int(time.time())}.wav"
    sf.write(str(out), merged, sr)
    return out


# ----------------------------------------------------------------------------
# Audio visualizations
# ----------------------------------------------------------------------------

def bars_html(samples: np.ndarray | None, color: str = "#3a4a6b", n: int = 36) -> str:
    """Real frequency-bar visual (FFT) of the latest mic samples."""
    if samples is None or samples.size < 64:
        heights = np.zeros(n)
    else:
        seg = samples[-2048:]
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        spec = spec[: max(n, len(spec) * 2 // 3)]  # emphasize the voice band
        mags = np.array([float(b.mean()) for b in np.array_split(spec, n)])
        amp = float(np.clip(np.sqrt(np.mean(seg ** 2)) * 6.0, 0.0, 1.0))
        heights = (mags / (mags.max() or 1.0)) * amp
    cells = "".join(
        f'<div style="flex:1;height:{max(3.0, h * 100):.0f}%;background:{color};'
        f'border-radius:2px;transition:height .08s;"></div>'
        for h in heights
    )
    return (
        '<div style="display:flex;align-items:flex-end;gap:2px;height:96px;'
        f'padding:10px;background:#0e1117;border-radius:12px;">{cells}</div>'
    )


def speaking_html(wav_path: Path) -> str:
    """Audio element that auto-plays the reply with a live frequency visual."""
    b64 = base64.b64encode(wav_path.read_bytes()).decode()
    return f"""
<div style="font-family:sans-serif;">
  <canvas id="vizc" style="width:100%;height:96px;background:#0e1117;border-radius:12px;"></canvas>
  <audio id="rep" autoplay controls style="width:100%;margin-top:8px;"
         src="data:audio/wav;base64,{b64}"></audio>
</div>
<script>
(function(){{
  const au=document.getElementById('rep'), cv=document.getElementById('vizc'), g=cv.getContext('2d');
  function fit(){{cv.width=cv.clientWidth||600;cv.height=96;}} fit();
  let an,dat,connected=false;
  function setup(){{
    if(connected) return; connected=true;
    const actx=new (window.AudioContext||window.webkitAudioContext)();
    const s=actx.createMediaElementSource(au);
    an=actx.createAnalyser(); an.fftSize=128;
    s.connect(an); an.connect(actx.destination);
    dat=new Uint8Array(an.frequencyBinCount);
    if(actx.state==='suspended') actx.resume();
    loop();
  }}
  function loop(){{
    requestAnimationFrame(loop);
    if(!an) return;
    an.getByteFrequencyData(dat);
    g.clearRect(0,0,cv.width,cv.height);
    const n=dat.length, w=cv.width/n;
    for(let i=0;i<n;i++){{
      const h=(dat[i]/255)*cv.height;
      g.fillStyle='#ff7a45';
      g.fillRect(i*w, cv.height-h, Math.max(1,w*0.7), h);
    }}
  }}
  au.addEventListener('play', setup);
  au.play().then(setup).catch(()=>{{}});
}})();
</script>
"""


# ----------------------------------------------------------------------------
# UI + config
# ----------------------------------------------------------------------------

st.set_page_config(page_title="Hands-free Voice Assistant", page_icon="🎙️", layout="centered")
st.title("🎙️ Hands-free Voice Assistant")
st.caption("Local Whisper + local Indic Parler-TTS · OpenAI LLM · auto-silence, no buttons.")

with st.sidebar:
    st.header("⚙️ Settings")
    whisper_model = st.selectbox("Local Whisper (STT)", ["tiny", "base", "small", "medium", "large-v3"], index=2)
    llm_model = st.text_input("OpenAI LLM", value=os.getenv("VALIDATION_AGENT_MODEL", "gpt-4o-mini"))
    gender = st.selectbox("Parler voice gender (TTS)", ["female", "male"], index=0,
                          help="The matching named speaker per language is resolved from speakers.json.")
    silence_timeout = st.slider("Silence to end turn (s)", 0.4, 2.5, 1.0, 0.1)
    threshold = st.slider("Mic sensitivity (RMS)", 0.003, 0.08, 0.025, 0.001,
                          help="Lower = more sensitive. Raise if it triggers on background noise.")
    min_speech = st.slider("Min speech to count (s)", 0.1, 1.5, 0.5, 0.1,
                           help="Ignore bursts shorter than this (rejects coughs/clicks).")
    max_utterance = st.slider("Max utterance (s)", 5.0, 30.0, 15.0, 1.0,
                              help="Hard cap on one turn so noise can't record forever and stall ASR.")
    words_per_chunk = st.slider("Words per audio chunk", 1, 12, 3, 1,
                                help="1 = word-by-word (most incremental, but slowest & choppiest on "
                                     "local CPU/MPS). Higher = smoother & faster total, less granular.")
    play_filler = st.toggle("Say 'one moment' before replying", value=False,
                            help="A short spoken acknowledgement while the real reply is synthesized. "
                                 "Off by default so it doesn't repeat every turn.")
    system_prompt = st.text_area(
        "System prompt",
        value=DOC_AGENT_PROMPT,
        height=220,
    )
    if st.button("🗑️ Clear conversation"):
        st.session_state.history = []
        st.rerun()

if not (os.getenv("VALIDATION_AGENT_API_KEY") or os.getenv("OPENAI_API_KEY")):
    st.error("No OpenAI key found. Set VALIDATION_AGENT_API_KEY in .env.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []  # list of (role, text)
if "chunk_ctr" not in st.session_state:
    st.session_state.chunk_ctr = 0  # cycles through CHUNK_SLOTS for streamed audio
if "greeted" not in st.session_state:
    st.session_state.greeted = False  # play the greeting once per START

# Load everything up-front so the first utterance isn't penalised.
asr = load_asr(whisper_model)
tts = load_tts()
llm = load_llm(llm_model, system_prompt)
tts.gender = gender
fillers = load_fillers(gender)
greeting_wav = load_greeting(gender, GREETING_TEXT)

try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode
    import av
except Exception as exc:
    st.error(f"streamlit-webrtc not available: {exc}. Install with `uv add streamlit-webrtc`.")
    st.stop()

st.markdown("#### Conversation")
transcript_box = st.container()
for role, text in st.session_state.history:
    with transcript_box.chat_message("user" if role == "user" else "assistant"):
        st.markdown(text)

st.info("Click **START** below and just talk. It replies when you pause. Click **STOP** to end.")
webrtc_ctx = webrtc_streamer(
    key="voice",
    mode=WebRtcMode.SENDONLY,
    audio_receiver_size=4096,
    # STUN is required for the browser mic to connect when the server is remote
    # (behind ngrok / a cloud GPU). For locked-down networks add a TURN server here.
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    # Browser-level cleanup at the source: suppress background noise, cancel
    # echo (so it doesn't hear its own TTS), and auto-level the mic.
    media_stream_constraints={
        "audio": {
            "echoCancellation": True,
            "noiseSuppression": True,
            "autoGainControl": True,
        },
        "video": False,
    },
)

status = st.empty()
greeting_slot = st.empty()
viz_slot = st.empty()
filler_slot = st.empty()
reply_slot = st.empty()
# Pool of slots for streamed reply chunks (each plays as soon as it's synthesized,
# in parallel with the next chunk's synthesis). Cycled so they don't grow forever.
CHUNK_SLOTS = [st.empty() for _ in range(8)]


# ----------------------------------------------------------------------------
# Turn processing
# ----------------------------------------------------------------------------

def run_turn(samples: np.ndarray):
    """Local STT -> OpenAI LLM (stream) -> local TTS. Returns (user, reply, wav, dur)."""
    import soundfile as sf
    in_wav = OUTPUT_DIR / f"utt_{int(time.time())}.wav"
    sf.write(str(in_wav), samples, TARGET_SR)
    audio_secs = samples.size / TARGET_SR

    t0 = time.perf_counter()
    text, _, _ = asr.transcribe(in_wav, language=None)
    asr_sec = time.perf_counter() - t0
    text = (text or "").strip()
    if not text:
        print(f"[turn] ASR {asr_sec:.1f}s on {audio_secs:.1f}s audio -> empty, skipped", flush=True)
        return None, None, None, 0.0

    st.session_state.history.append(("user", text))
    with transcript_box.chat_message("user"):
        st.markdown(text)

    # Instant acknowledgement: play a pre-cached filler in the user's language
    # right now, so they hear a response immediately while the real reply is
    # generated + synthesized (which takes ~10s locally).
    try:
        from segmenter_v3 import detect_lang
        flang = detect_lang(text, default="en")
    except Exception:
        flang = "en"
    fwav = fillers.get(flang) or fillers.get("en")
    if play_filler and fwav:
        with filler_slot:
            components.html(speaking_html(Path(fwav)), height=150)

    from text_chunker import WordChunker
    # Word-group streaming: each group is synthesized + played as soon as it's
    # ready (set "Words per audio chunk" to 1 for true word-by-word).
    chunker = WordChunker(words_per_chunk=words_per_chunk)
    t1 = time.perf_counter()
    chunks_gen, _ = llm.stream_chat(text)
    reply = ""
    n_chunks = 0
    idx = 0
    tts_sec = 0.0
    total_audio = 0.0
    ttft = None
    first_audio_at = None

    def synth(t: str):
        """Synthesize ONE sentence and play it immediately — don't wait for the
        rest of the reply. The next sentence is generated/synthesized while this
        one is already playing (parallel pipeline)."""
        nonlocal idx, tts_sec, first_audio_at, total_audio, n_chunks
        if not t.strip():
            return
        idx += 1
        ts = time.perf_counter()
        w, _, adur = tts.synthesize(t, index=idx)
        tts_sec += time.perf_counter() - ts
        total_audio += adur
        n_chunks += 1
        if first_audio_at is None:
            first_audio_at = time.perf_counter() - t1
            filler_slot.empty()  # real reply audio is starting; drop the filler
        slot = CHUNK_SLOTS[st.session_state.chunk_ctr % len(CHUNK_SLOTS)]
        st.session_state.chunk_ctr += 1
        with slot:
            components.html(speaking_html(Path(w)), height=150)

    # Stream LLM tokens -> sentences -> synth+play each as soon as it completes.
    for token in chunks_gen:
        if ttft is None:
            ttft = time.perf_counter() - t1
        reply += token
        reply_slot.markdown(f"🤖 {reply}")
        for sentence in chunker.push(token):
            synth(sentence)
    for sentence in chunker.flush():
        synth(sentence)
    llm_sec = time.perf_counter() - t1 - tts_sec

    st.session_state.history.append(("assistant", reply))
    print(
        f"[turn] audio {audio_secs:.1f}s | ASR {asr_sec:.1f}s | "
        f"LLM ttft {ttft or 0:.1f}s/total {llm_sec:.1f}s | "
        f"TTS {tts_sec:.1f}s ({n_chunks} chunks, first audio at {first_audio_at or 0:.1f}s) | "
        f"reply {total_audio:.1f}s",
        flush=True,
    )
    return text, reply, n_chunks > 0, total_audio


def drain_receiver(ctx, deadline: float = 0.5) -> None:
    """Empty any backlogged mic frames so the next turn starts fresh."""
    end = time.time() + deadline
    while time.time() < end:
        try:
            ctx.audio_receiver.get_frames(timeout=0.05)
        except Exception:
            break


# ----------------------------------------------------------------------------
# Continuous capture + VAD loop (runs while the stream is live)
# ----------------------------------------------------------------------------

if webrtc_ctx.state.playing:
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=TARGET_SR)
    buf: list[np.ndarray] = []
    speech_started = False
    last_voice = time.time()
    speech_start_ts = 0.0
    cooldown_until = 0.0

    # Speak the intro once, right after START — before listening.
    if not st.session_state.greeted:
        st.session_state.greeted = True
        st.session_state.history.append(("assistant", GREETING_TEXT))
        llm.history.append({"role": "assistant", "content": GREETING_TEXT})  # seed context
        with transcript_box.chat_message("assistant"):
            st.markdown(GREETING_TEXT)
        with greeting_slot:
            components.html(speaking_html(Path(greeting_wav)), height=150)
        # Settle briefly, then listen — even while the greeting is still playing
        # (echo-cancellation keeps it from transcribing itself), so you can reply
        # immediately and see the mic level instead of a dead ~11s wait.
        drain_receiver(webrtc_ctx, deadline=0.3)
        cooldown_until = time.time() + 1.5

    status.caption("🎧 Listening…")
    viz_slot.markdown(bars_html(None), unsafe_allow_html=True)

    while True:
        if not webrtc_ctx.state.playing:
            break
        try:
            frames = webrtc_ctx.audio_receiver.get_frames(timeout=1)
        except queue.Empty:
            # Quiet tick: once any cooldown is over, make sure we show Listening
            # (prevents the status getting stuck on "Speaking…").
            if time.time() >= cooldown_until:
                status.caption("🎧 Listening…")
            continue
        except Exception:
            # Transient WebRTC hiccup — keep the loop alive, don't die mid-session.
            continue

        now = time.time()
        # Brief settle window right after a reply/greeting starts (echo-cancellation
        # handles most self-hearing); then we go straight back to listening.
        if now < cooldown_until:
            buf, speech_started = [], False
            status.caption("🔊 Speaking…")
            continue

        batch: list[np.ndarray] = []
        for frame in frames:
            out = resampler.resample(frame)
            for rf in (out if isinstance(out, list) else [out]):
                if rf is None:
                    continue
                samples = rf.to_ndarray().flatten().astype(np.float32) / 32768.0
                if samples.size == 0:
                    continue
                batch.append(samples)
                rms = float(np.sqrt(np.mean(samples ** 2)))
                voiced = rms >= threshold
                if voiced:
                    if not speech_started:
                        speech_started = True
                        speech_start_ts = now
                    last_voice = now
                if speech_started:
                    buf.append(samples)

        # Live mic frequency visual: green while you speak, dim when idle.
        if batch:
            chunk = np.concatenate(batch)
            viz_slot.markdown(
                bars_html(chunk, color="#37d67a" if speech_started else "#3a4a6b"),
                unsafe_allow_html=True,
            )
            status.caption("🗣️ Recording…" if speech_started else "🎧 Listening…")

        if speech_started:
            speech_dur = now - speech_start_ts
            silence_dur = now - last_voice
            # End the turn on a real pause OR when it hits the hard length cap
            # (the cap stops noise from recording an endless, slow-to-transcribe clip).
            hit_cap = speech_dur >= max_utterance
            if (speech_dur >= min_speech and silence_dur >= silence_timeout) or hit_cap:
                if hit_cap:
                    status.caption("⏱️ Max length reached — processing…")
                utterance = np.concatenate(buf) if buf else np.zeros(0, dtype=np.float32)
                buf, speech_started = [], False
                if utterance.size > TARGET_SR * min_speech:
                    status.caption("📝 Transcribing & thinking…")
                    viz_slot.empty()
                    # run_turn streams each reply chunk's audio as it's made.
                    run_turn(utterance)
                    # Drop the mic backlog from the slow synthesis window, settle
                    # briefly (echo-cancellation handles the rest), then resume
                    # listening immediately — even while the reply is still playing.
                    drain_receiver(webrtc_ctx, deadline=0.5)
                    cooldown_until = time.time() + 1.2
                    last_voice = time.time()
                    status.caption("🎧 Listening…")
else:
    status.caption("⏸️ Click START above to begin.")
    viz_slot.empty()
    st.session_state.greeted = False  # greet again on the next START
