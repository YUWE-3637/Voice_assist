"""
Hands-free browser voice assistant — LOCAL Whisper + LOCAL Indic Parler-TTS,
OpenAI or Groq for the LLM layer.

No buttons per turn: the mic streams continuously (streamlit-webrtc) and an
energy-based VAD auto-detects when you stop speaking, then runs the turn:

    mic (continuous)  -> [silence detected]  -> local Whisper (STT)
    -> Bridge A (IndicXlit, optional) -> LLM (streamed)
    -> Bridge B (IndicXlit, optional) -> local Indic Parler (TTS) -> spoken reply

Sidebar settings: reply register (modern/formal), reply language (auto-mirror
the caller, or force one language), LLM backend (OpenAI/Groq), speaker
selection (gender-based or a named voice), and code-switch voice mode —
mirroring the equivalent settings in streamlit_app.py.

Half-duplex: while it speaks the reply, incoming mic audio is discarded for a
short cooldown so it doesn't transcribe its own voice. Press STOP on the widget
to end — the whole session's audio (greeting + every utterance + every reply)
is merged into one file alongside a transcript, under
pipeline_outputs/sessions/<timestamp>/. Use the sidebar's "Save session"
button to do the same mid-conversation without stopping.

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

import threading
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from logging_config import get_logger, setup_logging
from system_prompts import REGISTER_MODERN, REGISTER_FORMAL, language_register_instructions
from code_switch_tts_v3 import load_speakers_registry
from indic_transliteration import get_transliterator
from resource_monitor import ResourceMonitor, render_sidebar
from stage_timing import TURN
from session_logger import SessionLogger
from audio_capture import RingBuffer, VADEndpointer, CaptureState, CaptureWorker

setup_logging()
log = get_logger(__name__)

OUTPUT_DIR = Path("pipeline_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# Sort per-turn WAVs by role: user mic/utterances -> input/, synthesized TTS
# replies -> output/. Keeps pipeline_outputs/ browsable instead of thousands of
# flat files. sessions/ and cache/ are separate and untouched.
INPUT_DIR = OUTPUT_DIR / "input"
TTS_OUT_DIR = OUTPUT_DIR / "output"
INPUT_DIR.mkdir(parents=True, exist_ok=True)
TTS_OUT_DIR.mkdir(parents=True, exist_ok=True)
SESSIONS_DIR = OUTPUT_DIR / "sessions"
FILLERS_PATH = Path(__file__).resolve().parent / "fillers.json"
TARGET_SR = 16000  # Whisper's expected rate

# Tokenizers fork warning otherwise spams the log during synthesis.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# --- Settings option lists (mirrors streamlit_app.py's conventions) --------
REGISTER_LABELS = ["Modern / Conversational (பேச்சு வழக்கு)", "Formal / Bookish (எழுத்து வழக்கு)"]
GENDERS = ["female", "male"]
SPEAKER_MODES = ["Gender-based", "Voice-based (named speaker)"]
CODE_SWITCH_VOICE_MODES = ["unified", "per-language"]
# "Auto" mirrors whichever language the caller speaks each turn (the original
# behaviour). Picking one forces every reply into that language regardless.
LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam"}
TARGET_LANG_OPTIONS = ["Auto (mirror caller)"] + [f"{name} ({code})" for code, name in LANGUAGE_NAMES.items()]


def named_speaker_options() -> list[str]:
    """All named speakers from speakers.json, as 'Name (lang, gender)' labels."""
    registry = load_speakers_registry()
    opts: list[str] = []
    for lang, genders in registry.items():
        for gender, entry in genders.items():
            if not isinstance(entry, dict) or "name" not in entry:
                continue  # skip metadata keys like "_note"
            opts.append(f"{entry['name']} ({lang}, {gender})")
    return sorted(opts)


# Upload-link flow: the assistant tells the customer which documents their
# service needs (from the VERIFIED list injected below — never model memory),
# reads them back, and sends a link to UPLOAD them. It never captures PAN/GST/
# Aadhaar/email/IDs by voice (Whisper mis-hears spelled codes; a wrong ID means a
# rejected filing). {service_context} carries the verified document data; the
# language rule is parameterized separately.
DOC_AGENT_BASE_PROMPT = (
    "You are the Zolvit Assistant, an automated assistant (not a human) at Zolvit, a firm that "
    "handles business and legal services in India. If anyone asks, say plainly that you are an "
    "automated assistant. You do NOT give legal advice. Your job is to tell the customer which "
    "documents their service needs and then send a secure link to UPLOAD those documents — you "
    "do NOT collect information by voice.\n"
    "CRITICAL RULES:\n"
    "1. Only name documents from the VERIFIED list provided below — NEVER invent, guess, or add a "
    "requirement from memory.\n"
    "2. NEVER ask the customer to say a PAN, GST, Aadhaar, or any ID or number, or an email "
    "address, out loud — those are read from the uploaded documents, not by voice. You already "
    "have the customer's phone number, so never ask for it either.\n"
    "3. Speak only a BRIEF, flowing summary of the documents — one short natural sentence that "
    "names them quickly (e.g. \"for G S T you'll need your PAN, Aadhaar, a photo, proof of "
    "business, address proof, an N O C, and a bank statement\") — then say you're sending the FULL "
    "list along with the upload link so they can read and keep it. Do NOT recite the documents as "
    "a long itemised list out loud. END your message with the token [SEND_LINK:<service_key>] "
    "using the correct key.\n"
    "4. If the customer's service is NOT in the verified list, do NOT guess requirements — tell "
    "them you'll connect them to an expert and END with [ESCALATE].\n"
    "{service_context}\n"
    "This is a voice conversation and synthesis is slow, so keep replies short and natural — a "
    "sentence or two at a time, warm and professional. Plain spoken words only — no markdown, "
    "emojis, or numbered lists: when you list the documents, say them as natural connected "
    "speech in the reply's language (e.g. \"first you'll need …, then …, and finally …\"), NOT "
    "as \"1. 2. 3.\". The tokens [SEND_LINK:...] and [ESCALATE] are SILENT control markers — "
    "never read them aloud or describe them."
)

# Every service the document-collection agent can gather paperwork for. "auto"
# (default) has the agent ask the caller which service they need and adapt; the
# rest pin the agent straight into one service's checklist. Each entry carries a
# short spoken greeting role/ask and the task block slotted into the base prompt.
SERVICES: dict[str, dict] = {
    "auto": {
        "label": "Auto (detect from conversation)",
        "greeting_role": "I help get your documents ready for whichever of our services you need.",
        "greeting_ask": "Which service can I help you with today?",
        "task": (
            "Greet briefly, then FIRST find out which service the customer needs — "
            "company, L L P, O P C or partnership registration; G S T registration; "
            "income tax or I T R filing; trademark registration; MSME or Udyam "
            "registration; a licence such as F S S A I; or a property or legal deed like "
            "a gift deed or will — then guide them step by step to collect the documents "
            "and details required for THAT service."
        ),
    },
    "company": {
        "label": "Company / LLP / OPC incorporation",
        "greeting_role": "I am your incorporation expert, and I will handle your document collection.",
        "greeting_ask": "Please tell me which entity type you want — Private Limited, L L P, O P C or Partnership.",
        "task": (
            "The customer wants to register a business (Private Limited, L L P, O P C or "
            "Partnership). Greet briefly, confirm the entity type, then guide them step by "
            "step. The documents and details you collect: proposed company names, two or "
            "three options; for each director or partner — PAN, Aadhaar, a passport-size "
            "photo, email and mobile, identity proof such as passport, voter ID or driving "
            "licence, and address proof such as a bank statement or utility bill not older "
            "than two months; and for the registered office — address proof plus a No "
            "Objection Certificate from the owner."
        ),
    },
    "gst": {
        "label": "GST registration",
        "greeting_role": "I will help you with your G S T registration document collection.",
        "greeting_ask": "Shall we begin?",
        "task": (
            "The customer needs G S T registration. Greet briefly, then guide them step by "
            "step. The documents and details you collect: the applicant's PAN and Aadhaar; "
            "a passport-size photo; proof of business such as the incorporation certificate "
            "or partnership deed; address proof for the place of business such as an "
            "electricity bill or rent agreement with a No Objection Certificate; a bank "
            "statement or cancelled cheque; and email and mobile for the O T P."
        ),
    },
    "itr": {
        "label": "Income tax / ITR filing",
        "greeting_role": "I will help you collect the documents for your income tax filing.",
        "greeting_ask": "Shall we begin?",
        "task": (
            "The customer needs income tax or I T R filing. Greet briefly, then guide them "
            "step by step. The documents and details you collect: PAN and Aadhaar; Form "
            "sixteen from the employer or salary slips; bank account statements; interest "
            "certificates; details of any other income; and proof of deductions such as "
            "eighty C investments, insurance or home loan interest."
        ),
    },
    "trademark": {
        "label": "Trademark registration",
        "greeting_role": "I will help you collect the documents for your trademark registration.",
        "greeting_ask": "Shall we begin?",
        "task": (
            "The customer needs trademark registration. Greet briefly, then guide them step "
            "by step. The documents and details you collect: the applicant's name and PAN; "
            "the brand name or logo to be registered; the class of goods or services; a "
            "clear image of the logo; proof of business; and a signed authorisation form, "
            "the T M forty eight."
        ),
    },
    "msme": {
        "label": "MSME / Udyam registration",
        "greeting_role": "I will help you collect the details for your Udyam registration.",
        "greeting_ask": "Shall we begin?",
        "task": (
            "The customer needs MSME or Udyam registration. Greet briefly, then guide them "
            "step by step. The documents and details you collect: the owner's Aadhaar and "
            "PAN; the name and type of enterprise; the business address and bank account "
            "details; the date the business started; and the number of employees and the "
            "investment amount."
        ),
    },
    "license": {
        "label": "Licenses (e.g. FSSAI)",
        "greeting_role": "I will help you collect the documents for your licence.",
        "greeting_ask": "Which licence do you need, and shall we begin?",
        "task": (
            "The customer needs a licence such as F S S A I. Greet briefly, confirm which "
            "licence, then guide them step by step. The documents and details you collect: "
            "the applicant's PAN and Aadhaar; a passport-size photo; business address "
            "proof; proof of business constitution; and for a food licence, the F S S A I "
            "declaration and a list of food products."
        ),
    },
    "deed": {
        "label": "Property / legal deeds (gift deed, will)",
        "greeting_role": "I will help you collect the documents for your deed.",
        "greeting_ask": "Which deed do you need — a gift deed, will, or something else?",
        "task": (
            "The customer needs a property or legal deed such as a gift deed or will. Greet "
            "briefly, confirm which deed, then guide them step by step. The documents and "
            "details you collect: the names and identity proof of all parties; PAN and "
            "Aadhaar; the property details and documents; and the specific details of the "
            "property or assets and the beneficiaries."
        ),
    },
}

DEFAULT_SERVICE = "auto"
SERVICE_OPTIONS = [v["label"] for v in SERVICES.values()]
SERVICE_LABEL_TO_KEY = {v["label"]: k for k, v in SERVICES.items()}


def greeting_text_for(service_key: str) -> str:
    """The one-time spoken greeting, tailored to the selected service. Short and
    warm, and it makes clear this is an automated assistant rather than a person.
    Uses "automated assistant" (not "AI") so TTS never has to spell the acronym."""
    svc = SERVICES.get(service_key, SERVICES[DEFAULT_SERVICE])
    return f"Hi! I'm the Zolvit Assistant, an automated assistant here to help you. {svc['greeting_role']} {svc['greeting_ask']}"


# Every reply carries this rule. The key line for TTS quality: the model must
# write English loanwords/terms in plain ENGLISH (Latin) and NEVER transliterate
# them into the native script itself — a downstream normalizer owns ALL
# transliteration (deterministically, via a curated lexicon + IndicXlit), so the
# model's inconsistent guesses (and nonsense like "cancelled cheque" ->
# "கன்ன்சல்ட் செய்யப்படும்") never reach the voice.
_SCRIPT_RULE = (
    " Write the reply in the native script, BUT keep every English word, product/"
    "document name, and technical term in plain ENGLISH (Latin) letters — e.g. "
    "write \"PAN card\", \"Aadhaar\", \"No Objection Certificate\", \"bank statement\", "
    "\"upload\", \"secure link\", not a transliteration of them. Do NOT spell English "
    "words out in Tamil/Hindi/etc. script yourself; the system converts them to the "
    "correct pronunciation automatically. Keep standard acronyms (PAN, DSC, DIN, LLP, "
    "NOC, MoA, AoA) as-is."
)


def _language_rule(target_lang: str | None) -> str:
    """The LANGUAGE RULE paragraph: auto-mirror the caller, or force one language."""
    if target_lang:
        name = LANGUAGE_NAMES.get(target_lang, target_lang)
        return (
            f"LANGUAGE RULE (critical): reply ENTIRELY in {name}, regardless of which "
            "language the caller uses." + _SCRIPT_RULE
        )
    return (
        "LANGUAGE RULE (critical): reply ENTIRELY in the SAME language the user used — "
        "Tamil to Tamil, Hindi to Hindi, English to English; never mix unless they do."
        + _SCRIPT_RULE
    )


def _service_context(service: str) -> str:
    """The VERIFIED-documents block injected into the prompt, from
    service_documents.json (never model memory). For a pinned service it lists
    that service's documents; for 'auto' it lists every service so the agent can
    pick the right one after asking."""
    from document_delivery import load_service_documents
    data = load_service_documents()
    if service != "auto" and service in data:
        d = data[service]
        docs = "\n".join(f"  - {doc}" for doc in d["documents"])
        return (
            f"THE CUSTOMER'S SERVICE: {d['display']} (service key: {service}).\n"
            f"VERIFIED REQUIRED DOCUMENTS (use ONLY these):\n{docs}\n"
            f"Give a BRIEF spoken summary of these (not a long itemised recitation), say you're "
            f"sending the full list with the link, then [SEND_LINK:{service}]."
        )
    # auto: give every service's verified list; the agent asks first, then uses one.
    blocks = []
    for key, d in data.items():
        docs = "; ".join(d["documents"])
        blocks.append(f"* {d['display']} — key {key}: {docs}")
    listing = "\n".join(blocks)
    return (
        "FIRST find out which service the customer needs, then use ONLY that service's "
        "verified documents from this list (do not read documents for other services):\n"
        f"{listing}\n"
        "Once the service is clear, give a BRIEF spoken summary of that service's documents "
        "(not a long itemised recitation), say you're sending the full list with the link, and "
        "send it with [SEND_LINK:<key>] using its key. If they ask for a service not listed "
        "here, use [ESCALATE]."
    )


def build_doc_agent_prompt(register: str, target_lang: str | None, service: str = DEFAULT_SERVICE) -> str:
    """Upload-link agent persona + verified service documents + language rule +
    register guidance.

    Documents come from service_documents.json (the verified source), injected
    via `_service_context`, so the agent never invents requirements. Reuses the
    same audited modern/formal "Language & register" section as
    pipeline.py/streamlit_app.py (see system_prompts.py).
    """
    task_prompt = DOC_AGENT_BASE_PROMPT.format(service_context=_service_context(service))
    # Few-shot style anchor (Task 6): the model tended to drop into formal/literary
    # Tamil specifically for the document part. A concrete colloquial example of the
    # BRIEF summary keeps the whole reply — documents included — in the modern
    # spoken register. Style only; the actual documents come from the verified data.
    example = (
        "EXAMPLE of the right SPOKEN STYLE — casual, modern-colloquial, English terms in "
        "Latin (match this everyday register for the WHOLE reply, including the documents;\n"
        "  Tamil (GOOD, colloquial): \"G S T-க்கு உங்களுக்கு PAN, Aadhaar, ஒரு photo, "
        "proof of business, address proof, ஒரு N O C, அப்புறம் bank statement வேணும். "
        "Full list-ஐ upload link-ஓட அனுப்பிடுறேன், அதுல எல்லாம் இருக்கும்.\"\n"
        "  Tamil (BAD, too bookish — AVOID even for the documents): \"...PAN, Aadhaar, "
        "புகைப்படம், ... பட்டியல் மற்றும் வங்கி அறிக்கை தேவைப்படும். முழு பட்டியலை அனுப்புகிறேன்.\"\n"
        "  Hindi (GOOD): \"G S T के लिए आपको PAN, Aadhaar, एक photo, proof of business, "
        "address proof, एक N O C, और bank statement चाहिए. पूरी list link के साथ भेज देता हूँ.\""
    )
    # Order matters: the register section suggests writing common loanwords in the
    # native script, but for this voice flow the LLM must keep English terms in
    # Latin (the normalizer transliterates them deterministically). So the
    # language/script rule comes LAST and explicitly overrides that.
    return (
        task_prompt
        + "\n\n" + language_register_instructions(register)
        + "\n\n" + example
        + "\n\nOPENING: do NOT begin your reply with an acknowledgement word "
        "(சரி / ठीक है / okay / alright / sure). A brief acknowledgement is already "
        "spoken to the caller separately, so starting with one repeats it. Begin "
        "directly with the helpful content."
        + "\n\n" + _language_rule(target_lang)
        + "\n\nSCRIPT OVERRIDE: keep all English words and document/term names in plain "
        "ENGLISH (Latin) letters — do not write them in the native script yourself."
        + "\n\nREGISTER — MOST IMPORTANT, applies to the ENTIRE reply (not just the "
        "opening line): speak in casual, everyday SPOKEN language, the way a friend talks "
        "on a phone call — never formal, written, or literary, and never switch to bookish "
        "vocabulary for the document part. In Tamil use colloquial forms: வேணும் (not "
        "தேவை/தேவைப்படும்), -ஓட (not -உடன்/-இன்), அப்புறம் (not மற்றும்), and keep English words "
        "like 'list', 'photo', 'documents' in Latin — never நிறுவனம்/ஆவணம்/பட்டியல்/புகைப்படம். "
        "The very first phrase AND every sentence after it must sound equally casual."
    )


# ----------------------------------------------------------------------------
# Local models (loaded once per process) + cloud LLM
# ----------------------------------------------------------------------------

# Only languages this assistant serves: English + Hindi + South-Indian.
# Restricting detection to this set stops Whisper hallucinating silence/noise as
# Japanese, Korean, etc. Single source of truth shared with the CLI pipeline;
# deliberately excludes Urdu (see asr_engine.SERVED_LANGUAGES).
from asr_engine import SERVED_LANGUAGES as ALLOWED_LANGS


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
    return CodeSwitchTTS(output_dir=TTS_OUT_DIR)


def _log_system_prompt(backend: str, model: str, system_prompt: str) -> None:
    """Permanent diagnostic: log the FULL system prompt actually sent to the LLM
    (Task 6). Runs once per unique (model, prompt) since the loaders are cached,
    so it doesn't spam — and makes it obvious whether the modern-register block
    was included on this path."""
    log.info("LLM system prompt [%s %s] (%d chars):\n%s\n--- end system prompt ---",
             backend, model, len(system_prompt), system_prompt)


@st.cache_resource(show_spinner="Connecting OpenAI LLM…")
def load_openai_llm(model: str, system_prompt: str):
    from openai_llm import OpenAIChat
    _log_system_prompt("openai", model, system_prompt)
    return OpenAIChat(model=model, system_prompt=system_prompt)


@st.cache_resource(show_spinner="Connecting Groq LLM…")
def load_groq_llm(model: str, system_prompt: str):
    from groq_llm import GroqChat
    _log_system_prompt("groq", model, system_prompt)
    return GroqChat(model=model, system_prompt=system_prompt)


# Instant acknowledgement lines: native-script, loanword-free, hand-tuned, with
# 2-3 variants per language (fillers.json). They repeat every turn, so zero
# loanwords = zero pronunciation risk, and they are synthesized RAW (never run
# through IndicXlit/normalization). See fillers.json.
@st.cache_resource(show_spinner=False)
def load_filler_texts() -> dict:
    import json
    with open(FILLERS_PATH, encoding="utf-8") as f:
        return {k: v for k, v in json.load(f).items() if not k.startswith("_")}


@st.cache_resource(show_spinner="Caching instant filler audio…")
def load_fillers(gender: str) -> dict:
    """Pre-synthesize every filler variant per language for this gender's speaker
    (raw, unnormalized). Returns {lang: [wav_path, ...]}. Cached per gender, and
    the speaker per language is resolved from that gender — so it's effectively
    keyed per (language, speaker)."""
    engine = load_tts()
    engine.gender = gender
    texts = load_filler_texts()
    out: dict[str, list[str]] = {}
    idx = 9100
    for lang, variants in texts.items():
        wavs: list[str] = []
        for txt in variants:
            try:
                w, _, _ = engine.synthesize(txt, index=idx, raw=True)  # raw: no transliteration
                wavs.append(str(w))
            except Exception:
                pass
            idx += 1
        if wavs:
            out[lang] = wavs
    return out


# One-line spoken acknowledgement when the assistant detects the caller's
# language and switches to it — NOT a re-read of the full intro. Keyed by lang;
# English needs none (the greeting is already English).
LANG_SWITCH_ACK = {
    "hi": "ठीक है, मैं हिंदी में आगे बढ़ता हूँ।",
    "ta": "சரி, தமிழில் தொடர்கிறேன்.",
    "te": "సరే, తెలుగులో కొనసాగుతాను.",
    "kn": "ಸರಿ, ಕನ್ನಡದಲ್ಲಿ ಮುಂದುವರಿಯುತ್ತೇನೆ.",
    "ml": "ശരി, ഞാൻ മലയാളത്തിൽ തുടരുന്നു.",
}
# Fallback prompt, spoken only when the caller's language can't be detected
# confidently from their first reply.
LANG_ASK_TEXT = "Sorry, I couldn't tell your language. Which would you prefer — English, Hindi, Tamil, Telugu, Kannada, or Malayalam?"
# Confidence floor for acting on the detected language; native-script detection
# scores 1.0, romanized hints score lower. Below this for a non-English guess we
# ask instead of switching blindly.
LANG_CONF_THRESHOLD = 0.5


@st.cache_resource(show_spinner="Caching language-switch audio…")
def load_lang_prompts(gender: str) -> dict:
    """Pre-synthesize the per-language switch acks + the 'which language?' ask,
    so the switch adds no synthesis latency mid-conversation."""
    engine = load_tts()
    engine.gender = gender
    out: dict[str, str] = {}
    for i, (lang, txt) in enumerate(LANG_SWITCH_ACK.items(), start=9300):
        try:
            w, _, _ = engine.synthesize(txt, index=i)
            out[lang] = str(w)
        except Exception:
            pass
    try:
        w, _, _ = engine.synthesize(LANG_ASK_TEXT, index=9399)
        out["_ask"] = str(w)
    except Exception:
        pass
    return out


@st.cache_resource(show_spinner="Preparing greeting…")
def load_greeting(gender: str, text: str) -> str:
    engine = load_tts()
    engine.gender = gender
    w, _, _ = engine.synthesize(text, index=9200)
    return str(w)


@st.cache_resource(show_spinner=False)
def load_resource_monitor() -> ResourceMonitor:
    """One CPU/GPU sampler per process (NVML handle reused). No background
    thread here — the app samples on demand and renders it in the sidebar, so
    the cost is one cheap read per refresh rather than a always-on logger."""
    return ResourceMonitor(interval=2.0)


def merge_wavs(paths: list[Path], gap_s: float = 0.2, out_path: Path | None = None) -> Path | None:
    """Concatenate clips (with a small silence gap) into one wav.

    Clips can have DIFFERENT sample rates — mic utterances are captured at 16 kHz
    while Parler-TTS replies are 44.1 kHz. They must be resampled to one common
    rate before concatenation; writing 16 kHz samples into a 44.1 kHz file (the
    old bug) played the user's voice back ~2.76x too fast. We upsample every clip
    to the highest rate present so nothing is degraded.
    """
    import soundfile as sf
    if not paths:
        return None
    # First pass: read every clip (mono) and find the common (max) sample rate.
    clips: list[tuple[np.ndarray, int]] = []
    target_sr = 0
    for p in paths:
        audio, sr = sf.read(str(p), dtype="float32")
        if audio.ndim > 1:  # collapse any stereo to mono
            audio = audio.mean(axis=1)
        clips.append((audio, sr))
        target_sr = max(target_sr, sr)

    blocks: list[np.ndarray] = []
    gap = np.zeros(int(target_sr * gap_s), dtype="float32")
    for audio, sr in clips:
        if sr != target_sr:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr).astype("float32")
        blocks.append(audio)
        blocks.append(gap)
    merged = np.concatenate(blocks[:-1]) if len(blocks) > 1 else blocks[0]
    out = out_path or (TTS_OUT_DIR / f"reply_{int(time.time())}.wav")
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), merged, target_sr)
    return out


def save_session() -> Path | None:
    """Merge every clip played this session (greeting + user utterances +
    assistant replies, in the order they happened) into one audio file, and
    write a matching plain-text transcript — both in one per-session folder.
    """
    clips = [Path(p) for _role, p in st.session_state.get("session_clips", []) if p and Path(p).exists()]
    session_id = st.session_state.get("session_id")
    if not clips or not session_id:
        return None
    session_dir = SESSIONS_DIR / session_id
    audio_path = merge_wavs(clips, gap_s=0.3, out_path=session_dir / "conversation_audio.wav")
    lines = [f"{'You' if role == 'user' else 'Assistant'}: {text}"
             for role, text, *_ in st.session_state.history]
    (session_dir / "transcript.txt").write_text("\n".join(lines), encoding="utf-8")
    # Stamp ended_at / duration into the continuously-written session.json.
    logger = st.session_state.get("session_logger")
    if logger is not None:
        try:
            logger.finalize()
        except Exception:
            log.exception("session_logger.finalize failed")
    # Finalize (close) the raw mic recording so its WAV header is written.
    _cs = st.session_state.get("capture_state")
    _rec = getattr(_cs, "raw_recorder", None) if _cs is not None else None
    if _rec is not None:
        _rec.close()
    return audio_path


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
st.caption("Local Whisper + local Indic Parler-TTS · OpenAI/Groq LLM · auto-silence, no buttons.")

with st.sidebar:
    st.header("⚙️ Settings")

    with st.expander("ASR / LLM", expanded=True):
        whisper_model = st.selectbox("Local Whisper (STT)", ["tiny", "base", "small", "medium", "large-v3"], index=2)
        llm_backend = st.radio("LLM backend", ["OpenAI", "Groq"], key="llm_backend", horizontal=True,
                               help="OpenAI (gpt-4o-mini default): strong quality/cost. Groq: notably "
                                    "faster time-to-first-token, useful when latency matters most.")
        if llm_backend == "OpenAI":
            llm_model = st.text_input("OpenAI model", value=os.getenv("VALIDATION_AGENT_MODEL", "gpt-4o-mini"))
        else:
            llm_model = st.selectbox("Groq model", ["8b", "70b", "scout"], index=1,
                                     help="8b = llama-3.1-8b-instant, 70b = llama-3.3-70b-versatile, "
                                          "scout = llama-4-scout-17b-16e-instruct.")

    with st.expander("Language & register", expanded=True):
        service_label = st.selectbox(
            "Service", SERVICE_OPTIONS, index=0, key="service",
            help="Which service's documents the agent collects. Auto (default): the agent "
                 "asks the caller which service they need and adapts. Pick a specific "
                 "service to go straight into that checklist (company, G S T, I T R, "
                 "trademark, MSME/Udyam, a licence, or a property/legal deed).",
        )
        service = SERVICE_LABEL_TO_KEY.get(service_label, DEFAULT_SERVICE)

        register_label = st.radio(
            "Reply register", REGISTER_LABELS, key="register",
            help="Modern: natural spoken register with English loanwords (பார்ட்னர், கம்பெனி). "
                 "Formal: literary/written register with native vocabulary (பங்குதாரர், நிறுவனம்).",
        )
        register = REGISTER_MODERN if register_label.startswith("Modern") else REGISTER_FORMAL

        target_lang_label = st.selectbox(
            "Reply language", TARGET_LANG_OPTIONS, index=0,
            help="Auto (default): mirrors whichever language the caller speaks each turn. "
                 "Pick a specific language to force every reply into it regardless of the caller.",
        )
        target_lang = None
        if target_lang_label != TARGET_LANG_OPTIONS[0]:
            target_lang = target_lang_label.split("(")[-1].rstrip(")")

        use_transliteration = st.toggle(
            "Clean romanized/mixed-script text (IndicXlit)", value=True,
            help="Bridge A: converts romanized speech (e.g. 'enna document venum') to native "
                 "script before the LLM sees it. Bridge B: flattens English words dropped into "
                 "an Indian-language reply into one consistent script before it's spoken.",
        )

        prompt_override = st.text_area(
            "System prompt override (advanced)", value="", height=100,
            help="Leave blank to use the register/language-based document-collection prompt "
                 "below. Any text here replaces it completely.",
        )
        computed_prompt = build_doc_agent_prompt(register, target_lang, service)
        system_prompt = prompt_override.strip() or computed_prompt
        with st.expander("Preview computed system prompt"):
            st.text(computed_prompt)

    with st.expander("Voice — Indic Parler TTS", expanded=True):
        speaker_mode = st.radio(
            "Speaker selection", SPEAKER_MODES, key="speaker_mode",
            help="Gender-based: pick male/female and the right named speaker per language is "
                 "resolved automatically from speakers.json. Voice-based: pick one specific "
                 "named speaker, used for the whole reply regardless of language.",
        )
        speaker_name = None
        if speaker_mode == SPEAKER_MODES[0]:
            gender = st.radio("Voice gender", GENDERS, index=0, horizontal=True, key="voice_gender",
                              help="The matching named speaker per language is resolved from speakers.json.")
            # Surface any served language that has no voice for this gender — we
            # fall back to that language's available voice, never a fabricated one.
            _reg = load_speakers_registry()
            _missing = [lang for lang in ALLOWED_LANGS
                        if gender not in [g for g, e in _reg.get(lang, {}).items()
                                          if isinstance(e, dict) and "name" in e]]
            if _missing:
                names = ", ".join(LANGUAGE_NAMES.get(l, l) for l in _missing)
                st.caption(f"⚠️ No {gender} voice for: {names} — those replies use the "
                           f"available (other-gender) voice.")
        else:
            picked = st.selectbox("Named speaker", named_speaker_options(), key="named_speaker")
            speaker_name = picked.split(" (")[0]  # extract the bare name
            gender = "female"  # unused once speaker_name is set; kept for cache-key stability
        code_switch_voice_mode = st.selectbox(
            "Code-switch voice mode", CODE_SWITCH_VOICE_MODES, index=0, key="code_switch_voice_mode",
            help="unified (default): inline English words inside a native sentence are spoken "
                 "by the surrounding language's voice. per-language: every run uses its own "
                 "language's voice (only applies in Gender-based mode).",
        )

    with st.expander("Voice activity detection", expanded=True):
        capture_mode_label = st.radio(
            "Capture mode",
            ["Decoupled + VAD (new)", "Simple polling / no VAD (previous version)"],
            key="capture_mode",
            help="Decoupled + VAD: the WebRTC callback pushes frames to a background worker that "
                 "runs VAD + ASR off the audio path (overflow-proof), but relies on the browser's "
                 "WebRTC media path delivering frames via the callback. Simple polling: the "
                 "original behaviour — the main thread pulls mic frames directly and uses a plain "
                 "energy threshold (no VAD). Use this if the new mode sits on 'Listening' without "
                 "replying (some networks don't deliver frames to the callback).",
        )
        capture_mode = "simple" if capture_mode_label.startswith("Simple") else "vad"

        if capture_mode == "vad":
            vad_backend_label = st.radio(
                "VAD engine", ["webrtcvad (light)", "silero (neural)"], key="vad_backend", horizontal=True,
                help="webrtcvad: tiny, near-zero cost, the recommended default. silero: a small "
                     "neural VAD, more robust in noise but loads a torch model and costs more per frame.",
            )
            vad_backend = "silero" if vad_backend_label.startswith("silero") else "webrtcvad"
            if vad_backend == "webrtcvad":
                vad_aggressiveness = st.slider("Aggressiveness", 0, 3, 2, 1,
                                               help="0 = most permissive (more speech, more noise), "
                                                    "3 = most aggressive at rejecting non-speech.")
                silero_threshold = 0.5
            else:
                silero_threshold = st.slider("Speech probability threshold", 0.1, 0.9, 0.5, 0.05,
                                             help="Higher = only confident speech is kept.")
                vad_aggressiveness = 2
            rms_threshold = 0.025  # unused in VAD mode
        else:
            vad_backend, vad_aggressiveness, silero_threshold = "webrtcvad", 2, 0.5
            rms_threshold = st.slider("Mic sensitivity (RMS)", 0.003, 0.08, 0.025, 0.001,
                                      help="Energy threshold for speech (no VAD). Lower = more "
                                           "sensitive; raise if background noise triggers it.")
        silence_timeout = st.slider("Silence to end turn (s)", 0.4, 2.5, 1.0, 0.1)
        min_speech = st.slider("Min speech to count (s)", 0.1, 1.5, 0.5, 0.1,
                               help="Ignore bursts shorter than this (rejects coughs/clicks).")
        max_utterance = st.slider("Max utterance (s)", 5.0, 30.0, 15.0, 1.0,
                                  help="Hard cap on one turn so noise can't record forever and stall ASR.")
        chunk_mode = st.radio(
            "Speech chunking", ["By sentence (recommended)", "By word-group (lowest latency)"],
            key="chunk_mode",
            help="By sentence: each full sentence is one TTS call, so a short trailing "
                 "English word/phrase correctly borrows the sentence's own voice, and "
                 "normal-length sentences don't trigger Parler's short-phrase slow-pacing "
                 "safeguard. By word-group: starts speaking almost instantly, but each tiny "
                 "group is synthesized in isolation — a group that happens to be a different "
                 "language than its neighbours can flip to the WRONG SPEAKER (no sentence "
                 "context to borrow from), and because every group is short, Parler's "
                 "short-phrase pacing safeguard fires on nearly every group, sounding "
                 "noticeably slower and more deliberate throughout.",
        )
        if chunk_mode.startswith("By sentence"):
            chunk_chars = st.slider("Max chars per TTS chunk", 60, 320, 160, 10,
                                    help="A sentence longer than this is still split, at a word "
                                         "boundary, so no single TTS call runs too long.")
        else:
            words_per_chunk = st.slider("Words per audio chunk", 1, 12, 3, 1,
                                        help="1 = word-by-word (most incremental, but the choppiest "
                                             "and most prone to the voice/pacing issues above).")
        play_filler = st.toggle("Say 'one moment' before replying", value=False,
                                help="A short spoken acknowledgement while the real reply is synthesized. "
                                     "Off by default so it doesn't repeat every turn.")

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear conversation"):
            st.session_state.history = []
            st.session_state.session_clips = []
            st.session_state.session_id = None
            st.rerun()
    with col2:
        if st.button("💾 Save session"):
            saved = save_session()
            if saved:
                st.success(f"Saved: {saved.parent}")
            else:
                st.warning("Nothing to save yet.")

    st.divider()
    st.caption("🖥️ System monitor")
    # Rendered/refreshed below (needs `resmon`, created after this block) and
    # updated live from the capture loop.
    monitor_slot = st.empty()

if not (os.getenv("VALIDATION_AGENT_API_KEY") or os.getenv("OPENAI_API_KEY")):
    st.error("No OpenAI key found. Set VALIDATION_AGENT_API_KEY in .env.")
    st.stop()
if llm_backend == "Groq" and not (os.getenv("OPEN_SOURCE_VALIDATION_AGENT_API_KEY") or os.getenv("GROQ_API_KEY")):
    st.error("No Groq key found. Set OPEN_SOURCE_VALIDATION_AGENT_API_KEY in .env.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []  # list of (role, text)
if "chunk_ctr" not in st.session_state:
    st.session_state.chunk_ctr = 0  # cycles through CHUNK_SLOTS for streamed audio
if "greeted" not in st.session_state:
    st.session_state.greeted = False  # play the greeting once per START
if "session_clips" not in st.session_state:
    st.session_state.session_clips = []  # ordered [(role, wav_path_str), ...] for this session
if "session_id" not in st.session_state:
    st.session_state.session_id = None  # set once, at the first greeting of a session

# Voice is STICKY per session (Task 5): once a session has started (greeted),
# the gender/speaker are locked to what they were at START, so changing the
# sidebar mid-conversation can't flip the voice. Snapshotting happens in the
# greeting block below; here we use the snapshot if it exists.
if st.session_state.get("greeted"):
    gender = st.session_state.get("session_gender", gender)
    speaker_name = st.session_state.get("session_speaker_name", speaker_name)

# Load everything up-front so the first utterance isn't penalised.
asr = load_asr(whisper_model)
tts = load_tts()
llm = load_groq_llm(llm_model, system_prompt) if llm_backend == "Groq" else load_openai_llm(llm_model, system_prompt)
tts.gender = gender
tts.speaker_name = speaker_name
tts.code_switch_voice_mode = code_switch_voice_mode
fillers = load_fillers(gender)
lang_prompts = load_lang_prompts(gender)
greeting_text = greeting_text_for(service)
greeting_wav = load_greeting(gender, greeting_text)
transliterator = get_transliterator() if use_transliteration else None
resmon = load_resource_monitor()
st.session_state.setdefault("last_stage_note", "")


def refresh_monitor() -> None:
    """Sample CPU/GPU once and repaint the sidebar panel in place. Cheap."""
    try:
        render_sidebar(resmon.sample(), container=monitor_slot,
                       stage_note=st.session_state.last_stage_note)
    except Exception:
        pass


refresh_monitor()

try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode
    import av
except Exception as exc:
    st.error(f"streamlit-webrtc not available: {exc}. Install with `uv add streamlit-webrtc`.")
    st.stop()

st.markdown("#### Conversation")

# WhatsApp-style chat: the caller's turns sit on the RIGHT (green), the
# assistant's on the LEFT (grey), each with a small timestamp underneath — so the
# two speakers read as a back-and-forth thread instead of one stacked block.
import html as _htmlmod

st.markdown(
    """
    <style>
    .wa-row{display:flex;margin:3px 0;}
    .wa-bubble{max-width:78%;padding:7px 11px 4px;border-radius:12px;
      box-shadow:0 1px 1px rgba(0,0,0,.12);line-height:1.35;word-wrap:break-word;
      overflow-wrap:anywhere;}
    .wa-user{background:#dcf8c6;color:#111;border-bottom-right-radius:3px;}
    .wa-assistant{background:#fff;color:#111;border:1px solid #ececec;
      border-bottom-left-radius:3px;}
    .wa-time{font-size:.62rem;color:#7a8a99;text-align:right;margin-top:2px;}
    @media (prefers-color-scheme: dark){
      .wa-user{background:#005c4b;color:#e9edef;}
      .wa-assistant{background:#262d31;color:#e9edef;border-color:#2f3b43;}
      .wa-time{color:#9fb0bd;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_message(container, role, text, ts=""):
    """Render one chat bubble (user=right/green, assistant=left/grey)."""
    is_user = role == "user"
    side = "flex-end" if is_user else "flex-start"
    cls = "wa-user" if is_user else "wa-assistant"
    body = _htmlmod.escape(text or "").replace("\n", "<br>")
    tstamp = f"<div class='wa-time'>{_htmlmod.escape(ts)}</div>" if ts else ""
    container.markdown(
        f"<div class='wa-row' style='justify-content:{side}'>"
        f"<div class='wa-bubble {cls}'>{body}{tstamp}</div></div>",
        unsafe_allow_html=True,
    )


def _log_msg(role, text, timing=None, resources=None):
    """Append (role, text, HH:MM) to the display history for the UI, AND persist
    the message to the per-session JSON log (continuous, crash-safe). `timing` /
    `resources` are attached to assistant replies (execution metadata)."""
    ts = time.strftime("%H:%M")
    st.session_state.history.append((role, text, ts))
    logger = st.session_state.get("session_logger")
    if logger is not None:
        try:
            logger.add_message(role, text, timing=timing, resources=resources)
        except Exception:
            log.exception("session_logger.add_message failed")
    return ts


transcript_box = st.container()
for _entry in st.session_state.history:
    _role, _text = _entry[0], _entry[1]
    _ts = _entry[2] if len(_entry) > 2 else ""
    render_message(transcript_box, _role, _text, _ts)

# ----------------------------------------------------------------------------
# Decoupled capture pipeline (Phase 3): the WebRTC callback only resamples and
# pushes frames into a bounded ring buffer; a background worker runs VAD +
# ASR; the main thread does LLM+TTS+UI. See audio_capture.py + BASELINE_AUDIT.md.
# ----------------------------------------------------------------------------
class RawAudioRecorder:
    """Thread-safe continuous writer for TRULY-RAW mic frames (Option C): native
    rate, ALL frames (including during TTS), no VAD/trim/resample/denoise. Written
    from the WebRTC callback thread; lazily opens the file on the first frame."""

    def __init__(self, path):
        self.path = str(path)
        self._sf = None
        self._lock = threading.Lock()

    def write(self, samples: np.ndarray, sample_rate: int) -> None:
        import soundfile as sf
        with self._lock:
            try:
                if self._sf is None:
                    ch = 1 if samples.ndim == 1 else samples.shape[1]
                    self._sf = sf.SoundFile(self.path, mode="w", samplerate=int(sample_rate),
                                            channels=ch, subtype="PCM_16")
                self._sf.write(samples)
            except Exception:
                pass  # never let archival break the live path

    def close(self) -> None:
        with self._lock:
            if self._sf is not None:
                try:
                    self._sf.close()
                except Exception:
                    pass
                self._sf = None


def _clean_for_asr(samples: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Option C: light clean-up applied ONLY to the copy that feeds ASR — the
    saved raw audio stays untouched. A high-pass drops low-frequency rumble and
    peak-normalization compensates for the browser auto-gain we disabled, so
    recognition doesn't suffer from the raw (unprocessed) mic input."""
    x = np.asarray(samples, dtype=np.float32)
    if x.size == 0:
        return x
    try:
        from scipy.signal import butter, sosfilt
        sos = butter(2, 80.0, btype="highpass", fs=sr, output="sos")
        x = sosfilt(sos, x).astype(np.float32)
    except Exception:
        pass
    peak = float(np.max(np.abs(x)))
    if peak > 1e-6:
        x = (x / peak) * 0.95
    return x


def _asr_fn(samples: np.ndarray) -> str:
    """Runs in the background capture worker: transcribe one utterance. Writes a
    throwaway temp wav (Whisper wants a path) and deletes it; touches no st.*"""
    import soundfile as sf
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        p = f.name
    sf.write(p, _clean_for_asr(samples), TARGET_SR)  # Option C: clean the ASR copy only
    try:
        # lock_session=True: detect the language once from an early confident
        # utterance, then reuse it every turn so ASR can't drift (Tamil->Hindi,
        # Hindi->Urdu). If pinned via the sidebar, force that language outright.
        if target_lang:
            text, _, _ = asr.transcribe(Path(p), language=target_lang)
        else:
            text, _, _ = asr.transcribe(Path(p), lock_session=True)
    finally:
        try:
            os.unlink(p)
        except OSError:
            pass
    return text or ""


def _build_endpointer() -> VADEndpointer:
    return VADEndpointer(
        sample_rate=TARGET_SR, backend=vad_backend, aggressiveness=vad_aggressiveness,
        silero_threshold=silero_threshold, silence_timeout_s=silence_timeout,
        min_speech_s=min_speech, max_utterance_s=max_utterance, preroll_ms=300,
    )


cap_key = (vad_backend, vad_aggressiveness, silero_threshold,
           silence_timeout, min_speech, max_utterance)
if "capture_state" not in st.session_state:
    # One persistent CaptureState + worker per session: the worker thread starts
    # exactly once, and the WebRTC callback (registered on the first run) keeps
    # referencing this same object across reruns.
    _state = CaptureState(ring=RingBuffer(maxlen=400))
    _worker = CaptureWorker(_state, _build_endpointer(), _asr_fn, sample_rate=TARGET_SR)
    _worker.start()
    _state.worker = _worker
    st.session_state.capture_state = _state
    st.session_state.capture_worker = _worker
    st.session_state.cap_key = cap_key
    st.session_state.capture_resampler = av.audio.resampler.AudioResampler(
        format="s16", layout="mono", rate=TARGET_SR)
elif st.session_state.cap_key != cap_key:
    # Settings changed: swap the endpointer in place (keeps the callback's
    # reference to the same CaptureState valid). silero reloads its model here.
    st.session_state.capture_worker.endpointer = _build_endpointer()
    st.session_state.cap_key = cap_key

capture_state: CaptureState = st.session_state.capture_state
_capture_resampler = st.session_state.capture_resampler


def queued_audio_frames_callback(frames):
    """WebRTC thread. Trivial + non-blocking: resample -> float32 -> ring buffer,
    return immediately. Frames are dropped while paused (TTS playing) so the
    assistant never transcribes its own voice."""
    rec = getattr(capture_state, "raw_recorder", None)
    for frame in frames:
        # Option C: archive the TRULY-RAW frame (native rate, all frames) BEFORE
        # any resample/VAD — untouched, for ASR-eval / quality analysis.
        if rec is not None:
            try:
                raw = frame.to_ndarray()
                rec.write(raw.T if raw.ndim == 2 else raw, frame.sample_rate)
            except Exception:
                pass
        try:
            out = _capture_resampler.resample(frame)
        except Exception:
            continue
        for rf in (out if isinstance(out, list) else [out]):
            if rf is None:
                continue
            samples = rf.to_ndarray().flatten().astype(np.float32) / 32768.0
            if samples.size:
                capture_state.push_samples(samples)
    return frames


st.info("Click **START** below and just talk. It replies when you pause. Click **STOP** to end.")
webrtc_ctx = webrtc_streamer(
    key="voice",
    mode=WebRtcMode.SENDONLY,
    audio_receiver_size=4096,
    # VAD mode feeds frames to the background worker via the callback; Simple
    # mode leaves the callback off and the main thread polls audio_receiver
    # directly (the previous-version behaviour).
    queued_audio_frames_callback=(queued_audio_frames_callback if capture_mode == "vad" else None),
    # STUN is required for the browser mic to connect when the server is remote
    # (behind ngrok / a cloud GPU). For locked-down networks add a TURN server here.
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    # Browser-level cleanup at the source: suppress background noise, cancel
    # echo (so it doesn't hear its own TTS), and auto-level the mic.
    media_stream_constraints={
        "audio": {
            # Option C: disable the browser's echo-cancel / noise-suppress /
            # auto-gain so we archive TRULY raw mic audio. The pipeline then
            # applies a light in-code clean-up (normalize + high-pass) to the
            # copy that feeds ASR — see _clean_for_asr / RawAudioRecorder.
            "echoCancellation": False,
            "noiseSuppression": False,
            "autoGainControl": False,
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

import re as _re
_SENTINEL_RE = _re.compile(r"\[SEND_LINK:(\w+)\]|\[ESCALATE\]")


def _strip_sentinels(s: str) -> str:
    """Remove the silent [SEND_LINK:key] / [ESCALATE] control markers so they're
    never spoken or shown."""
    return _re.sub(r"\s{2,}", " ", _SENTINEL_RE.sub("", s)).strip()


def _act_on_sentinels(reply: str) -> None:
    """Fire the document-link send / expert escalation the LLM requested via a
    control marker. Uses the caller's phone (None here — the stub just logs)."""
    m = _re.search(r"\[SEND_LINK:(\w+)\]", reply)
    if m:
        from document_delivery import send_document_link
        result = send_document_link(None, m.group(1))  # phone from caller-ID in prod
        log.info("[doc-flow] link-send requested for service=%s -> ok=%s",
                 m.group(1), result.get("ok"))
    elif "[ESCALATE]" in reply:
        log.info("[doc-flow] escalation requested — would connect the customer to an expert")


def run_turn(samples: np.ndarray, text: str, asr_sec: float = 0.0,
             prelude: tuple[str, str] | None = None, vad_sec: float = 0.0):
    """LLM (stream) -> local TTS for one ALREADY-TRANSCRIBED utterance.

    ASR now runs in the background capture worker (off the audio path), so this
    receives the transcript directly. `prelude` is an optional (text, wav) canned
    line (e.g. a language-switch acknowledgement) played right after the user's
    turn is shown and before the generated reply. Returns (user, reply,
    produced_audio, dur).
    """
    import soundfile as sf
    in_wav = INPUT_DIR / f"utt_{int(time.time())}.wav"
    sf.write(str(in_wav), samples, TARGET_SR)
    audio_secs = samples.size / TARGET_SR
    st.session_state.session_clips.append(("user", str(in_wav)))

    text = (text or "").strip()
    if not text:
        return None, None, None, 0.0

    # Start this turn's stage-timing ledger. VAD + ASR already happened upstream
    # (in the capture worker) — seed them so the per-turn log shows the WHOLE
    # pipeline, then every stage below records into the same ledger.
    TURN.reset()
    TURN.add("vad", vad_sec)
    TURN.add("asr", asr_sec)

    render_message(transcript_box, "user", text, _log_msg("user", text))

    # Optional one-line prelude (e.g. "I'll continue in Tamil"), spoken before
    # the real reply — never a re-read of the intro.
    if prelude is not None:
        ptext, pwav = prelude
        _pts = _log_msg("assistant", ptext)
        llm.history.append({"role": "assistant", "content": ptext})  # seed context
        render_message(transcript_box, "assistant", ptext, _pts)
        if pwav:
            st.session_state.session_clips.append(("assistant", pwav))
            with reply_slot:
                components.html(speaking_html(Path(pwav)), height=150)

    # Bridge A (pre-LLM): clean romanized/mixed-script speech into native script
    # before the LLM sees it — also makes the LANGUAGE RULE's language-mirroring
    # unambiguous (a romanized Tamil sentence reads as English to a naive check).
    with TURN.track("xlit_llm"):
        llm_input = transliterator.normalize_for_llm(text) if transliterator else text

    # Instant acknowledgement: play a pre-cached filler in the user's language
    # right now, so they hear a response immediately while the real reply is
    # generated + synthesized (which takes ~10s locally).
    # Pick the filler language: if the caller pinned a reply language, the reply
    # will be in THAT language, so acknowledge in it too; otherwise mirror the
    # language actually detected in this utterance. Every served language has a
    # pre-cached filler, so non-en/hi/ta callers no longer get an English
    # "one moment" in front of a Tamil/Telugu/etc. reply.
    if target_lang:
        flang = target_lang
    else:
        try:
            from segmenter_v3 import detect_lang
            with TURN.track("route"):
                flang = detect_lang(text, default="en")
        except Exception:
            flang = "en"
    # fillers[lang] is a list of pre-cached native variants; rotate through them
    # so the same line doesn't repeat every turn.
    variants = fillers.get(flang) or fillers.get("en") or []
    fwav = None
    if variants:
        fwav = variants[st.session_state.chunk_ctr % len(variants)]
    if play_filler and fwav:
        with filler_slot:
            components.html(speaking_html(Path(fwav)), height=150)
        st.session_state.session_clips.append(("assistant", fwav))

    from text_chunker import SentenceChunker, WordChunker
    if chunk_mode.startswith("By sentence"):
        # Each full sentence is one TTS call, so segment_by_language +
        # plan_segment_voices see the whole sentence together (a short
        # trailing English word correctly borrows the sentence's own voice
        # instead of flipping to its own, isolated speaker), and normal-length
        # sentences don't trip Parler's short-phrase slow-pacing safeguard.
        chunker = SentenceChunker(max_chars=chunk_chars)
    else:
        # Word-group streaming: each group is synthesized + played as soon as
        # it's ready (set "Words per audio chunk" to 1 for true word-by-word).
        # Trade-off: each group is a separate, isolated TTS call — see the
        # "Speech chunking" help text for the voice/pacing side effects.
        chunker = WordChunker(words_per_chunk=words_per_chunk)
    import threading
    t1 = time.perf_counter()
    chunks_gen, _ = llm.stream_chat(llm_input)
    reply = ""
    idx = 0
    ttft = None

    # PIPELINED SYNTHESIS (Task 3): a background producer synthesizes each
    # sentence as the LLM streams it (so TTS overlaps LLM generation), logging
    # per-segment RTF. When the reply is complete we concatenate every segment
    # into ONE gapless clip and play it — the browser <audio> can't append, so a
    # single merged clip is how we get a gapless long reply. Replies are brief
    # now (Task 1), so synthesizing-then-playing keeps first-audio latency low.
    seg_q: "queue.Queue" = queue.Queue()
    produced: list[tuple[int, str, float]] = []   # (order, wav_path, audio_dur)
    synth_compute = [0.0]  # summed per-segment synthesis wall time

    def _producer():
        while True:
            item = seg_q.get()
            if item is None:
                break
            order, sentence = item
            # Bridge B (pre-TTS): flatten any English the LLM dropped into an
            # Indic sentence into one consistent script before synthesis.
            spoken = transliterator.normalize_for_tts(sentence) if transliterator else sentence
            try:
                ts = time.perf_counter()
                w, synth_sec, adur = tts.synthesize(spoken, index=order)
                wall = time.perf_counter() - ts
                synth_compute[0] += wall
                rtf = (wall / adur) if adur else 0.0
                log.info("[tts] segment %d: %.1fs audio in %.2fs (RTF %.2f)%s",
                         order, adur, wall, rtf, "  ⚠ slower than real-time" if rtf > 1.0 else "")
                produced.append((order, str(w), adur))
            except Exception:
                log.exception("TTS producer failed on segment %d", order)

    pthread = threading.Thread(target=_producer, name="tts-producer", daemon=True)
    pthread.start()

    def _enqueue(sentence: str):
        nonlocal idx
        sentence = _strip_sentinels(sentence)  # never speak [SEND_LINK]/[ESCALATE]
        if sentence.strip():
            idx += 1
            seg_q.put((idx, sentence))

    # Stream LLM tokens -> sentences -> enqueue for the producer to synthesize.
    for token in chunks_gen:
        if ttft is None:
            ttft = time.perf_counter() - t1
        reply += token
        reply_slot.markdown(f"🤖 {_strip_sentinels(reply)}")
        for sentence in chunker.push(token):
            _enqueue(sentence)
    for sentence in chunker.flush():
        _enqueue(sentence)
    llm_sec = time.perf_counter() - t1
    TURN.add("llm", llm_sec)  # note: overlaps tts_gen (producer synth as LLM streams)
    seg_q.put(None)
    pthread.join()

    # Concatenate all segments (in order) into one gapless clip and play once.
    produced.sort(key=lambda x: x[0])
    n_chunks = len(produced)
    total_audio = sum(a for _, _, a in produced)
    tts_sec = synth_compute[0]
    first_audio_at = None
    if produced:
        filler_slot.empty()
        with TURN.track("merge"):
            merged = merge_wavs([Path(w) for _, w, _ in produced], gap_s=0.0,
                                out_path=TTS_OUT_DIR / f"reply_{int(time.time())}_{idx:02d}.wav")
        if merged:
            st.session_state.session_clips.append(("assistant", str(merged)))
            first_audio_at = time.perf_counter() - t1
            slot = CHUNK_SLOTS[st.session_state.chunk_ctr % len(CHUNK_SLOTS)]
            st.session_state.chunk_ctr += 1
            with slot:
                components.html(speaking_html(merged), height=150)

    # Fire any document-link send / escalation the LLM requested, then store the
    # clean (marker-free) reply in the transcript.
    _act_on_sentinels(reply)
    reply = _strip_sentinels(reply)
    # Execution metadata for this assistant turn (persisted into session.json):
    # the per-stage timing breakdown + a resource snapshot.
    _timing = {k: round(v, 3) for k, v in TURN.snapshot().items()}
    _timing.update(ttft_s=round(ttft or 0, 3), first_audio_s=round(first_audio_at or 0, 3),
                   reply_audio_s=round(total_audio, 3), n_segments=n_chunks)
    try:
        _s = resmon.sample()
        _res = {"cpu_pct": round(_s.cpu_pct), "ram_gb": round(_s.ram_used_gb, 1),
                "gpu_util_pct": round(_s.gpu_util) if _s.gpu_ok else None,
                "vram_gb": round(_s.vram_used_gb, 1) if _s.gpu_ok else None}
    except Exception:
        _res = None
    _log_msg("assistant", reply, timing=_timing, resources=_res)
    # Per-stage timing for the sidebar monitor ("which stage is slow").
    st.session_state.last_stage_note = (
        f"ASR {asr_sec:.1f}s · LLM {llm_sec:.1f}s · TTS {tts_sec:.1f}s"
    )
    # Full per-turn breakdown: every component's time (VAD -> ASR -> route ->
    # xlit -> LLM -> TTS normalize -> TTS generate -> merge) so the bottleneck is
    # obvious, plus a COPY of the live resource stats (also shown in the sidebar).
    # llm and tts_gen overlap in wall-clock (TTS producer synthesizes as the LLM
    # streams), so the stage times sum to more than the end-to-end latency.
    stage_order = ["vad", "asr", "route", "xlit_llm", "llm", "tts_norm", "tts_gen", "merge"]
    try:
        res_note = " | " + resmon.sample().format_line()
    except Exception:
        res_note = ""
    print(
        f"[turn] audio {audio_secs:.1f}s | {TURN.format_line(stage_order)} "
        f"| ttft {ttft or 0:.2f}s first-audio {first_audio_at or 0:.1f}s "
        f"reply {total_audio:.1f}s ({n_chunks} seg){res_note}",
        flush=True,
    )
    return text, reply, n_chunks > 0, total_audio


def process_transcript(samples: np.ndarray, text: str, asr_sec: float = 0.0,
                       vad_sec: float = 0.0) -> bool:
    """Language handling + LLM+TTS+UI for one transcribed utterance. Shared by
    both capture modes. Returns False if it only asked for the language (no
    reply this turn), True otherwise. Mic muting is handled by each loop."""
    prelude = None
    if not st.session_state.get("lang_locked", False):
        from segmenter_v3 import detect_lang_scored
        with TURN.track("route"):
            dl, conf = detect_lang_scored(text)
        if dl != "en" and conf < LANG_CONF_THRESHOLD:
            # Ambiguous non-English guess: record the user's turn, ask which
            # language, and skip the LLM (stay unlocked so the next reply retries).
            import soundfile as sf
            in_wav = INPUT_DIR / f"utt_{int(time.time())}.wav"
            sf.write(str(in_wav), samples, TARGET_SR)
            st.session_state.session_clips.append(("user", str(in_wav)))
            render_message(transcript_box, "user", text, _log_msg("user", text))
            render_message(transcript_box, "assistant", LANG_ASK_TEXT,
                           _log_msg("assistant", LANG_ASK_TEXT))
            ask_wav = lang_prompts.get("_ask")
            if ask_wav:
                st.session_state.session_clips.append(("assistant", ask_wav))
                with reply_slot:
                    components.html(speaking_html(Path(ask_wav)), height=150)
            return False
        detected = dl if conf >= LANG_CONF_THRESHOLD else "en"
        st.session_state.detected_lang = detected
        st.session_state.lang_locked = True
        _logger = st.session_state.get("session_logger")
        if _logger is not None:
            _logger.set_metadata(language=detected)
        if detected != "en" and detected in LANG_SWITCH_ACK and lang_prompts.get(detected):
            prelude = (LANG_SWITCH_ACK[detected], lang_prompts[detected])
    run_turn(samples, text, asr_sec, prelude=prelude, vad_sec=vad_sec)
    return True


# ----------------------------------------------------------------------------
# Main turn loop (runs while the stream is live). Two capture modes:
#  - "vad":    trivial WebRTC callback -> ring buffer -> background VAD+ASR
#              worker -> results queue (overflow-proof, ASR off the audio path).
#  - "simple": the previous version — the main thread polls audio_receiver
#              directly, uses a plain energy threshold (no VAD), ASR inline.
# ----------------------------------------------------------------------------

if webrtc_ctx.state.playing:
    # Speak the intro once, right after START — before listening. Mic is paused
    # during the greeting so it isn't transcribed back.
    if not st.session_state.greeted:
        st.session_state.greeted = True
        st.session_state.session_id = time.strftime("%Y%m%d_%H%M%S")
        # Start the per-session JSON conversation log (continuous + crash-safe).
        # Transport-agnostic (see session_logger.py) so telephony can reuse it.
        # audio_capture reflects the CURRENT capture mode; updated to "raw saved,
        # cleaned-for-ASR" once the Option-C raw recorder is wired.
        _sess_dir = SESSIONS_DIR / st.session_state.session_id
        st.session_state.session_logger = SessionLogger(
            st.session_state.session_id, _sess_dir,
            metadata={
                "model": llm_model,
                "asr_model": whisper_model,
                "language": target_lang or "auto",
                "audio_capture": "raw saved, cleaned-for-ASR",
            },
        )
        # Option C: start the continuous TRULY-RAW mic recorder for this session.
        # Attached to capture_state so the WebRTC callback (background thread) can
        # write frames to it without touching st.*.
        capture_state.raw_recorder = RawAudioRecorder(_sess_dir / "raw_mic_audio.wav")
        # Lock the voice for this session (Task 5 stickiness): snapshot the gender
        # and named speaker chosen at START so they can't flip mid-conversation.
        st.session_state.session_gender = gender
        st.session_state.session_speaker_name = speaker_name
        # Language is auto-detected from the caller's FIRST reply (see below),
        # then locked for the rest of the session.
        st.session_state.lang_locked = target_lang is not None  # pinned = already decided
        st.session_state.detected_lang = target_lang
        asr.reset_session()  # clear the ASR language lock for the new session
        st.session_state.session_clips = [("assistant", greeting_wav)]
        _gts = _log_msg("assistant", greeting_text)
        llm.history.append({"role": "assistant", "content": greeting_text})  # seed context
        render_message(transcript_box, "assistant", greeting_text, _gts)
        capture_state.paused.set()
        with greeting_slot:
            components.html(speaking_html(Path(greeting_wav)), height=150)
        # Let the greeting start playing, then drop anything captured so far and
        # resume listening (echo-cancellation covers the tail).
        time.sleep(1.2)
        capture_state.ring.clear()
        capture_state.paused.clear()

    status.caption("🎧 Listening…")
    viz_slot.markdown(bars_html(None), unsafe_allow_html=True)

    if capture_mode == "vad":
        # ---- Decoupled + VAD: consume transcripts produced by the worker ----
        while True:
            if not webrtc_ctx.state.playing:
                break
            try:
                samples, text, asr_sec, vad_sec = capture_state.results.get(timeout=1)
            except queue.Empty:
                status.caption("🎧 Listening…")
                if time.time() - st.session_state.get("_mon_last", 0.0) >= resmon.interval:
                    st.session_state._mon_last = time.time()
                    refresh_monitor()
                continue
            except Exception:
                continue

            # Mute the mic (drop frames) for the reply so TTS isn't heard back.
            status.caption("💭 Thinking…")
            viz_slot.empty()
            capture_state.paused.set()
            try:
                process_transcript(samples, text, asr_sec, vad_sec)
            finally:
                refresh_monitor()
                time.sleep(0.3)
                capture_state.ring.clear()
                capture_state.paused.clear()
            status.caption("🎧 Listening…")

    else:
        # ---- Simple polling / no VAD: previous-version behaviour ----
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=TARGET_SR)
        buf: list[np.ndarray] = []
        speech_started = False
        last_voice = time.time()
        speech_start_ts = 0.0
        cooldown_until = time.time() + 0.5
        while True:
            if not webrtc_ctx.state.playing:
                break
            try:
                frames = webrtc_ctx.audio_receiver.get_frames(timeout=1)
            except queue.Empty:
                if time.time() >= cooldown_until:
                    status.caption("🎧 Listening…")
                if time.time() - st.session_state.get("_mon_last", 0.0) >= resmon.interval:
                    st.session_state._mon_last = time.time()
                    refresh_monitor()
                continue
            except Exception:
                continue

            now = time.time()
            if now < cooldown_until:  # ignore mic right after a reply (echo settle)
                buf, speech_started = [], False
                status.caption("🔊 Speaking…")
                continue

            batch: list[np.ndarray] = []
            for frame in frames:
                out = resampler.resample(frame)
                for rf in (out if isinstance(out, list) else [out]):
                    if rf is None:
                        continue
                    s = rf.to_ndarray().flatten().astype(np.float32) / 32768.0
                    if s.size == 0:
                        continue
                    batch.append(s)
                    if float(np.sqrt(np.mean(s ** 2))) >= rms_threshold:  # energy VAD
                        if not speech_started:
                            speech_started, speech_start_ts = True, now
                        last_voice = now
                    if speech_started:
                        buf.append(s)

            if batch:
                chunk = np.concatenate(batch)
                viz_slot.markdown(bars_html(chunk, color="#37d67a" if speech_started else "#3a4a6b"),
                                  unsafe_allow_html=True)
                status.caption("🗣️ Recording…" if speech_started else "🎧 Listening…")

            if speech_started:
                hit_cap = (now - speech_start_ts) >= max_utterance
                if ((now - speech_start_ts) >= min_speech and (now - last_voice) >= silence_timeout) or hit_cap:
                    utterance = np.concatenate(buf) if buf else np.zeros(0, dtype=np.float32)
                    buf, speech_started = [], False
                    if utterance.size > TARGET_SR * min_speech:
                        status.caption("📝 Transcribing & thinking…")
                        viz_slot.empty()
                        t0 = time.perf_counter()
                        text = _asr_fn(utterance)
                        asr_sec = time.perf_counter() - t0
                        if text.strip():
                            process_transcript(utterance, text, asr_sec)
                        refresh_monitor()
                        # drain backlog accumulated during synthesis, settle
                        end = time.time() + 0.5
                        while time.time() < end:
                            try:
                                webrtc_ctx.audio_receiver.get_frames(timeout=0.05)
                            except Exception:
                                break
                        cooldown_until = time.time() + 1.2
                        last_voice = time.time()
                        status.caption("🎧 Listening…")

    # Stream ended (STOP clicked) — persist the whole session's audio + transcript
    # (greeting + every user utterance + every reply chunk, in order) in one go.
    saved = save_session()
    if saved:
        log.info("Session saved: %s", saved.parent)
else:
    status.caption("⏸️ Click START above to begin.")
    viz_slot.empty()
    st.session_state.greeted = False  # greet again on the next START
    # Keep the mic unmuted for the next START.
    if "capture_state" in st.session_state:
        st.session_state.capture_state.paused.clear()
        st.session_state.capture_state.ring.clear()
