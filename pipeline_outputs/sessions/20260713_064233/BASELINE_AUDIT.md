# Baseline session audit — `20260713_064233`

**Session recorded:** 2026-07-13, ~06:31–06:48 (saved 06:48), on the pre-fix
`feature/live-assistant-settings-and-session-recording` code.
**Purpose:** BEFORE-changes baseline for the WebRTC/queue fix
(`fix/webrtc-pipeline-and-intro`). Read-only audit; no code was changed to produce it.

**Artifacts present in the session dir:** `conversation_audio.wav` (135.8 s,
mono, 44.1 kHz) and `transcript.txt` (39 user turns) — **nothing else**. No
per-session logs, timings, or metadata were saved (see §1.1).

---

## 0. TL;DR

- The session is actually **two back-to-back conversations** in one file — a GST
  registration attempt, then (after a second greeting) a PAN-card attempt.
- **The saved `conversation_audio.wav` contains only the *second* conversation.**
  `save_session()` resets the audio-clip list on every greeting but never resets
  the transcript, so audio and transcript cover **different spans**. This is a
  bug (§1.2).
- **ASR fidelity splits sharply between the two conversations:**
  - **Conversation 2 (the saved audio):** re-decoding the raw utterances with a
    clean, complete-file `large-v3` pass **agrees with the live transcript on
    13/14 turns (~93%)**. This audio was *not* badly corrupted.
  - **Conversation 1 (transcript-only):** heavily corrupted — **~50% of captured
    utterances contained no usable speech**, and multiple turns were transcribed
    into the **wrong language/script** (Spanish "Gracias", Punjabi/Gurmukhi for
    Tamil speech, garbled Malayalam).
- **Root cause of the corruption is confirmed to be at *capture* time, not
  decode time:** a clean offline `large-v3` re-decode of the *same* raw
  utterance files **reproduces the same garbage** (e.g. the Punjabi
  "ਚੈਨ੍ਨੀ ਤਮਲਿਨਾਡੁ" line comes out identically). You cannot un-drop frames by
  re-decoding — this directly constrains what Phase 5 can prove (§3.4, §5).

---

## 1. Pipeline trace

### 1.1 Stages and order (from code)

Per turn, the pipeline is **fully inline in one Streamlit thread**:

| # | Stage | Where |
|---|-------|-------|
| 1 | WebRTC mic capture (SENDONLY, `audio_receiver_size=4096`) | `live_assistant.py:610-612` |
| 2 | Frame pull loop `get_frames(timeout=1)` | `live_assistant.py:804-808` |
| 3 | RMS energy VAD + utterance buffering | `live_assistant.py:837-845` |
| 4 | Endpoint on silence/`max_utterance`, then `run_turn(utterance)` | `live_assistant.py:856-871` |
| 5 | Whisper ASR (`asr.transcribe`, allowed-lang constrained) | `live_assistant.py:651`, `asr_engine.py:66-115` |
| 6 | Bridge A — IndicXlit `normalize_for_llm` | `live_assistant.py:665` |
| 7 | Instant filler audio | `live_assistant.py:684-687` |
| 8 | LLM streaming (OpenAI/Groq) → sentence chunker | `live_assistant.py:704-748` |
| 9 | Bridge B — `normalize_for_tts` → Parler-TTS synth per sentence | `live_assistant.py:713-737` |
| 10 | `drain_receiver()` — **discards** mic backlog, cooldown | `live_assistant.py:875-876`, `762-769` |

**Timings for THIS session are not recoverable.** `logging_config.py` uses a
`StreamHandler` only (no file handler), so the per-turn `[turn] … ASR …s | LLM …s
| TTS …s` line (`live_assistant.py:752-758`) went to the user's terminal and was
not persisted. Per-stage timing is reintroduced in Phase 2 (monitor) and
captured live in Phase 5.

### 1.2 Errors / warnings / dropped-frame evidence

No log file exists, so overflow warnings can't be quoted directly. The
**mechanism** is unambiguous from the code, and the **symptoms** are visible in
the audio/transcript:

- **The overflow is structural.** Stages 5–9 (`run_turn`) run *inline* in the
  same loop that pulls frames (stage 2). LLM+TTS take ~10–20 s per turn, during
  which `get_frames()` is **not called**, so the WebRTC receiver's fixed-size
  queue (`audio_receiver_size=4096`) fills and `streamlit-webrtc` drops frames.
  streamlit-webrtc logs `Queue overflow. Dropping frames.` when this happens.
- **`drain_receiver()` then throws away whatever backlog survived**
  (`live_assistant.py:875`), so the **start of the next utterance is lost**.
- **Symptom in data:** of **46 captured utterances in conversation 1, 23 (~50%)
  decode to empty/no-speech** even with `large-v3` — consistent with utterances
  truncated to near-silence by dropped frames + discarded backlog.
- **Session-save bug:** `save_session()` merges `st.session_state.session_clips`
  (`live_assistant.py:343`), but that list is **reset on every greeting**
  (`live_assistant.py:788`) while `history` is not. The second greeting wiped
  conversation 1's audio, so the saved WAV holds only conversation 2 — even
  though the transcript holds both.

---

## 2. Full conversation (verbatim, in order)

### Conversation 1 — GST registration (transcript only; audio was overwritten)

```
Assistant: Hi, this is Rohit Sharma from Vakilsearch. I help get your documents ready for whichever of our services you need. Which service can I help you with today?
You: Gracias.
Assistant: Sorry, I can only assist in English or Indian languages. Which service do you need help with?
You: I want GST registration
Assistant: Great! First, I need your PAN card. Can you provide that?
You: Yes.
Assistant: Perfect! Next, please share your business's legal name.
You: free time
Assistant: Could you please clarify the legal name of your business?
You: Arul Infrastructure Private Limited
Assistant: Got it! Now, can you tell me the type of business activity you will be doing?
You: construction.
Assistant: Thanks! Next, please provide your business address.
You: ਚੈਨ੍ਨੀ ਤਮਲਿਨਾਡੁ
Assistant: I need the full address, including the street name and area. Can you share that?
You: பார்த்துக்கொள்ளலாம்.
Assistant: I still need the complete address for your business in Chennai. Can you provide that?
You: 51-22 nelpundram second street
Assistant: Thanks! Now, can you provide your mobile number for communication?
You: 98 98 98 98 98
Assistant: Got it! Lastly, please share your email address.
You: நீங்களே ஒரு கண்ணை கொடுத்தீங்கனா உங்கே அது
Assistant: Could you please provide your email address for the registration process?
You: Hello.
Assistant: I need your email address for the GST registration. Can you share that?
You: ਮੈ ਮੁਡੇ ਉਟੇ ਮੁ ਉਟੇ ਮੁਡੇ ਉਲਦਾ ਰਿਂਚੇ
Assistant: I didn't catch that. Can you please provide your email address clearly?
You: arul at gmail.com
Assistant: Thanks! Now, could you provide the PAN card details for the company?
You: 56, 76, 98, EEE, EEE.
Assistant: I need the full PAN number format, which should be four letters, followed by four digits, and then one letter. Can you repeat that?
You: 98 72
Assistant: I need the complete PAN number, including the letters. Can you provide that?
You: A is it, F is it, 98, 72, F.
Assistant: Thanks! So, the PAN is AIF9872F. Next, can you provide the name of the company you want to register?
You: The fan is wrong. Fan number is wrong.
Assistant: Could you please repeat the correct PAN number for me?
You: A, Z, F, Z, 98, 72, F.
Assistant: Got it! The PAN is AZF9872F. Now, what is the proposed name of your company?
You: The fan is wrong. You have missed an EZ in LX2F.
Assistant: I'm sorry for the confusion. Can you clarify the correct PAN number again?
You: is it yep is that 98 72 yep
Assistant: I still need the complete PAN number in the format of four letters, four digits, and one letter. Can you provide that?
You: if is it
Assistant: I need the full PAN number again. Please provide it in the correct format.
You: let me say the letters first a is that if is it
Assistant: I understand you're providing letters. Please give the complete PAN number including all letters and digits.
You: is it yep is it 98 72 yep
Assistant: I still need the full PAN number format. Please provide it as four letters, four digits, and one letter.
You: is it yep is it 98 72 yep
Assistant: I need the complete PAN number in the correct format. Please include all letters and digits clearly.
```

### Conversation 2 — PAN card (this is the audio in `conversation_audio.wav`)

```
Assistant: Hi, this is Rohit Sharma from Vakilsearch. I help get your documents ready for whichever of our services you need. Which service can I help you with today?
You: I want PAN card registration.
Assistant: I can help with that! First, can you provide your full name as it should appear on the PAN card?
You: Arul Ranganathan.
Assistant: Got it! The name is Arul Ranganathan. Next, can you provide your date of birth?
You: 12, 1997.
Assistant: I need the full date of birth, please include the day as well.
You: December 12, 1997.
Assistant: Thanks! The date of birth is December 12, 1997. Now, can you provide your address for the PAN application?
You: black number 63.
Assistant: I need the complete address, including the street name, city, and state. Can you provide that?
You: No. 63-21 Venkatesh Nagar 2nd Street, Gurugambakkam, Chennai 92.
Assistant: Great! The address is No. 63-21 Venkatesh Nagar 2nd Street, Gurugambakkam, Chennai 92. Next, can you provide your mobile number?
You: No, the address is Gurugambakam. It's not Gurugambakam. It's Virugambakam.
Assistant: Got it! The correct address is Gurugambakkam. Now, can you provide your mobile number?
You: nine three eight two eight double four triple five
Assistant: Thanks! The mobile number is 9382844555. Now, can you provide your email address?
You: என்னுடைய email address.
Assistant: சரி, உங்க email address என்ன?
You: arul at 97 gmail.com
Assistant: I need the full email format, including the "@" symbol. Can you repeat that?
You: கொஞ்சம் மறுபடியும் சொல்லுங்க.
Assistant: Sure! I need your email address in the format "name@domain.com". Can you provide that?
You: आरुल अट जी
Assistant: I need the full email address in the correct format, like "arul@gmail.com". Can you provide that?
You: arul at gmail.com
Assistant: Thanks! The email address is arul@gmail.com. Next, can you provide your PAN number?
You: I am registering the PAN number. How will I get the PAN number?
Assistant: For PAN registration, I need your details to apply. Can you provide your name as per your ID?
```

---

## 3. ASR fidelity

Method: each raw per-utterance `utt_*.wav` on disk was **re-transcribed offline
with `large-v3`** (complete-file decode, same allowed-language constraint
`{en,hi,ta,te,kn,ml}` as the app) and compared to the live `You:` line. Where the
two **agree on garbage**, the fault is in the captured audio; where they
**disagree**, decode-time behaviour (model size / hallucination) contributed.

### 3.1 Conversation 2 (saved audio) — mostly faithful

13 of 14 turns are **identical** between the live transcript and the clean
`large-v3` decode. Only one material divergence:

| Live transcript | Clean `large-v3` | Verdict |
|---|---|---|
| "black number 63." | "sixty three" | live inserted phantom words ("black number") |
| (all other 13 turns) | identical | ✓ |

Note "आरुल अट जी" (turn: user spelling their email) is a mis-transcription of
spoken English into Devanagari — **but it is identical in both decodes**, i.e.
capture/model behaviour, not this session's frame-drop bug.

**Conversation-2 divergence ≈ 7% (1/14).** The saved baseline audio was clean.

### 3.2 Conversation 1 (transcript only) — heavily corrupted

Selected turns, live vs clean `large-v3` decode of the same raw file:

| # | Live transcript `You:` | Clean `large-v3` of same file | Flag |
|---|---|---|---|
| 1 | "Gracias." | "" (no-speech) | wrong-language **hallucination**; clean decode rejects it as silence |
| — | "free time" | "free time" | garbage in both (mis-heard short reply) |
| — | "ਚੈਨ੍ਨੀ ਤਮਲਿਨਾਡੁ" (Punjabi) | "ਚੈਨ੍ਨੀ ਤਮਲਿਨਾਡੁ" (Punjabi) | wrong-script, **identical** → capture-level. Likely user said "Chennai Tamil Nadu" |
| — | "பார்த்துக்கொள்ளலாம்." | "பார்த்துக்கொள்ளலாம்." | garbled Tamil, identical |
| — | "நீங்களே ஒரு கண்ணை கொடுத்தீங்கனா உங்கே அது" | (identical) | garbled Tamil, identical |
| — | "ਮੈ ਮੁਡੇ ਉਟੇ ਮੁ ਉਟੇ ਮੁਡੇ ਉਲਦਾ ਰਿਂਚੇ" (Punjabi) | "മാധിക്മണേ അടെം പണ്ച്…" (Malayalam) | garbage in both, **different scripts** → decode-time nondeterminism on corrupt audio |
| — | PAN letters: "56,76,98,EEE,EEE" / "A is it, F is it…" / "is it yep is it 98 72 yep" | (same) | prolonged mis-recognition of spelled letters/digits; user repeatedly corrects ("The fan is wrong") |

**Capture-level counts (conversation 1):** 46 utterances captured; **23 decode to
empty even with `large-v3`** (~50% no usable speech); of the ~25 live `You:`
lines, **at least 5 are wrong-language/garbled** and a further block (the PAN
letter/digit turns) is materially mis-recognized. **Roughly a third of
conversation-1 turns are materially wrong**, on top of the ~50% empty-captured
utterances.

### 3.3 Why the wrong languages appear

`WhisperASR._detect_allowed_language()` (`asr_engine.py:66-76`) constrains
detection to `{en,hi,ta,te,kn,ml}`. But on corrupted/near-silent audio the mel
step can throw, and the `except` falls back to `language=None`
(`asr_engine.py:81-85`) → **unconstrained** Whisper, which is free to pick
Spanish/Punjabi/etc. and hallucinate. So the frame-drop damage manifests as
out-of-allowed-set transcriptions.

### 3.4 Consequence for the fix (important)

Because the wrong-language garbage is **reproduced by a clean re-decode of the
same files**, the damage is in the recorded audio. **Re-running these baseline
files through the fixed pipeline cannot recover the lost words.** The honest
before/after in Phase 5 therefore needs a **fresh live recording** on the fixed
pipeline; re-decoding the old files only demonstrates that the corruption was at
capture (deterministic garbage), which is itself a useful negative control.

---

## 4. Document-collection flow

**The flow is entirely LLM-prompt-driven — there is no deterministic checklist
engine.**

- Persona + rules live in `DOC_AGENT_BASE_PROMPT` (`live_assistant.py:87-100`),
  slotted with a per-service task block from the `SERVICES` registry
  (`live_assistant.py:102-213`) via `build_doc_agent_prompt()`
  (`live_assistant.py:237-251`).
- The service is chosen in the sidebar (default **Auto**); in Auto the prompt
  tells the model to *first ask which service*, then collect that service's
  documents. Here the caller picked GST, then PAN.
- **"What to ask next" is decided by the LLM**, one item at a time, from the
  checklist embedded in the service's task string (e.g. GST task lists PAN,
  Aadhaar, photo, proof of business, address proof, bank proof, email/mobile).
  There is no code that tracks which items are collected — the model infers it
  from conversation history each turn.
- Ordering in this session: service → PAN → legal name → activity → address →
  mobile → email → PAN details (GST); and name → DOB → address → mobile → email
  → PAN (PAN card). Order matches the checklist text, confirming it is
  model-driven, not code-driven.
- **Observed failure mode:** because there is no server-side validation of
  collected values, the assistant accepted ASR garbage (e.g. confirmed a PAN of
  "AIF9872F" then "AZF9872F" from mis-heard letters) and looped on the email/PAN
  fields when ASR kept failing — the corrupted ASR turns drove the whole
  conversation off the rails.

---

## 5. What this baseline establishes for measuring the fix

1. **Primary metric:** wrong-language rate + empty-utterance rate + turn-level
   transcript divergence. Baseline (conversation 1): ~50% empty-captured, ~⅓ of
   turns materially wrong, ≥5 wrong-language lines.
2. **Secondary:** per-stage timings and queue-overflow warning count during a
   live turn (both unavailable for this session; captured live in Phase 5).
3. **Control:** conversation 2 shows the pipeline *can* transcribe faithfully
   (~93%) when frames aren't dropped — so the target is to make every
   conversation behave like conversation 2.
4. **Method constraint:** the before/after must use a **fresh live recording**;
   re-decoding these files is only a capture-corruption control (§3.4).
