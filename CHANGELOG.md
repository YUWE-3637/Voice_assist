# Changelog

A running log of changes made to this codebase, newest first. Each entry notes
the date, the files touched, what changed, and why.

## 2026-07-15 — branch `fix/codeswitch-english-voice`

### Conversation logging — structured JSON + raw audio (Option C)
New `session_logger.py` — **transport-agnostic** (reusable for the telephony
production path, not tied to Streamlit/audio). Each session is persisted as a
pretty-printed `session.json`, **continuously** (atomic temp+rename write after
every message, so a crash never loses or corrupts history): full message list
(`timestamp`, `role`, `content`), per-assistant-turn **execution metadata** (the
stage-timing breakdown + a CPU/RAM/GPU snapshot), and `metadata{model, asr_model,
language, duration_seconds, audio_capture}`. Raw audio (**Option C**): disabled
the browser echo-cancel / noise-suppress / auto-gain and added a continuous
`RawAudioRecorder` that archives the **truly-raw** mic (`raw_mic_audio.wav`,
native rate, no VAD/trim/resample/denoise), while a light in-code high-pass +
normalize (`_clean_for_asr`) is applied **only** to the copy fed to Whisper so
recognition doesn't suffer. Processed `conversation_audio.wav` and `transcript.txt`
are kept alongside. Wired into `live_assistant.py` via the existing `_log_msg` hook.

### Repeated-acknowledgement fix (ठीक है / சரி said 3×)
On a language-switch turn the caller heard the same acknowledgement three times —
the switch-ack, the filler, and the LLM reply all opened with the ack word. Kept
the switch-ack as the single acknowledgement; removed the leading ack word from
all five Indic filler variants (`fillers.json`); de-leaded the few-shot examples
the model was copying and added an explicit OPENING rule (`live_assistant.py`).
Verified 16/16 samples (Tamil + Hindi) now open straight with content.

### Session ASR-validation findings (filed for follow-up)
Re-ran a live session's audio through ASR against its transcript: found a
**critical Tamil TTS repetition-loop** (a phrase looped ~7× / 15s), the live ASR
mishearing "MSME"→"MSc" on a short isolated utterance (needs acronym biasing +
explicit model-toggle propagation — the Whisper model isn't in `cap_key`), an
over-eager escalation on a supported service, and a Task-1 regression (English
reciting the full document list). Added to the pending-changes list.



### Code-switch document-list distortion — fixed (single voice preserved)
Root-caused by ASR-ing the saved session audio (`pipeline_outputs/sessions/…`)
back against the transcript: the garble was NOT a voice-routing problem. Two
real causes, both fixed while keeping the whole reply on one voice:
- **Spaced acronyms.** The text emits `G S T` / `N O C`, which miss the curated
  lexicon keys (`GST`→ஜி எஸ் டி, `NOC`→என் ஓ சி) and fall through to rough
  per-letter transliteration (`ன் ஒ க்` gibberish). New
  `collapse_spaced_acronyms()` in `tts_normalize_v3.py` collapses `G S T`→`GST`
  before lexicon lookup so the curated spelling wins.
- **Long dense segments babble.** A ~67-char transliteration-heavy segment
  degrades into babble in Parler while ≤43-char runs are clean. Added an adaptive
  cap (`_segment_char_cap`, `TTS_MAX_TRANSLIT_CHARS=42`) in `code_switch_tts_v3.py`
  so Latin-dense segments split into the clean zone; pure-native keeps 180.
Verified by re-synthesizing + ASR (Tamil & Hindi): document terms now
intelligible, all on the single session voice. Regression tests added
(`tests_multilang.py`).

### pipeline_outputs reorg
Per-turn WAVs sorted into `input/` (mic + utterances) and `output/` (TTS
segments, merged replies); `verify/` for test clips; `sessions/` + `cache/`
untouched. `live_assistant.py`, `streamlit_app.py`, `verify_tts_normalization.py`
now write to the subdirs; the existing ~1300 flat files were migrated.

### Per-component pipeline timing + resource log
New `stage_timing.py` (thread-safe per-turn ledger). The `[turn]` log now breaks
down every stage — vad / asr / route / xlit / llm / tts_norm / tts_gen / merge —
plus a copy of the live resource stats (CPU/RAM/GPU/VRAM), to locate the latency
bottleneck. Instrumented VAD (`audio_capture.py`), the engine's normalize-vs-
Parler-generate split (`code_switch_tts_v3.py`), and the turn flow
(`live_assistant.py`). Sidebar resource display unchanged.

### WhatsApp-style transcript
`live_assistant.py`: the conversation now renders as chat bubbles (caller
right/green, assistant left/grey) with a per-message timestamp, replacing the
stacked `st.chat_message` layout. HTML-escaped, dark-mode aware.

### TTS latency investigation — torch.compile ruled out (negative result)
Confirmed the model is `ai4bharat/indic-parler-tts`: ~938M params (Parler-TTS
*Mini* scale, not Large), bf16 + flash-attention already on the decoder.
Bottleneck = the autoregressive DAC decode (RTF ~1.3, but GPU contention with the
Windows workload swings it ±16%). Prototyped static-cache + `torch.compile`:
static cache needs a version shim (`parler_tts 0.2.2` vs `transformers 4.46`
`max_batch_size`→`batch_size`), gives no speedup alone, and *changes* the audio
(EOS/length); compile without static cache = ~5% (inside the contention noise)
and still alters output. Verdict: don't pursue compile on this env — leverage is
reducing GPU contention + in-code encoder-output caching / sentence batching.
Investigation only, no runtime code changed. (Also filed: a voice-aware crossfade
guard for later — the 80ms `_join_segments` crossfade could bleed two speakers if
voice-switching ever returns; currently masked by the single-voice fix.)

## 2026-07-14 — branch `fix/webrtc-pipeline-and-intro`

### Conversational audio & register (6 fixes)
A Phase-0 audit first (DONE/PARTIAL/NOT-DONE per task) with a path-parity check;
skipped what was already correct. Root-cause for the register drift found and
reported before fixing. Fixes:
- **Task 1 — brief spoken summary.** The agent no longer recites all ~7
  documents; it speaks a brief flowing summary and sends the full list with the
  upload link (`live_assistant.py` prompt).
- **Task 2 — terminated list items.** `speak_enumerations` now emits each item as
  its own terminated sentence with positional connectors (முதலாவது…. அடுத்தது….
  கடைசியா….), so the chunker splits between items and the pause lands there.
- **Task 3 — pipelined TTS.** A producer thread synthesizes ahead of playback
  (TTS overlaps LLM streaming), logs per-segment RTF, and the reply plays as ONE
  gapless merged clip (the browser can't append to a playing <audio>).
- **Task 4 — native fillers.** New `fillers.json`: 2-3 hand-tuned, native-script,
  zero-loanword variants per language, synthesized RAW (new `raw=`/`normalize=`
  bypass — never transliterated), pre-cached per (lang, speaker), voiced by the
  session's sticky speaker, rotated per turn. streamlit_app's English filler now
  sources from the same file.
- **Task 5 — no fabricated voices.** Removed the fabricated "described" male Tamil
  voice; `speakers.json` records only real speakers. A missing gender falls back
  to the same language's available voice (Tamil male → Tamil female), never
  English, never fabricated; the UI surfaces it; gender/speaker are sticky per
  session (`resolve_speaker`, `available_genders`).
- **Task 6 — register root cause.** The modern-Tamil persona dropped to formal
  *for the document list* because the LLM was translating the English document
  phrases into literary Tamil ("of the applicant" → "விண்ணப்பதாரரின்"). Largely
  self-fixed by keeping English in Latin (earlier work); hardened with permanent
  full-system-prompt logging (fastest diagnostic) and a colloquial doc-list
  few-shot. Verified: reply stays colloquial throughout, zero formal markers.
- **Path parity noted:** the doc-collection flow + register prompt are
  live-app-only (streamlit_app/CLI use the general assistant); normalizer and
  served-language set are live in all three paths.

### Doc-flow TTS: no Latin to an Indic voice, correct terms, natural lists
The long, term-dense Tamil/Hindi document replies were coming out garbled (mixed
Latin/native script, an incoherent "cancelled cheque" line, robotic "1. 2. 3."
lists).

- **Files:** `tts_normalize_v3.py`, `tts_adapter.py`, `code_switch_tts_v3.py`,
  `live_assistant.py`, `gen_pronunciation_data.py`, `pronunciation_lexicon.json`,
  `transliteration_map.json`, `document_delivery.py`, `tests_multilang.py`
- Audit finding: **every TTS path already applies normalization** — the causes
  were LLM-side transliteration + rough auto-transliteration + silent validation,
  not a missing normalizer.
  - **Task 1:** `validate_normalized()` now RAISES `ResidualLatinError` when Latin
    would reach an Indic voice (regression tripwire; digits/symbols error-logged).
  - **Task 2:** the LLM must write English loanwords in plain **Latin** and NOT
    transliterate them itself; the normalizer owns all transliteration
    deterministically. This alone fixed the item-7 garble (`cancelled cheque`).
  - **Task 3:** pinned the document vocabulary (no/objection/incorporation/
    partnership/deed/size/statement/electricity/bill/rent/upload/secure/applicant/
    cancelled/cheque/owner/aadhaar) as curated loanwords per language, so terms
    render correctly instead of via IndicXlit's rough guess.
  - **Task 4:** numbered lists are spoken as natural ordinals per language
    (`speak_enumerations`, wired into the shared adapter) + the prompt forbids
    `1. 2. 3.`; non-list numbers (No. 5, "2 months") are untouched.
  - **Task 5:** the GST data was NOT corrupt (confirmed); added a loud validator
    (`MalformedServiceData`) rejecting malformed/incomplete entries at load.
  - **Follow-up:** substantial English phrases inside an Indic reply now also fold
    into the Indic voice, so a Tamil/Hindi reply is voiced entirely in that
    language — zero Latin reaches TTS.
- **Verified:** the GST-documents request in **both Tamil and Hindi** yields zero
  Latin and zero ASCII digits reaching TTS, zero English-voice segments, correct
  domain-term pronunciations, natural spoken ordinals, and a coherent item 7
  (`கேன்சல்ட் செக்`). Full `tests_multilang.py` suite passes.

## 2026-07-13 — branch `fix/webrtc-pipeline-and-intro`

Live-testing round. A baseline session (`pipeline_outputs/sessions/20260713_064233`,
audited in that folder's `BASELINE_AUDIT.md`) exposed a chain of issues; fixed in
phases + four independent tasks, each its own commit.

### Phase 2 — CPU+GPU resource monitor
- **Files:** `resource_monitor.py` (new), `pipeline.py`, `live_assistant.py`
- Cheap `ResourceMonitor` (psutil CPU/RAM + nvidia-ml-py GPU util/VRAM/temp,
  handle reused) + `StageTimer` (ASR/LLM/TTS). CLI `--monitor-interval N`;
  Streamlit sidebar panel with per-turn timings. Deps: `nvidia-ml-py`, `psutil`.

### Phase 3 — decouple ASR from the WebRTC frame path (+ Simple-mode toggle)
- **Files:** `audio_capture.py` (new), `live_assistant.py`
- Root cause of the baseline corruption: ASR+LLM+TTS ran inline in the frame
  loop, so `get_frames()` wasn't called for ~10-20s/turn, the receiver queue
  overflowed and `drain_receiver()` discarded the backlog — clipping the start
  of each utterance (empty/wrong-language transcripts). New pipeline: trivial
  WebRTC callback → bounded `RingBuffer` (drop-oldest, **counted**) → background
  `CaptureWorker` (webrtcvad default / silero optional endpointing, pre-roll,
  ASR off the audio path, logs real-time factor). Mic paused during greeting/TTS.
- **Capture-mode toggle:** live testing showed some networks don't deliver frames
  to the callback (sits on "Listening"). Added "Simple polling / no VAD
  (previous version)" — the main thread polls `audio_receiver` with an energy
  threshold, ASR inline — confirmed working. Deps: `webrtcvad`, `silero-vad`.

### Phase 4 — Zolvit intro + auto language switch
- **Files:** `live_assistant.py`
- Removed the fake human name; introduces as the Zolvit Assistant. First reply
  auto-detects language (`detect_lang_scored`, reused) → one-line spoken
  switch-ack in that language (not a re-intro) → continues; low-confidence →
  asks which language.

### Fix — user voice fast-forwarded in saved session audio
- **Files:** `live_assistant.py` (`merge_wavs`)
- Mic clips (16 kHz) and TTS clips (44.1 kHz) were concatenated without
  resampling and written at the last clip's rate, so the user's voice played
  ~2.76× too fast in the saved log. Now resamples every clip to the common
  (max) rate first.

### Task 1 — ASR session language lock (no Hindi/Urdu/Tamil drift)
- **Files:** `asr_engine.py`, `live_assistant.py`, `pipeline.py`
- `SERVED_LANGUAGES={en,hi,ta,te,kn,ml}` (excludes Urdu) as the single candidate
  set in BOTH paths (the CLI previously allowed all 17 speakers.json langs —
  the source of Punjabi/Urdu drift). Detect the language once from an early
  confident (>=0.5), long-enough (>=1s) utterance, then pass it explicitly every
  turn (no re-detect); prefer the lock on short/low-confidence clips; never fall
  through to Whisper's unconstrained set. Logs detected/confidence/lock per call.

### Task 2 — Tamil male/female voices (registry bug) + gender audit
- **Files:** `speakers.json`, `code_switch_tts_v3.py`, `live_assistant.py`
- Indic Parler-TTS has no named male Tamil speaker (Jaya and Kavitha are both
  female), but the registry mapped `ta.male=Jaya`, so the toggle switched between
  two female voices. `ta.male` is now a DESCRIPTION-based male voice (kept stable
  by the pinned generation seed); `ta.female` stays Kavitha. Registry iterators
  skip the new `_note` metadata key. Audit: other languages' labels are
  consistent by name (the model card states no genders). Verified: female 192 Hz
  vs male 81 Hz, male byte-identical across runs.

### Task 3 — "AI" pronounced as a word ("ayee")
- **Files:** `live_assistant.py`, `pronunciation_lexicon.json`,
  `gen_pronunciation_data.py`, `tts_normalize_v3.py`, `tests_multilang.py`
- Copy now says "automated assistant" (avoids the acronym) — primary fix. Added
  `AI` as say-as-letters per language (+ to the generator). New
  `warn_uncovered_acronyms()` coverage guard scans `\b[A-Z]{2,}\b` before TTS and
  warns for any acronym not curated for the active language, so future copy is
  caught in logs, not by ear.

### Task 4 — never capture IDs by voice; upload-link flow
- **Files:** `service_documents.json` (new), `document_delivery.py` (new),
  `live_assistant.py`
- Whisper mis-hears spelled IDs (a wrong PAN = rejected filing). The agent now
  explains which documents a service needs (from the VERIFIED
  `service_documents.json`, never model memory), reads them back, and sends a
  link to UPLOAD them via `send_document_link(phone, service)` (interface stub;
  channel undecided; phone never captured by voice). It is forbidden to ask for
  PAN/GST/Aadhaar/ID/email/phone by voice; unknown service → expert handoff.
  Control markers `[SEND_LINK:<key>]`/`[ESCALATE]` are stripped from speech and
  fire the action. Verified: FSSAI query returns the exact verified doc list + a
  link-send, with no ID asked by voice.

### Fixes from the live Tamil+English verification session
- **Files:** `tts_normalize_v3.py`, `code_switch_tts_v3.py`, `tests_multilang.py`
- **"No Objection Certificate" → "number Objection Certificate":** `"No"`/`"no"`
  was expanded to "number" unconditionally. Now only before a digit ("No. 5",
  "Flat No 12"); bare "No" and "No Objection Certificate" are left alone.
- **Native Tamil voiced by the English speaker (speaker overlap):** in
  `plan_segment_voices` "unified" mode, a sentence splitting into a short Tamil +
  short English fragment could put the Tamil text on the English voice (char-
  count tiebreak favoured the longer English fragment). Now an Indic segment
  always keeps its own voice; only English fragments borrow, and the dominant
  fallback prefers the Indic language — so a Tamil reply is one Tamil voice with
  inline English (PAN, GST, NOC) folded in.

### Note — dependency caveat (uv + fairseq)
Each `uv add` re-pulls the broken `fairseq==0.12.2` as a transitive dep; the
working `fairseq-fixed==0.12.3.1` must be reinstalled into the venv afterward
(`uv.lock` still references 0.12.2 — a `uv sync` re-breaks it).

## 2026-07-10 (part 4)

### Fix: speaker voice drifts between streamed sentences (Parler sampling)
- **Files:** `code_switch_tts_v3.py`
- **What:** Reported: "if spoken in Tamil the speakers change in between,
  heavily distracting." Root cause: `ai4bharat/indic-parler-tts` ships a
  `generation_config` with `do_sample=true`, so every `model.generate()`
  call samples a fresh voice realization from the speaker description.
  `model.eval()` only disables dropout — it does not make sampling
  deterministic. In the streaming live assistant each sentence is its own
  `synthesize()` → its own `generate()`, so a pure-Tamil reply flipped
  timbre sentence-to-sentence even though every sentence used the same
  Tamil speaker. Fix: re-seed `torch` to a fixed `GENERATION_SEED` before
  every decode in `_generate_array`, pinning each speaker description to
  one stable voice; different descriptions still sound different.
- **Verified (GPU):** two independent `synthesize()` calls of the same
  Tamil text now produce bit-identical audio (max abs diff 0.0). A
  different seed produces different audio, confirming generation was
  genuinely stochastic before and the seed now controls it.

### Enhance: dynamic service support + fillers in every served language
- **Files:** `live_assistant.py`
- **What:** Two requests.
  1. *All legal services.* The document-collection agent hardcoded company
     incorporation in both the system prompt and the spoken greeting, so it
     always steered callers to company registration. Refactored the prompt
     into a service-agnostic base (`DOC_AGENT_BASE_PROMPT`) plus a `SERVICES`
     registry — Auto-detect (default), company/LLP/OPC, GST, income tax/ITR,
     trademark, MSME/Udyam, licences, and property/legal deeds — each with
     its own document checklist and tailored greeting. Added a "Service"
     selector to the sidebar: "Auto" has the agent ask the caller which
     service they need and adapt; the rest go straight into one checklist.
  2. *Fillers for all languages.* `FILLER_TEXTS` only covered en/hi/ta, so
     Telugu/Kannada/Malayalam callers heard an English "one moment" before a
     native reply. Added te/kn/ml translations and made the picker prefer the
     pinned reply language when set, else the detected one.

## 2026-07-10 (part 3)

### Enhance: English pronunciation lexicon + gap-driven loanwords
- **Files:** `pronunciation_lexicon.json`, `tts_normalize_v3.py`,
  `transliteration_map.json`, `gen_pronunciation_data.py`,
  `tests_multilang.py`
- **What:** Two related gaps found by re-examining a real logged
  conversation:
  1. `normalize_for_voice()` only ever consulted `pronunciation_lexicon.json`
     for Indic voices — the "en" block was dead code, so the English voice
     fell back entirely to the legacy `expand_acronyms()` table. This meant
     PAN/TAN were letter-spelled ("pee ay en") in English but spoken as
     words in every Indic language, and newer acronyms already present in
     the Indic lexicons (OPC/DGFT/TM/IP/NGO) were missing for English.
     Filled out the "en" block with all 40 acronyms (matching each term's
     say=word/letters convention to how the Indic languages already say it),
     and made `normalize_for_voice()` consult the lexicon for English too,
     before `expand_acronyms()`.
  2. The real conversation's Tamil sentence asking about identity proof,
     passport, voter ID, and driving licence had no curated loanword entries
     for those words, so they fell through to rough auto-transliteration.
     Added identity/proof/passport/voter/mobile/photo/driving/licence/
     signature to the shared `LOANWORDS` table (propagates to all 16
     languages) and hand-curated Tamil's forms directly, then regenerated
     both data files.
- **Verified:** `tests_multilang.py` — 145/145 checks pass, including new
  assertions for each loanword in Tamil/Hindi and the original real
  sentence (`"proof எது? passport, voter ID, அல்லது driving licence?"`),
  which now renders fully in Tamil script with no bare Latin left over.

## 2026-07-10 (part 2)

### Fix: speaker voice flips and slow-motion pacing on code-switched sentences
- **Files:** `live_assistant.py`
- **What:** Reported after a real mixed Tamil/English test conversation
  (session-recorded, transcript + audio saved via the feature above):
  the assistant's voice would unexpectedly switch to a different speaker on
  English words, and speech sounded muffled/stretched, "as if someone
  speaking in slow motion." Root-caused from the exact per-segment server
  logs of that session:
  - **Voice flip.** `live_assistant.py` streamed replies via `WordChunker`,
    synthesizing fixed 2-3 word groups as separate, isolated TTS calls.
    `plan_segment_voices()`'s "unified" mode folds a short fragment in a
    different language into the surrounding voice, but only within ONE call
    — a word-group with no neighbours has nothing to borrow from. Reproduced
    live: "...voter ID, அல்லது" (its own word-group) stayed on the Tamil
    voice (Jaya), but the very next word-group, "driving licence?" — really
    just the tail of the same sentence — had no Tamil neighbour in ITS call
    and flipped to the English voice (Thoma).
  - **Slow-motion pacing.** Nearly every 2-3 word group falls under
    `code_switch_tts_v3.py`'s 45-char `_is_short_segment` threshold, which
    exists to add a "the speaker enunciates this short phrase slowly and
    clearly, with steady pacing" instruction to genuinely tiny, isolated
    fragments (a lone acronym). With word-group chunking, that instruction
    fired on almost every phrase of the whole conversation instead — the
    deliberate, slowed-down quality reported.
  - **Fix:** default to `SentenceChunker` (`max_chars` slider, same mechanism
    `pipeline.py`/`streamlit_app.py` already use) so each full sentence is one
    TTS call, giving the unified-voice and pacing logic a whole sentence to
    reason about. Word-group streaming remains available as an explicit
    low-latency opt-in ("Speech chunking" radio), with its voice/pacing
    trade-offs spelled out in the UI help text rather than left as a silent
    default.
- **Why:** Isolating each tiny chunk in its own TTS call defeats both the
  code-switch voice-continuity logic and the short-phrase pacing safeguard,
  which both depend on seeing a segment's real sentence-level context.
- **Verified** on the exact sentence from the reported session
  ("...proof எது? passport, voter ID, அல்லது driving licence?"): with
  `SentenceChunker`, "driving licence?" now correctly stays on the Tamil
  voice (previously flipped to English). On a second logged sentence, the
  fraction of segments hitting the slow-pacing safeguard dropped from 5/5
  (every word-group) to 1/2 (only a genuinely short standalone question),
  with the bulk of the reply now synthesized at normal pace.
  `tests_multilang.py`'s 123 checks unaffected.

## 2026-07-10

### Feature: settings parity, IndicXlit bridges, and session recording in live_assistant.py
- **Files:** `live_assistant.py`, `system_prompts.py`
- **What:** `live_assistant.py` (the hands-free browser demo — continuous mic
  via `streamlit-webrtc`, energy-based VAD, no per-turn buttons) predated the
  register/backend/speaker/IndicXlit work already present in `pipeline.py` and
  `streamlit_app.py`, and had no way to change language or most other settings.
  Brought to parity:
  - **Reply register** (Modern/Formal) and **reply language** (auto-mirror the
    caller each turn — the previous, only, hardcoded behavior — or force one
    language regardless of the caller) settings in the sidebar.
  - **LLM backend choice** (OpenAI/Groq), matching the other entrypoints.
  - **Speaker selection** (gender-based or a specific named voice) and
    **code-switch voice mode** (unified/per-language), wired exactly as
    `streamlit_app.py` does it.
  - **IndicXlit transliteration bridges**: Bridge A cleans romanized/mixed-
    script speech into native script before the LLM sees it (this also makes
    the language-mirroring rule unambiguous — a romanized Tamil sentence reads
    as "English" to a naive script check); Bridge B flattens English words the
    LLM drops into an Indian-language reply into one consistent script before
    TTS. Toggleable; on by default now that IndicXlit is actually functional
    (see 2026-07-09 above).
  - **Session recording**: every clip played in a session (greeting, each user
    utterance, each assistant reply chunk) is tracked in order and, on STOP (or
    a new "💾 Save session" sidebar button), merged into one
    `conversation_audio.wav` plus a matching `transcript.txt`, both under
    `pipeline_outputs/sessions/<timestamp>/`.
  - `system_prompts.py`: extracted `language_register_instructions(register)`
    out of `build_system_prompt()` (pure refactor, output unchanged) so
    `live_assistant.py`'s document-collection persona can reuse the same
    audited modern/formal loanword guidance instead of a second, drifting copy.
  - An advanced "system prompt override" text area remains as a full manual
    escape hatch, same pattern as `streamlit_app.py`.
- **Why:** The settings gap made this entrypoint noticeably behind the others
  (no way to pick a language, backend, or voice) and its own hardcoded
  document-collection prompt had no register or forced-language option. There
  was also no way to get a shareable recording of a full conversation — only
  ephemeral per-chunk audio in the browser.
- **Verified:** end-to-end conversation ran clean over the actual deployment
  path (browser mic on a remote client → ngrok → this server, STUN only, no
  TURN needed) before this change — multi-turn document-collection
  conversation with no dropped audio or WebRTC errors. This change itself was
  verified by a clean full-script import (every sidebar branch, LLM backend
  dispatch, and transliterator wiring exercised with default values, no
  exceptions) and `tests_multilang.py`'s 123 checks still passing.

## 2026-07-09

### Fix: IndicXlit transliteration now actually loads and runs (was silently a no-op)
- **Files:** `indic_transliteration.py` (code fix). Dependency swap
  (`fairseq` → `fairseq-fixed==0.12.3.1`) was done directly in the shared venv
  (`/shared/zolvit-env`) — **not reflected in git**: `pyproject.toml` never
  named `fairseq` directly (it's transitive via `ai4bharat-transliteration`),
  and `uv.lock` (where the swap is recorded) is gitignored and untracked in
  this repo.
- **What:** Two independent, unrelated compatibility fixes were needed to
  clear the "KNOWN LIMITATION" noted in the 2026-07-08 IndicXlit entry below:
  1. **`fairseq` → `fairseq-fixed==0.12.3.1`**: the original `fairseq==0.12.2`
     (its last release, 2022; upstream repo is archived) declares dataclass
     fields with mutable defaults, which Python 3.11+ rejects outright
     (`ValueError: mutable default ... is not allowed: use default_factory`).
     `fairseq-fixed` is a maintained fork ("Now Supporting Python 3.11+") that
     patches exactly this. It's a drop-in — installs from a prebuilt cp312
     wheel, `import fairseq` still resolves, reporting version `0.12.3.1`.
  2. **`torch.serialization.add_safe_globals([argparse.Namespace])`** in
     `IndicTransliterator._get_engine()`, called immediately before
     `XlitEngine(...)` is constructed. Fixing (1) surfaced a second, unrelated
     failure: PyTorch 2.6 (this project's pinned version) defaults
     `torch.load()` to `weights_only=True`, which refuses to unpickle the
     `argparse.Namespace` fairseq's checkpoint format embeds (training args).
     Narrowly allowlisting just that one class — not a blanket
     `weights_only=False`, which would accept arbitrary pickled code from the
     checkpoint — let the checkpoint load cleanly; no further "unsupported
     global" errors turned up after that single addition.
- **Why:** Both bridges (romanized→native pre-LLM, mixed-script→native
  pre-TTS) were wired correctly from the start but degraded to a silent
  pass-through, since `XlitEngine` never actually loaded. Fixing both
  incompatibilities — the Python-version one, then the PyTorch-2.6
  checkpoint-loading one it exposed — makes transliteration genuinely live.
- **Verified live:**
  - `enna document venum` → `என்ன டாக்குமெண்ட் வேணும்` (Bridge A)
  - `இந்த registration முடிஞ்சது` → `இந்த ரிஜிஸ்ட்ரேஷன் முடிஞ்சது` (Bridge B)
  - `mera GST number kya hai` → `मेरा GST नंबर क्या है` (Hindi; acronym preserved)
  - `t._get_engine() is not None` → `True`, `t._engine_failed` → `False`
  - `tests_multilang.py` still passes all 123 checks (unaffected — that suite
    doesn't exercise IndicXlit itself)
- **Caveat:** the `fairseq-fixed` swap is invisible to `uv sync`/`uv lock`: a
  future lock regeneration from `pyproject.toml` alone would likely
  reintroduce broken `fairseq==0.12.2`, since `ai4bharat-transliteration`'s own
  declared dependency is literally named `fairseq`, not `fairseq-fixed`. Worth
  a pinned override in `pyproject.toml` (e.g. `[tool.uv] override-dependencies`)
  if this needs to survive a lock regeneration.

## 2026-07-08 (part 2)

### Feature: IndicXlit transliteration layer at the ASR→LLM and LLM→TTS bridges
- **Files (new):** `indic_transliteration.py`
- **Files (edited):** `pipeline.py`, `streamlit_app.py`, `pyproject.toml`
- **What:** A new `IndicTransliterator` (wrapping AI4Bharat's IndicXlit
  `XlitEngine` for `ta/hi/te/kn/ml`) is inserted at both pipeline bridges:
  - **Bridge A (post-ASR / pre-LLM)** — `normalize_for_llm()` converts colloquial
    romanized input (Tanglish/Hinglish, e.g. "enna document venum") to clean
    native script before it reaches the LLM. The multi-language routing hint is
    still computed from the ORIGINAL transcript first (spoken language names like
    "Tamil"/"Telugu" would be obscured by transliteration).
  - **Bridge B (post-LLM / pre-TTS)** — `normalize_for_tts()` flattens
    mixed-script LLM output (English words inside an Indic sentence) into one
    uniform native script so the TTS front-end never switches scripts
    mid-utterance (the cause of audio stuttering).
  Only Latin-script runs are transliterated; native script, digits and
  punctuation pass through untouched, and ALL-CAPS acronyms (GST/PAN/DSC…) are
  preserved so the per-voice pronunciation lexicon in `tts_normalize_v3` still
  resolves them. The engine is a lazily-built module singleton, and target
  language is detected via `segmenter_v3.detect_lang_scored` (falling back to a
  configurable `--translit-default-lang`, default `ta`). New CLI flags:
  `--no-transliterate`, `--translit-default-lang`. Added
  `ai4bharat-transliteration` to `pyproject.toml`.
- **Why:** Romanized user input and code-mixed LLM output both reach the TTS in
  mixed scripts, which degrades pronunciation and causes stuttering at script
  boundaries. Transliterating to a single native script at each bridge gives the
  LLM and TTS clean, uniform text.
- **KNOWN LIMITATION (not yet functional in this environment) — RESOLVED
  2026-07-09, see that entry above:** IndicXlit's `XlitEngine` fails to load
  under Python 3.12 because its dependency `fairseq` (0.12.2, its last release)
  is incompatible with Python 3.11+ (`mutable default … is not allowed: use
  default_factory`). By design the layer **degrades gracefully to a no-op** on
  load failure — the pipeline runs unchanged and logs a warning — so
  transliteration currently does nothing here. The wiring is complete and will
  activate automatically once the engine can load. To enable it: run the
  pipeline on a Python 3.10 environment (a dedicated venv, since `.venv` here
  is the shared `/shared/zolvit-env`), or install a Python-3.12-compatible
  `fairseq` fork, or swap IndicXlit for a 3.12-compatible transliteration
  backend behind the same `IndicTransliterator` interface.

## 2026-07-08

### Fix + expand: TDS/SMS pronunciation, and acronym/loanword support for every TTS language
- **Files:** `pronunciation_lexicon.json`, `transliteration_map.json` (regenerated),
  `tts_normalize_v3.py`, `tests_multilang.py`, `gen_pronunciation_data.py` (new)
- **What:**
  - **TDS/SMS (Tamil) fixed:** `SMS` was `எஸ் எம் எஸ` (final letter missing its
    pulli) → `எஸ் எம் எஸ்`. `TDS` was `டி டி எஸ்` where the two identical `டி`
    (Tamil can't distinguish English T and D) fused into one → now comma-
    separated `டி, டி, எஸ்` to force distinct enunciation (same anti-fusion
    rationale as `_spell_id`). In every other script T/D *are* distinct, so
    `TDS` there is correctly `टी डी एस` / `టి డి ఎస్` / etc.
  - **All 16 Indic TTS languages now covered** in both data files (was ta + a
    little hi/te/ml/kn): `as bn brx doi gu hi kn ml mni mr ne or pa sa ta te`.
    Each language has a full A-Z letter-name table, 0-9 digit fallback, the full
    acronym set (40), and the loanword set (54). Letter-type acronyms are derived
    from each script's letter names; word-type acronyms (PAN, TAN, DIN, NEFT,
    UDIN, AADHAAR) have explicit per-script forms (Hindi `पैन`, Tamil `பான்`,
    Telugu `పాన్`, …); loanwords are transliterated from a shared phonetic form.
  - **Script-agnostic abugida transliteration:** `_translit_word_native` no
    longer hard-codes the Tamil virama (`rstrip("்")`); it strips the active
    script's virama (from the rules, or a set of all Indic viramas), so the
    auto-transliteration fallback works for every script, not just Tamil.
    `INDIC_TTS_LANGS` extended to all 16.
  - **`gen_pronunciation_data.py`** regenerates both JSON files from canonical
    per-script tables (letters, abugida rules, digits) + one phonetic spelling
    per loanword/acronym. Idempotent; preserves the human-audited Tamil forms.
- **Why:** Acronyms/loanwords were only pronounced correctly in Tamil; every
  other supported language fell back to letter-by-letter Latin spelling or rough
  auto-transliteration (and for non-Tamil scripts the abugida path was broken by
  the hard-coded Tamil virama). Now every acronym and loanword renders in native
  script, on the correct voice, in all 16 languages.
- **Verification:** `tests_multilang.py` extended to 123 checks (all pass),
  including per-language coverage, the TDS/SMS fixes, T/D distinction, per-script
  word-acronyms, and a "no bare Latin for any Indic voice" guarantee across 10
  languages. Tamil regression-checked (all audited forms unchanged). NOTE: Tamil
  is human-audited; the other languages are algorithmically generated and merit a
  native-ear pass — every `text` value is editable by hand (or re-derive via the
  generator), no code changes needed.

## 2026-07-07

### Fix: language-keyed TTS normalization + per-language acronym pronunciation lexicon; fixes gibberish audio and acronym mispronunciation across Indian languages
- **Files (new):** `pronunciation_lexicon.json`, `transliteration_map.json`,
  `verify_tts_normalization.py`
- **Files (edited):** `tts_normalize_v3.py`, `code_switch_tts_v3.py`,
  `tts_adapter.py`, `tts_normalize_v3.py`, `tests_multilang.py`
- **What:** Normalization is now fully parameterized by the target language and
  applied **per segment at synthesis time, keyed on the resolved voice
  language** (the true per-segment target from segmentation + `lang_router`
  routing), instead of once on the whole text in one language.
  - **Acronym pronunciation lexicon** (`pronunciation_lexicon.json`): language-
    keyed `{lang: {TERM: {say: word|letters, text: <native>}}}`. Each term is
    rendered in the segment language's own script — say-as-word with corrected
    vowels (`PAN → பான்`, Hindi `पैन`) or say-as-letters pre-spelled
    (`DSC → டி எஸ் சி`, `GST → ஜி எஸ் டி`). Applied BEFORE auto-transliteration
    so curated terms bypass the rough path (longest key first, so GSTIN beats
    GST). Tamil fully seeded (~40 terms); `hi` seeded; `te/ml/kn/en` scaffolded
    with TODO.
  - **Latin→native transliteration** (`transliteration_map.json` +
    `transliterate_latin`): any stray Latin token bound for an Indic voice is
    rendered into that script — curated loanword (`registration → ரெஜிஸ்ட்ரேஷன்`)
    → native letter spell-out for unknown all-caps (`XYZ → எக்ஸ் வை செட்`) →
    proper abugida C+V assembly for unknown words (`portal → பொர்டல்`) → letter
    spell-out fallback. Nothing bare-Latin ever reaches an Indic voice.
  - **Per-language numbers/currency** (`normalize_currency_pre`, `CURRENCY_WORDS`,
    native digit fallback): a rupee amount is expanded in the sentence's own
    language (`Rs. 2500 → இரண்டாயிரத்து ஐநூறு ரூபாய்`), the `Rs`/`₹` marker no
    longer carving the amount into an English segment; `indic_numtowords` still
    handles grouping, with a native digit-by-digit fallback for any language it
    lacks.
  - **Unsupported-char stripping** (`strip_unsupported`): markdown, emoji and
    stray symbols removed (Req 4).
  - **Post-normalization validation** (`validate_normalized`): asserts the
    TTS-bound text is only the active language's script + allowed punctuation
    and logs any residual Latin/digit/symbol tokens per segment (Req 6); soft
    (logs, doesn't crash a segment).
  - **Voice re-detection**: each planned segment's language is re-detected from
    its actual text before voice planning, so a mixed run (e.g. a tiny Tamil
    word folded into an English segment → `உங்க GST registration`) is voiced in
    its Indic language with the embedded Latin transliterated, instead of an
    Indic word being handed to the English voice (a gibberish trigger).
  - Acronym spelling was **moved out of the pre-synthesis path** (`tts_adapter`
    now passes `expand_acronyms_flag=False`; `preprocess` no longer English-
    spells by default; the CLI skips it for the indic_parler engine) because the
    correct spelling depends on the voice, only known at synthesis. The English
    voice still gets English letter-name spelling.
  - Req 5 (empty/tiny-segment guard, trailing-babble trim, `max_new_tokens`
    scaling, sentence-chunking) was already implemented in the prior round and
    is retained; the token budget now scales to the *spoken* (post-normalization)
    text.
- **Why:** Acronyms mispronounced (`PAN` read as "paan", `DSC` not spelled) and
  stray English tokens came out as gibberish because normalization produced
  English letter-names (`PAN → "pee ay en"`) on the whole text before
  segmentation, so when a short fragment was folded into an Indic voice, that
  voice was handed Latin/English text. Keying every normalization step to the
  per-segment voice language fixes both, per-language, for every supported Indic
  language rather than Tamil-only.
- **Verification:** `verify_tts_normalization.py` ran the required 5 Tamil cases
  (inline English, rupee amount, year, GSTIN/PAN/DSC, long answer) + 1 Hindi
  cross-language acronym case through the real Indic Parler-TTS. Per-segment logs
  confirmed native rendering on the correct voice (`GST → ஜி எஸ் டி`,
  `PAN → பான்`, `DSC → டி எஸ் சி`, Tamil voice Kavitha; Hindi `GST → जी एस टी`,
  `PAN → पैन`, Divya). Residual-token log: 0 residuals across all cases
  (including an unseeded-acronym edge case). Audio durations scaled with text
  length (49 chars → 4.1s … 265 chars → 23.3s), no ~30s runaway. Model-free
  suite `tests_multilang.py` extended to 58 checks, all passing.

## 2026-07-06 (part 3)

### Fix (Issue 1): TTS hallucinated gibberish at the end of long audio
- **Files:** `code_switch_tts_v3.py`, `tests_multilang.py`
- **What:** Four guards against autoregressive runaway in
  `IndicParlerEngine.synthesize()`/`_generate_array()`:
  (1) **Scaled `max_new_tokens`** — `_token_budget()` sizes the decode to each
  segment's length (`clamp(chars*12 + 80, 150, 1500)`) and passes it to
  `model.generate()`, instead of letting it run to Parler's default
  `max_length=2610` (~30s) where, past EOS, it fills the budget with babble.
  (2) **Empty/junk guard** — `_is_meaningful_segment()` drops
  whitespace/punctuation-only fragments so the model never gets a stray "."/"…"
  as an input. (3) **Sentence-sized chunking** — segments are re-split to
  `TTS_MAX_SEGMENT_CHARS` (180) so no single decode runs long enough to degrade.
  (4) **Trailing-audio trim** — `_trim_trailing()` cuts trailing low-RMS tail
  after the last speech (keeping a 120ms margin), removing end-of-clip
  silence/babble. Per-segment debug logging now includes the token budget and
  pre/post-trim duration. The coverage assertion now compares SPEAKABLE
  characters (alnum, any script) so dropping non-spoken punctuation is safe.
- **Why:** The tail of long Tamil responses degraded into repeated/foreign
  babble (e.g. "explain company registration in Tamil"). Root cause:
  `model.generate()` was called with no `max_new_tokens`, so it ran to the 30s
  default and hallucinated past EOS. Verified with real audio on short/medium/
  long answers: durations are now proportional to text length (32 chars →
  2.46s, never the old 30s ceiling), the long answer chunks into 5 sentence
  pieces, budgets scale 464→1500 (capped, never 2610), and the trailing trim
  shaves 40–480ms of tail off segments without cutting speech.

### Tuning (Issue 2): prefer English loanwords for business terms in modern Tamil
- **Files:** `system_prompts.py`
- **What:** The modern-register prompt now lists an explicit loanword mapping
  (partner → பார்ட்னர், director → டைரக்டர், shareholder → ஷேர்ஹோல்டர்,
  document → டாக்குமெண்ட், registration → ரெஜிஸ்ட்ரேஷன், plus company/business/
  step/plan/account/form) and its few-shot "good" example was rewritten to use
  those loanwords, with the "bad" example showing the formal equivalents to
  avoid (பங்குதாரர்கள் etc.).
- **Why:** The register was otherwise good but still emitted formal Tamil where
  a real speaker uses the English loanword — e.g. "பங்குதாரர்கள்" instead of
  "பார்ட்னர்". Verified live: for a partner/shareholder/director question the
  reply now uses பார்ட்னர்ஸ் / ஷேர்ஹோல்டர்ஸ் / டைரக்டர்ஸ் and the formal
  பங்குதாரர்/இயக்குநர் no longer appear.

## 2026-07-06 (part 2)

### Fix (Bug 1): Tamil words dropped from audio in code-switch synthesis
- **Files:** `code_switch_tts_v3.py`, `tests_multilang.py`
- **What:** Added two guards to `IndicParlerEngine.synthesize()`. (1) A
  **coverage assertion**: the ordered concatenation of all segment texts must
  reconstruct the input character-for-character (ignoring only whitespace);
  it raises `AssertionError` and logs the missing characters rather than
  synthesizing incomplete audio. (2) A **tiny-fragment merge**
  (`merge_tiny_segments`, model-free/tested): any segment under
  `MIN_TTS_SEGMENT_CHARS` (12) is folded into an adjacent segment's TTS call
  instead of being synthesized alone — text is moved, never dropped. The
  per-segment debug log now records each segment's text, detected language,
  routed voice-language, and resolved speaker name.
- **Why:** In code-switched sentences like "GST என்பது Goods and Services Tax
  ஆகும்.", the short Tamil particles around the English span (என்பது / ஆகும்)
  were missing from the audio. The text pipeline was verified lossless
  (normalize → split → segment all preserve every character), so the drop was
  Parler-TTS emitting near-silence for an isolated 1-particle fragment. Merging
  tiny fragments into a neighbouring call (which also makes the common
  "Tamil sentence + one embedded English word" case synthesize as one natural
  Tamil-voiced utterance) plus the fail-loud coverage assertion guarantees no
  word is dropped. Verified via the coverage tests with English at the start,
  middle, and end of the sentence; audio spot-check pending a free GPU.

### Feature: Modern ⇄ Bookish Tamil register toggle
- **Files (new):** `system_prompts.py`
- **Files (edited):** `openai_llm.py`, `groq_llm.py`, `streamlit_app.py`,
  `pipeline.py`
- **What:** New `system_prompts.build_system_prompt(register)` assembles the
  LLM system prompt from shared sections plus a register-specific "Language &
  register" section + few-shot example. `"modern"` (default) is natural spoken
  Tamil (பேச்சு வழக்கு) with transliterated English loanwords and a colloquial
  anchor example; `"formal"` is literary/written Tamil (எழுத்து வழக்கு) with
  proper native vocabulary. The register knob is language-agnostic (only the
  worked example is Tamil). `OpenAIChat`/`GroqChat` gained a `register` param
  (system_prompt still wins if explicitly set). Streamlit adds a sidebar
  "Tamil register" radio persisted in `session_state`, wired through to the
  LLM; `pipeline.py` adds `--register`.
- **Why:** Users want to switch between everyday conversational Tamil and
  formal written Tamil per session. Verified live on "explain GST in Tamil":
  modern opens with the colloquial "சிம்பிளா சொல்லணும்னா…" and ends with a
  friendly follow-up; formal uses literary constructions (…என்பதாகும்,
  விதிக்கப்படும், வழங்க வேண்டும்) — the toggle demonstrably changes the output.

### Improvement: business/legal acronyms + advocate-informed prompt persona
- **Files:** `tts_normalize_v3.py`, `system_prompts.py`
- **What:** Added ~25 domain acronyms customers/advocates actually use
  (GSTIN, ITR, TAN, TDS, DIN, DSC, LLP, ROC, MCA, MSME, AOA, MOA, NOC, IEC,
  ESI, PF, HUF, FSSAI, UPI, EMI, NRI, TCS, CIN, UDIN, Aadhaar) to
  `ACRONYM_OVERRIDES`, so TTS pronounces them correctly instead of mangling
  them. The system prompt's domain persona was rewritten from the real
  Vakilsearch call transcripts (`Untitled discover search (17).csv`, ~1,890
  advisory calls): a warm, practical legal/tax/registration advisor who gives
  the key steps and asks one clarifying question rather than dumping a form.
- **Why:** Only GST and PAN were previously in the acronym map; the corpus
  showed heavy use of ITR (199), MSME (199), ROC (160), LLP (123), MCA (117),
  TDS (68), TAN (33), ESI (25) and more. Grounding the persona in real
  advocate phrasing makes replies sound native to the domain.

## 2026-07-06

### Feature: multi-language per-topic routing in one query
- **Files (new):** `lang_router.py`, `tests_multilang.py`
- **Files (edited):** `openai_llm.py`, `groq_llm.py`, `llm_adapter.py`,
  `streamlit_app.py`, `pipeline.py`, `code_switch_tts_v3.py`
- **What:** A single query that asks for different topics in different
  languages (e.g. "explain GST in Tamil, sales tax in Telugu, and starting a
  company in Malayalam") now answers each topic in its requested language
  instead of collapsing the whole reply into one. `lang_router.py`'s
  `detect_requested_languages()` scans the transcript for explicit language
  mentions (English names, native scripts, romanized forms) in request order;
  `build_routing_hint()` turns 2+ detected languages into an LLM system hint.
  `DEFAULT_SYSTEM_PROMPT` gained a "per-topic language requests take priority"
  rule, and `OpenAIChat`/`GroqChat`/`VoiceAIEngine.stream_chat()` accept an
  optional `routing_hint` (injected as a per-turn system message).
  `synthesize()` now logs, per segment, the detected language, the routed
  voice-language, and the resolved speaker name.
- **Why:** The old behavior detected only the ASR-dominant language and asked
  the LLM to reply in it, so all topics came back in Tamil. The reply itself
  is where the language split has to happen (an LLM is far more reliable at
  "answer this in Tamil, that in Telugu" than any hand-written topic splitter);
  the existing script-based segmenter then routes each already-correct-language
  run of the reply to the right TTS voice automatically. Verified with a live
  `gpt-4o-mini` call: the 3-language example returns Tamil GST + Telugu sales
  tax + Malayalam company, each in its own script.

### Feature: unified code-switch voice (configurable)
- **Files:** `code_switch_tts_v3.py`, `tts_adapter.py`, `streamlit_app.py`,
  `pipeline.py`
- **What:** New `plan_segment_voices()` (model-free, unit-tested) decides which
  language's voice narrates each segment, controlled by a `code_switch_voice_mode`
  setting: `"unified"` (default) makes a short inline fragment in another
  language borrow its nearest substantial neighbour's voice; `"per-language"`
  keeps each segment on its own language's voice (the previous behavior).
  Exposed on `synthesize()`, `CodeSwitchTTS`, and both CLIs.
- **Why:** Inline English words ("GST", "PAN card apply") mid-Tamil-sentence
  were routed to a separate English speaker, so the voice switched jarringly
  mid-sentence. Under `"unified"` the whole sentence — inline English
  included — is spoken by the surrounding language's voice, while genuinely
  distinct language blocks in a multi-language reply still each get their own
  voice (so this doesn't undo the per-topic routing above). Before/after on
  "உங்க GST registration முடிஞ்சது, இப்போ PAN card apply பண்ணுங்க": per-language
  used two voices (Kavitha + Mary); unified uses one (Kavitha) throughout.

### Feature: speaker-selection mode toggle (gender ↔ voice)
- **Files:** `code_switch_tts_v3.py`, `tts_adapter.py`, `streamlit_app.py`,
  `pipeline.py`
- **What:** Re-introduced named-speaker ("voice-based") selection alongside the
  gender-based mode. `resolve_speaker()` gained a `speaker_name` override backed
  by a lazily-built name→entry index over `speakers.json`; when set, that one
  named speaker narrates the whole reply regardless of language. A Streamlit
  sidebar radio ("Speaker selection: Gender-based | Voice-based") persists the
  choice in `session_state`; voice-based mode shows a named-speaker dropdown
  built from the registry, and the actually-resolved voice (plus any gender
  fallback) is shown per turn. Also wired through `CodeSwitchTTS` and the CLIs
  (`--speaker-name`).
- **Why:** Gender-based selection is convenient but users sometimes want a
  specific named voice for the whole session. `speakers.json` stays the single
  source of truth — the dropdown and the name index are both built from it, so
  no speaker names are hardcoded in Python.

## 2026-07-04

### Improvement: system prompt wasn't producing natural Tanglish/code-switched register
- **Files:** `openai_llm.py`
- **What:** Added an explicit rule to `DEFAULT_SYSTEM_PROMPT` — transliterate
  business/tech/everyday English words into the native script rather than
  translating to formal native-language equivalents (e.g. Tamil "company" ->
  "கம்பெனி", not "நிறுவனம்") — plus a concrete few-shot example pairing a real
  user question with a "good" heavily-transliterated, conversational reply and
  a "bad" formal/translated reply to explicitly avoid.
- **Why:** Reported: asked a Tamil business question conversationally
  ("company puthusa arambika..."), got back a correctly-transcribed ASR
  result but a stiff, government-notice-style LLM reply (பதிவு, ஆவணங்கள்,
  சான்றிதழ்கள்) instead of natural spoken Tanglish (பிசினஸ், டாக்குமெண்ட்,
  பார்ட்னர்). The existing prompt's abstract instruction ("code-switch
  naturally") wasn't enough to reliably steer the specific register/density
  of code-switching wanted — LLMs default to "correct" formal translations
  for domain terms without a concrete anchor. Verified with a real API call
  using the user's exact reported question: the new prompt produces a reply
  opening with "சிம்பிளா சொல்லணும்னா" and using கம்பெனிக்கு/பிசினஸ்/பார்ட்னரா
  throughout, closely matching the requested style — a dramatic improvement
  over the pre-fix formal-Tamil output.

### Fix: `flash_attention_2` crashed with "T5EncoderModel does not support Flash Attention 2.0"
- **Files:** `code_switch_tts_v3.py`
- **What:** `IndicParlerEngine.__init__` now requests `flash_attention_2` as a
  per-component dict — `{"text_encoder": "eager", "audio_encoder": "eager",
  "decoder": "flash_attention_2"}` — instead of a single uniform string, both
  when explicitly requested (`--attn-implementation flash_attention_2` /
  Streamlit's Attention backend dropdown) and in the CUDA auto-detect
  candidate list.
- **Why:** Indic Parler-TTS composes three independent sub-models (T5 text
  encoder, DAC audio encoder, a separate causal decoder). Passing
  `attn_implementation="flash_attention_2"` applies it uniformly to all three,
  but T5EncoderModel doesn't support flash-attention-2 at all in this
  `transformers` version, raising `ValueError` before the model ever loads —
  even though the decoder (the actual autoregressive hot path, where
  flash-attention-2 matters) supports it fine. Traced by inspecting
  `transformers`' own `_autoset_attn_implementation`, which resolves a
  dict-valued `attn_implementation` per sub-config (`requested_attn_implementation.get(key)`)
  — confirmed live: mutating `config.text_encoder._attn_implementation` etc.
  directly *before* `from_pretrained()` was silently ignored (decoder came
  back as `sdpa` regardless), but passing the dict as the `attn_implementation`
  kwarg to `from_pretrained()` itself correctly applies per-component.
  Verified end-to-end: model loads, `decoder.config._attn_implementation ==
  "flash_attention_2"`, and a real synthesis call produces valid audio output.

### Fix: code-switched sentences flip-flopped between named voices
- **Files:** `code_switch_tts_v3.py`
- **What:** In `IndicParlerEngine.synthesize()`, compute a per-utterance
  `dominant_lang` (majority by segment count, character count as tiebreaker —
  not character count alone, since acronym expansion like "GST" -> "jee ess
  tee" can make a short embedded English term outweigh the surrounding native
  words by raw length). Short segments (the existing `<=45` char heuristic)
  whose own detected language differs from `dominant_lang` now resolve their
  speaker against `dominant_lang` instead of their own language. Long runs in
  another language are unaffected and still get their own correct speaker.
- **Why:** Reported as "code-switching fails" going from an English word to
  an Indian language. Root cause (confirmed by dry-running the resolution
  logic with no model loaded — no exception anywhere): every segment resolved
  its speaker independently, so a short embedded English acronym/word (very
  common in code-switched Indian speech — "GST", "KYC") switched to a
  completely different named voice (e.g. Mary) mid-sentence and back to the
  Indic speaker, sounding broken rather than like natural code-switching.
  Verified fixed against several real mixed Tamil/Hindi/English sentences: all
  now resolve to a single consistent voice throughout.

### Feature: Groq LLM backend
- **Files (new):** `groq_llm.py`
- **Files (edited):** `pipeline.py`, `streamlit_app.py`
- **What:** Added `GroqChat`, mirroring `OpenAIChat`'s interface, using the
  (already-installed) `groq` SDK — OpenAI-compatible, so the implementation is
  nearly identical. Reads `OPEN_SOURCE_VALIDATION_AGENT_API_KEY` (falls back
  to `GROQ_API_KEY`) from `.env`. Model presets `8b`/`70b`/`scout` map to
  `llama-3.1-8b-instant` / `llama-3.3-70b-versatile` /
  `meta-llama/llama-4-scout-17b-16e-instruct` — verified live against Groq's
  `/models` endpoint, not guessed. Wired into `pipeline.py` as
  `--llm-backend groq` / `--groq-model`, and into `streamlit_app.py`'s
  Backend radio (with a warning if no Groq key is present).
- **Why:** User added a Groq API key but no working code path used it — the
  `groq` SDK was installed but only reachable through the external
  `VoiceAI_Pipeline2` backend, which needs a sibling repo that isn't present
  here. This backend is self-contained, needing nothing but the key. Verified
  with a real streaming call before wiring it in.

### Fix: Whisper could transcribe spoken Hindi using Urdu script
- **Files:** `streamlit_app.py`, `pipeline.py`
- **What:** Both now pass `allowed_languages=set(speakers.json keys)` to
  `WhisperASR` (via a new `_asr_allowed_languages()` helper in
  `streamlit_app.py`), constraining Whisper's language auto-detection to
  languages this app can actually voice.
- **Why:** Reported: spoke Hindi, transcript came out in Urdu script. Root
  cause: `WhisperASR.allowed_languages` — the class's own built-in safeguard
  against exactly this (Hindi/Urdu are phonetically close; Whisper supports
  both as separate codes) — was never actually passed in either entrypoint,
  so Whisper's unconstrained detection was free to pick either. `ur` isn't in
  `speakers.json` (AI4Bharat's model has no Urdu speakers), so constraining to
  the registry's languages also means detection can no longer land on `ur` at
  all. `live_assistant.py` already did this correctly (separate hardcoded
  set) — it wasn't touched. Note: an already-running Streamlit/pipeline
  process won't pick this up until restarted (models are cached per-process).

### Fix: TTS voice/gender display showed the requested gender, not the actual one
- **Files:** `streamlit_app.py`
- **What:** `resolve_display_speaker()` now returns `(lang, name, actual_gender,
  fell_back)` instead of just `(lang, name)`. The per-turn display and
  conversation history now show the gender that was actually used, and call
  out explicitly when a fallback happened (e.g. "no male speaker for this
  language, fell back to English female").
- **Why:** Reported: selected "male", got a reply voiced by "Mary" labeled
  "(ur, male)" — Mary is the English female fallback speaker; the label was
  simply wrong, showing the originally-*requested* gender instead of the
  gender the resolved speaker actually has. Not a synthesis bug — `ur` has no
  entry in `speakers.json` at all (AI4Bharat's model has no Urdu speakers), so
  falling back to English female was always correct behavior; only the label
  was misleading.

### Fix: `run_commands.py` referenced non-existent files
- **Files:** `run_commands.py`
- **What:** `--llm` and `--tts` ran `python llm_engine.py` / `python
  tts_engine.py`, neither of which exists in this repo. Replaced with
  `--pipeline` (runs the real orchestrator, `pipeline.py`) and fixed `--tts`
  to point at `code_switch_tts_v3.py` (which does have a working standalone
  CLI). Extra CLI args now forward through via `parse_known_args()`, so e.g.
  `--tts --text "..." --gender male` reaches the underlying script correctly.
  Removed `--asr`/standalone-LLM options since no standalone equivalent exists
  for those in this codebase.
- **Why:** Two of the four flags always failed with a file-not-found error.

### Feature: gender-based speaker selection replaces per-name dropdown
- **Files (new):** `speakers.json`
- **Files (edited):** `code_switch_tts_v3.py`, `tts_adapter.py`, `pipeline.py`,
  `streamlit_app.py`, `live_assistant.py`
- **What:** Added `speakers.json`, a `{lang: {gender: {name, description}}}`
  registry covering all 18 languages AI4Bharat's `indic-parler-tts` officially
  supports, sourced from the model card's recommended-speakers table (69 named
  speakers). `IndicParlerEngine` gained `load_speakers_registry()` and
  `resolve_speaker(lang, gender)`, and `synthesize()` now takes `gender`
  ("male"/"female") instead of `speaker`, resolving the right named speaker
  per-segment against each code-switched segment's detected language — falling
  back to the English female speaker (Mary) when a language has no speaker for
  the requested gender (`doi`, `mni`, `sa` have male only; `ne` has female
  only). `tts_adapter.CodeSwitchTTS` and `pipeline.py`'s `--speaker` CLI flag
  were updated the same way (now `--gender`). `streamlit_app.py`'s speaker
  dropdown was replaced with a male/female radio button. `live_assistant.py`
  (out of the original scope, but calls the same API) was updated minimally so
  its own speaker dropdown keeps working against the new `gender` attribute
  instead of silently no-op'ing.
- **Why:** Previously a single hardcoded speaker name (e.g. "Rohit") was reused
  for every language in a code-switched sentence, which is the wrong speaker's
  voice for non-Hindi/English segments. Gender is now the only thing the user
  picks; the correct native speaker per language is resolved automatically, and
  no speaker names are hardcoded in any `.py` file — `speakers.json` is the
  single source of truth.

### Fix: `.squeeze()` could collapse the audio dimension to a 0-d scalar
- **Files:** `code_switch_tts_v3.py`
- **What:** In `IndicParlerEngine._generate_array`, changed
  `generation.to(torch.float32).cpu().numpy().squeeze()` to `.squeeze(0)`.
- **Why:** Found while smoke-testing the gender-resolution change above:
  `model.generate()` returns shape `(1, num_samples)`; unconditional
  `.squeeze()` drops every singleton dimension, so a short enough generation
  (reproduced with the "Hello." warm-up phrase, which happened to generate very
  few samples) collapsed straight to a 0-d array, crashing
  `_edge_fade`/`_join_segments` with `TypeError: len() of unsized object`.
  `.squeeze(0)` only ever drops the batch dimension, so the audio/time
  dimension survives regardless of how short the generation is. Verified the
  raw shape empirically (`torch.Size([1, 41984])`) before applying the fix, and
  confirmed via a full Streamlit warm-up run that it no longer crashes.

### Improvement: voice-first LLM system prompt
- **Files:** `openai_llm.py`
- **What:** Replaced `DEFAULT_SYSTEM_PROMPT` with a persona tuned for natural
  spoken Indian English/code-switched conversation (tone, code-switching
  rules, voice-first formatting — no markdown/lists/symbols, numbers and
  acronyms spelled out as spoken, Indian cultural/currency conventions, 1-3
  sentence responses).
- **Why:** Requested change in the assistant's conversational persona. Note
  this replaces the previous prompt's Vakilsearch legal/tax-advisor domain
  framing and its strict "reply entirely in one language" rule (the new prompt
  explicitly encourages natural mid-sentence code-switching instead) — a
  deliberate behavior change, not a merge of the two.

### Improvement: Streamlit test bench UI overhaul
- **Files:** `streamlit_app.py`
- **What:** Grouped sidebar controls into labeled, tooltipped expanders (ASR /
  LLM / Voice) instead of bare subheaders; replaced the speaker-name dropdown
  with the male/female gender radio (see above); added a live `st.status(...)`
  stage indicator (Listening → Transcribing → Thinking → Speaking → Done)
  during a turn; added a warning when "External VoiceAI_Pipeline2" is selected
  but the sibling repo isn't present (previously a raw `FileNotFoundError`);
  wrapped the pipeline call in specific exception handling that shows a
  friendly message + collapsed technical detail instead of a raw traceback,
  while still logging the full exception server-side; added a per-turn
  conversation history panel (transcript, reply, resolved voice/language,
  end-to-end time) separate from the existing run-latency comparison table.
- **Why:** Requested UI cleanup — clearer grouping/labels, visible pipeline
  stage during a run, visible per-turn transcript/reply/voice, a real
  conversation history (distinct from the latency-comparison table that
  already existed), and no raw tracebacks shown to the user.

## 2026-07-02

### Perf: run Whisper ASR under `eval()` + `inference_mode()`
- **Files:** `asr_engine.py`
- **What:** In `WhisperASR.__init__`, call `self.model.eval()` after
  `whisper.load_model(...)`. Wrapped the `model.transcribe(...)` call in
  `transcribe()` and the `model.detect_language(...)` call in
  `_detect_allowed_language()` in `torch.inference_mode()`. The deliberate
  `.float()` cast and `_fp16 = False` (the earlier bf16 dtype-conflict fix) were
  left untouched.
- **Why:** Transcription is pure inference, but the model was running with
  autograd tracking and training-mode module state. `eval()` + `inference_mode()`
  drop gradient bookkeeping and disable dropout, cutting per-utterance latency and
  VRAM with no change to output.

### Perf: run Parler-TTS synthesis under `eval()` + `inference_mode()`
- **Files:** `code_switch_tts_v3.py`
- **What:** In `IndicParlerEngine.__init__`, call `self.model.eval()` once after
  the model loads. Wrapped the tokenization + `model.generate(...)` body of
  `_generate_array()` in `self.torch.inference_mode()` (the float32 downcast +
  `.numpy()` stays outside the block).
- **Why:** The autoregressive TTS decode was running in training mode (dropout
  active -> non-deterministic, slightly noisier audio) and with autograd graphs
  retained (~2x activation memory, extra latency). `eval()` makes repeated
  synthesis of the same text deterministic; `inference_mode()` reclaims the memory
  and speed. No change to voice/description conditioning.

### Improvement: OpenAI LLM sampling + timeout controls
- **Files:** `openai_llm.py`, `pipeline.py`
- **What:** Added `temperature` (default `0.5`), `top_p` (`0.9`), `max_tokens`
  (`256`), and `request_timeout` (`30.0s`) parameters to `OpenAIChat.__init__` and
  passed them to `client.chat.completions.create(...)`. Exposed the first three on
  the pipeline CLI as `--llm-temperature`, `--llm-top-p`, `--llm-max-tokens`
  (default `None` -> falls back to the constructor defaults), plumbed via
  `build_llm`.
- **Why:** The call previously used API defaults (temperature 1.0, no length cap,
  no timeout). For a legal/accounting advisor a lower temperature keeps answers
  consistent and on-topic; `max_tokens` caps reply length so downstream TTS isn't
  waiting on a long ramble; `request_timeout` prevents a stalled stream from
  hanging the turn indefinitely.

### Chore: pin torch to the shared CUDA 12.4 build
- **Files:** `pyproject.toml`
- **What:** Pinned `torch==2.6.0` / `torchaudio==2.6.0` (were `>=2.12.0` /
  `>=2.11.0`) sourced from an explicit `pytorch-cu124` index
  (`https://download.pytorch.org/whl/cu124`); switched the `dotenv` dependency to
  `python-dotenv>=1.2.2` (the package actually imported as `dotenv`); added a
  `dev` dependency group with `ninja` + `wheel` (needed for building
  flash-attention from source).
- **Why:** The project's `.venv` now points at the shared `/shared/zolvit-env`
  environment built around torch 2.6.0+cu124 on the RTX 4090. The previous
  `torch>=2.12` floor pulled an incompatible cu130 build; pinning to the shared
  build keeps `uv sync`/`uv run` from fighting the shared environment.

## 2026-06-30

### Improvement: log full pipeline traceback to terminal
- **Files:** `streamlit_app.py`
- **What:** Added `log.exception(...)` in the `try/except` block around the
  pipeline run and in the background warmer thread. This emits the full stack
  trace to the terminal/stdout alongside the existing `st.error()` UI banner.
- **Why:** The bare `except` was catching failures and only showing the one-line
  message in Streamlit, so the actual traceback was swallowed and impossible to
  debug from the terminal. Now the full traceback is visible wherever the server
  logs are being watched.

### Fix: bf16 generation tensor -> NumPy conversion
- **Files:** `code_switch_tts_v3.py`
- **What:** In `IndicParlerEngine._generate_array`, cast the generated audio
  tensor to `float32` in torch (`generation.to(self.torch.float32)`) before
  `.cpu().numpy()`, and removed the now-unused local `import numpy as np` /
  trailing `.astype(np.float32)`.
- **Why:** After moving to `bfloat16` on CUDA, `model.generate()` returns a
  `bfloat16` tensor. NumPy has no `bfloat16` dtype, so `.numpy()` raised
  `TypeError: Got unsupported ScalarType BFloat16` (surfaced in the app as
  `expected scalar type Float but found BFloat16`). Downcasting inside torch
  first fixes it. Verified end-to-end synthesis on an NVIDIA L4.

### Fix: CUDA TTS dtype `float16` -> `bfloat16`
- **Files:** `code_switch_tts_v3.py`
- **What:** Changed the CUDA branch of `IndicParlerEngine.__init__` to load the
  model in `torch.bfloat16` instead of `torch.float16`; updated the explanatory
  comment.
- **Why:** Indic Parler-TTS mixes `Half` activations with `Float` buffers during
  `generate()`, which raised `RuntimeError: expected scalar type Float but found
  Half` under `float16`. `bfloat16` has a `float32` exponent range, so the mixed
  matmuls work while keeping the half-precision speed/memory win on CUDA.

### Feature: centralized logging
- **Files (new):** `logging_config.py`
- **Files (edited):** `asr_engine.py`, `llm_adapter.py`, `openai_llm.py`,
  `performance_monitor.py`, `text_chunker.py`, `tts_adapter.py`, `segmenter_v3.py`,
  `code_switch_tts_v3.py`, `tts_normalize_v3.py`, `streamlit_app.py`,
  `cloud_assistant.py`, `live_assistant.py`, `cloud_live.py`
- **What:** Added a central `logging_config.py` exposing `setup_logging()` and
  `get_logger(__name__)` under the existing `voice_pipeline` logger namespace.
  Added a module-level `log` to each module and wired `setup_logging()` into the
  entrypoints. No existing logic or `print()` calls were changed.
- **Why:** Provide consistent, level-controllable logging (`LOG_LEVEL` env var)
  across the codebase, isolated from third-party root-logger output.

### Fix: missing `ffmpeg` system binary
- **Files:** none (environment change)
- **What:** Installed the `ffmpeg` system binary via
  `conda install -c conda-forge ffmpeg` (now `ffmpeg 8.0` on PATH).
- **Why:** Whisper shells out to the real `ffmpeg` executable; the pipeline
  failed with `[Errno 2] No such file or directory: 'ffmpeg'`. The `ffmpeg>=1.4`
  PyPI entry is only a Python wrapper, not the binary.

### Fix: dependency resolution pulling ancient `numba`/`llvmlite`
- **Files:** `pyproject.toml`
- **What:** Added `numba>=0.61` to `dependencies`.
- **Why:** `openai-whisper` requires unpinned `numba`; the resolver pushed
  `numpy` to its newest release, which no modern `numba` supports, so it fell
  back to `numba 0.53.1` + `llvmlite 0.36.0` — incompatible with Python 3.12 and
  failing to build. Pinning a modern `numba` floor lets the resolver pick a
  compatible `numpy` (`numba 0.65.1`, `llvmlite 0.47.0`).
