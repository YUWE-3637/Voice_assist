# Changelog

A running log of changes made to this codebase, newest first. Each entry notes
the date, the files touched, what changed, and why.

## 2026-07-04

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
