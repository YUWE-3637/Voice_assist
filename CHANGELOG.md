# Changelog

A running log of changes made to this codebase, newest first. Each entry notes
the date, the files touched, what changed, and why.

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
