# GPU-ready image for the hands-free voice assistant (live_assistant.py).
# Whisper (STT) + Indic Parler-TTS (TTS) run locally on the GPU; the LLM is OpenAI.
#
# Build:  docker build -t voice-assistant .
# Run:    docker run --gpus all --env-file .env -p 8501:8501 \
#                 -v hf_cache:/app/.hf_cache voice-assistant
#
# The CUDA speed profile (fp16 + flash-attn->sdpa->default) auto-activates on GPU.

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HOME=/app/.hf_cache \
    UV_LINK_MODE=copy \
    UV_PYTHON_INSTALL_DIR=/opt/uv-python

# System deps:
#  - git + git-lfs : parler-tts is installed from git; Parler weights are a gated LFS repo
#  - ffmpeg        : Whisper audio decoding
#  - libsndfile1   : soundfile (wav I/O)
#  - curl/ca-certs : bootstrap uv
RUN apt-get update && apt-get install -y --no-install-recommends \
        git git-lfs ffmpeg libsndfile1 curl ca-certificates \
    && git lfs install \
    && rm -rf /var/lib/apt/lists/*

# uv manages its own Python 3.11 (matches pyproject's requires-python).
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app

# Dependency layer first for caching (torch CUDA wheels are large).
COPY pyproject.toml uv.lock* ./
RUN uv sync --no-install-project

# App code.
COPY . .
RUN uv sync

EXPOSE 8501

# Model weights (~5GB, gated) download on first run into HF_HOME — mount a volume
# so they persist across container restarts. Requires HF_TOKEN in the environment.
CMD ["uv", "run", "streamlit", "run", "live_assistant.py", \
     "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", \
     "--server.enableCORS=false", "--server.enableXsrfProtection=false"]
