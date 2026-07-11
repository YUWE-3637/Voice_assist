# Deploy — GPU container + ngrok

Hands-free voice assistant: **local Whisper (STT) + local Indic Parler-TTS** on the
GPU, **OpenAI** for the LLM. The CUDA speed profile (fp16 + flash-attn→sdpa→default)
turns on automatically when a GPU is present.

## 0. Prerequisites (on the GPU box)
- NVIDIA driver + **nvidia-container-toolkit** (so Docker can see the GPU)
- Docker + Docker Compose
- An `.env` file in the project root with:
  ```
  HF_TOKEN=hf_...                 # to download the gated Indic Parler weights
  VALIDATION_AGENT_API_KEY=sk-...  # OpenAI key (the LLM)
  VALIDATION_AGENT_MODEL=gpt-4o-mini
  ```

## 1. Build & run (published on host port 80)
```bash
# easiest — compose handles GPU + env + volumes (host :80 -> container :8501)
docker compose up --build

# …or plain docker
docker build -t voice-assistant .
docker run --gpus all --env-file .env -p 80:8501 \
    -v hf_cache:/app/.hf_cache voice-assistant
```
First start downloads ~5 GB of model weights into the `hf_cache` volume (one-time;
persists across restarts). Watch the logs for `Loading Indic Parler-TTS…` → `Ready`.

App is then on **http://localhost** (port 80) on the GPU box.
(Binding host port 80 needs root — Docker usually runs as root, so it's fine.)

## 2. Expose with ngrok (your reserved domain)
One-time per machine, authenticate ngrok (token is in `.env` as `NGROK_AUTHTOKEN`):
```bash
ngrok config add-authtoken <YOUR_NGROK_AUTHTOKEN>   # or: source .env && ngrok config add-authtoken "$NGROK_AUTHTOKEN"
```
Then tunnel the reserved domain to host port 80:
```bash
ngrok http --url=yuvi.ngrok.app 80
```
Open **https://yuvi.ngrok.app**. Click **START**, allow the mic, and talk.

## ⚠️ Important: WebRTC media vs ngrok
ngrok only tunnels the page + signaling (HTTP/WebSocket). The **microphone audio
travels over WebRTC peer-to-peer**, not through ngrok. We already set a **STUN**
server so the browser can find the box. This works when the GPU host allows outbound
UDP (most cloud GPUs do).

If the mic connects but **no audio reaches the server** (you speak, nothing happens),
the network is blocking direct media — add a **TURN** server. In `live_assistant.py`,
extend `rtc_configuration`:
```python
rtc_configuration={"iceServers": [
    {"urls": ["stun:stun.l.google.com:19302"]},
    {"urls": ["turn:YOUR_TURN_HOST:3478"], "username": "user", "credential": "pass"},
]}
```
(Free TURN: Twilio Network Traversal, or self-host `coturn`.)

## 3. Recommended settings on the GPU (sidebar)
- **Whisper model:** `large-v3` (fp16 on GPU → fast *and* most accurate)
- **Words per audio chunk:** `1` (word-by-word — smooth on GPU since synth < playback)

## Notes
- HTTPS is required for browser mic access — ngrok provides it; good.
- One GPU serves one synthesis at a time. Fine for single/few users; for many
  concurrent users add request batching or more GPUs.
- The `uv.lock` is cross-platform; on Linux+CUDA `uv sync` pulls the CUDA build of
  torch automatically. If resolution ever fails, run `uv lock` on the box first.
