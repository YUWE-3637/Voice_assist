"""
Groq streaming chat backend for the voice-assistant pipeline.

Groq's API is OpenAI-compatible, so this mirrors openai_llm.OpenAIChat closely
(same stream_chat(message) -> (generator, metrics) interface) using the groq
SDK instead. Useful as a fast, low-cost alternative to OpenAI, or when only a
Groq key is available.

Key is read from .env:
  OPEN_SOURCE_VALIDATION_AGENT_API_KEY  (falls back to GROQ_API_KEY)

Model presets (verified live against the Groq API's /models list):
  8b     -> llama-3.1-8b-instant
  70b    -> llama-3.3-70b-versatile
  scout  -> meta-llama/llama-4-scout-17b-16e-instruct
Any other string is passed straight through as a model id.
"""

from __future__ import annotations

import os
import time
from typing import Generator, Optional

from logging_config import get_logger
from openai_llm import DEFAULT_SYSTEM_PROMPT
from system_prompts import build_system_prompt, REGISTER_MODERN

log = get_logger(__name__)


MODEL_PRESETS = {
    "8b": "llama-3.1-8b-instant",
    "70b": "llama-3.3-70b-versatile",
    "scout": "meta-llama/llama-4-scout-17b-16e-instruct",
}
DEFAULT_MODEL = MODEL_PRESETS["70b"]


class GroqChat:
    """Minimal streaming Groq chat backend with TTFT/total telemetry."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        system_prompt: Optional[str] = None,
        register: str = REGISTER_MODERN,
        window_size: int = 10,
        temperature: float = 0.5,
        top_p: float = 0.9,
        max_tokens: int = 256,
        request_timeout: float = 30.0,
    ) -> None:
        try:
            from groq import Groq
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "Install groq to use the Groq LLM backend: uv add groq"
            ) from exc

        key = api_key or os.getenv("OPEN_SOURCE_VALIDATION_AGENT_API_KEY") or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError(
                "No Groq API key found. Set OPEN_SOURCE_VALIDATION_AGENT_API_KEY "
                "(or GROQ_API_KEY) in .env."
            )

        self.client = Groq(api_key=key, timeout=request_timeout)
        self.model = MODEL_PRESETS.get(model, model)
        self.system_prompt = system_prompt if system_prompt is not None else build_system_prompt(register)
        self.window_size = window_size
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.request_timeout = request_timeout
        self.history: list[dict[str, str]] = []
        self._cache: dict[str, str] = {}  # exact (model+messages) -> full reply

    def _build_messages(
        self, user_message: str, routing_hint: Optional[str] = None
    ) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self.system_prompt}]
        # Per-turn routing hint (e.g. multi-language request) as an extra system
        # message so it steers this turn without polluting stored history.
        if routing_hint:
            messages.append({"role": "system", "content": routing_hint})
        # Keep the last `window_size` turns (a turn == user + assistant pair).
        messages.extend(self.history[-2 * self.window_size:])
        messages.append({"role": "user", "content": user_message})
        return messages

    def stream_chat(
        self, message: str, routing_hint: Optional[str] = None
    ) -> tuple[Generator[str, None, None], dict[str, Optional[float]]]:
        metrics: dict[str, Optional[float]] = {
            "ttft_sec": None,
            "total_sec": None,
            "completion_tokens": None,
        }

        messages = self._build_messages(message, routing_hint=routing_hint)
        import json
        cache_key = json.dumps([self.model, messages], ensure_ascii=False)

        # Exact-context cache: identical conversation state -> reuse the reply
        # instantly (no API call, no streaming latency).
        if cache_key in self._cache:
            cached = self._cache[cache_key]
            self.history.append({"role": "user", "content": message})
            self.history.append({"role": "assistant", "content": cached})
            metrics.update(ttft_sec=0.0, total_sec=0.0, completion_tokens=len(cached.split()))

            def replay() -> Generator[str, None, None]:
                yield cached

            return replay(), metrics

        def generate() -> Generator[str, None, None]:
            start = time.perf_counter()
            chunks: list[str] = []
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
            )
            for event in stream:
                if not event.choices:
                    continue
                delta = event.choices[0].delta
                chunk = getattr(delta, "content", None)
                if not chunk:
                    continue
                if metrics["ttft_sec"] is None:
                    metrics["ttft_sec"] = time.perf_counter() - start
                chunks.append(chunk)
                yield chunk

            full_reply = "".join(chunks)
            if full_reply:
                self._cache[cache_key] = full_reply
            self.history.append({"role": "user", "content": message})
            self.history.append({"role": "assistant", "content": full_reply})
            metrics["total_sec"] = time.perf_counter() - start
            # Approximate token count (word-based) when usage isn't streamed back.
            metrics["completion_tokens"] = len(full_reply.split())

        return generate(), metrics
