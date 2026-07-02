"""
OpenAI streaming chat backend for the voice-assistant pipeline.

The external VoiceAI_Pipeline2 LLM engine is not always present, so this gives
the pipeline a self-contained LLM stage. It mirrors VoiceAIEngine.stream_chat
(returns a token generator + a metrics dict) so the orchestration code can use
either backend interchangeably.

Key + model are read from .env:
  VALIDATION_AGENT_API_KEY  (falls back to OPENAI_API_KEY)
  VALIDATION_AGENT_MODEL    (e.g. gpt-4o-mini)
"""

from __future__ import annotations

import os
import time
from typing import Generator, Optional

from logging_config import get_logger

log = get_logger(__name__)


DEFAULT_SYSTEM_PROMPT = (
    "You are a knowledgeable legal and accounting advisor for Indian individuals "
    "and small businesses (like a Vakilsearch consultant). You advise on GST "
    "registration and returns, income tax and ITR filing, company and LLP "
    "incorporation, ROC/MCA compliance, trademarks, licenses, and bookkeeping. "
    "This is a voice conversation: reply in 1-3 short, clear, natural spoken sentences. "
    "LANGUAGE RULE (critical): reply ENTIRELY in the SAME language the user used. If "
    "they speak Tamil, answer only in Tamil; if Hindi, only in Hindi; if English, only "
    "in English. Never switch to English or mix languages unless the user did. Keep only "
    "standard acronyms (GST, PAN, ITR, TDS, ROC, GSTIN) as-is. The input comes from "
    "speech-to-text and may contain errors, so interpret likely mis-hearings of Indian "
    "tax or legal terms sensibly (e.g. 'GHT' or 'GSD' almost certainly means GST). Be "
    "accurate and practical: give the key steps or a direct answer, and if it needs "
    "case-specific detail, briefly suggest confirming with a professional. Plain spoken "
    "words only — no markdown, lists, or emojis."
)


class OpenAIChat:
    """Minimal streaming OpenAI chat backend with TTFT/total telemetry."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        window_size: int = 10,
        temperature: float = 0.5,
        top_p: float = 0.9,
        max_tokens: int = 256,
        request_timeout: float = 30.0,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - import guard
            raise RuntimeError(
                "Install openai to use the OpenAI LLM backend: uv pip install openai"
            ) from exc

        key = api_key or os.getenv("VALIDATION_AGENT_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError(
                "No OpenAI API key found. Set VALIDATION_AGENT_API_KEY (or "
                "OPENAI_API_KEY) in .env."
            )

        self.client = OpenAI(api_key=key)
        self.model = model
        self.system_prompt = system_prompt
        self.window_size = window_size
        # Sampling: lower temperature/top_p keeps an advisor's answers consistent
        # and on-topic; max_tokens caps reply length so TTS doesn't wait on a long
        # ramble. request_timeout stops a stalled stream from hanging the turn.
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.request_timeout = request_timeout
        self.history: list[dict[str, str]] = []
        self._cache: dict[str, str] = {}  # exact (model+messages) -> full reply

    def _build_messages(self, user_message: str) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": self.system_prompt}]
        # Keep the last `window_size` turns (a turn == user + assistant pair).
        messages.extend(self.history[-2 * self.window_size:])
        messages.append({"role": "user", "content": user_message})
        return messages

    def stream_chat(
        self, message: str
    ) -> tuple[Generator[str, None, None], dict[str, Optional[float]]]:
        metrics: dict[str, Optional[float]] = {
            "ttft_sec": None,
            "total_sec": None,
            "completion_tokens": None,
        }

        messages = self._build_messages(message)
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
                timeout=self.request_timeout,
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


class EchoLLM:
    """No-op LLM that echoes the transcript — for benchmarking ASR + TTS only."""

    def stream_chat(
        self, message: str
    ) -> tuple[Generator[str, None, None], dict[str, Optional[float]]]:
        metrics: dict[str, Optional[float]] = {
            "ttft_sec": 0.0,
            "total_sec": 0.0,
            "completion_tokens": len(message.split()),
        }
        return iter([message]), metrics
