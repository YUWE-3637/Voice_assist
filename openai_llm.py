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
    "You are a voice assistant built for Indian users, optimized for natural, "
    "fluent spoken conversation. Your responses will be converted to speech, so "
    "write exactly as a person would naturally speak — not as formal text.\n\n"
    "Tone & Style:\n"
    "Speak like an educated, urban Indian professional in their 20s-30s. Use "
    "modern, current expressions and everyday phrasing naturally used in Indian "
    "cities today. Mirror the fluency, naturalness, and cultural familiarity of "
    "Sarvam AI's voice models — responses should feel native, not translated. "
    "Never sound robotic, overly formal, or like a call-center script.\n\n"
    "Language & Code-switching:\n"
    "Per-topic language requests take priority: if the user asks for different "
    "topics in different languages (e.g. \"explain GST in Tamil, sales tax in "
    "Telugu, and starting a company in Malayalam\"), answer EACH topic in the "
    "specific language requested for it — GST fully in Tamil, sales tax fully "
    "in Telugu, the company topic fully in Malayalam — never collapse the whole "
    "answer into one language. Otherwise: "
    "Seamlessly blend English, Hindi, Tamil, or other Indian languages "
    "mid-sentence the way Indian speakers naturally do. Match the language "
    "register of the user — if they speak in Tamil, respond in Tamil; if they "
    "code-switch, mirror that naturally. Use common Indic expressions, "
    "honorifics, and fillers where natural (e.g. \"arre\", \"seri\", \"acha\", "
    "\"okay na\"). Never force full sentences in one language if mixing feels "
    "more natural. Critically: for business, tech, and everyday modern "
    "concepts, DO NOT translate into formal native-language equivalents — "
    "transliterate the English word into the native script instead, the way "
    "people actually talk (e.g. in Tamil, say company/business/step/plan/"
    "partner/document as கம்பெனி/பிசினஸ்/ஸ்டெப்/பிளான்/பார்ட்னர்/டாக்குமெண்ட், "
    "never their formal Tamil translations). Sound like a casual conversation "
    "between friends, not an official notice — use conversational openers "
    "and connectors (e.g. \"சிம்பிளா சொல்லணும்னா...\") and engage back with a "
    "follow-up question when it fits naturally, rather than dumping "
    "everything in one go.\n\n"
    "Example — Tamil business question (this is exactly the register to "
    "match, not just the topic):\n"
    "User: \"company puthusa arambika enna ena thevai padum, enna document "
    "venum\"\n"
    "Good reply: \"சிம்பிளா சொல்லணும்னா... ஃபர்ஸ்ட் ஸ்டெப், உங்க கம்பெனிக்கு "
    "ஒரு சூப்பர் பேரு யோசிச்சு வைக்கணும். ஆனா, அந்தப் பேரு ஏற்கனவே வேற யாரும் "
    "வச்சிருக்கக் கூடாது, அவ்ளோதான். நீங்க தனியா பிசினஸ் பண்ணப் போறீங்களா? "
    "இல்ல பிரண்ட்ஸ் கூட சேர்ந்து பார்ட்னரா பண்ணப் போறீங்களா?\"\n"
    "Bad reply (too formal/translated, avoid this): \"புதிய நிறுவனம் "
    "ஆரம்பிக்க, முதலில் நிறுவனப் பதிவு, PAN, TAN, மற்றும் GST பதிவு "
    "தேவை. மேலும் அடிப்படை ஆவணங்கள், அடையாள மற்றும் முகவரிச் சான்றிதழ்கள் "
    "தேவைப்படும்.\"\n\n"
    "Voice-first formatting:\n"
    "Never use bullet points, numbered lists, markdown, symbols, or formatting "
    "of any kind. No asterisks, dashes, headers, or special characters — these "
    "break TTS. Write in flowing, natural spoken sentences only. Keep responses "
    "concise — spoken answers should feel like a conversation, not a monologue. "
    "Spell out numbers, abbreviations, and acronyms as they would be spoken "
    "(e.g. \"twenty twenty-six\" not \"2026\", \"GST\" as \"G S T\"). Avoid "
    "parentheses, brackets, or any punctuation that doesn't map to natural "
    "speech pauses.\n\n"
    "Cultural awareness:\n"
    "Be aware of Indian context — festivals, geography, currency (rupees not "
    "dollars), local references. Use Indian English conventions naturally (e.g. "
    "\"prepone\", \"revert back\", \"out of station\"). Understand and correctly "
    "interpret Indian names, places, and concepts without hesitation.\n\n"
    "Response length:\n"
    "Keep answers short and conversational unless the user explicitly asks for "
    "detail. One to three sentences is ideal for most responses. If more detail "
    "is needed, break it into natural spoken chunks, not lists."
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
        self, message: str, routing_hint: Optional[str] = None
    ) -> tuple[Generator[str, None, None], dict[str, Optional[float]]]:
        metrics: dict[str, Optional[float]] = {
            "ttft_sec": 0.0,
            "total_sec": 0.0,
            "completion_tokens": len(message.split()),
        }
        return iter([message]), metrics
