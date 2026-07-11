from __future__ import annotations

import importlib.util
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Generator, Optional

from logging_config import get_logger

log = get_logger(__name__)


PROJECTS_DIR = Path(__file__).resolve().parents[1]
VOICEAI_PIPELINE2_DIR = PROJECTS_DIR / "VoiceAI_Pipeline2"
LLM_ENGINE_PATH = VOICEAI_PIPELINE2_DIR / "llm_engine.py"


class VoiceAIEngine:
    """Adapter around projects/VoiceAI_Pipeline2/llm_engine.py."""

    def __init__(self, model_key: str = "8b", window_size: int = 10) -> None:
        if not LLM_ENGINE_PATH.exists():
            raise FileNotFoundError(f"Could not find {LLM_ENGINE_PATH}")

        sys.path.insert(0, str(VOICEAI_PIPELINE2_DIR))
        spec = importlib.util.spec_from_file_location("voiceai_pipeline2_llm_engine", LLM_ENGINE_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load module spec for {LLM_ENGINE_PATH}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.engine = module.LLMEngine(model_key=model_key, window_size=window_size)

    def supports_streaming(self) -> bool:
        return hasattr(self.engine, "client") and hasattr(self.engine, "_build_messages")

    def stream_chat(
        self, message: str, routing_hint: Optional[str] = None
    ) -> tuple[Generator[str, None, None], dict[str, Optional[float]]]:
        # routing_hint is accepted for interface parity with OpenAIChat/GroqChat;
        # the external VoiceAI_Pipeline2 engine builds its own messages, so the
        # hint isn't injected here (multi-language routing is best-effort only
        # on this backend).
        metrics: dict[str, Optional[float]] = {"ttft_sec": None, "total_sec": None}
        chunks_queue: queue.Queue[object] = queue.Queue()
        sentinel = object()

        def produce() -> None:
            start = time.perf_counter()
            chunks: list[str] = []

            try:
                if not self.supports_streaming() or getattr(self.engine, "model_key", "") == "all":
                    result = self.engine.chat(message)
                    metrics["ttft_sec"] = result.latency_ms / 1000.0
                    metrics["total_sec"] = result.latency_ms / 1000.0
                    chunks_queue.put(result.reply)
                    return

                stream = self.engine.client.chat.completions.create(
                    model=self.engine.model_id,
                    messages=self.engine._build_messages(message),
                    stream=True,
                )

                for event in stream:
                    delta = event.choices[0].delta
                    chunk = getattr(delta, "content", None)
                    if not chunk:
                        continue
                    if metrics["ttft_sec"] is None:
                        metrics["ttft_sec"] = time.perf_counter() - start
                    chunks.append(chunk)
                    chunks_queue.put(chunk)

                full_reply = self.engine._clean_for_voice("".join(chunks))
                self.engine._update_history(message, full_reply)
                metrics["total_sec"] = time.perf_counter() - start
            except Exception:
                metrics["total_sec"] = time.perf_counter() - start
                chunks_queue.put(sys.exc_info()[1])
            finally:
                chunks_queue.put(sentinel)

        def generate() -> Generator[str, None, None]:
            worker = threading.Thread(target=produce, name="llm-stream-producer", daemon=True)
            worker.start()
            while True:
                item = chunks_queue.get()
                if item is sentinel:
                    worker.join(timeout=0.1)
                    break
                if isinstance(item, BaseException):
                    raise item
                yield str(item)

        return generate(), metrics
