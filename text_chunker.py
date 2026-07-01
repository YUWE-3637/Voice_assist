from __future__ import annotations

import re

from logging_config import get_logger

log = get_logger(__name__)


class SentenceChunker:
    """Turns token chunks into TTS-sized sentence chunks."""

    SENTENCE_END_RE = re.compile(r"(?<=[.!?।])\s+")

    def __init__(self, max_chars: int = 220) -> None:
        self.max_chars = max_chars
        self.buffer = ""

    def push(self, text: str) -> list[str]:
        self.buffer += text
        chunks: list[str] = []

        pieces = self.SENTENCE_END_RE.split(self.buffer)
        if len(pieces) > 1:
            complete, self.buffer = pieces[:-1], pieces[-1]
            chunks.extend(piece.strip() for piece in complete if piece.strip())

        if len(self.buffer) >= self.max_chars:
            split_at = self.buffer.rfind(" ", 0, self.max_chars)
            split_at = split_at if split_at > 40 else self.max_chars
            chunks.append(self.buffer[:split_at].strip())
            self.buffer = self.buffer[split_at:].strip()

        return chunks

    def flush(self) -> list[str]:
        if not self.buffer.strip():
            return []
        chunk = self.buffer.strip()
        self.buffer = ""
        return [chunk]


class WordChunker:
    """Emit speech in fixed-size word groups (set size=1 for word-by-word).

    Smaller groups => lower time-to-first-audio and a more incremental feel, at
    the cost of more TTS calls (more overhead + gaps when synthesis is slow).
    """

    def __init__(self, words_per_chunk: int = 3) -> None:
        self.n = max(1, words_per_chunk)
        self.buffer = ""
        # Matches leading space + N words that are each FOLLOWED by whitespace
        # (i.e. proven complete). The remainder is sliced verbatim so spacing is
        # never mangled.
        self._pat = re.compile(r"\s*(?:\S+\s+){%d}" % self.n)

    def push(self, text: str) -> list[str]:
        self.buffer += text
        chunks: list[str] = []
        while True:
            m = self._pat.match(self.buffer)
            if not m or m.end() == 0:
                break
            chunk = self.buffer[: m.end()].strip()
            self.buffer = self.buffer[m.end() :]
            if chunk:
                chunks.append(chunk)
        return chunks

    def flush(self) -> list[str]:
        chunk = self.buffer.strip()
        self.buffer = ""
        return [chunk] if chunk else []
