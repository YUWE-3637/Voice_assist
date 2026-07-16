"""Transport-agnostic conversation logger.

Persists a conversation as a pretty-printed JSON file, CONTINUOUSLY — the file is
rewritten after every message, so a crash mid-session never loses history. The
write is atomic (temp file + os.replace) so the JSON can't be left half-written.

Deliberately knows nothing about Streamlit, WebRTC, or audio: it takes plain
(role, content, optional metadata) so the SAME logger works for the current
browser test harness AND the production telephony pipeline. See the
va-architecture-telephony memory: the browser app is throwaway; this module is
meant to carry over.

session.json schema:
{
  "session_id": "...",
  "started_at": "ISO-8601",
  "ended_at":   "ISO-8601",
  "messages": [
    {"timestamp": "ISO-8601", "role": "user"|"assistant",
     "content": "...", "timing": {...}?, "resources": {...}?}
  ],
  "metadata": {"model": ..., "asr_model": ..., "language": ...,
               "duration_seconds": ..., "audio_capture": ...}
}
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


def now_iso() -> str:
    """Local-timezone ISO-8601 timestamp with milliseconds (e.g. 2026-07-15T13:48:28.512+05:30)."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class SessionLogger:
    def __init__(self, session_id: str, session_dir: str | Path, metadata: Optional[dict] = None):
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.session_dir / "session.json"
        self.data: dict[str, Any] = {
            "session_id": session_id,
            "started_at": now_iso(),
            "ended_at": None,
            "messages": [],
            "metadata": dict(metadata or {}),
        }
        self._write()

    def add_message(self, role: str, content: str, *, timing: Optional[dict] = None,
                    resources: Optional[dict] = None, timestamp: Optional[str] = None) -> None:
        """Append one message and persist immediately (continuous logging)."""
        msg: dict[str, Any] = {"timestamp": timestamp or now_iso(), "role": role, "content": content}
        if timing:
            msg["timing"] = timing
        if resources:
            msg["resources"] = resources
        self.data["messages"].append(msg)
        self.data["ended_at"] = msg["timestamp"]
        self._update_duration()
        self._write()

    def set_metadata(self, **kw: Any) -> None:
        self.data["metadata"].update({k: v for k, v in kw.items() if v is not None})
        self._write()

    def finalize(self) -> None:
        self.data["ended_at"] = now_iso()
        self._update_duration()
        self._write()

    def _update_duration(self) -> None:
        try:
            start = datetime.fromisoformat(self.data["started_at"])
            end = datetime.fromisoformat(self.data["ended_at"])
            self.data["metadata"]["duration_seconds"] = round((end - start).total_seconds(), 1)
        except Exception:
            pass

    def _write(self) -> None:
        # Atomic: write a temp file then rename, so a crash can never leave a
        # half-written (unparseable) session.json.
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
