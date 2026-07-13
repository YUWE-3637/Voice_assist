"""Document-upload link delivery — interface + stub implementation.

Whisper is fundamentally unreliable at spelled alphanumeric IDs (a mis-heard PAN
means a rejected filing), so the assistant NEVER captures PAN/GST/Aadhaar/email
by voice. Instead it directs the customer to upload the required documents via a
link; the upload yields both the document image (needed for filing anyway) and,
via OCR, the ID — far more reliably than speech.

The actual delivery channel (WhatsApp / SMS / email) is not decided yet, so it
lives behind this interface. `send_document_link` is a logging stub; swap in a
real channel later without touching the assistant flow.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from logging_config import get_logger

log = get_logger(__name__)

_DOCS_PATH = Path(__file__).resolve().parent / "service_documents.json"
_docs_cache: Optional[dict] = None


def load_service_documents(path: Path | str = _DOCS_PATH) -> dict:
    """Load (and cache) the verified service->documents data."""
    global _docs_cache
    if _docs_cache is None:
        with open(path, encoding="utf-8") as f:
            _docs_cache = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
    return _docs_cache


def service_is_known(service_key: str) -> bool:
    """True if we have a VERIFIED document list for this service (never guess)."""
    return service_key in load_service_documents()


def required_documents(service_key: str) -> list[str]:
    """The verified document list for a service (empty if unknown)."""
    return list(load_service_documents().get(service_key, {}).get("documents", []))


def service_display_name(service_key: str) -> str:
    return load_service_documents().get(service_key, {}).get("display", service_key)


def send_document_link(phone: Optional[str], service_key: str) -> dict:
    """Send the customer an upload link for `service_key`'s documents.

    Interface only — the channel (WhatsApp/SMS) is undecided, so this stub just
    LOGS the intended send and returns a result dict. `phone` is the caller's
    number (from telephony caller-ID in production); it is NEVER captured by
    voice, and here it may be None (we just log the send).

    Returns {ok, service, display, documents, phone, channel}.
    """
    if not service_is_known(service_key):
        log.warning("send_document_link: unknown service %r — refusing to send "
                    "(no verified document list).", service_key)
        return {"ok": False, "service": service_key, "reason": "unknown_service"}

    display = service_display_name(service_key)
    docs = required_documents(service_key)
    dest = phone or "the caller's number on file"
    log.info("[document_delivery] STUB: would send %s upload link to %s "
             "(channel=undecided). Documents: %s", display, dest, "; ".join(docs))
    return {
        "ok": True,
        "service": service_key,
        "display": display,
        "documents": docs,
        "phone": phone,
        "channel": "stub",
    }
