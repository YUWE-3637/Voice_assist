"""
Central logging configuration for the voice-assistant.

One place to control log level and format. Entrypoints (Streamlit apps, CLI
daemons) call ``setup_logging()`` once at startup; every module obtains its own
namespaced logger via ``get_logger(__name__)``.

This keeps the project's existing convention: loggers live under the
``voice_pipeline`` namespace (see ``audio_io`` / ``pipeline``) so all logs share
one parent and one handler. The log level can be overridden with the LOG_LEVEL
environment variable (e.g. LOG_LEVEL=DEBUG).
"""

from __future__ import annotations

import logging
import os

ROOT_LOGGER_NAME = "voice_pipeline"
DEFAULT_FORMAT = "%(asctime)s [%(name)s] %(levelname)s - %(message)s"
DEFAULT_DATEFMT = "%H:%M:%S"

_configured = False


def setup_logging(
    level: str | int | None = None,
    *,
    fmt: str = DEFAULT_FORMAT,
    datefmt: str = DEFAULT_DATEFMT,
    force: bool = False,
) -> logging.Logger:
    """Configure the ``voice_pipeline`` logger once and return it.

    Safe to call multiple times; subsequent calls are no-ops unless ``force`` is
    True. ``level`` may be a string ("DEBUG") or a logging constant; when None it
    falls back to the LOG_LEVEL env var, then INFO.
    """
    global _configured
    root = logging.getLogger(ROOT_LOGGER_NAME)

    if _configured and not force:
        return root

    if level is None:
        level = os.environ.get("LOG_LEVEL", "INFO")
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)

    if force:
        for handler in list(root.handlers):
            root.removeHandler(handler)

    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(fmt, datefmt=datefmt))
        root.addHandler(handler)

    root.setLevel(level)
    # Don't double-log through the root logger's own handlers.
    root.propagate = False
    _configured = True
    return root


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a logger under the ``voice_pipeline`` namespace.

    Configures logging lazily on first use, so modules can call this at import
    time without each entrypoint having to call ``setup_logging`` first.
    """
    setup_logging()
    if not name or name in ("__main__", ROOT_LOGGER_NAME):
        return logging.getLogger(ROOT_LOGGER_NAME)
    short = name.rsplit(".", 1)[-1]
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{short}")
