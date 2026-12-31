"""One place that decides what the backend logs and how. Every module just uses logging.getLogger(__name__)."""

import logging
import os

from redaction import redact

_CHATTY = ("httpx", "httpcore", "chromadb", "urllib3", "openai", "anthropic")      # one line per request, or more


class RedactingFormatter(logging.Formatter):
    """Masks anything that looks like a key or token, in messages and in tracebacks."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


def configure() -> None:
    """Log to stderr at LOG_LEVEL (default INFO; DEBUG also shows each chunk and model call)."""
    level = getattr(logging, (os.getenv("LOG_LEVEL") or "INFO").strip().upper(), None)
    handler = logging.StreamHandler()
    handler.setFormatter(RedactingFormatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"))
    logging.basicConfig(level=level if isinstance(level, int) else logging.INFO, handlers=[handler])
    for name in _CHATTY:
        logging.getLogger(name).setLevel(logging.WARNING)
