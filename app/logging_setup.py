"""Logging configuration with automatic secret redaction.

API keys are never logged: a filter scrubs the configured key and anything that
looks like a Google API key from every record before it is written.
"""

from __future__ import annotations

import logging
import re
import sys
from logging.handlers import RotatingFileHandler

from app import paths

_GOOGLE_KEY_RE = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
_EXTRA_SECRETS: set[str] = set()

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def register_secret(secret: str | None) -> None:
    """Tell the redactor about a secret value that must never be logged."""
    if secret and len(secret) >= 8:
        _EXTRA_SECRETS.add(secret)


def redact(text: str) -> str:
    """Return ``text`` with known secrets and API-key-shaped strings masked."""
    for secret in _EXTRA_SECRETS:
        text = text.replace(secret, "***")
    return _GOOGLE_KEY_RE.sub("***", text)


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # malformed format args - never break logging
            return True
        record.msg = redact(message)
        record.args = ()
        if record.exc_info:
            # Pre-render the traceback so it is redacted too.
            formatter = logging.Formatter()
            record.exc_text = redact(formatter.formatException(record.exc_info))
            record.exc_info = None
        return True


def setup_logging(debug: bool = False) -> None:
    """Configure root logging to console and a rotating file in the data folder."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(logging.DEBUG if debug else logging.INFO)

    redactor = RedactingFilter()
    formatter = logging.Formatter(LOG_FORMAT)

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)
    console.addFilter(redactor)
    root.addHandler(console)

    try:
        file_handler = RotatingFileHandler(
            paths.logs_dir() / "contextai.log",
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redactor)
        root.addHandler(file_handler)
    except OSError as exc:  # read-only profile etc. Console logging still works.
        root.warning("File logging disabled: %s", exc)

    # Third-party libraries are chatty at DEBUG and may echo request URLs.
    for noisy in ("httpx", "httpcore", "urllib3", "PIL", "faster_whisper", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
