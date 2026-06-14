"""Structured logging configuration shared by nodes, clients and the harness.

Every log line is emitted as a single JSON object so that the interleaved output
of a five-node cluster can be filtered and inspected after the fact (for example
with ``jq 'select(.node==2)'``).  When stdout is a TTY a compact, colour-free
human-readable line is used instead so live runs stay readable.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from typing import Any


class JsonFormatter(logging.Formatter):
    """Format each record as a one-line JSON object with stable field names."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 4),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # Any structured fields attached via ``logger.info(msg, extra={"fields": {...}})``
        # are merged in at the top level so they are easy to query.
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, separators=(",", ":"))


class HumanFormatter(logging.Formatter):
    """A terse, human-friendly formatter for interactive runs."""

    def format(self, record: logging.LogRecord) -> str:
        clock = time.strftime("%H:%M:%S", time.localtime(record.created))
        millis = int((record.created - int(record.created)) * 1000)
        fields = getattr(record, "fields", None)
        suffix = ""
        if isinstance(fields, dict) and fields:
            suffix = "  " + " ".join(f"{k}={v}" for k, v in fields.items())
        return f"{clock}.{millis:03d} {record.levelname:<5} {record.name}: {record.getMessage()}{suffix}"


def configure_logging(level: str = "INFO", json_logs: bool | None = None) -> None:
    """Install a single stderr handler with the chosen formatter.

    Args:
        level: Logging level name (e.g. ``"INFO"``, ``"DEBUG"``).
        json_logs: Force JSON (``True``) or human (``False``) output.  When
            ``None``, JSON is used unless stderr is an interactive terminal.
    """
    if json_logs is None:
        json_logs = not sys.stderr.isatty()
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(JsonFormatter() if json_logs else HumanFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())


def get_logger(name: str) -> logging.Logger:
    """Return a named logger (thin wrapper to keep imports in one place)."""
    return logging.getLogger(name)


def log_fields(logger: logging.Logger, level: int, msg: str, **fields: Any) -> None:
    """Emit ``msg`` at ``level`` with arbitrary structured ``fields`` attached.

    Example:
        ``log_fields(log, logging.INFO, "became leader", term=4, votes=3)``
    """
    if logger.isEnabledFor(level):
        logger.log(level, msg, extra={"fields": fields})
