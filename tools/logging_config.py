"""Structured logging with correlation IDs, JSON output, and log levels.

Usage in any product:
    from tools.logging_config import get_logger, setup_logging, correlation_id

    setup_logging()                    # call once at process start
    logger = get_logger(__name__)

    with correlation_id("req-123"):
        logger.info("extraction started", extra={"page_count": 5})
        logger.error("model load failed", extra={"error": str(e), "model": "qwen2.5"})

Output (JSON lines to stderr):
    {"timestamp":"2026-10-23T14:22:11.123Z","level":"INFO","logger":"extractor","message":"extraction started","correlation_id":"req-123","page_count":5}
    {"timestamp":"2026-10-23T14:22:11.456Z","level":"ERROR","logger":"extractor","message":"model load failed","correlation_id":"req-123","error":"CUDA out of memory","model":"qwen2.5"}
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Optional

# Context variable for correlation ID (thread- and async-safe)
_correlation_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "correlation_id", default=None
)

# Process-wide setup flag
_setup_done = False
_setup_lock = threading.Lock()


class CorrelationIdFilter(logging.Filter):
    """Inject correlation_id into every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = _correlation_id.get() or "-"
        return True


class JsonFormatter(logging.Formatter):
    """JSON Lines formatter with timestamp, level, logger, message, correlation_id, and extra fields."""

    def format(self, record: logging.LogRecord) -> str:
        base = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "correlation_id": getattr(record, "correlation_id", "-"),
        }
        # Include any extra fields passed via logger.info(..., extra={...})
        for key, value in record.__dict__.items():
            if key not in {
                "name", "msg", "args", "created", "filename", "funcName",
                "levelname", "levelno", "lineno", "module", "msecs",
                "message", "name", "pathname", "process", "processName",
                "relativeCreated", "thread", "threadName", "exc_info",
                "exc_text", "stack_info", "correlation_id",
            }:
                base[key] = value
        return json.dumps(base, ensure_ascii=False)


def setup_logging(
    level: int = logging.INFO,
    json_output: bool = True,
    stream: Any = sys.stderr,
) -> None:
    """Configure the root logger. Call once at process startup.

    Args:
        level: Minimum log level.
        json_output: If True, emit JSON Lines; otherwise, human-readable.
        stream: Output stream (default stderr).
    """
    global _setup_done
    with _setup_lock:
        if _setup_done:
            return
        root = logging.getLogger()
        root.setLevel(level)
        # Remove existing handlers to avoid duplicates
        for h in list(root.handlers):
            root.removeHandler(h)
        handler = logging.StreamHandler(stream)
        handler.setLevel(level)
        handler.addFilter(CorrelationIdFilter())
        if json_output:
            handler.setFormatter(JsonFormatter())
        else:
            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s %(levelname)-8s %(name)s [%(correlation_id)s] %(message)s"
                )
            )
        root.addHandler(handler)
        _setup_done = True


def get_logger(name: str) -> logging.Logger:
    """Get a logger that inherits the root configuration."""
    if not _setup_done:
        setup_logging()
    return logging.getLogger(name)


@contextmanager
def correlation_id(cid: Optional[str] = None):
    """Context manager that sets a correlation ID for the current context.

    Args:
        cid: Explicit ID, or None to generate a new UUID.

    Example:
        with correlation_id("req-123"):
            logger.info("started")  # logs include correlation_id="req-123"
    """
    token = _correlation_id.set(cid or uuid.uuid4().hex[:12])
    try:
        yield
    finally:
        _correlation_id.reset(token)


def new_correlation_id() -> str:
    """Generate a new correlation ID without setting it."""
    return uuid.uuid4().hex[:12]


# Convenience: structured log helpers
def log_exception(logger: logging.Logger, msg: str, exc: BaseException, **extra):
    """Log an exception with full traceback and structured extras."""
    logger.exception(msg, extra={**extra, "exception_type": type(exc).__name__})


def log_perf(logger: logging.Logger, operation: str, duration_ms: float, **extra):
    """Log a performance measurement."""
    logger.info(f"{operation} completed", extra={**extra, "operation": operation, "duration_ms": duration_ms})