"""
Debug logging to a file with timestamp prefix on each line.
Format: [yyyy-MM-dd HH:mm:ss.ffffff] (Python equivalent of C# DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss ffffff")).
Enable via env LOCAL_TTS_MCP_DEBUG_LOG or settings debug_log_path.

Log verbosity (settings log_verbosity): 0=no logging, 1=full, 2=minimal (server start, debug log path, TTS raw/decoded input, success/saved path, and model unload on shutdown only; no idle unload).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

# Set at server startup from settings.log_verbosity
_LOG_VERBOSITY: int = 1


def set_log_verbosity(verbosity: int) -> None:
    """Set global log verbosity: 0=off, 1=full, 2=minimal."""
    global _LOG_VERBOSITY
    _LOG_VERBOSITY = max(0, min(2, verbosity))


def log_minimal(logger: logging.Logger, level: int, msg: str, *args: object, **kwargs: object) -> None:
    """Log only when verbosity is 1 (full) or 2 (minimal). No-op when verbosity is 0."""
    if _LOG_VERBOSITY == 0:
        return
    logger.log(level, msg, *args, **kwargs)


def log_full(logger: logging.Logger, level: int, msg: str, *args: object, **kwargs: object) -> None:
    """Log only when verbosity is 1 (full). No-op when verbosity is 0 or 2."""
    if _LOG_VERBOSITY != 1:
        return
    logger.log(level, msg, *args, **kwargs)


class TimestampedFileFormatter(logging.Formatter):
    """Format each log record with [yyyy-MM-dd HH:mm:ss.ffffff] at the start."""

    def format(self, record: logging.LogRecord) -> str:
        # Microseconds: 6 digits (Python %f gives 6 digits)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
        # Build message with level and name
        base = super().format(record)
        return f"[{ts}] {base}"


def setup_debug_log_file(log_path: str | Path | None) -> None:
    """
    If log_path is set, add a FileHandler that writes all log output to that file.
    Each line is prefixed with [yyyy-MM-dd HH:mm:ss.ffffff].
    """
    if not log_path:
        return
    path = Path(log_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8", mode="a")
        handler.setLevel(logging.DEBUG)
        # Use a formatter that includes our timestamp; the default format is simple for file
        formatter = TimestampedFileFormatter("%(levelname)s %(name)s: %(message)s")
        handler.setFormatter(formatter)
        root = logging.getLogger()
        root.addHandler(handler)
        root.setLevel(min(root.level, logging.DEBUG))
    except Exception as e:
        # Don't break startup if log file can't be created
        logging.getLogger(__name__).warning("Could not create debug log file %s: %s", path, e)
