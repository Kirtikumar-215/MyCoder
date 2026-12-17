"""Structured logging configuration and in-memory log broadcasting."""

from __future__ import annotations

from collections import deque
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
import threading
from typing import Callable

from core.models import TaskLogEntry, utc_now_iso


_SENSITIVE_PATTERN = re.compile(
    r"(?i)(api[_-]?key|password|secret|token|authorization)\s*[:=]\s*['\"]?([^\s'\"]+)"
)


def sanitize_log_text(text: str) -> str:
    """Redact accidental secret-like key/value substrings from log messages."""
    return _SENSITIVE_PATTERN.sub(r"\1=[REDACTED]", text)


class LogBroadcaster:
    """Thread-safe ring buffer and listener registry for GUI activity logs."""

    def __init__(self, maxlen: int = 2000) -> None:
        self._lock = threading.RLock()
        self._entries: deque[TaskLogEntry] = deque(maxlen=maxlen)
        self._listeners: list[Callable[[TaskLogEntry], None]] = []

    def publish(self, entry: TaskLogEntry) -> None:
        with self._lock:
            self._entries.append(entry)
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(entry)
            except Exception:
                # Never allow a UI listener failure to break logging.
                pass

    def subscribe(self, callback: Callable[[TaskLogEntry], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def unsubscribe(self, callback: Callable[[TaskLogEntry], None]) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def recent(self, limit: int = 200) -> list[TaskLogEntry]:
        with self._lock:
            items = list(self._entries)
        return items[-limit:]


_GLOBAL_BROADCASTER = LogBroadcaster()


def get_log_broadcaster() -> LogBroadcaster:
    """Return the global in-memory log broadcaster."""
    return _GLOBAL_BROADCASTER


class JsonLineFormatter(logging.Formatter):
    """Formats log records as single-line JSON for reliable parsing."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": utc_now_iso(),
            "level": record.levelname,
            "module": record.name,
            "task_id": getattr(record, "task_id", None),
            "stage": getattr(record, "stage", ""),
            "message": sanitize_log_text(record.getMessage()),
        }
        details = getattr(record, "details", None)
        if isinstance(details, dict) and details:
            payload["details"] = details
        if record.exc_info:
            payload["exception"] = sanitize_log_text(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


class BroadcasterHandler(logging.Handler):
    """Logging handler that forwards structured records to the GUI broadcaster."""

    def __init__(self, broadcaster: LogBroadcaster) -> None:
        super().__init__()
        self._broadcaster = broadcaster

    def emit(self, record: logging.LogRecord) -> None:
        try:
            entry = TaskLogEntry(
                level=record.levelname,
                module=record.name,
                message=sanitize_log_text(record.getMessage()),
                task_id=getattr(record, "task_id", None),
                stage=getattr(record, "stage", ""),
                details=getattr(record, "details", {}) or {},
                timestamp=utc_now_iso(),
            )
            self._broadcaster.publish(entry)
        except Exception:
            self.handleError(record)


def configure_logging(
    log_dir: Path,
    level: str = "INFO",
    log_filename: str = "mycoder.log",
) -> logging.Logger:
    """Configure root `mycoder` logger with rotating JSON file and broadcaster handlers."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / log_filename

    logger = logging.getLogger("mycoder")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    # Clear existing handlers when reconfiguring cleanly.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass

    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(JsonLineFormatter())

    broadcaster_handler = BroadcasterHandler(_GLOBAL_BROADCASTER)
    broadcaster_handler.setLevel(numeric_level)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )

    logger.addHandler(file_handler)
    logger.addHandler(broadcaster_handler)
    logger.addHandler(console_handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `mycoder` namespace."""
    if name.startswith("mycoder"):
        return logging.getLogger(name)
    return logging.getLogger(f"mycoder.{name}")
