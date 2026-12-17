"""Automation execution control: pause, resume, emergency stop, retries, and timeouts."""

from __future__ import annotations

import threading
import time
from typing import Callable, TypeVar

from core.exceptions import EmergencyStopError, TaskExecutionError


T = TypeVar("T")


class ExecutionController:
    """Thread-safe pause/resume/emergency-stop coordinator for active automation tasks."""

    def __init__(self, timeout_seconds: int = 600) -> None:
        self._lock = threading.RLock()
        self._pause_event = threading.Event()
        self._pause_event.set()  # Set = running (not paused)
        self._stop_event = threading.Event()
        self._timeout_seconds = max(1, timeout_seconds)
        self._started_monotonic: float | None = None

    def reset(self, timeout_seconds: int | None = None) -> None:
        with self._lock:
            if timeout_seconds is not None:
                self._timeout_seconds = max(1, timeout_seconds)
            self._pause_event.set()
            self._stop_event.clear()
            self._started_monotonic = time.monotonic()

    def pause(self) -> None:
        with self._lock:
            self._pause_event.clear()

    def resume(self) -> None:
        with self._lock:
            self._pause_event.set()

    def emergency_stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            self._pause_event.set()  # Unblock paused waiters so they exit immediately.

    @property
    def is_paused(self) -> bool:
        return not self._pause_event.is_set()

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    def checkpoint(self, poll_interval: float = 0.1) -> None:
        """Block while paused and raise immediately on Emergency Stop or timeout."""
        while True:
            if self._stop_event.is_set():
                raise EmergencyStopError("Execution halted by Emergency Stop.")
            if self._started_monotonic is not None:
                elapsed = time.monotonic() - self._started_monotonic
                if elapsed > self._timeout_seconds:
                    raise TaskExecutionError(
                        f"Task exceeded configured timeout ({self._timeout_seconds}s)."
                    )
            if self._pause_event.wait(timeout=poll_interval):
                if self._stop_event.is_set():
                    raise EmergencyStopError("Execution halted by Emergency Stop.")
                return


def run_with_retries(
    func: Callable[[], T],
    *,
    max_retries: int,
    controller: ExecutionController,
    on_retry: Callable[[int, Exception], None] | None = None,
    backoff_seconds: float = 0.5,
) -> T:
    """Execute `func` with bounded retries while honoring pause/stop checkpoints."""
    attempt = 0
    while True:
        controller.checkpoint()
        try:
            return func()
        except EmergencyStopError:
            raise
        except Exception as exc:
            if attempt >= max_retries:
                raise
            attempt += 1
            if on_retry is not None:
                on_retry(attempt, exc)
            delay = min(5.0, backoff_seconds * attempt)
            deadline = time.monotonic() + delay
            while time.monotonic() < deadline:
                controller.checkpoint(poll_interval=0.05)
                time.sleep(0.05)
