"""Task lifecycle state machine with validated transitions."""

from __future__ import annotations

import threading
from typing import Callable

from core.exceptions import InvalidStateTransitionError
from core.models import AutomationStage, TaskRecord, TaskStatus, TaskTransition, utc_now_iso


ALLOWED_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.PENDING: frozenset({
        TaskStatus.QUEUED,
        TaskStatus.RUNNING,
        TaskStatus.CANCELLED,
        TaskStatus.STOPPED,
    }),
    TaskStatus.QUEUED: frozenset({
        TaskStatus.RUNNING,
        TaskStatus.CANCELLED,
        TaskStatus.STOPPED,
    }),
    TaskStatus.RUNNING: frozenset({
        TaskStatus.PAUSED,
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.STOPPED,
        TaskStatus.CANCELLED,
    }),
    TaskStatus.PAUSED: frozenset({
        TaskStatus.RUNNING,
        TaskStatus.CANCELLED,
        TaskStatus.STOPPED,
        TaskStatus.FAILED,
    }),
    TaskStatus.FAILED: frozenset({
        TaskStatus.QUEUED,
        TaskStatus.RUNNING,
        TaskStatus.CANCELLED,
    }),
    TaskStatus.COMPLETED: frozenset(),
    TaskStatus.CANCELLED: frozenset(),
    TaskStatus.STOPPED: frozenset(),
}

TERMINAL_STATUSES: frozenset[TaskStatus] = frozenset({
    TaskStatus.COMPLETED,
    TaskStatus.CANCELLED,
    TaskStatus.STOPPED,
})


class TaskStateMachine:
    """Manages valid status and stage transitions for tasks."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._observers: list[Callable[[TaskRecord, TaskTransition], None]] = []

    def subscribe(self, callback: Callable[[TaskRecord, TaskTransition], None]) -> None:
        with self._lock:
            if callback not in self._observers:
                self._observers.append(callback)

    def can_transition(self, current: TaskStatus, target: TaskStatus) -> bool:
        """Return True if transitioning from `current` to `target` is valid."""
        if current == target:
            return True
        return target in ALLOWED_TRANSITIONS.get(current, frozenset())

    def transition(
        self,
        task: TaskRecord,
        to_status: TaskStatus,
        stage: AutomationStage | None = None,
        reason: str = "",
        error_message: str | None = None,
    ) -> TaskTransition:
        """Validate and apply a status/stage transition on `task`."""
        with self._lock:
            from_status = task.status
            if not self.can_transition(from_status, to_status):
                raise InvalidStateTransitionError(
                    f"Cannot transition task {task.id} from {from_status.value} to {to_status.value}"
                )

            now = utc_now_iso()
            next_stage = stage if stage is not None else task.current_stage
            task.status = to_status
            task.current_stage = next_stage
            task.updated_at = now

            if to_status == TaskStatus.RUNNING and task.started_at is None:
                task.started_at = now
            if to_status in TERMINAL_STATUSES:
                task.completed_at = now
            if error_message is not None:
                task.error_message = error_message

            record = TaskTransition(
                task_id=task.id,
                from_status=from_status,
                to_status=to_status,
                stage=next_stage,
                reason=reason,
                timestamp=now,
            )
            observers = list(self._observers)

        for observer in observers:
            try:
                observer(task, record)
            except Exception:
                pass
        return record
