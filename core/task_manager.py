"""Task management service coordinating persistence, state transitions, and security checks."""

from __future__ import annotations

import threading
from typing import Callable

from core.exceptions import MyCoderError
from core.logging_config import get_logger
from core.models import AutomationStage, TaskLogEntry, TaskRecord, TaskStatus, TaskTransition
from core.state_machine import TaskStateMachine
from database.repositories import TaskLogRepository, TaskRepository
from security.guardrails import PathValidator, SafetyPolicy


logger = get_logger("core.task_manager")


class TaskManager:
    """High-level manager for creating, querying, transitioning, and logging tasks."""

    def __init__(
        self,
        task_repo: TaskRepository,
        log_repo: TaskLogRepository,
        state_machine: TaskStateMachine,
        path_validator: PathValidator,
    ) -> None:
        self._lock = threading.RLock()
        self._task_repo = task_repo
        self._log_repo = log_repo
        self._state_machine = state_machine
        self._path_validator = path_validator
        self._listeners: list[Callable[[TaskRecord], None]] = []

    def update_path_validator(self, validator: PathValidator) -> None:
        with self._lock:
            self._path_validator = validator

    def subscribe(self, callback: Callable[[TaskRecord], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def _notify(self, task: TaskRecord) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(task)
            except Exception:
                pass

    def create_task(
        self,
        *,
        title: str,
        prompt: str,
        workspace_path: str,
        model_name: str = "",
        max_retries: int = 2,
    ) -> TaskRecord:
        """Validate inputs and persist a new TaskRecord."""
        clean_title = title.strip()
        clean_prompt = prompt.strip()
        if not clean_title:
            raise MyCoderError("Task title cannot be empty.")
        if not clean_prompt:
            raise MyCoderError("Task prompt cannot be empty.")

        SafetyPolicy.assert_no_credential_extraction(clean_prompt)
        SafetyPolicy.assert_not_destructive(clean_prompt, user_approved=False)

        with self._lock:
            resolved_ws = self._path_validator.validate_path(
                workspace_path,
                must_exist=False,
                require_within_allowed_roots=False,
            )

        task = TaskRecord(
            title=clean_title,
            prompt=clean_prompt,
            workspace_path=str(resolved_ws),
            model_name=model_name.strip(),
            max_retries=max(0, max_retries),
        )
        self._task_repo.create(task)
        self.log_task(task.id, "INFO", "task_manager", AutomationStage.IDLE.value, f"Created task '{task.title}'")
        self._notify(task)
        return task

    def get_task(self, task_id: str) -> TaskRecord | None:
        return self._task_repo.get(task_id)

    def list_recent_tasks(self, limit: int = 50, status: TaskStatus | None = None) -> list[TaskRecord]:
        return self._task_repo.list_recent(limit=limit, status=status)

    def get_transitions(self, task_id: str) -> list[TaskTransition]:
        return self._task_repo.get_transitions(task_id)

    def transition_task(
        self,
        task: TaskRecord,
        to_status: TaskStatus,
        *,
        stage: AutomationStage | None = None,
        reason: str = "",
        error_message: str | None = None,
    ) -> TaskTransition:
        """Apply a validated state transition and persist both task and audit row."""
        with self._lock:
            transition = self._state_machine.transition(
                task,
                to_status,
                stage=stage,
                reason=reason,
                error_message=error_message,
            )
            self._task_repo.update(task)
            self._task_repo.add_transition(transition)

        self.log_task(
            task.id,
            "INFO" if to_status != TaskStatus.FAILED else "ERROR",
            "state_machine",
            task.current_stage.value,
            f"State {transition.from_status.value} -> {transition.to_status.value}"
            + (f" ({reason})" if reason else ""),
        )
        self._notify(task)
        return transition

    def update_stage(self, task: TaskRecord, stage: AutomationStage, message: str = "") -> None:
        """Update only the automation stage while keeping current status."""
        with self._lock:
            self._state_machine.transition(task, task.status, stage=stage, reason=message)
            self._task_repo.update(task)
        if message:
            self.log_task(task.id, "INFO", "orchestrator", stage.value, message)
        self._notify(task)

    def save_task(self, task: TaskRecord) -> TaskRecord:
        with self._lock:
            self._task_repo.update(task)
        self._notify(task)
        return task

    def log_task(
        self,
        task_id: str | None,
        level: str,
        module: str,
        stage: str,
        message: str,
        details: dict | None = None,
    ) -> None:
        entry = TaskLogEntry(
            task_id=task_id,
            level=level.upper(),
            module=module,
            stage=stage,
            message=message,
            details=details or {},
        )
        try:
            self._log_repo.add(entry)
        except Exception as exc:
            logger.warning(f"Failed to persist task log entry: {exc}")

        log_fn = getattr(logger, level.lower(), logger.info)
        log_fn(message, extra={"task_id": task_id, "stage": stage, "details": details or {}})

    def query_logs(
        self,
        *,
        task_id: str | None = None,
        level: str | None = None,
        search: str | None = None,
        limit: int = 300,
    ) -> list[TaskLogEntry]:
        return self._log_repo.query(task_id=task_id, level=level, search=search, limit=limit)
