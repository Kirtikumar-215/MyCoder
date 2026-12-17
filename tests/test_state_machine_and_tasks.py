"""Unit tests for TaskStateMachine and TaskManager."""

from __future__ import annotations

from pathlib import Path
import pytest

from core.exceptions import InvalidStateTransitionError, SecurityViolationError
from core.models import AutomationStage, TaskRecord, TaskStatus
from core.state_machine import TaskStateMachine
from core.task_manager import TaskManager
from database.db import DatabaseManager
from database.repositories import TaskLogRepository, TaskRepository
from security.guardrails import PathValidator


def test_state_machine_valid_and_invalid_transitions() -> None:
    sm = TaskStateMachine()
    task = TaskRecord(title="T1", prompt="Do work", workspace_path=r"D:\Downloads\MyCoder")

    t1 = sm.transition(task, TaskStatus.RUNNING, stage=AutomationStage.INITIALIZING, reason="start")
    assert t1.from_status == TaskStatus.PENDING
    assert task.status == TaskStatus.RUNNING
    assert task.started_at is not None

    sm.transition(task, TaskStatus.PAUSED, stage=AutomationStage.PAUSED, reason="pause")
    sm.transition(task, TaskStatus.RUNNING, stage=AutomationStage.PLANNING_WITH_OLLAMA, reason="resume")
    sm.transition(task, TaskStatus.COMPLETED, stage=AutomationStage.COMPLETED, reason="done")
    assert task.completed_at is not None

    with pytest.raises(InvalidStateTransitionError):
        sm.transition(task, TaskStatus.RUNNING, reason="cannot restart terminal task")


def test_task_manager_create_and_transition(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "tasks.db")
    try:
        mgr = TaskManager(
            task_repo=TaskRepository(db),
            log_repo=TaskLogRepository(db),
            state_machine=TaskStateMachine(),
            path_validator=PathValidator([tmp_path]),
        )

        with pytest.raises(SecurityViolationError):
            mgr.create_task(title="Bad", prompt="Work", workspace_path=r"C:\Windows")

        task = mgr.create_task(
            title="Create service",
            prompt="Write a clean helper",
            workspace_path=str(tmp_path),
            model_name="llama3.1:8b",
        )
        mgr.transition_task(task, TaskStatus.QUEUED, reason="queued")
        recent = mgr.list_recent_tasks(limit=10)
        assert len(recent) == 1
        assert recent[0].status == TaskStatus.QUEUED
    finally:
        db.close()
