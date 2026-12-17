"""Unit tests for SQLite database persistence and repositories."""

from __future__ import annotations

from pathlib import Path

from core.models import AutomationStage, TaskLogEntry, TaskRecord, TaskStatus, TaskTransition
from database.db import DatabaseManager
from database.repositories import TaskLogRepository, TaskRepository


def test_database_task_and_log_repositories(tmp_path: Path) -> None:
    db_path = tmp_path / "test_mycoder.db"
    db = DatabaseManager(db_path)
    try:
        assert db.health_check() is True
        task_repo = TaskRepository(db)
        log_repo = TaskLogRepository(db)

        task = TaskRecord(
            title="Build unit test",
            prompt="Implement module X",
            workspace_path=str(tmp_path),
            model_name="qwen2.5-coder:7b",
        )
        task_repo.create(task)

        fetched = task_repo.get(task.id)
        assert fetched is not None
        assert fetched.title == "Build unit test"
        assert fetched.status == TaskStatus.PENDING

        task.status = TaskStatus.RUNNING
        task.current_stage = AutomationStage.PLANNING_WITH_OLLAMA
        task_repo.update(task)
        task_repo.add_transition(
            TaskTransition(
                task_id=task.id,
                from_status=TaskStatus.PENDING,
                to_status=TaskStatus.RUNNING,
                stage=AutomationStage.PLANNING_WITH_OLLAMA,
                reason="Started",
            )
        )

        transitions = task_repo.get_transitions(task.id)
        assert len(transitions) == 1
        assert transitions[0].to_status == TaskStatus.RUNNING

        log_repo.add(
            TaskLogEntry(
                task_id=task.id,
                level="INFO",
                module="test",
                stage=AutomationStage.PLANNING_WITH_OLLAMA.value,
                message="Planning started",
                details={"step": 1},
            )
        )
        logs = log_repo.query(task_id=task.id, level="INFO", search="Planning")
        assert len(logs) == 1
        assert logs[0].details == {"step": 1}

        assert task_repo.delete(task.id) is True
        assert task_repo.get(task.id) is None
    finally:
        db.close()
