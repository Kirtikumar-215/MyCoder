"""SQLite repositories for tasks, state transitions, and structured logs."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from core.models import (
    AutomationStage,
    PhaseStatus,
    ProjectPhaseRecord,
    ProjectRecord,
    ProjectStatus,
    TaskLogEntry,
    TaskRecord,
    TaskStatus,
    TaskTransition,
)
from database.db import DatabaseManager


class TaskRepository:
    """CRUD and query operations for TaskRecord and TaskTransition."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create(self, task: TaskRecord) -> TaskRecord:
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO tasks (
                    id, title, prompt, workspace_path, model_name,
                    status, current_stage, retry_count, max_retries,
                    error_message, result_summary, metadata_json,
                    created_at, updated_at, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task.id,
                    task.title,
                    task.prompt,
                    task.workspace_path,
                    task.model_name,
                    task.status.value,
                    task.current_stage.value,
                    task.retry_count,
                    task.max_retries,
                    task.error_message,
                    task.result_summary,
                    json.dumps(task.metadata, ensure_ascii=False),
                    task.created_at,
                    task.updated_at,
                    task.started_at,
                    task.completed_at,
                ),
            )
        return task

    def update(self, task: TaskRecord) -> TaskRecord:
        with self._db.transaction() as conn:
            conn.execute(
                """
                UPDATE tasks SET
                    title = ?,
                    prompt = ?,
                    workspace_path = ?,
                    model_name = ?,
                    status = ?,
                    current_stage = ?,
                    retry_count = ?,
                    max_retries = ?,
                    error_message = ?,
                    result_summary = ?,
                    metadata_json = ?,
                    updated_at = ?,
                    started_at = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (
                    task.title,
                    task.prompt,
                    task.workspace_path,
                    task.model_name,
                    task.status.value,
                    task.current_stage.value,
                    task.retry_count,
                    task.max_retries,
                    task.error_message,
                    task.result_summary,
                    json.dumps(task.metadata, ensure_ascii=False),
                    task.updated_at,
                    task.started_at,
                    task.completed_at,
                    task.id,
                ),
            )
        return task

    def get(self, task_id: str) -> TaskRecord | None:
        with self._db.transaction() as conn:
            row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
        return self._row_to_task(row) if row is not None else None

    def list_recent(self, limit: int = 50, status: TaskStatus | None = None) -> list[TaskRecord]:
        with self._db.transaction() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status.value, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_task(r) for r in rows]

    def delete(self, task_id: str) -> bool:
        with self._db.transaction() as conn:
            cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            return cur.rowcount > 0

    def add_transition(self, transition: TaskTransition) -> TaskTransition:
        with self._db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO task_transitions (
                    task_id, from_status, to_status, stage, reason, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    transition.task_id,
                    transition.from_status.value,
                    transition.to_status.value,
                    transition.stage.value,
                    transition.reason,
                    transition.timestamp,
                ),
            )
            transition.id = cur.lastrowid
        return transition

    def get_transitions(self, task_id: str) -> list[TaskTransition]:
        with self._db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM task_transitions WHERE task_id = ? ORDER BY id ASC",
                (task_id,),
            ).fetchall()
        return [
            TaskTransition(
                id=row["id"],
                task_id=row["task_id"],
                from_status=TaskStatus(row["from_status"]),
                to_status=TaskStatus(row["to_status"]),
                stage=AutomationStage(row["stage"]),
                reason=row["reason"],
                timestamp=row["timestamp"],
            )
            for row in rows
        ]

    @staticmethod
    def _row_to_task(row: sqlite3.Row) -> TaskRecord:
        metadata: dict[str, Any]
        try:
            metadata = json.loads(row["metadata_json"] or "{}")
        except json.JSONDecodeError:
            metadata = {}
        return TaskRecord(
            id=row["id"],
            title=row["title"],
            prompt=row["prompt"],
            workspace_path=row["workspace_path"],
            model_name=row["model_name"],
            status=TaskStatus(row["status"]),
            current_stage=AutomationStage(row["current_stage"]),
            retry_count=row["retry_count"],
            max_retries=row["max_retries"],
            error_message=row["error_message"],
            result_summary=row["result_summary"],
            metadata=metadata,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
        )


class TaskLogRepository:
    """Persists and queries structured task execution logs in SQLite."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def add(self, entry: TaskLogEntry) -> TaskLogEntry:
        with self._db.transaction() as conn:
            cur = conn.execute(
                """
                INSERT INTO task_logs (
                    task_id, timestamp, level, module, stage, message, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.task_id,
                    entry.timestamp,
                    entry.level,
                    entry.module,
                    entry.stage,
                    entry.message,
                    json.dumps(entry.details, ensure_ascii=False),
                ),
            )
            entry.id = cur.lastrowid
        return entry

    def query(
        self,
        *,
        task_id: str | None = None,
        level: str | None = None,
        search: str | None = None,
        limit: int = 300,
    ) -> list[TaskLogEntry]:
        clauses: list[str] = []
        params: list[Any] = []
        if task_id:
            clauses.append("task_id = ?")
            params.append(task_id)
        if level and level.upper() != "ALL":
            clauses.append("level = ?")
            params.append(level.upper())
        if search:
            clauses.append("(message LIKE ? OR module LIKE ? OR stage LIKE ?)")
            term = f"%{search}%"
            params.extend([term, term, term])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM task_logs {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._db.transaction() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()

        entries: list[TaskLogEntry] = []
        for row in reversed(rows):
            try:
                details = json.loads(row["details_json"] or "{}")
            except json.JSONDecodeError:
                details = {}
            entries.append(
                TaskLogEntry(
                    id=row["id"],
                    task_id=row["task_id"],
                    timestamp=row["timestamp"],
                    level=row["level"],
                    module=row["module"],
                    stage=row["stage"],
                    message=row["message"],
                    details=details,
                )
            )
        return entries


class ProjectRepository:
    """CRUD and phase persistence operations for multi-phase autonomous projects."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create_project(self, project: ProjectRecord) -> ProjectRecord:
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO projects (
                    id, name, original_prompt, workspace_path, model_name,
                    status, total_phases, current_phase, current_iteration,
                    chatgpt_conversation_url, current_app, current_chatgpt_op,
                    current_antigravity_op, latest_antigravity_result,
                    latest_chatgpt_review, final_summary, error_message,
                    repeated_failure_count, last_error_signature, metadata_json,
                    created_at, updated_at, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project.id,
                    project.name,
                    project.original_prompt,
                    project.workspace_path,
                    project.model_name,
                    project.status.value,
                    project.total_phases,
                    project.current_phase,
                    project.current_iteration,
                    project.chatgpt_conversation_url,
                    project.current_app,
                    project.current_chatgpt_op,
                    project.current_antigravity_op,
                    project.latest_antigravity_result,
                    project.latest_chatgpt_review,
                    project.final_summary,
                    project.error_message,
                    project.repeated_failure_count,
                    project.last_error_signature,
                    json.dumps(project.metadata, ensure_ascii=False),
                    project.created_at,
                    project.updated_at,
                    project.started_at,
                    project.completed_at,
                ),
            )
        return project

    def update_project(self, project: ProjectRecord) -> ProjectRecord:
        with self._db.transaction() as conn:
            conn.execute(
                """
                UPDATE projects SET
                    name = ?,
                    original_prompt = ?,
                    workspace_path = ?,
                    model_name = ?,
                    status = ?,
                    total_phases = ?,
                    current_phase = ?,
                    current_iteration = ?,
                    chatgpt_conversation_url = ?,
                    current_app = ?,
                    current_chatgpt_op = ?,
                    current_antigravity_op = ?,
                    latest_antigravity_result = ?,
                    latest_chatgpt_review = ?,
                    final_summary = ?,
                    error_message = ?,
                    repeated_failure_count = ?,
                    last_error_signature = ?,
                    metadata_json = ?,
                    updated_at = ?,
                    started_at = ?,
                    completed_at = ?
                WHERE id = ?
                """,
                (
                    project.name,
                    project.original_prompt,
                    project.workspace_path,
                    project.model_name,
                    project.status.value,
                    project.total_phases,
                    project.current_phase,
                    project.current_iteration,
                    project.chatgpt_conversation_url,
                    project.current_app,
                    project.current_chatgpt_op,
                    project.current_antigravity_op,
                    project.latest_antigravity_result,
                    project.latest_chatgpt_review,
                    project.final_summary,
                    project.error_message,
                    project.repeated_failure_count,
                    project.last_error_signature,
                    json.dumps(project.metadata, ensure_ascii=False),
                    project.updated_at,
                    project.started_at,
                    project.completed_at,
                    project.id,
                ),
            )
        return project

    def get_project(self, project_id: str) -> ProjectRecord | None:
        with self._db.transaction() as conn:
            row = conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
        return self._row_to_project(row) if row is not None else None

    def list_projects(self, limit: int = 50) -> list[ProjectRecord]:
        with self._db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM projects ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_project(r) for r in rows]

    def delete_project(self, project_id: str) -> bool:
        with self._db.transaction() as conn:
            cur = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
            return cur.rowcount > 0

    def upsert_phase(self, phase: ProjectPhaseRecord) -> ProjectPhaseRecord:
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO project_phases (
                    id, project_id, phase_number, title, objective,
                    acceptance_criteria, antigravity_prompt, status,
                    retry_count, max_retries, antigravity_response,
                    chatgpt_review, changed_files_json, verification_notes,
                    error_message, started_at, completed_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_id, phase_number) DO UPDATE SET
                    title = excluded.title,
                    objective = excluded.objective,
                    acceptance_criteria = excluded.acceptance_criteria,
                    antigravity_prompt = excluded.antigravity_prompt,
                    status = excluded.status,
                    retry_count = excluded.retry_count,
                    max_retries = excluded.max_retries,
                    antigravity_response = excluded.antigravity_response,
                    chatgpt_review = excluded.chatgpt_review,
                    changed_files_json = excluded.changed_files_json,
                    verification_notes = excluded.verification_notes,
                    error_message = excluded.error_message,
                    started_at = COALESCE(project_phases.started_at, excluded.started_at),
                    completed_at = excluded.completed_at,
                    updated_at = excluded.updated_at
                """,
                (
                    phase.id,
                    phase.project_id,
                    phase.phase_number,
                    phase.title,
                    phase.objective,
                    phase.acceptance_criteria,
                    phase.antigravity_prompt,
                    phase.status.value,
                    phase.retry_count,
                    phase.max_retries,
                    phase.antigravity_response,
                    phase.chatgpt_review,
                    json.dumps(phase.changed_files, ensure_ascii=False),
                    phase.verification_notes,
                    phase.error_message,
                    phase.started_at,
                    phase.completed_at,
                    phase.updated_at,
                ),
            )
        return phase

    def get_phases(self, project_id: str) -> list[ProjectPhaseRecord]:
        with self._db.transaction() as conn:
            rows = conn.execute(
                "SELECT * FROM project_phases WHERE project_id = ? ORDER BY phase_number ASC",
                (project_id,),
            ).fetchall()
        return [self._row_to_phase(r) for r in rows]

    def get_phase(self, project_id: str, phase_number: int) -> ProjectPhaseRecord | None:
        with self._db.transaction() as conn:
            row = conn.execute(
                "SELECT * FROM project_phases WHERE project_id = ? AND phase_number = ?",
                (project_id, phase_number),
            ).fetchone()
        return self._row_to_phase(row) if row is not None else None

    @staticmethod
    def _row_to_project(row: sqlite3.Row) -> ProjectRecord:
        try:
            metadata = json.loads(row["metadata_json"] or "{}")
        except json.JSONDecodeError:
            metadata = {}
        return ProjectRecord(
            id=row["id"],
            name=row["name"],
            original_prompt=row["original_prompt"],
            workspace_path=row["workspace_path"],
            model_name=row["model_name"],
            status=ProjectStatus(row["status"]),
            total_phases=row["total_phases"],
            current_phase=row["current_phase"],
            current_iteration=row["current_iteration"],
            chatgpt_conversation_url=row["chatgpt_conversation_url"],
            current_app=row["current_app"],
            current_chatgpt_op=row["current_chatgpt_op"],
            current_antigravity_op=row["current_antigravity_op"],
            latest_antigravity_result=row["latest_antigravity_result"],
            latest_chatgpt_review=row["latest_chatgpt_review"],
            final_summary=row["final_summary"],
            error_message=row["error_message"],
            repeated_failure_count=row["repeated_failure_count"],
            last_error_signature=row["last_error_signature"],
            metadata=metadata,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
        )

    @staticmethod
    def _row_to_phase(row: sqlite3.Row) -> ProjectPhaseRecord:
        try:
            changed_files = json.loads(row["changed_files_json"] or "[]")
        except json.JSONDecodeError:
            changed_files = []
        return ProjectPhaseRecord(
            id=row["id"],
            project_id=row["project_id"],
            phase_number=row["phase_number"],
            title=row["title"],
            objective=row["objective"],
            acceptance_criteria=row["acceptance_criteria"],
            antigravity_prompt=row["antigravity_prompt"],
            status=PhaseStatus(row["status"]),
            retry_count=row["retry_count"],
            max_retries=row["max_retries"],
            antigravity_response=row["antigravity_response"],
            chatgpt_review=row["chatgpt_review"],
            changed_files=changed_files,
            verification_notes=row["verification_notes"],
            error_message=row["error_message"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            updated_at=row["updated_at"],
        )
