"""Core domain models and enumerations for MY CODER."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
import uuid


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TaskStatus(str, Enum):
    """Lifecycle status of an automation task."""

    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    STOPPED = "stopped"


class AutomationStage(str, Enum):
    """Granular stage within the automation pipeline."""

    IDLE = "idle"
    INITIALIZING = "initializing"
    VALIDATING_ENVIRONMENT = "validating_environment"
    PLANNING_WITH_OLLAMA = "planning_with_ollama"
    BROWSER_AUTOMATION = "browser_automation"
    IDE_AUTOMATION = "ide_automation"
    VERIFYING_OUTPUT = "verifying_output"
    FINALIZING = "finalizing"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    EMERGENCY_STOPPED = "emergency_stopped"


class HealthState(str, Enum):
    """Availability status of an external or local dependency."""

    CONNECTED = "connected"
    READY = "ready"
    RUNNING = "running"
    DISCONNECTED = "disconnected"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


@dataclass(slots=True)
class ComponentHealth:
    """Health snapshot for Ollama, Chrome, Antigravity, or Database."""

    name: str
    state: HealthState
    detail: str
    executable_path: str | None = None
    checked_at: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class TaskRecord:
    """Persistent task entity representing a single MY CODER development job."""

    title: str
    prompt: str
    workspace_path: str
    model_name: str = ""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: TaskStatus = TaskStatus.PENDING
    current_stage: AutomationStage = AutomationStage.IDLE
    retry_count: int = 0
    max_retries: int = 2
    error_message: str = ""
    result_summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    started_at: str | None = None
    completed_at: str | None = None


@dataclass(slots=True)
class TaskTransition:
    """Audit record of a task state machine transition."""

    task_id: str
    from_status: TaskStatus
    to_status: TaskStatus
    stage: AutomationStage
    reason: str = ""
    timestamp: str = field(default_factory=utc_now_iso)
    id: int | None = None


@dataclass(slots=True)
class TaskLogEntry:
    """Structured execution or application log entry."""

    level: str
    module: str
    message: str
    task_id: str | None = None
    stage: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=utc_now_iso)
    id: int | None = None


class ProjectStatus(str, Enum):
    """Lifecycle status of a multi-phase autonomous project."""

    PENDING = "pending"
    PLANNING = "planning"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    STOPPED = "stopped"


class PhaseStatus(str, Enum):
    """Lifecycle status of an individual project phase."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    STOPPED = "stopped"


@dataclass(slots=True)
class ProjectPhaseRecord:
    """Persistent entity tracking a single development phase in a multi-phase project."""

    project_id: str
    phase_number: int
    title: str
    objective: str = ""
    acceptance_criteria: str = ""
    antigravity_prompt: str = ""
    status: PhaseStatus = PhaseStatus.PENDING
    retry_count: int = 0
    max_retries: int = 2
    antigravity_response: str = ""
    chatgpt_review: str = ""
    changed_files: list[str] = field(default_factory=list)
    verification_notes: str = ""
    error_message: str = ""
    started_at: str | None = None
    completed_at: str | None = None
    updated_at: str = field(default_factory=utc_now_iso)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass(slots=True)
class ProjectRecord:
    """Persistent entity tracking a full autonomous multi-phase project."""

    name: str
    original_prompt: str
    workspace_path: str
    model_name: str = ""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    status: ProjectStatus = ProjectStatus.PENDING
    total_phases: int = 0
    current_phase: int = 0
    current_iteration: int = 0
    chatgpt_conversation_url: str = ""
    current_app: str = "Idle"
    current_chatgpt_op: str = "Idle"
    current_antigravity_op: str = "Idle"
    latest_antigravity_result: str = ""
    latest_chatgpt_review: str = ""
    final_summary: str = ""
    error_message: str = ""
    repeated_failure_count: int = 0
    last_error_signature: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)
    started_at: str | None = None
    completed_at: str | None = None
    antigravity_execution_id: str = ""
    antigravity_started_at: str = ""
    antigravity_elapsed_seconds: float = 0.0
    antigravity_is_working: bool = False
    antigravity_timeout_seconds: int = 1200
    antigravity_status_text: str = "Idle"
