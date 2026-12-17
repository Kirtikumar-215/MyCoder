"""Background Qt workers keeping the desktop GUI responsive during I/O and AI tasks."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QThread, Signal

from ai.model_discovery import ModelDiscoveryService
from ai.models import OllamaStatusSnapshot, OllamaTestResult
from ai.ollama_client import OllamaClient
from browser.detector import ChromeDetector
from computer.detector import AntigravityDetector
from core.models import AutomationStage, ComponentHealth, ProjectRecord, TaskRecord
from orchestrator.project_orchestrator import MultiPhaseProjectOrchestrator
from orchestrator.workflow import WorkflowOrchestrator


@dataclass(slots=True)
class EnvironmentProbeResult:
    """Combined non-blocking status snapshot for Ollama, Chrome, Antigravity, and DB."""

    ollama: OllamaStatusSnapshot
    chrome: ComponentHealth
    antigravity: ComponentHealth
    db_ok: bool


class EnvironmentProbeWorker(QThread):
    """Probes local Ollama, Chrome, Antigravity IDE, and SQLite off the UI thread."""

    probe_finished = Signal(object)

    def __init__(
        self,
        *,
        model_discovery: ModelDiscoveryService,
        chrome_detector: ChromeDetector,
        antigravity_detector: AntigravityDetector,
        db_health_fn,
        preferred_model: str = "",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._model_discovery = model_discovery
        self._chrome_detector = chrome_detector
        self._antigravity_detector = antigravity_detector
        self._db_health_fn = db_health_fn
        self._preferred_model = preferred_model

    def run(self) -> None:
        ollama_snap = self._model_discovery.inspect_environment(preferred_model=self._preferred_model)
        chrome_health = self._chrome_detector.inspect_status()
        ag_health = self._antigravity_detector.inspect_status()
        db_ok = bool(self._db_health_fn())
        self.probe_finished.emit(
            EnvironmentProbeResult(
                ollama=ollama_snap,
                chrome=chrome_health,
                antigravity=ag_health,
                db_ok=db_ok,
            )
        )


class OllamaTestWorker(QThread):
    """Tests connectivity and inference latency for a selected Ollama model."""

    test_finished = Signal(object)

    def __init__(self, client: OllamaClient, model: str, parent=None) -> None:
        super().__init__(parent)
        self._client = client
        self._model = model

    def run(self) -> None:
        result: OllamaTestResult = self._client.test_model(self._model)
        self.test_finished.emit(result)


class OllamaStreamWorker(QThread):
    """Streams a test chat prompt from Ollama to verify streaming responses."""

    chunk_received = Signal(str)
    stream_finished = Signal(bool, str)

    def __init__(self, client: OllamaClient, model: str, prompt: str, parent=None) -> None:
        super().__init__(parent)
        self._client = client
        self._model = model
        self._prompt = prompt
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            for chunk in self._client.stream_chat(
                model=self._model,
                messages=[{"role": "user", "content": self._prompt}],
                options={"num_predict": 256, "temperature": 0.2},
                should_cancel=lambda: self._cancelled,
            ):
                self.chunk_received.emit(chunk)
            self.stream_finished.emit(True, "")
        except Exception as exc:
            self.stream_finished.emit(False, str(exc))


class TaskExecutionWorker(QThread):
    """Executes a WorkflowOrchestrator task in a background thread."""

    output_chunk = Signal(str)
    stage_changed = Signal(str, str)
    task_finished = Signal(object)

    def __init__(self, orchestrator: WorkflowOrchestrator, task: TaskRecord, parent=None) -> None:
        super().__init__(parent)
        self._orchestrator = orchestrator
        self._task = task

    def run(self) -> None:
        result = self._orchestrator.execute_task(
            self._task,
            on_output_chunk=self.output_chunk.emit,
            on_stage_changed=lambda stage, msg: self.stage_changed.emit(
                stage.value if isinstance(stage, AutomationStage) else str(stage),
                msg,
            ),
        )
        self.task_finished.emit(result)


class ProjectExecutionWorker(QThread):
    """Executes a MultiPhaseProjectOrchestrator project in a background thread."""

    project_updated = Signal(object)
    phases_updated = Signal(object)
    activity_line = Signal(str)
    project_finished = Signal(object)

    def __init__(
        self,
        orchestrator: MultiPhaseProjectOrchestrator,
        project: ProjectRecord,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._orchestrator = orchestrator
        self._project = project

    def run(self) -> None:
        result = self._orchestrator.execute_project(
            self._project,
            on_project_updated=self.project_updated.emit,
            on_phases_updated=self.phases_updated.emit,
            on_activity=self.activity_line.emit,
        )
        self.project_finished.emit(result)
