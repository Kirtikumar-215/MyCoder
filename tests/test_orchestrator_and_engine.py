"""Unit tests for ExecutionController, retry policy, and WorkflowOrchestrator."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
import httpx

from ai.model_discovery import ModelDiscoveryService
from ai.ollama_client import OllamaClient
from automation.engine import ExecutionController, run_with_retries
from browser.detector import ChromeDetector
from computer.detector import AntigravityDetector
from config.manager import ConfigManager
from core.exceptions import EmergencyStopError
from core.models import TaskStatus
from core.state_machine import TaskStateMachine
from core.task_manager import TaskManager
from database.db import DatabaseManager
from database.repositories import TaskLogRepository, TaskRepository
from notifications.service import NotificationService
from orchestrator.workflow import WorkflowOrchestrator


def test_execution_controller_pause_resume_and_stop() -> None:
    ctrl = ExecutionController(timeout_seconds=30)
    ctrl.reset()
    ctrl.pause()
    assert ctrl.is_paused is True

    resumed_flag = False

    def worker() -> None:
        nonlocal resumed_flag
        ctrl.checkpoint()
        resumed_flag = True

    t = threading.Thread(target=worker)
    t.start()
    time.sleep(0.15)
    assert resumed_flag is False
    ctrl.resume()
    t.join(timeout=2.0)
    assert resumed_flag is True

    ctrl.emergency_stop()
    try:
        ctrl.checkpoint()
        assert False, "Expected EmergencyStopError"
    except EmergencyStopError:
        pass


def test_run_with_retries() -> None:
    ctrl = ExecutionController(timeout_seconds=10)
    ctrl.reset()
    attempts = 0

    def flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise RuntimeError("transient")
        return "ok"

    result = run_with_retries(flaky, max_retries=2, controller=ctrl, backoff_seconds=0.05)
    assert result == "ok"
    assert attempts == 3


def test_workflow_orchestrator_end_to_end_with_mock_ollama(tmp_path: Path) -> None:
    cfg_mgr = ConfigManager(config_path=tmp_path / "config.json")
    cfg_mgr.update(
        default_workspace=str(tmp_path),
        allowed_workspace_roots=[str(tmp_path)],
        db_path=str(tmp_path / "orch.db"),
        log_dir=str(tmp_path / "logs"),
        notifications_enabled=False,
        dry_run_mode=True,
    )

    db = DatabaseManager(tmp_path / "orch.db")
    try:
        task_mgr = TaskManager(
            task_repo=TaskRepository(db),
            log_repo=TaskLogRepository(db),
            state_machine=TaskStateMachine(),
            path_validator=cfg_mgr.path_validator,
        )

        def mock_ollama(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/version":
                return httpx.Response(200, json={"version": "0.5.1"})
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "qwen2.5-coder:7b",
                                "size": 4_500_000_000,
                                "details": {"parameter_size": "7B", "quantization_level": "Q4_K_M"},
                            }
                        ]
                    },
                )
            if request.url.path == "/api/chat":
                lines = [
                    json.dumps({"message": {"content": "1. Plan step\n"}, "done": False}),
                    json.dumps({"message": {"content": "2. Verify"}, "done": True}),
                ]
                return httpx.Response(200, content=("\n".join(lines) + "\n").encode("utf-8"))
            return httpx.Response(404)

        ollama = OllamaClient(transport=httpx.MockTransport(mock_ollama))
        orchestrator = WorkflowOrchestrator(
            config_manager=cfg_mgr,
            task_manager=task_mgr,
            ollama_client=ollama,
            model_discovery=ModelDiscoveryService(ollama),
            chrome_detector=ChromeDetector(),
            antigravity_detector=AntigravityDetector(),
            notification_service=NotificationService(enabled=False),
        )

        task = task_mgr.create_task(
            title="Test Orchestration",
            prompt="Generate plan for sample module",
            workspace_path=str(tmp_path),
        )
        chunks: list[str] = []
        result = orchestrator.execute_task(task, on_output_chunk=chunks.append)

        assert result.status == TaskStatus.COMPLETED
        assert "1. Plan step" in "".join(chunks)
        assert "browser_handoff" in result.metadata
        assert "ide_handoff" in result.metadata
    finally:
        db.close()
