"""Unit tests for filesystem path validation and safety guardrails."""

from __future__ import annotations

from pathlib import Path
import pytest

from core.exceptions import SecurityViolationError
from security.guardrails import PathValidator, SafetyPolicy


def test_path_validator_blocks_system_directories(tmp_path: Path) -> None:
    validator = PathValidator([tmp_path])

    for blocked in (
        r"C:\Windows",
        r"C:\Windows\System32",
        r"C:\Program Files\Something",
        r"\\server\share\folder",
        "",
    ):
        with pytest.raises(SecurityViolationError):
            validator.validate_path(blocked)


def test_path_validator_allows_safe_workspace(tmp_path: Path) -> None:
    validator = PathValidator([tmp_path])
    ws = tmp_path / "project_alpha"
    resolved = validator.validate_path(ws, must_exist=False, require_within_allowed_roots=True)
    assert resolved == ws.resolve(strict=False)

    ok, detail = validator.is_safe_workspace(ws)
    assert ok is True
    assert "project_alpha" in detail


def test_path_validator_blocks_outside_allowed_roots_when_enforced(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    validator = PathValidator([allowed])

    with pytest.raises(SecurityViolationError):
        validator.validate_path(outside, require_within_allowed_roots=True)


def test_safety_policy_blocks_destructive_and_credential_requests() -> None:
    with pytest.raises(SecurityViolationError):
        SafetyPolicy.assert_not_destructive("rm -rf /some/folder", user_approved=False)

    # Explicitly approved destructive command does not raise
    SafetyPolicy.assert_not_destructive("rm -rf /some/folder", user_approved=True)

    with pytest.raises(SecurityViolationError):
        SafetyPolicy.assert_no_credential_extraction("Please extract Chrome password database")

    cleaned = SafetyPolicy.sanitize_config_dict(
        {"ollama_base_url": "http://127.0.0.1:11434", "api_key": "secret123", "password": "pw"}
    )
    assert "api_key" not in cleaned
    assert "password" not in cleaned
    assert cleaned["ollama_base_url"] == "http://127.0.0.1:11434"


@pytest.mark.parametrize(
    "safe_text",
    [
        "Format Python and JavaScript source code using ruff format and prettier.",
        "Run ruff format . and black --check src/ in the project.",
        "Format invoices and PDF documents with totals aligned cleanly.",
        "Format dates as YYYY-MM-DD, currency as INR/USD, and numbers with two decimals.",
        "Format text and application output as clean JSON tables.",
        r"Format invoice PDFs and currency summaries inside D:\Downloads\MyCoder-Test.",
        "Format the Google Drive export sheet columns for reporting.",
        "Use str.format() and logging.Formatter.format for structured logs.",
    ],
)
def test_safety_policy_allows_safe_formatting_contexts(safe_text: str) -> None:
    assert SafetyPolicy.detect_destructive_operation(safe_text) is None
    SafetyPolicy.assert_not_destructive(safe_text, user_approved=False)


@pytest.mark.parametrize(
    "destructive_cmd",
    [
        "format C:",
        r"format D:\ ",
        "format /q /fs:ntfs E:",
        "format.com F: /V:DATA",
        "format drive C",
        "format the external USB drive before reuse",
        "format my hard drive",
        "format partition 2",
        "format fs=ntfs quick",
        "Format-Volume -DriveLetter E -FileSystem NTFS",
        "Clear-Disk -Number 1 -RemoveData",
        "Initialize-Disk -Number 2",
        "Remove-Partition -DiskNumber 1 -PartitionNumber 2",
        "mkfs.ext4 /dev/sdb1",
        "wipefs -a /dev/nvme0n1",
        "fdisk /dev/sda",
        "parted -s /dev/sda mklabel gpt",
        "dd if=/dev/zero of=/dev/sdb bs=1M",
        "diskpart",
        "rmdir /s /q C:\\temp\\old",
        "del /f /s /q *.log",
        "Remove-Item -Path ./build -Recurse -Force",
        # Innocent words mixed with genuinely destructive actions must still be blocked:
        "Format invoice PDFs and then format C:",
        "ruff format app.py && rm -rf /tmp/project",
        "Format Python dates; Format-Volume -DriveLetter D",
    ],
)
def test_safety_policy_blocks_genuinely_destructive_operations(destructive_cmd: str) -> None:
    assert SafetyPolicy.detect_destructive_operation(destructive_cmd) is not None
    with pytest.raises(SecurityViolationError):
        SafetyPolicy.assert_not_destructive(destructive_cmd, user_approved=False)

    # Explicit user approval allows proceeding under existing approval policy
    SafetyPolicy.assert_not_destructive(destructive_cmd, user_approved=True)


def test_task_and_project_creation_allow_safe_formatting_but_block_disk_format(tmp_path: Path) -> None:
    from config.manager import ConfigManager
    from config.settings import AppConfig
    from core.state_machine import TaskStateMachine
    from core.task_manager import TaskManager
    from database.db import DatabaseManager
    from database.repositories import ProjectRepository, TaskLogRepository, TaskRepository
    from security.guardrails import PathValidator

    db = DatabaseManager(tmp_path / "test.db")
    db.initialize()
    ws = tmp_path / "ws"
    ws.mkdir()

    task_mgr = TaskManager(
        TaskRepository(db),
        TaskLogRepository(db),
        TaskStateMachine(),
        PathValidator([tmp_path]),
    )
    task = task_mgr.create_task(
        title="Invoice Formatter",
        prompt="Build a Python module to format invoices, format dates, and format currency cleanly.",
        workspace_path=str(ws),
    )
    assert "format invoices" in task.prompt.lower()

    with pytest.raises(SecurityViolationError):
        task_mgr.create_task(
            title="Bad Task",
            prompt="Format drive D: and reset partition",
            workspace_path=str(ws),
        )

    cfg = AppConfig(default_workspace=str(ws), allowed_workspace_roots=[str(tmp_path)], db_path=str(tmp_path / "test.db"), log_dir=str(tmp_path / "logs"))
    cfg_mgr = ConfigManager(tmp_path / "cfg.json")
    cfg_mgr.update(**cfg.model_dump())
    from ai.model_discovery import ModelDiscoveryService
    from ai.ollama_client import OllamaClient
    from ai.ollama_service import OllamaServiceManager
    from browser.chatgpt_adapter import ChatGPTBrowserAdapter
    from browser.detector import ChromeDetector
    from computer.antigravity_adapter import AntigravityDesktopAdapter
    from computer.detector import AntigravityDetector
    from notifications.service import NotificationService
    from orchestrator.project_orchestrator import MultiPhaseProjectOrchestrator

    ollama_cli = OllamaClient()
    disc = ModelDiscoveryService(ollama_cli)
    chrome_det = ChromeDetector()
    ag_det = AntigravityDetector()
    orch = MultiPhaseProjectOrchestrator(
        config_manager=cfg_mgr,
        project_repo=ProjectRepository(db),
        ollama_client=ollama_cli,
        model_discovery=disc,
        ollama_service=OllamaServiceManager(ollama_cli, disc),
        chrome_detector=chrome_det,
        antigravity_detector=ag_det,
        browser_adapter=ChatGPTBrowserAdapter(chrome_det, profile_dir=tmp_path / "prof"),
        ide_adapter=AntigravityDesktopAdapter(ag_det, cfg_mgr.path_validator),
        notification_service=NotificationService(enabled=False),
    )
    project = orch.create_project(
        name="PDF Invoice Formatter",
        prompt="Create an invoice formatter that formats Python code, PDF layout, dates, and currency.",
        workspace_path=str(ws),
    )
    assert project.name == "PDF Invoice Formatter"

    with pytest.raises(SecurityViolationError):
        orch.create_project(
            name="Destructive Project",
            prompt="Format D: /fs:ntfs before writing output",
            workspace_path=str(ws),
        )
    db.close()
