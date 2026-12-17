"""Dependency injection container and lifecycle coordinator for MY CODER."""

from __future__ import annotations

from pathlib import Path

from ai.model_discovery import ModelDiscoveryService
from ai.ollama_client import OllamaClient
from ai.ollama_service import OllamaServiceManager
from automation.engine import ExecutionController
from browser.chatgpt_adapter import ChatGPTBrowserAdapter
from browser.detector import ChromeDetector
from computer.antigravity_adapter import AntigravityDesktopAdapter
from computer.detector import AntigravityDetector
from config.manager import ConfigManager
from core.logging_config import configure_logging, get_logger
from core.state_machine import TaskStateMachine
from core.task_manager import TaskManager
from database.db import DatabaseManager
from database.repositories import ProjectRepository, TaskLogRepository, TaskRepository
from notifications.service import NotificationService
from orchestrator.project_orchestrator import MultiPhaseProjectOrchestrator
from orchestrator.workflow import WorkflowOrchestrator
from security.guardrails import is_running_as_admin


class AppContainer:
    """Owns and wires all core MY CODER services and manages graceful shutdown."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_manager = ConfigManager(config_path=config_path)
        cfg = self.config_manager.config

        configure_logging(Path(cfg.log_dir), level=cfg.log_level)
        self.logger = get_logger("app")
        self.logger.info("Starting MY CODER foundation services")

        if is_running_as_admin():
            self.logger.warning(
                "MY CODER is running with elevated Administrator privileges. "
                "Standard non-privileged user execution is recommended."
            )

        self.db_manager = DatabaseManager(Path(cfg.db_path))
        self.task_repo = TaskRepository(self.db_manager)
        self.log_repo = TaskLogRepository(self.db_manager)
        self.project_repo = ProjectRepository(self.db_manager)
        self.state_machine = TaskStateMachine()
        self.task_manager = TaskManager(
            task_repo=self.task_repo,
            log_repo=self.log_repo,
            state_machine=self.state_machine,
            path_validator=self.config_manager.path_validator,
        )

        self.ollama_client = OllamaClient(
            base_url=cfg.ollama_base_url,
            connect_timeout=cfg.ollama_connect_timeout_seconds,
            read_timeout=cfg.ollama_timeout_seconds,
        )
        self.model_discovery = ModelDiscoveryService(self.ollama_client, vram_gb=6.0, ram_gb=16.0)
        self.ollama_service = OllamaServiceManager(
            self.ollama_client,
            self.model_discovery,
            log_dir=Path(cfg.log_dir),
        )
        self.chrome_detector = ChromeDetector(cfg.chrome_executable_path)
        self.antigravity_detector = AntigravityDetector(cfg.antigravity_executable_path)
        self.browser_adapter = ChatGPTBrowserAdapter(
            self.chrome_detector,
            profile_dir=Path(cfg.browser_profile_dir),
            debug_port=cfg.chrome_debug_port,
        )
        self.ide_adapter = AntigravityDesktopAdapter(
            self.antigravity_detector,
            path_validator=self.config_manager.path_validator,
        )
        self.notification_service = NotificationService(enabled=cfg.notifications_enabled)
        self.controller = ExecutionController(timeout_seconds=cfg.task_timeout_seconds)

        self.orchestrator = WorkflowOrchestrator(
            config_manager=self.config_manager,
            task_manager=self.task_manager,
            ollama_client=self.ollama_client,
            model_discovery=self.model_discovery,
            ollama_service=self.ollama_service,
            chrome_detector=self.chrome_detector,
            antigravity_detector=self.antigravity_detector,
            browser_adapter=self.browser_adapter,
            ide_adapter=self.ide_adapter,
            notification_service=self.notification_service,
            controller=self.controller,
        )
        self.project_orchestrator = MultiPhaseProjectOrchestrator(
            config_manager=self.config_manager,
            project_repo=self.project_repo,
            ollama_client=self.ollama_client,
            model_discovery=self.model_discovery,
            ollama_service=self.ollama_service,
            chrome_detector=self.chrome_detector,
            antigravity_detector=self.antigravity_detector,
            browser_adapter=self.browser_adapter,
            ide_adapter=self.ide_adapter,
            notification_service=self.notification_service,
            controller=self.controller,
        )

    def apply_updated_config(self) -> None:
        """Propagate configuration updates to live services."""
        cfg = self.config_manager.config
        self.ollama_client.base_url = cfg.ollama_base_url
        self.ollama_client.connect_timeout = cfg.ollama_connect_timeout_seconds
        self.ollama_client.read_timeout = cfg.ollama_timeout_seconds
        self.chrome_detector = ChromeDetector(cfg.chrome_executable_path)
        self.antigravity_detector = AntigravityDetector(cfg.antigravity_executable_path)
        self.browser_adapter._detector = self.chrome_detector  # noqa: SLF001
        self.ide_adapter._detector = self.antigravity_detector  # noqa: SLF001
        self.ide_adapter.update_path_validator(self.config_manager.path_validator)
        self.orchestrator._chrome_detector = self.chrome_detector  # noqa: SLF001
        self.orchestrator._antigravity_detector = self.antigravity_detector  # noqa: SLF001
        self.project_orchestrator._chrome_detector = self.chrome_detector  # noqa: SLF001
        self.project_orchestrator._antigravity_detector = self.antigravity_detector  # noqa: SLF001
        self.task_manager.update_path_validator(self.config_manager.path_validator)
        self.notification_service.set_enabled(cfg.notifications_enabled)
        configure_logging(Path(cfg.log_dir), level=cfg.log_level)

    def shutdown(self) -> None:
        """Gracefully stop execution controller, browser sessions, logging handlers, and DB."""
        self.logger.info("Shutting down MY CODER services...")
        self.controller.emergency_stop()
        self.browser_adapter.close_session()
        self.db_manager.close()
        self.logger.info("MY CODER shutdown complete.")
        import logging

        root_logger = logging.getLogger("mycoder")
        for handler in list(root_logger.handlers):
            try:
                handler.flush()
                handler.close()
            except Exception:
                pass
            root_logger.removeHandler(handler)
