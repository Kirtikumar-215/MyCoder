"""Main PySide6 desktop window coordinating all views and background workers."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from ai.models import OllamaTestResult
from app.container import AppContainer
from core.exceptions import ConfigurationError, MyCoderError
from core.logging_config import get_log_broadcaster
from core.models import AutomationStage, ProjectPhaseRecord, ProjectRecord, ProjectStatus, TaskLogEntry, TaskRecord, TaskStatus
from interface.styles import DARK_STYLESHEET
from interface.views.dashboard import DashboardView
from interface.views.logs import ActivityLogsView
from interface.views.monitor import AutomationMonitorView
from interface.views.new_task import NewTaskView
from interface.views.ollama_status import OllamaStatusView
from interface.views.project_dashboard import ProjectExecutionView
from interface.views.settings import SettingsView
from interface.workers import (
    EnvironmentProbeResult,
    EnvironmentProbeWorker,
    OllamaStreamWorker,
    OllamaTestWorker,
    ProjectExecutionWorker,
    TaskExecutionWorker,
)


def create_app_icon() -> QIcon:
    """Create a crisp programmatic app icon so packaging needs no external image asset."""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setBrush(QColor("#0f172a"))
    painter.setPen(QColor("#38bdf8"))
    painter.drawRoundedRect(2, 2, 60, 60, 14, 14)
    painter.setPen(QColor("#38bdf8"))
    font = painter.font()
    font.setPointSize(20)
    font.setBold(True)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "MC")
    painter.end()
    return QIcon(pixmap)


class MainWindow(QMainWindow):
    """Primary MY CODER application window."""

    _log_entry_received = Signal(object)

    def __init__(self, container: AppContainer, parent=None) -> None:
        super().__init__(parent)
        self._container = container
        self._active_task: TaskRecord | None = None
        self._active_project: ProjectRecord | None = None
        self._active_phases: list[ProjectPhaseRecord] = []
        self._selected_pending_task: TaskRecord | None = None
        self._probe_worker: EnvironmentProbeWorker | None = None
        self._task_worker: TaskExecutionWorker | None = None
        self._project_worker: ProjectExecutionWorker | None = None
        self._test_worker: OllamaTestWorker | None = None
        self._stream_worker: OllamaStreamWorker | None = None
        self._last_probe: EnvironmentProbeResult | None = None
        self._closing = False

        self.setWindowTitle("MY CODER — Autonomous Local AI Agent")
        self.setMinimumSize(1160, 740)
        self.setWindowIcon(create_app_icon())
        self.setStyleSheet(DARK_STYLESHEET)

        self._setup_tray()
        self._build_ui()
        self._wire_signals()
        self._load_initial_data()

        # Non-blocking background environment polling
        cfg = self._container.config_manager.config
        self._probe_timer = QTimer(self)
        self._probe_timer.setInterval(cfg.ui_refresh_interval_ms)
        self._probe_timer.timeout.connect(self.trigger_environment_probe)
        self._probe_timer.start()

        QTimer.singleShot(50, self.trigger_environment_probe)

    def _setup_tray(self) -> None:
        self._tray = QSystemTrayIcon(self.windowIcon(), self)
        self._tray.setToolTip("MY CODER")
        if QSystemTrayIcon.isSystemTrayAvailable():
            self._tray.show()
            self._container.notification_service.set_tray_fallback(
                lambda title, msg: self._tray.showMessage(title, msg, QSystemTrayIcon.MessageIcon.Information, 4000)
            )

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        shell = QHBoxLayout(central)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        # Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(220)
        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(14, 18, 14, 16)
        side_layout.setSpacing(6)

        brand = QLabel("MY CODER")
        brand.setObjectName("BrandTitle")
        brand_sub = QLabel("Local AI Desktop Agent")
        brand_sub.setObjectName("BrandSubtitle")
        side_layout.addWidget(brand)
        side_layout.addWidget(brand_sub)
        side_layout.addSpacing(14)

        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)
        nav_items = [
            ("Dashboard", 0),
            ("New Task", 1),
            ("Automation Monitor", 2),
            ("Activity Logs", 3),
            ("Settings", 4),
            ("Ollama Status", 5),
            ("Project Execution", 6),
        ]
        self._nav_buttons: list[QPushButton] = []
        for label, idx in nav_items:
            btn = QPushButton(label)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked, page_idx=idx: self.switch_page(page_idx))
            self._nav_group.addButton(btn, idx)
            side_layout.addWidget(btn)
            self._nav_buttons.append(btn)
        self._nav_buttons[0].setChecked(True)

        side_layout.addStretch(1)
        footer_lbl = QLabel("MY CODER v0.1.0\n100% Local · No Paid APIs")
        footer_lbl.setObjectName("MutedText")
        side_layout.addWidget(footer_lbl)

        shell.addWidget(sidebar)

        # Pages
        self.pages = QStackedWidget()
        cfg = self._container.config_manager.config
        self.dashboard_view = DashboardView()
        self.new_task_view = NewTaskView(
            self._container.config_manager.path_validator,
            cfg.default_workspace,
        )
        self.monitor_view = AutomationMonitorView()
        self.logs_view = ActivityLogsView()
        self.settings_view = SettingsView(cfg)
        self.ollama_view = OllamaStatusView()
        self.project_view = ProjectExecutionView(
            self._container.config_manager.path_validator,
            cfg.default_workspace,
        )

        self.pages.addWidget(self.dashboard_view)
        self.pages.addWidget(self.new_task_view)
        self.pages.addWidget(self.monitor_view)
        self.pages.addWidget(self.logs_view)
        self.pages.addWidget(self.settings_view)
        self.pages.addWidget(self.ollama_view)
        self.pages.addWidget(self.project_view)
        shell.addWidget(self.pages, 1)

        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("MY CODER ready")

    def _wire_signals(self) -> None:
        # Dashboard
        self.dashboard_view.new_task_page_requested.connect(lambda: self.switch_page(1))
        self.dashboard_view.refresh_requested.connect(self.trigger_environment_probe)
        self.dashboard_view.open_chatgpt_requested.connect(self.open_chatgpt_login_browser)
        self.dashboard_view.start_task_requested.connect(self.start_selected_or_pending_task)
        self.dashboard_view.pause_requested.connect(self.pause_active_task)
        self.dashboard_view.resume_requested.connect(self.resume_active_task)
        self.dashboard_view.emergency_stop_requested.connect(self.emergency_stop_active_task)
        self.dashboard_view.task_selected.connect(self._on_task_selected_from_history)

        # New Task
        self.new_task_view.create_and_start_requested.connect(
            lambda t, p, w, m, r: self._create_task(t, p, w, m, r, start_now=True)
        )
        self.new_task_view.queue_task_requested.connect(
            lambda t, p, w, m, r: self._create_task(t, p, w, m, r, start_now=False)
        )

        # Monitor
        self.monitor_view.pause_requested.connect(self.pause_active_task)
        self.monitor_view.resume_requested.connect(self.resume_active_task)
        self.monitor_view.emergency_stop_requested.connect(self.emergency_stop_active_task)

        # Logs
        self.logs_view.filter_changed.connect(self._refresh_logs_table)
        self._log_entry_received.connect(self.logs_view.append_entry)
        self._broadcaster_callback = self._on_log_broadcast
        get_log_broadcaster().subscribe(self._broadcaster_callback)

        # Settings
        self.settings_view.save_requested.connect(self._save_settings)
        self.settings_view.reset_requested.connect(self._reset_settings)

        # Ollama Status
        self.ollama_view.refresh_requested.connect(self.trigger_environment_probe)
        self.ollama_view.select_model_requested.connect(self._select_active_model)
        self.ollama_view.test_model_requested.connect(self._test_ollama_model)
        self.ollama_view.stream_test_requested.connect(self._stream_test_ollama)

        # Multi-Phase Project Execution
        self.project_view.start_project_requested.connect(self._start_new_project)
        self.project_view.pause_project_requested.connect(self._pause_active_project)
        self.project_view.resume_project_requested.connect(self._resume_active_project)
        self.project_view.emergency_stop_requested.connect(self.emergency_stop_active_task)
        self.project_view.cancel_project_requested.connect(self._cancel_active_project)
        self.project_view.resume_previous_requested.connect(self._resume_previous_project)
        self.project_view.refresh_history_requested.connect(self._refresh_project_history)

    def _on_log_broadcast(self, entry: TaskLogEntry) -> None:
        if not self._closing:
            self._log_entry_received.emit(entry)

    def switch_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        if 0 <= index < len(self._nav_buttons):
            self._nav_buttons[index].setChecked(True)
        if index == 3:
            self._refresh_logs_table(
                self.logs_view.level_combo.currentText(),
                self.logs_view.search_input.text().strip(),
            )

    def _load_initial_data(self) -> None:
        self._refresh_task_history()
        self._refresh_project_history()
        self._refresh_logs_table("ALL", "")
        self._update_task_controls()

    def _refresh_project_history(self) -> None:
        projects = self._container.project_orchestrator.list_projects(limit=50)
        self.project_view.set_project_history(projects)
        if self._active_project is None and projects:
            latest = projects[0]
            self._active_project = latest
            self._active_phases = self._container.project_orchestrator.get_phases(latest.id)
            self.project_view.update_project_state(
                self._active_project,
                self._active_phases,
                is_running=False,
                is_paused=False,
            )

    def _start_new_project(self, name: str, prompt: str, workspace: str) -> None:
        if self._is_any_execution_running():
            QMessageBox.information(self, "Execution Running", "A task or project is already running.")
            return
        try:
            project = self._container.project_orchestrator.create_project(
                name=name,
                prompt=prompt,
                workspace_path=workspace,
            )
        except MyCoderError as exc:
            QMessageBox.warning(self, "Invalid Project", str(exc))
            return
        self._launch_project(project)

    def _resume_previous_project(self, selected_id: str) -> None:
        if self._is_any_execution_running():
            QMessageBox.information(self, "Execution Running", "A task or project is already running.")
            return
        target: ProjectRecord | None = None
        if selected_id:
            target = self._container.project_orchestrator.get_project(selected_id)
        if target is None:
            projects = self._container.project_orchestrator.list_projects(limit=20)
            target = next(
                (
                    p
                    for p in projects
                    if p.status in (ProjectStatus.PAUSED, ProjectStatus.FAILED, ProjectStatus.STOPPED, ProjectStatus.RUNNING, ProjectStatus.PLANNING)
                ),
                None,
            )
        if target is None:
            QMessageBox.information(self, "No Resumable Project", "No interrupted or paused project was found.")
            return
        if target.status == ProjectStatus.COMPLETED:
            QMessageBox.information(self, "Already Completed", f"Project '{target.name}' is already completed.")
            return
        self._launch_project(target)

    def _launch_project(self, project: ProjectRecord) -> None:
        self._active_project = project
        self._active_phases = self._container.project_orchestrator.get_phases(project.id)
        self.project_view.update_project_state(
            self._active_project,
            self._active_phases,
            is_running=True,
            is_paused=False,
        )
        self._project_worker = ProjectExecutionWorker(
            self._container.project_orchestrator,
            project,
            parent=self,
        )
        self._project_worker.project_updated.connect(self._on_project_updated)
        self._project_worker.phases_updated.connect(self._on_phases_updated)
        self._project_worker.activity_line.connect(self.project_view.append_activity)
        self._project_worker.project_finished.connect(self._on_project_finished)
        self._project_worker.start()

    def _on_project_updated(self, project: ProjectRecord) -> None:
        self._active_project = project
        running = self._project_worker is not None and self._project_worker.isRunning()
        paused = running and self._container.controller.is_paused
        self.project_view.update_project_state(
            project,
            self._active_phases,
            is_running=running,
            is_paused=paused,
        )

    def _on_phases_updated(self, phases: list[ProjectPhaseRecord]) -> None:
        self._active_phases = phases
        running = self._project_worker is not None and self._project_worker.isRunning()
        paused = running and self._container.controller.is_paused
        self.project_view.update_project_state(
            self._active_project,
            phases,
            is_running=running,
            is_paused=paused,
        )

    def _on_project_finished(self, project: ProjectRecord) -> None:
        self._active_project = project
        self._active_phases = self._container.project_orchestrator.get_phases(project.id)
        self.project_view.update_project_state(
            project,
            self._active_phases,
            is_running=False,
            is_paused=False,
        )
        self._refresh_project_history()

    def _pause_active_project(self) -> None:
        if self._project_worker is not None and self._project_worker.isRunning():
            self._container.project_orchestrator.pause_project(self._active_project)
            self._on_project_updated(self._active_project)

    def _resume_active_project(self) -> None:
        if self._project_worker is not None and self._project_worker.isRunning():
            self._container.project_orchestrator.resume_project(self._active_project)
            self._on_project_updated(self._active_project)

    def _cancel_active_project(self) -> None:
        if self._active_project is not None:
            self._container.project_orchestrator.cancel_project(self._active_project)
            self._on_project_updated(self._active_project)

    def _is_any_execution_running(self) -> bool:
        task_busy = self._task_worker is not None and self._task_worker.isRunning()
        proj_busy = self._project_worker is not None and self._project_worker.isRunning()
        return task_busy or proj_busy

    def _refresh_task_history(self) -> None:
        tasks = self._container.task_manager.list_recent_tasks(limit=50)
        self.dashboard_view.set_task_history(tasks)
        if self._selected_pending_task is None:
            for t in tasks:
                if t.status in (TaskStatus.PENDING, TaskStatus.QUEUED):
                    self._selected_pending_task = t
                    break

    def _refresh_logs_table(self, level: str, search: str) -> None:
        entries = self._container.task_manager.query_logs(level=level, search=search, limit=300)
        if not entries:
            entries = get_log_broadcaster().recent(200)
        self.logs_view.set_entries(entries)

    def trigger_environment_probe(self) -> None:
        if self._closing:
            return
        if self._probe_worker is not None and self._probe_worker.isRunning():
            return
        cfg = self._container.config_manager.config
        self._probe_worker = EnvironmentProbeWorker(
            model_discovery=self._container.model_discovery,
            chrome_detector=self._container.chrome_detector,
            antigravity_detector=self._container.antigravity_detector,
            db_health_fn=self._container.db_manager.health_check,
            preferred_model=cfg.selected_model,
            parent=self,
        )
        self._probe_worker.probe_finished.connect(self._on_environment_probe_finished)
        self._probe_worker.start()

    def open_chatgpt_login_browser(self) -> None:
        """Launch Google Chrome with MY CODER's isolated profile and CDP port for manual ChatGPT sign-in."""
        import subprocess
        from pathlib import Path

        cfg = self._container.config_manager.config
        exe = self._container.chrome_detector.find_chrome_executable()
        if exe is None:
            QMessageBox.warning(
                self,
                "Chrome Not Found",
                "Could not locate chrome.exe. Set the Chrome path in Settings.",
            )
            return
        profile_dir = Path(cfg.browser_profile_dir)
        profile_dir.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.Popen(
                [
                    str(exe),
                    f"--user-data-dir={profile_dir}",
                    f"--remote-debugging-port={cfg.chrome_debug_port}",
                    "--no-first-run",
                    "https://chatgpt.com/",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                close_fds=True,
            )
            self._status_bar.showMessage(
                f"Opened Chrome (CDP port {cfg.chrome_debug_port}) to chatgpt.com for sign-in"
            )
        except OSError as exc:
            QMessageBox.warning(self, "Failed Launching Chrome", str(exc))

    def _on_environment_probe_finished(self, result: EnvironmentProbeResult) -> None:
        self._last_probe = result
        cfg = self._container.config_manager.config
        active_model = cfg.selected_model or result.ollama.recommended_model
        if not cfg.selected_model and result.ollama.recommended_model:
            try:
                self._container.config_manager.update(selected_model=result.ollama.recommended_model)
                self.settings_view.load_config(self._container.config_manager.config)
            except ConfigurationError:
                pass

        self.dashboard_view.update_environment(
            ollama_running=result.ollama.is_running,
            ollama_version=result.ollama.version,
            ollama_error=result.ollama.error_message,
            selected_model=active_model,
            model_note=result.ollama.recommendation_reason,
            chrome_health=result.chrome,
            antigravity_health=result.antigravity,
        )
        self.ollama_view.apply_snapshot(result.ollama, active_model=active_model)
        self.new_task_view.set_available_models(
            [m.name for m in result.ollama.models if not m.is_embedding_only],
            recommended=result.ollama.recommended_model,
        )
        db_text = "SQLite OK" if result.db_ok else "SQLite Error"
        ollama_text = "Ollama Connected" if result.ollama.is_running else "Ollama Offline"
        self._status_bar.showMessage(f"{ollama_text}  |  Model: {active_model or 'none'}  |  {db_text}")

    def _create_task(
        self,
        title: str,
        prompt: str,
        workspace: str,
        model: str,
        retries: int,
        *,
        start_now: bool,
    ) -> None:
        try:
            task = self._container.task_manager.create_task(
                title=title,
                prompt=prompt,
                workspace_path=workspace,
                model_name=model,
                max_retries=retries,
            )
        except MyCoderError as exc:
            QMessageBox.warning(self, "Invalid Task", str(exc))
            return

        self._selected_pending_task = task
        self._refresh_task_history()

        if start_now:
            self._launch_task(task)
        else:
            self._container.task_manager.transition_task(
                task, TaskStatus.QUEUED, stage=AutomationStage.IDLE, reason="Queued by user"
            )
            self._refresh_task_history()
            self._update_task_controls()
            self.switch_page(0)

    def _on_task_selected_from_history(self, task_id: str) -> None:
        task = self._container.task_manager.get_task(task_id)
        if task is None:
            return
        if task.status in (TaskStatus.PENDING, TaskStatus.QUEUED, TaskStatus.FAILED):
            self._selected_pending_task = task
        self._update_task_controls()
        if task.result_summary:
            self.monitor_view.console.setPlainText(task.result_summary)
            self.monitor_view.highlight_stage(task.current_stage, task.status)
            self.switch_page(2)

    def start_selected_or_pending_task(self) -> None:
        if self._task_worker is not None and self._task_worker.isRunning():
            return
        candidate = self._selected_pending_task
        if candidate is None or candidate.status not in (
            TaskStatus.PENDING,
            TaskStatus.QUEUED,
            TaskStatus.FAILED,
        ):
            recent = self._container.task_manager.list_recent_tasks(limit=20)
            candidate = next(
                (t for t in recent if t.status in (TaskStatus.PENDING, TaskStatus.QUEUED, TaskStatus.FAILED)),
                None,
            )
        if candidate is None:
            self.switch_page(1)
            return
        self._launch_task(candidate)

    def _launch_task(self, task: TaskRecord) -> None:
        if self._is_any_execution_running():
            QMessageBox.information(self, "Execution Running", "A task or project is already running. Pause or stop it first.")
            return

        self._active_task = task
        self.monitor_view.start_task_session(task)
        self.switch_page(2)

        self._task_worker = TaskExecutionWorker(self._container.orchestrator, task, parent=self)
        self._task_worker.output_chunk.connect(self.monitor_view.append_output)
        self._task_worker.stage_changed.connect(self._on_task_stage_changed)
        self._task_worker.task_finished.connect(self._on_task_finished)
        self._task_worker.start()
        self._update_task_controls()

    def _on_task_stage_changed(self, stage_name: str, _msg: str) -> None:
        if self._active_task is not None:
            try:
                stage = AutomationStage(stage_name)
            except ValueError:
                stage = self._active_task.current_stage
            self.monitor_view.highlight_stage(stage, self._active_task.status)
        self._update_task_controls()

    def _on_task_finished(self, task: TaskRecord) -> None:
        self._active_task = task
        if self._selected_pending_task and self._selected_pending_task.id == task.id:
            self._selected_pending_task = None
        self.monitor_view.finish_task_session(task)
        self._refresh_task_history()
        self._update_task_controls()

    def pause_active_task(self) -> None:
        if self._task_worker is None or not self._task_worker.isRunning():
            return
        self._container.controller.pause()
        if self._active_task and self._active_task.status == TaskStatus.RUNNING:
            self._container.task_manager.transition_task(
                self._active_task,
                TaskStatus.PAUSED,
                stage=AutomationStage.PAUSED,
                reason="Paused by user",
            )
        self._update_task_controls()

    def resume_active_task(self) -> None:
        if self._task_worker is None or not self._task_worker.isRunning():
            return
        if self._active_task and self._active_task.status == TaskStatus.PAUSED:
            self._container.task_manager.transition_task(
                self._active_task,
                TaskStatus.RUNNING,
                stage=AutomationStage.PLANNING_WITH_OLLAMA,
                reason="Resumed by user",
            )
        self._container.controller.resume()
        self._update_task_controls()

    def emergency_stop_active_task(self) -> None:
        self._container.controller.emergency_stop()
        if self._stream_worker and self._stream_worker.isRunning():
            self._stream_worker.cancel()
        self._update_task_controls()

    def _update_task_controls(self) -> None:
        is_running = self._task_worker is not None and self._task_worker.isRunning()
        is_paused = is_running and self._container.controller.is_paused
        recent = self._container.task_manager.list_recent_tasks(limit=20)
        has_startable = any(
            t.status in (TaskStatus.PENDING, TaskStatus.QUEUED, TaskStatus.FAILED)
            for t in recent
        )
        display_task = self._active_task or self._selected_pending_task
        self.dashboard_view.update_active_task(
            display_task,
            is_running=is_running,
            is_paused=is_paused,
            has_startable_task=has_startable,
        )
        self.monitor_view.update_controls(is_running=is_running, is_paused=is_paused)

    def _save_settings(self, payload: dict) -> None:
        try:
            updated = self._container.config_manager.update(**payload)
            self._container.apply_updated_config()
            self.new_task_view.update_path_validator(
                self._container.config_manager.path_validator,
                updated.default_workspace,
            )
            self.project_view.update_path_validator(self._container.config_manager.path_validator)
            self.settings_view.show_feedback("Settings saved and validated.", is_error=False)
            self.trigger_environment_probe()
        except ConfigurationError as exc:
            self.settings_view.show_feedback(str(exc), is_error=True)

    def _reset_settings(self) -> None:
        cfg = self._container.config_manager.reset_defaults()
        self._container.apply_updated_config()
        self.settings_view.load_config(cfg)
        self.settings_view.show_feedback("Defaults restored.", is_error=False)
        self.trigger_environment_probe()

    def _select_active_model(self, model_name: str) -> None:
        try:
            self._container.config_manager.update(selected_model=model_name)
            self.settings_view.load_config(self._container.config_manager.config)
            self.trigger_environment_probe()
            self._status_bar.showMessage(f"Selected Ollama model: {model_name}")
        except ConfigurationError as exc:
            QMessageBox.warning(self, "Model Selection Failed", str(exc))

    def _test_ollama_model(self, model_name: str) -> None:
        if self._test_worker and self._test_worker.isRunning():
            return
        self._test_worker = OllamaTestWorker(self._container.ollama_client, model_name, parent=self)
        self._test_worker.test_finished.connect(self._on_test_finished)
        self._test_worker.start()

    def _on_test_finished(self, result: OllamaTestResult) -> None:
        self.ollama_view.show_test_result(result)

    def _stream_test_ollama(self, model_name: str, prompt: str) -> None:
        if self._stream_worker and self._stream_worker.isRunning():
            return
        self._stream_worker = OllamaStreamWorker(
            self._container.ollama_client,
            model_name,
            prompt,
            parent=self,
        )
        self._stream_worker.chunk_received.connect(self.ollama_view.append_stream_chunk)
        self._stream_worker.stream_finished.connect(self.ollama_view.finish_stream_test)
        self._stream_worker.start()

    def closeEvent(self, event) -> None:
        """Gracefully terminate timers, background workers, and database connections."""
        self._closing = True
        self._probe_timer.stop()
        self.monitor_view.stop_timer()
        get_log_broadcaster().unsubscribe(self._broadcaster_callback)

        self._container.controller.emergency_stop()
        if self._stream_worker and self._stream_worker.isRunning():
            self._stream_worker.cancel()
            self._stream_worker.wait(2000)

        for worker in (self._task_worker, self._project_worker, self._probe_worker, self._test_worker):
            if worker is not None and worker.isRunning():
                worker.wait(3000)

        if hasattr(self, "_tray"):
            self._tray.hide()

        self._container.shutdown()
        super().closeEvent(event)
