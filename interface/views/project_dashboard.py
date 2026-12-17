"""Autonomous Multi-Phase Project Execution Dashboard view."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.models import PhaseStatus, ProjectPhaseRecord, ProjectRecord, ProjectStatus
from interface.styles import status_pill_style
from security.guardrails import PathValidator


class ProjectExecutionView(QWidget):
    """GUI view for starting, monitoring, pausing, resuming, and reviewing multi-phase projects."""

    start_project_requested = Signal(str, str, str)  # (name, prompt, workspace)
    pause_project_requested = Signal()
    resume_project_requested = Signal()
    emergency_stop_requested = Signal()
    cancel_project_requested = Signal()
    resume_previous_requested = Signal(str)  # project_id (or "" for latest resumable)
    refresh_history_requested = Signal()

    def __init__(self, path_validator: PathValidator, default_workspace: str, parent=None) -> None:
        super().__init__(parent)
        self._path_validator = path_validator
        self._selected_history_project_id = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(10)

        # Header
        hdr = QHBoxLayout()
        title_col = QVBoxLayout()
        title = QLabel("Autonomous Project Execution")
        title.setObjectName("PageTitle")
        sub = QLabel(
            "Enter one complete project prompt. ChatGPT plans all phases, Antigravity executes each phase, "
            "and ChatGPT verifies completion automatically."
        )
        sub.setObjectName("MutedText")
        title_col.addWidget(title)
        title_col.addWidget(sub)

        self.status_badge = QLabel("IDLE")
        self.status_badge.setStyleSheet(status_pill_style("#94a3b8"))
        hdr.addLayout(title_col, 1)
        hdr.addWidget(self.status_badge)
        root.addLayout(hdr)

        # Project Launch & Control Card
        input_card = QFrame()
        input_card.setObjectName("Card")
        input_layout = QVBoxLayout(input_card)
        input_layout.setContentsMargins(14, 12, 14, 12)
        input_layout.setSpacing(8)

        top_fields = QHBoxLayout()
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Project Name (e.g., Task Tracker CLI)")
        self.workspace_input = QLineEdit(default_workspace)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_workspace)

        top_fields.addWidget(QLabel("Project:"))
        top_fields.addWidget(self.name_input, 1)
        top_fields.addWidget(QLabel("Workspace:"))
        top_fields.addWidget(self.workspace_input, 2)
        top_fields.addWidget(browse_btn)
        input_layout.addLayout(top_fields)

        self.prompt_input = QTextEdit()
        self.prompt_input.setPlaceholderText(
            "Enter one complete multi-phase project description. MY CODER will automatically coordinate "
            "ChatGPT planning, phase-by-phase Antigravity execution, and final verification..."
        )
        self.prompt_input.setMaximumHeight(88)
        input_layout.addWidget(self.prompt_input)

        ctrl_row = QHBoxLayout()
        self.start_btn = QPushButton("Start Project")
        self.start_btn.setObjectName("SuccessButton")
        self.start_btn.clicked.connect(self._on_start_clicked)

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setObjectName("WarningButton")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.pause_project_requested.emit)

        self.resume_btn = QPushButton("Resume")
        self.resume_btn.setObjectName("PrimaryButton")
        self.resume_btn.setEnabled(False)
        self.resume_btn.clicked.connect(self.resume_project_requested.emit)

        self.resume_prev_btn = QPushButton("Resume Previous Project")
        self.resume_prev_btn.clicked.connect(
            lambda: self.resume_previous_requested.emit(self._selected_history_project_id)
        )

        self.cancel_btn = QPushButton("Cancel Project")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_project_requested.emit)

        self.history_btn = QPushButton("View Project History")
        self.history_btn.clicked.connect(self._open_history_tab)

        self.stop_btn = QPushButton("EMERGENCY STOP")
        self.stop_btn.setObjectName("EmergencyButton")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.emergency_stop_requested.emit)

        for b in (
            self.start_btn,
            self.pause_btn,
            self.resume_btn,
            self.resume_prev_btn,
            self.cancel_btn,
            self.history_btn,
        ):
            ctrl_row.addWidget(b)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(self.stop_btn)
        input_layout.addLayout(ctrl_row)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #f87171; font-weight: 600;")
        self.error_label.setVisible(False)
        input_layout.addWidget(self.error_label)
        root.addWidget(input_card)

        # Telemetry Grid + Progress Bar
        telemetry_card = QFrame()
        telemetry_card.setObjectName("Card")
        tel_layout = QVBoxLayout(telemetry_card)
        tel_layout.setContentsMargins(14, 10, 14, 10)
        tel_layout.setSpacing(6)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(4)

        self.val_project_name = QLabel("—")
        self.val_phases = QLabel("0 / 0 (Done: 0, Failed: 0)")
        self.val_iteration = QLabel("0")
        self.val_current_app = QLabel("Idle")
        self.val_chatgpt_op = QLabel("Idle")
        self.val_ag_op = QLabel("Idle")
        self.val_ag_start = QLabel("—")
        self.val_ag_elapsed = QLabel("0s")
        self.val_ag_working = QLabel("No")
        self.val_ag_timeout = QLabel("1200s (20m)")
        self.val_ag_status = QLabel("Idle")
        self.val_ag_status.setWordWrap(True)
        self.val_original_req = QLabel("—")
        self.val_original_req.setWordWrap(True)
        self.val_original_req.setObjectName("MutedText")

        for lbl in (self.val_project_name, self.val_phases, self.val_iteration, self.val_current_app, self.val_ag_elapsed, self.val_ag_timeout):
            lbl.setStyleSheet("font-weight: 600; color: #f8fafc;")

        grid.addWidget(self._muted("Project:"), 0, 0)
        grid.addWidget(self.val_project_name, 0, 1)
        grid.addWidget(self._muted("Phases:"), 0, 2)
        grid.addWidget(self.val_phases, 0, 3)
        grid.addWidget(self._muted("Iteration:"), 0, 4)
        grid.addWidget(self.val_iteration, 0, 5)

        grid.addWidget(self._muted("Active App:"), 1, 0)
        grid.addWidget(self.val_current_app, 1, 1)
        grid.addWidget(self._muted("ChatGPT Op:"), 1, 2)
        grid.addWidget(self.val_chatgpt_op, 1, 3)
        grid.addWidget(self._muted("Antigravity Op:"), 1, 4)
        grid.addWidget(self.val_ag_op, 1, 5)

        grid.addWidget(self._muted("AG Start Time:"), 2, 0)
        grid.addWidget(self.val_ag_start, 2, 1)
        grid.addWidget(self._muted("AG Elapsed / Working:"), 2, 2)
        ag_ew_row = QHBoxLayout()
        ag_ew_row.setContentsMargins(0, 0, 0, 0)
        ag_ew_row.addWidget(self.val_ag_elapsed)
        ag_ew_row.addWidget(QLabel("/ Active:"))
        ag_ew_row.addWidget(self.val_ag_working)
        ag_ew_row.addStretch(1)
        ag_ew_wrap = QWidget()
        ag_ew_wrap.setLayout(ag_ew_row)
        grid.addWidget(ag_ew_wrap, 2, 3)
        grid.addWidget(self._muted("AG Timeout:"), 2, 4)
        grid.addWidget(self.val_ag_timeout, 2, 5)

        grid.addWidget(self._muted("AG Exec Status:"), 3, 0)
        grid.addWidget(self.val_ag_status, 3, 1, 1, 5)

        grid.addWidget(self._muted("Request:"), 4, 0)
        grid.addWidget(self.val_original_req, 4, 1, 1, 5)
        tel_layout.addLayout(grid)

        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_label = QLabel("0%")
        prog_row.addWidget(self._muted("Overall Progress:"))
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.progress_label)
        tel_layout.addLayout(prog_row)
        root.addWidget(telemetry_card)

        # Lower Split: Phase Timeline (Left) + Live Feeds / Results / History Tabs (Right)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        timeline_card = QFrame()
        timeline_card.setObjectName("Card")
        tl_layout = QVBoxLayout(timeline_card)
        tl_layout.setContentsMargins(10, 10, 10, 10)
        tl_hdr = QLabel("Phase Timeline")
        tl_hdr.setObjectName("SectionTitle")
        tl_layout.addWidget(tl_hdr)

        self.timeline_table = QTableWidget(0, 4)
        self.timeline_table.setHorizontalHeaderLabels(["Phase", "Title", "Status", "Retries"])
        self.timeline_table.setAlternatingRowColors(True)
        self.timeline_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.timeline_table.verticalHeader().setVisible(False)
        th = self.timeline_table.horizontalHeader()
        th.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        th.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        th.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        tl_layout.addWidget(self.timeline_table, 1)
        splitter.addWidget(timeline_card)

        self.detail_tabs = QTabWidget()
        self.activity_console = self._make_readonly_console()
        self.ag_result_console = self._make_readonly_console()
        self.chatgpt_review_console = self._make_readonly_console()
        self.final_summary_console = self._make_readonly_console()

        history_tab = QWidget()
        hist_layout = QVBoxLayout(history_tab)
        self.history_table = QTableWidget(0, 5)
        self.history_table.setHorizontalHeaderLabels(["Project Name", "Status", "Phases", "Workspace", "Updated"])
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history_table.verticalHeader().setVisible(False)
        hh = self.history_table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.itemSelectionChanged.connect(self._on_history_selection)
        hist_layout.addWidget(self.history_table)

        self.detail_tabs.addTab(self.activity_console, "Live Activity Feed")
        self.detail_tabs.addTab(self.ag_result_console, "Latest Antigravity Result")
        self.detail_tabs.addTab(self.chatgpt_review_console, "Latest ChatGPT Review")
        self.detail_tabs.addTab(self.final_summary_console, "Final Summary")
        self.detail_tabs.addTab(history_tab, "Project History")
        splitter.addWidget(self.detail_tabs)
        splitter.setSizes([380, 620])

        root.addWidget(splitter, 1)

    @staticmethod
    def _muted(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("MutedText")
        return lbl

    @staticmethod
    def _make_readonly_console() -> QPlainTextEdit:
        box = QPlainTextEdit()
        box.setReadOnly(True)
        box.setStyleSheet(
            "font-family: 'Cascadia Code', 'Consolas', monospace; font-size: 12px; background-color: #090d12;"
        )
        return box

    def update_path_validator(self, validator: PathValidator) -> None:
        self._path_validator = validator

    def _browse_workspace(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Project Workspace", self.workspace_input.text())
        if chosen:
            self.workspace_input.setText(chosen)

    def _open_history_tab(self) -> None:
        self.refresh_history_requested.emit()
        self.detail_tabs.setCurrentIndex(4)

    def _on_history_selection(self) -> None:
        rows = self.history_table.selectionModel().selectedRows()
        if not rows:
            self._selected_history_project_id = ""
            return
        item = self.history_table.item(rows[0].row(), 0)
        self._selected_history_project_id = str(item.data(Qt.ItemDataRole.UserRole) or "") if item else ""

    def _on_start_clicked(self) -> None:
        name = self.name_input.text().strip()
        ws = self.workspace_input.text().strip()
        prompt = self.prompt_input.toPlainText().strip()
        if not name:
            self._show_error("Please enter a project name.")
            return
        if not prompt:
            self._show_error("Please enter the project prompt.")
            return
        ok, msg = self._path_validator.is_safe_workspace(ws)
        if not ok:
            self._show_error(f"Invalid workspace: {msg}")
            return
        self.error_label.setVisible(False)
        self.activity_console.clear()
        self.start_project_requested.emit(name, prompt, ws)

    def _show_error(self, msg: str) -> None:
        self.error_label.setText(msg)
        self.error_label.setVisible(True)

    def append_activity(self, line: str) -> None:
        self.activity_console.appendPlainText(line)

    def update_project_state(
        self,
        project: ProjectRecord | None,
        phases: list[ProjectPhaseRecord] | None = None,
        *,
        is_running: bool = False,
        is_paused: bool = False,
    ) -> None:
        if project is None:
            self.status_badge.setText("IDLE")
            self.status_badge.setStyleSheet(status_pill_style("#94a3b8"))
            self.start_btn.setEnabled(True)
            self.pause_btn.setEnabled(False)
            self.resume_btn.setEnabled(False)
            self.cancel_btn.setEnabled(False)
            self.stop_btn.setEnabled(False)
            return

        color_map = {
            ProjectStatus.COMPLETED: "#10b981",
            ProjectStatus.RUNNING: "#38bdf8",
            ProjectStatus.PLANNING: "#38bdf8",
            ProjectStatus.PAUSED: "#f59e0b",
            ProjectStatus.FAILED: "#ef4444",
            ProjectStatus.STOPPED: "#ef4444",
            ProjectStatus.CANCELLED: "#94a3b8",
        }
        self.status_badge.setText(project.status.value.upper())
        self.status_badge.setStyleSheet(status_pill_style(color_map.get(project.status, "#94a3b8")))

        self.val_project_name.setText(project.name)
        self.val_original_req.setText(project.original_prompt[:240] + ("..." if len(project.original_prompt) > 240 else ""))
        self.val_iteration.setText(str(project.current_iteration))
        self.val_current_app.setText(project.current_app)
        self.val_chatgpt_op.setText(project.current_chatgpt_op)
        self.val_ag_op.setText(project.current_antigravity_op)
        self.val_ag_start.setText(project.antigravity_started_at or "—")
        el_sec = int(project.antigravity_elapsed_seconds)
        self.val_ag_elapsed.setText(f"{el_sec}s ({el_sec // 60}m {el_sec % 60:02d}s)")
        self.val_ag_working.setText("Yes" if project.antigravity_is_working else "No")
        self.val_ag_working.setStyleSheet(
            "font-weight: 700; color: #38bdf8;" if project.antigravity_is_working else "font-weight: 600; color: #94a3b8;"
        )
        t_sec = project.antigravity_timeout_seconds or 1200
        self.val_ag_timeout.setText(f"{t_sec}s ({t_sec // 60}m)")
        self.val_ag_status.setText(project.antigravity_status_text or "Idle")

        if project.latest_antigravity_result:
            self.ag_result_console.setPlainText(project.latest_antigravity_result)
        if project.latest_chatgpt_review:
            self.chatgpt_review_console.setPlainText(project.latest_chatgpt_review)
        if project.final_summary:
            self.final_summary_console.setPlainText(project.final_summary)
        elif project.error_message:
            self.final_summary_console.setPlainText(f"ERROR: {project.error_message}")

        completed_cnt = 0
        failed_cnt = 0
        if phases is not None:
            completed_cnt = sum(1 for p in phases if p.status == PhaseStatus.COMPLETED)
            failed_cnt = sum(1 for p in phases if p.status == PhaseStatus.FAILED)
            self.set_phase_timeline(phases)

        total = max(project.total_phases, len(phases or []))
        self.val_phases.setText(
            f"{project.current_phase} / {total} (Done: {completed_cnt}, Failed: {failed_cnt})"
        )
        pct = int((completed_cnt / total) * 100) if total > 0 else 0
        if project.status == ProjectStatus.COMPLETED:
            pct = 100
        self.progress_bar.setValue(pct)
        self.progress_label.setText(f"{pct}%")

        self.start_btn.setEnabled(not is_running)
        self.pause_btn.setEnabled(is_running and not is_paused)
        self.resume_btn.setEnabled(is_running and is_paused)
        self.cancel_btn.setEnabled(is_running)
        self.stop_btn.setEnabled(is_running)

    def set_phase_timeline(self, phases: list[ProjectPhaseRecord]) -> None:
        self.timeline_table.setRowCount(len(phases))
        for row, p in enumerate(phases):
            phase_lbl = QTableWidgetItem(f"PHASE {p.phase_number}")
            title_item = QTableWidgetItem(p.title)
            status_item = QTableWidgetItem(p.status.value.title())
            if p.status == PhaseStatus.COMPLETED:
                status_item.setForeground(Qt.GlobalColor.green)
            elif p.status == PhaseStatus.RUNNING:
                status_item.setForeground(Qt.GlobalColor.cyan)
            elif p.status in (PhaseStatus.FAILED, PhaseStatus.STOPPED):
                status_item.setForeground(Qt.GlobalColor.red)

            self.timeline_table.setItem(row, 0, phase_lbl)
            self.timeline_table.setItem(row, 1, title_item)
            self.timeline_table.setItem(row, 2, status_item)
            self.timeline_table.setItem(row, 3, QTableWidgetItem(f"{p.retry_count}/{p.max_retries}"))

    def set_project_history(self, projects: list[ProjectRecord]) -> None:
        self.history_table.setRowCount(len(projects))
        for row, proj in enumerate(projects):
            name_item = QTableWidgetItem(proj.name)
            name_item.setData(Qt.ItemDataRole.UserRole, proj.id)
            self.history_table.setItem(row, 0, name_item)
            self.history_table.setItem(row, 1, QTableWidgetItem(proj.status.value.upper()))
            self.history_table.setItem(row, 2, QTableWidgetItem(f"{proj.current_phase}/{proj.total_phases}"))
            self.history_table.setItem(row, 3, QTableWidgetItem(proj.workspace_path))
            self.history_table.setItem(row, 4, QTableWidgetItem(proj.updated_at))
