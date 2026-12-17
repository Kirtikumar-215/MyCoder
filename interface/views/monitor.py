"""Automation Monitor view showing live stage progress, controls, and streamed output."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.models import AutomationStage, TaskRecord, TaskStatus
from interface.styles import status_pill_style


PIPELINE_STAGES: list[tuple[AutomationStage, str]] = [
    (AutomationStage.INITIALIZING, "1. Init"),
    (AutomationStage.VALIDATING_ENVIRONMENT, "2. Env Check"),
    (AutomationStage.PLANNING_WITH_OLLAMA, "3. Ollama Plan"),
    (AutomationStage.BROWSER_AUTOMATION, "4. Chrome Hook"),
    (AutomationStage.IDE_AUTOMATION, "5. IDE Hook"),
    (AutomationStage.VERIFYING_OUTPUT, "6. Verify"),
    (AutomationStage.COMPLETED, "7. Done"),
]


class AutomationMonitorView(QWidget):
    """Live monitor for the currently running or most recent task."""

    pause_requested = Signal()
    resume_requested = Signal()
    emergency_stop_requested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._elapsed_seconds = 0
        self._is_running = False

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title = QLabel("Automation Monitor")
        title.setObjectName("PageTitle")
        self.task_meta_label = QLabel("Waiting for task execution...")
        self.task_meta_label.setObjectName("MutedText")
        title_col.addWidget(title)
        title_col.addWidget(self.task_meta_label)

        self.elapsed_label = QLabel("Elapsed: 00:00")
        self.elapsed_label.setStyleSheet("font-weight: 600; color: #94a3b8;")

        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setObjectName("WarningButton")
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.pause_requested.emit)

        self.resume_btn = QPushButton("Resume")
        self.resume_btn.setObjectName("PrimaryButton")
        self.resume_btn.setEnabled(False)
        self.resume_btn.clicked.connect(self.resume_requested.emit)

        self.stop_btn = QPushButton("EMERGENCY STOP")
        self.stop_btn.setObjectName("EmergencyButton")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.emergency_stop_requested.emit)

        header.addLayout(title_col)
        header.addStretch(1)
        header.addWidget(self.elapsed_label)
        header.addWidget(self.pause_btn)
        header.addWidget(self.resume_btn)
        header.addWidget(self.stop_btn)
        root.addLayout(header)

        # Pipeline stage chips
        stages_card = QFrame()
        stages_card.setObjectName("Card")
        stages_layout = QHBoxLayout(stages_card)
        stages_layout.setContentsMargins(14, 12, 14, 12)
        stages_layout.setSpacing(8)
        self._stage_badges: dict[AutomationStage, QLabel] = {}
        for stage, label_text in PIPELINE_STAGES:
            lbl = QLabel(label_text)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet(status_pill_style("#64748b"))
            stages_layout.addWidget(lbl, 1)
            self._stage_badges[stage] = lbl
        root.addWidget(stages_card)

        # Live streaming output console
        console_hdr = QHBoxLayout()
        lbl = QLabel("Live Execution & AI Reasoning Stream")
        lbl.setObjectName("SectionTitle")
        clear_btn = QPushButton("Clear Output")
        clear_btn.clicked.connect(self._clear_console)
        console_hdr.addWidget(lbl)
        console_hdr.addStretch(1)
        console_hdr.addWidget(clear_btn)
        root.addLayout(console_hdr)

        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setStyleSheet(
            "font-family: 'Cascadia Code', 'Consolas', monospace; font-size: 12px; background-color: #090d12;"
        )
        root.addWidget(self.console, 1)

        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._tick_elapsed)

    def _clear_console(self) -> None:
        self.console.clear()

    def _tick_elapsed(self) -> None:
        if self._is_running:
            self._elapsed_seconds += 1
            mins, secs = divmod(self._elapsed_seconds, 60)
            self.elapsed_label.setText(f"Elapsed: {mins:02d}:{secs:02d}")

    def start_task_session(self, task: TaskRecord) -> None:
        self._elapsed_seconds = 0
        self._is_running = True
        self.elapsed_label.setText("Elapsed: 00:00")
        self.console.clear()
        self.task_meta_label.setText(
            f"Task: {task.title}  |  Model: {task.model_name or 'auto'}  |  Workspace: {task.workspace_path}"
        )
        self._timer.start()
        self.update_controls(is_running=True, is_paused=False)
        self.highlight_stage(AutomationStage.INITIALIZING, TaskStatus.RUNNING)

    def append_output(self, text: str) -> None:
        cursor = self.console.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(text)
        self.console.setTextCursor(cursor)
        self.console.ensureCursorVisible()

    def highlight_stage(self, current_stage: AutomationStage, status: TaskStatus) -> None:
        order = [s for s, _ in PIPELINE_STAGES]
        current_idx = order.index(current_stage) if current_stage in order else -1

        for idx, (stage, _) in enumerate(PIPELINE_STAGES):
            badge = self._stage_badges[stage]
            if status == TaskStatus.COMPLETED and stage == AutomationStage.COMPLETED:
                badge.setStyleSheet(status_pill_style("#10b981"))
            elif status in (TaskStatus.FAILED, TaskStatus.STOPPED) and idx == current_idx:
                badge.setStyleSheet(status_pill_style("#ef4444"))
            elif idx < current_idx:
                badge.setStyleSheet(status_pill_style("#10b981"))
            elif idx == current_idx:
                badge.setStyleSheet(status_pill_style("#38bdf8"))
            else:
                badge.setStyleSheet(status_pill_style("#64748b"))

    def finish_task_session(self, task: TaskRecord) -> None:
        self._is_running = False
        self._timer.stop()
        self.update_controls(is_running=False, is_paused=False)
        self.task_meta_label.setText(
            f"Task: {task.title}  |  Final Status: {task.status.value.upper()}  |  Retries: {task.retry_count}"
        )
        self.highlight_stage(task.current_stage, task.status)

    def update_controls(self, *, is_running: bool, is_paused: bool) -> None:
        self.pause_btn.setEnabled(is_running and not is_paused)
        self.resume_btn.setEnabled(is_running and is_paused)
        self.stop_btn.setEnabled(is_running)

    def stop_timer(self) -> None:
        self._is_running = False
        self._timer.stop()
