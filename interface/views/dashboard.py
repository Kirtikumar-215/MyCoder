"""Dashboard view displaying branding, live system health, task controls, and history."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.models import ComponentHealth, HealthState, TaskRecord, TaskStatus
from interface.styles import status_pill_style


class StatusCard(QFrame):
    """Compact status card showing title, status badge, and detail text."""

    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)

        header = QHBoxLayout()
        self.title_label = QLabel(title)
        self.title_label.setObjectName("MutedText")
        self.badge = QLabel("CHECKING")
        self.badge.setStyleSheet(status_pill_style("#94a3b8"))
        header.addWidget(self.title_label)
        header.addStretch(1)
        header.addWidget(self.badge)

        self.value_label = QLabel("—")
        self.value_label.setStyleSheet("font-size: 14px; font-weight: 600; color: #f8fafc;")
        self.value_label.setWordWrap(True)

        self.detail_label = QLabel("")
        self.detail_label.setObjectName("MutedText")
        self.detail_label.setWordWrap(True)

        layout.addLayout(header)
        layout.addWidget(self.value_label)
        layout.addWidget(self.detail_label)

    def set_status(self, badge_text: str, color_hex: str, value: str, detail: str = "") -> None:
        self.badge.setText(badge_text)
        self.badge.setStyleSheet(status_pill_style(color_hex))
        self.value_label.setText(value)
        self.detail_label.setText(detail)


class DashboardView(QWidget):
    """Main MY CODER dashboard."""

    start_task_requested = Signal()
    pause_requested = Signal()
    resume_requested = Signal()
    emergency_stop_requested = Signal()
    new_task_page_requested = Signal()
    refresh_requested = Signal()
    open_chatgpt_requested = Signal()
    task_selected = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(16)

        # Branding Banner
        banner = QFrame()
        banner.setObjectName("Card")
        banner_layout = QHBoxLayout(banner)
        banner_layout.setContentsMargins(18, 14, 18, 14)

        brand_col = QVBoxLayout()
        brand_title = QLabel("MY CODER  —  Autonomous Local AI Agent")
        brand_title.setObjectName("PageTitle")
        brand_sub = QLabel(
            "Local orchestration across Ollama, Google Chrome (ChatGPT), and Antigravity IDE · Zero paid APIs"
        )
        brand_sub.setObjectName("MutedText")
        brand_col.addWidget(brand_title)
        brand_col.addWidget(brand_sub)

        self.chatgpt_btn = QPushButton("Open ChatGPT (Chrome)")
        self.chatgpt_btn.clicked.connect(self.open_chatgpt_requested.emit)
        self.refresh_btn = QPushButton("Refresh Status")
        self.refresh_btn.clicked.connect(self.refresh_requested.emit)
        self.new_task_btn = QPushButton("+ New Task")
        self.new_task_btn.setObjectName("PrimaryButton")
        self.new_task_btn.clicked.connect(self.new_task_page_requested.emit)

        banner_layout.addLayout(brand_col)
        banner_layout.addStretch(1)
        banner_layout.addWidget(self.chatgpt_btn)
        banner_layout.addWidget(self.refresh_btn)
        banner_layout.addWidget(self.new_task_btn)
        root.addWidget(banner)

        # Environment Status Cards (2x2)
        grid = QGridLayout()
        grid.setSpacing(12)
        self.ollama_card = StatusCard("OLLAMA ENGINE")
        self.model_card = StatusCard("SELECTED MODEL")
        self.chrome_card = StatusCard("GOOGLE CHROME")
        self.antigravity_card = StatusCard("ANTIGRAVITY IDE")
        grid.addWidget(self.ollama_card, 0, 0)
        grid.addWidget(self.model_card, 0, 1)
        grid.addWidget(self.chrome_card, 1, 0)
        grid.addWidget(self.antigravity_card, 1, 1)
        root.addLayout(grid)

        # Active Task & Automation Control Card
        control_card = QFrame()
        control_card.setObjectName("Card")
        control_layout = QVBoxLayout(control_card)
        control_layout.setContentsMargins(16, 14, 16, 14)
        control_layout.setSpacing(10)

        info_row = QHBoxLayout()
        task_col = QVBoxLayout()
        task_hdr = QLabel("CURRENT TASK")
        task_hdr.setObjectName("MutedText")
        self.current_task_label = QLabel("No active task")
        self.current_task_label.setStyleSheet("font-size: 15px; font-weight: 600;")
        task_col.addWidget(task_hdr)
        task_col.addWidget(self.current_task_label)

        stage_col = QVBoxLayout()
        stage_hdr = QLabel("CURRENT AUTOMATION STAGE")
        stage_hdr.setObjectName("MutedText")
        self.current_stage_label = QLabel("IDLE")
        self.current_stage_label.setStyleSheet("font-size: 14px; font-weight: 600; color: #38bdf8;")
        stage_col.addWidget(stage_hdr)
        stage_col.addWidget(self.current_stage_label)

        info_row.addLayout(task_col, 2)
        info_row.addLayout(stage_col, 1)
        control_layout.addLayout(info_row)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.start_btn = QPushButton("Start Task")
        self.start_btn.setObjectName("SuccessButton")
        self.start_btn.clicked.connect(self.start_task_requested.emit)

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

        btn_row.addWidget(self.start_btn)
        btn_row.addWidget(self.pause_btn)
        btn_row.addWidget(self.resume_btn)
        btn_row.addStretch(1)
        btn_row.addWidget(self.stop_btn)
        control_layout.addLayout(btn_row)
        root.addWidget(control_card)

        # Recent Task History Table
        history_hdr = QLabel("Recent Task History")
        history_hdr.setObjectName("SectionTitle")
        root.addWidget(history_hdr)

        self.history_table = QTableWidget(0, 6)
        self.history_table.setHorizontalHeaderLabels(
            ["Title", "Status", "Stage", "Model", "Workspace", "Updated (UTC)"]
        )
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.history_table.verticalHeader().setVisible(False)
        header = self.history_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.cellDoubleClicked.connect(self._on_row_double_clicked)
        root.addWidget(self.history_table, 1)

    def _on_row_double_clicked(self, row: int, _col: int) -> None:
        item = self.history_table.item(row, 0)
        if item:
            task_id = item.data(Qt.ItemDataRole.UserRole)
            if task_id:
                self.task_selected.emit(str(task_id))

    def update_environment(
        self,
        *,
        ollama_running: bool,
        ollama_version: str,
        ollama_error: str,
        selected_model: str,
        model_note: str,
        chrome_health: ComponentHealth,
        antigravity_health: ComponentHealth,
    ) -> None:
        if ollama_running:
            self.ollama_card.set_status(
                "CONNECTED",
                "#10b981",
                f"Running (v{ollama_version or 'local'})",
                "Local HTTP inference engine ready",
            )
        else:
            self.ollama_card.set_status(
                "OFFLINE",
                "#ef4444",
                "Not Running",
                ollama_error or "Start Ollama to enable local AI planning",
            )

        if selected_model:
            self.model_card.set_status("ACTIVE", "#38bdf8", selected_model, model_note)
        else:
            self.model_card.set_status(
                "NONE",
                "#f59e0b",
                "No model selected",
                model_note or "Pull a quantized 7B/8B model (e.g. qwen2.5-coder:7b)",
            )

        self._apply_component_card(self.chrome_card, chrome_health)
        self._apply_component_card(self.antigravity_card, antigravity_health)

    @staticmethod
    def _apply_component_card(card: StatusCard, health: ComponentHealth) -> None:
        color_map = {
            HealthState.RUNNING: "#10b981",
            HealthState.CONNECTED: "#10b981",
            HealthState.READY: "#38bdf8",
            HealthState.DISCONNECTED: "#f59e0b",
            HealthState.UNAVAILABLE: "#f59e0b",
            HealthState.ERROR: "#ef4444",
        }
        badge_text = health.state.value.upper()
        color = color_map.get(health.state, "#94a3b8")
        value = health.executable_path or health.state.value.title()
        card.set_status(badge_text, color, value, health.detail)

    def update_active_task(
        self,
        task: TaskRecord | None,
        *,
        is_running: bool,
        is_paused: bool,
        has_startable_task: bool,
    ) -> None:
        if task is None:
            self.current_task_label.setText("No active task")
            self.current_stage_label.setText("IDLE")
        else:
            self.current_task_label.setText(f"{task.title} ({task.status.value.upper()})")
            self.current_stage_label.setText(task.current_stage.value.replace("_", " ").upper())

        self.start_btn.setEnabled(not is_running and has_startable_task)
        self.pause_btn.setEnabled(is_running and not is_paused)
        self.resume_btn.setEnabled(is_running and is_paused)
        self.stop_btn.setEnabled(is_running)

    def set_task_history(self, tasks: list[TaskRecord]) -> None:
        self.history_table.setRowCount(len(tasks))
        for row, task in enumerate(tasks):
            title_item = QTableWidgetItem(task.title)
            title_item.setData(Qt.ItemDataRole.UserRole, task.id)

            status_item = QTableWidgetItem(task.status.value.upper())
            if task.status == TaskStatus.COMPLETED:
                status_item.setForeground(Qt.GlobalColor.green)
            elif task.status in (TaskStatus.FAILED, TaskStatus.STOPPED):
                status_item.setForeground(Qt.GlobalColor.red)
            elif task.status == TaskStatus.RUNNING:
                status_item.setForeground(Qt.GlobalColor.cyan)

            self.history_table.setItem(row, 0, title_item)
            self.history_table.setItem(row, 1, status_item)
            self.history_table.setItem(row, 2, QTableWidgetItem(task.current_stage.value))
            self.history_table.setItem(row, 3, QTableWidgetItem(task.model_name or "auto"))
            self.history_table.setItem(row, 4, QTableWidgetItem(task.workspace_path))
            self.history_table.setItem(row, 5, QTableWidgetItem(task.updated_at))
