"""Settings view for safe configuration editing and validation."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from config.settings import AppConfig


class SettingsView(QWidget):
    """GUI editor for MY CODER persistent configuration."""

    save_requested = Signal(dict)
    reset_requested = Signal()

    def __init__(self, config: AppConfig, parent=None) -> None:
        super().__init__(parent)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        title = QLabel("Settings")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Configure local Ollama endpoints, timeouts, workspace safety, and tool paths. No paid API keys required."
        )
        subtitle.setObjectName("MutedText")
        root.addWidget(title)
        root.addWidget(subtitle)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        card = QFrame()
        card.setObjectName("Card")
        form_wrap = QVBoxLayout(card)
        form_wrap.setContentsMargins(18, 16, 18, 16)
        form_wrap.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)

        self.ollama_url_input = QLineEdit()
        form.addRow("Ollama Base URL:", self.ollama_url_input)

        self.connect_timeout_spin = QDoubleSpinBox()
        self.connect_timeout_spin.setRange(0.5, 30.0)
        self.connect_timeout_spin.setSingleStep(0.5)
        self.connect_timeout_spin.setSuffix(" s")
        form.addRow("Ollama Connect Timeout:", self.connect_timeout_spin)

        self.read_timeout_spin = QDoubleSpinBox()
        self.read_timeout_spin.setRange(5.0, 600.0)
        self.read_timeout_spin.setSingleStep(5.0)
        self.read_timeout_spin.setSuffix(" s")
        form.addRow("Ollama Inference Timeout:", self.read_timeout_spin)

        self.selected_model_input = QLineEdit()
        self.selected_model_input.setPlaceholderText("Leave empty for automatic hardware-aware selection")
        form.addRow("Preferred Model:", self.selected_model_input)

        self.task_timeout_spin = QSpinBox()
        self.task_timeout_spin.setRange(30, 7200)
        self.task_timeout_spin.setSuffix(" s")
        form.addRow("Task Timeout:", self.task_timeout_spin)

        self.ag_exec_timeout_spin = QSpinBox()
        self.ag_exec_timeout_spin.setRange(900, 1200)
        self.ag_exec_timeout_spin.setSingleStep(60)
        self.ag_exec_timeout_spin.setSuffix(" s")
        form.addRow("Antigravity Execution Timeout (15-20m):", self.ag_exec_timeout_spin)

        self.ag_poll_interval_spin = QDoubleSpinBox()
        self.ag_poll_interval_spin.setRange(3.0, 15.0)
        self.ag_poll_interval_spin.setSingleStep(1.0)
        self.ag_poll_interval_spin.setSuffix(" s")
        form.addRow("Antigravity Poll Interval:", self.ag_poll_interval_spin)

        self.max_retries_spin = QSpinBox()
        self.max_retries_spin.setRange(0, 10)
        form.addRow("Default Max Retries:", self.max_retries_spin)

        ws_row = QHBoxLayout()
        self.default_ws_input = QLineEdit()
        ws_browse = QPushButton("Browse...")
        ws_browse.clicked.connect(lambda: self._browse_dir(self.default_ws_input))
        ws_row.addWidget(self.default_ws_input, 1)
        ws_row.addWidget(ws_browse)
        form.addRow("Default Workspace:", ws_row)

        chrome_row = QHBoxLayout()
        self.chrome_path_input = QLineEdit()
        self.chrome_path_input.setPlaceholderText("Auto-detect chrome.exe")
        chrome_browse = QPushButton("Browse...")
        chrome_browse.clicked.connect(lambda: self._browse_file(self.chrome_path_input, "Executables (*.exe)"))
        chrome_row.addWidget(self.chrome_path_input, 1)
        chrome_row.addWidget(chrome_browse)
        form.addRow("Chrome Executable:", chrome_row)

        ag_row = QHBoxLayout()
        self.ag_path_input = QLineEdit()
        self.ag_path_input.setPlaceholderText("Auto-detect Antigravity.exe")
        ag_browse = QPushButton("Browse...")
        ag_browse.clicked.connect(lambda: self._browse_file(self.ag_path_input, "Executables (*.exe)"))
        ag_row.addWidget(self.ag_path_input, 1)
        ag_row.addWidget(ag_browse)
        form.addRow("Antigravity Executable:", ag_row)

        self.log_level_combo = QComboBox()
        self.log_level_combo.addItems(["DEBUG", "INFO", "WARNING", "ERROR"])
        form.addRow("Log Level:", self.log_level_combo)

        self.chrome_port_spin = QSpinBox()
        self.chrome_port_spin.setRange(1024, 65535)
        form.addRow("Chrome CDP Debug Port:", self.chrome_port_spin)

        self.max_iter_spin = QSpinBox()
        self.max_iter_spin.setRange(1, 5)
        form.addRow("Max Autonomous Iterations:", self.max_iter_spin)

        self.auto_start_ollama_check = QCheckBox("Auto-start local Ollama server if stopped")
        form.addRow("", self.auto_start_ollama_check)

        self.notifications_check = QCheckBox("Enable Windows Toast Notifications")
        form.addRow("", self.notifications_check)

        self.dry_run_check = QCheckBox("Diagnostic Mode (skip live Chrome / Antigravity UI automation)")
        form.addRow("", self.dry_run_check)

        form_wrap.addLayout(form)

        self.status_label = QLabel("")
        form_wrap.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        reset_btn = QPushButton("Reset Defaults")
        reset_btn.clicked.connect(self.reset_requested.emit)
        save_btn = QPushButton("Save Settings")
        save_btn.setObjectName("PrimaryButton")
        save_btn.clicked.connect(self._emit_save)
        btn_row.addStretch(1)
        btn_row.addWidget(reset_btn)
        btn_row.addWidget(save_btn)
        form_wrap.addLayout(btn_row)

        scroll.setWidget(card)
        root.addWidget(scroll, 1)

        self.load_config(config)

    def load_config(self, cfg: AppConfig) -> None:
        self.ollama_url_input.setText(cfg.ollama_base_url)
        self.connect_timeout_spin.setValue(cfg.ollama_connect_timeout_seconds)
        self.read_timeout_spin.setValue(cfg.ollama_timeout_seconds)
        self.selected_model_input.setText(cfg.selected_model)
        self.task_timeout_spin.setValue(cfg.task_timeout_seconds)
        self.ag_exec_timeout_spin.setValue(cfg.antigravity_execution_timeout_seconds)
        self.ag_poll_interval_spin.setValue(cfg.antigravity_poll_interval_seconds)
        self.max_retries_spin.setValue(cfg.max_retries)
        self.default_ws_input.setText(cfg.default_workspace)
        self.chrome_path_input.setText(cfg.chrome_executable_path)
        self.ag_path_input.setText(cfg.antigravity_executable_path)
        idx = self.log_level_combo.findText(cfg.log_level)
        if idx >= 0:
            self.log_level_combo.setCurrentIndex(idx)
        self.chrome_port_spin.setValue(cfg.chrome_debug_port)
        self.max_iter_spin.setValue(cfg.max_autonomous_iterations)
        self.auto_start_ollama_check.setChecked(cfg.auto_start_ollama)
        self.notifications_check.setChecked(cfg.notifications_enabled)
        self.dry_run_check.setChecked(cfg.dry_run_mode)

    def show_feedback(self, message: str, *, is_error: bool = False) -> None:
        color = "#f87171" if is_error else "#34d399"
        self.status_label.setText(message)
        self.status_label.setStyleSheet(f"color: {color}; font-weight: 600;")

    def _browse_dir(self, target: QLineEdit) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Directory", target.text())
        if chosen:
            target.setText(chosen)

    def _browse_file(self, target: QLineEdit, file_filter: str) -> None:
        chosen, _ = QFileDialog.getOpenFileName(self, "Select Executable", target.text(), file_filter)
        if chosen:
            target.setText(chosen)

    def _emit_save(self) -> None:
        payload = {
            "ollama_base_url": self.ollama_url_input.text().strip(),
            "ollama_connect_timeout_seconds": self.connect_timeout_spin.value(),
            "ollama_timeout_seconds": self.read_timeout_spin.value(),
            "selected_model": self.selected_model_input.text().strip(),
            "task_timeout_seconds": self.task_timeout_spin.value(),
            "antigravity_execution_timeout_seconds": self.ag_exec_timeout_spin.value(),
            "antigravity_poll_interval_seconds": self.ag_poll_interval_spin.value(),
            "max_retries": self.max_retries_spin.value(),
            "default_workspace": self.default_ws_input.text().strip(),
            "chrome_executable_path": self.chrome_path_input.text().strip(),
            "antigravity_executable_path": self.ag_path_input.text().strip(),
            "log_level": self.log_level_combo.currentText(),
            "chrome_debug_port": self.chrome_port_spin.value(),
            "max_autonomous_iterations": self.max_iter_spin.value(),
            "auto_start_ollama": self.auto_start_ollama_check.isChecked(),
            "notifications_enabled": self.notifications_check.isChecked(),
            "dry_run_mode": self.dry_run_check.isChecked(),
        }
        self.save_requested.emit(payload)
