"""New Task creation view with workspace path validation and model selection."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from security.guardrails import PathValidator


class NewTaskView(QWidget):
    """Form for creating and launching or queuing a new development task."""

    create_and_start_requested = Signal(str, str, str, str, int)
    queue_task_requested = Signal(str, str, str, str, int)

    def __init__(self, path_validator: PathValidator, default_workspace: str, parent=None) -> None:
        super().__init__(parent)
        self._path_validator = path_validator

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        title = QLabel("New Development Task")
        title.setObjectName("PageTitle")
        subtitle = QLabel(
            "Describe what MY CODER should build or automate. Tasks are persisted locally in SQLite."
        )
        subtitle.setObjectName("MutedText")
        root.addWidget(title)
        root.addWidget(subtitle)

        card = QFrame()
        card.setObjectName("Card")
        form_layout = QVBoxLayout(card)
        form_layout.setContentsMargins(18, 16, 18, 16)
        form_layout.setSpacing(12)

        form = QFormLayout()
        form.setSpacing(10)

        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText("e.g., Build REST API pagination helper in workspace")
        form.addRow("Task Title:", self.title_input)

        ws_row = QHBoxLayout()
        self.workspace_input = QLineEdit(default_workspace)
        self.workspace_input.textChanged.connect(self._validate_workspace)
        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_workspace)
        ws_row.addWidget(self.workspace_input, 1)
        ws_row.addWidget(browse_btn)
        form.addRow("Workspace Path:", ws_row)

        self.ws_status_label = QLabel("")
        self.ws_status_label.setObjectName("MutedText")
        form.addRow("", self.ws_status_label)

        self.model_combo = QComboBox()
        self.model_combo.addItem("Auto-select best local model", "")
        form.addRow("Ollama Model:", self.model_combo)

        self.retries_spin = QSpinBox()
        self.retries_spin.setRange(0, 5)
        self.retries_spin.setValue(2)
        form.addRow("Max Retries:", self.retries_spin)

        form_layout.addLayout(form)

        prompt_label = QLabel("Development Task Instructions:")
        prompt_label.setObjectName("SectionTitle")
        form_layout.addWidget(prompt_label)

        self.prompt_input = QTextEdit()
        self.prompt_input.setPlaceholderText(
            "Enter the complete development task prompt. Local Ollama will plan the steps, "
            "and Prompt 2 will drive ChatGPT (Chrome) and Antigravity IDE."
        )
        self.prompt_input.setMinimumHeight(180)
        form_layout.addWidget(self.prompt_input, 1)

        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #f87171; font-weight: 600;")
        form_layout.addWidget(self.error_label)

        btn_row = QHBoxLayout()
        self.queue_btn = QPushButton("Save as Pending")
        self.queue_btn.clicked.connect(lambda: self._submit(start_immediately=False))

        self.start_btn = QPushButton("Create & Start Task")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.clicked.connect(lambda: self._submit(start_immediately=True))

        btn_row.addStretch(1)
        btn_row.addWidget(self.queue_btn)
        btn_row.addWidget(self.start_btn)
        form_layout.addLayout(btn_row)

        root.addWidget(card, 1)
        self._validate_workspace(default_workspace)

    def update_path_validator(self, validator: PathValidator, default_workspace: str | None = None) -> None:
        self._path_validator = validator
        if default_workspace and not self.workspace_input.text().strip():
            self.workspace_input.setText(default_workspace)
        self._validate_workspace(self.workspace_input.text())

    def set_available_models(self, model_names: list[str], recommended: str = "") -> None:
        current_data = self.model_combo.currentData()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        auto_label = f"Auto-select ({recommended})" if recommended else "Auto-select best local model"
        self.model_combo.addItem(auto_label, "")
        for name in model_names:
            self.model_combo.addItem(name, name)
        if current_data:
            idx = self.model_combo.findData(current_data)
            if idx >= 0:
                self.model_combo.setCurrentIndex(idx)
        self.model_combo.blockSignals(False)

    def _browse_workspace(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Workspace Directory", self.workspace_input.text())
        if chosen:
            self.workspace_input.setText(chosen)

    def _validate_workspace(self, text: str) -> bool:
        ok, msg = self._path_validator.is_safe_workspace(text)
        if ok:
            self.ws_status_label.setText(f"Safe workspace: {msg}")
            self.ws_status_label.setStyleSheet("color: #34d399; font-size: 12px;")
        else:
            self.ws_status_label.setText(f"Blocked path: {msg}")
            self.ws_status_label.setStyleSheet("color: #f87171; font-size: 12px;")
        return ok

    def _submit(self, *, start_immediately: bool) -> None:
        title = self.title_input.text().strip()
        prompt = self.prompt_input.toPlainText().strip()
        workspace = self.workspace_input.text().strip()
        model = str(self.model_combo.currentData() or "")
        retries = self.retries_spin.value()

        if not title:
            self.error_label.setText("Please enter a task title.")
            return
        if not prompt:
            self.error_label.setText("Please enter task instructions.")
            return
        if not self._validate_workspace(workspace):
            self.error_label.setText("Please select a valid, non-protected workspace directory.")
            return

        self.error_label.setText("")
        if start_immediately:
            self.create_and_start_requested.emit(title, prompt, workspace, model, retries)
        else:
            self.queue_task_requested.emit(title, prompt, workspace, model, retries)

        self.title_input.clear()
        self.prompt_input.clear()
