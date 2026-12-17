"""Ollama Status view for local model discovery, suitability inspection, and live testing."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ai.models import OllamaStatusSnapshot, OllamaTestResult
from interface.styles import status_pill_style


class OllamaStatusView(QWidget):
    """Displays Ollama daemon status, local model inventory, selection, and test console."""

    refresh_requested = Signal()
    select_model_requested = Signal(str)
    test_model_requested = Signal(str)
    stream_test_requested = Signal(str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._selected_row_model = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(14)

        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title = QLabel("Ollama Local AI Status")
        title.setObjectName("PageTitle")
        hw_label = QLabel("Hardware Target Profile: 16 GB RAM · NVIDIA RTX 3050 6 GB VRAM")
        hw_label.setObjectName("MutedText")
        title_col.addWidget(title)
        title_col.addWidget(hw_label)

        self.status_badge = QLabel("CHECKING")
        self.status_badge.setStyleSheet(status_pill_style("#94a3b8"))
        self.refresh_btn = QPushButton("Refresh Models")
        self.refresh_btn.setObjectName("PrimaryButton")
        self.refresh_btn.clicked.connect(self.refresh_requested.emit)

        header.addLayout(title_col)
        header.addStretch(1)
        header.addWidget(self.status_badge)
        header.addWidget(self.refresh_btn)
        root.addLayout(header)

        # Recommendation Banner
        rec_card = QFrame()
        rec_card.setObjectName("Card")
        rec_layout = QVBoxLayout(rec_card)
        rec_layout.setContentsMargins(14, 12, 14, 12)
        self.server_detail_label = QLabel("Checking local Ollama server...")
        self.server_detail_label.setStyleSheet("font-weight: 600;")
        self.recommendation_label = QLabel("")
        self.recommendation_label.setObjectName("MutedText")
        self.recommendation_label.setWordWrap(True)
        rec_layout.addWidget(self.server_detail_label)
        rec_layout.addWidget(self.recommendation_label)
        root.addWidget(rec_card)

        # Installed Models Table
        self.models_table = QTableWidget(0, 7)
        self.models_table.setHorizontalHeaderLabels(
            ["Model", "Size (GB)", "Params", "Quant", "VRAM Fit", "Score", "Assessment"]
        )
        self.models_table.setAlternatingRowColors(True)
        self.models_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.models_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.models_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.models_table.verticalHeader().setVisible(False)
        hdr = self.models_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.models_table.itemSelectionChanged.connect(self._on_selection_changed)
        root.addWidget(self.models_table, 1)

        # Model Actions & Connectivity Test
        actions_row = QHBoxLayout()
        self.use_model_btn = QPushButton("Set Selected Model Active")
        self.use_model_btn.setObjectName("SuccessButton")
        self.use_model_btn.setEnabled(False)
        self.use_model_btn.clicked.connect(self._emit_select)

        self.test_conn_btn = QPushButton("Test Model Connectivity")
        self.test_conn_btn.setObjectName("PrimaryButton")
        self.test_conn_btn.setEnabled(False)
        self.test_conn_btn.clicked.connect(self._emit_test)

        self.test_status_label = QLabel("")
        self.test_status_label.setObjectName("MutedText")
        actions_row.addWidget(self.use_model_btn)
        actions_row.addWidget(self.test_conn_btn)
        actions_row.addWidget(self.test_status_label, 1)
        root.addLayout(actions_row)

        # Streaming Prompt Test
        stream_card = QFrame()
        stream_card.setObjectName("Card")
        stream_layout = QVBoxLayout(stream_card)
        stream_layout.setContentsMargins(14, 12, 14, 12)
        stream_layout.setSpacing(8)

        prompt_row = QHBoxLayout()
        self.prompt_input = QLineEdit("Write a 3-bullet Python checklist for safe file writing.")
        self.stream_btn = QPushButton("Stream Test")
        self.stream_btn.setEnabled(False)
        self.stream_btn.clicked.connect(self._emit_stream)
        prompt_row.addWidget(QLabel("Quick Stream Test:"))
        prompt_row.addWidget(self.prompt_input, 1)
        prompt_row.addWidget(self.stream_btn)
        stream_layout.addLayout(prompt_row)

        self.stream_output = QPlainTextEdit()
        self.stream_output.setReadOnly(True)
        self.stream_output.setMaximumHeight(130)
        self.stream_output.setStyleSheet(
            "font-family: 'Cascadia Code', 'Consolas', monospace; font-size: 12px; background-color: #090d12;"
        )
        stream_layout.addWidget(self.stream_output)
        root.addWidget(stream_card)

    def apply_snapshot(self, snapshot: OllamaStatusSnapshot, active_model: str = "") -> None:
        if snapshot.is_running:
            self.status_badge.setText("CONNECTED")
            self.status_badge.setStyleSheet(status_pill_style("#10b981"))
            self.server_detail_label.setText(
                f"Ollama Running at {snapshot.base_url} (version {snapshot.version or 'unknown'}) · "
                f"{len(snapshot.models)} model(s) installed · Active: {active_model or snapshot.recommended_model or 'none'}"
            )
        else:
            self.status_badge.setText("OFFLINE")
            self.status_badge.setStyleSheet(status_pill_style("#ef4444"))
            self.server_detail_label.setText(f"Ollama unreachable at {snapshot.base_url}: {snapshot.error_message}")

        self.recommendation_label.setText(snapshot.recommendation_reason)

        self.models_table.setRowCount(len(snapshot.models))
        for row, m in enumerate(snapshot.models):
            self.models_table.setItem(row, 0, QTableWidgetItem(m.name))
            self.models_table.setItem(row, 1, QTableWidgetItem(f"{m.size_gb:.2f}"))
            self.models_table.setItem(row, 2, QTableWidgetItem(m.parameter_size or "—"))
            self.models_table.setItem(row, 3, QTableWidgetItem(m.quantization_level or "—"))
            self.models_table.setItem(row, 4, QTableWidgetItem(m.vram_fit))
            self.models_table.setItem(row, 5, QTableWidgetItem(f"{m.suitability_score}/100"))
            self.models_table.setItem(row, 6, QTableWidgetItem(m.suitability_note))

        if snapshot.models and not self._selected_row_model:
            self.models_table.selectRow(0)

    def _on_selection_changed(self) -> None:
        rows = self.models_table.selectionModel().selectedRows()
        if not rows:
            self._selected_row_model = ""
            self.use_model_btn.setEnabled(False)
            self.test_conn_btn.setEnabled(False)
            self.stream_btn.setEnabled(False)
            return
        row = rows[0].row()
        item = self.models_table.item(row, 0)
        self._selected_row_model = item.text() if item else ""
        has_model = bool(self._selected_row_model)
        self.use_model_btn.setEnabled(has_model)
        self.test_conn_btn.setEnabled(has_model)
        self.stream_btn.setEnabled(has_model)

    def _emit_select(self) -> None:
        if self._selected_row_model:
            self.select_model_requested.emit(self._selected_row_model)

    def _emit_test(self) -> None:
        if self._selected_row_model:
            self.test_status_label.setText(f"Testing '{self._selected_row_model}'...")
            self.test_status_label.setStyleSheet("color: #38bdf8;")
            self.test_conn_btn.setEnabled(False)
            self.test_model_requested.emit(self._selected_row_model)

    def show_test_result(self, result: OllamaTestResult) -> None:
        self.test_conn_btn.setEnabled(bool(self._selected_row_model))
        if result.success:
            self.test_status_label.setText(
                f"OK ({result.latency_ms} ms): {result.response_preview}"
            )
            self.test_status_label.setStyleSheet("color: #34d399; font-weight: 600;")
        else:
            self.test_status_label.setText(
                f"Failed [{result.error_type}]: {result.error_message}"
            )
            self.test_status_label.setStyleSheet("color: #f87171; font-weight: 600;")

    def _emit_stream(self) -> None:
        if self._selected_row_model and self.prompt_input.text().strip():
            self.stream_output.clear()
            self.stream_btn.setEnabled(False)
            self.stream_test_requested.emit(self._selected_row_model, self.prompt_input.text().strip())

    def append_stream_chunk(self, chunk: str) -> None:
        cursor = self.stream_output.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(chunk)
        self.stream_output.setTextCursor(cursor)

    def finish_stream_test(self, ok: bool, error: str) -> None:
        self.stream_btn.setEnabled(bool(self._selected_row_model))
        if not ok:
            self.append_stream_chunk(f"\n[Stream Error] {error}")
