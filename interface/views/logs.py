"""Activity Logs view with live updates, filtering, and export."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.models import TaskLogEntry


class ActivityLogsView(QWidget):
    """Filterable structured activity log viewer."""

    filter_changed = Signal(str, str)  # (level, search_text)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("Activity Logs")
        title.setObjectName("PageTitle")
        header.addWidget(title)
        header.addStretch(1)

        self.level_combo = QComboBox()
        self.level_combo.addItems(["ALL", "INFO", "WARNING", "ERROR", "DEBUG"])
        self.level_combo.currentTextChanged.connect(self._emit_filter)

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Filter logs by keyword, module, or stage...")
        self.search_input.setMinimumWidth(260)
        self.search_input.textChanged.connect(self._emit_filter)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self._emit_filter)

        export_btn = QPushButton("Export Logs")
        export_btn.clicked.connect(self._export_logs)

        header.addWidget(QLabel("Level:"))
        header.addWidget(self.level_combo)
        header.addWidget(self.search_input)
        header.addWidget(refresh_btn)
        header.addWidget(export_btn)
        root.addLayout(header)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Timestamp", "Level", "Module", "Stage", "Message"])
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.table, 1)

        self._cached_entries: list[TaskLogEntry] = []

    def _emit_filter(self) -> None:
        self.filter_changed.emit(self.level_combo.currentText(), self.search_input.text().strip())

    def set_entries(self, entries: list[TaskLogEntry]) -> None:
        self._cached_entries = list(entries)
        self.table.setRowCount(len(entries))
        for row, entry in enumerate(entries):
            self._populate_row(row, entry)
        self.table.scrollToBottom()

    def append_entry(self, entry: TaskLogEntry) -> None:
        selected_level = self.level_combo.currentText()
        search = self.search_input.text().strip().lower()
        if selected_level != "ALL" and entry.level.upper() != selected_level:
            return
        if search and not (
            search in entry.message.lower()
            or search in entry.module.lower()
            or search in entry.stage.lower()
        ):
            return

        self._cached_entries.append(entry)
        row = self.table.rowCount()
        self.table.insertRow(row)
        self._populate_row(row, entry)
        if row > 1000:
            self.table.removeRow(0)
            self._cached_entries.pop(0)
        self.table.scrollToBottom()

    def _populate_row(self, row: int, entry: TaskLogEntry) -> None:
        level_item = QTableWidgetItem(entry.level)
        if entry.level == "ERROR":
            level_item.setForeground(Qt.GlobalColor.red)
        elif entry.level == "WARNING":
            level_item.setForeground(Qt.GlobalColor.yellow)
        elif entry.level == "INFO":
            level_item.setForeground(Qt.GlobalColor.cyan)

        self.table.setItem(row, 0, QTableWidgetItem(entry.timestamp))
        self.table.setItem(row, 1, level_item)
        self.table.setItem(row, 2, QTableWidgetItem(entry.module))
        self.table.setItem(row, 3, QTableWidgetItem(entry.stage))
        self.table.setItem(row, 4, QTableWidgetItem(entry.message))

    def _export_logs(self) -> None:
        target, _ = QFileDialog.getSaveFileName(
            self,
            "Export Activity Logs",
            str(Path.home() / "mycoder_logs.txt"),
            "Text Files (*.txt);;All Files (*.*)",
        )
        if not target:
            return
        try:
            lines = [
                f"[{e.timestamp}] [{e.level}] [{e.module}] ({e.stage}) {e.message}"
                for e in self._cached_entries
            ]
            Path(target).write_text("\n".join(lines), encoding="utf-8")
            QMessageBox.information(self, "Logs Exported", f"Saved {len(lines)} entries to {target}")
        except OSError as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))
