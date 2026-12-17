"""Headless PySide6 GUI smoke tests verifying all views and graceful shutdown."""

from __future__ import annotations

import os
from pathlib import Path
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from app.container import AppContainer
from interface.main_window import MainWindow


@pytest.mark.gui
def test_gui_mainwindow_smoke(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])

    cfg_path = tmp_path / "config.json"
    container = AppContainer(config_path=cfg_path)
    container.config_manager.update(
        default_workspace=str(tmp_path),
        allowed_workspace_roots=[str(tmp_path)],
        db_path=str(tmp_path / "gui_test.db"),
        log_dir=str(tmp_path / "logs"),
        notifications_enabled=False,
    )
    container.apply_updated_config()

    window = MainWindow(container)
    assert window.pages.count() == 7

    # Switch across all 7 sections (including Project Execution Dashboard)
    for idx in range(7):
        window.switch_page(idx)
        app.processEvents()

    # Create a queued task via NewTaskView
    window.new_task_view.title_input.setText("GUI Smoke Task")
    window.new_task_view.workspace_input.setText(str(tmp_path))
    window.new_task_view.prompt_input.setPlainText("Check GUI task creation flow")
    window.new_task_view.queue_btn.click()
    app.processEvents()

    tasks = container.task_manager.list_recent_tasks(limit=10)
    assert any(t.title == "GUI Smoke Task" for t in tasks)

    window.close()
    app.processEvents()
