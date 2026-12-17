"""Application entry point for MY CODER."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import sys

# Ensure project root is on sys.path when invoked directly as `python app/main.py`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from PySide6.QtWidgets import QApplication

from app.container import AppContainer
from interface.main_window import MainWindow


def main() -> int:
    """Bootstrap MY CODER desktop application and run the Qt event loop."""
    if os.name == "nt":
        # Set explicit AppUserModelID for proper Windows taskbar & toast identity.
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MyCoder.LocalAI.Desktop.1")
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("MY CODER")
    app.setOrganizationName("MyCoderLocal")

    container = AppContainer()
    window = MainWindow(container)
    window.show()

    def _handle_sigint(*_args) -> None:
        window.close()

    signal.signal(signal.SIGINT, _handle_sigint)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
