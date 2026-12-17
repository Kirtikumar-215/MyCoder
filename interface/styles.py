"""Modern dark-themed QSS stylesheet and status badge helpers for MY CODER."""

from __future__ import annotations


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 13px;
}

QFrame#Sidebar {
    background-color: #111722;
    border-right: 1px solid #232d3f;
}

QLabel#BrandTitle {
    font-size: 20px;
    font-weight: 700;
    color: #38bdf8;
    letter-spacing: 1px;
}

QLabel#BrandSubtitle {
    font-size: 11px;
    color: #8b949e;
}

QLabel#PageTitle {
    font-size: 20px;
    font-weight: 700;
    color: #f0f6fc;
}

QLabel#SectionTitle {
    font-size: 14px;
    font-weight: 600;
    color: #cbd5e1;
}

QLabel#MutedText {
    color: #8b949e;
    font-size: 12px;
}

QPushButton#NavButton {
    text-align: left;
    padding: 10px 14px;
    border-radius: 8px;
    border: 1px solid transparent;
    background-color: transparent;
    color: #94a3b8;
    font-weight: 500;
}

QPushButton#NavButton:hover {
    background-color: #1a2332;
    color: #f8fafc;
}

QPushButton#NavButton:checked {
    background-color: #172a45;
    border: 1px solid #2563eb;
    color: #38bdf8;
    font-weight: 600;
}

QFrame#Card {
    background-color: #151c27;
    border: 1px solid #243044;
    border-radius: 10px;
}

QPushButton {
    background-color: #1f2937;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 7px;
    padding: 8px 14px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #283548;
    border-color: #475569;
}

QPushButton:disabled {
    background-color: #141a23;
    color: #475569;
    border-color: #1e293b;
}

QPushButton#PrimaryButton {
    background-color: #0284c7;
    border: 1px solid #38bdf8;
    color: #ffffff;
}

QPushButton#PrimaryButton:hover {
    background-color: #0369a1;
}

QPushButton#PrimaryButton:disabled {
    background-color: #163244;
    border-color: #1e4258;
    color: #64748b;
}

QPushButton#SuccessButton {
    background-color: #059669;
    border: 1px solid #10b981;
    color: #ffffff;
}

QPushButton#SuccessButton:hover {
    background-color: #047857;
}

QPushButton#WarningButton {
    background-color: #b45309;
    border: 1px solid #f59e0b;
    color: #ffffff;
}

QPushButton#WarningButton:hover {
    background-color: #92400e;
}

QPushButton#EmergencyButton {
    background-color: #dc2626;
    border: 1px solid #f87171;
    color: #ffffff;
    font-weight: 700;
}

QPushButton#EmergencyButton:hover {
    background-color: #b91c1c;
}

QPushButton#EmergencyButton:disabled {
    background-color: #3f1d22;
    border-color: #5c282f;
    color: #9ca3af;
}

QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #0b0f15;
    color: #e6edf3;
    border: 1px solid #2b384c;
    border-radius: 6px;
    padding: 7px 10px;
    selection-background-color: #2563eb;
}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #38bdf8;
}

QTableWidget {
    background-color: #0f151f;
    alternate-background-color: #131b28;
    border: 1px solid #243044;
    border-radius: 8px;
    gridline-color: #1f293b;
    selection-background-color: #1d4ed8;
}

QHeaderView::section {
    background-color: #172030;
    color: #94a3b8;
    font-weight: 600;
    padding: 7px 10px;
    border: none;
    border-bottom: 1px solid #243044;
}

QScrollBar:vertical {
    background: #0d1117;
    width: 10px;
}

QScrollBar::handle:vertical {
    background: #2b384c;
    border-radius: 5px;
    min-height: 24px;
}

QCheckBox {
    spacing: 8px;
    color: #cbd5e1;
}

QStatusBar {
    background-color: #111722;
    border-top: 1px solid #232d3f;
    color: #94a3b8;
}
"""


def status_pill_style(color_hex: str) -> str:
    """Return inline QSS for a rounded status badge."""
    return (
        f"background-color: {color_hex}22; "
        f"color: {color_hex}; "
        f"border: 1px solid {color_hex}66; "
        "border-radius: 10px; "
        "padding: 2px 10px; "
        "font-weight: 600; "
        "font-size: 11px;"
    )
