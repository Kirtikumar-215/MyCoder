# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for packaging MY CODER as a Windows desktop executable."""

from pathlib import Path
import sys

project_root = Path(SPECPATH).parent
py_dlls = Path(sys.base_prefix) / "DLLs"

ssl_binaries = []
for dll_name in ("libssl-3-x64.dll", "libcrypto-3-x64.dll"):
    dll_path = py_dlls / dll_name
    if dll_path.exists():
        ssl_binaries.append((str(dll_path), "."))

a = Analysis(
    [str(project_root / "app" / "main.py")],
    pathex=[str(project_root)],
    binaries=ssl_binaries,
    datas=[],
    hiddenimports=[
        "winotify",
        "pywinauto",
        "pyperclip",
        "playwright",
        "pydantic",
        "httpx",
        "psutil",
        "ai.diagnostics",
        "ai.ollama_service",
        "ai.project_protocol",
        "ai.supervisor",
        "core.verifier",
        "browser.chatgpt_adapter",
        "computer.antigravity_adapter",
        "orchestrator.project_orchestrator",
        "interface.views.project_dashboard",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

# Ensure Python's matching OpenSSL DLLs are never shadowed by unrelated PATH DLLs (e.g. PHP/Git)
_ssl_names = {"libssl-3-x64.dll", "libcrypto-3-x64.dll"}
a.binaries = [
    entry
    for entry in a.binaries
    if Path(entry[0]).name.lower() not in _ssl_names
    or Path(entry[1]).resolve().parent == py_dlls.resolve()
]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MyCoder",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="MyCoder",
)
