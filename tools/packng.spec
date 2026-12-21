# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir specification building PackNGViewer.exe and packng.exe."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
SRC_DIR = ROOT / "src"

HIDDEN_IMPORTS = [
    "imagecodecs._jpegxl",
    "imagecodecs._shared",
    "imagecodecs._shared_cython",
    "packng.viewer.app",
    "packng.viewer.compositor",
    "packng.viewer.packer_ui",
]
if sys.version_info < (3, 14):
    HIDDEN_IMPORTS.append("backports.zstd")

EXCLUDES = [
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DExtras",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DRender",
    "PySide6.QtBluetooth",
    "PySide6.QtCharts",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtNfc",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtPositioning",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebSockets",
    "matplotlib",
    "pytest",
    "scipy",
    "tkinter",
]

_KEEP_IMAGECODECS = {"_jpegxl", "_shared", "_shared_cython"}


def _prune_unused_imagecodecs(
    binaries: list[tuple[str, str, str]],
) -> list[tuple[str, str, str]]:
    """Drop unused imagecodecs codec extensions while preserving JXL support."""
    pruned: list[tuple[str, str, str]] = []
    for entry in binaries:
        dest_name = entry[0].replace("\\", "/")
        parts = dest_name.split("/")
        if "imagecodecs" in parts and dest_name.lower().endswith(".pyd"):
            mod_stem = Path(dest_name).name.split(".")[0]
            if mod_stem not in _KEEP_IMAGECODECS:
                continue
        pruned.append(entry)
    return pruned


viewer_analysis = Analysis(
    [str(SRC_DIR / "packng" / "viewer" / "launcher.py")],
    pathex=[str(SRC_DIR)],
    binaries=[],
    datas=[],
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
)
viewer_analysis.binaries = _prune_unused_imagecodecs(viewer_analysis.binaries)

cli_analysis = Analysis(
    [str(SRC_DIR / "packng" / "cli.py")],
    pathex=[str(SRC_DIR)],
    binaries=[],
    datas=[],
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
)
cli_analysis.binaries = _prune_unused_imagecodecs(cli_analysis.binaries)

viewer_pyz = PYZ(viewer_analysis.pure)
viewer_exe = EXE(
    viewer_pyz,
    viewer_analysis.scripts,
    [],
    exclude_binaries=True,
    name="PackNGViewer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

cli_pyz = PYZ(cli_analysis.pure)
cli_exe = EXE(
    cli_pyz,
    cli_analysis.scripts,
    [],
    exclude_binaries=True,
    name="packng",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    viewer_exe,
    viewer_analysis.binaries,
    viewer_analysis.datas,
    cli_exe,
    cli_analysis.binaries,
    cli_analysis.datas,
    strip=False,
    upx=False,
    name="PackNG",
)
