"""Ultra-lightweight startup launcher showing an immediate splash screen before heavy imports."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _build_splash_pixmap(width: int = 380, height: int = 136) -> object:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap

    pix = QPixmap(width, height)
    pix.fill(QColor(30, 31, 34))
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(QPen(QColor(77, 163, 255), 2))
    painter.drawRoundedRect(2, 2, width - 4, height - 4, 8, 8)

    title_font = QFont()
    title_font.setPointSize(16)
    title_font.setBold(True)
    painter.setFont(title_font)
    painter.setPen(QColor(235, 238, 245))
    painter.drawText(20, 48, "PackNG Viewer")

    sub_font = QFont()
    sub_font.setPointSize(10)
    painter.setFont(sub_font)
    painter.setPen(QColor(160, 170, 188))
    painter.drawText(20, 78, "Starting viewer and initializing modules...")
    painter.end()
    return pix


def launch_with_splash(archive_path: Path | None = None) -> int:
    """Display an immediate splash screen, then import and launch PackngViewerWindow."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPixmap
    from PySide6.QtWidgets import QApplication, QSplashScreen

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)

    splash: QSplashScreen | None = None
    if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        pix = _build_splash_pixmap()
        assert isinstance(pix, QPixmap)
        splash = QSplashScreen(pix, Qt.WindowType.WindowStaysOnTopHint)
        if archive_path is not None:
            splash.showMessage(
                f"Opening {archive_path.name}...",
                Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                Qt.GlobalColor.lightGray,
            )
        splash.show()
        app.processEvents()

    from packng.viewer.app import launch_viewer

    return launch_viewer(archive_path, splash=splash)


def main() -> int:
    """Entry point for fast double-click and packng-view startup."""
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    return launch_with_splash(target)


if __name__ == "__main__":
    raise SystemExit(main())
