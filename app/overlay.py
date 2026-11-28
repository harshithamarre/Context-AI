"""Full-screen region selector.

Shows a frozen screenshot of the active monitor, dimmed. The user drags a
rectangle; the selection is returned in *image pixel* coordinates (so it is
correct on high-DPI displays) via ``region_selected``. Esc or a right click
cancels.
"""

from __future__ import annotations

from typing import Optional

from PIL import Image
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QGuiApplication, QPainter, QPen, QPixmap, QScreen
from PySide6.QtWidgets import QWidget

from core.screen_capture import MonitorInfo
from ui import styles
from ui.components.image_utils import pil_to_qimage


def find_qscreen_for_monitor(monitor: Optional[MonitorInfo]) -> QScreen:
    """Best-effort match of an MSS monitor (physical px) to a Qt screen."""
    screens = QGuiApplication.screens()
    if monitor is not None:
        matches = []
        for screen in screens:
            dpr = screen.devicePixelRatio()
            geo = screen.geometry()
            if abs(geo.width() * dpr - monitor.width) <= 2 and abs(geo.height() * dpr - monitor.height) <= 2:
                matches.append((abs(geo.x() * dpr - monitor.left) + abs(geo.y() * dpr - monitor.top), screen))
        if matches:
            return min(matches, key=lambda item: item[0])[1]
    return QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()


class RegionSelector(QWidget):
    region_selected = Signal(QRect)  # image pixel coordinates
    cancelled = Signal()

    def __init__(self, screenshot: Image.Image, screen: QScreen) -> None:
        super().__init__()
        self._pixmap = QPixmap.fromImage(pil_to_qimage(screenshot))
        self._screen = screen
        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None
        self._done = False
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool
        )
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        self.setGeometry(screen.geometry())

    def start(self) -> None:
        self.setScreen(self._screen)
        self.setGeometry(self._screen.geometry())
        self.showFullScreen()
        self.activateWindow()
        self.raise_()
        self.setFocus()

    def _selection(self) -> QRect:
        if self._origin is None or self._current is None:
            return QRect()
        return QRect(self._origin, self._current).normalized()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.drawPixmap(self.rect(), self._pixmap)
        painter.fillRect(self.rect(), QColor(8, 10, 14, 140))
        selection = self._selection()
        if not selection.isNull():
            sx = self._pixmap.width() / max(self.width(), 1)
            sy = self._pixmap.height() / max(self.height(), 1)
            source = QRect(round(selection.x() * sx), round(selection.y() * sy),
                           round(selection.width() * sx), round(selection.height() * sy))
            painter.drawPixmap(selection, self._pixmap, source)
            painter.setPen(QPen(QColor(styles.ACCENT), 2))
            painter.drawRect(selection)
        painter.setPen(QColor(styles.TEXT))
        painter.fillRect(QRect(0, 0, self.width(), 34), QColor(16, 19, 26, 220))
        painter.drawText(
            QRect(0, 0, self.width(), 34),
            Qt.AlignmentFlag.AlignCenter,
            "Drag to select the area you want to ask about.   Esc to cancel.",
        )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.RightButton:
            self._finish(None)
        elif event.button() == Qt.MouseButton.LeftButton:
            self._origin = self._current = event.position().toPoint()
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or self._origin is None:
            return
        self._current = event.position().toPoint()
        selection = self._selection()
        if selection.width() < 10 or selection.height() < 10:
            self._origin = self._current = None
            self.update()
            return
        self._finish(selection)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self._finish(None)
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        if not self._done:
            self._done = True
            self.cancelled.emit()
        super().closeEvent(event)

    def _finish(self, selection: Optional[QRect]) -> None:
        if self._done:
            return
        self._done = True
        self.hide()
        if selection is None:
            self.cancelled.emit()
        else:
            sx = self._pixmap.width() / max(self.width(), 1)
            sy = self._pixmap.height() / max(self.height(), 1)
            self.region_selected.emit(
                QRect(round(selection.x() * sx), round(selection.y() * sy),
                      round(selection.width() * sx), round(selection.height() * sy))
            )
        self.deleteLater()
