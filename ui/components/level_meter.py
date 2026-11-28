"""Microphone level meter with a pulsing 'recording' dot."""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QPainter
from PySide6.QtWidgets import QWidget

from ui import styles


class LevelMeter(QWidget):
    BARS = 30

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(30)
        self._levels = [0.0] * self.BARS
        self._target = 0.0
        self._phase = 0.0
        self._active = False
        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    def sizeHint(self) -> QSize:
        return QSize(220, 32)

    def set_active(self, active: bool) -> None:
        self._active = active
        if active:
            self._timer.start()
        else:
            self._timer.stop()
            self._levels = [0.0] * self.BARS
            self._target = 0.0
        self.update()

    def set_level(self, level: float) -> None:
        """Feed a 0..1 level (from the recorder)."""
        self._target = max(self._target * 0.5, max(0.0, min(1.0, level)))

    def _tick(self) -> None:
        self._phase += 0.22
        self._levels.pop(0)
        self._levels.append(self._target)
        self._target *= 0.82
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt API)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        h = self.height()
        # Pulsing dot
        pulse = 0.5 + 0.5 * math.sin(self._phase) if self._active else 0.0
        radius = 5.0 + 2.0 * pulse
        painter.setPen(Qt.PenStyle.NoPen)
        halo = QColor(styles.REC)
        halo.setAlphaF(0.25 + 0.2 * pulse)
        painter.setBrush(QBrush(halo))
        painter.drawEllipse(QRectF(4, h / 2 - radius - 3, 2 * (radius + 3), 2 * (radius + 3)))
        painter.setBrush(QBrush(QColor(styles.REC if self._active else styles.MUTED)))
        painter.drawEllipse(QRectF(7 + (5 - radius) + 2, h / 2 - radius + 0.5, 2 * radius - 4, 2 * radius - 4))

        # Bars
        left = 34
        width = max(10, self.width() - left - 4)
        slot = width / self.BARS
        bar_w = max(2.0, slot * 0.6)
        color = QColor(styles.REC if self._active else styles.LINE)
        painter.setBrush(QBrush(color))
        for i, level in enumerate(self._levels):
            bar_h = max(3.0, level * (h - 6))
            x = left + i * slot
            painter.drawRoundedRect(QRectF(x, (h - bar_h) / 2, bar_w, bar_h), bar_w / 2, bar_w / 2)
