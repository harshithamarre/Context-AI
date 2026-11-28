"""Programmatically drawn icons (tray + window) so no binary assets are required.

``tools/generate_icons.py`` renders the same design to ``assets/icons`` for the
Windows executable.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPen, QPixmap

from ui import styles


def make_pixmap(color: str = styles.ACCENT, size: int = 64) -> QPixmap:
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    margin = size * 0.06
    rect = QRectF(margin, margin, size - 2 * margin, size - 2 * margin)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(QColor(styles.INK)))
    painter.drawRoundedRect(rect, size * 0.24, size * 0.24)
    painter.setPen(QPen(QColor(color), max(2.0, size * 0.045)))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(rect, size * 0.24, size * 0.24)

    # Three "voice" bars.
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(QColor(color)))
    bar_w = size * 0.1
    heights = (0.26, 0.5, 0.34)
    gap = size * 0.07
    total = 3 * bar_w + 2 * gap
    x = (size - total) / 2
    for h in heights:
        bar_h = size * h
        painter.drawRoundedRect(QRectF(x, (size - bar_h) / 2, bar_w, bar_h), bar_w / 2, bar_w / 2)
        x += bar_w + gap
    painter.end()
    return pixmap


def make_icon(color: str = styles.ACCENT) -> QIcon:
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128):
        icon.addPixmap(make_pixmap(color, size))
    return icon
