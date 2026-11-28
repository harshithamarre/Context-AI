"""System-tray icon and menu."""

from __future__ import annotations

import logging

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

from ui import styles
from ui.icons import make_icon

log = logging.getLogger(__name__)


class TrayIcon(QObject):
    ask_requested = Signal()
    chat_requested = Signal()
    region_requested = Signal()
    settings_requested = Signal()
    logs_requested = Signal()
    quit_requested = Signal()

    def __init__(self, hotkey_text: str = "Ctrl+Shift+Space") -> None:
        super().__init__()
        self._icons: dict[str, object] = {}
        self.tray = QSystemTrayIcon(self._icon("idle"))
        self.tray.setToolTip("ContextAI - ready")
        self.menu = QMenu()
        self.ask_action = QAction(f"Ask about my screen ({hotkey_text})")
        self.ask_action.triggered.connect(self.ask_requested)
        self.chat_action = QAction("Open Chat Window")
        self.chat_action.triggered.connect(self.chat_requested)
        region_action = QAction("Select a region and ask…")
        region_action.triggered.connect(self.region_requested)
        settings_action = QAction("Settings…")
        settings_action.triggered.connect(self.settings_requested)
        logs_action = QAction("Open logs folder")
        logs_action.triggered.connect(self.logs_requested)
        quit_action = QAction("Quit ContextAI")
        quit_action.triggered.connect(self.quit_requested)
        for action in (self.ask_action, self.chat_action, region_action):
            self.menu.addAction(action)
        self.menu.addSeparator()
        for action in (settings_action, logs_action):
            self.menu.addAction(action)
        self.menu.addSeparator()
        self.menu.addAction(quit_action)
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(self._on_activated)
        self._actions = [self.ask_action, region_action, settings_action, logs_action, quit_action]

    @staticmethod
    def is_available() -> bool:
        return QSystemTrayIcon.isSystemTrayAvailable()

    def _icon(self, state: str):
        if state not in self._icons:
            self._icons[state] = make_icon(styles.STATE_COLORS.get(state, styles.ACCENT))
        return self._icons[state]

    def show(self) -> None:
        self.tray.show()

    def hide(self) -> None:
        self.tray.hide()

    def set_hotkey_text(self, text: str) -> None:
        self.ask_action.setText(f"Ask about my screen ({text})")

    def set_state(self, state: str, tooltip: str = "") -> None:
        self.tray.setIcon(self._icon(state))
        self.tray.setToolTip(f"ContextAI - {tooltip or state}")

    def notify(self, title: str, message: str, critical: bool = False) -> None:
        icon = QSystemTrayIcon.MessageIcon.Critical if critical else QSystemTrayIcon.MessageIcon.Information
        self.tray.showMessage(title, message, icon, 6000)

    def _on_activated(self, reason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self.ask_requested.emit()
