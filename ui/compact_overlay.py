"""Compact floating overlay for Wispr-style hands-free desktop interaction.

Stays docked at the bottom-center of the active screen without stealing focus
from active applications. Shows live audio waveform while listening, compact
status while processing, and an elegant floating response card with TTS controls.
"""

from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Qt, QTimer, Signal
from PySide6.QtGui import QCursor, QGuiApplication
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ui import styles
from ui.components.level_meter import LevelMeter

log = logging.getLogger(__name__)


class CompactOverlay(QWidget):
    """Bottom-center non-intrusive voice assistant overlay."""

    stop_recording_clicked = Signal()
    stop_session_clicked = Signal()
    pause_toggled = Signal()
    cancel_clicked = Signal()
    stop_speaking_clicked = Signal()
    expand_chat_clicked = Signal()
    dismissed = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("compactOverlayRoot")
        self.setWindowTitle("ContextAI Voice")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

        self.continuous_mode = True
        self._is_speaking = False
        self._is_paused = False
        self._hovered = False

        # Auto-dismiss timer for non-continuous mode
        self._dismiss_timer = QTimer(self)
        self._dismiss_timer.setSingleShot(True)
        self._dismiss_timer.setInterval(16000)  # 16 seconds
        self._dismiss_timer.timeout.connect(self.dismiss)

        self._build_ui()

        # Fade animation
        self._fade = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade.setDuration(160)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade.finished.connect(self._on_fade_finished)
        self._closing = False

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)

        self.card = QFrame(self)
        self.card.setObjectName("compactCard")
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 4)
        shadow.setColor(Qt.GlobalColor.black)
        self.card.setGraphicsEffect(shadow)
        outer.addWidget(self.card)

        self.card_layout = QVBoxLayout(self.card)
        self.card_layout.setContentsMargins(12, 8, 12, 8)
        self.card_layout.setSpacing(6)

        self.stack = QStackedWidget(self.card)
        self.card_layout.addWidget(self.stack)

        # 1. Listening page (Waveform + Status + Controls)
        self.page_listening = self._create_listening_page()
        self.stack.addWidget(self.page_listening)

        # 2. Processing page (Thinking / Transcribing)
        self.page_processing = self._create_processing_page()
        self.stack.addWidget(self.page_processing)

        # 3. Response page (Compact answer card + TTS controls + Expand chat)
        self.page_response = self._create_response_page()
        self.stack.addWidget(self.page_response)

        # 4. Paused page
        self.page_paused = self._create_paused_page()
        self.stack.addWidget(self.page_paused)

        # 5. Error page
        self.page_error = self._create_error_page()
        self.stack.addWidget(self.page_error)

        self._apply_styles()

    def _create_listening_page(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(8)

        self.listening_label = QLabel("Listening…")
        self.listening_label.setObjectName("listeningTitle")

        self.level_meter = LevelMeter(w)
        self.level_meter.setFixedWidth(140)

        self.btn_pause_rec = QPushButton("⏸")
        self.btn_pause_rec.setObjectName("btnIcon")
        self.btn_pause_rec.setToolTip("Pause listening session")
        self.btn_pause_rec.clicked.connect(self.pause_toggled)

        self.btn_stop_rec = QPushButton("■")
        self.btn_stop_rec.setObjectName("btnStop")
        self.btn_stop_rec.setToolTip("End continuous listening session")
        self.btn_stop_rec.clicked.connect(self.stop_session_clicked)

        self.btn_expand_rec = QPushButton("↗ Chat")
        self.btn_expand_rec.setObjectName("btnSmall")
        self.btn_expand_rec.setToolTip("Open full assistant conversation window")
        self.btn_expand_rec.clicked.connect(self.expand_chat_clicked)

        self.btn_cancel_rec = QPushButton("✕")
        self.btn_cancel_rec.setObjectName("btnIcon")
        self.btn_cancel_rec.setToolTip("Close session (Esc)")
        self.btn_cancel_rec.clicked.connect(self.stop_session_clicked)

        lay.addWidget(self.listening_label)
        lay.addWidget(self.level_meter)
        lay.addWidget(self.btn_pause_rec)
        lay.addWidget(self.btn_stop_rec)
        lay.addWidget(self.btn_expand_rec)
        lay.addWidget(self.btn_cancel_rec)
        return w

    def _create_processing_page(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(8)

        self.proc_dot = QLabel("●")
        self.proc_dot.setObjectName("amberDot")

        self.proc_label = QLabel("Processing…")
        self.proc_label.setObjectName("procLabel")

        self.btn_stop_proc = QPushButton("■")
        self.btn_stop_proc.setObjectName("btnStop")
        self.btn_stop_proc.setToolTip("Stop session")
        self.btn_stop_proc.clicked.connect(self.stop_session_clicked)

        self.btn_cancel_proc = QPushButton("✕")
        self.btn_cancel_proc.setObjectName("btnIcon")
        self.btn_cancel_proc.setToolTip("Cancel request (Esc)")
        self.btn_cancel_proc.clicked.connect(self.cancel_clicked)

        lay.addWidget(self.proc_dot)
        lay.addWidget(self.proc_label)
        lay.addStretch(1)
        lay.addWidget(self.btn_stop_proc)
        lay.addWidget(self.btn_cancel_proc)
        return w

    def _create_response_page(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(6)

        # Header bar
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)

        self.response_badge = QLabel("ContextAI")
        self.response_badge.setObjectName("badge")

        self.speaking_indicator = QLabel("🔊 Speaking…")
        self.speaking_indicator.setObjectName("speakingBadge")

        header.addWidget(self.response_badge)
        header.addWidget(self.speaking_indicator)
        header.addStretch(1)

        self.btn_pause_resp = QPushButton("⏸")
        self.btn_pause_resp.setObjectName("btnIcon")
        self.btn_pause_resp.setToolTip("Pause listening session")
        self.btn_pause_resp.clicked.connect(self.pause_toggled)

        self.btn_stop_resp = QPushButton("■")
        self.btn_stop_resp.setObjectName("btnStop")
        self.btn_stop_resp.setToolTip("End continuous listening session")
        self.btn_stop_resp.clicked.connect(self.stop_session_clicked)

        self.btn_tts = QPushButton("🔊")
        self.btn_tts.setObjectName("btnIcon")
        self.btn_tts.setToolTip("Mute/Stop speech")
        self.btn_tts.clicked.connect(self.stop_speaking_clicked)

        self.btn_expand = QPushButton("↗ Chat")
        self.btn_expand.setObjectName("btnSmall")
        self.btn_expand.setToolTip("Open full assistant conversation window")
        self.btn_expand.clicked.connect(self.expand_chat_clicked)

        self.btn_dismiss = QPushButton("✕")
        self.btn_dismiss.setObjectName("btnIcon")
        self.btn_dismiss.setToolTip("Dismiss (Esc)")
        self.btn_dismiss.clicked.connect(self.stop_session_clicked)

        for b in (self.btn_pause_resp, self.btn_stop_resp, self.btn_tts, self.btn_expand, self.btn_dismiss):
            header.addWidget(b)
        lay.addLayout(header)

        # Response content
        self.response_text = QTextBrowser()
        self.response_text.setObjectName("overlayResponse")
        self.response_text.setOpenExternalLinks(True)
        self.response_text.setMaximumHeight(180)
        doc = self.response_text.document()
        doc.setDefaultStyleSheet(styles.RESPONSE_DOCUMENT_CSS)
        lay.addWidget(self.response_text)

        return w

    def _create_paused_page(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(8)

        self.paused_icon = QLabel("⏸")
        self.paused_label = QLabel("Paused (mic suspended)")
        self.paused_label.setObjectName("pausedLabel")

        self.btn_resume = QPushButton("▶ Resume")
        self.btn_resume.setObjectName("btnResume")
        self.btn_resume.setToolTip("Resume listening session")
        self.btn_resume.clicked.connect(self.pause_toggled)

        self.btn_stop_paused = QPushButton("■ Stop")
        self.btn_stop_paused.setObjectName("btnStop")
        self.btn_stop_paused.setToolTip("End continuous listening session")
        self.btn_stop_paused.clicked.connect(self.stop_session_clicked)

        lay.addWidget(self.paused_icon)
        lay.addWidget(self.paused_label)
        lay.addStretch(1)
        lay.addWidget(self.btn_resume)
        lay.addWidget(self.btn_stop_paused)
        return w

    def _create_error_page(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(8)

        self.err_icon = QLabel("⚠️")
        self.err_label = QLabel("Error")
        self.err_label.setObjectName("errLabel")
        self.err_label.setWordWrap(True)

        self.btn_dismiss_err = QPushButton("✕")
        self.btn_dismiss_err.setObjectName("btnIcon")
        self.btn_dismiss_err.clicked.connect(self.dismiss)

        lay.addWidget(self.err_icon)
        lay.addWidget(self.err_label, 1)
        lay.addWidget(self.btn_dismiss_err)
        return w

    def _apply_styles(self) -> None:
        self.setStyleSheet(f"""
            QWidget#compactOverlayRoot {{
                background: transparent;
            }}
            QFrame#compactCard {{
                background: {styles.INK};
                border: 1px solid {styles.LINE};
                border-radius: 18px;
            }}
            QLabel {{
                color: {styles.TEXT};
                font-family: {styles.FONT_STACK};
                font-size: 9.5pt;
            }}
            QLabel#listeningTitle {{
                font-weight: 600;
                color: {styles.REC};
                font-size: 9.5pt;
            }}
            QLabel#badge {{
                font-weight: 600;
                font-size: 8.5pt;
                color: {styles.ACCENT};
            }}
            QLabel#amberDot {{
                color: {styles.AMBER};
                font-size: 11pt;
            }}
            QLabel#procLabel {{
                font-size: 9.5pt;
                color: {styles.MUTED};
            }}
            QLabel#errLabel {{
                font-size: 9pt;
                color: {styles.ERROR};
            }}
            QPushButton {{
                background: {styles.SURFACE};
                border: 1px solid {styles.LINE};
                border-radius: 6px;
                padding: 4px 10px;
                color: {styles.TEXT};
                font-size: 8.5pt;
            }}
            QPushButton:hover {{
                background: {styles.RAISED};
                border-color: {styles.ACCENT};
            }}
            QPushButton#btnDone {{
                background: {styles.ACCENT};
                color: {styles.INK};
                font-weight: 600;
                border-radius: 12px;
                padding: 4px 12px;
            }}
            QPushButton#btnDone:hover {{
                background: {styles.ACCENT_HOVER};
            }}
            QPushButton#btnSmall {{
                border-radius: 10px;
                padding: 2px 8px;
                font-size: 8pt;
            }}
            QPushButton#btnIcon {{
                background: transparent;
                border: none;
                font-size: 10pt;
                color: {styles.MUTED};
                padding: 2px 4px;
            }}
            QPushButton#btnIcon:hover {{
                color: {styles.TEXT};
            }}
            QPushButton#btnStop {{
                background: #4a1515;
                color: #ff6b6b;
                border: 1px solid #772222;
                border-radius: 6px;
                padding: 3px 8px;
                font-size: 8.5pt;
                font-weight: 600;
            }}
            QPushButton#btnStop:hover {{
                background: #6a1a1a;
                border-color: #ff6b6b;
            }}
            QPushButton#btnResume {{
                background: #2563eb;
                color: #ffffff;
                border-radius: 6px;
                padding: 3px 10px;
                font-size: 8.5pt;
                font-weight: 600;
            }}
            QPushButton#btnResume:hover {{
                background: #1d4ed8;
            }}
            QLabel#speakingBadge {{
                color: #38bdf8;
                font-weight: 600;
                font-size: 8.5pt;
            }}
            QLabel#pausedLabel {{
                color: #fbbf24;
                font-weight: 600;
                font-size: 9pt;
            }}
            QTextBrowser#overlayResponse {{
                background: transparent;
                border: none;
                color: {styles.TEXT};
                font-size: 9pt;
            }}
        """)

    # ------------------------------------------------------------------ state
    def set_continuous_mode(self, enabled: bool) -> None:
        self.continuous_mode = enabled
        for widget in (
            self.btn_pause_rec,
            self.btn_stop_rec,
            self.btn_stop_proc,
            self.btn_pause_resp,
            self.btn_stop_resp,
        ):
            widget.setVisible(enabled)

    def show_listening(self, push_to_talk: bool = False) -> None:
        """Switch to listening pill with live audio waveform."""
        self._dismiss_timer.stop()
        self.listening_label.setText("Listening (release to send)…" if push_to_talk else "Listening…")
        self.stack.setCurrentWidget(self.page_listening)
        self.level_meter.set_active(True)
        self.setMinimumWidth(340)
        self.setMaximumWidth(480)
        self.setMaximumHeight(70)
        self.adjustSize()
        self._present()

    def show_processing(self, message: str = "Thinking…") -> None:
        """Switch to compact thinking/transcribing status."""
        self._dismiss_timer.stop()
        self.level_meter.set_active(False)
        self.proc_label.setText(message)
        self.stack.setCurrentWidget(self.page_processing)
        self.setMinimumWidth(260)
        self.setMaximumWidth(360)
        self.setMaximumHeight(64)
        self.adjustSize()
        self._present()

    def show_paused(self) -> None:
        """Switch to paused state (microphone suspended)."""
        self._dismiss_timer.stop()
        self.level_meter.set_active(False)
        self.stack.setCurrentWidget(self.page_paused)
        self.setMinimumWidth(300)
        self.setMaximumWidth(420)
        self.setMaximumHeight(64)
        self.adjustSize()
        self._present()

    def show_response(self, text: str) -> None:
        """Expand to show response."""
        self.level_meter.set_active(False)
        self.response_text.setMarkdown(text)
        self.stack.setCurrentWidget(self.page_response)
        self.setMinimumWidth(440)
        self.setMaximumWidth(580)
        self.setMaximumHeight(260)
        self.adjustSize()
        self._present()
        if not self.continuous_mode:
            self._dismiss_timer.start()

    def show_error(self, message: str) -> None:
        """Show a small non-intrusive error notification."""
        self.level_meter.set_active(False)
        self.err_label.setText(message)
        self.stack.setCurrentWidget(self.page_error)
        self.setMinimumWidth(280)
        self.setMaximumWidth(440)
        self.setMaximumHeight(72)
        self.adjustSize()
        self._present()
        if not self.continuous_mode:
            self._dismiss_timer.start()

    def set_level(self, level: float) -> None:
        """Feed microphone volume to the live waveform."""
        if self.stack.currentWidget() is self.page_listening:
            self.level_meter.set_level(level)

    def set_speaking(self, speaking: bool) -> None:
        self._is_speaking = speaking
        self.btn_tts.setText("🔊" if speaking else "🔇")
        self.btn_tts.setToolTip("Stop reading aloud" if speaking else "Speech muted")
        if hasattr(self, "speaking_indicator"):
            self.speaking_indicator.setVisible(speaking)
            if speaking:
                self.speaking_indicator.setText("🔊 Speaking…")
            else:
                self.speaking_indicator.setText("")
        if speaking:
            self._dismiss_timer.stop()
        else:
            if not self.continuous_mode and self.stack.currentWidget() is self.page_response:
                self._dismiss_timer.start()

    # ------------------------------------------------------------ positioning
    def _reposition(self) -> None:
        """Position the pill at the bottom-center of the active screen."""
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        w = self.width()
        h = self.height()
        x = geo.left() + (geo.width() - w) // 2
        y = geo.bottom() - h - 36
        self.move(x, y)

    def _present(self) -> None:
        self._closing = False
        self._reposition()
        if not self.isVisible():
            self.setWindowOpacity(0.0)
            self.show()
        self._fade.stop()
        self._fade.setStartValue(self.windowOpacity())
        self._fade.setEndValue(1.0)
        self._fade.start()

    def dismiss(self) -> None:
        """Fade out and hide the overlay."""
        if not self.isVisible() or self._closing:
            return
        self._closing = True
        self._dismiss_timer.stop()
        self.level_meter.set_active(False)
        self._fade.stop()
        self._fade.setStartValue(self.windowOpacity())
        self._fade.setEndValue(0.0)
        self._fade.start()

    def _on_fade_finished(self) -> None:
        if self._closing:
            self.hide()
            self._closing = False
            self.setWindowOpacity(1.0)
            self.dismissed.emit()

    # Pause auto-dismiss if user moves mouse over the response
    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self._dismiss_timer.stop()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        if not self.continuous_mode and not self._is_speaking and self.stack.currentWidget() is self.page_response:
            self._dismiss_timer.start()
        super().leaveEvent(event)