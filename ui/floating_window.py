"""The floating assistant window (PySide6).

This widget is *dumb on purpose*: it displays state and emits signals. All
behaviour (capturing, recording, calling the AI) lives in ``app/application.py``.

Key behaviours
  * frameless, rounded, always-on-top, resizable (size grip), draggable header
  * shown without stealing focus from the application you are working in
  * excluded from screen capture on Windows 10 2004+ (``WDA_EXCLUDEFROMCAPTURE``)
  * fade in / out
"""

from __future__ import annotations

import logging
import sys
from typing import Optional

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QRect, QTimer, Qt, Signal
from PySide6.QtGui import QCursor, QGuiApplication, QImage, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSizeGrip,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core.state import AssistantState
from ui import styles
from ui.components.level_meter import LevelMeter

log = logging.getLogger(__name__)

WDA_EXCLUDEFROMCAPTURE = 0x11
_MD_SPECIAL = "\\`*_{}[]<>#+!|"


def escape_markdown(text: str) -> str:
    return "".join("\\" + ch if ch in _MD_SPECIAL else ch for ch in text)


class DragHeader(QWidget):
    """Header strip that moves the whole window when dragged."""

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self.window().windowHandle()
            if handle is not None:
                handle.startSystemMove()
                event.accept()
                return
        super().mousePressEvent(event)


class FloatingWindow(QWidget):
    # user intent signals (handled by the controller)
    submitted = Signal(str)
    mic_clicked = Signal()
    cancel_clicked = Signal()
    stop_speaking_clicked = Signal()
    recapture_clicked = Signal()
    region_clicked = Signal()
    settings_clicked = Signal()
    new_chat_clicked = Signal()
    voice_toggled = Signal(bool)
    awareness_toggled = Signal(bool)
    awareness_pause_toggled = Signal()
    dismissed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("floatingRoot")
        self.setWindowTitle("ContextAI")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMinimumSize(400, 380)
        self.resize(480, 620)

        # Ensure valid font point sizes on the window
        font = self.font()
        if font.pointSize() <= 0:
            font.setPointSize(10)
            self.setFont(font)

        self._state = AssistantState.IDLE
        self._messages: list[tuple[str, str]] = []
        self._last_answer = ""
        self._saved_geometry: Optional[QRect] = None
        self._capture_excluded = False
        self._closing = False
        self._hotkey_hint = "Ctrl+Shift+Space"

        self._countdown_ms = 0
        self._countdown_timer = QTimer(self)
        self._countdown_timer.setInterval(100)
        self._countdown_timer.timeout.connect(self._tick_countdown)

        self._build_ui()
        self._fade = QPropertyAnimation(self, b"windowOpacity", self)
        self._fade.setDuration(140)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade.finished.connect(self._on_fade_finished)
        self.set_state(AssistantState.IDLE)
        self._render()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 28)
        self.card = QFrame(self)
        self.card.setObjectName("card")
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(20)
        shadow.setOffset(0, 4)
        shadow.setColor(Qt.GlobalColor.black)
        self.card.setGraphicsEffect(shadow)
        outer.addWidget(self.card)

        root = QVBoxLayout(self.card)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(9)

        # --- header
        self.header = DragHeader()
        head = QHBoxLayout(self.header)
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(6)
        self.status_dot = QLabel("●")
        self.title_label = QLabel("ContextAI")
        self.title_label.setObjectName("title")
        self.status_label = QLabel("Ready")
        self.status_label.setObjectName("status")
        head.addWidget(self.status_dot)
        head.addWidget(self.title_label)
        head.addWidget(self.status_label)
        head.addStretch(1)
        self.voice_button = self._icon_button("🔊", "Read answers aloud", checkable=True)
        self.voice_button.toggled.connect(self._on_voice_toggled)
        self.new_chat_button = self._icon_button("＋", "Start a new conversation")
        self.new_chat_button.clicked.connect(self.new_chat_clicked)
        self.settings_button = self._icon_button("⚙", "Settings")
        self.settings_button.clicked.connect(self.settings_clicked)
        self.close_button = self._icon_button("✕", "Close (Esc)")
        self.close_button.clicked.connect(self.dismiss)
        for button in (self.voice_button, self.new_chat_button, self.settings_button, self.close_button):
            head.addWidget(button)
        root.addWidget(self.header)

        # --- screen context row
        self.context_row = QFrame()
        self.context_row.setObjectName("contextRow")
        ctx = QHBoxLayout(self.context_row)
        ctx.setContentsMargins(8, 8, 8, 8)
        ctx.setSpacing(10)
        self.thumb = QLabel("No screen\ncaptured")
        self.thumb.setObjectName("thumb")
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb.setFixedSize(112, 64)
        ctx.addWidget(self.thumb)
        ctx_text = QVBoxLayout()
        ctx_text.setSpacing(3)
        self.observing_label = QLabel("Observing: Desktop")
        self.observing_label.setObjectName("observingLabel")
        self.observing_label.setWordWrap(True)
        ctx_text.addWidget(self.observing_label)
        self.capture_caption = QLabel("No screen captured yet")
        self.capture_caption.setObjectName("caption")
        self.capture_caption.setWordWrap(True)
        privacy = QLabel("Sent to Gemini with your question. Not saved to disk.")
        privacy.setObjectName("muted")
        privacy.setWordWrap(True)
        self.privacy_label = privacy
        ctx_text.addWidget(self.capture_caption)
        ctx_text.addWidget(privacy)
        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.recapture_button = QPushButton("Recapture")
        self.recapture_button.setToolTip("Take a fresh screenshot of the active monitor")
        self.recapture_button.clicked.connect(self.recapture_clicked)
        self.region_button = QPushButton("Select region")
        self.region_button.setToolTip("Drag a box around just the part of the screen you mean")
        self.region_button.clicked.connect(self.region_clicked)
        buttons.addWidget(self.recapture_button)
        buttons.addWidget(self.region_button)
        buttons.addStretch(1)
        ctx_text.addLayout(buttons)
        self.use_screen_box = QCheckBox("Include screen")
        self.use_screen_box.setChecked(True)
        ctx_text.addWidget(self.use_screen_box)

        awareness_row = QHBoxLayout()
        awareness_row.setSpacing(6)
        self.awareness_box = QCheckBox("Continuous awareness")
        self.awareness_box.setToolTip("Automatically update screen context when scrolling or switching windows")
        self.awareness_box.toggled.connect(self.awareness_toggled)
        self.awareness_pause_btn = QPushButton("Pause")
        self.awareness_pause_btn.setToolTip("Pause or resume background screen monitoring")
        self.awareness_pause_btn.clicked.connect(self.awareness_pause_toggled)
        self.awareness_pause_btn.hide()
        self.awareness_status_label = QLabel("Off")
        self.awareness_status_label.setObjectName("muted")
        awareness_row.addWidget(self.awareness_box)
        awareness_row.addWidget(self.awareness_pause_btn)
        awareness_row.addWidget(self.awareness_status_label)
        awareness_row.addStretch(1)
        ctx_text.addLayout(awareness_row)

        ctx.addLayout(ctx_text, 1)
        root.addWidget(self.context_row)

        # --- listening row
        self.listen_row = QFrame()
        self.listen_row.setObjectName("listenRow")
        lay = QVBoxLayout(self.listen_row)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(2)
        self.level_meter = LevelMeter()
        self.listen_caption = QLabel("Microphone is on. Ask your question; it stops after a pause.")
        self.listen_caption.setObjectName("muted")
        self.listen_caption.setWordWrap(True)
        lay.addWidget(self.level_meter)
        lay.addWidget(self.listen_caption)
        root.addWidget(self.listen_row)

        # --- busy bar
        self.busy_bar = QProgressBar()
        self.busy_bar.setObjectName("busyBar")
        self.busy_bar.setRange(0, 0)
        self.busy_bar.setTextVisible(False)
        self.busy_bar.setFixedHeight(3)
        root.addWidget(self.busy_bar)

        # --- response
        self.response = QTextBrowser()
        self.response.setObjectName("response")
        self.response.setOpenExternalLinks(True)
        resp_font = self.response.font()
        if resp_font.pointSize() <= 0:
            resp_font.setPointSize(10)
            self.response.setFont(resp_font)
        doc = self.response.document()
        doc_font = doc.defaultFont()
        if doc_font.pointSize() <= 0:
            doc_font.setPointSize(10)
            doc.setDefaultFont(doc_font)
        doc.setDefaultStyleSheet(styles.RESPONSE_DOCUMENT_CSS)
        root.addWidget(self.response, 1)

        self.error_label = QLabel()
        self.error_label.setObjectName("errorLabel")
        self.error_label.setWordWrap(True)
        self.error_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.error_label.hide()
        root.addWidget(self.error_label)

        # --- action row
        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.copy_button = QPushButton("Copy answer")
        self.copy_button.clicked.connect(self.copy_last_answer)
        self.stop_speaking_button = QPushButton("Stop speaking")
        self.stop_speaking_button.clicked.connect(self.stop_speaking_clicked)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("danger")
        self.cancel_button.clicked.connect(self.cancel_clicked)
        actions.addWidget(self.copy_button)
        actions.addWidget(self.stop_speaking_button)
        actions.addStretch(1)
        actions.addWidget(self.cancel_button)
        root.addLayout(actions)

        # --- input row
        self.hint_label = QLabel("")
        self.hint_label.setObjectName("hint")
        self.hint_label.hide()
        root.addWidget(self.hint_label)

        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        self.mic_button = QPushButton("🎤")
        self.mic_button.setObjectName("micButton")
        self.mic_button.setToolTip("Start listening / stop and send")
        self.mic_button.clicked.connect(self.mic_clicked)
        self.input = QLineEdit()
        self.input.setPlaceholderText("Type a question, or click the microphone")
        self.input.returnPressed.connect(self._send)
        self.input.textEdited.connect(self._on_text_edited)
        self.send_button = QPushButton("Send")
        self.send_button.setObjectName("primary")
        self.send_button.clicked.connect(self._send)
        input_row.addWidget(self.mic_button)
        input_row.addWidget(self.input, 1)
        input_row.addWidget(self.send_button)
        root.addLayout(input_row)

        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addStretch(1)
        grip_row.addWidget(QSizeGrip(self.card))
        root.addLayout(grip_row)

    @staticmethod
    def _icon_button(text: str, tooltip: str, checkable: bool = False) -> QToolButton:
        button = QToolButton()
        button.setObjectName("iconButton")
        button.setText(text)
        button.setToolTip(tooltip)
        button.setCheckable(checkable)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        return button

    # ----------------------------------------------------- public: display
    @property
    def capture_excluded(self) -> bool:
        """True if the OS hides this window from screen captures."""
        return self._capture_excluded

    @property
    def last_answer(self) -> str:
        return self._last_answer

    @property
    def is_closing(self) -> bool:
        return self._closing

    @property
    def use_screen(self) -> bool:
        return self.use_screen_box.isChecked()

    @property
    def state(self) -> AssistantState:
        return self._state

    def set_hotkey_hint(self, text: str) -> None:
        self._hotkey_hint = text
        self._render()

    def set_voice_enabled(self, enabled: bool) -> None:
        self.voice_button.blockSignals(True)
        self.voice_button.setChecked(enabled)
        self.voice_button.setText("🔊" if enabled else "🔇")
        self.voice_button.blockSignals(False)

    def set_state(self, state: AssistantState) -> None:
        self._state = state
        color = styles.STATE_COLORS.get(state.value, styles.ACCENT)
        self.status_dot.setStyleSheet(f"color: {color}; font-size: 8.5pt;")
        self.status_label.setText(state.label)
        listening = state is AssistantState.LISTENING
        self.listen_row.setVisible(listening)
        self.level_meter.set_active(listening)
        self.busy_bar.setVisible(state.busy)
        self.mic_button.setProperty("listening", listening)
        self.mic_button.setText("■" if listening else "🎤")
        self.mic_button.setToolTip("Stop and send" if listening else "Start listening")
        self.mic_button.style().unpolish(self.mic_button)
        self.mic_button.style().polish(self.mic_button)
        self.mic_button.setEnabled(state not in (AssistantState.CAPTURING, AssistantState.TRANSCRIBING, AssistantState.THINKING))
        self.cancel_button.setVisible(
            state in (AssistantState.LISTENING, AssistantState.TRANSCRIBING, AssistantState.THINKING, AssistantState.CAPTURING)
        )
        self.stop_speaking_button.setVisible(state is AssistantState.SPEAKING)
        thinking = state in (AssistantState.THINKING, AssistantState.TRANSCRIBING, AssistantState.CAPTURING)
        self.send_button.setEnabled(not thinking)
        self.recapture_button.setEnabled(state is not AssistantState.CAPTURING)
        self.region_button.setEnabled(state is not AssistantState.CAPTURING)

    def set_status(self, text: str) -> None:
        """Override the status text next to the title (e.g. 'Loading speech model...')."""
        self.status_label.setText(text)

    def set_awareness_state(self, enabled: bool, paused: bool = False, status: str = "") -> None:
        self.awareness_box.blockSignals(True)
        self.awareness_box.setChecked(enabled)
        self.awareness_box.blockSignals(False)
        self.awareness_pause_btn.setVisible(enabled)
        self.awareness_pause_btn.setText("Resume" if paused else "Pause")
        text = status or ("Paused" if paused else ("Active" if enabled else "Off"))
        self.awareness_status_label.setText(text)

    def set_awareness_status(self, text: str) -> None:
        self.awareness_status_label.setText(text)

    def set_observing_target(self, text: str) -> None:
        self.observing_label.setText(f"Observing: {text}")

    def set_level(self, level: float) -> None:
        self.level_meter.set_level(level)

    def set_capture_active(self, active: bool) -> None:
        """Visible indicator while the screen is being grabbed."""
        if active:
            self.capture_caption.setText("● Capturing your screen…")
            self.capture_caption.setStyleSheet(f"color: {styles.REC};")
            self.thumb.setStyleSheet(f"border: 2px solid {styles.REC};")
        else:
            self.capture_caption.setStyleSheet("")
            self.thumb.setStyleSheet("")

    def set_screenshot(self, image: Optional[QImage], caption: str = "") -> None:
        self.set_capture_active(False)
        if image is None or image.isNull():
            self.thumb.setPixmap(QPixmap())
            self.thumb.setText("No screen\ncaptured")
            self.capture_caption.setText("No screen captured yet")
            return
        pixmap = QPixmap.fromImage(image).scaled(
            self.thumb.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.thumb.setPixmap(pixmap)
        self.capture_caption.setText(f"Screen captured: {caption}")
        self.capture_caption.setStyleSheet(f"color: {styles.OK};")

    def set_transcript(self, text: str, auto_send_ms: int = 0) -> None:
        """Show recognised speech in the editable box; optionally auto-send."""
        self.input.setText(text)
        self.input.setFocus()
        self.input.setCursorPosition(len(text))
        if auto_send_ms > 0:
            self._countdown_ms = auto_send_ms
            self._update_countdown_hint()
            self.hint_label.show()
            self._countdown_timer.start()
        else:
            self._show_hint("Heard you. Edit if needed, then press Enter to send.")

    def clear_input(self) -> None:
        self._stop_countdown()
        self.input.clear()
        self.hint_label.hide()

    def add_user_message(self, text: str) -> None:
        self._messages.append(("user", text))
        self._render()

    def add_assistant_message(self, text: str) -> None:
        self._messages.append(("assistant", text))
        self._last_answer = text
        self.error_label.hide()
        self._render()

    def retract_last_user_message(self) -> None:
        """Remove the last question from the log (used when a request fails)."""
        if self._messages and self._messages[-1][0] == "user":
            self._messages.pop()
            self._render()

    def clear_messages(self) -> None:
        """Clear the dialogue but keep the screenshot thumbnail."""
        self._messages.clear()
        self._last_answer = ""
        self.error_label.hide()
        self._render()

    def show_error(self, text: str) -> None:
        self.error_label.setText(text)
        self.error_label.show()

    def clear_error(self) -> None:
        self.error_label.hide()

    def clear_conversation(self) -> None:
        self._messages.clear()
        self._last_answer = ""
        self.error_label.hide()
        self.clear_input()
        self.set_screenshot(None)
        self._render()

    def copy_last_answer(self) -> None:
        if self._last_answer:
            QGuiApplication.clipboard().setText(self._last_answer)
            self._show_hint("Answer copied to the clipboard.", timeout_ms=2500)

    # ------------------------------------------------------------ rendering
    @property
    def has_messages(self) -> bool:
        return bool(self._messages)

    def _render(self) -> None:
        parts: list[str] = []
        for role, text in self._messages:
            if role == "user":
                parts.append("> **You:** " + escape_markdown(text).replace("\n", "  \n> "))
            else:
                parts.append(text)
        if parts:
            self.response.setMarkdown("\n\n---\n\n".join(parts))
        else:
            self.response.setMarkdown(
                f"### Hi! I'm ContextAI. What can I help you with?\n\n"
                f"Press **{self._hotkey_hint}** on any screen or click the microphone to ask about PDFs, code, docs, or concepts.\n\n"
                "**Try asking:**\n"
                "- *Explain deep learning in simple terms*\n"
                "- *What is this error in my Python code?*\n"
                "- *Explain convolutional neural networks*\n"
                "- *What is natural language processing?*\n"
                "- *Summarise this document or diagram*"
            )
        bar = self.response.verticalScrollBar()
        bar.setValue(bar.maximum() if parts else 0)
        self.copy_button.setEnabled(bool(self._last_answer))

    def _show_hint(self, text: str, timeout_ms: int = 0) -> None:
        self.hint_label.setText(text)
        self.hint_label.show()
        if timeout_ms:
            QTimer.singleShot(timeout_ms, self._hide_hint_if_idle)

    def _hide_hint_if_idle(self) -> None:
        if not self._countdown_timer.isActive():
            self.hint_label.hide()

    # ------------------------------------------------------- send / countdown
    def _on_voice_toggled(self, checked: bool) -> None:
        self.voice_button.setText("🔊" if checked else "🔇")
        self.voice_toggled.emit(checked)

    def _send(self) -> None:
        text = self.input.text().strip()
        self._stop_countdown()
        self.hint_label.hide()
        if not text or not self.send_button.isEnabled():
            return
        self.input.clear()
        self.submitted.emit(text)

    def _on_text_edited(self, _text: str) -> None:
        if self._countdown_timer.isActive():
            self._stop_countdown()
            self._show_hint("Edited. Press Enter to send.")

    def _tick_countdown(self) -> None:
        self._countdown_ms -= self._countdown_timer.interval()
        if self._countdown_ms <= 0:
            self._send()
        else:
            self._update_countdown_hint()

    def _update_countdown_hint(self) -> None:
        seconds = max(self._countdown_ms, 0) / 1000
        self.hint_label.setText(
            f"Sending in {seconds:.1f}s. Edit the text to change it, or press Esc to stop."
        )

    def _stop_countdown(self) -> bool:
        was_active = self._countdown_timer.isActive()
        self._countdown_timer.stop()
        return was_active

    # ---------------------------------------------------------- show / hide
    def present(self) -> None:
        """Show with a fade-in, without taking focus from the active application."""
        self._closing = False
        if not self.isVisible():
            self._place()
            self.setWindowOpacity(0.0)
            self.show()
            self._apply_capture_exclusion()
        self._fade.stop()
        self._fade.setStartValue(self.windowOpacity())
        self._fade.setEndValue(1.0)
        self._fade.start()
        self.raise_()

    def dismiss(self) -> None:
        """User closed the window (X / Esc): fade out, hide, end the session."""
        if not self.isVisible() or self._closing:
            return
        self._closing = True
        self._stop_countdown()
        self._saved_geometry = self.geometry()
        self.dismissed.emit()
        self._fade.stop()
        self._fade.setStartValue(self.windowOpacity())
        self._fade.setEndValue(0.0)
        self._fade.start()

    def _on_fade_finished(self) -> None:
        if self._closing:
            self.hide()
            self._closing = False
            self.setWindowOpacity(1.0)

    def hide_for_capture(self) -> None:
        """Instantly hide (fallback when the OS cannot exclude us from captures)."""
        self._fade.stop()
        self.hide()

    def restore_after_capture(self) -> None:
        self.setWindowOpacity(1.0)
        self.show()
        self._apply_capture_exclusion()

    def _place(self) -> None:
        if self._saved_geometry is not None:
            for screen in QGuiApplication.screens():
                if screen.availableGeometry().contains(self._saved_geometry.center()):
                    self.setGeometry(self._saved_geometry)
                    return
        screen = QGuiApplication.screenAt(QCursor.pos()) or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        margin = 20
        self.move(area.right() - self.width() - margin, area.bottom() - self.height() - margin)

    def _apply_capture_exclusion(self) -> None:
        if sys.platform != "win32":
            self._capture_excluded = False
            return
        try:
            import ctypes

            hwnd = int(self.winId())
            ok = ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
            self._capture_excluded = bool(ok)
            if not ok:
                log.info("Capture exclusion unavailable; will hide the window while capturing")
        except Exception:  # pragma: no cover - defensive
            self._capture_excluded = False

    # -------------------------------------------------------------- events
    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            if self._stop_countdown():
                self._show_hint("Auto-send stopped. Press Enter to send.")
            elif self._state in (AssistantState.LISTENING, AssistantState.TRANSCRIBING, AssistantState.THINKING):
                self.cancel_clicked.emit()
            elif self._state is AssistantState.SPEAKING:
                self.stop_speaking_clicked.emit()
            else:
                self.dismiss()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        event.ignore()
        self.dismiss()
