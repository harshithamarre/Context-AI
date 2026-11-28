"""Settings dialog. Returns an updated ``Settings`` object; never shows the API key."""

from __future__ import annotations

import logging
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.hotkey import parse_hotkey
from app.settings import CAPTURE_MODE_LABELS, CAPTURE_MODES, DEFAULT_MODEL, EnvConfig, Settings, WHISPER_DEVICES, WHISPER_MODELS
from core.audio_recorder import MicrophoneError, list_input_devices

log = logging.getLogger(__name__)


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, env: EnvConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("ContextAI settings")
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
        self.setMinimumWidth(520)
        self._original = settings
        self._env = env
        self.result_settings: Optional[Settings] = None

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # ---- Activation & capture
        box = QGroupBox("Activation and screen capture")
        form = QFormLayout(box)
        self.hotkey_edit = QLineEdit(settings.hotkey)
        self.hotkey_edit.setPlaceholderText("ctrl+shift+space")
        hotkey_hint = QLabel("Modifiers: ctrl, shift, alt, win. Example: ctrl+alt+a")
        hotkey_hint.setObjectName("muted")
        form.addRow("Keyboard shortcut", self.hotkey_edit)
        form.addRow("", hotkey_hint)
        self.hold_to_talk_box = QCheckBox("Activate only while holding shortcut (Push-to-Talk; ignore taps)")
        self.hold_to_talk_box.setChecked(settings.hold_to_talk)
        form.addRow("", self.hold_to_talk_box)
        self.capture_combo = QComboBox()
        for mode in CAPTURE_MODES:
            self.capture_combo.addItem(CAPTURE_MODE_LABELS[mode], mode)
        self.capture_combo.setCurrentIndex(max(0, CAPTURE_MODES.index(settings.capture_mode)))
        form.addRow("Capture", self.capture_combo)
        self.max_side_spin = QSpinBox()
        self.max_side_spin.setRange(640, 4096)
        self.max_side_spin.setSingleStep(100)
        self.max_side_spin.setSuffix(" px")
        self.max_side_spin.setValue(settings.max_image_side)
        form.addRow("Largest screenshot edge", self.max_side_spin)
        self.followup_screen_box = QCheckBox("Keep sending the screenshot with follow-up questions")
        self.followup_screen_box.setChecked(settings.attach_screen_to_followups)
        form.addRow("", self.followup_screen_box)
        self.auto_listen_box = QCheckBox("Start listening right after capturing the screen")
        self.auto_listen_box.setChecked(settings.auto_listen)
        form.addRow("", self.auto_listen_box)

        # ---- Screen awareness
        self.awareness_box = QCheckBox("Enable continuous screen awareness (detect scrolling/page changes)")
        self.awareness_box.setChecked(settings.screen_awareness_enabled)
        form.addRow("", self.awareness_box)
        self.awareness_interval_spin = QDoubleSpinBox()
        self.awareness_interval_spin.setRange(0.5, 10.0)
        self.awareness_interval_spin.setSingleStep(0.5)
        self.awareness_interval_spin.setSuffix(" s")
        self.awareness_interval_spin.setValue(settings.screen_awareness_interval)
        form.addRow("Awareness check interval", self.awareness_interval_spin)
        self.excluded_windows_edit = QLineEdit(", ".join(settings.excluded_windows))
        self.excluded_windows_edit.setPlaceholderText("*password*, *keepass*, *bitwarden*, *incognito*")
        form.addRow("Excluded windows (wildcards)", self.excluded_windows_edit)
        layout.addWidget(box)

        # ---- Voice input
        box = QGroupBox("Voice input")
        form = QFormLayout(box)
        self.mic_combo = QComboBox()
        self.mic_combo.addItem("System default", "")
        try:
            for device in list_input_devices():
                label = device.name + ("  (default)" if device.is_default else "")
                self.mic_combo.addItem(label, device.name)
        except MicrophoneError as exc:
            self.mic_combo.addItem("(could not list microphones)", "")
            self.mic_combo.setToolTip(str(exc))
        index = self.mic_combo.findData(settings.input_device)
        if index < 0 and settings.input_device:
            self.mic_combo.addItem(f"{settings.input_device} (not connected)", settings.input_device)
            index = self.mic_combo.count() - 1
        self.mic_combo.setCurrentIndex(max(0, index))
        form.addRow("Microphone", self.mic_combo)
        self.model_combo = QComboBox()
        for name in WHISPER_MODELS:
            self.model_combo.addItem(name)
        self.model_combo.setCurrentText(settings.whisper_model)
        form.addRow("Speech model", self.model_combo)
        note = QLabel("Larger models are more accurate but slower. The first use downloads the model.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        form.addRow("", note)
        self.device_combo = QComboBox()
        for name in WHISPER_DEVICES:
            self.device_combo.addItem(name)
        self.device_combo.setCurrentText(settings.whisper_device)
        form.addRow("Run speech model on", self.device_combo)
        self.silence_spin = QDoubleSpinBox()
        self.silence_spin.setRange(0.5, 5.0)
        self.silence_spin.setSingleStep(0.1)
        self.silence_spin.setSuffix(" s")
        self.silence_spin.setValue(settings.silence_seconds)
        form.addRow("Stop after silence of", self.silence_spin)
        self.auto_send_box = QCheckBox("Send the recognised text automatically after a short pause")
        self.auto_send_box.setChecked(settings.auto_send_transcript)
        form.addRow("", self.auto_send_box)
        self.earcon_box = QCheckBox("Play a short sound when the microphone opens and closes")
        self.earcon_box.setChecked(settings.earcons)
        form.addRow("", self.earcon_box)
        self.preload_box = QCheckBox("Load the speech model at startup")
        self.preload_box.setChecked(settings.preload_speech_model)
        form.addRow("", self.preload_box)
        layout.addWidget(box)

        # ---- AI
        box = QGroupBox("AI model")
        form = QFormLayout(box)
        self.model_edit = QLineEdit(settings.model_override)
        self.model_edit.setPlaceholderText(f"{env.model or DEFAULT_MODEL}  (from GEMINI_MODEL / default)")
        form.addRow("Gemini model", self.model_edit)
        key_text = "Configured in .env (hidden)" if env.has_api_key else "Not set. Add GEMINI_API_KEY to your .env file"
        key_label = QLabel(key_text)
        key_label.setObjectName("muted")
        form.addRow("API key", key_label)
        self.history_spin = QSpinBox()
        self.history_spin.setRange(0, 40)
        self.history_spin.setValue(settings.history_turns)
        form.addRow("Remember last", self.history_spin)
        self.history_spin.setSuffix(" exchanges")
        layout.addWidget(box)

        # ---- Voice output
        box = QGroupBox("Voice responses")
        form = QFormLayout(box)
        self.speak_box = QCheckBox("Read answers aloud")
        self.speak_box.setChecked(settings.speak_responses)
        form.addRow("", self.speak_box)
        self.rate_slider = QSlider(Qt.Orientation.Horizontal)
        self.rate_slider.setRange(80, 320)
        self.rate_slider.setValue(settings.tts_rate)
        form.addRow("Speed", self.rate_slider)
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(int(settings.tts_volume * 100))
        form.addRow("Volume", self.volume_slider)
        layout.addWidget(box)

        # ---- Privacy
        box = QGroupBox("Privacy")
        form = QFormLayout(box)
        self.save_box = QCheckBox("Save screenshots and recordings to disk (for debugging)")
        self.save_box.setChecked(settings.save_captures)
        warn = QLabel("Off by default. Screenshots and audio are otherwise kept in memory only.")
        warn.setObjectName("muted")
        warn.setWordWrap(True)
        form.addRow("", self.save_box)
        form.addRow("", warn)
        layout.addWidget(box)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_accept(self) -> None:
        try:
            parse_hotkey(self.hotkey_edit.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Keyboard shortcut", str(exc))
            self.hotkey_edit.setFocus()
            return
        s = self._original.copy()
        s.hotkey = self.hotkey_edit.text().strip().lower()
        s.hold_to_talk = self.hold_to_talk_box.isChecked()
        s.capture_mode = self.capture_combo.currentData()
        s.max_image_side = self.max_side_spin.value()
        s.attach_screen_to_followups = self.followup_screen_box.isChecked()
        s.auto_listen = self.auto_listen_box.isChecked()
        s.screen_awareness_enabled = self.awareness_box.isChecked()
        s.screen_awareness_interval = self.awareness_interval_spin.value()
        s.excluded_windows = [x.strip() for x in self.excluded_windows_edit.text().split(",") if x.strip()]
        s.input_device = self.mic_combo.currentData() or ""
        s.whisper_model = self.model_combo.currentText()
        s.whisper_device = self.device_combo.currentText()
        s.silence_seconds = self.silence_spin.value()
        s.auto_send_transcript = self.auto_send_box.isChecked()
        s.earcons = self.earcon_box.isChecked()
        s.preload_speech_model = self.preload_box.isChecked()
        s.model_override = self.model_edit.text().strip()
        s.history_turns = self.history_spin.value()
        s.speak_responses = self.speak_box.isChecked()
        s.tts_rate = self.rate_slider.value()
        s.tts_volume = self.volume_slider.value() / 100
        s.save_captures = self.save_box.isChecked()
        self.result_settings = s.validate()
        self.accept()