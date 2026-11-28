import pytest
from PIL import Image

from core.state import AssistantState
from tests.conftest import wait_until
from ui.components.image_utils import pil_to_qimage
from ui.floating_window import FloatingWindow, escape_markdown


@pytest.fixture
def window(qapp):
    from ui.styles import APP_STYLESHEET

    qapp.setStyleSheet(APP_STYLESHEET)
    w = FloatingWindow()
    yield w
    w.hide()


def test_window_has_required_controls(window):
    assert window.mic_button and window.input and window.send_button and window.copy_button
    assert window.cancel_button and window.close_button and window.voice_button and window.response


def test_window_flags_are_floating_and_on_top(window):
    from PySide6.QtCore import Qt

    flags = window.windowFlags()
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.FramelessWindowHint


def test_states_toggle_indicators(window):
    window.show()
    window.set_state(AssistantState.LISTENING)
    assert window.listen_row.isVisible() and window.cancel_button.isVisible() and window.mic_button.text() == "■"
    window.set_state(AssistantState.THINKING)
    assert window.busy_bar.isVisible() and not window.listen_row.isVisible()
    assert not window.send_button.isEnabled()
    window.set_state(AssistantState.SPEAKING)
    assert window.stop_speaking_button.isVisible()
    window.set_state(AssistantState.IDLE)
    assert not window.busy_bar.isVisible() and not window.cancel_button.isVisible() and window.mic_button.text() != "■"


def test_messages_render_and_copy(window, qapp):
    window.add_user_message("What is *2+2*?")
    window.add_assistant_message("**4**\n\n1. add\n2. done")
    html = window.response.toPlainText()
    assert "You:" in html and "4" in html and "add" in html
    window.copy_last_answer()
    assert qapp.clipboard().text() == "**4**\n\n1. add\n2. done"
    window.retract_last_user_message()  # last is assistant -> no-op
    assert "You:" in window.response.toPlainText()


def test_submit_by_enter_and_button(window):
    seen = []
    window.submitted.connect(seen.append)
    window.input.setText("  hello  ")
    window.send_button.click()
    window.input.setText("again")
    window.input.returnPressed.emit()
    assert seen == ["hello", "again"] and window.input.text() == ""


def test_transcript_auto_sends_after_countdown(window):
    seen = []
    window.submitted.connect(seen.append)
    window.set_transcript("explain this", auto_send_ms=300)
    assert window.input.text() == "explain this" and window.hint_label.isVisibleTo(window)
    assert wait_until(lambda: seen == ["explain this"], timeout=3)


def test_editing_transcript_cancels_auto_send(window):
    seen = []
    window.submitted.connect(seen.append)
    window.set_transcript("explain this", auto_send_ms=400)
    window.input.textEdited.emit("explain that")  # what typing does
    wait_until(lambda: False, timeout=0.8)
    assert seen == []
    window.input.setText("explain that")
    window.input.returnPressed.emit()
    assert seen == ["explain that"]


def test_screenshot_indicator(window):
    window.set_capture_active(True)
    assert "Capturing" in window.capture_caption.text()
    window.set_screenshot(pil_to_qimage(Image.new("RGB", (320, 180), "red")), "Monitor 1 at 10:00:00")
    assert "Monitor 1" in window.capture_caption.text()
    assert window.thumb.pixmap() is not None and not window.thumb.pixmap().isNull()


def test_voice_toggle_signal(window):
    seen = []
    window.voice_toggled.connect(seen.append)
    window.voice_button.setChecked(True)
    window.voice_button.setChecked(False)
    assert seen == [True, False]
    window.set_voice_enabled(True)  # programmatic change must not emit
    assert seen == [True, False]


def test_dismiss_emits_and_hides(window):
    window.present()
    assert window.isVisible()
    seen = []
    window.dismissed.connect(lambda: seen.append(1))
    window.dismiss()
    assert seen == [1]
    assert wait_until(lambda: not window.isVisible(), timeout=3)


def test_escape_markdown():
    assert escape_markdown("a*b_c#") == "a\\*b\\_c\\#"


def test_settings_dialog_roundtrip(qapp):
    from app.settings import EnvConfig, Settings
    from ui.settings_dialog import SettingsDialog

    original = Settings()
    dialog = SettingsDialog(original, EnvConfig(api_key="secret-key-value", model="m"))
    dialog.hotkey_edit.setText("ctrl+alt+k")
    dialog.model_combo.setCurrentText("small.en")
    dialog.speak_box.setChecked(True)
    dialog.save_box.setChecked(True)
    dialog._on_accept()
    result = dialog.result_settings
    assert result.hotkey == "ctrl+alt+k" and result.whisper_model == "small.en"
    assert result.speak_responses and result.save_captures
    assert original.hotkey == "ctrl+shift+space"  # the original object is untouched
    # The API key must not appear anywhere in the dialog.
    from PySide6.QtWidgets import QLabel, QLineEdit

    texts = [w.text() for w in dialog.findChildren(QLabel)] + [w.text() for w in dialog.findChildren(QLineEdit)]
    assert not any("secret-key-value" in t for t in texts)
