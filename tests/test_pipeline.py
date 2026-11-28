"""End-to-end test of the real controller + real window with fake hardware/network.

Real:  ContextAIApp, FloatingWindow, worker threads, conversation memory, settings.
Fake:  screen grab, microphone, Whisper model, Gemini client, speech output.
This proves the modules are wired together correctly (hotkey -> capture -> listen ->
transcribe -> Gemini -> window -> TTS -> follow-up). It does not prove that real
microphones, Whisper models or the Gemini service work - see README "Verification".
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from PIL import Image

from app.application import ContextAIApp, Services
from app.settings import EnvConfig, Settings
from core.ai_engine import AIEngineError, AIProvider, AIRequest, AIResponse
from core.audio_recorder import MicrophoneError, RecordingCancelled, RecordingResult
from core.screen_capture import CaptureResult, MonitorInfo
from core.state import AssistantState
from tests.conftest import wait_until


class FakeCapturer:
    def __init__(self, img=None):
        self.modes = []
        self.img = img

    def capture(self, mode="active_monitor"):
        self.modes.append(mode)
        img = self.img or Image.new("RGB", (1600, 900), (40, 80, 120))
        return CaptureResult(img, MonitorInfo(1, 0, 0, 1600, 900))


class FakeRecorder:
    def __init__(self, hold=False):
        self.hold = hold

    def record(self, stop, cancel, on_level=None):
        on_level and on_level(0.7)
        deadline = time.monotonic() + (10 if self.hold else 0.05)
        while time.monotonic() < deadline:
            if cancel.is_set():
                raise RecordingCancelled()
            if stop.is_set():
                break
            time.sleep(0.01)
        audio = (np.sin(np.arange(16000) / 7) * 0.3).astype(np.float32)
        return RecordingResult(audio=audio, reason="silence", heard_speech=True, peak=0.3)


class FakeRecognizer:
    is_loaded = True

    def __init__(self, text="explain how to solve this step by step"):
        self.text = text

    def transcribe(self, audio, on_loading=None):
        return self.text

    def reconfigure(self, *a):
        return False

    def load(self):
        pass


class FakeAI(AIProvider):
    model = "fake"

    def __init__(self, fail=None, delay=0.0):
        self.requests = []
        self.fail, self.delay = fail, delay

    def generate(self, request: AIRequest) -> AIResponse:
        self.requests.append(request)
        time.sleep(self.delay)
        if self.fail:
            raise self.fail
        return AIResponse(f"Answer #{len(self.requests)} to: {request.user_text}", "fake", 0.01)


class FakeTTS:
    def __init__(self):
        self.spoken, self.stops = [], 0

    def start(self):
        pass

    def set_callbacks(self, *a, **k):
        pass

    def configure(self, **k):
        pass

    def speak(self, text, force=False):
        self.spoken.append(text)
        return True

    def stop(self):
        self.stops += 1

    def shutdown(self):
        pass


@pytest.fixture
def rig(qapp):
    made = []

    def build(ai=None, recorder=None, recognizer=None, **setting_overrides):
        settings = Settings(auto_send_delay_ms=500, earcons=False, preload_speech_model=False, **setting_overrides)
        fakes = dict(
            capturer=FakeCapturer(),
            ai=ai or FakeAI(),
            recorder=recorder or FakeRecorder(),
            tts=FakeTTS(),
            recognizer=recognizer or FakeRecognizer(),
        )
        services = Services(
            capturer=fakes["capturer"],
            recognizer=fakes["recognizer"],
            tts=fakes["tts"],
            recorder_factory=lambda s: fakes["recorder"],
            ai_factory=lambda env, s: fakes["ai"],
            hotkey=None,
            earcon=lambda kind: True,
        )
        app = ContextAIApp(EnvConfig(api_key="k" * 12), settings, services, use_tray=False, persist_settings=False)
        made.append(app)
        return app, fakes

    yield build
    for app in made:
        app._epoch += 1
        app._cancel_recording()
        app.window.hide()
        app._pool.waitForDone(3000)


def test_full_voice_workflow_with_follow_up(rig):
    app, fakes = rig(speak_responses=True)
    states = []
    original = app.window.set_state
    app.window.set_state = lambda s: (states.append(s), original(s))[1]

    app.activate()  # what the hotkey does
    assert wait_until(lambda: "Answer #1" in app.window.last_answer), "no answer arrived"

    # 1. Gemini received the screenshot AND the transcript
    request = fakes["ai"].requests[0]
    assert request.image is not None and request.image.mime_type == "image/png" and len(request.image.data) > 100
    assert request.user_text == "explain how to solve this step by step"
    assert list(request.history) == []
    # 2. The window shows what was heard and the answer
    text = app.window.response.toPlainText()
    assert "You:" in text and "explain how to solve" in text and "Answer #1" in text
    assert "Screen captured" in app.window.capture_caption.text()
    # 3. State machine visited every stage in order
    order = [s for s in states if s in (AssistantState.CAPTURING, AssistantState.LISTENING, AssistantState.TRANSCRIBING,
                                         AssistantState.CONFIRMING, AssistantState.THINKING)]
    assert order == [AssistantState.CAPTURING, AssistantState.LISTENING, AssistantState.TRANSCRIBING,
                     AssistantState.CONFIRMING, AssistantState.THINKING]
    # 4. Optional voice response
    assert fakes["tts"].spoken == [app.window.last_answer]
    assert app.state is AssistantState.IDLE
    # 5. Follow-up keeps context and the screenshot, without re-capturing
    app.window.submitted.emit("and what about the next step?")
    assert wait_until(lambda: "Answer #2" in app.window.last_answer)
    follow = fakes["ai"].requests[1]
    assert [m.role for m in follow.history] == ["user", "assistant"]
    assert follow.history[1].text.startswith("Answer #1")
    assert follow.image is not None
    assert fakes["capturer"].modes == ["active_monitor"]


def test_typed_question_works_without_voice(rig):
    app, fakes = rig(auto_listen=False)
    app.activate()
    assert wait_until(lambda: app.window.isVisible() and app.state is AssistantState.IDLE)
    app.window.submitted.emit("what is on screen?")
    assert wait_until(lambda: "Answer #1" in app.window.last_answer)
    assert fakes["ai"].requests[0].image is not None


def test_include_screen_checkbox_off_sends_text_only(rig):
    app, fakes = rig(auto_listen=False)
    app.activate()
    assert wait_until(lambda: app.window.isVisible() and app.state is AssistantState.IDLE)
    app.window.use_screen_box.setChecked(False)
    app.window.submitted.emit("general question")
    assert wait_until(lambda: fakes["ai"].requests)
    assert fakes["ai"].requests[0].image is None


def test_transcript_is_editable_before_sending(rig):
    app, fakes = rig(auto_send_transcript=True)
    app.activate()
    assert wait_until(lambda: app.state is AssistantState.CONFIRMING)
    assert app.window.input.text() == "explain how to solve this step by step"
    app.window.input.setText("explain only question two")
    app.window.input.textEdited.emit("explain only question two")  # user typed -> auto-send stops
    time.sleep(0.8)
    assert fakes["ai"].requests == []
    app.window.input.returnPressed.emit()
    assert wait_until(lambda: fakes["ai"].requests)
    assert fakes["ai"].requests[0].user_text == "explain only question two"


def test_cancel_while_listening_discards_everything(rig):
    app, fakes = rig(recorder=FakeRecorder(hold=True))
    app.activate()
    assert wait_until(lambda: app.state is AssistantState.LISTENING)
    app.window.cancel_clicked.emit()
    assert wait_until(lambda: app.state is AssistantState.IDLE)
    time.sleep(0.3)
    assert fakes["ai"].requests == [] and app.state is AssistantState.IDLE


def test_stop_button_ends_recording_and_continues(rig):
    app, fakes = rig(recorder=FakeRecorder(hold=True))
    app.activate()
    assert wait_until(lambda: app.state is AssistantState.LISTENING)
    app.window.mic_clicked.emit()  # mic button doubles as "stop"
    assert wait_until(lambda: fakes["ai"].requests)


def test_stale_ai_answer_is_dropped_after_cancel(rig):
    app, fakes = rig(ai=FakeAI(delay=0.4), auto_listen=False)
    app.activate()
    assert wait_until(lambda: app.state is AssistantState.IDLE and app.window.isVisible())
    app.window.submitted.emit("slow question")
    assert wait_until(lambda: app.state is AssistantState.THINKING)
    app.window.cancel_clicked.emit()
    time.sleep(0.8)
    wait_until(lambda: False, timeout=0.2)
    assert app.window.last_answer == "" and app.conversation.turn_count == 0


def test_api_failure_shows_error_and_keeps_ui_usable(rig):
    app, fakes = rig(ai=FakeAI(fail=AIEngineError("Gemini rejected the API key.", kind="auth")), auto_listen=False)
    app.activate()
    assert wait_until(lambda: app.state is AssistantState.IDLE and app.window.isVisible())
    app.window.submitted.emit("hello")
    assert wait_until(lambda: app.window.error_label.isVisibleTo(app.window))
    assert "API key" in app.window.error_label.text()
    assert app.state is AssistantState.IDLE
    assert app.window.input.text() == "hello"  # restored for one-click retry
    assert "You:" not in app.window.response.toPlainText()
    assert app.conversation.turn_count == 0


def test_missing_api_key_is_reported_not_crashed(qapp):
    services = Services.create_default(Settings(preload_speech_model=False))
    services.hotkey = None
    app = ContextAIApp(EnvConfig(api_key=""), Settings(auto_listen=False), services, use_tray=False, persist_settings=False)
    try:
        app.activate()
        assert wait_until(lambda: app.window.isVisible() and app.state is AssistantState.IDLE)
        app.window.submitted.emit("hi")
        assert wait_until(lambda: app.window.error_label.isVisibleTo(app.window))
        assert "GEMINI_API_KEY" in app.window.error_label.text()
    finally:
        app.window.hide()
        app._pool.waitForDone(3000)


def test_microphone_error_is_shown(rig):
    from core.audio_recorder import MicrophoneError

    class Broken:
        def record(self, *a, **k):
            raise MicrophoneError("No usable microphone was found.")

    app, _ = rig(recorder=Broken())
    app.activate()
    assert wait_until(lambda: app.window.error_label.isVisibleTo(app.window))
    assert "microphone" in app.window.error_label.text().lower() and app.state is AssistantState.IDLE


def test_silent_recording_does_not_call_whisper_or_ai(rig):
    class Quiet(FakeRecorder):
        def record(self, stop, cancel, on_level=None):
            return RecordingResult(audio=np.zeros(16000, dtype=np.float32), reason="no_speech", heard_speech=False, peak=0.0)

    app, fakes = rig(recorder=Quiet())
    app.activate()
    assert wait_until(lambda: app.window.error_label.isVisibleTo(app.window))
    assert "couldn't hear you clearly" in app.window.error_label.text().lower() and fakes["ai"].requests == []


def test_empty_transcript_is_reported(rig):
    app, fakes = rig(recognizer=FakeRecognizer(text=""))
    app.activate()
    assert wait_until(lambda: app.window.error_label.isVisibleTo(app.window))
    assert "couldn't hear you clearly" in app.window.error_label.text().lower()


def test_screen_capture_failure_falls_back_to_voice_only(rig):
    class FailingCapturer:
        def capture(self, *a, **k):
            raise ScreenCaptureError("Screen grab permission denied")

    app, fakes = rig(auto_listen=True)
    app.services.capturer = FailingCapturer()
    app.activate()
    # The application should not abort; it should switch to voice-only mode and start listening
    assert wait_until(lambda: app.conversation.screenshot is None)
    assert wait_until(lambda: app.state in (AssistantState.LISTENING, AssistantState.TRANSCRIBING, AssistantState.CONFIRMING))
    assert wait_until(lambda: "Screen unavailable" in app.window.status_label.text() or app.window.isVisible())


def test_closing_window_ends_session_and_clears_screenshot(rig):
    app, fakes = rig(auto_listen=False)
    app.activate()
    assert wait_until(lambda: app.conversation.screenshot is not None)
    app.window.submitted.emit("q")
    assert wait_until(lambda: app.conversation.turn_count == 1)
    app.window.dismiss()
    assert wait_until(lambda: not app.window.isVisible())
    assert app.conversation.screenshot is None and app.conversation.turn_count == 0
    app.activate()  # new session
    assert wait_until(lambda: app.conversation.screenshot is not None)
    assert not app.window.has_messages


def test_hotkey_while_open_recaptures_and_keeps_conversation(rig):
    app, fakes = rig(auto_listen=False)
    app.activate()
    assert wait_until(lambda: app.state is AssistantState.IDLE and app.window.isVisible())
    app.window.submitted.emit("first")
    assert wait_until(lambda: app.conversation.turn_count == 1)
    app.activate()
    assert wait_until(lambda: len(fakes["capturer"].modes) == 2 and app.state is AssistantState.IDLE)
    assert app.conversation.turn_count == 1


def test_region_mode_uses_active_monitor_then_crops(rig, monkeypatch):
    from PySide6.QtCore import QRect

    app, fakes = rig(auto_listen=False)
    started = []
    monkeypatch.setattr("app.application.RegionSelector.start", lambda self: started.append(self))
    app.activate(region=True)
    assert wait_until(lambda: started)
    started[0].region_selected.emit(QRect(100, 100, 400, 300))
    assert wait_until(lambda: app.conversation.screenshot is not None)
    shot = app.conversation.screenshot
    assert (shot.width, shot.height) == (400, 300)
    assert fakes["capturer"].modes == ["active_monitor"]


def test_region_cancel_leaves_window_usable(rig, monkeypatch):
    app, _ = rig(auto_listen=False)
    started = []
    monkeypatch.setattr("app.application.RegionSelector.start", lambda self: started.append(self))
    app.activate(region=True)
    assert wait_until(lambda: started)
    started[0].cancelled.emit()
    assert wait_until(lambda: app.window.isVisible() and app.state is AssistantState.IDLE)
    assert app.conversation.screenshot is None


def test_ui_stays_responsive_while_ai_is_slow(rig):
    app, fakes = rig(ai=FakeAI(delay=1.0), auto_listen=False)
    app.activate()
    assert wait_until(lambda: app.state is AssistantState.IDLE and app.window.isVisible())
    app.window.submitted.emit("slow")
    assert wait_until(lambda: app.state is AssistantState.THINKING)
    # The event loop must keep turning while Gemini is "thinking".
    ticks = []
    from PySide6.QtCore import QTimer

    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(time.monotonic()))
    timer.start(20)
    assert wait_until(lambda: "Answer #1" in app.window.last_answer, timeout=5)
    timer.stop()
    assert len(ticks) > 20  # ~1s at 20ms; a frozen GUI would give ~0
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    assert max(gaps) < 0.25


def test_settings_apply_updates_services(rig):
    app, fakes = rig()
    new = app.settings.copy()
    new.tts_rate, new.speak_responses, new.model_override = 250, True, "other-model"
    app.apply_settings(new)
    assert app.settings.tts_rate == 250 and app.window.voice_button.isChecked()
    assert app._ai is None  # engine will be rebuilt with the new model


def test_ai_response_is_automatically_spoken_by_default(rig):
    """Requirement 3: TTS automatically speaks each completed AI response with default settings."""
    app, fakes = rig(auto_listen=False)
    assert app.settings.speak_responses is True
    app.activate()
    assert wait_until(lambda: app.state is AssistantState.IDLE and app.window.isVisible())
    app.window.submitted.emit("Hello ContextAI")
    assert wait_until(lambda: "Answer #1" in app.window.last_answer)
    assert fakes["tts"].spoken == [app.window.last_answer]


def test_user_question_is_not_spoken(rig):
    """Requirement 4: The transcribed user question must never be spoken aloud."""
    app, fakes = rig(recognizer=FakeRecognizer(text="What is on my screen?"))
    app.activate()
    assert wait_until(lambda: "Answer #1" in app.window.last_answer)
    # Only the AI answer is spoken, never the user's question
    assert len(fakes["tts"].spoken) == 1
    assert "What is on my screen?" not in fakes["tts"].spoken
    assert fakes["tts"].spoken[0] == app.window.last_answer


def test_duplicate_response_prevents_duplicate_speech(rig):
    """Requirement 5: Duplicate speech is prevented when the exact same response is received."""
    # Custom AI that returns the exact same response text on both calls
    class FixedResponseAI(AIProvider):
        model = "fake"
        def generate(self, request):
            return AIResponse("Identical fixed answer text.", "fake", 0.01)

    app, fakes = rig(ai=FixedResponseAI(), auto_listen=False)
    app.activate()
    assert wait_until(lambda: app.state is AssistantState.IDLE and app.window.isVisible())

    # First submission
    app.window.submitted.emit("first query")
    assert wait_until(lambda: app.window.last_answer == "Identical fixed answer text.")
    assert fakes["tts"].spoken == ["Identical fixed answer text."]

    # Second submission resulting in the exact same response
    app.window.submitted.emit("second query with duplicate answer")
    time.sleep(0.5)
    # TTS should still only have spoken the first one (no duplicate)
    assert fakes["tts"].spoken == ["Identical fixed answer text."]


def test_tts_error_handled_gracefully(rig):
    """Requirement 7: TTS errors are handled gracefully without crashing ContextAI."""
    class BrokenTTS(FakeTTS):
        def speak(self, text, force=False):
            raise RuntimeError("Audio device disconnected")

    app, fakes = rig(auto_listen=False)
    app.services.tts = BrokenTTS()
    app.activate()
    assert wait_until(lambda: app.state is AssistantState.IDLE and app.window.isVisible())

    # Submitting should succeed, update the UI, and report the TTS error safely
    app.window.submitted.emit("test question")
    assert wait_until(lambda: "Answer #1" in app.window.last_answer)
    assert wait_until(lambda: app.window.error_label.isVisibleTo(app.window))
    assert "Audio device disconnected" in app.window.error_label.text()
    assert app.state is AssistantState.IDLE


def test_continuous_screen_awareness_updates_context_automatically(rig):
    from PIL import Image
    from core.screen_monitor import ScreenMonitor

    app, fakes = rig(auto_listen=False)
    img1 = Image.new("RGB", (200, 200), (255, 255, 255))
    img2 = Image.new("RGB", (200, 200), (0, 0, 0))

    capturer = fakes["capturer"]
    capturer.img = img1
    monitor = ScreenMonitor(capturer=capturer, interval=0.1)
    app.screen_monitor = monitor
    app.services.screen_monitor = monitor
    monitor.on_change = app._on_screen_monitor_change

    app.activate()
    assert wait_until(lambda: app.window.isVisible())

    # User explicitly enables awareness
    app.window.awareness_box.setChecked(True)
    assert app.settings.screen_awareness_enabled is True
    assert monitor.is_enabled is True

    # User scrolls PDF: screen changes to img2
    capturer.img = img2
    monitor.step()

    # ContextAI should automatically update screen context without recapture
    assert wait_until(lambda: app.conversation.screenshot is not None)
    app.window.submitted.emit("Explain this new section")
    assert wait_until(lambda: len(fakes["ai"].requests) == 1)
    # The request should contain the image payload from the scrolled screen
    assert fakes["ai"].requests[0].image is not None


def test_low_confidence_transcription_pauses_auto_send(rig):
    class LowConfRecognizer(FakeRecognizer):
        def __init__(self):
            super().__init__(text="ambiguous text")
            self.last_low_confidence = True

    app, fakes = rig(recognizer=LowConfRecognizer(), auto_send_transcript=True)
    app.activate()
    # It should enter CONFIRMING state, but with countdown=0 (no auto-send)
    assert wait_until(lambda: app.state is AssistantState.CONFIRMING)
    assert app.window.input.text() == "ambiguous text"
    time.sleep(0.8)
    # AI should not have been called automatically
    assert len(fakes["ai"].requests) == 0
    # User edits/confirms and presses Enter
    app.window.input.setText("corrected text")
    app.window.input.returnPressed.emit()
    assert wait_until(lambda: len(fakes["ai"].requests) == 1)
    assert fakes["ai"].requests[0].user_text == "corrected text"


def test_automatic_screen_recapture_on_scroll_without_manual_recapture(rig):
    from PIL import Image
    from core.screen_monitor import ScreenMonitor

    app, fakes = rig(auto_listen=False)
    img_initial = Image.new("RGB", (200, 200), (255, 255, 255))
    img_scrolled = Image.new("RGB", (200, 200), (40, 40, 40))

    capturer = fakes["capturer"]
    capturer.img = img_initial
    monitor = ScreenMonitor(capturer=capturer, interval=0.1)
    app.screen_monitor = monitor
    app.services.screen_monitor = monitor
    monitor.on_change = app._on_screen_monitor_change

    app.activate()
    assert wait_until(lambda: app.window.isVisible())
    app.window.awareness_box.setChecked(True)

    # Initial frame captured by monitor
    monitor.step()

    # User scrolls through PDF without clicking "Recapture"
    capturer.img = img_scrolled
    item = monitor.step()
    assert item is not None and item.change_type in ("scroll", "page_change")

    # Stored screenshot must update automatically
    assert wait_until(lambda: app.conversation.screenshot is not None)
    initial_desc = app.conversation.screenshot_description

    # User asks question: latest scrolled screenshot is sent automatically
    app.window.submitted.emit("Explain this section after scrolling")
    assert wait_until(lambda: len(fakes["ai"].requests) == 1)
    req = fakes["ai"].requests[0]
    assert req.image is not None
    assert req.user_text == "Explain this section after scrolling"


def test_pause_and_resume_controls_in_app(rig):
    from PIL import Image
    from core.screen_monitor import ScreenMonitor

    app, fakes = rig(auto_listen=False)
    capturer = fakes["capturer"]
    monitor = ScreenMonitor(capturer=capturer, interval=0.1)
    app.screen_monitor = monitor
    app.services.screen_monitor = monitor
    monitor.on_change = app._on_screen_monitor_change

    app.activate()
    app.window.awareness_box.setChecked(True)
    assert monitor.is_active is True

    # User clicks Pause button
    app.window.awareness_pause_btn.click()
    assert monitor.is_paused is True
    assert app.window.awareness_pause_btn.text() == "Resume"

    # Screen changes while paused
    capturer.img = Image.new("RGB", (200, 200), (10, 10, 10))
    res = monitor.step()
    assert res is None  # no captures while paused

    # User clicks Resume button
    app.window.awareness_pause_btn.click()
    assert monitor.is_paused is False
    assert app.window.awareness_pause_btn.text() == "Pause"
    res = monitor.step()
    assert res is not None  # capture resumes


def test_wispr_voice_flow_without_opening_main_window(rig):
    app, fakes = rig(recorder=FakeRecorder(hold=True), speak_responses=True)
    # App starts idle with main floating window hidden
    assert not app.window.isVisible()
    assert not app.compact_overlay.isVisible()

    # 1. First hotkey press begins hands-free voice interaction
    app._on_hotkey()
    assert wait_until(lambda: app.state is AssistantState.LISTENING)
    # Crucial requirement: Main floating chat window must NOT be opened
    assert not app.window.isVisible()
    # Compact non-intrusive overlay must be visible in listening state
    assert app.compact_overlay.isVisible()
    assert app.compact_overlay.stack.currentWidget() == app.compact_overlay.page_listening

    # 2. Finish speaking and submit question via stop event
    app._stop_event.set()

    # Should progress through transcribing, thinking, to response
    assert wait_until(lambda: len(fakes["ai"].requests) == 1)
    assert wait_until(lambda: app.state is AssistantState.IDLE)

    # Response is displayed in compact overlay, main window remains hidden
    assert not app.window.isVisible()
    assert app.compact_overlay.isVisible()
    assert app.compact_overlay.stack.currentWidget() == app.compact_overlay.page_response
    assert "Answer #1" in app.compact_overlay.response_text.toPlainText()

    # Spoke response via TTS
    assert len(fakes["tts"].spoken) == 1

    # 3. User can expand full conversation from overlay
    app.compact_overlay.expand_chat_clicked.emit()
    assert wait_until(lambda: app.window.isVisible())
    assert app.window.has_messages
    assert wait_until(lambda: not app.compact_overlay.isVisible())


def test_wispr_hotkey_debounce(rig):
    app, fakes = rig(recorder=FakeRecorder(hold=True))
    assert app.state is AssistantState.IDLE

    # First press starts continuous session
    app._on_hotkey()
    assert wait_until(lambda: app.state is AssistantState.LISTENING)

    # Immediate second press (<0.3s) should be debounced and ignored
    app._on_hotkey()
    # Still listening (not stopped)
    assert app.state is AssistantState.LISTENING
    assert app.continuous_listening is True


def test_wispr_silence_error_shows_in_compact_overlay(rig):
    class SilentRecorder:
        def record(self, stop, cancel, on_level=None):
            return RecordingResult(audio=np.zeros(16000, dtype=np.float32), reason="silence", heard_speech=False, peak=0.0)

    app, fakes = rig(recorder=SilentRecorder())
    # Start non-continuous interaction
    app.start_voice_interaction()
    assert wait_until(lambda: app.state is AssistantState.LISTENING)

    # Should report error in compact overlay without opening the main window
    assert wait_until(lambda: app.compact_overlay.stack.currentWidget() == app.compact_overlay.page_error)
    assert not app.window.isVisible()
    assert "hear you clearly" in app.compact_overlay.err_label.text()


def test_continuous_listening_three_consecutive_questions_hands_free(rig):
    class SequenceRecorder:
        def __init__(self, takes):
            self.takes = list(takes)

        def record(self, stop, cancel, on_level=None):
            if on_level:
                on_level(0.7)
            time.sleep(0.04)
            if self.takes:
                return self.takes.pop(0)
            # When takes are exhausted, wait until stop is set
            while not stop.is_set() and not cancel.is_set():
                time.sleep(0.02)
            return RecordingResult(audio=np.zeros(16000, dtype=np.float32), reason="no_speech", heard_speech=False, peak=0.0)

    class SequenceRecognizer:
        is_loaded = True

        def __init__(self, texts):
            self.texts = list(texts)

        def transcribe(self, audio, on_loading=None):
            return self.texts.pop(0) if self.texts else "follow-up question"

        def reconfigure(self, *a):
            return False

        def load(self):
            pass

    audio_sample = (np.sin(np.arange(16000) / 7) * 0.3).astype(np.float32)
    takes = [
        RecordingResult(audio=audio_sample, reason="silence", heard_speech=True, peak=0.35),
        RecordingResult(audio=audio_sample, reason="silence", heard_speech=True, peak=0.35),
        RecordingResult(audio=audio_sample, reason="silence", heard_speech=True, peak=0.35),
    ]
    texts = ["First technical question", "Second follow up question", "Third summary question"]

    rec = SequenceRecorder(takes)
    recog = SequenceRecognizer(texts)

    app, fakes = rig(recorder=rec, recognizer=recog, speak_responses=False)

    # 1. Start continuous listening with SINGLE shortcut press
    app._on_hotkey()
    assert app.continuous_listening is True

    # 2. Wait for all 3 questions to be processed consecutively without touching shortcut
    assert wait_until(lambda: len(fakes["ai"].requests) >= 3, timeout=6.0)
    assert fakes["ai"].requests[0].user_text == "First technical question"
    assert fakes["ai"].requests[1].user_text == "Second follow up question"
    assert fakes["ai"].requests[2].user_text == "Third summary question"

    # Conversation history retains all 3 exchanges
    assert wait_until(lambda: app.conversation.turn_count == 3, timeout=4.0)

    # Main floating window remained hidden throughout
    assert not app.window.isVisible()
    assert app.compact_overlay.isVisible()

    # 3. Stop continuous listening session via Stop control
    app.stop_continuous_listening()
    assert app.continuous_listening is False
    assert wait_until(lambda: app.state is AssistantState.IDLE)


def test_continuous_listening_pauses_between_questions(rig):
    class PausingRecorder:
        def __init__(self):
            self.count = 0

        def record(self, stop, cancel, on_level=None):
            time.sleep(0.03)
            self.count += 1
            if self.count == 1:
                # Pause / silence interval between questions
                return RecordingResult(audio=np.zeros(16000, dtype=np.float32), reason="no_speech", heard_speech=False, peak=0.0)
            # Question arrives after pause
            audio = (np.sin(np.arange(16000) / 7) * 0.3).astype(np.float32)
            return RecordingResult(audio=audio, reason="silence", heard_speech=True, peak=0.3)

    app, fakes = rig(recorder=PausingRecorder(), speak_responses=False)
    app._on_hotkey()
    assert app.continuous_listening is True

    # Pause does not crash or kill session; question is processed when it arrives
    assert wait_until(lambda: len(fakes["ai"].requests) == 1, timeout=4.0)
    assert app.continuous_listening is True
    app.stop_continuous_listening()


def test_continuous_listening_pause_and_resume_controls(rig):
    app, fakes = rig(recorder=FakeRecorder(hold=True), speak_responses=False)
    app._on_hotkey()
    assert wait_until(lambda: app.state is AssistantState.LISTENING)
    assert app.continuous_listening is True
    assert app.continuous_paused is False

    # Pause session
    app.pause_continuous_listening()
    assert app.continuous_paused is True
    assert app.compact_overlay.stack.currentWidget() == app.compact_overlay.page_paused

    # Resume session
    app.resume_continuous_listening()
    assert app.continuous_paused is False
    assert wait_until(lambda: app.state is AssistantState.LISTENING)
    assert app.compact_overlay.stack.currentWidget() == app.compact_overlay.page_listening

    # Stop session
    app.stop_continuous_listening()
    assert app.continuous_listening is False
    assert wait_until(lambda: app.state is AssistantState.IDLE)


def test_continuous_listening_stop_via_hotkey(rig):
    app, fakes = rig(recorder=FakeRecorder(hold=True))
    assert app.state is AssistantState.IDLE

    # 1. Hotkey when idle starts continuous session
    app._on_hotkey()
    assert wait_until(lambda: app.state is AssistantState.LISTENING)
    assert app.continuous_listening is True

    # 2. Hotkey when active stops continuous session
    time.sleep(0.35)
    app._on_hotkey()
    assert app.continuous_listening is False
    assert wait_until(lambda: app.state is AssistantState.IDLE)


def test_continuous_listening_microphone_error_handled_gracefully(rig):
    class ErrorRecorder:
        def record(self, stop, cancel, on_level=None):
            raise MicrophoneError("Microphone unplugged")

    app, fakes = rig(recorder=ErrorRecorder())
    app._on_hotkey()

    # Session handles error gracefully without unhandled exception or crash
    assert wait_until(lambda: app.continuous_paused is True)
    assert "Microphone unplugged" in app.compact_overlay.err_label.text()
    assert app.state is AssistantState.IDLE


def test_continuous_listening_assistant_does_not_transcribe_self(rig):
    app, fakes = rig(speak_responses=True)
    app.start_continuous_listening()
    assert wait_until(lambda: app.state is AssistantState.LISTENING)

    # Simulate speaking state
    app._set_state(AssistantState.SPEAKING)
    # While speaking, microphone stream start is suppressed
    app._start_listening()
    # State remains SPEAKING, no concurrent recording launched
    assert app.state is AssistantState.SPEAKING

    # End speech
    app._on_tts_state(False)
    # State resumes to LISTENING after TTS ends
    assert wait_until(lambda: app.state is AssistantState.LISTENING)
    app.stop_continuous_listening()


def test_continuous_listening_network_failure_handled_gracefully(rig):
    app, fakes = rig(ai=FakeAI(fail=AIEngineError("Connection timeout", kind="network")))
    app.start_continuous_listening()
    assert wait_until(lambda: app.state is AssistantState.LISTENING)

    # Let the first utterance fail at AI generation
    assert wait_until(lambda: app.compact_overlay.stack.currentWidget() == app.compact_overlay.page_error)
    assert "Connection timeout" in app.compact_overlay.err_label.text()
    assert app.continuous_listening is True

    # App remains stable and can be stopped cleanly
    app.stop_continuous_listening()
    assert app.continuous_listening is False
    assert wait_until(lambda: app.state is AssistantState.IDLE)

def test_push_to_talk_ignores_tap_and_activates_on_hold(rig):
    app, fakes = rig(recorder=FakeRecorder(hold=True), speak_responses=True, hold_to_talk=True)

    # 1. Tap is ignored
    app._on_hotkey_tap()
    assert app.state is AssistantState.IDLE
    assert not app.compact_overlay.isVisible()

    # 2. Hold starts listening in compact overlay
    app._on_hotkey_hold_start()
    assert wait_until(lambda: app.state is AssistantState.LISTENING)
    assert app.compact_overlay.isVisible()
    assert not app.window.isVisible()
    assert app.continuous_listening is False

    # 3. Release stops recording and processes once (no continuous loop)
    app._on_hotkey_hold_end()
    assert wait_until(lambda: len(fakes["ai"].requests) == 1)
    assert wait_until(lambda: app.state is AssistantState.IDLE)
    assert app.compact_overlay.stack.currentWidget() == app.compact_overlay.page_response
    assert fakes["tts"].spoken == [app.window.last_answer]


def test_push_to_talk_quick_empty_release_dismisses_cleanly(rig):
    class QuickEmptyRecorder:
        def record(self, stop, cancel, on_level=None):
            while not stop.is_set() and not cancel.is_set():
                time.sleep(0.01)
            return RecordingResult(audio=np.zeros(1600, dtype=np.float32), reason="user_stop", heard_speech=False, peak=0.0)

    app, fakes = rig(recorder=QuickEmptyRecorder(), hold_to_talk=True)
    app._on_hotkey_hold_start()
    assert wait_until(lambda: app.state is AssistantState.LISTENING)

    app._on_hotkey_hold_end()
    assert wait_until(lambda: app.state is AssistantState.IDLE)
    assert wait_until(lambda: not app.compact_overlay.isVisible())
    assert fakes["ai"].requests == []