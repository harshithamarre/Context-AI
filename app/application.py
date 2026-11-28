"""Application controller: connects hotkey, capture, voice, AI, TTS and the UI.

Threading model
  * The GUI thread owns every widget and this controller.
  * Anything slow (screen grab, recording, Whisper, Gemini, file writes) runs in a
    ``FunctionWorker`` on a thread pool. Results come back via Qt signals.
  * ``self._epoch`` is bumped whenever the user cancels, closes the window or
    starts something new. A result from an older epoch is silently dropped, so a
    slow Gemini reply can never overwrite a newer interaction.

Session model
  * By default (``hold_to_talk=True``), holding the hotkey starts voice capture
    and releasing it stops recording and submits the query; quick taps are ignored.
  * Opening the full window or activating via tray keeps the conversation open for
    follow-up questions until dismissed.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, QThreadPool, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices

from app import paths
from app.hotkey import GlobalHotkey, parse_hotkey
from app.overlay import RegionSelector, find_qscreen_for_monitor
from app.settings import EnvConfig, Settings
from app.tray import TrayIcon
from app.workers import FunctionWorker
from core.ai_engine import (
    AIEngineError,
    AIProvider,
    AIRequest,
    AIResponse,
    create_ai_provider,
)
from core.audio_player import play_earcon
from core.audio_recorder import (
    AudioRecorder,
    MicrophoneError,
    RecordingCancelled,
    RecordingResult,
    VadConfig,
    resolve_device,
    save_wav,
)
from core.conversation import ConversationManager
from core.screen_capture import CaptureResult, ImagePayload, ScreenCaptureError, ScreenCapturer, crop_region
from core.screen_monitor import ScreenHistoryItem, ScreenMonitor
from core.speech_recognition import SpeechRecognitionError, SpeechRecognizer
from core.state import AssistantState
from core.text_to_speech import TextToSpeech
from ui.components.image_utils import pil_to_qimage
from ui.compact_overlay import CompactOverlay
from ui.floating_window import FloatingWindow
from ui.settings_dialog import SettingsDialog

log = logging.getLogger(__name__)

NO_KEY_MESSAGE = (
    "GEMINI_API_KEY is not set. Copy .env.example to .env next to main.py, add your key, "
    "then restart ContextAI."
)


@dataclass
class Services:
    """Everything the controller talks to. Replace members to test or extend."""

    capturer: ScreenCapturer
    recognizer: SpeechRecognizer
    tts: TextToSpeech
    recorder_factory: Callable[[Settings], AudioRecorder]
    ai_factory: Callable[[EnvConfig, Settings], AIProvider]
    hotkey: Optional[GlobalHotkey]
    earcon: Callable[[str], bool]
    screen_monitor: Optional[ScreenMonitor] = None

    @classmethod
    def create_default(cls, settings: Settings) -> "Services":
        def recorder_factory(s: Settings) -> AudioRecorder:
            return AudioRecorder(
                device=resolve_device(s.input_device),
                vad=VadConfig(silence_seconds=s.silence_seconds, max_seconds=s.max_record_seconds),
            )

        def ai_factory(env: EnvConfig, s: Settings) -> AIProvider:
            provider = s.effective_provider(env)
            if provider == "gemini" and not env.has_api_key:
                raise AIEngineError(NO_KEY_MESSAGE, kind="auth")
            if provider in ("http_backend", "fastapi", "remote") and not s.effective_backend_url(env):
                raise AIEngineError(
                    "BACKEND_URL is not configured. Set BACKEND_URL in .env or Settings.",
                    kind="config",
                )
            return create_ai_provider(
                provider=provider,
                model=s.effective_model(env),
                api_key=env.api_key,
                backend_url=s.effective_backend_url(env),
                backend_api_key=env.backend_api_key,
            )

        capturer = ScreenCapturer()
        monitor = ScreenMonitor(
            capturer=capturer,
            interval=settings.screen_awareness_interval,
            change_threshold=settings.screen_change_threshold,
            max_history=settings.screen_history_size,
            max_image_side=settings.max_image_side,
            excluded_windows=settings.excluded_windows,
        )
        return cls(
            capturer=capturer,
            recognizer=SpeechRecognizer(settings.whisper_model, settings.whisper_device),
            tts=TextToSpeech(rate=settings.tts_rate, volume=settings.tts_volume),
            recorder_factory=recorder_factory,
            ai_factory=ai_factory,
            hotkey=GlobalHotkey(),
            earcon=play_earcon,
            screen_monitor=monitor,
        )


@dataclass
class _Job:
    worker: FunctionWorker
    on_ok: Optional[Callable[[Any], None]]
    on_err: Optional[Callable[[BaseException], None]]
    on_progress: Optional[Callable[[Any], None]]
    epoch: Optional[int]


class ContextAIApp(QObject):
    tts_state_changed = Signal(bool)
    tts_error = Signal(str)

    def __init__(
        self,
        env: EnvConfig,
        settings: Settings,
        services: Optional[Services] = None,
        use_tray: bool = True,
        persist_settings: bool = True,
    ) -> None:
        super().__init__()
        self.env = env
        self.settings = settings
        self.services = services or Services.create_default(settings)
        self.persist_settings = persist_settings
        self.conversation = ConversationManager(settings.history_turns)
        self.window = FloatingWindow()
        self.compact_overlay = CompactOverlay()
        self.tray: Optional[TrayIcon] = None
        self.state = AssistantState.IDLE
        self.continuous_listening: bool = False
        self.continuous_paused: bool = False
        self._ptt_active: bool = False
        self._last_hotkey_time = 0.0

        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(6)
        self._jobs: dict[int, _Job] = {}
        self._job_counter = 0
        self._epoch = 0
        self._stop_event = threading.Event()
        self._cancel_event = threading.Event()
        self._ai: Optional[AIProvider] = None
        self._selector: Optional[RegionSelector] = None
        self._hidden_for_capture = False
        self._listen_after_capture = True
        self._settings_dialog: Optional[SettingsDialog] = None
        self._last_spoken_response: str = ""

        self.screen_monitor = self.services.screen_monitor
        if self.screen_monitor is not None:
            self.screen_monitor.on_change = self._on_screen_monitor_change
            self.screen_monitor.on_target_change = self._on_screen_monitor_target_change
            if self.settings.screen_awareness_enabled:
                self.screen_monitor.enable()
                self.screen_monitor.start()
                self.window.set_awareness_state(True, False, "Active")
            else:
                self.screen_monitor.disable()
                self.window.set_awareness_state(False, False, "Off")

        self._wire_window()
        if use_tray and TrayIcon.is_available():
            self.tray = TrayIcon(self._hotkey_display())
            self.tray.ask_requested.connect(self._on_tray_ask)
            self.tray.chat_requested.connect(self.open_full_chat)
            self.tray.region_requested.connect(lambda: self.activate(region=True))
            self.tray.settings_requested.connect(self.open_settings)
            self.tray.logs_requested.connect(self._open_logs)
            self.tray.quit_requested.connect(self.quit)
        elif use_tray:
            log.warning("No system tray available on this desktop; the window will stay open.")

        hotkey = self.services.hotkey
        if hotkey is not None:
            hotkey.activated.connect(self._on_hotkey_tap)
            hotkey.hold_started.connect(self._on_hotkey_hold_start)
            hotkey.hold_released.connect(self._on_hotkey_hold_end)
            hotkey.registration_failed.connect(self._on_hotkey_failed)
        self.tts_state_changed.connect(self._on_tts_state)
        self.tts_error.connect(self._on_tts_error)
        self.services.tts.set_callbacks(self.tts_state_changed.emit, self.tts_error.emit)

    # ================================================================ setup
    def _wire_window(self) -> None:
        w = self.window
        w.submitted.connect(self._on_submitted)
        w.mic_clicked.connect(self._on_mic_clicked)
        w.cancel_clicked.connect(self._on_cancel)
        w.stop_speaking_clicked.connect(self._on_stop_speaking)
        w.recapture_clicked.connect(lambda: self.activate(listen=False))
        w.region_clicked.connect(lambda: self.activate(region=True, listen=False))
        w.settings_clicked.connect(self.open_settings)
        w.new_chat_clicked.connect(self._on_new_chat)
        w.voice_toggled.connect(self._on_voice_toggled)
        w.awareness_toggled.connect(self._on_awareness_toggled)
        w.awareness_pause_toggled.connect(self._on_awareness_pause_toggled)
        w.dismissed.connect(self._on_window_dismissed)
        w.set_voice_enabled(self.settings.speak_responses)
        w.set_hotkey_hint(self._hotkey_display())

        # Wire compact Wispr-style voice overlay
        ov = self.compact_overlay
        ov.stop_recording_clicked.connect(self._on_stop_recording_clicked)
        ov.stop_session_clicked.connect(self.stop_continuous_listening)
        ov.pause_toggled.connect(self.toggle_continuous_pause)
        ov.cancel_clicked.connect(self.stop_continuous_listening)
        ov.stop_speaking_clicked.connect(self._on_stop_speaking)
        ov.expand_chat_clicked.connect(self.open_full_chat)

    def _on_stop_recording_clicked(self) -> None:
        if self.state is AssistantState.LISTENING:
            self._stop_event.set()

    def open_full_chat(self) -> None:
        """Open the full assistant conversation window."""
        self.compact_overlay.hide()
        self._ensure_window_visible()

    def _hotkey_display(self) -> str:
        try:
            return parse_hotkey(self.settings.hotkey).display
        except ValueError:
            return self.settings.hotkey

    def start(self) -> None:
        """Show the tray icon, register the hotkey and warm up the speech model."""
        self.services.tts.start()
        if self.tray:
            self.tray.show()
        else:
            self.window.present()
        if self.services.hotkey is not None:
            self.services.hotkey.start(self.settings.hotkey, hold_threshold_ms=self.settings.hold_threshold_ms)
        if self.tray:
            verb = "Hold" if self.settings.hold_to_talk else "Press"
            self.tray.notify("ContextAI is running", f"{verb} {self._hotkey_display()} to ask about your screen.")
        for issue in self.env.problems():
            log.warning(issue)
            self._announce("Setup needed", issue, critical=True)
        if self.settings.preload_speech_model:
            self._preload_speech()

    def quit(self) -> None:
        log.info("Shutting down")
        self._epoch += 1
        self._ptt_active = False
        self._cancel_recording()
        if self.services.hotkey is not None:
            self.services.hotkey.stop()
        if self.screen_monitor is not None:
            self.screen_monitor.stop()
        self.services.tts.shutdown()
        self._pool.waitForDone(3000)
        if self.tray:
            self.tray.hide()
        self.window.hide()
        self.compact_overlay.close()
        from PySide6.QtWidgets import QApplication

        QApplication.quit()

    # ============================================================ job helper
    def _submit(
        self,
        fn: Callable[[Callable[[Any], None]], Any],
        on_ok: Optional[Callable[[Any], None]] = None,
        on_err: Optional[Callable[[BaseException], None]] = None,
        on_progress: Optional[Callable[[Any], None]] = None,
        use_epoch: bool = True,
    ) -> int:
        self._job_counter += 1
        job_id = self._job_counter
        worker = FunctionWorker(job_id, fn)
        worker.signals.finished.connect(self._on_job_finished)
        worker.signals.failed.connect(self._on_job_failed)
        worker.signals.progress.connect(self._on_job_progress)
        self._jobs[job_id] = _Job(worker, on_ok, on_err, on_progress, self._epoch if use_epoch else None)
        self._pool.start(worker)
        return job_id

    def _job_is_current(self, job: Optional[_Job]) -> bool:
        return job is not None and (job.epoch is None or job.epoch == self._epoch)

    @Slot(int, object)
    def _on_job_finished(self, job_id: int, result: object) -> None:
        job = self._jobs.pop(job_id, None)
        if self._job_is_current(job) and job.on_ok:
            try:
                job.on_ok(result)
            except Exception:  # never let a handler bug kill the event loop
                log.exception("Unhandled error in result handler")
                self._fail("Something went wrong while handling the result. See the log for details.")

    @Slot(int, object)
    def _on_job_failed(self, job_id: int, error: object) -> None:
        job = self._jobs.pop(job_id, None)
        if not self._job_is_current(job):
            return
        exc = error if isinstance(error, BaseException) else RuntimeError(str(error))
        try:
            if job.on_err:
                job.on_err(exc)
            else:
                log.error("Background task failed: %r", exc)
        except Exception:
            log.exception("Unhandled error in error handler")

    @Slot(int, object)
    def _on_job_progress(self, job_id: int, payload: object) -> None:
        job = self._jobs.get(job_id)
        if self._job_is_current(job) and job.on_progress:
            job.on_progress(payload)

    # ============================================================ state utils
    def _set_state(self, state: AssistantState, status: Optional[str] = None) -> None:
        self.state = state
        self.window.set_state(state)
        if status:
            self.window.set_status(status)
        if self.tray:
            self.tray.set_state(state.value, state.label)

    def _fail(self, message: str) -> None:
        """Show an error, return to idle and make sure the user can see it."""
        log.warning("User-visible error: %s", message)
        self._set_state(AssistantState.IDLE)
        if self.window.isVisible():
            self.window.show_error(message)
        else:
            self.compact_overlay.show_error(message)

    def _announce(self, title: str, message: str, critical: bool = False) -> None:
        if self.tray:
            self.tray.notify(title, message, critical)
        else:
            self._ensure_window_visible()
            self.window.show_error(f"{title}: {message}")

    def _ensure_window_visible(self) -> None:
        if self._hidden_for_capture:
            self._hidden_for_capture = False
            self.window.restore_after_capture()
        elif not self.window.isVisible():
            self.window.present()

    def _interrupt(self) -> None:
        """Abandon whatever is in flight (keeps the conversation)."""
        self._epoch += 1
        self._cancel_recording()
        self.services.tts.stop()
        self.window.clear_input()
        self.window.clear_error()

    def _cancel_recording(self) -> None:
        self._cancel_event.set()

    # ============================================================ activation
    @Slot()
    def _on_tray_ask(self) -> None:
        if self.settings.hold_to_talk:
            self.activate()
        else:
            self._on_hotkey()

    @Slot()
    def _on_hotkey_tap(self) -> None:
        if self.settings.hold_to_talk:
            log.debug("Ignoring short hotkey tap because hold_to_talk is enabled")
            return
        self._on_hotkey()

    @Slot()
    def _on_hotkey_hold_start(self) -> None:
        if not self.settings.hold_to_talk:
            return
        if self._ptt_active or self.state is AssistantState.LISTENING:
            return
        log.info("Hotkey hold started in state: %s", self.state)
        self._ptt_active = True
        self.continuous_listening = False
        self.continuous_paused = False
        self.compact_overlay.set_continuous_mode(False)

        if self.state is AssistantState.SPEAKING:
            self.services.tts.stop()
            self._set_state(AssistantState.IDLE)

        if self.window.isVisible():
            self._interrupt()
            self._refresh_screen_context()
            self._start_listening(push_to_talk=True)
        else:
            self.start_voice_interaction(push_to_talk=True)

    @Slot()
    def _on_hotkey_hold_end(self) -> None:
        if not self._ptt_active:
            return
        self._ptt_active = False
        log.info("Hotkey hold released in state: %s", self.state)
        if self.state is AssistantState.LISTENING:
            self._stop_event.set()

    @Slot()
    def _on_hotkey(self) -> None:
        now = time.monotonic()
        if now - self._last_hotkey_time < 0.30:
            log.debug("Debouncing hotkey press (%.3fs since last)", now - self._last_hotkey_time)
            return
        self._last_hotkey_time = now
        log.info("Hotkey pressed in state: %s, continuous=%s", self.state, self.continuous_listening)

        if self.continuous_listening:
            log.info("Hotkey pressed while continuous session active: stopping session")
            self.stop_continuous_listening()
            return

        if self.state is AssistantState.SPEAKING:
            log.info("Hotkey pressed while speaking: stopping speech")
            self.services.tts.stop()

        self.start_continuous_listening()

    def start_continuous_listening(self) -> None:
        """Start persistent continuous listening session until explicitly stopped."""
        log.info("Starting continuous listening session")
        self.continuous_listening = True
        self.continuous_paused = False
        self.compact_overlay.set_continuous_mode(True)
        if self.window.isVisible():
            self._start_listening()
        else:
            self.start_voice_interaction()

    def stop_continuous_listening(self) -> None:
        """Explicitly end the continuous listening session."""
        log.info("Stopping continuous listening session")
        self.continuous_listening = False
        self.continuous_paused = False
        self._ptt_active = False
        self._epoch += 1
        self._cancel_recording()
        self.services.tts.stop()
        self.compact_overlay.dismiss()
        self._set_state(AssistantState.IDLE, "Session ended")

    def pause_continuous_listening(self) -> None:
        """Pause listening without closing the session."""
        if not self.continuous_listening:
            return
        log.info("Pausing continuous listening session")
        self.continuous_paused = True
        self._cancel_recording()
        self.services.tts.stop()
        self.compact_overlay.show_paused()
        self._set_state(AssistantState.IDLE, "Paused")

    def resume_continuous_listening(self) -> None:
        """Resume listening after being paused."""
        if not self.continuous_listening:
            self.start_continuous_listening()
            return
        log.info("Resuming continuous listening session")
        self.continuous_paused = False
        if not self.window.isVisible():
            self.compact_overlay.show_listening()
        self._start_listening()

    def toggle_continuous_pause(self) -> None:
        if self.continuous_paused:
            self.resume_continuous_listening()
        else:
            self.pause_continuous_listening()

    def _refresh_screen_context(self) -> None:
        if self.settings.screen_awareness_enabled and self.screen_monitor is not None:
            if not self.screen_monitor.is_running:
                self.screen_monitor.start()
            latest = self.screen_monitor.get_latest_capture()
            if latest is None:
                latest = self.screen_monitor.step()
            if latest is not None:
                self.conversation.set_screenshot(latest.payload, latest.description())
        elif self.conversation.screenshot is None and self.services.capturer is not None:
            try:
                res = self.services.capturer.capture(self.settings.capture_mode)
                self.conversation.set_screenshot(res.to_payload(self.settings.max_image_side), res.description())
            except Exception as e:
                log.warning("Screen capture in voice interaction failed: %s", e)

    def start_voice_interaction(self, push_to_talk: bool = False) -> None:
        """Wispr-style hands-free voice interaction without opening the main window."""
        self._interrupt()
        self._refresh_screen_context()
        self.compact_overlay.set_continuous_mode(self.continuous_listening)
        self.compact_overlay.show_listening(push_to_talk=push_to_talk)
        self._start_listening(push_to_talk=push_to_talk)

    @Slot(str)
    def _on_hotkey_failed(self, message: str) -> None:
        log.warning("Hotkey: %s", message)
        self._announce("Keyboard shortcut unavailable", message, critical=True)

    def activate(self, region: bool = False, listen: Optional[bool] = None) -> None:
        """Entry point for the tray menu and the window's capture buttons."""
        fresh_session = (not self.window.isVisible() and not self._hidden_for_capture) or self.window.is_closing
        if fresh_session:
            self.conversation.clear()
            self.window.clear_conversation()
            self._last_spoken_response = ""
        self._interrupt()
        self._listen_after_capture = self.settings.auto_listen if listen is None else listen
        mode = "region" if region else self.settings.capture_mode
        if mode not in ("active_monitor", "all_monitors", "region", "primary"):
            mode = "active_monitor"

        # When screen awareness is enabled and not doing manual region selection,
        # use the latest automatically captured screenshot from background monitoring.
        if not region and self.settings.screen_awareness_enabled and self.screen_monitor is not None:
            if not self.screen_monitor.is_running:
                self.screen_monitor.start()
            latest = self.screen_monitor.get_latest_capture()
            if latest is None:
                latest = self.screen_monitor.step()
            if latest is not None:
                log.info("Using latest background capture from screen monitor (no manual recapture needed)")
                self._apply_capture(latest.result, latest.payload)
                return

        self._begin_capture(mode)

    def _begin_capture(self, mode: str) -> None:
        self._set_state(AssistantState.CAPTURING)
        epoch = self._epoch
        if self.window.isVisible():
            self.window.set_capture_active(True)
            if not self.window.capture_excluded:
                # Older Windows cannot hide a window from capture: hide it briefly.
                self.window.hide_for_capture()
                self._hidden_for_capture = True
                QTimer.singleShot(180, lambda: self._run_capture(mode, epoch))
                return
        self._run_capture(mode, epoch)

    def _run_capture(self, mode: str, epoch: int) -> None:
        if epoch != self._epoch:
            self._ensure_window_visible()
            return
        region = mode == "region"
        capture_mode = "active_monitor" if region else mode
        capturer = self.services.capturer
        max_side = self.settings.max_image_side

        def job(progress):
            result = capturer.capture(capture_mode)
            payload = None if region else result.to_payload(max_side)
            return result, payload

        self._submit(job, on_ok=lambda out: self._on_captured(out[0], out[1], region), on_err=self._on_capture_failed)

    def _on_captured(self, result: CaptureResult, payload: Optional[ImagePayload], region: bool) -> None:
        if region:
            self._start_region_selection(result)
        else:
            assert payload is not None
            self._apply_capture(result, payload)

    def _on_capture_failed(self, exc: BaseException) -> None:
        message = str(exc) if isinstance(exc, ScreenCaptureError) else f"Screen capture failed: {exc}"
        log.warning("Screen capture unavailable: %s. Continuing with voice-only assistance.", message)
        self.conversation.set_screenshot(None, "")
        self._ensure_window_visible()
        self.window.set_screenshot(None, "")
        self._set_state(AssistantState.IDLE, "Screen unavailable (voice-only mode)")
        if self._listen_after_capture:
            self._start_listening()

    def _start_region_selection(self, result: CaptureResult) -> None:
        screen = find_qscreen_for_monitor(result.monitor)
        selector = RegionSelector(result.image, screen)
        selector.region_selected.connect(lambda rect: self._on_region_selected(result, rect))
        selector.cancelled.connect(self._on_region_cancelled)
        self._selector = selector
        selector.start()

    def _on_region_selected(self, result: CaptureResult, rect) -> None:
        self._selector = None
        try:
            cropped = crop_region(result, rect.x(), rect.y(), rect.width(), rect.height())
        except ScreenCaptureError as exc:
            self._fail(str(exc))
            return
        max_side = self.settings.max_image_side
        self._submit(
            lambda progress: (cropped, cropped.to_payload(max_side)),
            on_ok=lambda out: self._apply_capture(out[0], out[1]),
            on_err=self._on_capture_failed,
        )

    def _on_region_cancelled(self) -> None:
        self._selector = None
        self._ensure_window_visible()
        self._set_state(AssistantState.IDLE, "Selection cancelled")

    def _apply_capture(self, result: CaptureResult, payload: ImagePayload) -> None:
        self.conversation.set_screenshot(payload, result.description())
        self._ensure_window_visible()
        self.window.set_screenshot(pil_to_qimage(result.thumbnail()), result.description())
        self._save_capture(result)
        self._set_state(AssistantState.IDLE)
        if self._listen_after_capture:
            self._start_listening()

    def _save_capture(self, result: CaptureResult) -> None:
        if not self.settings.save_captures:
            return
        try:
            target = paths.captures_dir() / f"screen-{datetime.now():%Y%m%d-%H%M%S}.png"
            result.image.save(target)
            log.info("Saved capture to %s (save_captures is enabled)", target)
        except Exception:
            log.exception("Could not save the capture")

    # ============================================================== listening
    def _start_listening(self, push_to_talk: bool = False) -> None:
        if self.continuous_paused:
            log.info("Not starting listening: session is paused")
            return
        if self.state is AssistantState.SPEAKING:
            log.info("Not starting listening: TTS is currently speaking")
            return
        self._cancel_recording()
        stop, cancel = threading.Event(), threading.Event()
        self._stop_event, self._cancel_event = stop, cancel
        self.window.clear_error()
        self._set_state(AssistantState.LISTENING)
        settings = self.settings
        services = self.services

        def job(progress):
            if settings.earcons:
                services.earcon("start")
                time.sleep(0.22)  # let the beep finish so the mic doesn't hear it
            recorder = services.recorder_factory(settings)
            if hasattr(recorder, "vad"):
                recorder.vad.stop_on_silence = not push_to_talk
            try:
                result = recorder.record(stop, cancel, on_level=progress)
            except RecordingCancelled:
                return None
            if settings.earcons:
                services.earcon("stop")
            return result

        def _on_level(level: float) -> None:
            self.window.set_level(level)
            self.compact_overlay.set_level(level)

        self._submit(
            job,
            on_ok=self._on_recorded,
            on_err=self._on_record_failed,
            on_progress=_on_level,
        )

    def _on_mic_clicked(self) -> None:
        if self.state is AssistantState.LISTENING:
            self._stop_event.set()  # finish and process what was said
            return
        if self.state.busy:
            return
        self._interrupt()
        self._start_listening()

    def _on_record_failed(self, exc: BaseException) -> None:
        msg = str(exc) if isinstance(exc, MicrophoneError) else f"Recording failed: {exc}"
        log.error("Recording failed: %r", exc)
        if self.continuous_listening:
            self.continuous_paused = True
            if self.window.isVisible():
                self.window.show_error(msg)
            else:
                self.compact_overlay.show_error(msg)
            self._set_state(AssistantState.IDLE, "Microphone error")
        else:
            self._fail(msg)

    def _on_recorded(self, result: Optional[RecordingResult]) -> None:
        if result is None:
            if not self.continuous_listening:
                self._set_state(AssistantState.IDLE, "Cancelled")
                self.compact_overlay.dismiss()
            return

        if self.continuous_listening and not self.continuous_paused:
            # Pauses between questions or silence interval:
            if not result.heard_speech or result.reason == "no_speech" or result.peak < 0.01:
                log.debug(
                    "Continuous session: silence in interval (peak=%.3f, reason=%s), continuing listening",
                    result.peak,
                    result.reason,
                )
                if self.state is AssistantState.LISTENING and not self.continuous_paused:
                    self._start_listening()
                return

        if result.peak < 0.01 or not result.heard_speech:
            if result.reason == "user_stop" and result.duration < 0.6:
                log.info("Push-to-talk released quickly without speech (%.2fs); returning to idle", result.duration)
                self._set_state(AssistantState.IDLE)
                if not self.window.isVisible():
                    self.compact_overlay.dismiss()
                return
            self._fail("I couldn't hear you clearly. Could you repeat that?")
            return
        if result.clipping:
            self.window._show_hint("Notice: Microphone volume was very high (clipped). Please speak slightly farther away.", timeout_ms=3500)
        elif result.low_volume:
            self.window._show_hint("Notice: Microphone volume was low. Please speak closer to the microphone.", timeout_ms=3500)
        self._set_state(AssistantState.TRANSCRIBING)
        if not self.window.isVisible():
            self.compact_overlay.show_processing("Transcribing…")
        recognizer = self.services.recognizer
        save = self.settings.save_captures
        audio = result.audio

        def job(progress):
            if save:
                try:
                    save_wav(paths.captures_dir() / f"voice-{datetime.now():%Y%m%d-%H%M%S}.wav", audio)
                except Exception:
                    log.exception("Could not save the recording")
            return recognizer.transcribe(audio, on_loading=lambda: progress("loading_model"))

        self._submit(
            job,
            on_ok=self._on_transcribed,
            on_err=self._on_transcribe_failed,
            on_progress=self._on_transcribe_progress,
        )

    def _on_transcribe_progress(self, payload: object) -> None:
        if payload == "loading_model":
            self.window.set_status("Loading speech model (the first run downloads it)…")

    def _on_transcribe_failed(self, exc: BaseException) -> None:
        self._fail(str(exc) if isinstance(exc, SpeechRecognitionError) else f"Speech recognition failed: {exc}")

    def _on_transcribed(self, text: str) -> None:
        text = (text or "").strip()
        log.info("Recognized speech: %r", text)
        if not text:
            if self.continuous_listening and not self.continuous_paused:
                log.debug("Continuous listening: empty transcription, resuming listening")
                self._start_listening()
                return
            self._fail("I couldn't hear you clearly. Could you repeat that?")
            return
        if getattr(self.services.recognizer, "last_low_confidence", False):
            if not self.window.isVisible():
                self.compact_overlay.show_error("Recognition confidence is low. Please try again.")
                if self.continuous_listening and not self.continuous_paused:
                    QTimer.singleShot(2000, self._resume_continuous_listen_after_tts)
                else:
                    self._set_state(AssistantState.IDLE)
                return
            self._set_state(AssistantState.CONFIRMING)
            self.window.set_transcript(text, 0)
            self.window._show_hint("Recognition confidence is low. Please check or edit before sending.")
            return
        if not self.window.isVisible():
            self._set_state(AssistantState.IDLE)
            self.compact_overlay.show_processing("Thinking…")
            self._on_submitted(text)
            return
        self._set_state(AssistantState.CONFIRMING)
        delay = self.settings.auto_send_delay_ms if self.settings.auto_send_transcript else 0
        self.window.set_transcript(text, delay)

    def _preload_speech(self) -> None:
        recognizer = self.services.recognizer

        def job(progress):
            recognizer.load()

        self._submit(job, on_err=lambda exc: log.warning("Speech model preload failed: %s", exc), use_epoch=False)

    # ================================================================== ask AI
    def _get_ai(self) -> Optional[AIProvider]:
        if self._ai is None:
            try:
                self._ai = self.services.ai_factory(self.env, self.settings)
            except AIEngineError as exc:
                self._fail(str(exc))
                return None
        return self._ai

    def _on_submitted(self, text: str) -> None:
        text = text.strip()
        if not text or self.state in (AssistantState.THINKING, AssistantState.CAPTURING, AssistantState.TRANSCRIBING):
            return
        engine = self._get_ai()
        if engine is None:
            self.window.input.setText(text)
            return

        self._interrupt()
        image = None
        if self.settings.screen_awareness_enabled and self.screen_monitor is not None:
            latest = self.screen_monitor.get_latest_document_capture() or self.screen_monitor.get_latest_capture()
            if latest is not None and self.window.use_screen:
                self.conversation.set_screenshot(latest.payload, latest.description())
                if latest.ocr_text and not text.startswith("[Extracted from"):
                    doc_label = latest.doc_name or (f"{latest.app_name} PDF" if latest.is_pdf else "Document")
                    text = f"[Extracted from {doc_label}]:\n{latest.ocr_text}\n\nQuestion: {text}"
        shot = self.conversation.screenshot
        if shot is not None and self.window.use_screen:
            if self.conversation.turn_count == 0 or self.settings.attach_screen_to_followups:
                image = shot
        request = AIRequest(user_text=text, image=image, history=self.conversation.history())
        self.window.add_user_message(text)
        self._set_state(AssistantState.THINKING)
        self._submit(
            lambda progress: engine.generate(request),
            on_ok=lambda response: self._on_answer(text, response),
            on_err=lambda exc: self._on_ai_failed(text, exc),
        )

    def _on_answer(self, question: str, response: AIResponse) -> None:
        self.conversation.commit_exchange(question, response.text)
        self.window.add_assistant_message(response.text)
        self.compact_overlay.show_response(response.text)
        self._set_state(AssistantState.IDLE)
        if self.settings.speak_responses:
            self._speak_response(response.text)
        elif self.continuous_listening and not self.continuous_paused:
            log.info("Continuous listening: speech disabled, resuming listening")
            QTimer.singleShot(300, self._resume_continuous_listen_after_tts)

    def _speak_response(self, text: str) -> None:
        """Speak the assistant's completed response, avoiding duplicate utterances."""
        cleaned = (text or "").strip()
        if not cleaned:
            return
        if cleaned == self._last_spoken_response:
            log.info("Skipping TTS: response text matches previous utterance")
            if self.continuous_listening and not self.continuous_paused:
                QTimer.singleShot(300, self._resume_continuous_listen_after_tts)
            return
        self._last_spoken_response = cleaned
        try:
            self.services.tts.speak(cleaned)
        except Exception as exc:
            log.exception("Failed to dispatch text-to-speech")
            self._on_tts_error(f"Text-to-speech could not start: {exc}")

    def _on_ai_failed(self, question: str, exc: BaseException) -> None:
        message = str(exc) if isinstance(exc, AIEngineError) else f"Unexpected error: {exc}"
        if not isinstance(exc, AIEngineError):
            log.error("AI request failed: %r", exc, exc_info=exc)
        self.window.retract_last_user_message()
        self._fail(message)
        self.window.input.setText(question)  # let the user retry with one click
        if self.continuous_listening and not self.continuous_paused:
            QTimer.singleShot(2500, self._resume_continuous_listen_after_tts)

    # ============================================================ UI actions
    def _on_cancel(self) -> None:
        self._epoch += 1
        self._ptt_active = False
        self._cancel_recording()
        self.services.tts.stop()
        self.continuous_listening = False
        self.continuous_paused = False
        self.compact_overlay.dismiss()
        self.window.clear_input()
        self._set_state(AssistantState.IDLE, "Cancelled")

    def _on_stop_speaking(self) -> None:
        self.services.tts.stop()
        self.compact_overlay.set_speaking(False)
        if self.state is AssistantState.SPEAKING:
            self._set_state(AssistantState.IDLE)
            if self.continuous_listening and not self.continuous_paused:
                QTimer.singleShot(200, self._resume_continuous_listen_after_tts)

    def _on_new_chat(self) -> None:
        self._epoch += 1
        self._cancel_recording()
        self.services.tts.stop()
        self._last_spoken_response = ""
        self.conversation.clear_history()
        self.window.clear_messages()
        self.window.clear_input()
        self._set_state(AssistantState.IDLE)

    def _on_voice_toggled(self, enabled: bool) -> None:
        self.settings.speak_responses = enabled
        if not enabled:
            self.services.tts.stop()
        self._persist()

    def _on_awareness_toggled(self, enabled: bool) -> None:
        self.settings.screen_awareness_enabled = enabled
        if self.screen_monitor is not None:
            if enabled:
                self.screen_monitor.enable()
                self.screen_monitor.start()
                self.window.set_awareness_state(True, False, "Active")
            else:
                self.screen_monitor.disable()
                self.window.set_awareness_state(False, False, "Off")
        self._persist()

    def _on_awareness_pause_toggled(self) -> None:
        if self.screen_monitor is not None:
            if self.screen_monitor.is_paused:
                self.screen_monitor.resume()
                self.window.set_awareness_state(True, False, "Active")
            else:
                self.screen_monitor.pause()
                self.window.set_awareness_state(True, True, "Paused")

    def _on_screen_monitor_change(self, item: ScreenHistoryItem) -> None:
        QTimer.singleShot(0, lambda: self._apply_monitored_screen(item))

    def _apply_monitored_screen(self, item: ScreenHistoryItem) -> None:
        if not self.window.use_screen:
            return
        self.conversation.set_screenshot(item.payload, item.description())
        self.window.set_screenshot(pil_to_qimage(item.result.thumbnail()), item.description())
        self.window.set_awareness_status(f"Updated: {item.change_type}")

    def _on_screen_monitor_target_change(self, target_info: Any) -> None:
        display = getattr(target_info, "display_label", str(target_info))
        QTimer.singleShot(0, lambda: self.window.set_observing_target(display))

    def _on_window_dismissed(self) -> None:
        """Window closed by the user: end the session and drop the screenshot."""
        self._epoch += 1
        self._ptt_active = False
        self._cancel_recording()
        self.services.tts.stop()
        self._last_spoken_response = ""
        self.conversation.clear()
        self._set_state(AssistantState.IDLE)
        QTimer.singleShot(300, self._clear_hidden_window)

    def _clear_hidden_window(self) -> None:
        if not self.window.isVisible():
            self.window.clear_conversation()

    @Slot(bool)
    def _on_tts_state(self, speaking: bool) -> None:
        self.compact_overlay.set_speaking(speaking)
        if speaking and self.state is AssistantState.IDLE:
            self._set_state(AssistantState.SPEAKING)
        elif not speaking and self.state is AssistantState.SPEAKING:
            self._set_state(AssistantState.IDLE)
            if self.continuous_listening and not self.continuous_paused:
                log.info("TTS completed: resuming continuous listening")
                # Wait 200ms to avoid capturing room echo from speakers
                QTimer.singleShot(200, self._resume_continuous_listen_after_tts)

    def _resume_continuous_listen_after_tts(self) -> None:
        if self.continuous_listening and not self.continuous_paused and self.state is AssistantState.IDLE:
            if not self.window.isVisible():
                self.compact_overlay.show_listening()
            self._start_listening()

    @Slot(str)
    def _on_tts_error(self, message: str) -> None:
        err_msg = message + " You can turn off voice responses with the speaker button."
        if self.window.isVisible():
            self.window.show_error(err_msg)
        else:
            self.compact_overlay.show_error(err_msg)
        if self.continuous_listening and not self.continuous_paused:
            QTimer.singleShot(1000, self._resume_continuous_listen_after_tts)

    # ================================================================ settings
    def _persist(self) -> None:
        if not self.persist_settings:
            return
        try:
            self.settings.save()
        except OSError as exc:
            self._announce("Could not save settings", str(exc), critical=True)

    def open_settings(self) -> None:
        if self._settings_dialog is not None:
            self._settings_dialog.raise_()
            return
        dialog = SettingsDialog(self.settings, self.env)
        self._settings_dialog = dialog
        try:
            if dialog.exec() and dialog.result_settings is not None:
                self.apply_settings(dialog.result_settings)
        finally:
            self._settings_dialog = None

    def apply_settings(self, new: Settings) -> None:
        old, self.settings = self.settings, new
        self.conversation.max_turns = new.history_turns
        self._ai = None  # rebuilt lazily with the (possibly new) model

        if (
            new.hotkey != old.hotkey
            or new.hold_threshold_ms != old.hold_threshold_ms
            or new.hold_to_talk != old.hold_to_talk
        ) and self.services.hotkey is not None:
            self._ptt_active = False
            if not self.services.hotkey.start(new.hotkey, hold_threshold_ms=new.hold_threshold_ms):
                # The failure was already announced; fall back to the previous shortcut.
                self.settings.hotkey = old.hotkey
                self.services.hotkey.start(old.hotkey, hold_threshold_ms=old.hold_threshold_ms)
        if self.services.recognizer.reconfigure(new.whisper_model, new.whisper_device) and new.preload_speech_model:
            self._preload_speech()
        self.services.tts.configure(rate=new.tts_rate, volume=new.tts_volume)
        if not new.speak_responses:
            self.services.tts.stop()
        self.window.set_voice_enabled(new.speak_responses)
        self.window.set_hotkey_hint(self._hotkey_display())
        if (
            new.screen_awareness_enabled != old.screen_awareness_enabled
            or new.screen_awareness_interval != old.screen_awareness_interval
            or new.excluded_windows != old.excluded_windows
        ):
            if self.screen_monitor is not None:
                self.screen_monitor.set_interval(new.screen_awareness_interval)
                self.screen_monitor.set_excluded_windows(new.excluded_windows)
                if new.screen_awareness_enabled:
                    self.screen_monitor.enable()
                    self.screen_monitor.start()
                    self.window.set_awareness_state(True, False, "Active")
                else:
                    self.screen_monitor.disable()
                    self.window.set_awareness_state(False, False, "Off")
        if self.tray:
            self.tray.set_hotkey_text(self._hotkey_display())
        self._persist()
        log.info("Settings applied")

    @staticmethod
    def _open_logs() -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(paths.logs_dir())))