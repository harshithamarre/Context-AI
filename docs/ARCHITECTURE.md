# ContextAI architecture (for contributors and AI coding agents)

## Layers and dependency rule

```
main.py ──> app/  ──> ui/ ──> (PySide6)
              │
              └────> core/   (no Qt imports; pure Python services)
```

* `core/` must never import `PySide6`, `app` or `ui`. It is unit-testable without a GUI.
* `ui/` only displays state and emits signals. No capture/audio/AI calls.
* `app/application.py` is the **only** place that connects the pieces.

## Module map

| Module | Responsibility |
|---|---|
| `core/screen_capture.py` | MSS capture, active-monitor choice, region crop, PNG/JPEG encoding |
| `core/audio_recorder.py` | sounddevice recording, energy-based silence detection, device listing |
| `core/speech_recognition.py` | Faster-Whisper wrapper (lazy load, thread-safe) |
| `core/ai_engine.py` | `AIProvider` interface + `GeminiEngine`; error classification and retries |
| `core/prompts.py` | System prompt and user-prompt wrapper |
| `core/conversation.py` | History + latest screenshot (memory only) |
| `core/text_to_speech.py` | pyttsx3 on a dedicated thread, sentence-wise so Stop is responsive |
| `core/audio_player.py` | Start/stop beeps through sounddevice |
| `app/hotkey.py` | `parse_hotkey` + Win32 `RegisterHotKey` message-loop thread |
| `app/application.py` | Controller / state machine / job orchestration |
| `app/workers.py` | `QRunnable` helper that reports back via signals |
| `app/overlay.py` | Full-screen region selector |
| `app/tray.py` | Tray icon + menu |
| `app/settings.py` | `Settings` (JSON) and `EnvConfig` (.env) |
| `app/diagnostics.py` | `python main.py --doctor` |
| `ui/floating_window.py` | The floating window |
| `ui/settings_dialog.py` | Settings dialog |
| `ui/styles.py`, `ui/icons.py`, `ui/components/` | Theme, icons, level meter, image helpers |

(The suggested `ui/main_window.py` was intentionally omitted: the app is tray-first and the
floating window is the only main window. `app/overlay.py` is the region selector.)

## Data flow of one question

```
hotkey ─> activate() ─> capture worker (MSS -> PNG bytes)
       ─> window.present() + thumbnail
       ─> record worker (sounddevice, silence stop) ─> transcribe worker (Faster-Whisper)
       ─> transcript shown in editable box (auto-send countdown, any edit cancels)
       ─> submit ─> AI worker: GeminiEngine.generate(AIRequest(text, screenshot, history))
       ─> answer in window ─> optional TTS ─> follow-up reuses history + screenshot
```

## Concurrency rules

* Never block the GUI thread. Run slow work with `ContextAIApp._submit(fn, on_ok, on_err)`.
* Results from a stale job are dropped via `self._epoch`; bump it when cancelling.
* Widgets are touched only from the GUI thread. Worker threads talk through signals
  (`WorkerSignals`, `ContextAIApp.tts_state_changed`).
* `mss` objects are created per call, inside the worker.

## Privacy invariants (keep them when extending)

* No capture happens without user activation. No polling or recording loops.
* Screenshots/audio exist only in memory unless `Settings.save_captures` is on.
* The API key lives only in the environment/.env. It is redacted from logs
  (`app/logging_setup.py`), never saved in settings.json, never shown in the UI.
* The window hides itself from captures (`WDA_EXCLUDEFROMCAPTURE`) or is hidden while capturing.

## Extension points

* **New AI provider**: subclass `AIProvider`, return it from `Services.ai_factory`.
* **Streaming answers**: add a streaming method on the provider and append to the window.
* **Other languages**: `SpeechRecognizer(language=...)` plus a multilingual Whisper model
  (names without `.en`).
* **Wake word / continuous listening**: deliberately not implemented (privacy).

## Testing seams

`Services` (capturer, recognizer, tts, recorder_factory, ai_factory, hotkey, earcon) can be replaced
with fakes; `tests/test_pipeline.py` does exactly that to run the whole workflow headlessly.

## Known gaps

See "Verification status" in the README.
