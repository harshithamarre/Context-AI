# ContextAI – Context-Aware Voice Assistant

A voice-first Windows desktop assistant that lives in the system tray. Press a global shortcut
(default **Ctrl + Shift + Space**) in *any* application. ContextAI captures the screen, listens to
your question, sends both to Google Gemini, and shows the answer in a small floating window,
without switching applications.

> **Example:** a student has an aptitude question open in a PDF, presses the shortcut and says
> "Explain how to solve this step by step". The answer appears next to the PDF.

## Features

- Runs in the background with a tray icon; configurable global shortcut (Win32 `RegisterHotKey`)
- Screen context: active monitor, all monitors, or a **selected region**; never captured without activation
- Voice input with **Faster-Whisper** (English), silence detection, stop/cancel, editable transcript
- Multimodal **Gemini** answers using screenshot + transcript + conversation history; follow-ups keep context
- Floating, always-on-top, resizable dark window with listening meter, busy bar, copy button, text input
- Optional spoken answers (**pyttsx3**, offline) with mute and a Stop button
- Settings dialog: shortcut, microphone, speech model size/device, Gemini model, voice, capture, privacy
- Privacy by design: clear capture/microphone indicators, nothing saved unless you enable it, API key never shown or logged
- The assistant's own window is excluded from screenshots

## Technology

Python 3.11+, PySide6, MSS, Faster-Whisper, `google-genai` (Gemini), Pillow, sounddevice, pyttsx3,
python-dotenv, PyInstaller. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the module map.

## Requirements

- Windows 10 (2004+) or 11. Other OSes can run the tests and `--doctor`, but the global shortcut is Windows-only.
- Python **3.11, 3.12 or 3.13** (3.13 is confirmed working).
- A Gemini API key: <https://aistudio.google.com/apikey>
- Internet access on first run: Faster-Whisper downloads the speech model once (base.en ≈ 145 MB).

## Setup (Windows PowerShell)

```powershell
# 1. Check Python version (3.11, 3.12 or 3.13 required)
python --version

# 2. Go to the project folder
cd C:\path\to\contextai

# 3. Create and activate a virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
#   If activation is blocked:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 4. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt          # runtime
# pip install -r requirements-dev.txt    # also tests + PyInstaller

# 5. Configure the Gemini API key
Copy-Item .env.example .env
notepad .env                              # set GEMINI_API_KEY (and optionally GEMINI_MODEL)

# 6. Check everything is in place
python main.py --doctor
python main.py --doctor --check-api       # also sends one tiny request to Gemini

# 7. Run
python main.py
```

`.env` is searched in the current folder, next to `main.py`/the `.exe`, and in `%APPDATA%\ContextAI`.
`GEMINI_MODEL` may be any current Gemini model that accepts images; if left as the placeholder,
the built-in default `gemini-2.5-flash` is used. Model names change over time, so confirm in Google's documentation.

## Using it

1. Start `python main.py`. A tray icon appears (look in the `^` overflow area). It is a violet/blue rounded square with three bars.
2. Open any PDF, browser, editor, or document.
3. Press **Ctrl + Shift + Space**. The screen is captured (thumbnail and caption confirm it), the window opens, the microphone turns on (red meter).
4. Ask your question. Recording stops after a pause (or click the ■ button).
5. The recognised text appears in the box. It is sent after a short countdown. **Edit it** or press **Esc** to stop the countdown.
6. Read the answer; ask follow-ups by voice (🎤) or typing. Pressing the shortcut again re-captures the screen and keeps the conversation.
7. **✕** or **Esc** closes the window and ends the session (screenshot and history are discarded).

Window controls: 🔊 speak answers · ＋ new conversation · ⚙ settings · *Recapture* · *Select region* ·
*Include screen* (untick to ask without a screenshot) · *Copy answer* · *Cancel* · *Stop speaking*.
Tray menu: Ask, Select region, Settings, Open logs folder, Quit.

## Testing

```powershell
pip install -r requirements-dev.txt
python -m pytest                    # everything (headless, no microphone or API key needed)
python -m pytest tests\test_ai_engine.py -v
python -m pytest tests\test_audio.py
python -m pytest tests\test_screen_capture.py
python -m pytest tests\test_pipeline.py     # whole workflow with fake hardware/network
python -m pyflakes .                         # static check for import/name errors
```

Manual checklist (needs real hardware, so run once on your machine):

| # | Check | How |
|---|---|---|
| 1 | Launches | `python main.py` – tray icon appears, no errors in the console |
| 2 | Tray works | Right-click the icon: Ask / Settings / Quit |
| 3 | Shortcut works elsewhere | Focus Notepad or a browser, press Ctrl+Shift+Space – window appears |
| 4 | Capture | Thumbnail matches the screen; the assistant window is *not* in it |
| 5 | Microphone | Meter moves while you talk |
| 6 | Speech recognition | Transcript matches what you said |
| 7 | Gemini gets both | Ask "What is the title of this page?" and get a screen-specific answer |
| 8 | Follow-up | Ask "and the next one?" without re-explaining |
| 9 | Responsiveness | Drag/resize the window while it says *Thinking* |
| 10 | TTS | Click 🔊, ask something, hear the answer; *Stop speaking* works |

## Verification status (honest summary)

Built and checked in a **Linux sandbox without a Windows desktop, microphone, or Gemini credentials**.

| Area | Status |
|---|---|
| Syntax, imports, static analysis (`compileall`, `pyflakes`) | ✅ Clean |
| Automated tests: 100+ (settings, capture, audio logic, speech wrapper, Gemini request building and error handling, conversation, TTS, hotkey parsing, UI, full controller pipeline) | ✅ Pass |
| App launches (headless Qt), `--doctor`, missing-key / offline-model / no-microphone error paths | ✅ Verified |
| Real MSS screen capture (under a virtual X display) | ✅ Verified on Linux; same API on Windows |
| pyttsx3 with a real engine (espeak) | ✅ Engine creation/voices only; nothing audible was heard |
| **Real Gemini API call** (needs your key) | ❌ **Not tested.** Request building and error handling are tested against a fake client |
| **Real Faster-Whisper transcription** (needs model download) | ❌ **Not tested.** The wrapper is tested with a fake model |
| **Real microphone recording** | ❌ **Not tested.** Silence detection and the recorder loop are tested with synthetic audio and a fake stream |
| **Global shortcut (`RegisterHotKey`), tray icon, capture exclusion, Windows SAPI5 voice** | ❌ **Not testable off Windows.** Code follows the Win32 API; please run the manual checklist |
| **PyInstaller executable** | ❌ **Not built.** `build_exe.ps1` is provided but unverified |

If something in the untested rows fails, `python main.py --debug` and the log file (tray → *Open logs folder*)
will show why. Please fix it before relying on it.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `GEMINI_API_KEY is not set` | Create `.env` from `.env.example`, add the key, restart. Run `python main.py --doctor`. |
| "Gemini rejected the API key" | Key typo, or the Gemini API is not enabled for it. Create a fresh key in AI Studio. |
| "model … was not found" | Set `GEMINI_MODEL` in `.env` (or Settings → Gemini model) to a current image-capable model. |
| Rate limit / quota | Wait a moment, or check your quota in AI Studio. |
| Shortcut does nothing / "already used by another application" | Another app owns it. Choose another in Settings (e.g. `ctrl+alt+a`). |
| "I didn't hear anything" | Pick the right microphone in Settings; check Windows *Settings → Privacy & security → Microphone → Let desktop apps access your microphone*. |
| First answer is slow to start | The Whisper model is downloading/loading. Keep *Load the speech model at startup* on, or use `tiny.en`. |
| "Could not load the speech model" | No internet on first run, or a CUDA problem: set *Run speech model on* to `cpu`. |
| Speech is inaccurate | Use `small.en` (slower), reduce background noise, or fix the transcript before it sends. |
| No spoken answer | Click 🔊; check Windows has a voice installed (Settings → Time & language → Speech). |
| Window shows up in screenshots | Capture exclusion needs Windows 10 2004+. On older versions ContextAI hides the window for a moment while capturing. |
| `PortAudio library not found` | `pip install --force-reinstall sounddevice` |
| Install errors for `av`/`ctranslate2` | Use Python 3.11 or 3.12, update pip, and retry. |
| App already running | Only one instance runs; check the tray. |
| Blank/garbled text | Install the *Segoe UI* font (default on Windows). |

Files: settings `%APPDATA%\ContextAI\settings.json`, logs `%APPDATA%\ContextAI\logs\contextai.log`.
Screenshots/recordings go to `%APPDATA%\ContextAI\captures` **only** if enabled in Settings → Privacy.

## Privacy

- The screen is captured **only** after you press the shortcut or use a button; there is no background monitoring.
- The screenshot and your question are sent to Google's Gemini API. Avoid using ContextAI with sensitive content you would not send to Google.
- Screenshots and audio are kept in memory only. Closing the window discards them (unless *save to disk* is on).
- The API key is read from `.env`, hidden from the UI, and redacted from logs.
- Speech recognition runs locally; only text (and the screenshot) leaves your machine.

## Package as a Windows executable

```powershell
pip install -r requirements-dev.txt
.\build_exe.ps1
# Result: dist\ContextAI\ContextAI.exe  (put .env next to it)
```
This script is untested (see Verification status). If the exe misses a module, add `--collect-all <package>`.

## Project structure

```
contextai/
  main.py                 entry point (--doctor, --show, --debug)
  app/                    controller, tray, hotkey, workers, region overlay, settings, diagnostics
  core/                   screen capture, audio, speech, AI, conversation, TTS (no Qt)
  ui/                     floating window, settings dialog, theme, icons, components/
  assets/icons/           generated icons (tools/generate_icons.py)
  tests/                  pytest suite
  docs/ARCHITECTURE.md    layers, data flow, extension points
  requirements*.txt  .env.example  pyproject.toml  build_exe.ps1
```

## Continue in Google Antigravity (or any VS Code–style editor)

1. *File → Open Folder…* and choose the `contextai` folder.
2. Create the venv (setup steps above); select `.venv\Scripts\python.exe` as the interpreter.
3. Pytest is preconfigured (`.vscode/settings.json`); launch configs are in `.vscode/launch.json`.
4. Point the agent at `docs/ARCHITECTURE.md`. It states the layering rule, threading rules and privacy invariants to preserve.

## Known limitations

- English only by default (multilingual needs a non-`.en` Whisper model and a language setting).
- Silence detection is energy-based; in noisy rooms use the ■ button to end recording.
- Answers are not streamed; the full reply appears when Gemini finishes.
- Math is shown as plain text (no LaTeX rendering).
- Some protected content (DRM video, secure desktop/UAC prompts) may capture as black.
