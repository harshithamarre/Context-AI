"""``python main.py --doctor``: checks the installation without starting the GUI."""

from __future__ import annotations

import importlib
import importlib.metadata as metadata
import platform
import sys

from app import paths
from app.hotkey import parse_hotkey
from app.settings import EnvConfig, Settings

OK, WARN, FAIL = "[ OK ]", "[WARN]", "[FAIL]"

_PACKAGES = [
    ("PySide6", "PySide6"),
    ("mss", "mss"),
    ("Pillow", "PIL"),
    ("numpy", "numpy"),
    ("faster-whisper", "faster_whisper"),
    ("google-genai", "google.genai"),
    ("sounddevice", "sounddevice"),
    ("pyttsx3", "pyttsx3"),
    ("python-dotenv", "dotenv"),
]


def _line(tag: str, text: str) -> None:
    print(f"{tag} {text}")


def run_diagnostics(check_api: bool = False) -> int:
    """Print a report. Returns the number of FAIL items (0 = ready to run)."""
    failures = 0
    print("ContextAI diagnostics\n" + "-" * 21)
    _line(OK if sys.version_info >= (3, 11) else FAIL, f"Python {platform.python_version()} ({platform.system()})")
    if sys.version_info < (3, 11):
        failures += 1

    for dist, module in _PACKAGES:
        try:
            importlib.import_module(module)
            version = metadata.version(dist)
            _line(OK, f"{dist} {version}")
        except OSError as exc:  # e.g. PortAudio missing
            failures += 1
            _line(FAIL, f"{dist}: installed but failed to load ({exc})")
        except Exception as exc:
            failures += 1
            _line(FAIL, f"{dist}: not importable ({exc}). Run: pip install -r requirements.txt")

    env = EnvConfig.load()
    settings = Settings.load()
    provider = settings.effective_provider(env)
    _line(OK, f"AI provider: {provider}")
    _line(OK if env.loaded_files else WARN, f".env files read: {', '.join(env.loaded_files) or 'none found'}")

    if provider == "gemini":
        if env.has_api_key:
            _line(OK, f"GEMINI_API_KEY is set ({len(env.api_key)} characters, value hidden)")
        else:
            failures += 1
            _line(FAIL, "GEMINI_API_KEY is not set (copy .env.example to .env and add your key)")
        _line(OK, f"Gemini model: {settings.effective_model(env)}")
    elif provider in ("http_backend", "fastapi", "remote"):
        backend_url = settings.effective_backend_url(env)
        if backend_url:
            _line(OK, f"Backend URL: {backend_url}")
            if env.backend_api_key:
                _line(OK, f"Backend API key is set ({len(env.backend_api_key)} characters, value hidden)")
        else:
            failures += 1
            _line(FAIL, "BACKEND_URL is not set (set BACKEND_URL in .env or Settings)")
        _line(OK, f"Remote model: {settings.effective_model(env)}")
    elif provider == "local":
        _line(OK, "Local AI provider active (offline dev mode, no credentials needed)")
        _line(OK, f"Local model: {settings.effective_model(env)}")

    _line(OK, f"Settings file: {paths.settings_file()}")
    _line(OK, f"Log folder: {paths.logs_dir()}")

    try:
        combo = parse_hotkey(settings.hotkey)
        tag = OK if sys.platform == "win32" else WARN
        note = "" if sys.platform == "win32" else " (global shortcuts work on Windows only)"
        _line(tag, f"Shortcut: {combo.display}{note}")
    except ValueError as exc:
        failures += 1
        _line(FAIL, f"Shortcut '{settings.hotkey}' is invalid: {exc}")

    try:
        from core.screen_capture import ScreenCapturer

        monitors = ScreenCapturer().list_monitors()
        _line(OK, f"Monitors: {', '.join(m.label for m in monitors) or 'none'}")
    except Exception as exc:
        _line(WARN, f"Screen capture unavailable here: {exc}")

    try:
        from core.audio_recorder import list_input_devices

        devices = list_input_devices()
        if devices:
            _line(OK, "Microphones: " + "; ".join(d.name + (" *" if d.is_default else "") for d in devices))
        else:
            _line(WARN, "No microphone detected")
    except Exception as exc:
        _line(WARN, f"Audio input unavailable: {exc}")

    try:
        from core.text_to_speech import TextToSpeech

        voices = TextToSpeech().list_voices()
        _line(OK if voices else WARN, f"Text-to-speech voices: {len(voices)}")
    except Exception as exc:
        _line(WARN, f"Text-to-speech unavailable: {exc}")

    _line(OK, f"Speech model: {settings.whisper_model} on {settings.whisper_device} (downloaded on first use)")

    if check_api:
        if provider == "gemini" and not env.has_api_key:
            _line(FAIL, "Skipping API check: no Gemini key")
            failures += 1
        elif provider in ("http_backend", "fastapi", "remote") and not settings.effective_backend_url(env):
            _line(FAIL, "Skipping API check: no backend URL configured")
            failures += 1
        else:
            try:
                from core.ai_engine import create_ai_provider

                engine = create_ai_provider(
                    provider=provider,
                    model=settings.effective_model(env),
                    api_key=env.api_key,
                    backend_url=settings.effective_backend_url(env),
                    backend_api_key=env.backend_api_key,
                )
                reply = engine.check_connection()
                _line(OK, f"AI check replied: {reply[:60]!r}")
            except Exception as exc:
                failures += 1
                _line(FAIL, f"AI check failed: {exc}")
    else:
        _line(WARN, "AI connection not tested (run with --check-api to test active provider)")

    print("\n" + ("Ready to run." if failures == 0 else f"{failures} problem(s) found. See messages above."))
    return failures
