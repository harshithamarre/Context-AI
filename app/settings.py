"""User settings (JSON, editable in the Settings dialog) and ``.env`` loading.

* ``EnvConfig``  - secrets/config from environment variables / ``.env``
  (``GEMINI_API_KEY``, ``GEMINI_MODEL``). The key is *never* written to
  settings.json, never shown in the UI and never logged.
* ``Settings``   - everything else the user can change; stored in
  ``%APPDATA%\\ContextAI\\settings.json``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from dotenv import load_dotenv

from app import paths
from app.logging_setup import register_secret

log = logging.getLogger(__name__)

DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_HOTKEY = "ctrl+shift+space"
DEFAULT_AI_PROVIDER = "gemini"
SUPPORTED_AI_PROVIDERS = ("gemini", "http_backend", "local")

PLACEHOLDER_KEYS = {"", "your_api_key_here"}
PLACEHOLDER_MODELS = {"", "your_supported_vision_model"}

WHISPER_MODELS = ("tiny.en", "base.en", "small.en", "medium.en", "tiny", "base", "small", "medium")
WHISPER_DEVICES = ("cpu", "auto", "cuda")
CAPTURE_MODES = ("active_monitor", "all_monitors", "region")
CAPTURE_MODE_LABELS = {
    "active_monitor": "Active monitor (the one with your focused window)",
    "all_monitors": "All monitors combined",
    "region": "Let me select a region each time",
}


@dataclass
class EnvConfig:
    """Values that come from the environment / ``.env`` file."""

    api_key: str = ""
    model: str = DEFAULT_MODEL
    ai_provider: str = DEFAULT_AI_PROVIDER
    backend_url: str = ""
    backend_api_key: str = ""
    loaded_files: list[str] = field(default_factory=list)

    @classmethod
    def load(cls) -> "EnvConfig":
        loaded: list[str] = []
        for candidate in paths.env_file_candidates():
            try:
                if candidate.is_file():
                    load_dotenv(candidate, override=False, encoding="utf-8")
                    loaded.append(str(candidate))
            except OSError as exc:
                log.warning("Could not read %s: %s", candidate, exc)

        api_key = os.environ.get("GEMINI_API_KEY", "").strip().strip("\"'")
        if api_key.lower() in PLACEHOLDER_KEYS:
            api_key = ""
        model = os.environ.get("GEMINI_MODEL", "").strip().strip("\"'")
        if model.lower() in PLACEHOLDER_MODELS:
            model = DEFAULT_MODEL

        ai_provider = os.environ.get("AI_PROVIDER", DEFAULT_AI_PROVIDER).strip().lower()
        if ai_provider not in SUPPORTED_AI_PROVIDERS:
            ai_provider = DEFAULT_AI_PROVIDER

        backend_url = os.environ.get("BACKEND_URL", "").strip().strip("\"'")
        backend_api_key = os.environ.get("BACKEND_API_KEY", "").strip().strip("\"'")

        register_secret(api_key)
        register_secret(backend_api_key)
        return cls(
            api_key=api_key,
            model=model,
            ai_provider=ai_provider,
            backend_url=backend_url,
            backend_api_key=backend_api_key,
            loaded_files=loaded,
        )

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    def problems(self, provider: str = "") -> list[str]:
        """Human-readable configuration problems (empty list = fine)."""
        issues: list[str] = []
        active = (provider or self.ai_provider or DEFAULT_AI_PROVIDER).strip().lower()
        if active == "gemini":
            if not self.has_api_key:
                searched = ", ".join(str(p) for p in paths.env_file_candidates())
                issues.append(
                    "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key "
                    f"(searched: {searched})."
                )
        elif active in ("http_backend", "fastapi", "remote"):
            if not self.backend_url:
                issues.append(
                    "BACKEND_URL is not set. Set BACKEND_URL in your .env file or Settings."
                )
        return issues


@dataclass
class Settings:
    """Persisted user preferences."""

    # Activation
    hotkey: str = DEFAULT_HOTKEY
    hold_to_talk: bool = True
    hold_threshold_ms: int = 200
    capture_mode: str = "active_monitor"
    auto_listen: bool = True

    # Screen capture
    max_image_side: int = 2000          # longest edge sent to Gemini (pixels)
    attach_screen_to_followups: bool = True

    # Continuous screen awareness (background monitor)
    screen_awareness_enabled: bool = True  # Continuous screen awareness enabled by default
    screen_awareness_interval: float = 1.5   # Periodic screenshot interval (seconds)
    screen_change_threshold: float = 0.015   # Difference threshold for meaningful changes (1.5%)
    screen_history_size: int = 8             # Max rolling history entries kept in memory
    excluded_windows: list[str] = field(
        default_factory=lambda: [
            "*password*", "*keepass*", "*1password*", "*bitwarden*",
            "*incognito*", "*inprivate*", "*private browsing*",
        ]
    )

    # Microphone / speech recognition
    input_device: str = ""              # "" = system default (device *name*)
    whisper_model: str = "base.en"
    whisper_device: str = "cpu"
    silence_seconds: float = 1.5
    max_record_seconds: float = 60.0
    preload_speech_model: bool = True
    auto_send_transcript: bool = True
    auto_send_delay_ms: int = 1800
    earcons: bool = True                # short start/stop beeps (sounddevice)

    # AI
    ai_provider: str = ""               # "" = use AI_PROVIDER from env (or "gemini")
    backend_url: str = ""               # "" = use BACKEND_URL from env
    model_override: str = ""            # "" = use GEMINI_MODEL / default
    history_turns: int = 10

    # Voice output
    speak_responses: bool = True
    tts_rate: int = 180
    tts_volume: float = 1.0

    # Privacy: off by default. Nothing is written to disk unless enabled.
    save_captures: bool = False

    def validate(self) -> "Settings":
        """Clamp / repair values so a hand-edited file can't break the app."""
        defaults = Settings()
        if self.ai_provider and self.ai_provider not in SUPPORTED_AI_PROVIDERS:
            self.ai_provider = defaults.ai_provider
        if self.capture_mode not in CAPTURE_MODES:
            self.capture_mode = defaults.capture_mode
        if self.whisper_model not in WHISPER_MODELS:
            self.whisper_model = defaults.whisper_model
        if self.whisper_device not in WHISPER_DEVICES:
            self.whisper_device = defaults.whisper_device
        self.hotkey = (self.hotkey or "").strip().lower() or DEFAULT_HOTKEY
        self.hold_threshold_ms = int(min(max(self.hold_threshold_ms, 100), 1000))
        self.max_image_side = int(min(max(self.max_image_side, 640), 4096))
        self.silence_seconds = float(min(max(self.silence_seconds, 0.5), 5.0))
        self.max_record_seconds = float(min(max(self.max_record_seconds, 5.0), 300.0))
        self.auto_send_delay_ms = int(min(max(self.auto_send_delay_ms, 500), 10000))
        self.history_turns = int(min(max(self.history_turns, 0), 40))
        self.tts_rate = int(min(max(self.tts_rate, 80), 320))
        self.tts_volume = float(min(max(self.tts_volume, 0.0), 1.0))
        return self

    def effective_model(self, env: EnvConfig) -> str:
        return self.model_override.strip() or env.model or DEFAULT_MODEL

    def effective_provider(self, env: EnvConfig) -> str:
        return (self.ai_provider.strip() or env.ai_provider or DEFAULT_AI_PROVIDER).strip().lower()

    def effective_backend_url(self, env: EnvConfig) -> str:
        return (self.backend_url.strip() or env.backend_url or "").strip()

    # ---- persistence -------------------------------------------------
    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or paths.settings_file()
        settings = cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return settings.validate()
        except (OSError, ValueError) as exc:
            log.warning("Ignoring unreadable settings file %s: %s", path, exc)
            return settings.validate()
        if isinstance(raw, dict):
            known = {f.name: f for f in fields(cls)}
            for key, value in raw.items():
                if key not in known:
                    continue
                current = getattr(settings, key)
                try:
                    if isinstance(current, bool):
                        setattr(settings, key, bool(value))
                    elif isinstance(current, int):
                        setattr(settings, key, int(value))
                    elif isinstance(current, float):
                        setattr(settings, key, float(value))
                    else:
                        setattr(settings, key, str(value))
                except (TypeError, ValueError):
                    log.warning("Ignoring invalid value for setting %r", key)
        return settings.validate()

    def save(self, path: Path | None = None) -> None:
        path = path or paths.settings_file()
        tmp = path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(asdict(self.validate()), indent=2), encoding="utf-8")
            tmp.replace(path)
        except OSError as exc:
            log.error("Could not save settings to %s: %s", path, exc)
            raise

    def copy(self) -> "Settings":
        return Settings(**asdict(self))