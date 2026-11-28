import json

from app.logging_setup import redact, register_secret
from app.settings import DEFAULT_MODEL, EnvConfig, Settings


def test_defaults_are_valid():
    s = Settings()
    assert s.validate().hotkey == "ctrl+shift+space"
    assert s.save_captures is False  # privacy: nothing stored unless enabled


def test_roundtrip(tmp_path):
    path = tmp_path / "s.json"
    s = Settings(hotkey="ctrl+alt+a", whisper_model="small.en", speak_responses=True)
    s.save(path)
    loaded = Settings.load(path)
    assert loaded.hotkey == "ctrl+alt+a"
    assert loaded.whisper_model == "small.en"
    assert loaded.speak_responses is True


def test_invalid_values_are_repaired(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"whisper_model": "gigantic", "tts_rate": 9999, "capture_mode": "nope", "bogus": 1}))
    s = Settings.load(path)
    assert s.whisper_model == "base.en"
    assert s.tts_rate == 320
    assert s.capture_mode == "active_monitor"


def test_corrupt_file_falls_back_to_defaults(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{not json")
    assert Settings.load(path).hotkey == "ctrl+shift+space"


def test_api_key_never_written_to_settings(tmp_path):
    path = tmp_path / "s.json"
    Settings().save(path)
    assert "api" not in path.read_text().lower()


def test_env_placeholders_are_treated_as_unset(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "your_api_key_here")
    monkeypatch.setenv("GEMINI_MODEL", "your_supported_vision_model")
    env = EnvConfig.load()
    assert not env.has_api_key
    assert env.model == DEFAULT_MODEL
    assert env.problems()


def test_env_real_values(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyFAKEFAKEFAKEFAKEFAKEFAKE12345678")
    monkeypatch.setenv("GEMINI_MODEL", "some-model")
    env = EnvConfig.load()
    assert env.has_api_key and env.model == "some-model" and not env.problems()


def test_model_override_wins():
    env = EnvConfig(api_key="k" * 10, model="from-env")
    assert Settings().effective_model(env) == "from-env"
    assert Settings(model_override="mine").effective_model(env) == "mine"


def test_secrets_are_redacted_from_text():
    register_secret("super-secret-value-123")
    assert "super-secret" not in redact("key=super-secret-value-123 failed")
    assert "AIza" not in redact("url?key=AIzaSyABCDEFGHIJKLMNOPQRSTUVWXYZ012345")


def test_provider_settings_defaults_and_validation(tmp_path):
    s = Settings()
    env = EnvConfig()
    assert s.ai_provider == ""
    assert s.effective_provider(env) == "gemini"
    assert s.backend_url == ""

    # Unknown provider repairs to empty / fallback
    s_invalid = Settings(ai_provider="nonexistent_engine")
    assert s_invalid.validate().ai_provider == ""

    # Valid providers preserved
    s_backend = Settings(ai_provider="http_backend", backend_url="http://localhost:8000/api")
    assert s_backend.validate().ai_provider == "http_backend"
    assert s_backend.effective_provider(env) == "http_backend"
    assert s_backend.backend_url == "http://localhost:8000/api"

    # Persistence roundtrip
    path = tmp_path / "settings_provider.json"
    s_backend.save(path)
    loaded = Settings.load(path)
    assert loaded.ai_provider == "http_backend"
    assert loaded.backend_url == "http://localhost:8000/api"


def test_env_backend_and_provider_loading(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "http_backend")
    monkeypatch.setenv("BACKEND_URL", "http://mybackend:5000/chat")
    monkeypatch.setenv("BACKEND_API_KEY", "secret-token-xyz")
    env = EnvConfig.load()
    assert env.ai_provider == "http_backend"
    assert env.backend_url == "http://mybackend:5000/chat"
    assert env.backend_api_key == "secret-token-xyz"
    # Ensure backend_api_key was registered as secret
    assert "secret-token-xyz" not in redact("Bearer secret-token-xyz auth failed")


def test_problems_reports_based_on_active_provider(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("BACKEND_URL", raising=False)

    # Provider = gemini without key
    env_gemini = EnvConfig(api_key="", ai_provider="gemini")
    assert any("GEMINI_API_KEY" in p for p in env_gemini.problems())

    # Provider = http_backend without URL
    env_backend = EnvConfig(ai_provider="http_backend", backend_url="")
    assert any("BACKEND_URL" in p for p in env_backend.problems())

    # Provider = http_backend with URL
    env_backend_ok = EnvConfig(ai_provider="http_backend", backend_url="http://localhost:8000")
    assert not env_backend_ok.problems()

    # Provider = local needs no keys or URLs
    env_local = EnvConfig(ai_provider="local")
    assert not env_local.problems()
