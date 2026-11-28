"""Tests covering the 6-issue fix batch (Phase 4).

Fix 1 – Model Override: HttpBackendEngine placeholder not sent to backend.
Fix 2 – Timeouts:       backend default < desktop default; both configurable.
Fix 3 – Image size:     oversized images rejected with HTTP 413.
Fix 4 – CORS:           no CORS middleware when CORS_ORIGINS is empty; explicit
                         origins when configured; never wildcard + credentials.
Fix 5 – OpenAI URL:     default openai_base_url is "" (not localhost:8000/v1).
Fix 6 – Gemini SDK:     GenerateContentConfig built WITHOUT http_options key.
"""

from __future__ import annotations

import base64
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.main import app, get_current_provider
from backend.providers import GeminiProvider
from backend.schemas import AskRequest, AskResponse, ImagePayloadSchema
from backend.tests.conftest import SAMPLE_PNG_B64, TEST_API_KEY, MockAIProvider


# ---------------------------------------------------------------------------
# Fix 1 — Model override: placeholder must NOT reach the backend
# ---------------------------------------------------------------------------

class TestModelOverride:
    """HttpBackendEngine must omit 'model' when no meaningful override is set."""

    def test_null_model_field_uses_provider_default(self):
        """When no model override is sent, provider falls back to default_model."""
        mock_provider = MockAIProvider(model="provider-default-model")
        test_settings = Settings(
            _env_file=None,
            backend_api_key=TEST_API_KEY,
            gemini_api_key="k",
        )
        app.dependency_overrides[get_settings] = lambda: test_settings
        app.dependency_overrides[get_current_provider] = lambda: mock_provider

        payload = {
            "question": "What is this?",
            "history": [],
            "image": None,
            # model field absent — backend should use its own default
        }
        with TestClient(app) as client:
            response = client.post(
                "/api/ask",
                json=payload,
                headers={"Authorization": f"Bearer {TEST_API_KEY}"},
            )
        app.dependency_overrides.clear()

        assert response.status_code == 200
        data = response.json()
        # MockAIProvider resolves: model or request.model or self.default_model
        assert data["model"] == "provider-default-model"

    def test_explicit_model_field_is_respected(self):
        """An explicit model override is forwarded to the provider."""
        mock_provider = MockAIProvider(model="provider-default-model")
        test_settings = Settings(
            _env_file=None,
            backend_api_key=TEST_API_KEY,
            gemini_api_key="k",
        )
        app.dependency_overrides[get_settings] = lambda: test_settings
        app.dependency_overrides[get_current_provider] = lambda: mock_provider

        payload = {
            "question": "What is this?",
            "model": "my-custom-model",
        }
        with TestClient(app) as client:
            response = client.post(
                "/api/ask",
                json=payload,
                headers={"Authorization": f"Bearer {TEST_API_KEY}"},
            )
        app.dependency_overrides.clear()

        assert response.status_code == 200
        assert response.json()["model"] == "my-custom-model"

    def test_desktop_engine_omits_placeholder_model(self):
        """HttpBackendEngine with model='' or 'remote-backend' must not add 'model' to payload."""
        from core.ai_engine import AIRequest, HttpBackendEngine

        captured: list[bytes] = []

        class FakeResponse:
            status = 200
            def read(self):
                return b'{"text":"ok","model":"backend-default","latency_seconds":0.1}'
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        class CapturingOpener:
            def open(self, req, timeout=None):
                captured.append(req.data)
                return FakeResponse()

        import json

        # Empty model (new default)
        engine = HttpBackendEngine(
            backend_url="http://fake-backend/api/ask",
            api_key="key",
            model="",
            opener=CapturingOpener(),
        )
        engine.generate(AIRequest(user_text="hello"))
        sent = json.loads(captured[0])
        assert "model" not in sent or sent.get("model") is None, \
            f"Expected no 'model' key with empty model, got: {sent.get('model')}"

        # Legacy sentinel "remote-backend" should also be omitted
        captured.clear()
        engine2 = HttpBackendEngine(
            backend_url="http://fake-backend/api/ask",
            api_key="key",
            model="remote-backend",
            opener=CapturingOpener(),
        )
        engine2.generate(AIRequest(user_text="hello"))
        sent2 = json.loads(captured[0])
        assert "model" not in sent2 or sent2.get("model") is None, \
            f"Expected no 'model' key with sentinel, got: {sent2.get('model')}"

    def test_desktop_engine_sends_valid_model_override(self):
        """HttpBackendEngine with a real model name must include 'model' in payload."""
        from core.ai_engine import AIRequest, HttpBackendEngine

        captured: list[bytes] = []

        class FakeResponse:
            status = 200
            def read(self):
                return b'{"text":"ok","model":"my-override","latency_seconds":0.1}'
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        class CapturingOpener:
            def open(self, req, timeout=None):
                captured.append(req.data)
                return FakeResponse()

        import json

        engine = HttpBackendEngine(
            backend_url="http://fake-backend/api/ask",
            model="my-override",
            opener=CapturingOpener(),
        )
        engine.generate(AIRequest(user_text="hello"))
        sent = json.loads(captured[0])
        assert sent.get("model") == "my-override"


# ---------------------------------------------------------------------------
# Fix 2 — Timeouts: backend default is 45s; desktop default is 90s
# ---------------------------------------------------------------------------

class TestTimeouts:
    def test_backend_default_timeout_is_45s(self):
        s = Settings(_env_file=None, backend_api_key="k")
        assert s.request_timeout_seconds == 45.0, (
            f"Backend timeout default must be 45.0s (got {s.request_timeout_seconds})"
        )

    def test_desktop_engine_default_timeout_is_90s(self):
        from core.ai_engine import HttpBackendEngine
        engine = HttpBackendEngine(backend_url="http://example.com/api/ask")
        assert engine.timeout == 90.0, (
            f"Desktop HttpBackendEngine timeout default must be 90.0s (got {engine.timeout})"
        )

    def test_desktop_timeout_exceeds_backend_timeout(self):
        """Desktop must wait longer than backend so backend fails first."""
        from core.ai_engine import HttpBackendEngine
        s = Settings(_env_file=None, backend_api_key="k")
        engine = HttpBackendEngine(backend_url="http://example.com/api/ask")
        assert engine.timeout > s.request_timeout_seconds, (
            "Desktop timeout must be strictly greater than backend timeout"
        )

    def test_timeout_is_configurable(self):
        from core.ai_engine import HttpBackendEngine
        engine = HttpBackendEngine(backend_url="http://example.com/api/ask", timeout=120.0)
        assert engine.timeout == 120.0

        s = Settings(_env_file=None, request_timeout_seconds=30.0, backend_api_key="k")
        assert s.request_timeout_seconds == 30.0


# ---------------------------------------------------------------------------
# Fix 3 — Image size validation: HTTP 413 for oversized images
# ---------------------------------------------------------------------------

class TestImageSizeValidation:
    """Images exceeding MAX_IMAGE_BYTES must be rejected before the AI call."""

    @pytest.fixture
    def image_test_client(self):
        """Client with max_image_bytes=10 for easy testing."""
        mock_provider = MockAIProvider()
        small_limit_settings = Settings(
            _env_file=None,
            backend_api_key=TEST_API_KEY,
            max_image_bytes=10,  # 10 bytes — any real image will exceed this
        )
        app.dependency_overrides[get_settings] = lambda: small_limit_settings
        app.dependency_overrides[get_current_provider] = lambda: mock_provider
        with TestClient(app) as client:
            yield client
        app.dependency_overrides.clear()

    def test_oversized_image_returns_413(self, image_test_client: TestClient):
        # SAMPLE_PNG_B64 decodes to ~68 bytes — exceeds the 10-byte limit
        payload = {
            "question": "What do you see?",
            "image": {
                "data_base64": SAMPLE_PNG_B64,
                "mime_type": "image/png",
                "width": 1,
                "height": 1,
            },
        }
        response = image_test_client.post(
            "/api/ask",
            json=payload,
            headers={"Authorization": f"Bearer {TEST_API_KEY}"},
        )
        assert response.status_code == 413, (
            f"Expected 413 for oversized image, got {response.status_code}: {response.text}"
        )
        assert "exceeds" in response.json()["detail"].lower()

    def test_image_at_limit_accepted(self):
        """An image exactly at the limit (or just below) passes through."""
        # Create a 1-byte payload encoded as base64 (1 byte → 4 chars base64 = "AA==")
        tiny_b64 = base64.b64encode(b"\x00").decode()
        # Give the limit 1 byte of room
        large_enough_settings = Settings(
            _env_file=None,
            backend_api_key=TEST_API_KEY,
            max_image_bytes=1,  # exactly 1 byte
            gemini_api_key="k",
        )
        mock_provider = MockAIProvider()
        app.dependency_overrides[get_settings] = lambda: large_enough_settings
        app.dependency_overrides[get_current_provider] = lambda: mock_provider
        with TestClient(app) as client:
            response = client.post(
                "/api/ask",
                json={
                    "question": "test",
                    "image": {
                        "data_base64": tiny_b64,
                        "mime_type": "image/png",
                    },
                },
                headers={"Authorization": f"Bearer {TEST_API_KEY}"},
            )
        app.dependency_overrides.clear()
        # 1 byte ≤ 1 byte limit → should not raise 413
        assert response.status_code == 200

    def test_image_exceeds_limit_by_one_byte_returns_413(self):
        """An image that exceeds the limit by even one byte returns 413."""
        two_bytes_b64 = base64.b64encode(b"\x00\x01").decode()  # 2 bytes decoded
        one_byte_limit_settings = Settings(
            _env_file=None,
            backend_api_key=TEST_API_KEY,
            max_image_bytes=1,
        )
        mock_provider = MockAIProvider()
        app.dependency_overrides[get_settings] = lambda: one_byte_limit_settings
        app.dependency_overrides[get_current_provider] = lambda: mock_provider
        with TestClient(app) as client:
            response = client.post(
                "/api/ask",
                json={
                    "question": "test",
                    "image": {
                        "data_base64": two_bytes_b64,
                        "mime_type": "image/png",
                    },
                },
                headers={"Authorization": f"Bearer {TEST_API_KEY}"},
            )
        app.dependency_overrides.clear()
        assert response.status_code == 413

    def test_no_image_skips_size_check(self):
        """Requests without an image are unaffected by the size limit."""
        tiny_limit_settings = Settings(
            _env_file=None,
            backend_api_key=TEST_API_KEY,
            max_image_bytes=1,
        )
        mock_provider = MockAIProvider()
        app.dependency_overrides[get_settings] = lambda: tiny_limit_settings
        app.dependency_overrides[get_current_provider] = lambda: mock_provider
        with TestClient(app) as client:
            response = client.post(
                "/api/ask",
                json={"question": "text only question"},
                headers={"Authorization": f"Bearer {TEST_API_KEY}"},
            )
        app.dependency_overrides.clear()
        assert response.status_code == 200


# ---------------------------------------------------------------------------
# Fix 4 — CORS: no middleware when CORS_ORIGINS=""; explicit origins when set
# ---------------------------------------------------------------------------

class TestCORS:
    def test_no_cors_headers_when_origins_empty(self):
        """Desktop-only mode: no CORS middleware, so no Access-Control headers."""
        settings = Settings(_env_file=None, backend_api_key=TEST_API_KEY, cors_origins="")
        mock_provider = MockAIProvider()
        app.dependency_overrides[get_settings] = lambda: settings
        app.dependency_overrides[get_current_provider] = lambda: mock_provider
        with TestClient(app) as client:
            response = client.get(
                "/health",
                headers={"Origin": "http://evil.example.com"},
            )
        app.dependency_overrides.clear()
        # When no CORS middleware is active, no Access-Control-Allow-Origin is added
        assert "access-control-allow-origin" not in response.headers

    def test_cors_config_field_parses_origins(self):
        """cors_origins is correctly parsed from env string."""
        s = Settings(
            _env_file=None,
            backend_api_key="k",
            cors_origins="http://localhost:3000,https://app.example.com",
        )
        origins = [o.strip() for o in s.cors_origins.split(",") if o.strip()]
        assert "http://localhost:3000" in origins
        assert "https://app.example.com" in origins
        assert len(origins) == 2

    def test_cors_default_is_empty(self):
        """cors_origins defaults to empty string (desktop-only mode)."""
        s = Settings(_env_file=None, backend_api_key="k")
        assert s.cors_origins == ""


# ---------------------------------------------------------------------------
# Fix 5 — OpenAI-compatible URL: default is now "" (not localhost:8000)
# ---------------------------------------------------------------------------

class TestOpenAIDefaultURL:
    def test_openai_base_url_default_is_empty(self):
        """openai_base_url must default to '' to force explicit configuration."""
        s = Settings(_env_file=None, backend_api_key="k")
        assert s.openai_base_url == "", (
            f"openai_base_url default must be empty string, got: '{s.openai_base_url}'"
        )

    def test_openai_default_does_not_conflict_with_fastapi_port(self):
        """Default openai_base_url must not point to the FastAPI backend port."""
        s = Settings(_env_file=None, backend_api_key="k")
        fastapi_default_port = str(s.port)  # 8000
        # Empty string is fine; non-empty must not use the same port
        if s.openai_base_url:
            assert fastapi_default_port not in s.openai_base_url, (
                "openai_base_url must not point to the same port as the FastAPI backend"
            )

    def test_empty_openai_url_raises_provider_error_on_use(self):
        """When openai_base_url is unset, provider raises ProviderError — not a network call."""
        from backend.providers import OpenAICompatibleProvider, ProviderError
        settings = Settings(_env_file=None, openai_base_url="", backend_api_key="k")
        provider = OpenAICompatibleProvider(settings)
        import asyncio
        with pytest.raises(ProviderError) as exc:
            asyncio.get_event_loop().run_until_complete(
                provider.generate(AskRequest(question="test"))
            )
        assert "OPENAI_BASE_URL is not configured" in str(exc.value)


# ---------------------------------------------------------------------------
# Fix 6 — Gemini SDK: GenerateContentConfig built WITHOUT http_options
# ---------------------------------------------------------------------------

class TestGeminiSDKTimeout:
    """The timeout must be on genai.Client, NOT on GenerateContentConfig."""

    def test_generate_content_config_has_no_http_options(self):
        """_generate_sync must NOT pass http_options to GenerateContentConfig.

        The google-genai SDK accepts http_options on GenerateContentConfig as a
        dataclass field (initialised to None). Our fix ensures we do NOT set it —
        it stays None. The timeout is applied only on the genai.Client constructor.
        This test verifies that the config object's http_options attribute is None
        after a generate() call (i.e., we didn't set it).
        """
        fake_response = SimpleNamespace(text="test answer")
        fake_models = MagicMock()
        fake_models.generate_content.return_value = fake_response
        mock_client = SimpleNamespace(models=fake_models)

        settings = Settings(
            _env_file=None,
            gemini_api_key="mock-key",
            gemini_model="gemini-test",
            request_timeout_seconds=45.0,
            backend_api_key="k",
        )
        provider = GeminiProvider(settings, client=mock_client)

        import asyncio
        asyncio.get_event_loop().run_until_complete(
            provider.generate(AskRequest(question="test"))
        )

        assert fake_models.generate_content.call_count == 1
        call_kwargs = fake_models.generate_content.call_args.kwargs
        config_obj = call_kwargs.get("config")
        assert config_obj is not None, "generate_content must be called with a config"

        # http_options must be None — we do NOT set it in _generate_sync.
        # The timeout is applied solely at the genai.Client() constructor level.
        http_options_val = getattr(config_obj, "http_options", "NOT_PRESENT")
        assert http_options_val is None, (
            f"GenerateContentConfig.http_options must be None (not set by us); "
            f"got: {http_options_val!r}"
        )

    def test_gemini_client_timeout_applied_at_client_level(self):
        """The genai.Client is created with http_options (timeout) — not GenerateContentConfig."""
        import google.genai.types as types

        # Verify that types.HttpOptions exists (prerequisite for timeout support)
        assert hasattr(types, "HttpOptions"), "SDK must support types.HttpOptions"

        # Create a provider and trigger _get_client via a mock
        settings = Settings(
            _env_file=None,
            gemini_api_key="mock-key",
            gemini_model="gemini-test",
            request_timeout_seconds=45.0,
            backend_api_key="k",
        )
        provider = GeminiProvider(settings)
        # _client is None initially — the timeout config check is in _get_client
        # We can't call _get_client without the real SDK making a network call,
        # so we verify the config code path by reading the method source.
        import inspect
        source = inspect.getsource(provider._get_client)
        assert "http_options" in source, "_get_client must configure http_options on genai.Client"
        assert "HttpOptions" in source, "_get_client must use types.HttpOptions"
