"""Tests for FastAPI endpoints and authentication in backend/main.py."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.main import app, get_current_provider
from backend.providers.base import ProviderError
from backend.tests.conftest import (
    SAMPLE_PNG_B64,
    TEST_API_KEY,
    MockAIProvider,
)


def test_health_endpoint(client: TestClient, mock_provider: MockAIProvider):
    app.dependency_overrides[get_current_provider] = lambda: mock_provider
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["provider"] == mock_provider.provider_name
    assert data["model"] == mock_provider.default_model


def test_auth_missing_header(client: TestClient):
    response = client.post("/api/ask", json={"question": "Hello"})
    assert response.status_code == 401
    assert "Authorization" in response.json()["detail"]


def test_auth_invalid_header_scheme(client: TestClient):
    response = client.post(
        "/api/ask",
        json={"question": "Hello"},
        headers={"Authorization": "Basic 12345"},
    )
    assert response.status_code == 401


def test_auth_invalid_token(client: TestClient):
    response = client.post(
        "/api/ask",
        json={"question": "Hello"},
        headers={"Authorization": "Bearer wrong-secret-token"},
    )
    assert response.status_code == 401
    assert "Invalid authentication token" in response.json()["detail"]


def test_auth_server_key_unconfigured(test_settings: Settings):
    unconfigured_settings = test_settings.model_copy(update={"backend_api_key": ""})
    app.dependency_overrides[get_settings] = lambda: unconfigured_settings
    with TestClient(app) as unauth_client:
        response = unauth_client.post(
            "/api/ask",
            json={"question": "Hello"},
            headers={"Authorization": f"Bearer {TEST_API_KEY}"},
        )
        assert response.status_code == 500
        assert "BACKEND_API_KEY is not configured" in response.json()["detail"]
    app.dependency_overrides.clear()


def test_ask_text_only_success(client: TestClient, mock_provider: MockAIProvider, auth_headers: dict[str, str]):
    app.dependency_overrides[get_current_provider] = lambda: mock_provider
    payload = {
        "question": "What is Python?",
        "user_text": "What is Python?",
        "history": [],
        "image": None,
        "model": "custom-model-x",
    }
    response = client.post("/api/ask", json=payload, headers=auth_headers)
    assert response.status_code == 200
    data = response.json()
    assert data["text"] == "This is a mock answer from the backend."
    assert data["model"] == "custom-model-x"
    assert isinstance(data["latency_seconds"], float)
    assert len(mock_provider.recorded_requests) == 1
    assert mock_provider.recorded_requests[0].prompt_text == "What is Python?"


def test_ask_with_image_success(client: TestClient, mock_provider: MockAIProvider, auth_headers: dict[str, str]):
    app.dependency_overrides[get_current_provider] = lambda: mock_provider
    payload = {
        "question": "Describe this image",
        "image": {
            "data_base64": SAMPLE_PNG_B64,
            "mime_type": "image/png",
            "width": 100,
            "height": 100,
        },
    }
    response = client.post("/api/ask", json=payload, headers=auth_headers)
    assert response.status_code == 200
    req = mock_provider.recorded_requests[0]
    assert req.image is not None
    assert req.image.mime_type == "image/png"
    assert req.image.data_base64 == SAMPLE_PNG_B64


def test_ask_with_conversation_history(client: TestClient, mock_provider: MockAIProvider, auth_headers: dict[str, str]):
    app.dependency_overrides[get_current_provider] = lambda: mock_provider
    payload = {
        "question": "Follow up question",
        "history": [
            {"role": "user", "text": "Question 1"},
            {"role": "assistant", "text": "Answer 1"},
        ],
    }
    response = client.post("/api/ask", json=payload, headers=auth_headers)
    assert response.status_code == 200
    req = mock_provider.recorded_requests[0]
    assert len(req.history) == 2
    assert req.history[0].role == "user"
    assert req.history[0].text == "Question 1"


def test_ask_empty_question_rejected(client: TestClient, mock_provider: MockAIProvider, auth_headers: dict[str, str]):
    app.dependency_overrides[get_current_provider] = lambda: mock_provider
    response = client.post("/api/ask", json={"question": "   "}, headers=auth_headers)
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_ask_invalid_base64_image(client: TestClient, auth_headers: dict[str, str]):
    payload = {
        "question": "test image",
        "image": {
            "data_base64": "not_valid_base64!@#$",
            "mime_type": "image/png",
        },
    }
    response = client.post("/api/ask", json=payload, headers=auth_headers)
    assert response.status_code == 422  # Pydantic validation error


def test_ask_unsupported_mime_type(client: TestClient, auth_headers: dict[str, str]):
    payload = {
        "question": "test image",
        "image": {
            "data_base64": SAMPLE_PNG_B64,
            "mime_type": "application/pdf",
        },
    }
    response = client.post("/api/ask", json=payload, headers=auth_headers)
    assert response.status_code == 422  # Pydantic validation error


def test_ask_provider_error_handling(client: TestClient, mock_provider: MockAIProvider, auth_headers: dict[str, str]):
    app.dependency_overrides[get_current_provider] = lambda: mock_provider

    # Rate limit (429)
    mock_provider.raise_error = ProviderError("Quota exceeded", status_code=429, kind="rate_limit")
    response = client.post("/api/ask", json={"question": "q"}, headers=auth_headers)
    assert response.status_code == 429
    assert "Quota exceeded" in response.json()["detail"]

    # Service unavailable (503)
    mock_provider.raise_error = ProviderError("Service unavailable", status_code=503, kind="server")
    response = client.post("/api/ask", json={"question": "q"}, headers=auth_headers)
    assert response.status_code == 503
    assert "Service unavailable" in response.json()["detail"]

    # Timeout (504)
    mock_provider.raise_error = ProviderError("Gateway timeout", status_code=504, kind="network")
    response = client.post("/api/ask", json={"question": "q"}, headers=auth_headers)
    assert response.status_code == 504


def test_desktop_engine_payload_contract_compatibility(client: TestClient, mock_provider: MockAIProvider, auth_headers: dict[str, str]):
    """Verify 100% end-to-end contract compatibility between desktop AIRequest/AIResponse and FastAPI backend."""
    from core.ai_engine import AIRequest, AIResponse
    from core.screen_capture import ImagePayload
    from core.conversation import Message

    app.dependency_overrides[get_current_provider] = lambda: mock_provider
    png = ImagePayload(b"\x89PNG-contract-test-bytes", "image/png", 1920, 1080)
    history = [Message("user", "initial question"), Message("assistant", "initial response")]
    desktop_req = AIRequest(user_text="What is this error?", image=png, history=history)

    # 1. Desktop HttpBackendEngine serializes request via to_dict()
    payload = desktop_req.to_dict()
    payload["model"] = "desktop-backend-model"

    # 2. FastAPI receives and parses JSON payload
    response = client.post("/api/ask", json=payload, headers=auth_headers)
    assert response.status_code == 200

    # 3. Desktop HttpBackendEngine parses backend response via from_dict()
    desktop_resp = AIResponse.from_dict(response.json())
    assert desktop_resp.text == "This is a mock answer from the backend."
    assert desktop_resp.model == "desktop-backend-model"
    assert desktop_resp.latency_seconds > 0
