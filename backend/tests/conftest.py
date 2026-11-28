"""Pytest fixtures for backend testing."""

from __future__ import annotations

import base64
from typing import Generator
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.main import app
from backend.providers.base import BaseAIProvider
from backend.schemas import AskRequest, AskResponse

# 1x1 transparent PNG in base64
SAMPLE_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
TEST_API_KEY = "test-secret-backend-key"


class MockAIProvider(BaseAIProvider):
    """Mock provider to avoid real external API calls."""

    def __init__(self, name: str = "mock", model: str = "mock-model") -> None:
        self._name = name
        self._model = model
        self.recorded_requests: list[AskRequest] = []
        self.next_response: str = "This is a mock answer from the backend."
        self.raise_error: Exception | None = None

    @property
    def provider_name(self) -> str:
        return self._name

    @property
    def default_model(self) -> str:
        return self._model

    async def generate(self, request: AskRequest, model: str | None = None) -> AskResponse:
        self.recorded_requests.append(request)
        if self.raise_error is not None:
            raise self.raise_error
        target_model = model or request.model or self.default_model
        return AskResponse(
            text=self.next_response,
            model=target_model,
            latency_seconds=0.05,
        )


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        _env_file=None,
        backend_api_key=TEST_API_KEY,
        ai_backend_provider="gemini",
        gemini_api_key="mock-gemini-key",
        gemini_model="gemini-2.5-flash",
        openai_base_url="http://mock-openai:8000/v1",
        openai_api_key="mock-openai-key",
        openai_model="mock-vllm-model",
    )


@pytest.fixture
def mock_provider() -> MockAIProvider:
    return MockAIProvider()


@pytest.fixture
def client(test_settings: Settings, mock_provider: MockAIProvider) -> Generator[TestClient, None, None]:
    from backend.main import get_current_provider

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_current_provider] = lambda: mock_provider
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {TEST_API_KEY}"}
