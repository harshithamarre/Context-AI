"""Tests for backend AI provider implementations and selection."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest

from backend.config import Settings
from backend.providers import (
    GeminiProvider,
    OpenAICompatibleProvider,
    ProviderError,
    get_provider,
)
from backend.schemas import AskRequest, HistoryMessage, ImagePayloadSchema
from backend.tests.conftest import SAMPLE_PNG_B64


# ===========================================================================
# Provider Selection Tests
# ===========================================================================

def test_provider_selection():
    settings_gemini = Settings(_env_file=None, ai_backend_provider="gemini", backend_api_key="k")
    p1 = get_provider(settings_gemini)
    assert isinstance(p1, GeminiProvider)
    assert p1.provider_name == "gemini"

    settings_openai = Settings(_env_file=None, ai_backend_provider="openai_compatible", backend_api_key="k")
    p2 = get_provider(settings_openai)
    assert isinstance(p2, OpenAICompatibleProvider)
    assert p2.provider_name == "openai_compatible"

    # Alias check
    p3 = get_provider(settings_openai, provider_override="vllm")
    assert isinstance(p3, OpenAICompatibleProvider)

    # Unknown provider
    with pytest.raises(ProviderError) as exc_info:
        get_provider(settings_gemini, provider_override="unknown_provider")
    assert exc_info.value.status_code == 500
    assert "Unsupported AI backend provider" in str(exc_info.value)


# ===========================================================================
# Gemini Provider Tests
# ===========================================================================

@pytest.mark.asyncio
async def test_gemini_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings = Settings(_env_file=None, gemini_api_key="", backend_api_key="k")
    provider = GeminiProvider(settings)
    with pytest.raises(ProviderError) as exc:
        await provider.generate(AskRequest(question="test"))
    assert exc.value.status_code == 500
    assert "GEMINI_API_KEY is not configured" in str(exc.value)


@pytest.mark.asyncio
async def test_gemini_text_and_image_generate():
    fake_models = MagicMock()
    fake_response = SimpleNamespace(text="Gemini verified answer", prompt_feedback=None, candidates=[])
    fake_models.generate_content.return_value = fake_response
    mock_client = SimpleNamespace(models=fake_models)

    settings = Settings(
        _env_file=None,
        gemini_api_key="mock-key",
        gemini_model="gemini-test",
        backend_api_key="k",
    )
    provider = GeminiProvider(settings, client=mock_client)

    history = [HistoryMessage(role="user", text="hello"), HistoryMessage(role="assistant", text="hi")]
    image = ImagePayloadSchema(data_base64=SAMPLE_PNG_B64, mime_type="image/png", width=1, height=1)
    req = AskRequest(question="describe screen", history=history, image=image)

    res = await provider.generate(req)
    assert res.text == "Gemini verified answer"
    assert res.model == "gemini-test"
    assert res.latency_seconds > 0

    # Verify calls
    assert fake_models.generate_content.call_count == 1
    call_kwargs = fake_models.generate_content.call_args.kwargs
    contents = call_kwargs["contents"]
    # 2 history turns + 1 current turn = 3 contents
    assert len(contents) == 3
    # Check that image part was attached to the last content
    current_parts = contents[-1].parts
    assert len(current_parts) == 2


# ===========================================================================
# OpenAI-Compatible / vLLM Provider Tests
# ===========================================================================

@pytest.mark.asyncio
async def test_openai_compatible_missing_base_url():
    settings = Settings(_env_file=None, openai_base_url="", backend_api_key="k")
    provider = OpenAICompatibleProvider(settings)
    with pytest.raises(ProviderError) as exc:
        await provider.generate(AskRequest(question="test"))
    assert exc.value.status_code == 500
    assert "OPENAI_BASE_URL is not configured" in str(exc.value)


@pytest.mark.asyncio
async def test_openai_compatible_generate_multimodal():
    mock_client = AsyncMock()
    mock_choice = SimpleNamespace(message=SimpleNamespace(content="vLLM generated text"))
    mock_client.chat.completions.create.return_value = SimpleNamespace(choices=[mock_choice])

    settings = Settings(
        _env_file=None,
        openai_base_url="http://localhost:8000/v1",
        openai_model="vllm-qwen",
        backend_api_key="k",
    )
    provider = OpenAICompatibleProvider(settings, client=mock_client)

    image = ImagePayloadSchema(data_base64=SAMPLE_PNG_B64, mime_type="image/png")
    history = [HistoryMessage(role="user", text="First message")]
    req = AskRequest(question="Explain this picture", history=history, image=image)

    res = await provider.generate(req)
    assert res.text == "vLLM generated text"
    assert res.model == "vllm-qwen"

    # Verify call parameters
    mock_client.chat.completions.create.assert_awaited_once()
    create_args = mock_client.chat.completions.create.call_args.kwargs
    messages = create_args["messages"]

    # System prompt + 1 history + 1 current turn = 3 messages
    assert len(messages) == 3
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "First message"

    # Check multimodal vision structure in current turn
    current_msg = messages[2]
    assert current_msg["role"] == "user"
    assert isinstance(current_msg["content"], list)
    assert current_msg["content"][0]["type"] == "text"
    assert current_msg["content"][1]["type"] == "image_url"
    assert f"data:image/png;base64,{SAMPLE_PNG_B64}" in current_msg["content"][1]["image_url"]["url"]


@pytest.mark.asyncio
async def test_openai_compatible_error_classification():
    mock_client = AsyncMock()
    fake_req = httpx.Request("POST", "http://test")
    fake_resp = httpx.Response(status_code=429, request=fake_req)
    mock_client.chat.completions.create.side_effect = openai.RateLimitError(
        message="Rate limit reached",
        response=fake_resp,
        body=None,
    )

    settings = Settings(_env_file=None, backend_api_key="k")
    provider = OpenAICompatibleProvider(settings, client=mock_client)

    with pytest.raises(ProviderError) as exc:
        await provider.generate(AskRequest(question="test error"))
    assert exc.value.status_code == 429
    assert exc.value.kind == "rate_limit"
