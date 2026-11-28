"""OpenAI-compatible / vLLM provider supporting text and vision."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import openai

from backend.config import Settings
from backend.providers.base import (
    SYSTEM_PROMPT,
    BaseAIProvider,
    ProviderError,
    build_user_prompt,
)
from backend.schemas import AskRequest, AskResponse

log = logging.getLogger(__name__)


def _classify_openai_error(exc: BaseException, model: str) -> ProviderError:
    if isinstance(exc, openai.AuthenticationError):
        return ProviderError(
            "OpenAI/vLLM backend authentication failed. Check OPENAI_API_KEY on the backend.",
            status_code=500,
            kind="auth",
        )
    if isinstance(exc, openai.RateLimitError):
        return ProviderError(
            "OpenAI/vLLM rate limit reached. Please wait a moment.",
            status_code=429,
            kind="rate_limit",
            retryable=True,
        )
    if isinstance(exc, openai.NotFoundError):
        return ProviderError(
            f"The model '{model}' was not found at the configured OPENAI_BASE_URL.",
            status_code=502,
            kind="model",
        )
    if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
        return ProviderError(
            "Could not connect to the OpenAI-compatible backend or request timed out.",
            status_code=504,
            kind="network",
            retryable=True,
        )
    if isinstance(exc, openai.InternalServerError):
        return ProviderError(
            "OpenAI-compatible inference server error (HTTP 500/503).",
            status_code=503,
            kind="server",
            retryable=True,
        )
    if isinstance(exc, openai.BadRequestError):
        return ProviderError(
            f"OpenAI-compatible request rejected: {exc}",
            status_code=400,
            kind="bad_request",
        )
    return ProviderError(
        f"Inference error: {type(exc).__name__}",
        status_code=502,
        kind="unknown",
    )


class OpenAICompatibleProvider(BaseAIProvider):
    """Provider for self-hosted OpenAI-compatible inference servers (e.g. vLLM, LiteLLM)."""

    def __init__(self, settings: Settings, client: Optional[openai.AsyncOpenAI] = None) -> None:
        self.settings = settings
        self._client = client

    @property
    def provider_name(self) -> str:
        return "openai_compatible"

    @property
    def default_model(self) -> str:
        return self.settings.openai_model or "default-model"

    def _get_client(self) -> openai.AsyncOpenAI:
        if self._client is None:
            base_url = self.settings.openai_base_url.strip()
            if not base_url:
                raise ProviderError(
                    "OPENAI_BASE_URL is not configured on the backend.",
                    status_code=500,
                    kind="config",
                )
            api_key = self.settings.openai_api_key.strip() or "EMPTY"
            self._client = openai.AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                timeout=self.settings.request_timeout_seconds,
            )
        return self._client

    def _build_messages(self, request: AskRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

        # Prior history exchanges
        for msg in request.history:
            role = "user" if msg.role == "user" else "assistant"
            messages.append({"role": role, "content": msg.text})

        # Current turn
        has_image = request.image is not None
        user_text = build_user_prompt(request.prompt_text, has_image=has_image)

        if not has_image:
            messages.append({"role": "user", "content": user_text})
        else:
            # Standard OpenAI Vision multimodal payload (vLLM / GPT-4o compatible)
            content_parts: list[dict[str, Any]] = [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{request.image.mime_type};base64,{request.image.data_base64}"
                    },
                },
            ]
            messages.append({"role": "user", "content": content_parts})

        return messages

    async def generate(self, request: AskRequest, model: Optional[str] = None) -> AskResponse:
        prompt = request.prompt_text
        if not prompt:
            raise ProviderError("Question cannot be empty.", status_code=400, kind="bad_request")

        target_model = model or request.model or self.default_model
        client = self._get_client()
        messages = self._build_messages(request)

        started = time.monotonic()
        try:
            response = await client.chat.completions.create(
                model=target_model,
                messages=messages,
                temperature=0.4,
            )
            choices = getattr(response, "choices", None)
            if not choices or not choices[0].message or not choices[0].message.content:
                raise ProviderError("Provider returned an empty answer.", status_code=502, kind="empty")

            answer = choices[0].message.content.strip()
            latency = time.monotonic() - started
            log.info("OpenAI-compatible generated answer in %.2fs (model=%s)", latency, target_model)
            return AskResponse(text=answer, model=target_model, latency_seconds=latency)
        except Exception as exc:
            if isinstance(exc, ProviderError):
                raise
            raise _classify_openai_error(exc, target_model) from exc
