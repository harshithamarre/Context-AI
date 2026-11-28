"""Gemini AI Provider using the official Google GenAI SDK."""

from __future__ import annotations

import asyncio
import base64
import logging
import time
from typing import Any, Optional

from backend.config import Settings
from backend.providers.base import (
    SYSTEM_PROMPT,
    BaseAIProvider,
    ProviderError,
    build_user_prompt,
)
from backend.schemas import AskRequest, AskResponse

log = logging.getLogger(__name__)


def _classify_gemini_error(exc: BaseException, model: str) -> ProviderError:
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    if code is None and hasattr(exc, "response") and hasattr(exc.response, "status_code"):
        code = getattr(exc.response, "status_code", None)

    msg = str(exc).lower()
    if code in (401, 403) or "api key not valid" in msg or "api_key_invalid" in msg:
        return ProviderError(
            "Gemini authentication failed. Check GEMINI_API_KEY on the backend.",
            status_code=500,
            kind="auth",
        )
    if code == 404 or "not found" in msg or "not supported for generatecontent" in msg:
        return ProviderError(
            f"The Gemini model '{model}' was not found or does not support multimodal input.",
            status_code=502,
            kind="model",
        )
    if code == 429 or "resource_exhausted" in msg or "quota" in msg or "rate limit" in msg:
        return ProviderError(
            "Gemini rate limit or quota exceeded. Please try again later.",
            status_code=429,
            kind="rate_limit",
            retryable=True,
        )
    if (isinstance(code, int) and code >= 500) or any(h in msg for h in ("503", "unavailable", "server error")):
        return ProviderError(
            "Gemini is temporarily unavailable. Please retry in a moment.",
            status_code=503,
            kind="server",
            retryable=True,
        )
    if any(h in msg for h in ("timeout", "timed out", "connect", "dns", "unreachable")):
        return ProviderError(
            "Could not connect to Gemini service (network timeout).",
            status_code=504,
            kind="network",
            retryable=True,
        )
    return ProviderError(
        f"Gemini generation error: {type(exc).__name__}",
        status_code=502,
        kind="unknown",
    )


class GeminiProvider(BaseAIProvider):
    """Provider implementing direct Google GenAI SDK integration."""

    def __init__(self, settings: Settings, client: Optional[Any] = None) -> None:
        self.settings = settings
        self._client = client

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def default_model(self) -> str:
        return self.settings.gemini_model or "gemini-2.5-flash"

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = self.settings.gemini_api_key.strip()
            if not api_key:
                raise ProviderError(
                    "GEMINI_API_KEY is not configured on the backend.",
                    status_code=500,
                    kind="auth",
                )
            try:
                from google import genai
                from google.genai import types
            except ImportError as exc:
                raise ProviderError(
                    "Google GenAI SDK is not installed on the backend.",
                    status_code=500,
                    kind="dependency",
                ) from exc

            http_options = None
            if hasattr(types, "HttpOptions") and self.settings.request_timeout_seconds > 0:
                http_options = types.HttpOptions(timeout=int(self.settings.request_timeout_seconds * 1000))

            if http_options is not None:
                self._client = genai.Client(api_key=api_key, http_options=http_options)
            else:
                self._client = genai.Client(api_key=api_key)
        return self._client

    def _build_contents(self, request: AskRequest) -> list[Any]:
        try:
            from google.genai import types
        except ImportError as exc:
            raise ProviderError(
                "Google GenAI SDK is not installed.",
                status_code=500,
                kind="dependency",
            ) from exc

        contents: list[Any] = []
        for message in request.history:
            role = "user" if message.role == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=message.text)]))

        parts: list[Any] = []
        if request.image is not None:
            image_bytes = base64.b64decode(request.image.data_base64)
            parts.append(types.Part.from_bytes(data=image_bytes, mime_type=request.image.mime_type))

        user_prompt = build_user_prompt(request.prompt_text, request.image is not None)
        parts.append(types.Part.from_text(text=user_prompt))
        contents.append(types.Content(role="user", parts=parts))
        return contents

    def _generate_sync(self, request: AskRequest, target_model: str) -> str:
        client = self._get_client()
        contents = self._build_contents(request)

        try:
            from google.genai import types
        except ImportError as exc:
            raise ProviderError("Google GenAI SDK is missing.", status_code=500) from exc

        config_kwargs: dict[str, Any] = {
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.4,
        }
        # NOTE: http_options (timeout) is configured on the genai.Client constructor in
        # _get_client(). GenerateContentConfig does NOT accept http_options in the
        # google-genai SDK v1+; setting it here would raise a TypeError at runtime.
        # The client-level timeout therefore applies to every generate_content call.

        config = types.GenerateContentConfig(**config_kwargs)
        try:
            response = client.models.generate_content(model=target_model, contents=contents, config=config)
            text = getattr(response, "text", None)
            if isinstance(text, str) and text.strip():
                return text.strip()
            raise ProviderError("Gemini returned an empty response.", status_code=502, kind="empty")
        except Exception as exc:
            if isinstance(exc, ProviderError):
                raise
            raise _classify_gemini_error(exc, target_model) from exc

    async def generate(self, request: AskRequest, model: Optional[str] = None) -> AskResponse:
        prompt = request.prompt_text
        if not prompt:
            raise ProviderError("Question cannot be empty.", status_code=400, kind="bad_request")

        target_model = model or request.model or self.default_model
        started = time.monotonic()

        text = await asyncio.to_thread(self._generate_sync, request, target_model)
        latency = time.monotonic() - started
        log.info("Gemini generated answer in %.2fs (model=%s)", latency, target_model)
        return AskResponse(text=text, model=target_model, latency_seconds=latency)
