"""AI Provider registry and factory."""

from __future__ import annotations

from typing import Optional

from backend.config import Settings
from backend.providers.base import BaseAIProvider, ProviderError
from backend.providers.gemini import GeminiProvider
from backend.providers.openai_compatible import OpenAICompatibleProvider


def get_provider(settings: Settings, provider_override: Optional[str] = None) -> BaseAIProvider:
    """Instantiate the configured AI provider."""
    provider_name = (provider_override or settings.ai_backend_provider or "gemini").strip().lower()

    if provider_name in ("gemini", "google"):
        return GeminiProvider(settings)

    if provider_name in ("openai_compatible", "openai", "vllm", "self_hosted"):
        return OpenAICompatibleProvider(settings)

    raise ProviderError(
        f"Unsupported AI backend provider '{provider_name}'. Supported providers: 'gemini', 'openai_compatible'.",
        status_code=500,
        kind="config",
    )


__all__ = [
    "BaseAIProvider",
    "GeminiProvider",
    "OpenAICompatibleProvider",
    "ProviderError",
    "get_provider",
]
