"""Configuration settings for ContextAI FastAPI Backend.

Loads environment variables from environment and .env files.
Credentials and secrets are kept strictly out of source code.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

SUPPORTED_PROVIDERS = ("gemini", "openai_compatible")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", "backend/.env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # Server configuration
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")
    debug: bool = Field(default=False, alias="DEBUG")

    # Security: Bearer token required for /api/ask
    backend_api_key: str = Field(default="", alias="BACKEND_API_KEY")

    # Active AI Provider: "gemini" or "openai_compatible"
    ai_backend_provider: str = Field(default="gemini", alias="AI_BACKEND_PROVIDER")

    # Gemini Provider Settings
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    # OpenAI-Compatible / vLLM Provider Settings
    # Must point to a SEPARATE inference server (vLLM, Ollama, LiteLLM, etc.),
    # NOT the same host:port as this FastAPI backend. Leave empty to force explicit config.
    openai_base_url: str = Field(default="", alias="OPENAI_BASE_URL")
    openai_api_key: str = Field(default="EMPTY", alias="OPENAI_API_KEY")
    openai_model: str = Field(default="Qwen/Qwen2.5-VL-7B-Instruct", alias="OPENAI_MODEL")

    # CORS: comma-separated browser origins (e.g. "http://localhost:3000,https://app.example.com").
    # Leave empty to disable CORS middleware entirely (desktop-only / native client mode).
    cors_origins: str = Field(default="", alias="CORS_ORIGINS")

    # Safety limits & timeouts
    # request_timeout_seconds must be LESS than the desktop client HTTP timeout (default 90s)
    # so the backend can complete or fail gracefully before the desktop drops the connection.
    request_timeout_seconds: float = Field(default=45.0, alias="REQUEST_TIMEOUT_SECONDS")
    max_image_bytes: int = Field(default=15 * 1024 * 1024, alias="MAX_IMAGE_BYTES")  # ~15MB


@lru_cache
def get_settings() -> Settings:
    return Settings()
