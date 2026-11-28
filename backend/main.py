"""FastAPI main application for ContextAI Backend."""

from __future__ import annotations

import base64
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from backend.auth import verify_bearer_token
from backend.config import Settings, get_settings
from backend.providers import BaseAIProvider, ProviderError, get_provider
from backend.schemas import AskRequest, AskResponse, HealthResponse

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("contextai_backend")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Startup and shutdown lifecycle."""
    settings = get_settings()
    log.info(
        "Starting ContextAI backend (provider=%s, model=%s)",
        settings.ai_backend_provider,
        settings.gemini_model if settings.ai_backend_provider == "gemini" else settings.openai_model,
    )
    yield
    log.info("Shutting down ContextAI backend")


app = FastAPI(
    title="ContextAI Backend",
    description="Cross-platform shared backend for ContextAI multimodal desktop and mobile clients.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware — only enabled when explicit browser origins are configured.
# Desktop/native clients (urllib) bypass CORS entirely; wildcard + credentials is
# rejected by browsers so we never combine them.
_startup_settings = get_settings()
_cors_origins = [o.strip() for o in _startup_settings.cors_origins.split(",") if o.strip()]
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=False,  # Never combine allow_credentials=True with a wildcard or broad list
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )


def get_current_provider(settings: Settings = Depends(get_settings)) -> BaseAIProvider:
    """Dependency returning the active BaseAIProvider."""
    return get_provider(settings)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health(
    provider: BaseAIProvider = Depends(get_current_provider),
) -> HealthResponse:
    """Return backend operational status and active AI provider info."""
    return HealthResponse(
        status="ok",
        provider=provider.provider_name,
        model=provider.default_model,
    )


@app.post(
    "/api/ask",
    response_model=AskResponse,
    tags=["AI"],
    summary="Process a multimodal user question and return AI response",
)
async def ask(
    request: AskRequest,
    _token: str = Depends(verify_bearer_token),
    provider: BaseAIProvider = Depends(get_current_provider),
    settings: Settings = Depends(get_settings),
) -> AskResponse:
    """Handle text, screenshot, and conversation history questions.

    Requires Bearer token authentication matching BACKEND_API_KEY.
    """
    prompt = request.prompt_text
    if not prompt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The question field cannot be empty.",
        )

    # Enforce image size limit AFTER base64 decoding.
    # The Pydantic validator confirms the data is valid base64; here we check
    # the decoded byte size so oversized payloads are rejected before the AI call.
    if request.image is not None:
        try:
            decoded_image = base64.b64decode(request.image.data_base64)
        except Exception:
            decoded_image = b""
        if len(decoded_image) > settings.max_image_bytes:
            max_mb = settings.max_image_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    f"Image exceeds maximum allowed size of {max_mb:.0f} MB "
                    f"({len(decoded_image)} bytes received)."
                ),
            )

    try:
        response = await provider.generate(request)
        return response
    except ProviderError as err:
        log.warning("Provider error (%s): %s", err.kind, err)
        raise HTTPException(
            status_code=err.status_code,
            detail=str(err),
        ) from err
    except HTTPException:
        raise
    except Exception as exc:
        log.error("Unexpected error in /api/ask: %s", type(exc).__name__, exc_info=exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing the request.",
        ) from exc


if __name__ == "__main__":
    import uvicorn

    config = get_settings()
    uvicorn.run(
        "backend.main:app",
        host=config.host,
        port=config.port,
        reload=config.debug,
    )
