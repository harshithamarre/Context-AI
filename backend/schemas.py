"""Request and response schemas matching the desktop client contract.

Compatible with `AIRequest.to_dict()` and `AIResponse.from_dict()`.
"""

from __future__ import annotations

import base64
import binascii
from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

SUPPORTED_IMAGE_MIME_TYPES = {
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/gif",
}


class HistoryMessage(BaseModel):
    role: str = Field(..., description="Role in conversation: 'user', 'assistant', 'model', or 'system'")
    text: str = Field(default="", description="Content text of message")


class ImagePayloadSchema(BaseModel):
    data_base64: str = Field(..., description="Base64 encoded image binary data")
    mime_type: str = Field(default="image/png", description="MIME type of the image")
    width: Optional[int] = Field(default=None, description="Width in pixels")
    height: Optional[int] = Field(default=None, description="Height in pixels")

    @field_validator("mime_type")
    @classmethod
    def validate_mime_type(cls, v: str) -> str:
        lowered = (v or "").strip().lower()
        if lowered not in SUPPORTED_IMAGE_MIME_TYPES:
            raise ValueError(
                f"Unsupported image MIME type: '{v}'. Must be one of {sorted(SUPPORTED_IMAGE_MIME_TYPES)}"
            )
        return lowered

    @field_validator("data_base64")
    @classmethod
    def validate_base64(cls, v: str) -> str:
        cleaned = (v or "").strip()
        if not cleaned:
            raise ValueError("Image data_base64 cannot be empty.")
        if "," in cleaned and cleaned.startswith("data:"):
            cleaned = cleaned.split(",", 1)[1]
        try:
            decoded = base64.b64decode(cleaned, validate=True)
            if len(decoded) == 0:
                raise ValueError("Decoded image data is empty.")
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 image data: {exc}") from exc
        return cleaned


class AskRequest(BaseModel):
    question: Optional[str] = Field(default=None, description="User question from voice or text input")
    user_text: Optional[str] = Field(default=None, description="Alternative field for user question")
    history: List[HistoryMessage] = Field(default_factory=list, description="Conversation turns history")
    image: Optional[ImagePayloadSchema] = Field(default=None, description="Screenshot or image context")
    model: Optional[str] = Field(default=None, description="Optional model identifier override")

    @property
    def prompt_text(self) -> str:
        """Resolve the effective prompt string."""
        return (self.question or self.user_text or "").strip()

    @field_validator("history")
    @classmethod
    def validate_history_length(cls, v: List[HistoryMessage]) -> List[HistoryMessage]:
        if len(v) > 100:
            raise ValueError("Conversation history exceeds maximum allowed limit (100 messages).")
        return v


class AskResponse(BaseModel):
    text: str = Field(..., description="Generated answer text")
    model: str = Field(..., description="Model identifier used to produce response")
    latency_seconds: float = Field(..., description="Total processing latency in seconds")


class HealthResponse(BaseModel):
    status: str = Field(default="ok", description="Server health status")
    provider: str = Field(..., description="Active AI provider")
    model: str = Field(..., description="Configured default model")
