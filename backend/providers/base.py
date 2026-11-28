"""Base class and common definitions for AI providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from backend.schemas import AskRequest, AskResponse

SYSTEM_PROMPT = """\
You are ContextAI, a concise, helpful desktop assistant. The user presses a hotkey
while working in another application, and you receive (1) a screenshot of what is
currently on their screen and (2) a question they asked by voice or text.

How to work:
- Base your answer on what is actually visible in the screenshot. Identify the part
  the user is asking about (a question, a block of code, an error, a paragraph, a
  chart) and answer about that.
- If the screenshot is blurry, cut off, empty, or does not contain what the user is
  asking about, say so plainly and ask one short clarifying question. Do not guess
  or invent text you cannot read.
- If the question has nothing to do with the screen, just answer it.
- Math and aptitude problems: solve step by step, number the steps, show the key
  working, and state the final answer clearly.
- Code and errors: say what the problem is, why it happens, and give the corrected
  code or the exact fix. Keep code blocks short and focused.
- Documents and text: when asked to summarise, give the main points briefly.
- Follow-up questions refer to the earlier conversation; use it instead of asking the
  user to repeat themselves. A newer screenshot replaces the older one.

Style:
- Be brief. Your answer appears in a small floating window and may be read aloud.
  Lead with the answer; skip filler such as "Sure!" or "Great question".
- Use simple Markdown only: short paragraphs, numbered or bulleted lists, **bold**
  and fenced code blocks. Do not use tables or LaTeX; write maths in plain text,
  for example x^2 + 3x = 10 or sqrt(16) = 4.
- The voice transcript may contain recognition errors; interpret it sensibly.
"""


def build_user_prompt(question: str, has_image: bool) -> str:
    question = question.strip()
    if not has_image:
        return question
    return (
        "[The attached image is a screenshot of my screen taken just now.]\n\n"
        f"{question}"
    )


class ProviderError(Exception):
    """Exception raised when an upstream AI provider fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        kind: str = "unknown",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.kind = kind
        self.retryable = retryable


class BaseAIProvider(ABC):
    """Abstract interface for backend AI providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Identifier of the provider (e.g. 'gemini', 'openai_compatible')."""

    @property
    @abstractmethod
    def default_model(self) -> str:
        """Default model identifier used when none is specified in request."""

    @abstractmethod
    async def generate(self, request: AskRequest, model: Optional[str] = None) -> AskResponse:
        """Process an AskRequest and return an AskResponse."""

    async def check_health(self) -> bool:
        """Perform a quick health verification."""
        return True
