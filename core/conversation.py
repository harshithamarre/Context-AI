"""Conversation memory for follow-up questions.

History is text only. The most recent screenshot is stored separately (in
memory, never on disk) and attached to each request, so a follow-up such as
"and what about option C?" still has the screen context.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from core.screen_capture import ImagePayload


@dataclass(frozen=True)
class Message:
    role: str  # "user" or "assistant"
    text: str
    timestamp: datetime = field(default_factory=datetime.now)


class ConversationManager:
    def __init__(self, max_turns: int = 10) -> None:
        self.max_turns = max_turns
        self._messages: list[Message] = []
        self._screenshot: Optional[ImagePayload] = None
        self._screenshot_description = ""
        self._lock = threading.Lock()

    # -- history ----------------------------------------------------------
    def commit_exchange(self, user_text: str, assistant_text: str) -> None:
        """Record a *completed* question/answer pair (keeps roles alternating)."""
        with self._lock:
            self._messages.append(Message("user", user_text))
            self._messages.append(Message("assistant", assistant_text))
            limit = max(self.max_turns, 0) * 2
            self._messages = self._messages[-limit:] if limit else []

    def history(self) -> list[Message]:
        with self._lock:
            return list(self._messages)

    @property
    def turn_count(self) -> int:
        with self._lock:
            return len(self._messages) // 2

    # -- screenshot -------------------------------------------------------
    def set_screenshot(self, payload: Optional[ImagePayload], description: str = "") -> None:
        with self._lock:
            self._screenshot = payload
            self._screenshot_description = description

    @property
    def screenshot(self) -> Optional[ImagePayload]:
        with self._lock:
            return self._screenshot

    @property
    def screenshot_description(self) -> str:
        with self._lock:
            return self._screenshot_description

    def clear_history(self) -> None:
        """Forget the dialogue but keep the current screenshot."""
        with self._lock:
            self._messages.clear()

    def clear(self) -> None:
        with self._lock:
            self._messages.clear()
            self._screenshot = None
            self._screenshot_description = ""
