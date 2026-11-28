"""Assistant state machine values shared by the controller and the UI."""

from __future__ import annotations

from enum import Enum


class AssistantState(str, Enum):
    IDLE = "idle"
    CAPTURING = "capturing"        # grabbing the screen
    LISTENING = "listening"        # microphone is open
    PROCESSING = "processing"      # audio transcription or AI generation
    TRANSCRIBING = "transcribing"  # Faster-Whisper is running
    CONFIRMING = "confirming"      # transcript shown, waiting for edit / auto-send
    THINKING = "thinking"          # waiting for Gemini
    SPEAKING = "speaking"          # text-to-speech is playing

    @property
    def label(self) -> str:
        return {
            AssistantState.IDLE: "Ready",
            AssistantState.CAPTURING: "Capturing screen",
            AssistantState.LISTENING: "Listening",
            AssistantState.PROCESSING: "Processing",
            AssistantState.TRANSCRIBING: "Transcribing",
            AssistantState.CONFIRMING: "Check your question",
            AssistantState.THINKING: "Thinking",
            AssistantState.SPEAKING: "Speaking",
        }[self]

    @property
    def busy(self) -> bool:
        return self in (
            AssistantState.CAPTURING,
            AssistantState.PROCESSING,
            AssistantState.TRANSCRIBING,
            AssistantState.THINKING,
        )

    @property
    def is_processing(self) -> bool:
        return self in (
            AssistantState.PROCESSING,
            AssistantState.TRANSCRIBING,
            AssistantState.THINKING,
        )
