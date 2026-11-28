"""Offline text-to-speech with pyttsx3.

pyttsx3 is not thread safe and ``runAndWait`` blocks, so all speech happens on
one dedicated worker thread. Responses are split into sentences and spoken one
at a time, which makes ``stop()`` take effect within a sentence (and instantly
on drivers that report word callbacks). A *generation counter* invalidates any
queued or in-flight speech when ``stop()`` or a new ``speak()`` is called.

Note: pyttsx3 plays audio through the operating system's speech engine (SAPI5
on Windows). It does not use sounddevice.
"""

from __future__ import annotations

import logging
import queue
import re
import threading
from typing import Callable, Optional

log = logging.getLogger(__name__)

_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
MAX_CHUNK_CHARS = 280


def prepare_speech_text(markdown: str) -> list[str]:
    """Strip Markdown and split into speakable chunks."""
    text = _CODE_FENCE.sub(" (code omitted) ", markdown)
    text = _LINK.sub(r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*(\d+)[.)]\s+", r"\1. ", text, flags=re.MULTILINE)
    text = re.sub(r"[*_>~|]+", "", text)
    pieces = [p.strip() for p in _SENTENCE_SPLIT.split(text) if p.strip()]

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > MAX_CHUNK_CHARS:
            chunks.append(current)
            current = piece
        else:
            current = f"{current} {piece}".strip()
    if current:
        chunks.append(current)
    return chunks


def _default_engine_factory():
    import pyttsx3

    return pyttsx3.init()


class TextToSpeech:
    def __init__(
        self,
        rate: int = 180,
        volume: float = 1.0,
        voice_id: Optional[str] = None,
        engine_factory: Optional[Callable[[], object]] = None,
        on_state: Optional[Callable[[bool], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.rate = rate
        self.volume = volume
        self.voice_id = voice_id
        self._engine_factory = engine_factory or _default_engine_factory
        self._on_state = on_state
        self._on_error = on_error
        self._queue: "queue.Queue[Optional[tuple[int, list[str]]]]" = queue.Queue()
        self._generation = 0
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._speaking = False
        self._last_spoken: str = ""

    # -- lifecycle -------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="contextai-tts", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        self.stop()
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=2.0)

    # -- public API ------------------------------------------------------
    @property
    def is_speaking(self) -> bool:
        return self._speaking

    def set_callbacks(
        self,
        on_state: Optional[Callable[[bool], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Callbacks run on the TTS thread; marshal to the GUI thread (e.g. via a Qt signal)."""
        self._on_state = on_state
        self._on_error = on_error

    def configure(self, rate: Optional[int] = None, volume: Optional[float] = None) -> None:
        if rate is not None:
            self.rate = rate
        if volume is not None:
            self.volume = volume

    def speak(self, markdown_text: str, force: bool = False) -> bool:
        """Speak ``markdown_text``, interrupting anything already playing.

        Returns True if speech was queued, or False if skipped (empty or duplicate).
        """
        cleaned = (markdown_text or "").strip()
        if not cleaned:
            return False
        if not force and cleaned == self._last_spoken:
            log.debug("Skipping duplicate TTS speech request: %r", cleaned[:60])
            return False
        self._last_spoken = cleaned
        chunks = prepare_speech_text(cleaned)
        with self._lock:
            self._generation += 1
            generation = self._generation
        if not chunks:
            return False
        self.start()
        self._queue.put((generation, chunks))
        return True

    def clear_last_spoken(self) -> None:
        """Reset deduplication state so the same text can be spoken again."""
        self._last_spoken = ""

    def stop(self) -> None:
        """Stop current and queued speech (non-blocking)."""
        with self._lock:
            self._generation += 1

    def list_voices(self) -> list[tuple[str, str]]:
        """(id, name) pairs. Creates a short-lived engine; call from any thread."""
        engine = self._engine_factory()
        try:
            return [(v.id, v.name) for v in engine.getProperty("voices")]
        finally:
            try:
                engine.stop()
            except Exception:
                pass

    # -- worker thread ---------------------------------------------------
    def _cancelled(self, generation: int) -> bool:
        return generation != self._generation

    def _init_com(self) -> None:
        """Windows SAPI needs COM initialised on the thread that uses it."""
        try:
            import comtypes

            comtypes.CoInitialize()
        except Exception:
            pass
        try:
            import pythoncom

            pythoncom.CoInitialize()
        except Exception:
            pass

    def _run(self) -> None:
        self._init_com()
        while True:
            item = self._queue.get()
            if item is None:
                return
            generation, chunks = item
            if self._cancelled(generation):
                continue
            self._set_speaking(True)
            try:
                for chunk in chunks:
                    if self._cancelled(generation):
                        break
                    self._say(chunk, generation)
            except Exception as exc:  # noqa: BLE001
                log.exception("Text-to-speech failed")
                if self._on_error:
                    self._on_error(f"Text-to-speech failed: {exc}")
            finally:
                # Only report "stopped" if no newer utterance is already queued.
                if self._queue.empty():
                    self._set_speaking(False)

    def _set_speaking(self, value: bool) -> None:
        if self._speaking != value:
            self._speaking = value
            if self._on_state:
                try:
                    self._on_state(value)
                except Exception:
                    log.debug("TTS state callback failed", exc_info=True)

    def _say(self, text: str, generation: int) -> None:
        engine = self._engine_factory()
        try:
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
            if self.voice_id:
                engine.setProperty("voice", self.voice_id)

            def on_word(name, location, length):  # instant stop on supporting drivers
                if self._cancelled(generation):
                    engine.stop()

            try:
                engine.connect("started-word", on_word)
            except Exception:
                pass
            engine.say(text)
            engine.runAndWait()
        finally:
            try:
                engine.stop()
            except Exception:
                pass
