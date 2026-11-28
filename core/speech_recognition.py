"""Speech-to-text with Faster-Whisper.

The model is loaded lazily (first transcription or explicit ``load()``), kept in
memory, and re-created only when the model size/device changes. The first run
downloads the model from Hugging Face, which needs internet access once.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
MIN_AUDIO_SECONDS = 0.25

TECHNICAL_INITIAL_PROMPT = (
    "Explain deep learning, neural networks, convolutional neural networks, "
    "machine learning algorithms, natural language processing, artificial intelligence, "
    "Python, code, debugging, errors, traceback, APIs."
)

# Approximate download sizes, used only for friendly progress messages.
MODEL_DOWNLOAD_HINT = {
    "tiny": "~75 MB", "base": "~145 MB", "small": "~480 MB", "medium": "~1.5 GB",
}


class SpeechRecognitionError(RuntimeError):
    """Model could not be loaded or transcription failed (message is user-presentable)."""


def default_compute_type(device: str) -> str:
    return {"cpu": "int8", "cuda": "float16"}.get(device, "auto")


class SpeechRecognizer:
    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        language: str = "en",
        model_factory: Optional[Callable[..., object]] = None,
        initial_prompt: Optional[str] = TECHNICAL_INITIAL_PROMPT,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.language = language
        self.initial_prompt = initial_prompt
        self._model_factory = model_factory
        self._model = None
        self._lock = threading.Lock()
        self.last_avg_logprob: float = 0.0
        self.last_low_confidence: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def reconfigure(self, model_size: str, device: str) -> bool:
        """Apply new settings. Returns True if the loaded model was discarded."""
        with self._lock:
            if model_size == self.model_size and device == self.device:
                return False
            self.model_size, self.device = model_size, device
            self._model = None
            return True

    def _create_model(self):
        factory = self._model_factory
        if factory is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise SpeechRecognitionError(
                    "Faster-Whisper is not installed. Run: pip install faster-whisper"
                ) from exc
            factory = WhisperModel
        base = self.model_size.split(".")[0]
        log.info(
            "Loading Whisper model %r on %s (first run downloads %s)",
            self.model_size, self.device, MODEL_DOWNLOAD_HINT.get(base, "the model"),
        )
        try:
            return factory(self.model_size, device=self.device, compute_type=default_compute_type(self.device))
        except ImportError as exc:
            raise SpeechRecognitionError(f"A speech-recognition dependency is missing: {exc}") from exc
        except Exception as exc:
            message = str(exc)
            hint = ""
            lowered = message.lower()
            if any(w in lowered for w in ("connect", "resolve", "offline", "timeout", "huggingface", "network")):
                hint = (
                    " The model has to be downloaded once - check your internet connection "
                    "and try again."
                )
            elif "cuda" in lowered or "cublas" in lowered or "cudnn" in lowered:
                hint = " Set the speech device to 'cpu' in Settings."
            raise SpeechRecognitionError(
                f"Could not load the speech model '{self.model_size}': {message}.{hint}"
            ) from exc

    def load(self) -> None:
        """Load the model now (blocking). Safe to call repeatedly."""
        with self._lock:
            if self._model is None:
                self._model = self._create_model()

    def transcribe(self, audio: np.ndarray, on_loading: Optional[Callable[[], None]] = None) -> str:
        """Transcribe mono float32 16 kHz audio. Returns '' when nothing was said."""
        if audio is None or audio.size < SAMPLE_RATE * MIN_AUDIO_SECONDS:
            return ""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if not self.is_loaded and on_loading:
            on_loading()
        with self._lock:
            if self._model is None:
                self._model = self._create_model()
            try:
                vad_params = dict(
                    threshold=0.5,
                    min_speech_duration_ms=250,
                    max_speech_duration_s=float("inf"),
                    min_silence_duration_ms=500,
                    speech_pad_ms=400,
                )
                segments, info = self._model.transcribe(
                    audio,
                    language=self.language,
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters=vad_params,
                    condition_on_previous_text=False,
                    initial_prompt=self.initial_prompt,
                )
                seg_list = list(segments)
                text = " ".join(segment.text.strip() for segment in seg_list).strip()
                logprobs = [getattr(s, "avg_logprob", 0.0) for s in seg_list if getattr(s, "avg_logprob", None) is not None]
                self.last_avg_logprob = float(np.mean(logprobs)) if logprobs else 0.0
                # Low confidence if logprob is poor or high no_speech_prob
                has_no_speech = any(getattr(s, "no_speech_prob", 0.0) > 0.6 for s in seg_list)
                self.last_low_confidence = bool(seg_list and (self.last_avg_logprob < -0.9 or has_no_speech))
            except Exception as exc:
                log.exception("Transcription failed")
                raise SpeechRecognitionError(f"Transcription failed: {exc}") from exc
        log.info(
            "Transcription completed: %r (model=%s, lang=%s, chars=%d, avg_logprob=%.2f, low_conf=%s)",
            text, self.model_size, self.language, len(text), self.last_avg_logprob, self.last_low_confidence,
        )
        return text
