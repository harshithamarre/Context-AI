import numpy as np
import pytest

from core.speech_recognition import (
    TECHNICAL_INITIAL_PROMPT,
    SpeechRecognitionError,
    SpeechRecognizer,
    default_compute_type,
)


class Seg:
    def __init__(self, text):
        self.text = text


class FakeModel:
    def __init__(self, *args, **kwargs):
        self.init = (args, kwargs)
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        return iter([Seg(" explain this "), Seg("step by step ")]), object()


def audio(seconds=1.0):
    return (np.random.rand(int(16000 * seconds)).astype(np.float32) - 0.5) * 0.2


def test_transcribe_joins_segments_and_loads_lazily():
    created = []

    def factory(size, device, compute_type):
        m = FakeModel(size, device=device, compute_type=compute_type)
        created.append(m)
        return m

    rec = SpeechRecognizer("base.en", "cpu", model_factory=factory)
    assert not rec.is_loaded
    loading = []
    assert rec.transcribe(audio(), on_loading=lambda: loading.append(1)) == "explain this step by step"
    assert loading == [1] and rec.is_loaded
    assert created[0].init[1]["compute_type"] == "int8"
    kwargs = created[0].calls[0][1]
    assert kwargs["language"] == "en" and kwargs["vad_filter"] is True
    assert kwargs["initial_prompt"] == TECHNICAL_INITIAL_PROMPT
    assert kwargs["vad_parameters"]["speech_pad_ms"] == 400
    rec.transcribe(audio())
    assert len(created) == 1  # model reused


def test_too_short_audio_returns_empty_without_loading():
    rec = SpeechRecognizer(model_factory=lambda *a, **k: pytest.fail("should not load"))
    assert rec.transcribe(np.zeros(100, dtype=np.float32)) == ""


def test_reconfigure_discards_model_only_when_changed():
    rec = SpeechRecognizer("base.en", "cpu", model_factory=lambda *a, **k: FakeModel())
    rec.load()
    assert rec.reconfigure("base.en", "cpu") is False and rec.is_loaded
    assert rec.reconfigure("small.en", "cpu") is True and not rec.is_loaded


def test_download_failure_has_helpful_message():
    def boom(*a, **k):
        raise RuntimeError("ConnectError: Name or service not known (huggingface.co)")

    with pytest.raises(SpeechRecognitionError, match="internet connection"):
        SpeechRecognizer(model_factory=boom).load()


def test_transcription_error_is_wrapped():
    class Bad(FakeModel):
        def transcribe(self, *a, **k):
            raise RuntimeError("kaboom")

    with pytest.raises(SpeechRecognitionError, match="kaboom"):
        SpeechRecognizer(model_factory=lambda *a, **k: Bad()).transcribe(audio())


def test_compute_types():
    assert default_compute_type("cpu") == "int8"
    assert default_compute_type("cuda") == "float16"
    assert default_compute_type("auto") == "auto"


def test_low_confidence_detection():
    class LowConfSeg:
        text = "unclear murmur"
        avg_logprob = -1.5
        no_speech_prob = 0.8

    class LowConfModel:
        def transcribe(self, *a, **k):
            return iter([LowConfSeg()]), object()

    rec = SpeechRecognizer(model_factory=lambda *a, **k: LowConfModel())
    res = rec.transcribe(audio())
    assert res == "unclear murmur"
    assert rec.last_low_confidence is True