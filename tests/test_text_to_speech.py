import time

from core.text_to_speech import TextToSpeech, prepare_speech_text


def test_markdown_is_stripped_for_speech():
    text = "## Steps\n1. Add **2** and `3`.\n```python\nprint(1)\n```\nSee [docs](http://x.y). Done!"
    spoken = " ".join(prepare_speech_text(text))
    assert "**" not in spoken and "`" not in spoken and "http" not in spoken and "print" not in spoken
    assert "docs" in spoken and "Add 2 and 3" in spoken and "code omitted" in spoken


def test_long_text_is_chunked():
    chunks = prepare_speech_text("This is a sentence. " * 100)
    assert len(chunks) > 1 and all(len(c) <= 300 for c in chunks)


def test_empty_text_gives_no_chunks():
    assert prepare_speech_text("```code```") == ["(code omitted)"]
    assert prepare_speech_text("   ") == []


class FakeEngine:
    log = []
    delay = 0.0

    def __init__(self):
        self.props = {}

    def setProperty(self, k, v):
        self.props[k] = v

    def connect(self, *a):
        pass

    def say(self, text):
        self.text = text

    def runAndWait(self):
        time.sleep(FakeEngine.delay)
        FakeEngine.log.append((self.text, dict(self.props)))

    def stop(self):
        pass


def wait_for(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


def test_speaks_sentences_with_settings_and_reports_state():
    FakeEngine.log, FakeEngine.delay = [], 0.0
    states = []
    tts = TextToSpeech(rate=222, volume=0.5, engine_factory=FakeEngine, on_state=states.append)
    tts.speak("First sentence. Second sentence.")
    assert wait_for(lambda: states == [True, False])
    assert [t for t, _ in FakeEngine.log] == ["First sentence. Second sentence."]
    assert FakeEngine.log[0][1] == {"rate": 222, "volume": 0.5}
    tts.shutdown()


def test_stop_cancels_remaining_chunks():
    FakeEngine.log, FakeEngine.delay = [], 0.15
    tts = TextToSpeech(engine_factory=FakeEngine)
    tts.speak(("word " * 70 + ". ") * 4)  # several chunks
    assert wait_for(lambda: len(FakeEngine.log) >= 1)
    tts.stop()
    time.sleep(0.6)
    spoken = len(FakeEngine.log)
    assert 1 <= spoken < 4
    tts.shutdown()


def test_new_speech_replaces_old():
    FakeEngine.log, FakeEngine.delay = [], 0.1
    tts = TextToSpeech(engine_factory=FakeEngine)
    tts.speak(("alpha " * 60 + ". ") * 3)
    wait_for(lambda: len(FakeEngine.log) >= 1)
    tts.speak("Replacement.")
    assert wait_for(lambda: any(t == "Replacement." for t, _ in FakeEngine.log))
    tts.shutdown()


def test_engine_failure_reports_error_without_crashing():
    errors = []

    def broken():
        raise RuntimeError("no audio device")

    tts = TextToSpeech(engine_factory=broken, on_error=errors.append)
    tts.speak("Hello there.")
    assert wait_for(lambda: bool(errors))
    assert "no audio device" in errors[0]
    tts.shutdown()


def test_duplicate_speech_is_ignored_unless_forced():
    FakeEngine.log, FakeEngine.delay = [], 0.0
    tts = TextToSpeech(engine_factory=FakeEngine)
    assert tts.speak("Hello duplicate test.") is True
    assert wait_for(lambda: len(FakeEngine.log) == 1)
    # Consecutive identical utterance should be skipped
    assert tts.speak("Hello duplicate test.") is False
    assert len(FakeEngine.log) == 1
    # Forcing allows it
    assert tts.speak("Hello duplicate test.", force=True) is True
    assert wait_for(lambda: len(FakeEngine.log) == 2)
    tts.shutdown()


def test_clear_last_spoken_allows_respeaking():
    FakeEngine.log, FakeEngine.delay = [], 0.0
    tts = TextToSpeech(engine_factory=FakeEngine)
    tts.speak("Utterance A.")
    assert wait_for(lambda: len(FakeEngine.log) == 1)
    tts.clear_last_spoken()
    assert tts.speak("Utterance A.") is True
    assert wait_for(lambda: len(FakeEngine.log) == 2)
    tts.shutdown()


def test_real_pyttsx3_engine_can_be_created():
    """Smoke test with the real library (espeak on Linux, SAPI5 on Windows)."""
    import pytest

    try:
        voices = TextToSpeech().list_voices()
    except Exception as exc:  # no speech engine installed
        pytest.skip(f"no system speech engine: {exc}")
    assert isinstance(voices, list)
