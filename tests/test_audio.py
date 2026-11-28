import threading
import time

import numpy as np
import pytest

from core import audio_recorder as ar
from core.audio_recorder import (
    AudioRecorder,
    MicrophoneError,
    RecordingCancelled,
    SilenceDetector,
    VadConfig,
    list_input_devices,
    resolve_device,
    save_wav,
)

SR = ar.SAMPLE_RATE


def block(level: float, seconds: float = 0.05):
    n = int(SR * seconds)
    t = np.arange(n) / SR
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def feed_all(det, level, seconds):
    reason = None
    for _ in range(int(seconds / 0.05)):
        reason = det.feed(block(level))
        if reason:
            return reason
    return reason


def test_silence_after_speech_ends_recording():
    det = SilenceDetector(VadConfig(silence_seconds=0.6))
    assert feed_all(det, 0.0005, 0.3) is None      # calibration on near-silence
    assert feed_all(det, 0.3, 1.0) is None         # speech
    assert det.has_speech
    assert feed_all(det, 0.0005, 2.0) == "silence"  # then quiet


def test_no_speech_timeout():
    det = SilenceDetector(VadConfig(no_speech_timeout=1.0))
    assert feed_all(det, 0.0005, 3.0) == "no_speech"


def test_max_duration():
    det = SilenceDetector(VadConfig(max_seconds=1.0, no_speech_timeout=99))
    assert feed_all(det, 0.3, 3.0) == "max_duration"


def test_short_noise_burst_is_not_speech():
    det = SilenceDetector(VadConfig(min_speech_seconds=0.3, silence_seconds=0.5))
    feed_all(det, 0.0005, 0.3)
    det.feed(block(0.5, 0.05))  # 50 ms click
    assert not det.has_speech


class FakeStream:
    def __init__(self, callback, blocks, fail_on_start=False):
        self.callback, self.blocks, self.fail = callback, blocks, fail_on_start
        self.thread = None
        self.running = False

    def __enter__(self):
        if self.fail:
            raise RuntimeError("Error opening InputStream: Invalid number of channels")
        self.running = True

        def pump():
            for b in self.blocks:
                if not self.running:
                    return
                self.callback(b.reshape(-1, 1), len(b), None, None)
                time.sleep(0.005)

        self.thread = threading.Thread(target=pump, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.running = False
        return False


class FakeSD:
    def __init__(self, blocks, fail=False):
        self.blocks, self.fail = blocks, fail
        self.kwargs = None

    def InputStream(self, **kwargs):
        self.kwargs = kwargs
        return FakeStream(kwargs["callback"], self.blocks, self.fail)


def speech_then_silence():
    return [block(0.0005)] * 6 + [block(0.3)] * 20 + [block(0.0005)] * 60


def test_recorder_stops_on_silence_and_reports_levels():
    sd = FakeSD(speech_then_silence())
    levels = []
    rec = AudioRecorder(vad=VadConfig(silence_seconds=0.5), sd_module=sd)
    result = rec.record(threading.Event(), threading.Event(), on_level=levels.append)
    assert result.reason == "silence" and result.heard_speech
    assert result.audio.dtype == np.float32 and result.duration > 1.0
    assert sd.kwargs["samplerate"] == 16000 and sd.kwargs["channels"] == 1
    assert max(levels) > 0.5


def test_recorder_user_stop():
    sd = FakeSD([block(0.3)] * 200)
    stop = threading.Event()
    threading.Timer(0.15, stop.set).start()
    result = AudioRecorder(sd_module=sd).record(stop, threading.Event())
    assert result.reason == "user_stop" and result.audio.size > 0


def test_recorder_cancel():
    sd = FakeSD([block(0.3)] * 200)
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()
    with pytest.raises(RecordingCancelled):
        AudioRecorder(sd_module=sd).record(threading.Event(), cancel)


def test_recorder_device_error_is_friendly():
    with pytest.raises(MicrophoneError, match="microphone"):
        AudioRecorder(sd_module=FakeSD([], fail=True)).record(threading.Event(), threading.Event())


def test_recorder_no_audio_arriving(monkeypatch):
    sd = FakeSD([])  # stream opens but never delivers
    monkeypatch.setattr(ar.time, "monotonic", iter(range(0, 1000, 2)).__next__)
    with pytest.raises(MicrophoneError, match="No audio"):
        AudioRecorder(sd_module=sd).record(threading.Event(), threading.Event())


class DevicesSD:
    class default:
        hostapi = 0
        device = (1, 3)

    @staticmethod
    def query_devices():
        return [
            {"name": "Speakers", "max_input_channels": 0},
            {"name": "USB Mic", "max_input_channels": 1},
            {"name": "Stereo Mix (other API)", "max_input_channels": 2},
            {"name": "Headset", "max_input_channels": 1},
        ]

    @staticmethod
    def query_hostapis(index):
        return {"devices": [0, 1, 3]}


def test_list_and_resolve_devices():
    devices = list_input_devices(DevicesSD)
    assert [d.name for d in devices] == ["USB Mic", "Headset"]  # filtered to the default host API
    assert devices[0].is_default
    assert resolve_device("Headset", DevicesSD) == 3
    assert resolve_device("", DevicesSD) is None
    assert resolve_device("Unplugged", DevicesSD) is None


def test_real_portaudio_error_path_is_graceful():
    """With no microphone (CI/sandbox) the real sounddevice must raise MicrophoneError, not crash."""
    try:
        import importlib

        importlib.import_module("sounddevice")
    except OSError:
        pytest.skip("PortAudio not installed")
    if list_input_devices():
        pytest.skip("a real microphone is present")
    with pytest.raises(MicrophoneError):
        AudioRecorder().record(threading.Event(), threading.Event())


def test_save_wav_roundtrip(tmp_path):
    import wave

    path = save_wav(tmp_path / "a.wav", block(0.5, 0.5))
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getnframes() == 8000
