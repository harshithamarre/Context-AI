"""Microphone recording with silence detection (sounddevice).

``AudioRecorder.record`` is a **blocking** call meant to run in a worker thread.
It returns 16 kHz mono float32 audio - exactly what Faster-Whisper expects.

Recording stops when:
  * the caller sets ``stop_event``                 -> reason ``"user_stop"``
  * speech was heard and then silence lasted long  -> reason ``"silence"``
  * nothing was said for a while                   -> reason ``"no_speech"``
  * the maximum duration is reached                -> reason ``"max_duration"``
and is aborted (``RecordingCancelled``) when ``cancel_event`` is set.

Audio only lives in memory. ``save_wav`` is used solely when the user enables
"save captures" in Settings.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
BLOCK_SECONDS = 0.05


class MicrophoneError(RuntimeError):
    """Microphone missing, busy, blocked by privacy settings, or silent."""


class RecordingCancelled(Exception):
    """Raised inside ``record`` when the user cancels."""


@dataclass
class VadConfig:
    silence_seconds: float = 1.5       # silence after speech that ends the recording
    max_seconds: float = 60.0
    no_speech_timeout: float = 8.0     # give up if nobody speaks
    min_speech_seconds: float = 0.3    # speech needed before silence can end the take
    calibration_seconds: float = 0.25  # initial noise-floor measurement
    threshold_multiplier: float = 3.0
    absolute_min_threshold: float = 0.012  # RMS (0..1) below which it's always silence
    noise_floor_cap: float = 0.02
    stop_on_silence: bool = True       # False in Push-to-Talk so release controls stop


class SilenceDetector:
    """Energy based end-of-speech detector, fed one audio block at a time."""

    def __init__(self, config: VadConfig, sample_rate: int = SAMPLE_RATE) -> None:
        self.cfg = config
        self.sample_rate = sample_rate
        self.elapsed = 0.0
        self.speech_time = 0.0
        self.silence_run = 0.0
        self.has_speech = False
        self._calib_time = 0.0
        self._calib_sum = 0.0
        self._calib_count = 0
        self.threshold = config.absolute_min_threshold

    @staticmethod
    def rms(block: np.ndarray) -> float:
        if block.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))

    def feed(self, block: np.ndarray) -> Optional[str]:
        """Process a block; return a stop reason or ``None`` to keep recording."""
        duration = block.size / self.sample_rate
        self.elapsed += duration
        level = self.rms(block)

        if self._calib_time < self.cfg.calibration_seconds:
            self._calib_time += duration
            self._calib_sum += level
            self._calib_count += 1
            floor = min(self._calib_sum / max(self._calib_count, 1), self.cfg.noise_floor_cap)
            self.threshold = max(self.cfg.absolute_min_threshold, floor * self.cfg.threshold_multiplier)
            # Don't judge speech while calibrating, but still honour the time limits.
        elif level > self.threshold:
            self.speech_time += duration
            self.silence_run = 0.0
            if self.speech_time >= self.cfg.min_speech_seconds:
                self.has_speech = True
        elif self.has_speech:
            self.silence_run += duration
            if self.cfg.stop_on_silence and self.silence_run >= self.cfg.silence_seconds:
                return "silence"

        if self.elapsed >= self.cfg.max_seconds:
            return "max_duration"
        if self.cfg.stop_on_silence and not self.has_speech and self.elapsed >= self.cfg.no_speech_timeout:
            return "no_speech"
        return None


@dataclass
class RecordingResult:
    audio: np.ndarray
    reason: str
    heard_speech: bool
    sample_rate: int = SAMPLE_RATE
    peak: float = 0.0
    clipping: bool = False
    low_volume: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return float(self.audio.size) / self.sample_rate


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    is_default: bool = False


def _load_sounddevice():
    try:
        import sounddevice as sd
    except OSError as exc:  # PortAudio shared library missing
        raise MicrophoneError(
            "The audio library (PortAudio) could not be loaded. "
            "Reinstall the 'sounddevice' package: pip install --force-reinstall sounddevice"
        ) from exc
    except ImportError as exc:
        raise MicrophoneError("The 'sounddevice' package is not installed. Run: pip install sounddevice") from exc
    return sd


def list_input_devices(sd_module=None) -> list[InputDevice]:
    """Input-capable devices, restricted to the default host API to avoid duplicates."""
    sd = sd_module or _load_sounddevice()
    try:
        devices = sd.query_devices()
    except Exception as exc:
        raise MicrophoneError(f"Could not query audio devices: {exc}") from exc

    allowed: Optional[set[int]] = None
    try:
        default_api = sd.query_hostapis(sd.default.hostapi)
        allowed = set(default_api.get("devices", []))
    except Exception:
        allowed = None

    default_index: Optional[int] = None
    try:
        value = sd.default.device
        default_index = int(value[0]) if not isinstance(value, int) else int(value)
        if default_index < 0:
            default_index = None
    except Exception:
        default_index = None

    result: list[InputDevice] = []
    for index, info in enumerate(devices):
        if info.get("max_input_channels", 0) <= 0:
            continue
        if allowed is not None and allowed and index not in allowed:
            continue
        result.append(InputDevice(index, str(info["name"]), index == default_index))
    return result


def resolve_device(name: str, sd_module=None) -> Optional[int]:
    """Map a stored device *name* to an index. Empty/unknown -> ``None`` (system default)."""
    if not name:
        return None
    try:
        for device in list_input_devices(sd_module):
            if device.name == name:
                return device.index
    except MicrophoneError:
        return None
    log.warning("Configured microphone %r not found; using the system default", name)
    return None


class AudioRecorder:
    def __init__(self, device: Optional[int] = None, vad: Optional[VadConfig] = None, sd_module=None) -> None:
        self.device = device
        self.vad = vad or VadConfig()
        self._sd = sd_module

    def _sounddevice(self):
        if self._sd is None:
            self._sd = _load_sounddevice()
        return self._sd

    def record(
        self,
        stop_event: threading.Event,
        cancel_event: threading.Event,
        on_level: Optional[Callable[[float], None]] = None,
    ) -> RecordingResult:
        sd = self._sounddevice()
        blocks: "queue.Queue[np.ndarray]" = queue.Queue()
        status_seen: list[str] = []

        def callback(indata, frames, time_info, status):  # runs on PortAudio's thread
            if status:
                status_seen.append(str(status))
            blocks.put(np.array(indata[:, 0], dtype=np.float32, copy=True))

        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=self.device,
                blocksize=int(SAMPLE_RATE * BLOCK_SECONDS),
                callback=callback,
            )
        except Exception as exc:
            raise MicrophoneError(self._explain(exc)) from exc

        detector = SilenceDetector(self.vad)
        chunks: list[np.ndarray] = []
        reason = "user_stop"
        last_block = time.monotonic()
        try:
            with stream:
                while True:
                    if cancel_event.is_set():
                        raise RecordingCancelled()
                    if stop_event.is_set():
                        reason = "user_stop"
                        break
                    try:
                        block = blocks.get(timeout=0.1)
                    except queue.Empty:
                        if time.monotonic() - last_block > 3.0:
                            raise MicrophoneError(
                                "No audio is arriving from the microphone. Check that it is "
                                "connected and not muted."
                            )
                        continue
                    last_block = time.monotonic()
                    chunks.append(block)
                    level = SilenceDetector.rms(block)
                    if on_level:
                        on_level(min(1.0, level * 8.0))
                    stop_reason = detector.feed(block)
                    if stop_reason:
                        reason = stop_reason
                        break
        except (MicrophoneError, RecordingCancelled):
            raise
        except Exception as exc:
            raise MicrophoneError(self._explain(exc)) from exc

        if status_seen:
            log.debug("Audio stream status flags: %s", set(status_seen))
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        clipping = peak >= 0.99
        low_volume = (0.0 < peak < 0.05)
        log.info(
            "Recorded %.2fs (reason=%s, speech=%s, peak=%.3f, clipping=%s, low_vol=%s)",
            audio.size / SAMPLE_RATE, reason, detector.has_speech, peak, clipping, low_volume,
        )
        return RecordingResult(
            audio=audio,
            reason=reason,
            heard_speech=detector.has_speech,
            peak=peak,
            clipping=clipping,
            low_volume=low_volume,
        )

    @staticmethod
    def _explain(exc: Exception) -> str:
        text = str(exc)
        lowered = text.lower()
        if "invalid number of channels" in lowered or "no default input" in lowered or "device unavailable" in lowered:
            return (
                "No usable microphone was found. Connect a microphone or choose one in "
                f"Settings. ({text})"
            )
        if "permission" in lowered or "access" in lowered or "denied" in lowered:
            return (
                "Windows blocked microphone access. Open Settings > Privacy & security > "
                f"Microphone and allow desktop apps. ({text})"
            )
        return f"Could not open the microphone: {text}"


def save_wav(path: Path, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Path:
    """Write float32 audio to a 16-bit mono WAV file."""
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return path