"""Tiny earcons (start/stop beeps) played with sounddevice.

This is the only audio *playback* done through sounddevice; spoken answers are
played by pyttsx3 via the operating system's speech engine.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

PLAY_RATE = 44_100


def make_tone(frequency: float, seconds: float = 0.09, volume: float = 0.2) -> np.ndarray:
    """A short sine beep with a fade in/out to avoid clicks."""
    t = np.linspace(0, seconds, int(PLAY_RATE * seconds), endpoint=False)
    tone = np.sin(2 * np.pi * frequency * t)
    fade = min(len(tone) // 4, int(PLAY_RATE * 0.01))
    if fade:
        ramp = np.linspace(0.0, 1.0, fade)
        tone[:fade] *= ramp
        tone[-fade:] *= ramp[::-1]
    return (tone * volume).astype(np.float32)


def play_earcon(kind: str, sd_module=None) -> bool:
    """Play a non-blocking cue: ``"start"`` (rising) or ``"stop"`` (falling).

    Returns False (and never raises) if audio output is unavailable.
    """
    try:
        sd = sd_module
        if sd is None:
            import sounddevice as sd  # type: ignore[no-redef]
        freqs = (660.0, 880.0) if kind == "start" else (880.0, 600.0)
        signal = np.concatenate([make_tone(freqs[0]), make_tone(freqs[1])])
        sd.play(signal, PLAY_RATE, blocking=False)
        return True
    except Exception as exc:  # no output device, PortAudio missing, ...
        log.debug("Earcon skipped: %s", exc)
        return False
