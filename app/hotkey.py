"""System-wide keyboard shortcut using Windows ``RegisterHotKey`` + hold tracking.

* ``parse_hotkey`` is pure Python and works everywhere (unit-tested).
* ``GlobalHotkey`` registers the combination on a dedicated thread running a
  Win32 message loop (``RegisterHotKey`` is bound to the thread that calls it).
* When the combination is pressed:
    - If released before ``hold_threshold_ms``, ``activated`` fires (tap).
    - Once held past ``hold_threshold_ms``, ``hold_started`` fires, and
      ``hold_released`` fires as soon as any key in the combo is released.

NOTE: the Win32 part can only run on Windows. On other platforms ``start``
reports a failure instead of crashing.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import QObject, Signal

log = logging.getLogger(__name__)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
PM_REMOVE = 0x0001
ERROR_HOTKEY_ALREADY_REGISTERED = 1409
HOTKEY_ID = 0xC0DE

VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_LWIN = 0x5B
VK_RWIN = 0x5C

_MODIFIERS = {
    "ctrl": MOD_CONTROL, "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "alt": MOD_ALT,
    "win": MOD_WIN, "windows": MOD_WIN, "super": MOD_WIN, "meta": MOD_WIN,
}
_NAMED_KEYS = {
    "space": 0x20, "enter": 0x0D, "return": 0x0D, "tab": 0x09, "esc": 0x1B, "escape": 0x1B,
    "backspace": 0x08, "insert": 0x2D, "delete": 0x2E, "del": 0x2E, "home": 0x24, "end": 0x23,
    "pageup": 0x21, "pgup": 0x21, "pagedown": 0x22, "pgdn": 0x22,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
}


@dataclass(frozen=True)
class HotkeyCombo:
    modifiers: int
    vk: int
    display: str


def parse_hotkey(text: str) -> HotkeyCombo:
    """Parse e.g. ``"ctrl+shift+space"`` into modifier flags + virtual-key code.

    Raises ``ValueError`` with a user-friendly message when invalid.
    """
    parts = [p.strip().lower() for p in (text or "").replace(" ", "").split("+") if p.strip()]
    if len(parts) < 2:
        raise ValueError("Use at least one modifier and a key, e.g. ctrl+shift+space.")
    *mods, key = parts
    modifiers = 0
    shown: list[str] = []
    for mod in mods:
        if mod not in _MODIFIERS:
            raise ValueError(f"Unknown modifier '{mod}'. Use ctrl, shift, alt or win.")
        flag = _MODIFIERS[mod]
        if not modifiers & flag:
            modifiers |= flag
            shown.append({MOD_CONTROL: "Ctrl", MOD_SHIFT: "Shift", MOD_ALT: "Alt", MOD_WIN: "Win"}[flag])
    if key in _MODIFIERS:
        raise ValueError("The last part must be a key, not a modifier.")

    if key in _NAMED_KEYS:
        vk = _NAMED_KEYS[key]
        shown.append(key.capitalize())
    elif len(key) == 1 and key.isalnum() and key.isascii():
        vk = ord(key.upper())
        shown.append(key.upper())
    elif key.startswith("f") and key[1:].isdigit() and 1 <= int(key[1:]) <= 24:
        vk = 0x70 + int(key[1:]) - 1
        shown.append(key.upper())
    else:
        raise ValueError(f"Unsupported key '{key}'. Use a letter, digit, F1-F24, space, enter, etc.")
    return HotkeyCombo(modifiers, vk, "+".join(shown))


def _is_combo_held(user32, combo: HotkeyCombo) -> bool:
    """Return True only while the main key and all required modifiers are held down."""
    def is_down(vk: int) -> bool:
        return bool(user32.GetAsyncKeyState(vk) & 0x8000)

    if not is_down(combo.vk):
        return False
    if (combo.modifiers & MOD_CONTROL) and not is_down(VK_CONTROL):
        return False
    if (combo.modifiers & MOD_SHIFT) and not is_down(VK_SHIFT):
        return False
    if (combo.modifiers & MOD_ALT) and not is_down(VK_MENU):
        return False
    if (combo.modifiers & MOD_WIN) and not (is_down(VK_LWIN) or is_down(VK_RWIN)):
        return False
    return True


class GlobalHotkey(QObject):
    """Registers one system-wide hotkey and emits tap or hold/release signals."""

    activated = Signal()
    hold_started = Signal()
    hold_released = Signal()
    registration_failed = Signal(str)
    registered = Signal(str)

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._thread: Optional[threading.Thread] = None
        self._thread_id: Optional[int] = None
        self._combo: Optional[HotkeyCombo] = None
        self._hold_threshold_ms: int = 200

    @property
    def is_active(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def display(self) -> str:
        return self._combo.display if self._combo else ""

    def start(self, text: str, hold_threshold_ms: int = 200) -> bool:
        """(Re)register the hotkey. Returns True on success; failures also emit a signal."""
        self.stop()
        self._hold_threshold_ms = max(0, int(hold_threshold_ms))
        try:
            combo = parse_hotkey(text)
        except ValueError as exc:
            self.registration_failed.emit(f"Invalid shortcut '{text}': {exc}")
            return False
        if sys.platform != "win32":
            self.registration_failed.emit(
                "Global shortcuts are only supported on Windows. Use the tray icon menu instead."
            )
            return False

        ready = threading.Event()
        outcome: dict[str, object] = {"ok": False, "message": ""}
        self._thread = threading.Thread(
            target=self._message_loop, args=(combo, ready, outcome), name="contextai-hotkey", daemon=True
        )
        self._thread.start()
        if not ready.wait(timeout=3.0):
            self.registration_failed.emit("Timed out while registering the keyboard shortcut.")
            return False
        if not outcome["ok"]:
            self._thread = None
            self.registration_failed.emit(str(outcome["message"]))
            return False
        self._combo = combo
        log.info("Global hotkey registered: %s (hold threshold=%dms)", combo.display, self._hold_threshold_ms)
        self.registered.emit(combo.display)
        return True

    def stop(self) -> None:
        thread, thread_id = self._thread, self._thread_id
        self._thread = None
        if thread and thread.is_alive() and thread_id and sys.platform == "win32":
            try:
                import ctypes

                ctypes.windll.user32.PostThreadMessageW(thread_id, WM_QUIT, 0, 0)
            except Exception:  # pragma: no cover - defensive
                log.debug("Could not post WM_QUIT", exc_info=True)
            thread.join(timeout=2.0)
        self._thread_id = None
        self._combo = None

    # ---- runs on the hotkey thread (Windows only) -------------------------
    def _track_hold_and_release(self, user32, combo: HotkeyCombo, msg) -> bool:
        """Poll key state after WM_HOTKEY. Returns True if WM_QUIT was received."""
        import ctypes

        deadline = time.monotonic() + (self._hold_threshold_ms / 1000.0)
        hold_emitted = False

        while True:
            while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                if msg.message == WM_QUIT:
                    if hold_emitted:
                        self.hold_released.emit()
                    return True

            if not _is_combo_held(user32, combo):
                if hold_emitted:
                    self.hold_released.emit()
                else:
                    self.activated.emit()
                return False

            if not hold_emitted and time.monotonic() >= deadline:
                hold_emitted = True
                self.hold_started.emit()

            time.sleep(0.02)

    def _message_loop(self, combo: HotkeyCombo, ready: threading.Event, outcome: dict) -> None:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        user32.RegisterHotKey.restype = wintypes.BOOL
        user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = ctypes.c_int
        user32.PeekMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT,
        ]
        user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short

        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)  # force creation of the thread's message queue
        self._thread_id = kernel32.GetCurrentThreadId()

        if not user32.RegisterHotKey(None, HOTKEY_ID, combo.modifiers | MOD_NOREPEAT, combo.vk):
            error = ctypes.get_last_error()
            if error == ERROR_HOTKEY_ALREADY_REGISTERED:
                outcome["message"] = (
                    f"{combo.display} is already used by another application. "
                    "Choose a different shortcut in Settings."
                )
            else:
                outcome["message"] = f"Could not register {combo.display} (Windows error {error})."
            ready.set()
            return

        outcome["ok"] = True
        ready.set()
        try:
            while True:
                result = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if result in (0, -1):  # WM_QUIT or error
                    break
                if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID:
                    if self._track_hold_and_release(user32, combo, msg):
                        break
        finally:
            user32.UnregisterHotKey(None, HOTKEY_ID)