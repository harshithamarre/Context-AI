"""Screen capture built on MSS.

Design notes
------------
* Capture happens **only** when ``ScreenCapturer.capture`` is called (i.e. after
  the user activates the assistant). There is no background polling.
* ``mss`` handles are not safe to share between threads, so a fresh ``mss.mss()``
  is created inside every call. That makes ``capture`` safe to run in a worker.
* The "active monitor" is the monitor containing the centre of the foreground
  window (Windows) or, as a fallback, the mouse cursor, or the primary monitor.
* Hiding ContextAI's own window from screenshots is handled by the UI layer
  (capture exclusion flag + capture-before-show); this module only grabs pixels.
"""

from __future__ import annotations

import io
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional, Sequence

from PIL import Image

log = logging.getLogger(__name__)


class ScreenCaptureError(RuntimeError):
    """Raised when the screen cannot be captured (message is user-presentable)."""


@dataclass(frozen=True)
class MonitorInfo:
    """A monitor in *physical pixel* coordinates of the virtual desktop."""

    index: int  # 1-based as in mss (0 = all monitors combined)
    left: int
    top: int
    width: int
    height: int

    def contains(self, x: int, y: int) -> bool:
        return self.left <= x < self.left + self.width and self.top <= y < self.top + self.height

    @property
    def label(self) -> str:
        if self.index == 0:
            return "All monitors"
        return f"Monitor {self.index} ({self.width}x{self.height})"


@dataclass
class ImagePayload:
    """Encoded image bytes ready to send to a vision model."""

    data: bytes
    mime_type: str
    width: int
    height: int


@dataclass
class CaptureResult:
    image: Image.Image
    monitor: Optional[MonitorInfo]
    captured_at: datetime = field(default_factory=datetime.now)
    is_region: bool = False

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size

    def to_payload(self, max_side: int = 2000, fmt: str = "PNG") -> ImagePayload:
        """Downscale (keeping aspect ratio) and encode the image."""
        image = self.image.convert("RGB")
        longest = max(image.size)
        if max_side > 0 and longest > max_side:
            scale = max_side / longest
            new_size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        fmt = fmt.upper()
        if fmt == "JPEG":
            image.save(buffer, format="JPEG", quality=90)
            mime = "image/jpeg"
        else:
            image.save(buffer, format="PNG", optimize=False)
            mime = "image/png"
        return ImagePayload(buffer.getvalue(), mime, image.width, image.height)

    def thumbnail(self, size: tuple[int, int] = (240, 135)) -> Image.Image:
        thumb = self.image.convert("RGB").copy()
        thumb.thumbnail(size, Image.Resampling.LANCZOS)
        return thumb

    def description(self) -> str:
        where = "selected region" if self.is_region else (self.monitor.label if self.monitor else "screen")
        return f"{where} at {self.captured_at:%H:%M:%S}"


# ----------------------------------------------------------------------------
# Pure helpers (unit-tested without a display)
# ----------------------------------------------------------------------------
def pick_monitor_for_point(monitors: Sequence[MonitorInfo], x: int, y: int) -> Optional[MonitorInfo]:
    """Return the monitor containing the point, or ``None``."""
    for monitor in monitors:
        if monitor.contains(x, y):
            return monitor
    return None


def crop_region(result: CaptureResult, x: int, y: int, width: int, height: int) -> CaptureResult:
    """Crop ``result`` to the rectangle (image pixel coordinates), clamped to bounds."""
    img_w, img_h = result.image.size
    left = max(0, min(int(x), img_w))
    top = max(0, min(int(y), img_h))
    right = max(0, min(int(x + width), img_w))
    bottom = max(0, min(int(y + height), img_h))
    if right - left < 8 or bottom - top < 8:
        raise ScreenCaptureError("The selected region is too small. Drag a larger area.")
    cropped = result.image.crop((left, top, right, bottom))
    return CaptureResult(cropped, result.monitor, result.captured_at, is_region=True)


# ----------------------------------------------------------------------------
# Windows helpers (ctypes). All return ``None`` off-Windows or on any failure.
# ----------------------------------------------------------------------------
def _foreground_window_center() -> Optional[tuple[int, int]]:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        import os
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return None
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == os.getpid():
            return None  # our own window is in front - use the cursor instead
        rect = wintypes.RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return None
        return (rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2
    except Exception:  # pragma: no cover - defensive
        log.debug("Foreground window lookup failed", exc_info=True)
        return None


def _cursor_position() -> Optional[tuple[int, int]]:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        point = wintypes.POINT()
        if ctypes.windll.user32.GetCursorPos(ctypes.byref(point)):
            return point.x, point.y
    except Exception:  # pragma: no cover - defensive
        log.debug("Cursor lookup failed", exc_info=True)
    return None


def default_point_provider() -> Optional[tuple[int, int]]:
    """Point used to decide the 'active' monitor: target window center, foreground window, else cursor."""
    try:
        target = get_target_window_info()
        if target.rect is not None:
            l, t, r, b = target.rect
            cx, cy = (l + r) // 2, (t + b) // 2
            if cx > 0 or cy > 0:
                return cx, cy
    except Exception:
        pass
    return _foreground_window_center() or _cursor_position()


@dataclass(frozen=True)
class TargetWindowInfo:
    """Information about the active desktop application window being observed."""

    hwnd: int = 0
    title: str = ""
    app_name: str = ""
    process_name: str = ""
    is_pdf: bool = False
    doc_name: str = ""
    rect: Optional[tuple[int, int, int, int]] = None

    @property
    def display_label(self) -> str:
        if not self.title and not self.app_name:
            return "No active application"
        if self.is_pdf:
            doc = self.doc_name or "PDF Document"
            app = self.app_name or "PDF Viewer"
            return f"📄 {doc} ({app})"
        if self.app_name and self.title:
            return f"{self.app_name} - {self.title}"
        return self.app_name or self.title


KNOWN_APPS = {
    "chrome.exe": "Google Chrome",
    "msedge.exe": "Microsoft Edge",
    "acrord32.exe": "Adobe Acrobat Reader",
    "acrobat.exe": "Adobe Acrobat",
    "foxitpdfreader.exe": "Foxit PDF Reader",
    "sumatrapdf.exe": "SumatraPDF",
    "code.exe": "Visual Studio Code",
    "notepad.exe": "Notepad",
    "explorer.exe": "File Explorer",
}


def parse_pdf_info(title: str, process_name: str) -> tuple[bool, str]:
    """Check if window is viewing a PDF and extract the document name."""
    t_lower = title.lower()
    proc_lower = process_name.lower()
    is_pdf_proc = proc_lower in ("acrord32.exe", "acrobat.exe", "foxitpdfreader.exe", "sumatrapdf.exe")
    is_pdf_title = ".pdf" in t_lower

    if not (is_pdf_proc or is_pdf_title):
        return False, ""

    doc_name = ""
    if ".pdf" in t_lower:
        idx = t_lower.find(".pdf")
        sub = title[: idx + 4]
        for sep in (" - ", " — ", " | ", "/ ", "\\ "):
            if sep in sub:
                sub = sub.rsplit(sep, 1)[-1]
        doc_name = sub.strip()
    elif is_pdf_proc:
        for sep in (" - ", " — ", " | "):
            if sep in title:
                doc_name = title.split(sep)[0].strip()
                break
        if not doc_name:
            doc_name = title.strip()

    return True, doc_name


def get_target_window_info() -> TargetWindowInfo:
    """Return info about the active application window, skipping ContextAI itself."""
    if sys.platform != "win32":
        return TargetWindowInfo()
    try:
        import ctypes
        import os
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        my_pid = os.getpid()

        hwnd = user32.GetForegroundWindow()
        GW_HWNDNEXT = 2
        title = ""
        target_hwnd = 0

        # Traverse Z-order starting from foreground window to find top non-ContextAI window
        curr = hwnd
        while curr:
            if user32.IsWindowVisible(curr) and not user32.IsIconic(curr):
                pid = wintypes.DWORD()
                user32.GetWindowThreadProcessId(curr, ctypes.byref(pid))
                if pid.value != my_pid and pid.value != 0:
                    length = user32.GetWindowTextLengthW(curr)
                    if length > 0:
                        buff = ctypes.create_unicode_buffer(length + 1)
                        user32.GetWindowTextW(curr, buff, length + 1)
                        val = buff.value.strip()
                        if val and val not in ("Default IME", "MSCTFIME UI", "Windows Shell Experience Host"):
                            title = val
                            target_hwnd = curr
                            break
            curr = user32.GetWindow(curr, GW_HWNDNEXT)

        if not target_hwnd:
            return TargetWindowInfo()

        rect = wintypes.RECT()
        win_rect = None
        if user32.GetWindowRect(target_hwnd, ctypes.byref(rect)):
            win_rect = (rect.left, rect.top, rect.right, rect.bottom)

        process_name = ""
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(target_hwnd, ctypes.byref(pid))
        if pid.value:
            h_proc = kernel32.OpenProcess(0x1000, False, pid.value)
            if h_proc:
                try:
                    img_buff = ctypes.create_unicode_buffer(1024)
                    size = wintypes.DWORD(1024)
                    if kernel32.QueryFullProcessImageNameW(h_proc, 0, img_buff, ctypes.byref(size)):
                        process_name = os.path.basename(img_buff.value)
                finally:
                    kernel32.CloseHandle(h_proc)

        proc_lower = process_name.lower()
        app_name = KNOWN_APPS.get(proc_lower, "")
        if not app_name and process_name:
            app_name = os.path.splitext(process_name)[0].capitalize()

        is_pdf, doc_name = parse_pdf_info(title, process_name)

        return TargetWindowInfo(
            hwnd=target_hwnd,
            title=title,
            app_name=app_name,
            process_name=process_name,
            is_pdf=is_pdf,
            doc_name=doc_name,
            rect=win_rect,
        )
    except Exception:
        log.debug("Target window lookup failed", exc_info=True)
        return TargetWindowInfo()


def get_foreground_window_title() -> str:
    """Return the title of the active non-ContextAI window."""
    info = get_target_window_info()
    return info.title


class ScreenCapturer:
    """Grabs screenshots with MSS.

    ``mss_factory`` and ``point_provider`` are injectable for testing.
    """

    MODES = ("active_monitor", "all_monitors", "primary")

    def __init__(
        self,
        mss_factory: Optional[Callable[[], object]] = None,
        point_provider: Optional[Callable[[], Optional[tuple[int, int]]]] = None,
    ) -> None:
        self._mss_factory = mss_factory
        self._point_provider = point_provider or default_point_provider

    def _open(self):
        if self._mss_factory is not None:
            return self._mss_factory()
        try:
            import mss
        except ImportError as exc:
            raise ScreenCaptureError(
                "The 'mss' package is not installed. Run: pip install mss"
            ) from exc
        # mss >= 10 renamed the factory to ``mss.MSS``; older releases only have ``mss.mss``.
        return getattr(mss, "MSS", None)() if hasattr(mss, "MSS") else mss.mss()

    @staticmethod
    def _to_infos(raw_monitors: Sequence[dict]) -> list[MonitorInfo]:
        return [
            MonitorInfo(i, m["left"], m["top"], m["width"], m["height"])
            for i, m in enumerate(raw_monitors)
        ]

    def list_monitors(self) -> list[MonitorInfo]:
        """Physical monitors (excludes the combined 'all monitors' entry)."""
        try:
            with self._open() as sct:
                return self._to_infos(sct.monitors)[1:]
        except ScreenCaptureError:
            raise
        except Exception as exc:
            raise ScreenCaptureError(f"Could not enumerate monitors: {exc}") from exc

    def capture(self, mode: str = "active_monitor") -> CaptureResult:
        """Capture according to ``mode``: active_monitor | all_monitors | primary."""
        try:
            with self._open() as sct:
                infos = self._to_infos(sct.monitors)
                physical = infos[1:]
                if mode == "all_monitors" or not physical:
                    target = infos[0]
                elif mode == "primary":
                    target = physical[0]
                else:
                    point = self._point_provider()
                    target = (pick_monitor_for_point(physical, *point) if point else None) or physical[0]
                shot = sct.grab(
                    {"left": target.left, "top": target.top, "width": target.width, "height": target.height}
                )
                image = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        except ScreenCaptureError:
            raise
        except Exception as exc:
            log.exception("Screen capture failed")
            raise ScreenCaptureError(
                f"Screen capture failed: {exc}. Make sure a display is available and "
                "the screen is not locked."
            ) from exc
        log.info("Captured %s (%dx%d)", target.label, image.width, image.height)
        return CaptureResult(image=image, monitor=target)
