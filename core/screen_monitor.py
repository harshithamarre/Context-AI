"""Continuous screen awareness and background screen-monitoring service.

Monitors the screen at a configurable interval (1-2s), performs local change
detection using image difference and foreground window detection, maintains a
rolling history of captures with timestamps, and skips excluded/sensitive windows.
"""

from __future__ import annotations

import fnmatch
import logging
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional, Sequence

import numpy as np
from PIL import Image

from core.ocr import extract_text_from_image
from core.screen_capture import (
    CaptureResult,
    ImagePayload,
    ScreenCaptureError,
    ScreenCapturer,
    TargetWindowInfo,
    get_foreground_window_title,
    get_target_window_info,
)

log = logging.getLogger(__name__)

DEFAULT_EXCLUDED_PATTERNS = [
    "*password*",
    "*keepass*",
    "*1password*",
    "*bitwarden*",
    "*incognito*",
    "*inprivate*",
    "*private browsing*",
]


@dataclass
class ScreenHistoryItem:
    """A point-in-time screen capture with change context."""

    result: CaptureResult
    payload: ImagePayload
    timestamp: datetime = field(default_factory=datetime.now)
    change_type: str = "initial"  # "initial", "scroll", "page_change", "window_switch", "zoom"
    window_title: str = ""
    app_name: str = ""
    is_pdf: bool = False
    doc_name: str = ""
    diff_score: float = 0.0
    ocr_text: str = ""

    def description(self) -> str:
        if self.is_pdf:
            doc = self.doc_name or "PDF"
            app = self.app_name or "Viewer"
            return f"{self.change_type} in {doc} ({app}) at {self.timestamp:%H:%M:%S}"
        where = self.window_title or self.app_name or "screen"
        return f"{self.change_type} in {where} at {self.timestamp:%H:%M:%S}"


def compute_image_difference(img1: Image.Image, img2: Image.Image, size: tuple[int, int] = (64, 64)) -> float:
    """Return normalized difference (0.0 to 1.0) between two PIL images.

    Resizes images to a small grayscale thumbnail for fast, efficient comparison
    without impacting CPU performance. Checks both global mean difference and
    localized block differences to catch fine scrolling, text changes, and code edits.
    """
    try:
        g1 = np.asarray(img1.convert("L").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
        g2 = np.asarray(img2.convert("L").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
        diff_map = np.abs(g1 - g2) / 255.0
        mean_diff = float(np.mean(diff_map))
        h, w = size
        q_h, q_w = h // 4, w // 4
        max_block_diff = 0.0
        for r in range(4):
            for c in range(4):
                block = diff_map[r * q_h : (r + 1) * q_h, c * q_w : (c + 1) * q_w]
                b_diff = float(np.mean(block))
                if b_diff > max_block_diff:
                    max_block_diff = b_diff
        return max(mean_diff, max_block_diff * 0.7)
    except Exception as exc:
        log.warning("Image difference comparison failed: %s", exc)
        return 1.0


def is_window_excluded(title: str, patterns: Sequence[str]) -> bool:
    """Check if a window title matches any pattern in the exclusion list."""
    if not title or not patterns:
        return False
    t_lower = title.strip().lower()
    for pat in patterns:
        p_clean = pat.strip().lower()
        if not p_clean:
            continue
        wildcard = f"*{p_clean.strip('*')}*"
        if fnmatch.fnmatchcase(t_lower, wildcard):
            return True
    return False


class ScreenMonitor:
    """Background service that periodically captures and monitors the screen."""

    def __init__(
        self,
        capturer: Optional[ScreenCapturer] = None,
        interval: float = 1.5,
        change_threshold: float = 0.015,
        max_history: int = 8,
        max_image_side: int = 2000,
        excluded_windows: Optional[Sequence[str]] = None,
        on_change: Optional[Callable[[ScreenHistoryItem], None]] = None,
        on_target_change: Optional[Callable[[TargetWindowInfo], None]] = None,
        title_provider: Optional[Callable[[], str]] = None,
        target_provider: Optional[Callable[[], TargetWindowInfo]] = None,
        enable_ocr: bool = False,
    ) -> None:
        self.capturer = capturer or ScreenCapturer()
        self.interval = max(0.5, float(interval))
        self.change_threshold = max(0.005, float(change_threshold))
        self.max_history = max(1, int(max_history))
        self.max_image_side = max_image_side
        self.excluded_windows = list(excluded_windows if excluded_windows is not None else DEFAULT_EXCLUDED_PATTERNS)
        self.on_change = on_change
        self.on_target_change = on_target_change
        self.title_provider = title_provider
        if target_provider is not None:
            self.target_provider = target_provider
        elif title_provider is not None:
            self.target_provider = lambda: TargetWindowInfo(title=title_provider())
        else:
            self.target_provider = get_target_window_info
        self.enable_ocr = enable_ocr

        self._enabled = False
        self._paused = False
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._history: deque[ScreenHistoryItem] = deque(maxlen=self.max_history)
        self._last_image: Optional[Image.Image] = None
        self._last_window_title: str = ""
        self._last_target_info: TargetWindowInfo = TargetWindowInfo()

    # ------------------------------------------------------------- state controls
    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def is_paused(self) -> bool:
        return self._paused

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def is_active(self) -> bool:
        return self._enabled and not self._paused and self._running

    def enable(self) -> None:
        """Enable continuous screen awareness (explicit user permission)."""
        with self._lock:
            self._enabled = True
        log.info("Continuous screen awareness enabled")

    def disable(self) -> None:
        """Disable continuous screen awareness."""
        with self._lock:
            self._enabled = False
        log.info("Continuous screen awareness disabled")

    def pause(self) -> None:
        """Temporarily pause monitoring without clearing history."""
        with self._lock:
            self._paused = True
        log.info("Screen monitoring paused")

    def resume(self) -> None:
        """Resume monitoring."""
        with self._lock:
            self._paused = False
        log.info("Screen monitoring resumed")

    def set_interval(self, interval: float) -> None:
        self.interval = max(0.5, float(interval))

    def set_excluded_windows(self, patterns: Sequence[str]) -> None:
        with self._lock:
            self.excluded_windows = list(patterns)

    # ----------------------------------------------------------- history access
    def get_latest_capture(self) -> Optional[ScreenHistoryItem]:
        with self._lock:
            return self._history[-1] if self._history else None

    def get_latest_document_capture(self) -> Optional[ScreenHistoryItem]:
        """Return the most recent PDF or document capture in history."""
        with self._lock:
            for item in reversed(self._history):
                if item.is_pdf or item.doc_name:
                    return item
            return self._history[-1] if self._history else None

    def get_document_history(self, doc_name: Optional[str] = None) -> list[ScreenHistoryItem]:
        """Return history entries for the specified document (or all PDF captures)."""
        with self._lock:
            if doc_name:
                clean_target = doc_name.lower().strip()
                return [i for i in self._history if i.doc_name and clean_target in i.doc_name.lower()]
            return [i for i in self._history if i.is_pdf or i.doc_name]

    def get_history(self) -> list[ScreenHistoryItem]:
        with self._lock:
            return list(self._history)

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()
            self._last_image = None
            self._last_window_title = ""
            self._last_target_info = TargetWindowInfo()

    # -------------------------------------------------------- thread management
    def start(self) -> None:
        """Start the background monitoring thread."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="ScreenMonitorThread", daemon=True)
            self._thread.start()
        log.info("Screen monitor background thread started (interval=%.1fs)", self.interval)

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background monitoring thread."""
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._stop_event.set()
            thread = self._thread
            self._thread = None

        if thread and thread.is_alive():
            thread.join(timeout=timeout)
        log.info("Screen monitor background thread stopped")

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            if self._enabled and not self._paused:
                try:
                    self.step()
                except Exception as exc:
                    log.debug("Screen monitor step encountered an error: %s", exc)
            self._stop_event.wait(self.interval)

    # ------------------------------------------------------------- single step
    def step(self) -> Optional[ScreenHistoryItem]:
        """Perform a single monitor check. Returns the new item if changed, else None."""
        if not self._enabled or self._paused:
            return None

        # 1. Inspect target application and document window
        try:
            target_info = self.target_provider()
            curr_title = target_info.title or ""
            if not curr_title and self.title_provider is not None:
                curr_title = self.title_provider() or ""
                if curr_title and not target_info.title:
                    target_info = TargetWindowInfo(title=curr_title)
        except Exception:
            target_info = TargetWindowInfo()
            curr_title = ""

        # Notify if active target application/document changed
        with self._lock:
            prev_target = self._last_target_info
            target_changed = (
                target_info.title != prev_target.title
                or target_info.app_name != prev_target.app_name
                or target_info.doc_name != prev_target.doc_name
            )

        if target_changed and self.on_target_change is not None:
            try:
                self.on_target_change(target_info)
            except Exception as exc:
                log.debug("Error in on_target_change callback: %s", exc)

        # 2. Check exclusion list (e.g. password managers, private tabs)
        with self._lock:
            excluded = is_window_excluded(curr_title, self.excluded_windows) or is_window_excluded(
                target_info.process_name, self.excluded_windows
            )
        if excluded:
            log.debug("Active window %r is in excluded list; skipping capture", curr_title)
            return None

        # 3. Capture active monitor screen
        try:
            capture_result = self.capturer.capture(mode="active_monitor")
        except ScreenCaptureError as exc:
            log.debug("Screen capture skipped: %s", exc)
            return None
        except Exception as exc:
            log.warning("Screen monitor capture error: %s", exc)
            return None

        # 4. Change detection
        with self._lock:
            prev_image = self._last_image
            prev_title = self._last_window_title

        if prev_image is None:
            is_change = True
            change_type = "initial"
            diff_score = 1.0
        else:
            diff_score = compute_image_difference(prev_image, capture_result.image)
            window_switched = (curr_title != prev_title) and bool(curr_title or prev_title)

            if target_info.is_pdf:
                doc_switched = bool(target_info.doc_name and prev_target.doc_name and target_info.doc_name != prev_target.doc_name)
                if doc_switched:
                    is_change = True
                    change_type = "doc_change"
                elif window_switched:
                    is_change = True
                    change_type = "window_switch"
                elif diff_score >= 0.25:
                    is_change = True
                    change_type = "page_change"
                elif diff_score >= self.change_threshold:
                    is_change = True
                    change_type = "scroll"
                else:
                    is_change = False
                    change_type = "none"
            elif window_switched:
                is_change = True
                change_type = "window_switch"
            elif diff_score >= self.change_threshold:
                is_change = True
                change_type = "scroll" if diff_score < 0.25 else "page_change"
            else:
                is_change = False
                change_type = "none"

        if not is_change:
            with self._lock:
                self._last_target_info = target_info
            return None

        # 5. Extract OCR text if OCR is enabled (e.g. fallback for PDF documents)
        ocr_text = ""
        if target_info.is_pdf and self.enable_ocr:
            try:
                ocr_text = extract_text_from_image(capture_result.image)
            except Exception as exc:
                log.debug("OCR extraction error: %s", exc)

        # 6. Build and save rolling history entry
        payload = capture_result.to_payload(max_side=self.max_image_side)
        item = ScreenHistoryItem(
            result=capture_result,
            payload=payload,
            timestamp=datetime.now(),
            change_type=change_type,
            window_title=curr_title,
            app_name=target_info.app_name,
            is_pdf=target_info.is_pdf,
            doc_name=target_info.doc_name,
            diff_score=diff_score,
            ocr_text=ocr_text,
        )

        with self._lock:
            self._history.append(item)
            self._last_image = capture_result.image
            self._last_window_title = curr_title
            self._last_target_info = target_info

        log.info(
            "Screen change detected: %s (diff=%.3f, window=%r, app=%r, pdf=%s, doc=%r, history=%d)",
            change_type,
            diff_score,
            curr_title,
            target_info.app_name,
            target_info.is_pdf,
            target_info.doc_name,
            len(self._history),
        )

        # 7. Notify callback
        if self.on_change is not None:
            try:
                self.on_change(item)
            except Exception as exc:
                log.exception("Error in screen monitor on_change callback: %s", exc)

        return item
