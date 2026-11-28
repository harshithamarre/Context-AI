import time
from datetime import datetime
from PIL import Image
import numpy as np
import pytest

from core.screen_capture import CaptureResult, ImagePayload, MonitorInfo, TargetWindowInfo, parse_pdf_info
from core.ocr import extract_text_from_image
from core.screen_monitor import (
    ScreenHistoryItem,
    ScreenMonitor,
    compute_image_difference,
    is_window_excluded,
)


def _make_image(color=(255, 255, 255), size=(200, 200)) -> Image.Image:
    return Image.new("RGB", size, color)


class FakeCapturer:
    def __init__(self, images=None):
        self.images = list(images or [_make_image()])
        self.calls = []
        self.mon = MonitorInfo(1, 0, 0, 1920, 1080)

    def capture(self, mode="active_monitor"):
        self.calls.append(mode)
        img = self.images.pop(0) if len(self.images) > 1 else self.images[0]
        return CaptureResult(image=img, monitor=self.mon)


def test_compute_image_difference():
    img1 = _make_image(color=(0, 0, 0))
    img2 = _make_image(color=(0, 0, 0))
    img3 = _make_image(color=(255, 255, 255))

    # Identical images have 0.0 difference
    assert compute_image_difference(img1, img2) == 0.0
    # Black vs White has ~1.0 difference
    diff = compute_image_difference(img1, img3)
    assert 0.99 <= diff <= 1.0


def test_is_window_excluded():
    patterns = ["*password*", "*keepass*", "*incognito*"]
    assert is_window_excluded("KeePass - Database.kdbx", patterns) is True
    assert is_window_excluded("Enter Master Password", patterns) is True
    assert is_window_excluded("Google Chrome (Incognito)", patterns) is True
    assert is_window_excluded("Document.pdf - Adobe Acrobat Reader", patterns) is False
    assert is_window_excluded("main.py - Visual Studio Code", patterns) is False
    assert is_window_excluded("", patterns) is False


def test_screen_monitor_disabled_by_default():
    capturer = FakeCapturer()
    monitor = ScreenMonitor(capturer=capturer, interval=0.1)

    assert not monitor.is_enabled
    assert not monitor.is_active
    assert monitor.step() is None
    assert len(capturer.calls) == 0


def test_screen_monitor_detects_changes_and_history():
    img_white = _make_image(color=(255, 255, 255))
    img_gray = _make_image(color=(128, 128, 128))
    img_black = _make_image(color=(0, 0, 0))

    capturer = FakeCapturer([img_white, img_white, img_gray, img_black])
    changes = []
    titles = ["Adobe Reader", "Adobe Reader", "Adobe Reader", "VS Code"]

    def title_prov():
        return titles.pop(0) if titles else "VS Code"

    monitor = ScreenMonitor(
        capturer=capturer,
        interval=0.1,
        change_threshold=0.03,
        max_history=3,
        on_change=lambda item: changes.append(item),
        title_provider=title_prov,
    )
    monitor.enable()
    assert monitor.is_enabled

    # Step 1: Initial capture
    item1 = monitor.step()
    assert item1 is not None
    assert item1.change_type == "initial"
    assert len(monitor.get_history()) == 1

    # Step 2: Same image, same title -> no change
    item2 = monitor.step()
    assert item2 is None
    assert len(monitor.get_history()) == 1

    # Step 3: Gray image -> change (scroll or page_change)
    item3 = monitor.step()
    assert item3 is not None
    assert item3.change_type in ("scroll", "page_change")
    assert len(monitor.get_history()) == 2

    # Step 4: Switched to VS Code -> window_switch
    item4 = monitor.step()
    assert item4 is not None
    assert item4.change_type == "window_switch"
    assert len(monitor.get_history()) == 3

    # Rolling history keeps latest
    latest = monitor.get_latest_capture()
    assert latest is item4
    assert len(changes) == 3


def test_screen_monitor_skips_excluded_windows():
    capturer = FakeCapturer()
    titles = ["KeePass - Passwords"]

    monitor = ScreenMonitor(
        capturer=capturer,
        interval=0.1,
        excluded_windows=["*keepass*"],
        title_provider=lambda: titles[0],
    )
    monitor.enable()

    # Should not capture when foreground is an excluded window
    result = monitor.step()
    assert result is None
    assert len(capturer.calls) == 0
    assert len(monitor.get_history()) == 0


def test_screen_monitor_pause_and_resume():
    capturer = FakeCapturer()
    monitor = ScreenMonitor(capturer=capturer, interval=0.1)
    monitor.enable()
    assert monitor.is_enabled and not monitor.is_paused

    monitor.pause()
    assert monitor.is_paused
    assert monitor.step() is None
    assert len(capturer.calls) == 0

    monitor.resume()
    assert not monitor.is_paused
    res = monitor.step()
    assert res is not None
    assert len(capturer.calls) == 1


def test_parse_pdf_info():
    # Chrome
    is_pdf, name = parse_pdf_info("Research_Paper.pdf - Google Chrome", "chrome.exe")
    assert is_pdf is True and name == "Research_Paper.pdf"

    # Edge
    is_pdf, name = parse_pdf_info("Lecture_Notes.pdf - Microsoft Edge", "msedge.exe")
    assert is_pdf is True and name == "Lecture_Notes.pdf"

    # Adobe Acrobat Reader
    is_pdf, name = parse_pdf_info("Deep_Learning.pdf - Adobe Acrobat Reader (64-bit)", "AcroRd32.exe")
    assert is_pdf is True and name == "Deep_Learning.pdf"

    # Non-PDF window
    is_pdf, name = parse_pdf_info("Settings - Visual Studio Code", "code.exe")
    assert is_pdf is False and name == ""


def test_pdf_document_tracking_and_history():
    img_page1 = _make_image(color=(255, 255, 255))
    img_page1_scroll = _make_image(color=(240, 240, 240))
    img_page2 = _make_image(color=(50, 50, 50))
    img_doc2 = _make_image(color=(0, 0, 0))

    capturer = FakeCapturer([img_page1, img_page1_scroll, img_page2, img_doc2])

    targets = [
        TargetWindowInfo(hwnd=101, title="Textbook.pdf - Google Chrome", app_name="Google Chrome", process_name="chrome.exe", is_pdf=True, doc_name="Textbook.pdf"),
        TargetWindowInfo(hwnd=101, title="Textbook.pdf - Google Chrome", app_name="Google Chrome", process_name="chrome.exe", is_pdf=True, doc_name="Textbook.pdf"),
        TargetWindowInfo(hwnd=101, title="Textbook.pdf - Google Chrome", app_name="Google Chrome", process_name="chrome.exe", is_pdf=True, doc_name="Textbook.pdf"),
        TargetWindowInfo(hwnd=102, title="Paper2.pdf - Microsoft Edge", app_name="Microsoft Edge", process_name="msedge.exe", is_pdf=True, doc_name="Paper2.pdf"),
    ]

    target_notifications = []
    monitor = ScreenMonitor(
        capturer=capturer,
        interval=0.1,
        change_threshold=0.03,
        max_history=5,
        target_provider=lambda: targets.pop(0) if targets else TargetWindowInfo(),
        on_target_change=lambda t: target_notifications.append(t),
    )
    monitor.enable()

    # Step 1: Initial page 1
    item1 = monitor.step()
    assert item1 is not None and item1.is_pdf is True
    assert item1.doc_name == "Textbook.pdf"
    assert item1.change_type == "initial"

    # Step 2: Scroll within page 1 (small/moderate diff)
    item2 = monitor.step()
    assert item2 is not None and item2.change_type == "scroll"

    # Step 3: Page navigation to page 2 (large diff)
    item3 = monitor.step()
    assert item3 is not None and item3.change_type == "page_change"

    # Step 4: Switched to document 2 in Edge
    item4 = monitor.step()
    assert item4 is not None and item4.change_type == "doc_change"
    assert item4.doc_name == "Paper2.pdf"

    # Document history lookup
    doc1_hist = monitor.get_document_history("Textbook.pdf")
    assert len(doc1_hist) == 3
    assert doc1_hist[-1] is item3

    latest_doc = monitor.get_latest_document_capture()
    assert latest_doc is item4
    assert len(target_notifications) >= 2


def test_ocr_fallback():
    assert extract_text_from_image(None) == ""
    img = _make_image(color=(255, 255, 255))
    # Should run or fallback gracefully without throwing
    text = extract_text_from_image(img)
    assert isinstance(text, str)