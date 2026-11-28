import io
import os
import subprocess
import sys

import pytest
from PIL import Image

from core.screen_capture import (
    CaptureResult,
    MonitorInfo,
    ScreenCaptureError,
    ScreenCapturer,
    crop_region,
    pick_monitor_for_point,
)

MONITORS = [MonitorInfo(1, 0, 0, 1920, 1080), MonitorInfo(2, 1920, 0, 1280, 1024)]


def test_pick_monitor_for_point():
    assert pick_monitor_for_point(MONITORS, 100, 100).index == 1
    assert pick_monitor_for_point(MONITORS, 2000, 500).index == 2
    assert pick_monitor_for_point(MONITORS, -50, 10) is None


def _result(w=400, h=300):
    return CaptureResult(Image.new("RGB", (w, h), (10, 20, 30)), MONITORS[0])


def test_payload_png_and_downscale():
    payload = _result(4000, 2000).to_payload(max_side=1000)
    assert payload.mime_type == "image/png"
    assert max(payload.width, payload.height) == 1000
    assert payload.data.startswith(b"\x89PNG")
    decoded = Image.open(io.BytesIO(payload.data))
    assert decoded.size == (payload.width, payload.height)


def test_payload_not_upscaled_and_jpeg():
    payload = _result(400, 300).to_payload(max_side=2000, fmt="JPEG")
    assert (payload.width, payload.height) == (400, 300)
    assert payload.mime_type == "image/jpeg"


def test_crop_region_clamps_and_validates():
    cropped = crop_region(_result(), 350, 250, 200, 200)  # runs off the corner
    assert cropped.size == (50, 50) and cropped.is_region
    with pytest.raises(ScreenCaptureError):
        crop_region(_result(), 10, 10, 3, 3)


class _FakeShot:
    def __init__(self, w, h):
        self.size = (w, h)
        self.bgra = bytes([30, 20, 10, 255]) * (w * h)  # BGRA -> RGB(10,20,30)


class _FakeMss:
    monitors = [
        {"left": 0, "top": 0, "width": 3200, "height": 1080},
        {"left": 0, "top": 0, "width": 1920, "height": 1080},
        {"left": 1920, "top": 0, "width": 1280, "height": 1024},
    ]

    def __init__(self):
        self.grabbed = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def grab(self, monitor):
        self.grabbed = monitor
        return _FakeShot(monitor["width"] // 20, monitor["height"] // 20)


def test_capture_modes_with_fake_mss():
    fake = _FakeMss()
    cap = ScreenCapturer(mss_factory=lambda: fake, point_provider=lambda: (2500, 100))
    active = cap.capture("active_monitor")
    assert active.monitor.index == 2 and fake.grabbed["left"] == 1920
    assert active.image.getpixel((0, 0)) == (10, 20, 30)  # BGRA decoded correctly
    assert cap.capture("primary").monitor.index == 1
    assert cap.capture("all_monitors").monitor.index == 0
    assert [m.index for m in cap.list_monitors()] == [1, 2]


def test_capture_falls_back_to_primary_without_point():
    cap = ScreenCapturer(mss_factory=_FakeMss, point_provider=lambda: None)
    assert cap.capture().monitor.index == 1


def test_capture_error_is_wrapped():
    class Broken:
        def __enter__(self):
            raise OSError("display gone")

        def __exit__(self, *a):
            return False

    with pytest.raises(ScreenCaptureError):
        ScreenCapturer(mss_factory=Broken).capture()


@pytest.mark.live
def test_live_capture_with_real_mss():
    """Runs a real MSS capture in a subprocess if a display exists (e.g. Windows or Xvfb)."""
    if sys.platform != "win32" and not os.environ.get("DISPLAY"):
        pytest.skip("no display available")
    code = (
        "from core.screen_capture import ScreenCapturer;"
        "r=ScreenCapturer().capture();"
        "p=r.to_payload(800);"
        "print(r.size[0], r.size[1], len(p.data))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                         cwd=os.path.dirname(os.path.dirname(__file__)))
    assert out.returncode == 0, out.stderr
    w, h, size = map(int, out.stdout.split())
    assert w > 0 and h > 0 and size > 100
