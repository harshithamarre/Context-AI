"""Shared test setup: headless Qt, isolated user-data folder, helpers."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Must be set before PySide6 is imported anywhere.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the developer's real %APPDATA%/ContextAI folder."""
    monkeypatch.setenv("CONTEXTAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    return tmp_path / "home"


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    return app


def wait_until(predicate, timeout: float = 8.0, interval: float = 0.01) -> bool:
    """Spin the Qt event loop until ``predicate()`` is true or the timeout expires."""
    from PySide6.QtWidgets import QApplication

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if predicate():
            return True
        time.sleep(interval)
    QApplication.processEvents()
    return predicate()
