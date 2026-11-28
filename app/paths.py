"""Filesystem locations used by ContextAI.

Nothing here is hard-coded to a drive or user name. Locations work both when
running from source and when frozen by PyInstaller.

Set the ``CONTEXTAI_HOME`` environment variable to relocate all user data
(settings, logs, optional captures). The test-suite uses this.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "ContextAI"


def is_frozen() -> bool:
    """True when running from a PyInstaller bundle."""
    return bool(getattr(sys, "frozen", False))


def project_root() -> Path:
    """Folder that contains ``assets/`` (the source tree or the PyInstaller bundle)."""
    if is_frozen():
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


def executable_dir() -> Path:
    """Folder of the running script/executable (where a user would put ``.env``)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return project_root()


def assets_dir() -> Path:
    return project_root() / "assets"


def data_dir() -> Path:
    """Per-user writable folder (``%APPDATA%\\ContextAI`` on Windows)."""
    override = os.environ.get("CONTEXTAI_HOME")
    if override:
        base = Path(override)
    else:
        root = os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME")
        base = Path(root) / APP_NAME if root else Path.home() / ".config" / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base


def logs_dir() -> Path:
    path = data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def captures_dir() -> Path:
    """Only created/used when the user enables 'save captures' in Settings."""
    path = data_dir() / "captures"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_file() -> Path:
    return data_dir() / "settings.json"


def env_file_candidates() -> list[Path]:
    """Places searched (in order) for a ``.env`` file. First value found wins."""
    candidates = [
        Path.cwd() / ".env",
        executable_dir() / ".env",
        project_root() / ".env",
        data_dir() / ".env",
    ]
    unique: list[Path] = []
    for item in candidates:
        if item not in unique:
            unique.append(item)
    return unique
