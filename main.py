"""ContextAI entry point.

    python main.py             start the tray assistant
    python main.py --doctor    check installation / configuration (no GUI)
    python main.py --check-api also send one tiny request to Gemini (with --doctor)
    python main.py --show      open the window immediately
    python main.py --debug     verbose logging
"""

from __future__ import annotations

import argparse
import logging
import sys


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="contextai", description="ContextAI - context-aware voice assistant")
    parser.add_argument("--doctor", action="store_true", help="check the installation and exit")
    parser.add_argument("--check-api", action="store_true", help="with --doctor: make one tiny Gemini request")
    parser.add_argument("--show", action="store_true", help="show the window on startup")
    parser.add_argument("--debug", action="store_true", help="verbose logging")
    parser.add_argument("--quit-after-ms", type=int, default=0, help=argparse.SUPPRESS)  # used by smoke tests
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    from app.logging_setup import setup_logging

    setup_logging(debug=args.debug)
    log = logging.getLogger("contextai")

    if args.doctor:
        from app.diagnostics import run_diagnostics

        return 1 if run_diagnostics(check_api=args.check_api) else 0

    try:
        from PySide6.QtCore import QLockFile, QTimer
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ImportError:
        print("PySide6 is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
        return 2

    from app import paths
    from app.application import ContextAIApp
    from app.settings import EnvConfig, Settings
    from ui.icons import make_icon
    from ui.styles import APP_STYLESHEET

    if sys.platform == "win32":  # lets Windows group the tray/taskbar icon under our name
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ContextAI.Assistant")
        except Exception:
            pass

    qt_app = QApplication(sys.argv[:1])
    qt_app.setApplicationName("ContextAI")
    qt_app.setQuitOnLastWindowClosed(False)  # lives in the tray
    qt_app.setStyleSheet(APP_STYLESHEET)
    qt_app.setWindowIcon(make_icon())

    lock = QLockFile(str(paths.data_dir() / "contextai.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(100):
        QMessageBox.information(None, "ContextAI", "ContextAI is already running. Look for its icon in the system tray.")
        return 0

    env = EnvConfig.load()
    settings = Settings.load()
    log.info("Starting ContextAI (model=%s, hotkey=%s)", settings.effective_model(env), settings.hotkey)

    def excepthook(exc_type, exc, tb):
        log.critical("Unhandled exception", exc_info=(exc_type, exc, tb))

    sys.excepthook = excepthook

    controller = ContextAIApp(env, settings)
    controller.start()
    if args.show:
        controller.window.present()
    if args.quit_after_ms > 0:
        QTimer.singleShot(args.quit_after_ms, controller.quit)

    code = qt_app.exec()
    lock.unlock()
    return code


if __name__ == "__main__":
    sys.exit(main())
