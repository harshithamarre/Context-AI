"""Background job helper so the GUI thread never blocks.

``FunctionWorker`` runs a callable on Qt's thread pool and reports back with
signals (delivered on the GUI thread). Workers are kept alive by the controller
until they report back, which avoids Qt/Python lifetime pitfalls with
auto-deleted ``QRunnable`` objects.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from PySide6.QtCore import QObject, QRunnable, Signal

log = logging.getLogger(__name__)


class WorkerSignals(QObject):
    finished = Signal(int, object)  # job_id, result
    failed = Signal(int, object)    # job_id, exception
    progress = Signal(int, object)  # job_id, payload


class FunctionWorker(QRunnable):
    """Runs ``fn(progress)`` where ``progress(payload)`` emits a progress signal."""

    def __init__(self, job_id: int, fn: Callable[[Callable[[Any], None]], Any]) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.job_id = job_id
        self.fn = fn
        self.signals = WorkerSignals()

    def run(self) -> None:  # executes on a pool thread
        try:
            result = self.fn(lambda payload: self.signals.progress.emit(self.job_id, payload))
        except BaseException as exc:  # noqa: BLE001 - reported to the GUI thread
            log.debug("Worker %s failed: %r", self.job_id, exc, exc_info=True)
            self.signals.failed.emit(self.job_id, exc)
        else:
            self.signals.finished.emit(self.job_id, result)
