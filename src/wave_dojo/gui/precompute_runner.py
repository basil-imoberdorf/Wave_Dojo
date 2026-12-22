"""PrecomputeRunner: starts Precomputes on the worker and brings the results to the GUI thread.

The worker's futures and progress calls arrive on the worker thread. Qt signals carry them over,
always queued: the handler runs later in the GUI's event loop, even when the future was already
done.

**Results of an old Precompute are dropped.** One that was cancelled because another Project was
opened still reports its result, possibly after the next one has started. Every start therefore
gets a number, and only the reports with the current number get through.
"""

from concurrent.futures import Future

from PySide6.QtCore import QObject, Qt, Signal

from wave_dojo.app import SimulationWorker
from wave_dojo.model import Project


class PrecomputeRunner(QObject):
    """One Precompute at a time, the newest. See the module docstring."""

    estimated = Signal(object)  # PrecomputeEstimate, just before the Precompute starts
    progressed = Signal(int, int)  # (steps done, total steps) [-]
    finished = Signal(object)  # PrecomputeResult
    failed = Signal(str)  # the reason

    # from the worker thread: the number of the start, then what arrived
    _estimate_arrived = Signal(int, object)  # Future[PrecomputeEstimate]
    _progress_arrived = Signal(int, int, int)
    _result_arrived = Signal(int, object)  # Future[PrecomputeResult]

    def __init__(self, worker: SimulationWorker | None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._worker = worker
        self._number = 0  # [-] of the current start
        queued = Qt.ConnectionType.QueuedConnection
        self._estimate_arrived.connect(self._on_estimate, queued)
        self._progress_arrived.connect(self._on_progress, queued)
        self._result_arrived.connect(self._on_result, queued)

    def start(self, project: Project) -> None:
        """Precompute a Project, after its estimate. Cancels the Precompute that is running."""
        self.abandon()
        number = self._number
        estimate = self._worker.estimate(project)
        estimate.add_done_callback(lambda future: self._estimate_arrived.emit(number, future))
        job = self._worker.start_precompute(
            project, progress=lambda done, total: self._progress_arrived.emit(number, done, total)
        )
        job.future.add_done_callback(lambda future: self._result_arrived.emit(number, future))

    def abandon(self) -> None:
        """Cancel the running Precompute, if any, and ignore whatever it still reports."""
        self._number += 1
        if self._worker is not None:
            self._worker.cancel_precompute()

    def _on_estimate(self, number: int, future: Future) -> None:
        # if the estimate failed, the Precompute fails too and says why
        if number == self._number and future.exception() is None:
            self.estimated.emit(future.result())

    def _on_progress(self, number: int, steps_done: int, total_steps: int) -> None:
        if number == self._number:
            self.progressed.emit(steps_done, total_steps)

    def _on_result(self, number: int, future: Future) -> None:
        if number != self._number:
            return
        error = future.exception()
        if error is None:
            self.finished.emit(future.result())
        else:
            self.failed.emit(str(error))
