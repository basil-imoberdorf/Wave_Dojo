"""QtEventLoop: lets the app services, which know nothing of Qt, run functions on the GUI thread
(``PrecomputeController``).

The worker's futures and progress calls arrive on the worker thread. A queued Qt signal carries
them over: the function runs later in the GUI's event loop, even when it was handed over there.
"""

from collections.abc import Callable

from PySide6.QtCore import QObject, Qt, QTimer, Signal


class QtEventLoop(QObject):
    """Runs functions on the thread it was created on, the GUI's."""

    _handed_over = Signal(object)  # Callable[[], None]

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._handed_over.connect(self._run, Qt.ConnectionType.QueuedConnection)

    def _run(self, function: Callable[[], None]) -> None:
        function()

    def call_soon(self, function: Callable[[], None]) -> None:
        """Run a function later. Callable from any thread."""
        self._handed_over.emit(function)

    def call_later(self, delay: float, function: Callable[[], None]) -> None:
        """Run a function after a delay [s]. Only from the GUI thread."""
        timer = QTimer(self)
        # Qt's default kind may be some 10 ms late on Windows, a good part of the delay of an edit
        timer.setTimerType(Qt.TimerType.PreciseTimer)
        timer.setSingleShot(True)
        timer.timeout.connect(function)
        timer.timeout.connect(timer.deleteLater)
        timer.start(round(delay * 1000))
