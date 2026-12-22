"""Player: playback and the Frame loop (SPEC §4, §4.1).

A precise timer ticks at 60 Hz. Each tick asks the ``PlaybackClock`` which step to show and the
views for a ``FrameRequest`` as they are on screen (zoom, size, Gain). The ``FramePipeline`` skips
a request equal to the Frame already shown and keeps at most one with the worker, so scrubbing,
zooming and Gain changes all go through the same tick.

The Player lives on the GUI thread. Frames finish on the worker thread, and a queued Qt signal
brings them back. A Frame that was requested before the last ``close_run`` belongs to an older
Precompute, possibly of another Scene, and is dropped.
"""

import time
from collections.abc import Callable
from concurrent.futures import Future

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from wave_dojo.app import Frame, FramePipeline, FrameRequest, PlaybackClock
from wave_dojo.gui.views import LinkedViews

TICK_INTERVAL_MS = 16  # [ms] the Frame timer, just above the 60 Hz target (TARGET_FRAME_RATE)


class Player(QObject):
    """Plays the current Precompute in the views. Without one, every control does nothing.

    Args:
        views: they say what to render, and show the Frames.
        submit: sends a FrameRequest to the worker and returns the Future of its Frame.
        wall_clock: returns wall-clock time [s]; replaceable for tests.
    """

    ticked = Signal(int, bool)  # the step [-] shown now, and whether it plays: at every tick
    failed = Signal(str)  # why a Frame could not be computed
    _frame_arrived = Signal(int, object)  # (run number, Future[Frame]), from the worker thread

    def __init__(
        self,
        views: LinkedViews,
        submit: Callable[[FrameRequest], Future],
        parent: QObject | None = None,
        wall_clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        super().__init__(parent)
        self._views = views
        self._submit = submit
        self._wall_clock = wall_clock
        self._run_number = 0  # [-] counts the Precomputes shown
        self._resume_after_scrub = False
        self.clock: PlaybackClock | None = None  # None: there is no Precompute to show
        self.pipeline = FramePipeline(self._send)
        self.last_frame: Frame | None = None
        self.frames_shown = 0  # [-] for measurements
        self._frame_arrived.connect(self._on_frame, Qt.ConnectionType.QueuedConnection)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(TICK_INTERVAL_MS)
        self._timer.timeout.connect(self.tick)

    # ============================================
    # The Precompute being shown
    # ============================================

    def open_run(self, steps_per_period: float, last_step: int, speed: float) -> None:
        """Show a finished Precompute, paused at step 0.

        Args:
            steps_per_period: T / Δt [-].
            last_step: the last step computed [-].
            speed: [Periods/s].
        """
        self.close_run()
        self.clock = PlaybackClock(steps_per_period, last_step, speed, self._wall_clock)
        self._timer.start()

    def close_run(self) -> None:
        """Forget the Precompute and stop asking for Frames. The views keep their last Frame."""
        self._timer.stop()
        self._run_number += 1
        self._resume_after_scrub = False
        self.clock = None
        self.last_frame = None
        self.pipeline.reset()

    # ============================================
    # The Frame loop
    # ============================================

    def tick(self) -> None:
        """Show the step the clock says, with the views as they are now."""
        if self.clock is None:
            return
        step_number = self.clock.step_number
        self.ticked.emit(step_number, self.clock.playing)
        request = self._views.frame_request(step_number)
        if request is not None:
            self.pipeline.request(request)

    def _send(self, request: FrameRequest) -> None:
        run_number = self._run_number
        future = self._submit(request)
        future.add_done_callback(lambda future: self._frame_arrived.emit(run_number, future))

    def _on_frame(self, run_number: int, future: Future) -> None:
        self.pipeline.completed()
        if run_number != self._run_number:
            self.pipeline.reset()  # its request says nothing about the current Precompute
            return
        error = future.exception()
        if error is not None:
            self.failed.emit(str(error))
            return
        frame: Frame = future.result()
        self._views.show_frame(frame)
        self.last_frame = frame
        self.frames_shown += 1

    # ============================================
    # Controls
    # ============================================

    @property
    def playing(self) -> bool:
        return self.clock is not None and self.clock.playing

    def play(self) -> None:
        """Play from the current step, or from the beginning if it is the last one."""
        if self.clock is not None:
            self.clock.play()
            self.tick()

    def pause(self) -> None:
        if self.clock is not None:
            self.clock.pause()
            self.tick()

    def toggle_play(self) -> None:
        if self.playing:
            self.pause()
        else:
            self.play()

    def restart(self) -> None:
        """Back to step 0, keeping play or pause."""
        self.seek(0)

    def seek(self, step_number: int) -> None:
        """Jump to a step [-], keeping play or pause."""
        if self.clock is not None:
            self.clock.seek(step_number)
            self.tick()

    def set_speed(self, speed: float) -> None:
        """Change the playback speed [Periods/s] from the current moment on."""
        if self.clock is not None and speed != self.clock.speed:
            self.clock.speed = speed

    def begin_scrub(self) -> None:
        """Hold still while the time slider is pressed."""
        if self.clock is not None:
            self._resume_after_scrub = self.clock.playing
            self.pause()

    def end_scrub(self) -> None:
        """Play on from the chosen moment if it was playing before. At the last step there is
        nothing left to play, and starting over would leave the chosen moment."""
        resume, self._resume_after_scrub = self._resume_after_scrub, False
        if resume and self.clock is not None and self.clock.step_number < self.clock.last_step:
            self.play()
