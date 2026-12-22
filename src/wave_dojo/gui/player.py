"""Player: playback and the Frame loop (SPEC §4, §4.1).

A precise timer ticks at 60 Hz. Each tick asks the ``PlaybackClock`` which step to show and the
views for a ``FrameRequest`` as they are on screen (zoom, size, Gain). The ``FramePipeline`` skips
a request equal to the Frame already shown and keeps at most one with the worker, so scrubbing,
zooming and Gain changes all go through the same tick.

**The run shown.** ``show_run`` says which Precompute's Checkpoints there are and whether they are
the present Scene's. While they are not, playback is held: every control does nothing, and the
moment and play or pause are kept for the next run. As long as the Outdated Checkpoints still
exist, zooming and the Gain go on working on the Outdated Frame.

**During a Precompute** there is no run, but its Previews come instead of Frames
(``begin_previews`` until ``end_previews``). They show the moment that is kept. At every tick, the
views say what they want to see now, so a zoom reaches the running Precompute, too.

**Which Scene a Frame shows.** Every request goes out for one run and its Frame is only accepted
while that run is still the one shown. The ``PrecomputeController`` checks the same for Previews.
The views keep what an image was computed from, and grey out what isn't the present Scene's
(``LinkedViews``). So a Frame that arrives late, or one that is still on screen when a new run
begins, can never pass for the present Scene.

The Player lives on the GUI thread. Frames finish on the worker thread, and a queued Qt signal
brings them back.
"""

import time
from collections.abc import Callable
from concurrent.futures import Future

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from wave_dojo.app import (
    START_AND_PLAY,
    Frame,
    FramePipeline,
    FrameRequest,
    Moment,
    PlaybackClock,
    PrecomputeRun,
    Previews,
    WaveOrigin,
    steps_per_period,
)
from wave_dojo.gui.views import LinkedViews
from wave_dojo.model import Project
from wave_dojo.solver import stable_time_step

TICK_INTERVAL_MS = 16  # [ms] the Frame timer, just above the 60 Hz target (TARGET_FRAME_RATE)


class Player(QObject):
    """Plays the current Precompute in the views. Without one, every control does nothing.

    Args:
        views: they say what to render, and show the Frames.
        submit: sends a FrameRequest to the worker and returns the Future of its Frame.
        wall_clock: returns wall-clock time [s]; replaceable for tests.
    """

    run_opened = Signal(object)  # the PrecomputeRun shown from now on
    ticked = Signal(int, bool)  # the step [-] shown now, and whether it plays: at every tick
    failed = Signal(str)  # why a Frame could not be computed
    _frame_arrived = Signal(object, object)  # (PrecomputeRun, Future[Frame]), from the worker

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
        self._speed = 1.0  # [Periods/s]
        self._resume_after_scrub = False
        self._held: Moment | None = START_AND_PLAY  # to go on from. None: playback is enabled
        self.run: PrecomputeRun | None = None  # whose Checkpoints the Frames come from
        self.clock: PlaybackClock | None = None  # None: there is no run
        self.pipeline = FramePipeline(self._send)
        self.last_frame: Frame | None = None  # of the run
        self.frames_shown = 0  # [-] for measurements
        self._previews: tuple[Project, Previews] | None = None  # of the Precompute under way
        self._frame_arrived.connect(self._on_frame, Qt.ConnectionType.QueuedConnection)
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(TICK_INTERVAL_MS)
        self._timer.timeout.connect(self.tick)

    # ============================================
    # The Precompute being shown
    # ============================================

    def show_run(self, run: PrecomputeRun | None, is_current: bool) -> None:
        """Follow the Precomputes. Calling it again with the same arguments does nothing.

        Args:
            run: the one whose Checkpoints the worker holds, or None.
            is_current: whether it is the present Scene's. An Outdated run that isn't shown yet
                is not opened.
        """
        if run is not self.run:
            self._hold()
            self._drop_run()
            if is_current:
                self._open_run(run)
        elif not is_current:
            self._hold()
        elif not self.enabled:
            self._go_on()

    def start_over(self) -> None:
        """Forget the run and the moment: the next run starts at t = 0 and plays."""
        self._drop_run()
        self._held = START_AND_PLAY

    def _open_run(self, run: PrecomputeRun) -> None:
        self.run = run
        self.clock = PlaybackClock(
            steps_per_period(run.project), run.result.last_step, self._speed, self._wall_clock
        )
        self.run_opened.emit(run)
        self._run_timer()
        self._go_on()

    def _drop_run(self) -> None:
        """Stop asking for Frames. The views keep their last one."""
        self._resume_after_scrub = False
        self.run = None
        self.clock = None
        self.last_frame = None
        self.pipeline.reset()
        self._run_timer()

    def _run_timer(self) -> None:
        """Tick as long as there is something to ask the worker for."""
        if self.clock is None and self._previews is None:
            self._timer.stop()
        elif not self._timer.isActive():
            self._timer.start()

    def _hold(self) -> None:
        """Disable playback and remember the moment. While the user drags the time slider,
        "playing" is what it goes back to on release."""
        if self._held is not None:
            return
        playing = self.clock.playing or self._resume_after_scrub
        self._resume_after_scrub = False
        self.clock.pause()
        time = self.clock.step_number * self._time_step()  # [s] simulated
        self._held = Moment(time=time, playing=playing)

    def _go_on(self) -> None:
        """Enable playback from the moment remembered."""
        moment, self._held = self._held, None
        self.clock.go_to(moment, self._time_step())
        self.tick()

    def _time_step(self) -> float:
        """Δt [s] of the run."""
        return stable_time_step(self.run.project.scene.cell_size)

    # ============================================
    # Previews
    # ============================================

    def begin_previews(
        self, project: Project, on_the_way_from: float, deliver: Callable[[Frame], None]
    ) -> Previews:
        """A Precompute of the Project begins (``PreviewScreen``). Playback is held from here on,
        and its Previews show the same moment as it will go on from."""
        self._hold()
        previews = Previews(self._held.time, on_the_way_from, deliver)
        self._previews = (project, previews)
        self._follow_views()
        self._run_timer()
        return previews

    def end_previews(self) -> None:
        """The Precompute is over, or its Previews are no longer wanted."""
        self._previews = None
        self._run_timer()

    def show_preview(self, frame: Frame, origin: WaveOrigin) -> None:
        """Show a Preview. The controller has checked that it belongs to the present Scene."""
        self._views.show_frame(frame, origin)

    def _follow_views(self) -> None:
        """Tell the running Precompute what the views want to see now."""
        project, previews = self._previews
        previews.views = self._views.preview_views(project)

    # ============================================
    # The Frame loop
    # ============================================

    def tick(self) -> None:
        """Show the step the clock says, with the views as they are now."""
        if self._previews is not None:
            self._follow_views()
        if self.clock is None:
            return
        step_number = self.clock.step_number
        self.ticked.emit(step_number, self.clock.playing)
        request = self._views.frame_request(step_number, self.run.project)
        if request is not None:
            self.pipeline.request(request)

    def _send(self, request: FrameRequest) -> None:
        run = self.run
        future = self._submit(request)
        future.add_done_callback(lambda future: self._frame_arrived.emit(run, future))

    def _on_frame(self, run: PrecomputeRun, future: Future) -> None:
        self.pipeline.completed()
        if run is not self.run:
            self.pipeline.reset()  # its request says nothing about the run shown now
            return
        error = future.exception()
        if error is not None:
            self.failed.emit(str(error))
            return
        frame: Frame = future.result()
        self._views.show_frame(frame, run)
        self.last_frame = frame
        self.frames_shown += 1

    # ============================================
    # Controls
    # ============================================

    @property
    def enabled(self) -> bool:
        """Whether there is something to play: a run of the present Scene."""
        return self.clock is not None and self._held is None

    @property
    def playing(self) -> bool:
        return self.enabled and self.clock.playing

    def play(self) -> None:
        """Play from the current step, or from the beginning if it is the last one."""
        if self.enabled:
            self.clock.play()
            self.tick()

    def pause(self) -> None:
        if self.enabled:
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
        if self.enabled:
            self.clock.seek(step_number)
            self.tick()

    def set_speed(self, speed: float) -> None:
        """Change the playback speed [Periods/s] from the current moment on, also for later
        runs."""
        self._speed = speed
        if self.clock is not None and speed != self.clock.speed:
            self.clock.speed = speed

    def begin_scrub(self) -> None:
        """Hold still while the time slider is pressed."""
        if self.enabled:
            self._resume_after_scrub = self.clock.playing
            self.pause()

    def end_scrub(self) -> None:
        """Play on from the chosen moment if it was playing before. At the last step there is
        nothing left to play, and starting over would leave the chosen moment."""
        resume, self._resume_after_scrub = self._resume_after_scrub, False
        if resume and self.enabled and self.clock.step_number < self.clock.last_step:
            self.play()
