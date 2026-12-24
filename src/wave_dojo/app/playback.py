"""Playback: the clock and the Frames the views show (SPEC §4.1).

Pure Python, no Qt and no GPU, so it can be tested on its own. The GUI owns a
``PlaybackClock`` and a ``FramePipeline`` on its own thread. The pipeline hands ``FrameRequest``s
to the worker, which runs ``render_frame`` with the Simulation.

**The clock follows wall-clock time.** The shown step is
``start step + speed × steps per Period × elapsed seconds``, so the playback speed holds exactly
whatever the Frame rate. At 60 Frames per second this advances speed × steps per Period / 60
steps per Frame on average, as SPEC §4.1 states. A fixed whole number of steps per Frame
would drift: at 5 Periods per second and 10 cells per wavelength (17.2 steps per Period) it rounds
1.43 to 1, which plays 30% slow, and at 0.25 Periods per second it rounds to 0, which never moves.

**Frames are coalesced, never queued.** At most one ``FrameRequest`` is with the worker at a
time. Requests that arrive meanwhile replace each other, and only the newest is sent when the
worker is free. Playback, scrubbing and zooming therefore always show the newest state, and a
slow Frame makes the display skip steps instead of falling behind.
"""

import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from wave_dojo.app.colormaps import Colormap, colormap_table
from wave_dojo.app.grid_cells import GridCells, cells_in_view
from wave_dojo.app.probes import ProbeLine, ProbeSamples, sample_probes
from wave_dojo.model import Project
from wave_dojo.model.sources import period
from wave_dojo.solver import Quantity, Waves
from wave_dojo.solver.rendering import LightColours, RenderedImage, ValueRange, ViewRectangle
from wave_dojo.solver.scheme import stable_time_step

TARGET_FRAME_RATE = 60.0  # [Frames/s] (SPEC §4.1)


# ============================================
# TIME
# ============================================


def steps_per_period(project: Project) -> float:
    """Time steps [-] in one Period of the Design Wavelength, T / Δt."""
    scene = project.scene
    return period(scene.design_wavelength) / stable_time_step(scene.cell_size)


@dataclass(frozen=True, kw_only=True)
class Moment:
    """What the views show and whether it plays, in simulated time. Unlike a step number, it means
    the same after the cell size, and with it Δt, has changed (SPEC §4.1)."""

    time: float  # [s] simulated time
    playing: bool


START_AND_PLAY = Moment(time=0.0, playing=True)  # what New and Open begin with


def step_at(moment: float, time_step: float, last_step: int) -> int:
    """The step [-] that shows a moment [s] of simulated time, or the last one if it lies beyond.

    Args:
        moment: simulated time [s].
        time_step: Δt [s] of the run.
        last_step: the last step [-] of the run.
    """
    return min(max(round(moment / time_step), 0), last_step)


class PlaybackClock:
    """Which step to show now, from wall-clock time (see the module docstring).

    Args:
        steps_per_period: T / Δt [-].
        last_step: the last step [-] that can be shown (the Precompute's last step).
        speed: Periods of simulated time per second of wall-clock time [Periods/s].
        clock: returns wall-clock time [s]; replaceable for tests.
    """

    def __init__(
        self,
        steps_per_period: float,
        last_step: int,
        speed: float,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if not (math.isfinite(steps_per_period) and steps_per_period > 0):
            raise ValueError(f"steps_per_period must be positive, got {steps_per_period!r}")
        if not (isinstance(last_step, int) and last_step >= 0):
            raise ValueError(f"last_step must be an integer ≥ 0, got {last_step!r}")
        self._steps_per_period = float(steps_per_period)
        self._last_step = last_step
        self._clock = clock
        self._speed = 0.0
        self._anchor_step = 0.0  # [-] position at the anchor time
        self._anchor_time = clock()  # [s]
        self._playing = False
        self.speed = speed

    @property
    def last_step(self) -> int:
        return self._last_step

    @property
    def speed(self) -> float:
        """[Periods/s]"""
        return self._speed

    @speed.setter
    def speed(self, speed: float) -> None:
        if not (math.isfinite(speed) and speed > 0):
            raise ValueError(f"speed must be a positive number of Periods/s, got {speed!r}")
        self._reanchor()
        self._speed = float(speed)

    @property
    def steps_per_second(self) -> float:
        """Steps [-] per second of wall-clock time while playing."""
        return self._speed * self._steps_per_period

    @property
    def playing(self) -> bool:
        """Whether the clock runs. It stops by itself at the last step."""
        self._position()
        return self._playing

    def _position(self) -> float:
        """The current position [steps], stopping the clock at the last step."""
        if not self._playing:
            return self._anchor_step
        position = self._anchor_step + self.steps_per_second * (self._clock() - self._anchor_time)
        if position >= self._last_step:
            self._playing = False
            self._anchor_step = float(self._last_step)
            return self._anchor_step
        return position

    def _reanchor(self) -> None:
        self._anchor_step = self._position()
        self._anchor_time = self._clock()

    @property
    def step_number(self) -> int:
        """The step [-] to show now."""
        return min(math.floor(self._position()), self._last_step)

    def play(self) -> None:
        """Run from the current step. At the last step, play starts again from step 0."""
        self._reanchor()
        if self._anchor_step >= self._last_step:
            self._anchor_step = 0.0
        self._playing = self._last_step > 0

    def pause(self) -> None:
        self._reanchor()
        self._playing = False

    def seek(self, step_number: int) -> None:
        """Jump to a step [-] (clamped to [0, last step]), keeping play or pause."""
        self._anchor_step = float(min(max(int(step_number), 0), self._last_step))
        self._anchor_time = self._clock()

    def go_to(self, moment: Moment, time_step: float) -> None:
        """Show a moment, or the last step if it lies beyond. There is nothing left to play there,
        so it stays paused instead of starting over.

        Args:
            moment: when, and whether to play from there.
            time_step: Δt [s] of the run.
        """
        self.seek(step_at(moment.time, time_step, self._last_step))
        self._playing = moment.playing and self._anchor_step < self._last_step


# ============================================
# FRAMES
# ============================================


@dataclass(frozen=True)
class ViewRequest:
    """One view of a Frame: what to draw, where, and how large."""

    quantity: Quantity
    view: ViewRectangle  # [m] (x_min, y_min, x_max, y_max) in Scene coordinates
    output_size: tuple[int, int]  # [px] (width, height)
    colormap: Colormap
    value_range: ValueRange  # [u] or [u²]
    # [u] or [u²] A_max or A_max² of the Scene, in which the colour bar gives the range
    scale_unit: float = 1.0
    with_cells: bool = False  # whether to bring the grid cells in the view along
    interpolated: bool = True  # False: the raw value of the cell that a pixel lies in
    light_colours: LightColours | None = None  # of every wave, with *Colours of light* only


@dataclass(frozen=True)
class FrameRequest:
    """A Frame to compute: the step, the views, and the Probes to sample in the same step."""

    step_number: int  # [-]
    views: tuple[ViewRequest, ...]
    probes: tuple[ProbeLine, ...] = ()


@dataclass(frozen=True, eq=False)
class Frame:
    """A computed Frame: per view its image with the value range it was coloured with
    (``Solver.render``), and per Probe the waves along it, of the quantities that the views show.
    Views that ask for the grid cells get those that the waves were computed on."""

    request: FrameRequest
    images: tuple[RenderedImage, ...]
    compute_time: float  # [s] seek and render on the worker
    samples: tuple[ProbeSamples, ...] = ()
    # of the views that asked for them. None: the view is beside the Scene
    cells: Mapping[Quantity, GridCells | None] = field(default_factory=dict)


def render_frame(simulation, request: FrameRequest) -> Frame:
    """Seek to the requested step, render every view and sample the Probes. Runs on the worker
    thread, with the ``Simulation`` the worker passes in (``SimulationWorker.submit``)."""
    start = time.perf_counter()  # [s]
    simulation.seek(request.step_number)
    return draw_frame(simulation.waves, request, start)


def draw_frame(waves: Waves, request: FrameRequest, start: float | None = None) -> Frame:
    """Render every view of the state that the waves are in, which must be the requested step, and
    sample the Probes in it. Runs on the worker thread.

    Args:
        waves: their state stays as it is.
        request: what to render.
        start: when the work on this Frame began [s], default: now.
    """
    if start is None:
        start = time.perf_counter()  # [s]
    images = tuple(
        waves.render(
            view.view,
            view.output_size,
            view.quantity,
            view.light_colours or colormap_table(view.colormap),
            view.value_range,
            view.interpolated,
        )
        for view in request.views
    )
    samples = sample_probes(waves, request.probes, (view.quantity for view in request.views))
    cells = {
        view.quantity: cells_in_view(waves.medium, view.view)
        for view in request.views
        if view.with_cells
    }
    compute_time = time.perf_counter() - start  # [s]
    return Frame(request, images, compute_time, samples, cells)


class FramePipeline:
    """At most one FrameRequest in flight; newer requests replace waiting ones (module docstring).

    Single-threaded: call ``request`` and ``completed`` from the same thread (the GUI's).

    Args:
        submit: sends a request to the worker. The caller reports back with ``completed`` when
            the worker has finished it, with or without success.
    """

    def __init__(self, submit: Callable[[FrameRequest], None]) -> None:
        self._submit = submit
        self._in_flight: FrameRequest | None = None
        self._waiting: FrameRequest | None = None
        self._last_completed: FrameRequest | None = None

    @property
    def busy(self) -> bool:
        return self._in_flight is not None

    def request(self, frame_request: FrameRequest) -> None:
        """Ask for a Frame. It is skipped if it equals the one in flight or the one last
        completed."""
        if self._in_flight is not None:
            # the newest wish wins; one equal to the Frame in flight needs nothing more
            same = frame_request == self._in_flight
            self._waiting = None if same else frame_request
            return
        if frame_request == self._last_completed:
            return
        self._send(frame_request)

    def completed(self) -> None:
        """The request in flight has finished: send the newest waiting one, if any."""
        self._last_completed = self._in_flight
        self._in_flight = None
        waiting, self._waiting = self._waiting, None
        if waiting is not None:
            self._send(waiting)

    def reset(self) -> None:
        """Forget waiting and completed requests (after a new Precompute). A request in flight
        still has to be reported with ``completed``."""
        self._waiting = None
        self._last_completed = None

    def _send(self, frame_request: FrameRequest) -> None:
        self._in_flight = frame_request
        try:
            self._submit(frame_request)
        except BaseException:
            self._in_flight = None
            raise
