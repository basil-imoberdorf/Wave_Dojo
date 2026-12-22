"""Previews: Frames of a Precompute that is still running (SPEC §4.1).

After an edit the views go on showing the same moment of simulated time. A Precompute passes that
moment long before its end, unless it is a late one, so the waves there can be shown while it is
still running. If the moment isn't reached ``PREVIEW_DELAY`` after the edit, the views show the
waves on their way to it from then on.

``Previews`` belongs to one Precompute and connects two threads:

- **The GUI's** makes it and hands it over with the Precompute. Until that ends, it writes what the
  views want to see into ``views``, whenever that has changed (zoom, size, Gain, colormap).
- **The worker's** asks after every chunk of steps whether a Preview is due, draws it from the
  state that the solver is in anyway, and delivers it. Drawing changes nothing in that state, so
  the Precompute ends in the same bits as without Previews (``Simulation``).

**Which Precompute a Preview belongs to** is known from the function it is delivered with. The
``PrecomputeController`` makes that function for one Precompute, and drops what it brings as soon as
that Precompute is no longer the one the views wait for.

**After the moment has passed**, the solver is further on and can't draw it any more. If the views
want to see something else by then, ``redraw_wanted`` says so, and the Simulation goes back to the
moment at its next Checkpoint, where it can return to without saving anything extra.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from wave_dojo.app.playback import Frame, FrameRequest, ViewRequest, draw_frame, step_at
from wave_dojo.solver import Solver

PREVIEW_DELAY = 0.3  # [s] from the edit until the waves on their way show (SPEC §4.1)
PREVIEW_INTERVAL = 0.033  # [s] between two Previews of the waves on their way (SPEC §4.1)


@dataclass(frozen=True)
class PreviewViews:
    """What the views want to see, as they are on screen now. Both are empty if none is visible."""

    at_the_moment: tuple[ViewRequest, ...] = ()
    # the same views, with value ranges that don't change from one Preview to the next
    on_the_way: tuple[ViewRequest, ...] = ()


class Previews:
    """The Previews of one Precompute. See the module docstring.

    Args:
        moment: the simulated time [s] that the views show.
        on_the_way_from: when to begin with the waves on their way, by ``clock`` [s].
        deliver: gets every Preview, on the worker's thread.
        clock: returns wall-clock time [s]; replaceable for tests.
    """

    def __init__(
        self,
        moment: float,
        on_the_way_from: float,
        deliver: Callable[[Frame], None],
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.moment = moment  # [s]
        self.views = PreviewViews()  # replaced as a whole by the GUI's thread, so no lock is needed
        self._on_the_way_from = on_the_way_from  # [s]
        self._deliver = deliver
        self._clock = clock
        self._step_number = 0  # [-] the step to show, known when the Precompute begins
        self._last_drawn_at = -math.inf  # [s]
        self._views_drawn: tuple[ViewRequest, ...] = ()  # of the last Preview of the moment

    # Everything below runs on the worker's thread.

    @property
    def step_number(self) -> int:
        """The step [-] of the moment."""
        return self._step_number

    def begin(self, time_step: float, last_step: int) -> None:
        """The Precompute begins.

        Args:
            time_step: its Δt [s].
            last_step: its last step [-], which is shown if the moment lies beyond."""
        self._step_number = step_at(self.moment, time_step, last_step)

    def draw_if_due(self, solver: Solver, margin: float = 0.0) -> None:
        """Deliver a Preview of the solver's state, if it is time for one.

        Args:
            solver: at the end of a chunk of steps.
            margin: how much [s] too early still counts, because the next chance comes later.
        """
        views = self.views
        if solver.step_number == self._step_number:
            self.draw_the_moment(solver)
        elif solver.step_number < self._step_number and views.on_the_way:
            now = self._clock()  # [s]
            if now >= max(self._on_the_way_from, self._last_drawn_at + PREVIEW_INTERVAL - margin):
                self._last_drawn_at = now
                self._draw(solver, views.on_the_way)

    def draw_the_moment(self, solver: Solver) -> None:
        """Deliver a Preview of the moment, at which the solver must be."""
        self._views_drawn = self.views.at_the_moment
        if self._views_drawn:
            self._draw(solver, self._views_drawn)

    def redraw_wanted(self, step_number: int) -> bool:
        """Whether the views want to see the moment differently than it was drawn, now that the
        solver is already at a later step [-]."""
        views = self.views.at_the_moment
        return step_number > self._step_number and bool(views) and views != self._views_drawn

    def _draw(self, solver: Solver, views: tuple[ViewRequest, ...]) -> None:
        self._deliver(draw_frame(solver, FrameRequest(solver.step_number, views)))
