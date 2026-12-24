"""SolverGroup: several solvers on one grid that act as one, for light of several wavelengths
(SPEC §3.2, §4; ADR 0008).

Every wavelength has its own n in glass, and one solver has only one n per cell. So each wavelength
gets a run of its own, with its Sources and its Medium. The equation is linear, so the sum of these
waves is the whole wave. The grid and the time step are the same for all, so they can be added cell
by cell.

A group is ``Waves``, like a single solver: playback, Previews and Probes can't tell the difference.
It steps all its solvers, saves and sets their states together, and reads the sum of their waves.
The Field is the sum of all u. The Intensity is the sum of all I, each averaged over its own wave,
so different wavelengths don't beat in it, as for the eye or a camera.

It knows only the ``Solver`` interface. How waves are added is the solver's business (``others`` in
``Solver.render``), so it happens where they are, on the GPU.
"""

from collections.abc import Callable, Sequence

import numpy as np

from wave_dojo.model import Source
from wave_dojo.solver.interface import Medium, Quantity, SavedState, Solver, Waves
from wave_dojo.solver.rendering import Colouring, RenderedImage, ValueRange, ViewRectangle
from wave_dojo.solver.sources import GridSource


class GroupState:
    """The states of all solvers of a group at one step (``SavedState``).

    Args:
        states: one per solver, in the group's order.
        media: the group's Media, the only ones that the states fit.
    """

    def __init__(self, states: Sequence[SavedState], media: tuple[Medium, ...]) -> None:
        self.states = tuple(states)
        self.media = media

    @property
    def step_number(self) -> int:
        """n [-], the same for all."""
        return self.states[0].step_number

    @property
    def nbytes(self) -> int:
        """Memory [byte] of all of them."""
        return sum(state.nbytes for state in self.states)

    def free(self) -> None:
        """See ``SavedState.free``."""
        for state in self.states:
            state.free()


class SolverGroup(Waves):
    """Several solvers that act as one (module docstring). It is empty until ``load``.

    Args:
        make_solver: makes a solver from a Medium, such as the class ``CudaSolver``.
    """

    def __init__(self, make_solver: Callable[[Medium], Solver]) -> None:
        self._make_solver = make_solver
        self._solvers: list[Solver] = []
        self._media: tuple[Medium, ...] = ()

    def load(
        self,
        media: Sequence[Medium],
        sources: Sequence[Sequence[Source]],
        design_wavelength: float,
    ) -> None:
        """Set up one run per Medium, all at rest at step 0.

        Solvers that exist already are used again, with their memory if the grid keeps its shape.
        Those that are too many are closed first, which gives their memory back. If anything fails,
        the whole group is closed.

        Args:
            media: at least one, all on the same grid.
            sources: for each Medium the Sources of its run.
            design_wavelength: of the Scene, in vacuum [m]. Sources without a wavelength of their
                own emit it.
        """
        media = tuple(media)
        if not media:
            raise ValueError("a SolverGroup needs at least one Medium")
        if not all(medium.has_same_grid_as(media[0]) for medium in media):
            raise ValueError("all Media of a SolverGroup must have the same grid")
        if len(sources) != len(media):
            raise ValueError(f"{len(media)} Media, but Sources for {len(sources)} runs")
        try:
            while len(self._solvers) > len(media):
                self._solvers.pop().close()
            for index, medium in enumerate(media):
                if index < len(self._solvers):
                    self._solvers[index].load_medium(medium)
                else:
                    self._solvers.append(self._make_solver(medium))
                self._solvers[index].load_sources(sources[index], design_wavelength)
        except BaseException:
            self.close()
            raise
        self._media = media

    @property
    def solvers(self) -> tuple[Solver, ...]:
        """The solver of each run, in the order of the Media, to read one wavelength alone. Don't
        step one or change its state: all have to be at the same step."""
        return tuple(self._solvers)

    def _loaded(self) -> tuple[Solver, ...]:
        """The solvers, if there are any."""
        if not self._solvers:
            raise RuntimeError("this SolverGroup is empty or closed")
        return tuple(self._solvers)

    @property
    def medium(self) -> Medium:
        """The first run's Medium. The others differ from it only in 1/n²."""
        return self._loaded()[0].medium

    @property
    def step_number(self) -> int:
        return self._loaded()[0].step_number

    @property
    def sources(self) -> tuple[GridSource, ...]:
        """The loaded Sources of all runs, one run after the other."""
        return tuple(source for solver in self._solvers for source in solver.sources)

    def reset(self) -> None:
        for solver in self._loaded():
            solver.reset()

    def save_state(self) -> GroupState:
        states: list[SavedState] = []
        try:
            for solver in self._loaded():
                states.append(solver.save_state())
        except BaseException:  # such as no memory left for the next one
            for state in states:
                state.free()
            raise
        return GroupState(states, self._media)

    def set_state(self, state: GroupState) -> None:
        solvers = self._loaded()
        if not isinstance(state, GroupState) or state.media is not self._media:
            raise ValueError("this state was saved with other Media")
        for solver, its_state in zip(solvers, state.states, strict=True):
            solver.set_state(its_state)

    def step(self, count: int = 1) -> None:
        for solver in self._loaded():
            solver.step(count)

    def synchronize(self) -> None:
        for solver in self._loaded():
            solver.synchronize()

    def sample_line(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        sample_count: int,
        quantity: Quantity = Quantity.FIELD,
    ) -> np.ndarray:
        first, *others = self._loaded()
        return first.sample_line(start, end, sample_count, quantity, others)

    def sample_line_of_each(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        sample_count: int,
        quantity: Quantity = Quantity.FIELD,
    ) -> tuple[np.ndarray, ...]:
        return tuple(
            solver.sample_line(start, end, sample_count, quantity) for solver in self._loaded()
        )

    def render(
        self,
        view: ViewRectangle,
        output_size: tuple[int, int],
        quantity: Quantity,
        colormap: Colouring,
        value_range: ValueRange,
        interpolated: bool = True,
    ) -> RenderedImage:
        first, *others = self._loaded()
        return first.render(
            view, output_size, quantity, colormap, value_range, interpolated, others
        )

    def close(self) -> None:
        while self._solvers:
            self._solvers.pop().close()
        self._media = ()
