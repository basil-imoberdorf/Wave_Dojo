"""Helpers for the solver tests: random grids and states, stepping without the active region, and
the float64 reference as a run of many steps.

They use only the ``Solver`` interface, so they work with every solver.
"""

from collections.abc import Sequence

import numba
import numpy as np

from wave_dojo.solver import (
    GridSource,
    Medium,
    Solver,
    SolverState,
    reference_step,
    source_increment,
)
from wave_dojo.solver.active_region import CellBox, nonzero_box
from wave_dojo.solver.scheme import (
    LAPLACIAN_CENTRE_WEIGHT,
    LAPLACIAN_FAR_WEIGHT,
    LAPLACIAN_NEAR_WEIGHT,
    updates_intensity,
)

CELL_SIZE = 100e-9  # [m]
RANDOM_VALUES = 1000  # [-] different 1/n² in a random grid. A solver may allow only 4,096


# ============================================
# RANDOM GRIDS AND STATES
# ============================================


def random_medium(shape=(48, 40), seed=0, absorbing=True, sponge=False) -> Medium:
    """Random 1/n², a reflective block, reflective layers one cell thick (where the stencil
    leaves out ±2 neighbours, SPEC §3.3), reflective outer rows along x, and optionally a damped
    band of absorbing Material and Sponge Layer profiles along both axes."""
    generator = np.random.default_rng(seed)
    # [-] n between 1 and 2
    coefficient = generator.choice(np.linspace(1 / 4.0, 1.0, RANDOM_VALUES), shape)
    coefficient[[0, -1], :] = 0.0  # x is a closed axis, y wraps around
    coefficient[20:24, 10:30] = 0.0  # a reflective block
    # slices clip at the grid's edge, so smaller shapes get what fits
    coefficient[30:31, 4:20] = 0.0  # a column one cell thick
    coefficient[8:20, 34:35] = 0.0  # a row one cell thick
    for index in range(10):
        coefficient[34 + index : 35 + index, 4 + index : 5 + index] = 0.0  # diagonal staircase
    coefficient[12:13, 6:7] = 0.0  # a single cell
    damping = np.zeros(shape)  # [1/s]
    if absorbing:
        damping[:, -8:] = np.linspace(0.0, 3e15, 8)  # a damping ramp, d up to about 0.34
        damping[coefficient == 0] = 0.0
    sponge_damping = None
    if sponge:
        sponge_x = np.zeros(shape[0])  # [1/s]
        sponge_x[:6] = np.linspace(2e15, 0.0, 6)  # σ_max (d/W)²-like, not exactly
        sponge_y = np.zeros(shape[1])  # [1/s]
        sponge_y[-7:] = np.linspace(0.0, 1.7e15, 7) ** 2 / 1.7e15  # overlaps the absorbing band
        sponge_damping = (sponge_x, sponge_y)
    return Medium(
        coefficient=coefficient,
        damping=damping,
        sponge_damping=sponge_damping,
        cell_size=CELL_SIZE,
        intensity_time_constant=4e-15,  # [s] Δt/τ_I ≈ 0.056
        origin=(-3 * CELL_SIZE, -2 * CELL_SIZE),
    )


def random_state(medium: Medium, step_number=0, seed=1) -> SolverState:
    generator = np.random.default_rng(seed)
    transparent = ~medium.reflective_mask
    return SolverState(
        step_number=step_number,
        field=generator.normal(size=medium.shape) * transparent,
        previous_field=generator.normal(size=medium.shape) * transparent,
        intensity=generator.uniform(0.0, 1.0, medium.shape),
    )


# ============================================
# STEPPING WITHOUT THE ACTIVE REGION
# ============================================


def with_every_cell_active(state: SolverState) -> SolverState:
    """The same state, but with −0.0 in place of +0.0 at two opposite corners of u^(n−1).

    ``active_region.nonzero_box`` counts −0.0 as a value, so the active region is then the whole
    grid. The step from n overwrites u^(n−1), and to 2 u^n − (1 − d) u^(n−1) both zeros add the
    same, unless u^n is −0.0 there. So from n + 1 on, every bit is what it would have been."""
    previous_field = state.previous_field.copy()
    for corner in ((0, 0), (-1, -1)):
        if previous_field[corner] == 0.0:
            previous_field[corner] = -0.0
    active = SolverState(
        step_number=state.step_number,
        field=state.field,
        previous_field=previous_field,
        intensity=state.intensity,
    )
    box = nonzero_box((active.field, active.previous_field, active.intensity))
    assert box == CellBox.whole(state.shape)
    return active


def step_whole_grid(solver: Solver, count: int) -> None:
    """Step with every cell active, as before WP1.12."""
    if count > 0:
        solver.set_state(with_every_cell_active(solver.get_state()))  # it never shrinks again
        solver.step(count)


# ============================================
# THE FLOAT64 REFERENCE
# ============================================


class ReferenceRun:
    """The float64 reference (``scheme.reference_step`` with ``sources.source_increment``), run
    from rest with the same Medium and Sources as a solver."""

    def __init__(self, medium: Medium, sources: Sequence[GridSource]) -> None:
        self.medium = medium
        self.sources = tuple(sources)
        self.step_number = 0  # [-] n
        self.field = np.zeros(medium.shape)  # [u] u^n
        self.previous_field = np.zeros(medium.shape)  # [u] u^(n−1)
        self.intensity = np.zeros(medium.shape)  # [u²] I^n
        self._step_coefficient = medium.step_coefficient()  # [-]
        self._half_damping = medium.half_damping()  # [-]
        self._intensity_rate = medium.intensity_rate()  # [-]

    def step(self, count: int = 1) -> None:
        for _ in range(count):
            self.field, self.previous_field, self.intensity = reference_step(
                self.field,
                self.previous_field,
                self.intensity,
                self._step_coefficient,
                self._half_damping,
                self._intensity_rate,
                source_increment(self.sources, self.step_number, self.medium.shape),
                step_number=self.step_number,
            )
            self.step_number += 1


@numba.njit(parallel=True, cache=True)
def _advance(field, previous_field, step_coefficient, half_damping):
    """Write u^(n+1) over u^(n−1), without the Sources: ``reference_step`` cell by cell."""
    count_x, count_y = field.shape
    for x in numba.prange(count_x):
        east, far_east = (x + 1) % count_x, (x + 2) % count_x
        west, far_west = (x - 1) % count_x, (x - 2) % count_x
        for y in range(count_y):
            north, far_north = (y + 1) % count_y, (y + 2) % count_y
            south, far_south = (y - 1) % count_y, (y - 2) % count_y
            near = field[east, y] + field[west, y] + field[x, north] + field[x, south]  # [u]
            far = 0.0  # [u] a ±2 neighbour counts only if the cell before it isn't reflective
            if step_coefficient[east, y] != 0.0:
                far += field[far_east, y]
            if step_coefficient[west, y] != 0.0:
                far += field[far_west, y]
            if step_coefficient[x, north] != 0.0:
                far += field[x, far_north]
            if step_coefficient[x, south] != 0.0:
                far += field[x, far_south]
            laplacian = (  # [u] grid units, both axes
                2.0 * LAPLACIAN_CENTRE_WEIGHT * field[x, y]
                + LAPLACIAN_NEAR_WEIGHT * near
                + LAPLACIAN_FAR_WEIGHT * far
            )
            damping = half_damping[x, y]  # [-]
            previous_field[x, y] = (
                2.0 * field[x, y]
                - (1.0 - damping) * previous_field[x, y]
                + step_coefficient[x, y] * laplacian
            ) / (1.0 + damping)


@numba.njit(parallel=True, cache=True)
def _average(intensity, field, intensity_rate):
    """Update the Intensity in place."""
    for x in numba.prange(field.shape[0]):
        for y in range(field.shape[1]):
            intensity[x, y] += intensity_rate * (field[x, y] ** 2 - intensity[x, y])


class FastReferenceRun(ReferenceRun):
    """The same run as a parallel loop, for complete runs. ``reference_step`` remains the
    reference: a test compares the two."""

    def __init__(self, medium: Medium, sources: Sequence[GridSource]) -> None:
        super().__init__(medium, sources)
        self._step_coefficient = self._step_coefficient.astype(np.float64)  # [-]
        self._half_damping = self._half_damping.astype(np.float64)  # [-]

    def step(self, count: int = 1) -> None:
        for _ in range(count):
            _advance(self.field, self.previous_field, self._step_coefficient, self._half_damping)
            self.field, self.previous_field = self.previous_field, self.field
            for source in self.sources:
                increment = source.increment(self.step_number)  # [u]
                np.add.at(self.field, (source.cell_x, source.cell_y), increment)
            if updates_intensity(self.step_number):
                _average(self.intensity, self.field, self._intensity_rate)
            self.step_number += 1
