"""Solver throughput with the full medium at 2048² (SPEC §8, WP1.5 acceptance), also with
Sources active at every step (WP1.6), and without an absorbing Material, where the kernel
doesn't read the damping field (WP1.13). The same at 4096², where the neighbour rows stay in the
cache only with enough blocks per launch (WP1.16: 10 to 11.6 G cell-updates/s without). The
CudaSolver's own, higher target is in ``test_solver_cuda.py``. The random Medium here is its worst
case: every cell looks up another entry of its table of materials, where in a Scene nearly all
neighbours are the same.

Marked ``performance``: deselect with ``-m "not performance"`` when the GPU is busy with
something else. ``benchmarks/bench_solver.py`` gives the detailed numbers.
"""

import statistics
import time
from collections.abc import Sequence

import numpy as np
import pytest
from solver_checks import RANDOM_VALUES

from wave_dojo.model import ContinuousWave, GaussianBeam, PointSource, Pose, Source
from wave_dojo.solver import Medium, Solver, SolverState

RUN_TIME = 0.4  # [s] so that a moment's use of the GPU by another program hardly counts
WARM_UP_TIME = 0.5  # [s]
RUNS = 3  # [-] the median is compared, as WP1.1 recommends
REQUIRED_CELL_UPDATES_PER_SECOND = 12e9  # [1/s] SPEC §8


DESIGN_WAVELENGTH = 1e-6  # [m] 10 cells per wavelength, the default (SPEC §3.3)
CELL_SIZE = 100e-9  # [m]


def always_active_sources(grid_cells: int) -> list[Source]:
    """A focused Gaussian Beam across 60% of the grid's height and a Point Source, both
    Continuous Waves, so the kernel with Sources runs at every step."""
    size = grid_cells * CELL_SIZE  # [m]
    signal = ContinuousWave.with_default_ramp(DESIGN_WAVELENGTH)
    return [
        Source(
            pose=Pose(x=0.05 * size, y=0.5 * size),
            amplitude=1.0,
            shape=GaussianBeam(waist=0.15 * size, focus_distance=0.5 * size),
            time_signal=signal,
        ),
        Source(
            pose=Pose(x=0.5 * size, y=0.9 * size),
            amplitude=0.5,
            shape=PointSource(),
            time_signal=signal,
        ),
    ]


def full_medium(grid_cells: int, absorbing: bool) -> Medium:
    """Random 1/n² in every cell, a thin reflective plate, and optionally an absorbing band."""
    shape = (grid_cells, grid_cells)
    generator = np.random.default_rng(0)
    # [-] neighbours differ, so every cell has to read its own 1/n²
    coefficient = generator.choice(np.linspace(0.3, 1.0, RANDOM_VALUES), shape)
    coefficient[[0, -1], :] = 0.0  # reflective outer rows, as the rasterizer makes them
    coefficient[:, [0, -1]] = 0.0
    # a reflective plate one cell thick (the stencil's rule)
    coefficient[grid_cells * 3 // 5, grid_cells // 10 : grid_cells * 9 // 10] = 0.0
    damping = np.zeros(shape)  # [1/s]
    if absorbing:
        damping[:, -160:] = 1e14  # a damped band (the kernel has no branch, values don't matter)
        damping[coefficient == 0] = 0.0
    return Medium(
        coefficient=coefficient,
        damping=damping,
        cell_size=CELL_SIZE,
        intensity_time_constant=6.7e-15,
    )


def measured_rate(
    solver_class: type[Solver], medium: Medium, sources: Sequence[Source], design_wavelength: float
) -> float:
    """The median of the cell-updates per second [1/s], with every cell of the grid active."""
    shape = medium.shape
    cell_count = shape[0] * shape[1]
    with solver_class(medium) as solver:
        field = np.zeros(shape)  # [u]
        middle = tuple(slice(cells // 2 - 24, cells // 2 + 24) for cells in shape)
        field[middle] = 1.0
        field[medium.reflective_mask] = 0.0
        # a non-zero Intensity everywhere makes every cell active (WP1.12), so all are computed
        intensity = np.full(shape, 1e-20)  # [u²]
        solver.set_state(
            SolverState(step_number=0, field=field, previous_field=field, intensity=intensity)
        )
        if sources:
            solver.load_sources(sources, design_wavelength)
        solver.step(2)  # Taichi compiles both ping-pong instances
        solver.synchronize()
        warm_up_steps = 0  # [-]
        start = time.perf_counter()  # [s]
        while (elapsed := time.perf_counter() - start) < WARM_UP_TIME:  # the GPU's clock rises
            solver.step(120)
            solver.synchronize()
            warm_up_steps += 120
        steps = round(warm_up_steps * RUN_TIME / elapsed)  # [-]
        rates = []
        for _ in range(RUNS):
            start = time.perf_counter()
            solver.step(steps)
            solver.synchronize()
            rates.append(cell_count * steps / (time.perf_counter() - start))  # [1/s]
    print(
        f"{solver_class.__name__}, {shape[0]} x {shape[1]} cells, {len(sources)} Sources, "
        f"{'an' if medium.has_absorbing_material else 'no'} absorbing Material: "
        f"{[f'{rate / 1e9:.2f}' for rate in rates]} G cell-updates/s"
    )
    return statistics.median(rates)


@pytest.mark.performance
@pytest.mark.parametrize(
    ("with_sources", "absorbing"),
    [(False, True), (True, True), (False, False)],
    ids=["no Sources", "with Sources", "no Sources, no absorbing Material"],
)
@pytest.mark.parametrize("grid_cells", [2048, 4096])
def test_full_medium_reaches_12_g_cell_updates_per_second(
    solver_class, grid_cells, with_sources, absorbing
):
    sources = always_active_sources(grid_cells) if with_sources else []
    medium = full_medium(grid_cells, absorbing)
    rate = measured_rate(solver_class, medium, sources, DESIGN_WAVELENGTH)  # [1/s]
    assert rate >= REQUIRED_CELL_UPDATES_PER_SECOND
