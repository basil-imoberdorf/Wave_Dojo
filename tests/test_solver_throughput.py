"""Solver throughput with the full medium at 2048² (SPEC §8, WP1.5 acceptance), also with
Sources active at every step (WP1.6), and without an absorbing Material, where the kernel
doesn't read the damping field (WP1.13). The same at 4096², where the neighbour rows stay in the
cache only with enough blocks per launch (WP1.16: 10 to 11.6 G cell-updates/s without).

Marked ``performance``: deselect with ``-m "not performance"`` when the GPU is busy with
something else. ``benchmarks/bench_solver.py`` gives the detailed numbers.
"""

import statistics
import time

import numpy as np
import pytest
from solver_checks import RANDOM_VALUES

from wave_dojo.model import ContinuousWave, GaussianBeam, PointSource, Pose, Source
from wave_dojo.solver import Medium, SolverState

TIMED_STEPS = 500  # [-] per run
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
    shape = (grid_cells, grid_cells)
    generator = np.random.default_rng(0)
    # [-] neighbours differ, so every cell has to read its own 1/n²
    coefficient = generator.choice(np.linspace(0.3, 1.0, RANDOM_VALUES), shape)
    coefficient[[0, -1], :] = 0.0  # reflective outer rows, as the rasterizer makes them
    coefficient[:, [0, -1]] = 0.0
    coefficient[1200, 200:1800] = 0.0  # a reflective plate one cell thick (the stencil's rule)
    damping = np.zeros(shape)  # [1/s]
    if absorbing:
        damping[:, -160:] = 1e14  # a damped band (the kernel has no branch, values don't matter)
        damping[coefficient == 0] = 0.0
    medium = Medium(
        coefficient=coefficient,
        damping=damping,
        cell_size=CELL_SIZE,
        intensity_time_constant=6.7e-15,
    )
    with solver_class(medium) as solver:
        state = SolverState.zeros(shape)
        field = state.field.copy()
        field[1000:1048, 1000:1048] = 1.0
        # a non-zero Intensity everywhere makes every cell active (WP1.12), so all are computed
        intensity = np.full(shape, 1e-20)  # [u²]
        solver.set_state(
            SolverState(step_number=0, field=field, previous_field=field, intensity=intensity)
        )
        if with_sources:
            solver.load_sources(always_active_sources(grid_cells), DESIGN_WAVELENGTH)
        solver.step(300)  # compile both ping-pong instances and let the GPU clocks ramp up
        solver.synchronize()
        rates = []
        for _ in range(RUNS):
            start = time.perf_counter()  # [s]
            solver.step(TIMED_STEPS)
            solver.synchronize()
            rates.append(grid_cells**2 * TIMED_STEPS / (time.perf_counter() - start))  # [1/s]
    median_rate = statistics.median(rates)  # [1/s]
    label = ("with Sources" if with_sources else "no Sources") + (
        "" if absorbing else ", no absorbing Material"
    )
    print(
        f"full medium at {grid_cells}², {label}: "
        f"{[f'{rate / 1e9:.2f}' for rate in rates]} G cell-updates/s"
    )
    assert median_rate >= REQUIRED_CELL_UPDATES_PER_SECOND
