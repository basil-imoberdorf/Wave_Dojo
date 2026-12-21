"""Solver throughput with the full medium at 2048² (SPEC §8, WP1.5 acceptance).

Marked ``performance``: deselect with ``-m "not performance"`` when the GPU is busy with
something else. ``benchmarks/bench_solver.py`` gives the detailed numbers.
"""

import statistics
import time

import numpy as np
import pytest
import taichi as ti

from wave_dojo.solver import Medium, SolverState
from wave_dojo.solver.taichi_solver import TaichiSolver

GRID_CELLS = 2048  # [-] per axis
TIMED_STEPS = 500  # [-] per run
RUNS = 3  # [-] the median is compared, as WP1.1 recommends
REQUIRED_CELL_UPDATES_PER_SECOND = 12e9  # [1/s] SPEC §8


@pytest.mark.performance
def test_full_medium_reaches_12_g_cell_updates_per_second_at_2048(taichi_gpu):
    shape = (GRID_CELLS, GRID_CELLS)
    generator = np.random.default_rng(0)
    coefficient = generator.uniform(0.3, 1.0, shape)  # [-] every cell reads its own 1/n²
    coefficient[[0, -1], :] = 0.0  # reflective outer rows, as the rasterizer makes them
    coefficient[:, [0, -1]] = 0.0
    damping = np.zeros(shape)  # [1/s]
    damping[:, -160:] = 1e14  # a damped band (the kernel has no branch, values don't matter)
    damping[coefficient == 0] = 0.0
    medium = Medium(
        coefficient=coefficient, damping=damping, cell_size=50e-9, intensity_time_constant=6.7e-15
    )
    with TaichiSolver(medium) as solver:
        state = SolverState.zeros(shape)
        field = state.field.copy()
        field[1000:1048, 1000:1048] = 1.0
        solver.set_state(
            SolverState(step_number=0, field=field, previous_field=field, intensity=state.intensity)
        )
        solver.step(300)  # compile both ping-pong instances and let the GPU clocks ramp up
        ti.sync()
        rates = []
        for _ in range(RUNS):
            start = time.perf_counter()  # [s]
            solver.step(TIMED_STEPS)
            ti.sync()
            rates.append(GRID_CELLS**2 * TIMED_STEPS / (time.perf_counter() - start))  # [1/s]
    median_rate = statistics.median(rates)  # [1/s]
    print(f"full medium at 2048²: {[f'{rate / 1e9:.2f}' for rate in rates]} G cell-updates/s")
    assert median_rate >= REQUIRED_CELL_UPDATES_PER_SECOND
