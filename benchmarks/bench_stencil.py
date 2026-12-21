"""Throughput baseline for the bare leapfrog stencil (WP1.1).

Runs the constant-coefficient 5-point leapfrog step from reference/wave_taichi.py on square
grids and reports steps per second and cell updates per second. This is the upper bound
that the full solver (with refractive index, damping and Sources) is compared against in
WP1.5; SPEC §8 targets at least 12 G cell-updates/s at 2048² for the full solver. Taichi starts
with the solver's settings (WP1.16); with Taichi's own, 4096² runs at about 25 G/s instead of 32.

Usage:
    uv run python benchmarks/bench_stencil.py [--sizes 2048 4096] [--steps 1000]

Arguments:
    --sizes  grid edge lengths in cells (int), default 2048 4096
    --steps  timed steps per size (int, even), default 1000
"""

import argparse
import time

import taichi as ti

from wave_dojo.solver.taichi_solver import initialize_taichi

COURANT_SQUARED = 0.25  # [-] (c*dt/dx)^2 per axis, the reference scripts' value; stable below 0.5


def benchmark_grid(n_cells: int, n_steps: int) -> tuple[float, float]:
    """Time n_steps leapfrog steps on an n_cells x n_cells grid.

    Returns (steps per second [1/s], cell updates per second [1/s]).
    """
    field_now = ti.field(ti.f32, shape=(n_cells, n_cells))  # u^n
    field_previous = ti.field(ti.f32, shape=(n_cells, n_cells))  # u^{n-1}, overwritten with u^{n+1}

    @ti.kernel
    def step(u: ti.template(), u_previous: ti.template()):
        for i, j in ti.ndrange((1, n_cells - 1), (1, n_cells - 1)):
            u_center = u[i, j]
            u_previous[i, j] = (
                2.0 * u_center
                - u_previous[i, j]
                + COURANT_SQUARED
                * (u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - 4.0 * u_center)
            )

    @ti.kernel
    def initialize_gaussian(u: ti.template()):
        for i, j in u:
            distance_squared = (i - n_cells / 2) ** 2 + (j - n_cells / 2) ** 2  # [cells^2]
            u[i, j] = ti.exp(-distance_squared / 200.0)

    initialize_gaussian(field_now)
    for _ in range(20):  # warm-up: triggers JIT compilation of both template instances
        step(field_now, field_previous)
        step(field_previous, field_now)
    ti.sync()

    start_time = time.perf_counter()  # [s]
    for _ in range(n_steps // 2):
        step(field_now, field_previous)  # field_previous <- u^{n+1}
        step(field_previous, field_now)  # field_now      <- u^{n+2}
    ti.sync()
    elapsed_time = time.perf_counter() - start_time  # [s]

    steps_per_second = n_steps / elapsed_time  # [1/s]
    cell_updates_per_second = (n_cells - 2) ** 2 * steps_per_second  # [1/s] interior cells only
    return steps_per_second, cell_updates_per_second


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--steps", type=int, default=1000)
    arguments = parser.parse_args()
    if arguments.steps % 2:
        parser.error("--steps must be even (steps run in pairs)")

    arch = initialize_taichi()
    taichi_version = ".".join(str(part) for part in ti.__version__)
    print(f"Taichi {taichi_version}, backend: {arch}")
    for n_cells in arguments.sizes:
        steps_per_second, cell_updates_per_second = benchmark_grid(n_cells, arguments.steps)
        print(
            f"{n_cells:>5}x{n_cells:<5}: {steps_per_second:8.0f} steps/s, "
            f"{cell_updates_per_second / 1e9:6.2f} G cell-updates/s"
        )


if __name__ == "__main__":
    main()
