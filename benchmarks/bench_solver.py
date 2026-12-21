"""Throughput of the full TaichiSolver on a realistic Scene (WP1.5, SPEC §8).

For each grid size it builds a Scene whose padded grid (visible Scene plus Sponge Layers at all
four absorbing Edges) is exactly size × size cells, with a Lens, a Curved Mirror, a prism and an
absorbing stop. It rasterizes the Scene, then reports:

- the solver throughput in G cell-updates/s (all padded cells count, because all are updated),
  over several runs, with the median,
- the time to create a solver (allocation plus kernel compilation, first steps included),
- the time of get_state and set_state (one Checkpoint save and load, for WP1.8's seek budget).

SPEC §8 targets at least 12 G cell-updates/s at 2048². The bare stencil (bench_stencil.py)
measured about 29.

Usage:
    uv run python benchmarks/bench_solver.py [--sizes 2048 4096] [--steps 1000] [--runs 5]

Arguments:
    --sizes  padded grid edge lengths in cells (int), default 2048 4096
    --steps  timed steps per run (int), default 1000
    --runs   timed runs per size (int), default 5
"""

import argparse
import statistics
import time

import numpy as np
import taichi as ti

from wave_dojo.model import (
    AbsorbingMaterial,
    BasicShape,
    CurvedMirror,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    Lens,
    LibraryMaterial,
    Polygon,
    Pose,
    Rectangle,
    Scene,
)
from wave_dojo.raster import grid_layout, rasterize
from wave_dojo.solver import Medium, SolverState
from wave_dojo.solver.taichi_solver import TaichiSolver, initialize_taichi

CELLS_PER_WAVELENGTH = 20  # [-] vacuum, gives a Sponge Layer of 80 cells
CELL_SIZE = 25e-9  # [m]
DESIGN_WAVELENGTH = CELLS_PER_WAVELENGTH * CELL_SIZE  # [m] 500 nm


def benchmark_scene(padded_cells: int) -> Scene:
    """A typical setup whose padded grid is padded_cells × padded_cells."""
    sponge_cells = 4 * CELLS_PER_WAVELENGTH  # [-]
    visible_cells = padded_cells - 2 * sponge_cells  # [-]
    size = visible_cells * CELL_SIZE  # [m]
    centre_y = size / 2  # [m]
    scene = Scene(
        width=size,
        height=size,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=[
            Lens(
                pose=Pose(x=0.3 * size, y=centre_y),
                radius_1=0.5 * size,
                radius_2=-0.5 * size,
                centre_thickness=0.1 * size,
                clear_aperture=0.4 * size,
                material=LibraryMaterial(name="N-BK7"),
            ),
            CurvedMirror(
                pose=Pose(x=0.9 * size, y=centre_y),
                radius=-0.8 * size,
                clear_aperture=0.5 * size,
                thickness=0.01 * size,
            ),
            BasicShape(
                pose=Pose(x=0.6 * size, y=0.2 * size, angle=0.3),
                geometry=Polygon(
                    vertices=[
                        (-0.08 * size, -0.06 * size),
                        (0.08 * size, -0.06 * size),
                        (0.0, 0.08 * size),
                    ]
                ),
                material=CustomIndexMaterial(refractive_index=1.7),
            ),
            BasicShape(
                pose=Pose(x=0.6 * size, y=0.8 * size),
                geometry=Rectangle(width=0.02 * size, height=0.2 * size),
                material=AbsorbingMaterial(damping=1e14),
            ),
        ],
    )
    assert grid_layout(scene).padded_shape == (padded_cells, padded_cells)
    return scene


def initial_state(medium: Medium) -> SolverState:
    """A Gaussian bump near the left, zero in reflective cells."""
    cells_x, cells_y = medium.shape
    ix = np.arange(cells_x)[:, None]
    iy = np.arange(cells_y)[None, :]
    bump = np.exp(-((ix - cells_x / 8) ** 2 + (iy - cells_y / 2) ** 2) / (2 * 5.0**2))
    field = (bump * ~medium.reflective_mask).astype(np.float32)
    return SolverState(
        step_number=0, field=field, previous_field=field, intensity=np.zeros_like(field)
    )


def benchmark_size(padded_cells: int, steps: int, runs: int) -> None:
    start = time.perf_counter()  # [s]
    scene = benchmark_scene(padded_cells)
    medium = Medium.from_rasterized(rasterize(scene), DESIGN_WAVELENGTH)
    rasterize_time = time.perf_counter() - start  # [s]

    start = time.perf_counter()
    solver = TaichiSolver(medium)
    state = initial_state(medium)
    solver.set_state(state)
    solver.step(2)  # compiles both ping-pong instances of the step kernel
    solver.get_state()
    ti.sync()
    setup_time = time.perf_counter() - start  # [s]

    rates = []
    for _ in range(runs):
        start = time.perf_counter()
        solver.step(steps)
        ti.sync()
        rates.append(medium.shape[0] * medium.shape[1] * steps / (time.perf_counter() - start))

    get_times = []
    set_times = []
    for _ in range(5):
        start = time.perf_counter()
        checkpoint = solver.get_state()
        get_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        solver.set_state(checkpoint)
        ti.sync()
        set_times.append(time.perf_counter() - start)
    solver.close()

    print(
        f"{padded_cells:>5}² padded ({padded_cells - 160}² visible): "
        f"median {statistics.median(rates) / 1e9:5.2f} G cell-updates/s "
        f"(runs {', '.join(f'{rate / 1e9:.2f}' for rate in rates)}), "
        f"{statistics.median(rates) / padded_cells**2:7.0f} steps/s"
    )
    print(
        f"        rasterize {rasterize_time:.2f} s, first solver (allocate, compile, first steps) "
        f"{setup_time:.2f} s, get_state {statistics.median(get_times) * 1e3:.0f} ms, "
        f"set_state {statistics.median(set_times) * 1e3:.0f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--runs", type=int, default=5)
    arguments = parser.parse_args()

    arch = initialize_taichi()
    taichi_version = ".".join(str(part) for part in ti.__version__)
    print(f"Taichi {taichi_version}, backend: {arch}")
    for padded_cells in arguments.sizes:
        benchmark_size(padded_cells, arguments.steps, arguments.runs)


if __name__ == "__main__":
    main()
