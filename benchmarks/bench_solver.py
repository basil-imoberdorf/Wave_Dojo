"""Throughput of a solver on a realistic Scene (WP1.5, WP1.6, WP3.2, SPEC §8).

For each grid size it builds a Scene whose padded grid (visible Scene plus Sponge Layers at all
four absorbing Edges) is exactly size × size cells, with a Lens, a Curved Mirror, a prism and an
absorbing stop, and the same Scene without the stop. With an absorbing Material Taichi's kernel
reads a damping field, without one it doesn't (WP1.13). For each it rasterizes the Scene, then
reports:

- the solver throughput in G cell-updates/s (all padded cells count, because all are updated),
  over several runs, with the median,
- the time to create a solver (allocation plus kernel compilation, first steps included), and to
  load a Medium into it again,
- the time of save_state and set_state (one Checkpoint saved and loaded),
- the same throughput with Sources active at every step (a focused Continuous Wave Gaussian
  Beam across 60% of the Scene's height and a Continuous Wave Point Source), and the time to
  load them (rasterize, upload, and the first call that compiles the kernel with Sources).

SPEC §8 has the targets and earlier results. Run one solver at a time, on an idle GPU.

Usage:
    uv run python benchmarks/bench_solver.py [--solver cuda] [--sizes 1024 2048 4096]
        [--steps 1020] [--runs 5] [--stops absorbing none]

Arguments:
    --solver the solver to measure: "cuda" (default) or "taichi"
    --sizes  padded grid edge lengths in cells (int), default 1024 2048 4096
    --steps  timed steps per run (int, even: the Intensity is updated every second step. The
             CudaSolver takes 6 at a time), default 1020
    --runs   timed runs per size (int), default 5
    --stops  which Scenes to run: with the absorbing stop ("absorbing"), without ("none"),
             default both
"""

import argparse
import statistics
import time

import numpy as np

from wave_dojo.model import (
    AbsorbingMaterial,
    BasicShape,
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    GaussianBeam,
    Lens,
    LibraryMaterial,
    PointSource,
    Polygon,
    Pose,
    Rectangle,
    Scene,
    Source,
)
from wave_dojo.raster import grid_layout, rasterize
from wave_dojo.solver import Medium, Solver, SolverState

CELLS_PER_WAVELENGTH = 10  # [-] vacuum, the default (SPEC §3.3), Sponge Layer of 40 cells
CELL_SIZE = 50e-9  # [m]
DESIGN_WAVELENGTH = CELLS_PER_WAVELENGTH * CELL_SIZE  # [m] 500 nm
WARM_UP_TIME = 0.5  # [s] before each series of runs


def benchmark_scene(padded_cells: int, absorbing_stop: bool = True) -> Scene:
    """A typical setup whose padded grid is padded_cells × padded_cells, with or without an
    absorbing stop."""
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
        ][: None if absorbing_stop else -1],
    )
    assert grid_layout(scene).padded_shape == (padded_cells, padded_cells)
    return scene


def benchmark_sources(scene: Scene) -> list[Source]:
    """Two Continuous Wave Sources, active at every step."""
    size = scene.width  # [m]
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


def load_solver_class(name: str) -> type[Solver]:
    """The solver to measure, ready to use. Only its own GPU library is started."""
    if name == "taichi":
        from wave_dojo.solver.taichi_solver import TaichiSolver, initialize_taichi

        initialize_taichi()
        return TaichiSolver
    from wave_dojo.solver.cuda_solver import CudaSolver

    return CudaSolver


def measure_rates(solver: Solver, steps: int, runs: int) -> list[float]:
    """Cell-updates per second [1/s] of each run, after a warm-up that lets the GPU's clock rise."""
    start = time.perf_counter()  # [s]
    while time.perf_counter() - start < WARM_UP_TIME:
        solver.step(120)
        solver.synchronize()
    rates = []
    for _ in range(runs):
        start = time.perf_counter()  # [s]
        solver.step(steps)
        solver.synchronize()
        rates.append(solver.shape[0] * solver.shape[1] * steps / (time.perf_counter() - start))
    return rates


def report_rates(label: str, rates: list[float], padded_cells: int) -> None:
    print(
        f"        {label}: median {statistics.median(rates) / 1e9:5.2f} G cell-updates/s "
        f"(runs {', '.join(f'{rate / 1e9:.2f}' for rate in rates)}), "
        f"{statistics.median(rates) / padded_cells**2:7.0f} steps/s"
    )


def initial_state(medium: Medium) -> SolverState:
    """A Gaussian bump near the left, zero in reflective cells. The Intensity is non-zero
    everywhere, so the active region (WP1.12) is the whole grid and every cell is computed."""
    cells_x, cells_y = medium.shape
    ix = np.arange(cells_x)[:, None]
    iy = np.arange(cells_y)[None, :]
    bump = np.exp(-((ix - cells_x / 8) ** 2 + (iy - cells_y / 2) ** 2) / (2 * 5.0**2))
    field = (bump * ~medium.reflective_mask).astype(np.float32)
    return SolverState(
        step_number=0, field=field, previous_field=field, intensity=np.full_like(field, 1e-20)
    )


def benchmark_size(
    solver_class: type[Solver], padded_cells: int, steps: int, runs: int, absorbing_stop: bool
) -> None:
    start = time.perf_counter()  # [s]
    scene = benchmark_scene(padded_cells, absorbing_stop)
    medium = Medium.from_rasterized(rasterize(scene), DESIGN_WAVELENGTH)
    assert medium.has_absorbing_material == absorbing_stop
    rasterize_time = time.perf_counter() - start  # [s]

    start = time.perf_counter()
    solver = solver_class(medium)
    state = initial_state(medium)
    solver.set_state(state)
    solver.step(2)  # Taichi compiles both ping-pong instances of the step kernel
    solver.get_state()
    setup_time = time.perf_counter() - start  # [s]

    load_times = []
    for _ in range(5):
        start = time.perf_counter()
        solver.load_medium(medium)
        solver.synchronize()
        load_times.append(time.perf_counter() - start)
    solver.set_state(state)

    rates = measure_rates(solver, steps, runs)

    save_times = []
    set_times = []
    for _ in range(5):
        start = time.perf_counter()
        checkpoint = solver.save_state()
        solver.synchronize()
        save_times.append(time.perf_counter() - start)
        start = time.perf_counter()
        solver.set_state(checkpoint)
        solver.synchronize()
        set_times.append(time.perf_counter() - start)
        checkpoint.free()

    start = time.perf_counter()
    sources = benchmark_sources(scene)
    solver.load_sources(sources, DESIGN_WAVELENGTH)
    load_sources_time = time.perf_counter() - start  # [s]
    entry_count = sum(source.cell_count for source in solver.sources)  # [-]
    start = time.perf_counter()
    solver.step(2)  # Taichi compiles both ping-pong instances of the kernel with Sources
    solver.synchronize()
    compile_time = time.perf_counter() - start  # [s]
    source_rates = measure_rates(solver, steps, runs)
    solver.close()

    stop = "absorbing stop" if absorbing_stop else "no absorbing Material"
    print(f"{padded_cells:>5}² padded ({padded_cells - 160}² visible), {stop}:")
    report_rates("no Sources  ", rates, padded_cells)
    report_rates("with Sources", source_rates, padded_cells)
    print(
        f"        rasterize {rasterize_time:.2f} s, first solver (allocate, compile, first steps) "
        f"{setup_time:.2f} s"
    )
    print(
        f"        load_medium {statistics.median(load_times) * 1e3:.1f} ms, "
        f"save_state {statistics.median(save_times) * 1e3:.1f} ms, "
        f"set_state {statistics.median(set_times) * 1e3:.1f} ms"
    )
    print(
        f"        load_sources ({entry_count} Source cells) {load_sources_time * 1e3:.0f} ms, "
        f"first steps with Sources (compile) {compile_time:.2f} s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--solver", choices=["cuda", "taichi"], default="cuda")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--steps", type=int, default=1020)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--stops", nargs="+", choices=["absorbing", "none"], default=["absorbing", "none"]
    )
    arguments = parser.parse_args()

    solver_class = load_solver_class(arguments.solver)
    print(solver_class.__name__)
    for padded_cells in arguments.sizes:
        for stop in arguments.stops:
            benchmark_size(
                solver_class, padded_cells, arguments.steps, arguments.runs, stop == "absorbing"
            )


if __name__ == "__main__":
    main()
