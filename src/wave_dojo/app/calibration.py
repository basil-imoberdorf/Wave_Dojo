"""Machine calibration: how fast this machine runs the solver, measured once and cached
(SPEC §4.2).

The Precompute time and seek time estimates, and the shortest worthwhile Checkpoint interval,
come from a few measured numbers (``MachineCalibration``). They follow from how the ``CudaSolver``
works:

- **A launch** advances the waves by up to 6 steps and works on whole tiles of 40 × 72 cells
  (``solver/cuda_solver.py``). On the GPU it takes a fixed time plus a time per tile, whatever is in
  the tiles, and a launch of fewer steps counts as a full one. The CPU queues the launches while the
  GPU works, so on a small grid or a small active region the CPU can be the slower of the two. Then
  a launch takes what a launch on a tiny grid takes.
- **Setting up a Scene** (rasterizing it, making the Medium, copying it to the GPU, and preparing
  the Sources) takes a fixed time plus a time per cell. Every further run, for light of another
  wavelength (ADR 0008), adds a time of the same form. It is about half of the first, because one
  pass of the rasterizer does all runs. Everything else takes as long for each run.
- **Saving a Checkpoint** (``save_state``) too: a fixed time plus a time per byte. Getting the
  memory for it takes most of that. Loading one (``set_state``) is only a copy within GPU memory.

A fixed part and a part that grows need two sizes, so the same Scene is measured at 1024² and at
2048² visible cells. The time per tile depends a little on how the grid divides into tiles: on 28
grids from 1000² to 6500² it was between 0.37 and 0.41 µs, mostly 0.38 (WP3.4).

**The launches are timed without Sources and with every cell active.** What is in the cells makes no
difference, nor does an absorbing Material. But Sources do: at 2208² a launch takes 652 µs without
any, 640 to 660 µs in the example Projects, and only 600 to 620 µs with a long focused Gaussian
Beam (WP3.4). Probably the tiles with Source cells take longer, and so keep the others from all
reading the memory at the same moment. The slower number is the typical one.

``measure_machine`` needs the GPU. The rest of this module is pure Python: the dataclass and its
JSON cache, keyed by the names of the GPU and of the machine. A cache from another machine, GPU or
``CALIBRATION_VERSION`` is ignored.
"""

import json
import math
import platform
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from wave_dojo.app.checkpoints import CHECKPOINT_BYTES_PER_CELL
from wave_dojo.app.user_settings import default_user_folder
from wave_dojo.solver.cuda_kernels import STEPS_PER_LAUNCH
from wave_dojo.solver.tile_sources import tile_count

CALIBRATION_VERSION = 9  # [-] bump when the measurement or the solver changes in speed
# [-] padded edges of the two grids, the large one first: 2048² and 1024² visible cells and the
# Sponge Layers of 40 cells
CALIBRATION_GRIDS = (2208, 1104)
LAUNCH_GRID_CELLS = 64  # [-] edge of the tiny grid that measures the launch cost
_WARM_UP_TIME = 0.4  # [s] of stepping before the first measurement, so that the GPU's clocks rise
_TIMED_RUN_DURATION = 0.08  # [s] wall-clock time of each timed stepping run
_TIMED_RUNS = 3  # [-]


@dataclass(frozen=True, kw_only=True)
class MachineCalibration:
    """Measured speeds of this machine, and the time models built on them (module docstring)."""

    tile_time: float  # [s] per tile of a launch
    launch_overhead: float  # [s] of a launch, whatever its number of tiles
    minimum_launch_time: float  # [s] of a launch on a tiny grid, where the CPU sets the pace
    scene_setup_overhead: float  # [s] to set up a Scene with one run, whatever its size
    scene_setup_rate: float  # [1/s] cells per second beyond that
    further_run_setup_overhead: float  # [s] that each further run adds, whatever its size
    further_run_setup_rate: float  # [1/s] cells per second beyond that
    checkpoint_save_overhead: float  # [s] to save a Checkpoint, whatever its size
    checkpoint_save_rate: float  # [byte/s] beyond that
    checkpoint_load_rate: float  # [byte/s] set_state
    backend: str  # the GPU's name (``cuda_driver.device_name``)
    machine: str  # platform.node()
    calibration_version: int = CALIBRATION_VERSION

    def launch_times(self, tile_counts: np.ndarray) -> np.ndarray:
        """Wall-clock time [s] of launches of up to ``STEPS_PER_LAUNCH`` steps that work on so many
        tiles [-] each."""
        return np.maximum(
            self.minimum_launch_time, self.launch_overhead + self.tile_time * tile_counts
        )

    def launch_time(self, shape: tuple[int, int]) -> float:
        """Wall-clock time [s] of a launch on a grid of a shape [cells], all of it active."""
        return float(self.launch_times(np.array(tile_count(shape))))

    def checkpoint_save_time(self, cell_count: int) -> float:
        """Time [s] to save one Checkpoint of cell_count cells."""
        size = CHECKPOINT_BYTES_PER_CELL * cell_count  # [byte]
        return self.checkpoint_save_overhead + size / self.checkpoint_save_rate

    def checkpoint_load_time(self, cell_count: int) -> float:
        """Time [s] to load one Checkpoint of cell_count cells."""
        return CHECKPOINT_BYTES_PER_CELL * cell_count / self.checkpoint_load_rate

    def scene_setup_time(self, cell_count: int, run_count: int = 1) -> float:
        """Time [s] to set up a typical Scene of cell_count cells, warm: rasterize it, and load the
        Medium and the Sources of each run [-] onto the GPU. Rasterizing Scenes with large covered
        areas takes up to about 1.5× longer (WP1.11). The first call in a process takes about 0.5 s
        more unless ``prepare_rasterizer`` ran (the worker runs it)."""
        first = self.scene_setup_overhead + cell_count / self.scene_setup_rate  # [s]
        further = self.further_run_setup_overhead + cell_count / self.further_run_setup_rate  # [s]
        return first + (run_count - 1) * further


def current_machine() -> str:
    """The name the cache is keyed by."""
    return platform.node()


def default_calibration_path() -> Path:
    """Where the calibration is cached: the user's local application folder."""
    return default_user_folder() / "machine_calibration.json"


def load_calibration(path: Path, backend: str) -> MachineCalibration | None:
    """The cached calibration for this machine and GPU, or None if there is none
    or it doesn't match (other machine, backend or calibration version, or unreadable)."""
    try:
        calibration = MachineCalibration(**json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None
    if (
        calibration.calibration_version != CALIBRATION_VERSION
        or calibration.backend != backend
        or calibration.machine != current_machine()
    ):
        return None
    return calibration


def save_calibration(calibration: MachineCalibration, path: Path) -> None:
    """Write the calibration as JSON, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(calibration), indent=2), encoding="utf-8")


# ============================================
# MEASUREMENT (needs the GPU)
# ============================================


def calibration_project(grid_cells: int = CALIBRATION_GRIDS[0], periods: float = 100.0):
    """A typical Project: Lens, Curved Mirror, prism, absorbing stop, absorbing Edges, and a focused
    Continuous Wave Gaussian Beam active at every step.

    Args:
        grid_cells: edge of the square grid [-], with 80 cells for the Sponge Layers.
        periods: simulated duration [Periods].
    """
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
        Polygon,
        Pose,
        Project,
        Rectangle,
        Scene,
        SimulationSettings,
        Source,
    )

    cell_size = 50e-9  # [m] λ = 500 nm, inside N-BK7's range
    design_wavelength = 10 * cell_size  # [m] 10 cells per wavelength, Sponge Layer 40 cells
    size = (grid_cells - 2 * 40) * cell_size  # [m] visible width and height
    centre_y = size / 2  # [m]
    scene = Scene(
        width=size,
        height=size,
        cell_size=cell_size,
        design_wavelength=design_wavelength,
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
                        (0, 0.08 * size),
                    ]
                ),
                material=CustomIndexMaterial(refractive_index=1.6),  # 6.25 cells per wavelength
            ),
            BasicShape(
                pose=Pose(x=0.6 * size, y=0.8 * size),
                geometry=Rectangle(width=0.02 * size, height=0.2 * size),
                material=AbsorbingMaterial(damping=1e14),
            ),
        ],
        sources=[
            Source(
                pose=Pose(x=0.05 * size, y=centre_y),
                amplitude=1.0,
                shape=GaussianBeam(waist=0.15 * size, focus_distance=0.5 * size),
                time_signal=ContinuousWave.with_default_ramp(design_wavelength),
            )
        ],
    )
    period = design_wavelength / 299_792_458.0  # [s]
    return Project(scene=scene, simulation=SimulationSettings(duration=periods * period))


def _activate_every_cell(solver) -> None:
    """Give every cell a non-zero Intensity, so the solver's active region (WP1.12) covers the
    whole grid and a timed launch computes all of it."""
    from wave_dojo.solver import SolverState

    at_rest = SolverState.zeros(solver.shape)
    solver.set_state(
        SolverState(
            step_number=0,
            field=at_rest.field,
            previous_field=at_rest.previous_field,
            intensity=np.full(solver.shape, 1e-20, dtype=np.float32),  # [u²] negligible
        )
    )


def _elapsed_time(solver, action: Callable[[], object]) -> float:
    """Wall-clock time [s] of an action, until the GPU has finished it."""
    solver.synchronize()
    start = time.perf_counter()  # [s]
    action()
    solver.synchronize()
    return time.perf_counter() - start


def _median_time(solver, action: Callable[[], object], repeats: int = 3) -> float:
    """Median of ``_elapsed_time`` [s]."""
    return statistics.median(_elapsed_time(solver, action) for _ in range(repeats))


def _measured_launch_time(solver) -> float:
    """Wall-clock time [s] of a full launch in a long row of them, as in a Precompute, which waits
    for the GPU only every 25 ms."""

    def run(launches: int) -> float:
        return _elapsed_time(solver, lambda: solver.step(launches * STEPS_PER_LAUNCH))

    launches = 20  # [-]
    launches = max(1, math.ceil(launches * _TIMED_RUN_DURATION / run(launches)))
    return statistics.median(run(launches) for _ in range(_TIMED_RUNS)) / launches


@dataclass(frozen=True, kw_only=True)
class _GridTimes:
    """What ``_measure_grid`` found on one grid."""

    cell_count: int  # [-]
    tile_count: int  # [-]
    setup_time: float  # [s] with one run
    further_run_setup_time: float  # [s] that a second run adds
    launch_time: float  # [s]
    save_time: float  # [s]
    load_time: float  # [s]


def _measure_grid(group, scene) -> _GridTimes:
    """Set up a Scene on the group's solvers, with one run and with two. Then step one solver with
    every cell active, and save and load Checkpoints of it."""
    from wave_dojo.app.wavelength_runs import load_runs, rasterize_runs

    def set_up(some_scene) -> None:
        load_runs(group, some_scene, rasterize_runs(some_scene))

    lamp = scene.sources[0]
    longer = 1.1 * scene.design_wavelength  # [m] any other wavelength
    two_colours = replace(scene, sources=(lamp, replace(lamp, wavelength=longer)))
    set_up(two_colours)  # the times are those on a grid that is there already
    both = _median_time(group, lambda: set_up(two_colours))  # [s]
    set_up(scene)
    setup_time = _median_time(group, lambda: set_up(scene))  # [s]
    (solver,) = group.solvers
    solver.load_sources([], scene.design_wavelength)
    _activate_every_cell(solver)
    launch_time = _measured_launch_time(solver)  # [s]
    checkpoints = []
    try:
        # five, because one in a few takes twice as long (WP3.4)
        save_time = _median_time(
            solver, lambda: checkpoints.append(solver.save_state()), repeats=5
        )  # [s]
        load_time = _median_time(solver, lambda: solver.set_state(checkpoints[0]))  # [s]
    finally:
        for checkpoint in checkpoints:
            checkpoint.free()
    return _GridTimes(
        cell_count=solver.shape[0] * solver.shape[1],
        tile_count=tile_count(solver.shape),
        setup_time=setup_time,
        further_run_setup_time=max(both - setup_time, 1e-6),
        launch_time=launch_time,
        save_time=save_time,
        load_time=load_time,
    )


def _measured_minimum_launch_time(solver_factory, scene) -> float:
    """Wall-clock time [s] of a launch on a tiny grid of vacuum with a Point Source."""
    from wave_dojo.model import ContinuousWave, PointSource, Pose, Source
    from wave_dojo.solver import Medium

    shape = (LAUNCH_GRID_CELLS, LAUNCH_GRID_CELLS)
    coefficient = np.ones(shape, dtype=np.float32)
    coefficient[[0, -1], :] = 0.0  # reflective outer rows, as the rasterizer guarantees
    coefficient[:, [0, -1]] = 0.0
    medium = Medium(
        coefficient=coefficient,
        damping=np.zeros(shape, dtype=np.float32),
        cell_size=scene.cell_size,
        intensity_time_constant=1e-14,  # [s] makes no difference
    )
    centre = LAUNCH_GRID_CELLS / 2 * scene.cell_size  # [m]
    source = Source(
        pose=Pose(x=centre, y=centre),
        amplitude=1.0,
        shape=PointSource(),
        time_signal=ContinuousWave.with_default_ramp(scene.design_wavelength),
    )
    with solver_factory(medium) as solver:
        solver.load_sources([source], scene.design_wavelength)
        return _measured_launch_time(solver)


def fixed_and_growing(
    small: tuple[float, float], large: tuple[float, float]
) -> tuple[float, float]:
    """Split a time that was measured at two sizes into a fixed part [s] and one per unit of size
    [s/unit].

    Args:
        small, large: (size, time [s]) each.

    Neither part comes out negative, which two inaccurate times could otherwise give: then the
    whole time grows with the size, as measured at the large one."""
    (small_size, small_time), (large_size, large_time) = small, large
    growth = (large_time - small_time) / (large_size - small_size)  # [s/unit]
    fixed = small_time - growth * small_size  # [s]
    if growth <= 0.0 or fixed < 0.0:
        return 0.0, large_time / large_size
    return fixed, growth


def measure_machine(backend: str, solver_factory=None) -> MachineCalibration:
    """Measure this machine, in about 2 s.

    Args:
        backend: the name of the GPU, which the result is cached under.
        solver_factory: makes a Solver from a Medium; default ``CudaSolver``.
    """
    from wave_dojo.app.wavelength_runs import load_runs, rasterize_runs
    from wave_dojo.solver import SolverGroup

    if solver_factory is None:
        from wave_dojo.solver.cuda_solver import CudaSolver as solver_factory

    scenes = [calibration_project(grid_cells).scene for grid_cells in CALIBRATION_GRIDS]
    first = scenes[0]
    with SolverGroup(solver_factory) as group:
        load_runs(group, first, rasterize_runs(first))
        _activate_every_cell(group.solvers[0])
        start = time.perf_counter()  # [s]
        while time.perf_counter() - start < _WARM_UP_TIME:
            group.step(20 * STEPS_PER_LAUNCH)
            group.synchronize()
        large, small = (_measure_grid(group, scene) for scene in scenes)

    launch_overhead, tile_time = fixed_and_growing(
        (small.tile_count, small.launch_time), (large.tile_count, large.launch_time)
    )  # [s], [s]
    setup_overhead, setup_time_per_cell = fixed_and_growing(
        (small.cell_count, small.setup_time), (large.cell_count, large.setup_time)
    )  # [s], [s]
    further_overhead, further_time_per_cell = fixed_and_growing(
        (small.cell_count, small.further_run_setup_time),
        (large.cell_count, large.further_run_setup_time),
    )  # [s], [s]
    save_overhead, save_time_per_byte = fixed_and_growing(
        (CHECKPOINT_BYTES_PER_CELL * small.cell_count, small.save_time),
        (CHECKPOINT_BYTES_PER_CELL * large.cell_count, large.save_time),
    )  # [s], [s/byte]
    return MachineCalibration(
        tile_time=tile_time,
        launch_overhead=launch_overhead,
        minimum_launch_time=_measured_minimum_launch_time(solver_factory, first),
        scene_setup_overhead=setup_overhead,
        scene_setup_rate=1.0 / setup_time_per_cell,
        further_run_setup_overhead=further_overhead,
        further_run_setup_rate=1.0 / further_time_per_cell,
        checkpoint_save_overhead=save_overhead,
        checkpoint_save_rate=1.0 / save_time_per_byte,
        checkpoint_load_rate=CHECKPOINT_BYTES_PER_CELL * large.cell_count / large.load_time,
        backend=backend,
        machine=current_machine(),
    )
