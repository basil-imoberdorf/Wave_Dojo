"""Machine calibration: how fast this machine runs the solver, measured once and cached
(SPEC §4.2).

The Precompute time and seek time estimates, and the shortest worthwhile Checkpoint interval,
come from six measured numbers (``MachineCalibration``):

- the step throughput in cell-updates/s on a 2048² grid with the full medium and Sources, and
  every cell active: once with an absorbing Material, once without. Without one, the step
  kernel doesn't read the damping field and runs about 1.17× faster (WP1.13). The throughput is
  the same from 2048² to 4416² (WP1.16), so one grid size is enough,
- the shortest time per step, on a tiny grid with a Source. It is the launch cost, which limits
  small grids and small active regions,
- the speed of saving and loading a Checkpoint (``get_state``, ``set_state``) in bytes/s,
- the Scene set-up speed in cells/s, on a typical Scene, warm: rasterizing it (WP1.11), making
  the Medium and copying it to the GPU. The copy takes about three times as long as the
  rasterization (WP1.16).

``measure_machine`` takes about 7 s, most of it compiling kernels for its two grids. It needs
Taichi, so it must run on the thread that initialized Taichi. The rest of this module is pure
Python: the dataclass and its JSON cache, keyed by Taichi backend and machine name. A cache from
another machine, backend or ``CALIBRATION_VERSION`` is ignored.
"""

import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from wave_dojo.app.checkpoints import CHECKPOINT_BYTES_PER_CELL

CALIBRATION_VERSION = 6  # [-] bump when the measurement or the solver changes in speed
CALIBRATION_GRID_CELLS = 2048  # [-] padded edge of the calibration grid (SPEC §8 target size)
LAUNCH_GRID_CELLS = 64  # [-] edge of the tiny grid that measures the launch cost
_TIMED_RUN_DURATION = 0.3  # [s] wall-clock time of each timed stepping run
_TIMED_RUNS = 3  # [-]
_CHUNK_STEPS = 64  # [-] steps between synchronizations while timing


@dataclass(frozen=True, kw_only=True)
class MachineCalibration:
    """Measured speeds of this machine, and the time models built on them."""

    cell_update_rate: float  # [1/s] cell-updates per second on a 2048² grid, no absorbing Material
    absorbing_cell_update_rate: float  # [1/s] the same with an absorbing Material
    minimum_step_time: float  # [s] time per step on a tiny grid (launch cost)
    checkpoint_save_rate: float  # [byte/s] get_state
    checkpoint_load_rate: float  # [byte/s] set_state
    scene_setup_rate: float  # [1/s] cells per second to rasterize a Scene and load its Medium
    backend: str  # Taichi arch name, e.g. "cuda"
    machine: str  # platform.node()
    calibration_version: int = CALIBRATION_VERSION

    def update_rate(self, absorbing: bool = False) -> float:
        """Cell-updates per second [1/s] with or without an absorbing Material in the Scene."""
        return self.absorbing_cell_update_rate if absorbing else self.cell_update_rate

    def step_time(self, cell_count: int, absorbing: bool = False) -> float:
        """Wall-clock time [s] of one step that computes cell_count cells, averaged over a step
        that updates the Intensity and one that doesn't. Launches are queued, so the GPU time
        and the launch time overlap: the larger one counts."""
        return max(self.minimum_step_time, cell_count / self.update_rate(absorbing))

    def step_times(self, cell_counts: np.ndarray, absorbing: bool = False) -> np.ndarray:
        """``step_time`` [s] for an array of cell counts [-], one per step."""
        return np.maximum(self.minimum_step_time, cell_counts / self.update_rate(absorbing))

    def checkpoint_save_time(self, cell_count: int) -> float:
        """Time [s] to save one Checkpoint of cell_count cells."""
        return CHECKPOINT_BYTES_PER_CELL * cell_count / self.checkpoint_save_rate

    def checkpoint_load_time(self, cell_count: int) -> float:
        """Time [s] to load one Checkpoint of cell_count cells."""
        return CHECKPOINT_BYTES_PER_CELL * cell_count / self.checkpoint_load_rate

    def scene_setup_time(self, cell_count: int) -> float:
        """Time [s] to rasterize a typical Scene of cell_count cells and load its Medium onto the
        GPU, warm. Rasterizing Scenes with large covered areas takes up to about 1.5× longer
        (WP1.11). The first call in a process takes about 0.5 s more unless
        ``prepare_rasterizer`` ran (the worker runs it)."""
        return cell_count / self.scene_setup_rate


def current_machine() -> str:
    """The name the cache is keyed by."""
    return platform.node()


def default_calibration_path() -> Path:
    """Where the calibration is cached: the user's local cache folder."""
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        folder = Path(os.environ["LOCALAPPDATA"]) / "WaveDojo"
    else:
        folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "wave-dojo"
    return folder / "machine_calibration.json"


def load_calibration(path: Path, backend: str) -> MachineCalibration | None:
    """The cached calibration for this machine and Taichi backend, or None if there is none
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
# MEASUREMENT (needs Taichi, on the thread that initialized it)
# ============================================


def calibration_project():
    """A typical Project on a 2048² padded grid: Lens, Curved Mirror, prism, absorbing stop,
    absorbing Edges, and a focused Continuous Wave Gaussian Beam active at every step."""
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
    size = (CALIBRATION_GRID_CELLS - 2 * 40) * cell_size  # [m] visible width and height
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
    return Project(scene=scene, simulation=SimulationSettings(duration=100 * period))


def timed_step_rate(solver, run_duration: float = _TIMED_RUN_DURATION) -> float:
    """Steps per second [1/s] over about run_duration of chunked, synchronized stepping (the way
    a Precompute steps)."""
    steps = 0
    start = time.perf_counter()  # [s]
    while True:
        solver.step(_CHUNK_STEPS)
        solver.synchronize()
        steps += _CHUNK_STEPS
        elapsed = time.perf_counter() - start  # [s]
        if elapsed >= run_duration:
            return steps / elapsed


def _activate_every_cell(solver) -> None:
    """Give every cell a non-zero Intensity, so the solver's active region (WP1.12) covers the
    whole grid and a timed step computes all of it."""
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


def _median_time(action: Callable[[], object], repeats: int = 3) -> float:
    """Median wall-clock time [s] of an action."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def measure_machine(backend: str, solver_factory=None) -> MachineCalibration:
    """Measure this machine (about 7 s). Run it on the thread that initialized Taichi.

    Args:
        backend: the Taichi arch name the result is cached under, e.g. "cuda".
        solver_factory: makes a Solver from a Medium; default ``TaichiSolver``.
    """
    from wave_dojo.model import ContinuousWave, PointSource, Pose, Source
    from wave_dojo.raster import rasterize
    from wave_dojo.solver import Medium

    if solver_factory is None:
        from wave_dojo.solver.taichi_solver import TaichiSolver as solver_factory

    project = calibration_project()
    scene = project.scene
    medium = Medium.from_rasterized(rasterize(scene), scene.design_wavelength)
    cell_count = medium.shape[0] * medium.shape[1]  # [-]
    checkpoint_bytes = CHECKPOINT_BYTES_PER_CELL * cell_count  # [byte]

    with solver_factory(medium) as solver:
        step_rates = {}
        # the Scene has an absorbing stop. Without it (same grid, so no new memory) the kernel
        # doesn't read the damping field. The stop is last, so its state is the one saved
        for absorbing in (False, True):
            solver.load_medium(
                medium if absorbing else replace(medium, damping=np.zeros(medium.shape))
            )
            solver.load_sources(scene.sources, scene.design_wavelength)
            _activate_every_cell(solver)
            solver.step(4)  # compiles both ping-pong instances of the kernel with Sources
            solver.synchronize()
            step_rates[absorbing] = statistics.median(
                timed_step_rate(solver) for _ in range(_TIMED_RUNS)
            )
        state = solver.get_state()
        save_time = _median_time(solver.get_state)  # [s]

        def load() -> None:
            solver.set_state(state)
            solver.synchronize()

        load_time = _median_time(load)  # [s]

        def set_up_scene() -> None:
            solver.load_medium(Medium.from_rasterized(rasterize(scene), scene.design_wavelength))
            solver.synchronize()

        setup_time = _median_time(set_up_scene)  # [s] warm: every step ran once before

    shape = (LAUNCH_GRID_CELLS, LAUNCH_GRID_CELLS)
    coefficient = np.ones(shape, dtype=np.float32)
    coefficient[[0, -1], :] = 0.0  # reflective outer rows, as the rasterizer guarantees
    coefficient[:, [0, -1]] = 0.0
    tiny_medium = Medium(
        coefficient=coefficient,
        damping=np.zeros(shape, dtype=np.float32),
        cell_size=medium.cell_size,
        intensity_time_constant=medium.intensity_time_constant,
    )
    tiny_centre = LAUNCH_GRID_CELLS / 2 * medium.cell_size  # [m]
    tiny_source = Source(
        pose=Pose(x=tiny_centre, y=tiny_centre),
        amplitude=1.0,
        shape=PointSource(),
        time_signal=ContinuousWave.with_default_ramp(scene.design_wavelength),
    )  # a step with Sources takes one more GPU task, about 25 µs
    with solver_factory(tiny_medium) as tiny_solver:
        tiny_solver.load_sources([tiny_source], scene.design_wavelength)
        tiny_solver.step(4)
        tiny_solver.synchronize()
        tiny_step_rate = statistics.median(timed_step_rate(tiny_solver) for _ in range(_TIMED_RUNS))

    return MachineCalibration(
        cell_update_rate=step_rates[False] * cell_count,
        absorbing_cell_update_rate=step_rates[True] * cell_count,
        minimum_step_time=1.0 / tiny_step_rate,
        checkpoint_save_rate=checkpoint_bytes / save_time,
        checkpoint_load_rate=checkpoint_bytes / load_time,
        scene_setup_rate=cell_count / setup_time,
        backend=backend,
        machine=current_machine(),
    )
