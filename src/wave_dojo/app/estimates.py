"""Estimates shown before a Precompute, and the warnings that go with them (SPEC §3.3, §4.1, §4.2).

Pure Python and NumPy: everything here follows from the Project, without rasterizing or touching
the GPU.

- **GPU memory** of the solver: 22 bytes per cell in six arrays, and one block for everything
  small (``solver_gpu_memory``). Counted as CUDA hands it out, in blocks of 2 MiB (``gpu_memory``).
- **Checkpoint memory:** 12 bytes per cell per Checkpoint, in GPU memory too
  (``checkpoints.CheckpointPlan``). They get what the solver leaves of the memory limit
  (``gpu_memory.gpu_memory_limit``).
- **What the program takes in all** (``PrecomputeEstimate.total_gpu_memory``) is both, and the CUDA
  context. The images of the Frames are not included: they take 4 bytes per screen pixel.
- **Precompute time:** Scene set-up + the time of every launch + Checkpoints × time to save one,
  from the ``MachineCalibration``. A Precompute runs in launches of 6 steps from the start to the
  end, and only the last one may be shorter: Checkpoints and chunks consist of whole launches. The
  time of a launch follows from the tiles that the active region touches
  (``active_tiles_per_launch``), which are known in advance for a run from rest. It holds for a GPU
  at work. After 2 s without any its clocks are low, and a Precompute takes 0.2 to 0.4 s longer
  (SPEC §4.2).
- **Longest seek:** loading a Checkpoint plus the longest recompute from it. SPEC §4.1 warns
  above 0.5 s.
- **Cells per wavelength** in the densest Material, λ / (n_max dx), with λ the shortest vacuum
  wavelength in use and n_max at this λ. SPEC §3.3 warns below 6.
- **Several wavelengths** (ADR 0008): every wavelength that a Source emits is a run of its own, on
  the same grid and in step with the others. The memory of the solvers and of a Checkpoint, and the
  times of the launches, of saving and of loading are added up over the runs. Each has its own
  active region. Only the Scene is set up for all at once, where a further run takes less time than
  the first.
"""

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from wave_dojo.app.calibration import MachineCalibration
from wave_dojo.app.checkpoints import CheckpointPlan, plan_checkpoints
from wave_dojo.app.gpu_memory import (
    ASSUMED_MEMORY_LIMIT,
    CUDA_CONTEXT_MEMORY,
    allocated_memory,
    whole_blocks,
)
from wave_dojo.app.wavelength_runs import sources_by_wavelength
from wave_dojo.model import (
    EdgeKind,
    MaterialKind,
    PointSource,
    Project,
    Scene,
    Source,
)
from wave_dojo.raster import GridLayout, grid_layout
from wave_dojo.solver import stable_time_step
from wave_dojo.solver.active_region import CellBox, SourceCells, advanced_box
from wave_dojo.solver.cuda_kernels import (
    MAXIMUM_MATERIAL_VALUES,
    SOURCE_ENTRY,
    STEPS_PER_LAUNCH,
    TILE_SOURCE_CELL,
)
from wave_dojo.solver.sources import DIPOLE_REACH
from wave_dojo.solver.tile_sources import tile_count, touched_tiles

SEEK_TIME_LIMIT = 0.5  # [s] longest acceptable seek (SPEC §4.1, §8)
# A Precompute that takes less than this share of its estimate, without the set-up, shows that the
# calibration is too slow. Measured: at least 0.98 with a right one (21 Scenes of 100² to 4096²
# cells), 0.68 to 0.80 with one from a busy GPU (five examples)
DISPROVING_SHARE = 0.85  # [-]
SHORTEST_COMPARED_TIME = 0.07  # [s] estimates of shorter Precomputes were never compared
MINIMUM_CELLS_PER_WAVELENGTH = 6.0  # [-] below this the Scene warns (SPEC §3.3, ADR 0005)
# The longest wave that the Sponge Layer absorbs within the limits of V4 (SPEC §3.4): 0.24% of the
# amplitude comes back at 0°, and 4.1% at 45°
LONGEST_ABSORBED_WAVELENGTH = 2.5  # [Design Wavelengths]
# [byte] per cell of the CudaSolver's arrays: u^n and u^(n−1) twice, I, and the material code
SOLVER_ARRAYS = (4, 4, 4, 4, 4, 2)
# The shortest worthwhile Checkpoint interval: the recompute between two Checkpoints should take
# CHECKPOINT_SAVE_SHARE⁻¹ = 20 times as long as saving one (so saving costs at most about 5% of
# the Precompute), but never more than CHECKPOINT_RECOMPUTE_CAP, which keeps seeks quick.
CHECKPOINT_SAVE_SHARE = 0.05  # [-]
CHECKPOINT_RECOMPUTE_CAP = 0.25  # [s]
MAXIMUM_STEPS = 20_000_000  # [-] about 1 min of stepping at best, on a tiny grid
MAXIMUM_CELLS = 2**32  # [-] 88 GiB of GPU memory
_STEP_ROUNDING_TOLERANCE = 1e-9  # [-] relative, so a duration of exactly N Δt gives N steps


def total_steps(duration: float, time_step: float) -> int:
    """Steps [-] of a Precompute that covers duration [s] at time step Δt [s]: ceil(duration/Δt)."""
    return max(0, math.ceil(duration / time_step - _STEP_ROUNDING_TOLERANCE))


def maximum_refractive_index(scene: Scene) -> float:
    """The largest n [-] at the shortest wavelength in use, over the placed transparent Optical
    Elements that are on, or 1 (vacuum). Elements hidden under others or outside the visible Scene
    count too. In every glass n falls with the wavelength, so this is where waves are shortest."""
    indices = [
        element.material.refractive_index_at(scene.design_wavelength, scene.shortest_wavelength)
        for element in scene.placed_optical_elements()
        if element.enabled and element.material.kind is MaterialKind.TRANSPARENT
    ]
    return max([1.0, *indices])


def cells_per_wavelength(scene: Scene) -> float:
    """Cells per wavelength [-] in the densest Material, λ / (n_max dx), at the shortest vacuum
    wavelength λ in use (SPEC §3.3)."""
    return scene.shortest_wavelength / (maximum_refractive_index(scene) * scene.cell_size)


def resolution_warning(scene: Scene) -> str | None:
    """What to say if there are too few cells per wavelength in the densest Material, else None."""
    resolution = cells_per_wavelength(scene)  # [-]
    if resolution >= MINIMUM_CELLS_PER_WAVELENGTH:
        return None
    return (
        f"Only {resolution:.1f} cells per wavelength in the densest Material (at least "
        f"{MINIMUM_CELLS_PER_WAVELENGTH:.0f} recommended). Waves will travel at the wrong "
        "speed, Lenses will focus short and Pulses will spread out. Set more cells per "
        "wavelength in the Scene."
    )


def reflection_warning(scene: Scene) -> str | None:
    """What to say if a wave is too long for the Sponge Layers, which are sized for the Design
    Wavelength, else None."""
    design_wavelength = scene.design_wavelength  # [m]
    emitted = [
        source.emitted_wavelength(design_wavelength) for source in scene.single_wavelength_sources
    ]  # [m]
    longest = max((design_wavelength, *emitted))  # [m]
    edges = scene.edges
    if (
        longest <= LONGEST_ABSORBED_WAVELENGTH * scene.design_wavelength
        or EdgeKind.ABSORBING not in (edges.left, edges.right, edges.bottom, edges.top)
    ):
        return None
    return (
        f"The wavelength of a Source is {longest / scene.design_wavelength:.1f} times the Design "
        "Wavelength. Absorbing Edges are made for the Design Wavelength and throw back a visible "
        f"part of waves more than {LONGEST_ABSORBED_WAVELENGTH} times as long."
    )


def solver_gpu_memory(shape: tuple[int, int], source_cell_count: int, run_count: int = 1) -> int:
    """GPU memory [byte] that the solvers of all runs take together, without Checkpoints and the
    CUDA context.

    Args:
        shape: the grid's cells along x and y [-], Sponge Layer included.
        source_cell_count: cells into which the Sources inject [-], added up over all Sources.
        run_count: runs [-], each with a solver on this grid.
    """
    cell_count = shape[0] * shape[1]  # [-]
    # Beside the arrays of the grid: the damping profiles of the Sponge Layer, the table of
    # materials, and the lists of the Sources, where a cell appears in each tile that holds it (≤ 4)
    small = (
        run_count
        * (4 * (shape[0] + shape[1]) + 8 * MAXIMUM_MATERIAL_VALUES + 4 * (tile_count(shape) + 1))
        + (SOURCE_ENTRY.itemsize + 4 * TILE_SOURCE_CELL.itemsize) * source_cell_count
    )  # [byte] of all solvers, because they share the blocks for it (measured, WP4.4b)
    grid_arrays = sum(
        allocated_memory(bytes_per_cell * cell_count) for bytes_per_cell in SOLVER_ARRAYS
    )  # [byte] of one solver
    return whole_blocks(run_count * grid_arrays + allocated_memory(small))


def _source_cell_count(source: Source, layout: GridLayout) -> int:
    """About how many cells [-] a Source injects into, rather too many than too few: a line is
    two cells wide along x or y, three where it runs at an angle, and the dipole of a one-sided one
    adds two on each side."""
    if isinstance(source.shape, PointSource):
        return 1
    longest = math.hypot(layout.visible_cells_x, layout.visible_cells_y)  # [cells] the diagonal
    length = min(source.shape.length / layout.cell_size, longest) + 2  # [cells]
    return math.ceil(length * (3 + 2 * DIPOLE_REACH * source.shape.one_sided))


def gpu_memory_estimate(scene: Scene) -> int:
    """GPU memory [byte] that the solvers of all runs take for a Scene, without Checkpoints and the
    CUDA context. It is what counts against the memory limit (SPEC §4.1)."""
    layout = grid_layout(scene)
    source_cell_count = sum(
        _source_cell_count(source, layout) for source in scene.single_wavelength_sources
    )  # [-]
    return solver_gpu_memory(
        layout.padded_shape, source_cell_count, len(sources_by_wavelength(scene))
    )


def _source_cells(source: Source, layout: GridLayout, time_step: float) -> SourceCells | None:
    """Where and when a Source starts to write, from its geometry alone: at most two cells more
    each way than the cells the solver rasterizes. None if it lies outside the visible Scene."""
    is_point = isinstance(source.shape, PointSource)
    half_length = 0.0 if is_point else source.shape.length / 2.0  # [m]
    # cells beyond those the line passes through: the bilinear spread, and the dipole
    spread = 1 if is_point or not source.shape.one_sided else 1 + DIPOLE_REACH  # [-]
    pose = source.pose
    bounds = []
    padded_x, padded_y = layout.padded_shape
    for centre, direction, visible_cells, sponge_cells, padded_cells in (
        (pose.x, math.sin(pose.angle), layout.visible_cells_x, layout.sponge_cells_left, padded_x),
        (
            pose.y,
            math.cos(pose.angle),
            layout.visible_cells_y,
            layout.sponge_cells_bottom,
            padded_y,
        ),
    ):
        reach = half_length * abs(direction)  # [m] the line runs along the Source's local y
        start = math.floor((centre - reach) / layout.cell_size) - spread  # [-] visible cells
        stop = math.floor((centre + reach) / layout.cell_size) + 1 + spread  # [-]
        if stop <= 0 or start >= visible_cells:
            return None
        # a point at the visible Scene's edge spreads into the Sponge Layer
        start = max(start, -spread) + sponge_cells
        stop = min(stop, visible_cells + spread) + sponge_cells
        bounds += [max(start, 0), min(stop, padded_cells)]
    first_step = max(0, math.ceil(source.start_time / time_step) - 1)  # [-] as the solver does
    return SourceCells(CellBox(*bounds), first_step)


def active_tiles_per_launch(
    sources: Iterable[Source], layout: GridLayout, step_count: int
) -> np.ndarray:
    """Tiles [-] that each launch works on in one run of step_count steps from rest, with these
    Sources: those that the active region around them touches (``solver/active_region.py``)."""
    return _tiles_per_launch(_writing_cells(sources, layout), layout, step_count)


def _writing_cells(sources: Iterable[Source], layout: GridLayout) -> tuple[SourceCells, ...]:
    """Where and when these Sources write, without those outside the visible Scene."""
    time_step = stable_time_step(layout.cell_size)  # [s]
    cells = (_source_cells(source, layout, time_step) for source in sources)
    return tuple(each for each in cells if each is not None)


def _tiles_per_launch(
    writing: tuple[SourceCells, ...], layout: GridLayout, step_count: int
) -> np.ndarray:
    """``active_tiles_per_launch`` for Sources that write there."""
    shape = layout.padded_shape
    closed_axes = (not layout.periodic_x, not layout.periodic_y)
    counts = np.zeros(math.ceil(step_count / STEPS_PER_LAUNCH))
    if not writing:
        return counts
    last_start = max(cells.first_step for cells in writing)  # [-]
    box = None
    first_launch = min(cells.first_step for cells in writing) // STEPS_PER_LAUNCH  # [-]
    for launch in range(first_launch, counts.size):
        step = launch * STEPS_PER_LAUNCH  # [-]
        next_box = advanced_box(box, step, STEPS_PER_LAUNCH, writing, shape, closed_axes)
        _, _, tiles_x, tiles_y = touched_tiles(next_box)
        if next_box == box and (step > last_start or box.cell_count == layout.cell_count):
            counts[launch:] = tiles_x * tiles_y  # it has stopped growing
            break
        box = next_box
        counts[launch] = tiles_x * tiles_y
    return counts


def _longest_recompute_time(plan: CheckpointPlan, launch_times: np.ndarray) -> float:
    """The longest time [s] to step from a Checkpoint (or from rest) to the step just before the
    next one, or to the end. Its last launch has fewer steps, but takes as long as a full one.

    Args:
        launch_times: of each launch, all runs together [s].
    """
    elapsed = np.concatenate([[0.0], np.cumsum(launch_times)])  # [s] until each launch
    launches = launch_times.size  # [-]
    interval = plan.total_steps + 1 if plan.interval is None else plan.interval  # [steps]
    launches_apart = math.ceil(interval / STEPS_PER_LAUNCH)  # [-]
    starts = np.arange(0, launches + 1, launches_apart)
    ends = np.minimum(starts + launches_apart, launches)
    return float(np.max(elapsed[ends] - elapsed[starts]))


def minimum_checkpoint_interval(
    calibration: MachineCalibration | None, shape: tuple[int, int], run_count: int = 1
) -> int:
    """The shortest worthwhile Checkpoint interval [-] on this machine (module docstring), for a
    grid of a shape [cells] and so many runs [-]. Without a calibration: 1, which leaves the
    interval to the memory alone (SPEC §4.1)."""
    if calibration is None:
        return 1
    recompute_time = min(
        run_count * calibration.checkpoint_save_time(shape[0] * shape[1]) / CHECKPOINT_SAVE_SHARE,
        CHECKPOINT_RECOMPUTE_CAP,
    )  # [s] for all runs, as the launches
    launches = math.ceil(recompute_time / (run_count * calibration.launch_time(shape)))  # [-]
    return max(1, launches) * STEPS_PER_LAUNCH


@dataclass(frozen=True, kw_only=True)
class PrecomputeEstimate:
    """What a Precompute of a Project will cost, and its warnings. A Precompute follows exactly
    this ``checkpoint_plan``."""

    layout: GridLayout
    time_step: float  # [s] Δt
    checkpoint_plan: CheckpointPlan
    gpu_memory: int  # [byte] of the solvers, without the Checkpoints and the CUDA context
    cells_per_wavelength: float  # [-] in the densest Material
    precompute_time: float | None  # [s] None without a MachineCalibration
    longest_seek_time: float | None  # [s] None without a MachineCalibration
    warnings: tuple[str, ...]

    @property
    def total_steps(self) -> int:
        """Steps [-] of the Precompute."""
        return self.checkpoint_plan.total_steps

    @property
    def cell_count(self) -> int:
        """Cells [-] of the padded grid."""
        return self.layout.cell_count

    @property
    def run_count(self) -> int:
        """Runs [-] that are computed together, one per wavelength."""
        return self.checkpoint_plan.run_count

    @property
    def checkpoint_memory(self) -> int:
        """GPU memory [byte] of all Checkpoints."""
        return self.checkpoint_plan.memory

    @property
    def total_gpu_memory(self) -> int:
        """GPU memory [byte] that the program takes during and after the Precompute, but for the
        images of the Frames."""
        return CUDA_CONTEXT_MEMORY + self.gpu_memory + self.checkpoint_memory


def calibration_is_disproved(
    calibration: MachineCalibration, estimate: PrecomputeEstimate, elapsed_time: float
) -> bool:
    """Whether a finished Precompute shows that the calibration was measured on a busy GPU: it was
    clearly faster than estimated.

    Args:
        calibration: what the estimate was made with.
        estimate: that of the Precompute.
        elapsed_time: what the Precompute took [s].

    Other programs, low clocks and Previews only make a Precompute longer, so a longer one shows
    nothing. The set-up doesn't count: it is measured with a typical Scene, and an empty one takes
    less time.
    """
    setup = calibration.scene_setup_time(estimate.cell_count, estimate.run_count)  # [s]
    expected_time = estimate.precompute_time - setup  # [s] launches and Checkpoints
    return (
        expected_time >= SHORTEST_COMPARED_TIME and elapsed_time < DISPROVING_SHARE * expected_time
    )


def estimate_precompute(
    project: Project,
    calibration: MachineCalibration | None = None,
    memory_limit: int = ASSUMED_MEMORY_LIMIT,
) -> PrecomputeEstimate:
    """Estimate a Precompute of the Project.

    Args:
        project: the Project to Precompute.
        calibration: this machine's measured speeds. Without one, the times are None and the
            Checkpoint interval is set by the memory alone.
        memory_limit: GPU memory [byte] for the solvers and the Checkpoints together
            (``gpu_memory.gpu_memory_limit``). Default: 5 GB, whatever is free now.

    Raises MemoryError for a grid or a number of steps far beyond what a computer can take, before
    the estimate itself would take long.
    """
    scene = project.scene
    layout = grid_layout(scene)
    cell_count = layout.cell_count  # [-]
    time_step = stable_time_step(scene.cell_size)  # [s]
    if cell_count > MAXIMUM_CELLS:
        raise MemoryError(
            f"a grid of {cell_count:.2g} cells is too large. Use a smaller Scene, fewer cells "
            "per wavelength or longer wavelengths"
        )
    if project.simulation.duration / time_step > MAXIMUM_STEPS:
        raise MemoryError(
            f"{project.simulation.duration / time_step:.2g} time steps are too many. Use a "
            "shorter duration"
        )
    runs = tuple(sources_by_wavelength(scene).values())  # the Sources of each
    run_count = len(runs)  # [-]
    solver_memory = gpu_memory_estimate(scene)  # [byte]
    plan = plan_checkpoints(
        total_steps(project.simulation.duration, time_step),
        cell_count,
        max(memory_limit - solver_memory, 0),
        minimum_checkpoint_interval(calibration, layout.padded_shape, run_count),
        run_count,
    )
    warnings = [
        warning
        for warning in (resolution_warning(scene), reflection_warning(scene))
        if warning is not None
    ]

    precompute_time = None
    longest_seek_time = None
    if calibration is not None:
        # Runs with Sources in the same places, as in a white beam, have the same active region. It
        # is calculated once for them, because it takes most of the time of an estimate
        alike = Counter(_writing_cells(sources, layout) for sources in runs)  # [-] runs of each
        launch_times = sum(
            count * calibration.launch_times(_tiles_per_launch(writing, layout, plan.total_steps))
            for writing, count in alike.items()
        )  # [s] of each launch, all runs together
        save_time = run_count * calibration.checkpoint_save_time(cell_count)  # [s]
        load_time = run_count * calibration.checkpoint_load_time(cell_count)  # [s]
        precompute_time = (
            calibration.scene_setup_time(cell_count, run_count)
            + float(launch_times.sum())
            + plan.checkpoint_count * save_time
        )
        longest_seek_time = load_time + _longest_recompute_time(plan, launch_times)
        if longest_seek_time > SEEK_TIME_LIMIT:
            warnings.append(
                f"Seeking may take up to {longest_seek_time:.1f} s, because the GPU has memory "
                "for only a few Checkpoints. Shorten the simulation for quicker seeking."
            )

    return PrecomputeEstimate(
        layout=layout,
        time_step=time_step,
        checkpoint_plan=plan,
        gpu_memory=solver_memory,
        cells_per_wavelength=cells_per_wavelength(scene),
        precompute_time=precompute_time,
        longest_seek_time=longest_seek_time,
        warnings=tuple(warnings),
    )
