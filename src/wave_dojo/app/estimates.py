"""Estimates shown before a Precompute, and the warnings that go with them (SPEC §3.3, §4.1, §4.2).

Pure Python and NumPy, with no Taichi: everything here follows from the Project, without
rasterizing or touching the GPU.

- **GPU memory:** the solver's 5 float32 fields per cell (SPEC §4.2), rounded up to Taichi's
  32 MiB allocation blocks, plus one block for Taichi's own buffers. Fitted to Taichi 1.7.4 on
  CUDA (WP1.8 notes): at 2048² the bare fields are 80 MiB, but Taichi takes 128 MiB.
  What Taichi takes at its start (about 220 MiB per process: the CUDA context and 80 MiB of random
  number state, WP1.16) is not included.
- **Checkpoint memory:** 12 bytes per cell per Checkpoint (``checkpoints.CheckpointPlan``).
- **Precompute time:** Scene set-up (rasterizing it and loading its Medium onto the GPU) + the time
  of every step + Checkpoints × time to save one, from the ``MachineCalibration``. A step costs
  the cells of its active region (``active_cells_per_step``), which is known in advance for a run
  from rest, at the measured throughput with or without an absorbing Material
  (``has_absorbing_material``). Kernel compilation, 1 to 3 s when the grid shape changes, is not
  included.
- **Longest seek:** loading a Checkpoint plus the longest recompute from it. SPEC §4.1 warns
  above 0.5 s.
- **Cells per wavelength** in the densest Material, λ / (n_max dx), with λ the shortest vacuum
  wavelength in use. SPEC §3.3 warns below 6.
"""

import ctypes
import math
import os
import sys
from dataclasses import dataclass

import numpy as np

from wave_dojo.app.calibration import MachineCalibration
from wave_dojo.app.checkpoints import CheckpointPlan, plan_checkpoints
from wave_dojo.app.number_text import GIBIBYTE
from wave_dojo.model import (
    EdgeKind,
    MaterialKind,
    PointSource,
    Project,
    Scene,
    SimulationSettings,
    Source,
)
from wave_dojo.raster import GridLayout, grid_layout
from wave_dojo.raster.layout import BYTES_PER_FLOAT32, GPU_FIELDS_PER_CELL
from wave_dojo.solver import stable_time_step
from wave_dojo.solver.active_region import CellBox, SourceCells, advanced_box
from wave_dojo.solver.sources import DIPOLE_REACH

DEFAULT_CHECKPOINT_BUDGET_SHARE = 0.25  # [-] share of system RAM (SPEC §4.1)
SEEK_TIME_LIMIT = 0.5  # [s] longest acceptable seek (SPEC §4.1, §8)
MINIMUM_CELLS_PER_WAVELENGTH = 6.0  # [-] below this the Scene warns (SPEC §3.3, ADR 0005)
# The longest wave that the Sponge Layer absorbs within the limits of V4 (SPEC §3.4): 0.24% of the
# amplitude comes back at 0°, and 4.1% at 45°
LONGEST_ABSORBED_WAVELENGTH = 2.5  # [Design Wavelengths]
TAICHI_ALLOCATION_BLOCK = 32 * 2**20  # [byte] Taichi 1.7.4 allocates GPU memory in these blocks
TAICHI_START_MEMORY = 221 * 2**20  # [byte] what ``initialize_taichi`` takes (SPEC §4.2, WP1.16)
# The shortest worthwhile Checkpoint interval: the recompute between two Checkpoints should take
# CHECKPOINT_SAVE_SHARE⁻¹ = 10 times as long as saving one (so saving costs at most about 10% of
# the Precompute), but never more than CHECKPOINT_RECOMPUTE_CAP, which keeps seeks quick.
CHECKPOINT_SAVE_SHARE = 0.1  # [-]
CHECKPOINT_RECOMPUTE_CAP = 0.25  # [s]
MAXIMUM_STEPS = 20_000_000  # [-] 40 min of stepping at best; estimating it takes 0.2 s
MAXIMUM_CELLS = 2**32  # [-] 80 GiB of GPU memory
RAM_WARNING_SHARE = 0.8  # [-] warn when the Checkpoints would take more of the system RAM
_STEP_ROUNDING_TOLERANCE = 1e-9  # [-] relative, so a duration of exactly N Δt gives N steps


def system_memory() -> int:
    """Total physical memory [byte] of this machine."""
    if sys.platform == "win32":

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.length = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed")
        return int(status.total_physical)
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def checkpoint_budget(simulation: SimulationSettings, total_memory: int | None = None) -> int:
    """The Checkpoint RAM budget [byte]: the Project's own, or 25% of the system RAM [byte]."""
    if simulation.checkpoint_budget is not None:
        return simulation.checkpoint_budget
    if total_memory is None:
        total_memory = system_memory()
    return int(DEFAULT_CHECKPOINT_BUDGET_SHARE * total_memory)


def total_steps(duration: float, time_step: float) -> int:
    """Steps [-] of a Precompute that covers duration [s] at time step Δt [s]: ceil(duration/Δt)."""
    return max(0, math.ceil(duration / time_step - _STEP_ROUNDING_TOLERANCE))


def maximum_refractive_index(scene: Scene) -> float:
    """The largest n [-] at the Design Wavelength over the placed transparent Optical Elements,
    or 1 (vacuum). Elements hidden under others or outside the visible Scene count too."""
    indices = [
        element.material.refractive_index_at(scene.design_wavelength)
        for element in scene.placed_optical_elements()
        if element.material.kind is MaterialKind.TRANSPARENT
    ]
    return max([1.0, *indices])


def has_absorbing_material(scene: Scene) -> bool:
    """Whether any placed Optical Element is absorbing, so that the step kernel reads the
    damping field and runs about 1.17× slower (WP1.13). Elements hidden under others or outside
    the visible Scene count too, which errs on the slow side."""
    return any(
        element.material.kind is MaterialKind.ABSORBING
        for element in scene.placed_optical_elements()
    )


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
    longest = max((scene.design_wavelength, *scene.source_wavelengths))  # [m]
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


def solver_gpu_memory(cell_count: int) -> int:
    """GPU memory [byte] of a solver with cell_count cells [-], Sponge Layer included: 5 float32
    fields per cell (SPEC §4.2), in Taichi's 32 MiB blocks, plus one block for Taichi's own
    buffers. Excludes what Taichi takes at its start (``TAICHI_START_MEMORY``)."""
    field_bytes = GPU_FIELDS_PER_CELL * BYTES_PER_FLOAT32 * cell_count  # [byte]
    blocks = math.ceil(field_bytes / TAICHI_ALLOCATION_BLOCK) + 1  # [-]
    return blocks * TAICHI_ALLOCATION_BLOCK


def gpu_memory_estimate(layout: GridLayout) -> int:
    """GPU memory [byte] that a Precompute on this grid takes (``solver_gpu_memory``)."""
    return solver_gpu_memory(layout.cell_count)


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


def active_cells_per_step(scene: Scene, layout: GridLayout, step_count: int) -> np.ndarray:
    """Cells [-] the solver computes at each of the first step_count steps of a run from rest:
    the active region around the Sources (``solver/active_region.py``)."""
    shape = layout.padded_shape
    closed_axes = (not layout.periodic_x, not layout.periodic_y)
    time_step = stable_time_step(scene.cell_size)  # [s]
    sources = [
        cells
        for source in scene.sources
        if (cells := _source_cells(source, layout, time_step)) is not None
    ]
    counts = np.zeros(step_count)
    if not sources:
        return counts
    last_start = max(source.first_step for source in sources)  # [-]
    box = None
    for step in range(min(source.first_step for source in sources), step_count):
        next_box = advanced_box(box, step, 1, sources, shape, closed_axes)
        if next_box == box and (step > last_start or box.cell_count == layout.cell_count):
            counts[step:] = box.cell_count  # it has stopped growing
            break
        box = next_box
        counts[step] = box.cell_count
    return counts


def _longest_recompute_time(plan: CheckpointPlan, step_times: np.ndarray) -> float:
    """The longest time [s] to step from a Checkpoint (or from rest) to the step just before the
    next one, or to the end."""
    elapsed = np.concatenate([[0.0], np.cumsum(step_times)])  # [s] until each step
    interval = plan.total_steps + 1 if plan.interval is None else plan.interval  # [-]
    starts = np.arange(0, plan.total_steps + 1, interval)
    ends = np.minimum(starts + interval - 1, plan.total_steps)
    return float(np.max(elapsed[ends] - elapsed[starts]))


def minimum_checkpoint_interval(
    calibration: MachineCalibration | None, cell_count: int, absorbing: bool = False
) -> int:
    """The shortest worthwhile Checkpoint interval [-] on this machine (module docstring), for
    a Scene with or without an absorbing Material. Without a calibration: 1, which leaves the
    interval to the budget alone (SPEC §4.1)."""
    if calibration is None:
        return 1
    recompute_time = min(
        calibration.checkpoint_save_time(cell_count) / CHECKPOINT_SAVE_SHARE,
        CHECKPOINT_RECOMPUTE_CAP,
    )  # [s]
    return max(1, math.ceil(recompute_time / calibration.step_time(cell_count, absorbing)))


@dataclass(frozen=True, kw_only=True)
class PrecomputeEstimate:
    """What a Precompute of a Project will cost, and its warnings. A Precompute follows exactly
    this ``checkpoint_plan``."""

    layout: GridLayout
    time_step: float  # [s] Δt
    checkpoint_plan: CheckpointPlan
    checkpoint_budget: int  # [byte]
    gpu_memory: int  # [byte]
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
    def checkpoint_memory(self) -> int:
        """Host RAM [byte] of all Checkpoints."""
        return self.checkpoint_plan.memory


def estimate_precompute(
    project: Project,
    calibration: MachineCalibration | None = None,
    total_memory: int | None = None,
) -> PrecomputeEstimate:
    """Estimate a Precompute of the Project.

    Args:
        project: the Project to Precompute.
        calibration: this machine's measured speeds. Without one, the times are None and the
            Checkpoint interval is set by the budget alone.
        total_memory: system RAM [byte]; default: measured.

    Raises MemoryError for a grid or a number of steps far beyond what a computer can take, before
    the estimate itself would take long.
    """
    if total_memory is None:
        total_memory = system_memory()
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
    absorbing = has_absorbing_material(scene)
    budget = checkpoint_budget(project.simulation, total_memory)  # [byte]
    plan = plan_checkpoints(
        total_steps(project.simulation.duration, time_step),
        cell_count,
        budget,
        minimum_checkpoint_interval(calibration, cell_count, absorbing),
    )
    warnings = [
        warning
        for warning in (resolution_warning(scene), reflection_warning(scene))
        if warning is not None
    ]
    if plan.memory > RAM_WARNING_SHARE * total_memory:
        warnings.append(
            f"The Checkpoints would take {plan.memory / GIBIBYTE:.1f} GiB of "
            f"{total_memory / GIBIBYTE:.1f} GiB system RAM. Lower the Checkpoint budget."
        )

    precompute_time = None
    longest_seek_time = None
    if calibration is not None:
        step_times = calibration.step_times(
            active_cells_per_step(scene, layout, plan.total_steps), absorbing
        )  # [s]
        precompute_time = (
            calibration.scene_setup_time(cell_count)
            + float(step_times.sum())
            + plan.checkpoint_count * calibration.checkpoint_save_time(cell_count)
        )
        longest_seek_time = calibration.checkpoint_load_time(cell_count) + _longest_recompute_time(
            plan, step_times
        )
        if longest_seek_time > SEEK_TIME_LIMIT:
            warnings.append(
                f"Seeking may take up to {longest_seek_time:.1f} s. Increase the Checkpoint "
                "budget or shorten the simulation for quicker seeking."
            )

    return PrecomputeEstimate(
        layout=layout,
        time_step=time_step,
        checkpoint_plan=plan,
        checkpoint_budget=budget,
        gpu_memory=gpu_memory_estimate(layout),
        cells_per_wavelength=cells_per_wavelength(scene),
        precompute_time=precompute_time,
        longest_seek_time=longest_seek_time,
        warnings=tuple(warnings),
    )
