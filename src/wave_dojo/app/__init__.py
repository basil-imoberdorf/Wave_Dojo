"""App services: Precompute, Checkpoints, seeking and the estimates shown before a Precompute
(SPEC §4, §4.1, §4.2), the playback clock and Frames (SPEC §4.1, §6). The command layer (M2)
will join them.

Importing this package loads no Taichi. Only the Simulation's solver and the worker thread do,
when they start.

- ``estimate_precompute(project, calibration)``: GPU memory, Checkpoint memory, Precompute time,
  longest seek, cells per wavelength and warnings (``estimates``).
- ``Simulation``: Precompute and seek, synchronous, on the thread that initialized Taichi
  (``simulation``).
- ``SimulationWorker``: a dedicated thread that owns Taichi and a Simulation. Other threads talk
  to it through futures (``worker``).
- ``MachineCalibration``: this machine's measured speeds, cached once per machine
  (``calibration``).
- ``PlaybackClock``, ``FramePipeline``, ``FrameRequest`` and ``render_frame``: which step to show,
  and the Frames the worker computes for the views (``playback``).
- ``colormap_table``: the RGBA lookup tables of the colormaps (``colormaps``).
"""

from wave_dojo.app.calibration import (
    MachineCalibration,
    default_calibration_path,
    load_calibration,
    measure_machine,
    save_calibration,
)
from wave_dojo.app.checkpoints import (
    CHECKPOINT_BYTES_PER_CELL,
    CheckpointPlan,
    CheckpointStore,
    plan_checkpoints,
)
from wave_dojo.app.colormaps import TABLE_SIZE, available_colormaps, colormap_table
from wave_dojo.app.estimates import (
    MINIMUM_CELLS_PER_WAVELENGTH,
    SEEK_TIME_LIMIT,
    PrecomputeEstimate,
    cells_per_wavelength,
    checkpoint_budget,
    estimate_precompute,
    gpu_memory_estimate,
    maximum_refractive_index,
    minimum_checkpoint_interval,
    system_memory,
    total_steps,
)
from wave_dojo.app.playback import (
    TARGET_FRAME_RATE,
    Frame,
    FramePipeline,
    FrameRequest,
    PlaybackClock,
    ViewRequest,
    fixed_value_range,
    maximum_source_amplitude,
    render_frame,
    steps_per_period,
)
from wave_dojo.app.simulation import PrecomputeResult, Simulation
from wave_dojo.app.worker import PrecomputeJob, SimulationWorker

__all__ = [
    "CHECKPOINT_BYTES_PER_CELL",
    "MINIMUM_CELLS_PER_WAVELENGTH",
    "SEEK_TIME_LIMIT",
    "TABLE_SIZE",
    "TARGET_FRAME_RATE",
    "CheckpointPlan",
    "CheckpointStore",
    "Frame",
    "FramePipeline",
    "FrameRequest",
    "MachineCalibration",
    "PlaybackClock",
    "PrecomputeEstimate",
    "PrecomputeJob",
    "PrecomputeResult",
    "Simulation",
    "SimulationWorker",
    "ViewRequest",
    "available_colormaps",
    "cells_per_wavelength",
    "checkpoint_budget",
    "colormap_table",
    "default_calibration_path",
    "estimate_precompute",
    "fixed_value_range",
    "gpu_memory_estimate",
    "load_calibration",
    "maximum_refractive_index",
    "maximum_source_amplitude",
    "measure_machine",
    "minimum_checkpoint_interval",
    "plan_checkpoints",
    "render_frame",
    "save_calibration",
    "steps_per_period",
    "system_memory",
    "total_steps",
]
