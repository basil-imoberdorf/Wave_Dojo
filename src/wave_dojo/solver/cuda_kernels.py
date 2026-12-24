"""What Python and the CUDA C kernels must agree on, and loading the compiled kernels (ADR 0007).

- **Source:** ``wave_kernels.cu``, which explains how the kernels work.
- **Compiled form:** ``wave_kernels.ptx``, an assembly text that NVIDIA's driver translates for the
  card. It is committed, so the application needs no compiler. ``compile_kernels.py`` makes it.

This module holds what both sides need: the shape of a tile, the constants of the scheme, and the
layout of the kernels' arguments. The compiler gets the constants as options, so each has one
definition. The first line of the PTX file is a hash of the source and of these options
(``input_hash``). A test compares it, so a change of either without compiling again is noticed.

Bytes per struct, too, are among the options. The source checks them against its own structs, so a
field added on one side only is an error when compiling, not a wrong wave.
"""

import ctypes
import functools
import hashlib
from pathlib import Path

import numpy as np

from wave_dojo.solver.active_region import STENCIL_REACH
from wave_dojo.solver.cuda_driver import OLDEST_COMPUTE_CAPABILITY, Kernel, load_module
from wave_dojo.solver.rendering import SMALLEST_AUTOMATIC_RANGE
from wave_dojo.solver.scheme import (
    INTENSITY_UPDATE_INTERVAL,
    LAPLACIAN_CENTRE_WEIGHT,
    LAPLACIAN_FAR_WEIGHT,
    LAPLACIAN_NEAR_WEIGHT,
)
from wave_dojo.solver.sources import PULSE_CUTOFF_IN_WIDTHS, SignalKind

SOURCE_FILE = Path(__file__).with_name("wave_kernels.cu")
COMPILED_FILE = Path(__file__).with_name("wave_kernels.ptx")
HASH_PREFIX = "// Hash of the source and the options: "

# ============================================
# THE TILE
# One block of threads copies a tile into fast memory, advances it by up to STEPS_PER_LAUNCH steps,
# and writes its inner part back (wave_kernels.cu). The study of 2026-12-22 tried other shapes on
# the RTX 2070 SUPER: 4 or 8 steps are up to 17% slower, 1,024 threads per block up to 40%.
# ============================================

STEPS_PER_LAUNCH = 6  # [-] at most
TILE_CELLS = (64, 96)  # [cells] along x and y, halo included. Two float32 levels: 48 KiB
CELLS_PER_THREAD = 8  # [cells] along x
HALO_CELLS = STENCIL_REACH * STEPS_PER_LAUNCH  # [cells] on each side: 12
INNER_CELLS = (TILE_CELLS[0] - 2 * HALO_CELLS, TILE_CELLS[1] - 2 * HALO_CELLS)  # [cells] 40 × 72

# ============================================
# THE MATERIAL CODE OF A CELL (uint16)
# ============================================

MATERIAL_NUMBER_BITS = 12  # [-] the four bits above say which ±2 neighbours to leave out
MAXIMUM_MATERIAL_VALUES = 1 << MATERIAL_NUMBER_BITS  # [-] 4,096 pairs of 1/n² and σ

# ============================================
# ARGUMENTS
# Twins of the structs in wave_kernels.cu, which has the meaning and unit of every field.
# ============================================

SOURCE_SIGNAL = np.dtype(
    [
        ("kind", np.int32),
        ("phase_increment", np.uint32),
        ("phase_offset", np.uint32),
        ("start_integer", np.int32),
        ("start_fraction", np.float32),
        ("phase_per_step", np.float32),
        ("ramp_phase", np.float32),
        ("envelope_width", np.float32),
        ("envelope_centre", np.float32),
    ]
)
SOURCE_ENTRY = np.dtype(
    [
        ("source", np.int32),
        ("strength", np.float32),
        ("value_strength", np.float32),
        ("delay", np.float32),
    ]
)
TILE_SOURCE_CELL = np.dtype(
    [
        ("local_x", np.uint16),
        ("local_y", np.uint16),
        ("entry_start", np.int32),
        ("entry_end", np.int32),
    ]
)

_pointer = ctypes.c_uint64  # an address in GPU memory


class StepArguments(ctypes.Structure):
    _fields_ = [
        ("field", _pointer),
        ("previous_field", _pointer),
        ("next_field", _pointer),
        ("next_previous_field", _pointer),
        ("intensity", _pointer),
        ("material_codes", _pointer),
        ("materials", _pointer),
        ("sponge_half_damping_x", _pointer),
        ("sponge_half_damping_y", _pointer),
        ("tile_source_starts", _pointer),
        ("tile_source_cells", _pointer),
        ("source_entries", _pointer),
        ("source_signals", _pointer),
        ("cells_x", ctypes.c_int),
        ("cells_y", ctypes.c_int),
        ("first_tile_x", ctypes.c_int),
        ("first_tile_y", ctypes.c_int),
        ("tiles_y", ctypes.c_int),
        ("step_number", ctypes.c_int),
        ("step_count", ctypes.c_int),
        ("intensity_rate", ctypes.c_float),
    ]


class SampleArguments(ctypes.Structure):
    _fields_ = [
        ("values", _pointer),
        ("other_values", _pointer),
        ("x", _pointer),
        ("y", _pointer),
        ("output", _pointer),
        ("cells_x", ctypes.c_int),
        ("cells_y", ctypes.c_int),
        ("sample_count", ctypes.c_int),
        ("other_count", ctypes.c_int),
    ]


class RenderArguments(ctypes.Structure):
    _fields_ = [
        ("values", _pointer),
        ("other_values", _pointer),
        ("image", _pointer),
        ("colormap", _pointer),
        ("wave_light", _pointer),
        ("light", _pointer),
        ("largest", _pointer),
        ("cells_x", ctypes.c_int),
        ("cells_y", ctypes.c_int),
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("samples_per_pixel", ctypes.c_int),
        ("colormap_size", ctypes.c_int),
        ("other_count", ctypes.c_int),
        ("first_visible_x", ctypes.c_int),
        ("first_visible_y", ctypes.c_int),
        ("last_visible_x", ctypes.c_int),
        ("last_visible_y", ctypes.c_int),
        ("grid_left", ctypes.c_float),
        ("grid_bottom", ctypes.c_float),
        ("cells_per_pixel_x", ctypes.c_float),
        ("cells_per_pixel_y", ctypes.c_float),
        ("visible_left", ctypes.c_float),
        ("visible_bottom", ctypes.c_float),
        ("visible_right", ctypes.c_float),
        ("visible_top", ctypes.c_float),
        ("low", ctypes.c_float),
        ("scale", ctypes.c_float),
        ("automatic_divisor", ctypes.c_float),
    ]


# ============================================
# COMPILING
# ============================================


def compiler_options() -> tuple[str, ...]:
    """The options for NVIDIA's compiler, with every constant that the source takes from Python."""

    def float32(value: float) -> str:
        return f"({value!r}f)"

    constants = {
        "STEPS_PER_LAUNCH": STEPS_PER_LAUNCH,
        "TILE_CELLS_X": TILE_CELLS[0],
        "TILE_CELLS_Y": TILE_CELLS[1],
        "CELLS_PER_THREAD": CELLS_PER_THREAD,
        "MATERIAL_NUMBER_BITS": MATERIAL_NUMBER_BITS,
        "INTENSITY_UPDATE_INTERVAL": INTENSITY_UPDATE_INTERVAL,
        "CENTRE_WEIGHT": float32(LAPLACIAN_CENTRE_WEIGHT),
        "NEAR_WEIGHT": float32(LAPLACIAN_NEAR_WEIGHT),
        "FAR_WEIGHT": float32(LAPLACIAN_FAR_WEIGHT),
        "PULSE_CUTOFF_IN_WIDTHS": float32(PULSE_CUTOFF_IN_WIDTHS),
        "SMALLEST_AUTOMATIC_RANGE": float32(SMALLEST_AUTOMATIC_RANGE),
        **{kind.name: int(kind) for kind in SignalKind},
        "SOURCE_SIGNAL_BYTES": SOURCE_SIGNAL.itemsize,
        "SOURCE_ENTRY_BYTES": SOURCE_ENTRY.itemsize,
        "TILE_SOURCE_CELL_BYTES": TILE_SOURCE_CELL.itemsize,
        "STEP_ARGUMENTS_BYTES": ctypes.sizeof(StepArguments),
        "SAMPLE_ARGUMENTS_BYTES": ctypes.sizeof(SampleArguments),
        "RENDER_ARGUMENTS_BYTES": ctypes.sizeof(RenderArguments),
    }
    major, minor = OLDEST_COMPUTE_CAPABILITY
    return (
        f"--gpu-architecture=compute_{major}{minor}",
        "--std=c++14",
        "--fmad=false",  # a·b + c is fused only where the source says fmaf (same bits everywhere)
        "--ftz=false",  # keep the smallest numbers (denormals), as the CPU does
        *(f"--define-macro={name}={value}" for name, value in constants.items()),
    )


def kernel_source() -> str:
    """The CUDA C source, with \\n at the end of each line however git has checked it out."""
    return SOURCE_FILE.read_text(encoding="utf-8")


def input_hash() -> str:
    """SHA-256 of everything that decides what the compiled kernels do."""
    return hashlib.sha256("\n".join((*compiler_options(), kernel_source())).encode()).hexdigest()


def compiled_hash() -> str:
    """The ``input_hash`` that the committed PTX file was compiled from."""
    with COMPILED_FILE.open(encoding="utf-8") as file:
        return file.readline().removeprefix(HASH_PREFIX).strip()


# ============================================
# LOADING
# ============================================


class WaveKernels:
    """The eight kernels, ready to launch in the current CUDA context."""

    def __init__(self) -> None:
        module = load_module(COMPILED_FILE.read_text(encoding="utf-8"))
        threads_along_x = TILE_CELLS[0] // CELLS_PER_THREAD  # [-]
        # memory runs along the grid's y axis first, and so do the threads and the blocks
        self.tile_step = Kernel(module, "tile_step", (TILE_CELLS[1], threads_along_x))
        self.render_values = Kernel(module, "render_values", (16, 16))
        self.render_raw_values = Kernel(module, "render_raw_values", (16, 16))
        self.render_colours = Kernel(module, "render_colours", (256, 1))
        self.render_light = Kernel(module, "render_light", (16, 16))
        self.render_raw_light = Kernel(module, "render_raw_light", (16, 16))
        self.render_light_colours = Kernel(module, "render_light_colours", (256, 1))
        self.sample_line = Kernel(module, "sample_line", (256, 1))


@functools.cache
def wave_kernels() -> WaveKernels:
    """The process's kernels. The first call loads them. Needs ``cuda_context``."""
    return WaveKernels()
