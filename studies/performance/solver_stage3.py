"""TaichiSolver: the wave solver on the GPU with Taichi (SPEC §3.3, §3.6, §4; WP1.5).

Five float32 fields per cell live on the GPU (SPEC §4.2): u^n, u^(n−1), I, the step coefficient
C = c²Δt²/dx² and the absorbing Materials' half damping d_m = σΔt/2. Two small 1D fields hold
the Sponge Layer's half damping per column and per row, d_x and d_y. One kernel launch per time
step computes, for every cell independently,

    d       = (d_x[ix] + d_y[iy]) + d_m[ix, iy]
    u^(n+1) = (2 u^n − (1 − d) u^(n−1) + C L u^n) / (1 + d),   L = 9-point stencil, wrapped
    I^(n+1) = I^n + (2Δt/τ_I) ((u^(n+1))² − I^n)   only if n + 1 is even

and writes u^(n+1) over u^(n−1), so the two field buffers swap roles each step (ping-pong).
No atomics and no reductions: every cell is written by exactly one thread, from values no thread
writes during the launch, so a run is bit-for-bit reproducible (SPEC §3.3, ADR 0002).

L is the fourth-order Laplacian (ADR 0005), which reaches two cells along each axis. A ±2
neighbour is left out where the ±1 neighbour between them is reflective, so a reflective layer
one cell thick doesn't leak (``scheme`` module docstring). Reflective cells have C = 0, d = 0 and
u = 0, so the update keeps them at 0 without a branch. Every neighbour index wraps around: on a
non-periodic axis the outermost row is reflective (SPEC §3.4), so wrapping there only ever reads
zeros or is left out by the rule.

Taichi fields rather than ndarrays: fields measured 13.5 G cell-updates/s at 2048², ndarrays
12.3 (WP1.5 notes). The price is that each new set of fields compiles its kernels again (1 to
3 s, see below). Loading a Medium of the same shape therefore reuses the fields.

**Fewer bytes per cell-update (WP1.13).** The kernel is bound by memory bandwidth, so its speed
follows the bytes it moves per cell-update: 16 for u^n, u^(n−1), C and u^(n+1), 8 more for the
Intensity, 4 more for d_m. The Intensity is updated every second step (SPEC §3.6), and d_m is
read only when the Medium has an absorbing Material: 20 bytes on average for most Scenes,
instead of 28. Both are compile-time choices (``ti.static``), so a kernel without them doesn't
even load the values. Which steps update the Intensity is tied to the order of the ping-pong
buffers: u^n sits in the first buffer exactly when n is even. So the two compiled instances that
exist anyway (one per buffer order) are the two Intensity variants, and the kernel needs no step
number argument (each scalar argument costs about 12 µs per launch). The d_x, d_y lookups come
from the cache. With d_m = 0, adding it changes no bit, so both variants agree exactly.

**Blocks per launch (WP1.16).** The byte count holds only while the neighbour rows come from the
cache. Taichi launches at most 1280 blocks of 128 threads by default, so on a large grid every
thread jumps 163,840 cells ahead, over and over, and the blocks drift apart: the larger the grid,
the more neighbour rows were read from DRAM again (89% of the present speed at 2048², 57% at 4096²).
``initialize_taichi`` raises the limit to ``MAXIMUM_BLOCKS_PER_LAUNCH``, so the running blocks
sweep over the grid together (``studies/step_throughput.py``). It only changes which thread
computes a cell, never the arithmetic, so the bits stay the same. Taichi also reserves 20 bytes of
random number state for each of blocks × ``max_block_dim`` threads, used or not, so
``max_block_dim`` is lowered to the 128 threads every loop here uses: 80 MiB instead of 640.

**Active region (WP1.12).** Only the cells in a box outside which u^n, u^(n−1) and I are still
exactly 0 are computed (``active_region.py``). The kernels loop over the whole grid and skip the
other cells before touching the fields: threads are cheap, memory traffic is not. A box as loop
bounds would add a GPU task per step (about 17 µs), and Taichi would no longer see that each
thread owns its cell, so ``+=`` would become an atomic add, with other rounding.

**Launching (WP1.12).** On grids below about 1,100² a step is bound by its launch, not by the GPU.
Taichi's Python wrapper takes more than half of that, so ``_KernelLauncher`` calls the compiled
kernel directly. Each scalar argument costs about 12 µs, so the box travels as one integer.

Sources (WP1.6) are injected by a second top-level loop in the same kernel launch,
``_leapfrog_step_with_sources``, which runs after the stencil loop has finished: it adds
Δt² f^n / (1 + d) to u^(n+1) in each Source cell and corrects that cell's Intensity. A separate
launch per step would cost about 130 µs of Python overhead, a third of a step at 2048². Source
cells are grouped per cell (``_SourceBuffer``), so a cell shared by two Sources is still written
by one thread. Steps at which no Source can be active use the plain kernel. A one-sided Source
also adds a multiple of the signal itself, s, not only of its rate ds/dθ (``sources.py``). Entries
without that part skip it, so a two-sided Source gives the same bits as before WP2.5a.

The time signal is evaluated on the GPU from the step number, without large float32 times: the
oscillation phase is counted in exact unsigned 32-bit fixed point (2π / 2^32 units), set up in
float64 on the host (``GridSource.phase_fixed_point``), and the envelopes use the time since the
Source started, which is small wherever an envelope is not flat.

``render`` (WP1.10) draws a Frame with one more kernel: crop, resample, scale and colormap on
the GPU, so only the screen-sized image crosses to the host (``rendering.py``). Its first loop
leaves each pixel's value in the output array, as the bits of a float32, and finds the largest one
for the automatic range. The second replaces the values by colours, so no further memory is
needed. The maximum is a reduction, but only the display reads it (ADR 0002).

**Compiling and the GIL (WP2.6, WP2.9).** Compiling a kernel holds the GIL for about 0.12 s if
Taichi's cache on the disk has it, and for up to 0.4 s if not. The first grid of a session is
usually in the cache. After a change of grid within the session the new kernels often aren't, not
even for a shape used before: a Precompute then took 3 s longer than on an unchanged grid, instead
of 1.5 s (2048²). ``render`` has three instances per grid: u^n in either buffer, and I. Left to the
first Frames, they came back to back with no gap for the GUI thread, which then stood still for up
to 0.28 s right after a Precompute. ``prepare_rendering`` compiles them ahead, with a pause after
each.

Taichi must be initialized once per process before a solver is created: ``initialize_taichi()``.
**Taichi is bound to the thread that initialized it.** It compiles only there (an assertion in
Taichi's LLVM context), and only that thread has the CUDA context. Every solver call must
therefore come from that thread (SPEC §4: one dedicated worker thread).
"""

import math
import time
from collections.abc import Sequence

import numpy as np
import taichi as ti
from taichi.lang import impl
from taichi.lang.util import to_numpy_type

from wave_dojo.model import Source
from wave_dojo.solver.active_region import (
    CellBox,
    SourceCells,
    advanced_box,
    closed_axes,
    nonzero_box,
)
from wave_dojo.solver.cuda_memory import (
    clear,
    copy_to_gpu,
    copy_to_host,
    field_addresses,
    queue_int32,
    queue_int64,
    scalar_addresses,
)
from wave_dojo.solver.interface import Medium, Quantity, Solver, SolverState
from wave_dojo.solver.medium_palette import medium_palette, nonzero_in_reflective_cells
from wave_dojo.solver.rendering import (
    SMALLEST_AUTOMATIC_RANGE,
    AutomaticRange,
    RenderedImage,
    ValueRange,
    ViewRectangle,
    check_value_range,
    pack_colormap,
)
from wave_dojo.solver.scheme import (
    COURANT_SQUARED,
    LAPLACIAN_CENTRE_WEIGHT,
    LAPLACIAN_FAR_WEIGHT,
    LAPLACIAN_NEAR_WEIGHT,
)
from wave_dojo.solver.sources import (
    PHASE_FIXED_POINT_STEPS,
    PULSE_CUTOFF_IN_WIDTHS,
    GridSource,
    grid_source,
)

GPU_ARCHS = (ti.cuda, ti.vulkan, ti.opengl, ti.dx11, ti.metal)
_EDGE_TOLERANCE_CELLS = 1e-6  # [-] sample points this close outside the grid still count as inside
# Blocks of 128 threads per launch. High enough that threads hardly jump at 4096² (131,072 blocks'
# worth of cells), low enough not to slow down loops that always launch the full number: those
# whose length is an argument, as in ``_render`` (module docstring, WP1.16).
# Every grid shape has compiled kernels of its own, which Taichi keeps on disk. At its default
# limit of 100 MiB it deletes the oldest ones, and compiling them again while the window is open
# freezes it for up to 0.4 s, against 0.15 s when they are loaded from the disk (WP2.9).
KERNEL_CACHE_SIZE = 1024 * 2**20  # [byte]
MAXIMUM_BLOCKS_PER_LAUNCH = 32_768  # [-]
GIL_PAUSE = 0.01  # [s] after a compilation: long enough for the GUI thread to catch up
THREADS_PER_BLOCK = 128  # [-] Taichi's default for every loop, here also the most it allows


def initialize_taichi(require_gpu: bool = True):
    """Start Taichi on the GPU with float32 as default (SPEC §3.3), once per process, with the
    blocks per launch that the step kernel needs on large grids (module docstring).

    Does nothing if Taichi is already running, because ``ti.init`` again would destroy every
    existing field. Returns the active arch. Raises RuntimeError if ``require_gpu`` and Taichi
    fell back to the CPU, which ``ti.gpu`` does silently.
    """
    if impl.get_runtime().prog is None:
        ti.init(
            arch=ti.gpu,
            default_fp=ti.f32,
            log_level=ti.WARN,
            saturating_grid_dim=MAXIMUM_BLOCKS_PER_LAUNCH,
            max_block_dim=THREADS_PER_BLOCK,
            offline_cache_max_size_of_files=KERNEL_CACHE_SIZE,
        )
    arch = impl.current_cfg().arch
    if require_gpu and arch not in GPU_ARCHS:
        raise RuntimeError(f"Taichi is running on {arch}, expected a GPU backend")
    return arch


def shutdown_taichi() -> None:
    """Stop Taichi and free all its fields. Call it on the thread that initialized Taichi.

    Taichi's own exit handler runs on the main thread. If Taichi was started on another thread,
    that handler finds no CUDA context and prints an error. Shutting down first avoids this.
    """
    if impl.get_runtime().prog is not None:
        ti.reset()


# ============================================
# KERNELS
# Template arguments: Taichi compiles one instance per combination of fields, with the grid
# shape as a compile-time constant (cheap modulo).
# ============================================


_PHASE_UNIT = 2.0 * math.pi / PHASE_FIXED_POINT_STEPS  # [rad] one fixed-point phase step
_TWO_PI = 2.0 * math.pi  # [rad]
_BOX_BITS = 15  # [-] bits per bound of a packed box
_BOX_MASK = (1 << _BOX_BITS) - 1
MAXIMUM_GRID_CELLS = _BOX_MASK  # [-] per axis
_OUTSIDE_THE_SCENE = 0xFFFFFFFF  # marks a pixel in ``_render``; no computed float32 has these bits


def _pack_box(box: CellBox) -> int:
    """The four bounds of a box in one 60-bit integer, for ``_in_box``."""
    return (
        box.x_start
        | box.x_stop << _BOX_BITS
        | box.y_start << 2 * _BOX_BITS
        | box.y_stop << 3 * _BOX_BITS
    )


@ti.func
def _in_box(packed_box, ix, iy):
    """Whether a cell lies in a box packed by ``_pack_box``."""
    x_start = ti.cast(packed_box & _BOX_MASK, ti.i32)
    x_stop = ti.cast((packed_box >> _BOX_BITS) & _BOX_MASK, ti.i32)
    y_start = ti.cast((packed_box >> (2 * _BOX_BITS)) & _BOX_MASK, ti.i32)
    y_stop = ti.cast((packed_box >> (3 * _BOX_BITS)) & _BOX_MASK, ti.i32)
    return ix >= x_start and ix < x_stop and iy >= y_start and iy < y_stop


@ti.func
def _laplacian(field, material_index, ix, iy):
    """L u^n [u] at one cell in grid units (no 1/dx²): the fourth-order stencil, with a ±2
    neighbour left out where the ±1 neighbour between them is reflective (C = 0; SPEC §3.3,
    ``scheme.reference_laplacian``). The C reads at the four ±1 neighbours mostly hit the cache:
    the neighbouring threads read them as their own C."""
    cells_x, cells_y = field.shape
    east = (ix + 1) % cells_x
    west = (ix + cells_x - 1) % cells_x
    north = (iy + 1) % cells_y
    south = (iy + cells_y - 1) % cells_y
    near_sum = field[east, iy] + field[west, iy] + field[ix, north] + field[ix, south]  # [u]
    far_sum = (
        ti.select(material_index[east, iy] != 0, field[(ix + 2) % cells_x, iy], 0.0)
        + ti.select(
            material_index[west, iy] != 0, field[(ix + 2 * cells_x - 2) % cells_x, iy], 0.0
        )
        + ti.select(material_index[ix, north] != 0, field[ix, (iy + 2) % cells_y], 0.0)
        + ti.select(
            material_index[ix, south] != 0, field[ix, (iy + 2 * cells_y - 2) % cells_y], 0.0
        )
    )  # [u] the ±2 neighbours; 2 · cells keeps an index ≥ 0 on a 1-cell axis
    return (
        2.0 * LAPLACIAN_CENTRE_WEIGHT * field[ix, iy]
        + LAPLACIAN_NEAR_WEIGHT * near_sum
        + LAPLACIAN_FAR_WEIGHT * far_sum
    )


@ti.func
def _next_value(centre, previous, step_coefficient, half_damping, laplacian):
    """u^(n+1) [u] of one cell from its u^n, u^(n−1), C, d = σΔt/2 and L u^n: SPEC §3.3 divided
    by (1 + σΔt/2).

    The kernels load and store a cell's own values themselves, indexed by the loop indices.
    The same loads and stores inside a ``ti.func`` that takes the indices as arguments
    measured 7% slower at 2048² (WP1.15 notes)."""
    return (2.0 * centre - (1.0 - half_damping) * previous + step_coefficient * laplacian) / (
        1.0 + half_damping
    )


@ti.kernel
def _leapfrog_step(
    field: ti.template(),
    previous_field: ti.template(),
    intensity: ti.template(),
    material_index: ti.template(),
    step_coefficient: ti.template(),
    half_damping: ti.template(),
    sponge_half_damping_x: ti.template(),
    sponge_half_damping_y: ti.template(),
    update_intensity: ti.template(),
    intensity_rate_value: ti.template(),
    active_box_value: ti.template(),
):
    """One time step without Sources: reads u^n from field and u^(n−1) from previous_field,
    writes u^(n+1) into previous_field and, if update_intensity, updates the Intensity in place.
    half_damping (the absorbing Materials' d_m) is read only if read_damping. Cells outside
    active_box (packed) are and stay 0, and are skipped."""
    for ix, iy in field:
        intensity_rate = intensity_rate_value[None]
        if _in_box(active_box_value[None], ix, iy):
            material = ti.cast(material_index[ix, iy], ti.i32)  # [-] entry of the two tables
            damping = (
                sponge_half_damping_x[ix] + sponge_half_damping_y[iy] + half_damping[material]
            )  # [-] d
            next_value = _next_value(
                field[ix, iy],
                previous_field[ix, iy],
                step_coefficient[material],
                damping,
                _laplacian(field, material_index, ix, iy),
            )  # [u] u^(n+1)
            previous_field[ix, iy] = next_value  # only this thread reads or writes this cell
            if ti.static(update_intensity):
                intensity[ix, iy] += intensity_rate * (next_value * next_value - intensity[ix, iy])


@ti.func
def _signal_rate(kind, phase, theta, ramp_phase, envelope_width, envelope_centre):
    """ds/dθ [-] in float32, as ``sources.signal_rate``. phase [rad] is the oscillation phase
    (θ − θ₀ wrapped to [0, 2π), minus the delay), theta [rad] the unwrapped local phase."""
    rate = 0.0
    if theta >= 0.0:
        if kind == 0:  # Continuous Wave
            ramp = 1.0
            ramp_rate = 0.0
            if theta < ramp_phase:
                ramp_angle = math.pi / (2.0 * ramp_phase)  # [1/rad]
                ramp_sine = ti.sin(ramp_angle * theta)
                ramp = ramp_sine * ramp_sine
                ramp_rate = ramp_angle * ti.sin(2.0 * ramp_angle * theta)
            rate = ti.cos(phase) * ramp + ti.sin(phase) * ramp_rate
        elif kind == 1:  # Pulse
            offset = theta - envelope_centre  # [rad]
            if offset <= PULSE_CUTOFF_IN_WIDTHS * envelope_width:
                width_squared = envelope_width * envelope_width
                envelope = ti.exp(-offset * offset / (2.0 * width_squared))
                rate = (ti.cos(phase) - offset / width_squared * ti.sin(phase)) * envelope
        else:  # Wave Packet, active for one Period only, so theta is small
            if theta <= _TWO_PI:
                rate = 0.5 * (ti.cos(theta) - ti.cos(2.0 * theta))
    return rate


@ti.func
def _signal_value(kind, phase, theta, ramp_phase, envelope_width, envelope_centre):
    """s(θ) [-] in float32, as ``sources.signal_value``, with the arguments of ``_signal_rate``."""
    value = 0.0
    if theta >= 0.0:
        if kind == 0:  # Continuous Wave
            ramp = 1.0
            if theta < ramp_phase:
                ramp_sine = ti.sin(math.pi / (2.0 * ramp_phase) * theta)
                ramp = ramp_sine * ramp_sine
            value = ti.sin(phase) * ramp
        elif kind == 1:  # Pulse
            offset = theta - envelope_centre  # [rad]
            if offset <= PULSE_CUTOFF_IN_WIDTHS * envelope_width:
                envelope = ti.exp(-offset * offset / (2.0 * envelope_width * envelope_width))
                value = ti.sin(phase) * envelope
        else:  # Wave Packet
            if theta <= _TWO_PI:
                half_sine = ti.sin(0.5 * theta)
                value = ti.sin(theta) * half_sine * half_sine
    return value


@ti.kernel
def _leapfrog_step_with_sources(
    field: ti.template(),
    previous_field: ti.template(),
    intensity: ti.template(),
    material_index: ti.template(),
    step_coefficient: ti.template(),
    half_damping: ti.template(),
    sponge_half_damping_x: ti.template(),
    sponge_half_damping_y: ti.template(),
    update_intensity: ti.template(),
    intensity_rate_value: ti.template(),
    active_box_value: ti.template(),
    sources: ti.template(),
    step_number_value: ti.template(),
    next_step_number_value: ti.template(),
):
    """One time step from n = step_number as ``_leapfrog_step``, then the Source increments
    added to u^(n+1) (and, if update_intensity, the Intensity corrected for them).

    The second loop starts only after the first has finished (top-level loops of a kernel run
    in order). Each of its threads owns one cell and sums that cell's entries in a fixed order.
    """
    for ix, iy in field:
        intensity_rate = intensity_rate_value[None]
        if _in_box(active_box_value[None], ix, iy):
            material = ti.cast(material_index[ix, iy], ti.i32)  # [-] entry of the two tables
            damping = (
                sponge_half_damping_x[ix] + sponge_half_damping_y[iy] + half_damping[material]
            )  # [-] d
            next_value = _next_value(
                field[ix, iy],
                previous_field[ix, iy],
                step_coefficient[material],
                damping,
                _laplacian(field, material_index, ix, iy),
            )  # [u] u^(n+1)
            previous_field[ix, iy] = next_value  # only this thread reads or writes this cell
            if ti.static(update_intensity):
                intensity[ix, iy] += intensity_rate * (next_value * next_value - intensity[ix, iy])
    # a fixed range: a bound read from the GPU would add a task per step
    for segment in range(sources.entry_capacity):
        step_number = step_number_value[None]
        if segment == 0:
            next_step_number_value[None] = step_number + 1
        if segment >= sources.segment_count[None]:
            continue
        intensity_rate = intensity_rate_value[None]
        ix = sources.segment_x[segment]
        iy = sources.segment_y[segment]
        total = 0.0  # [u]
        for entry in range(sources.segment_start[segment], sources.segment_end[segment]):
            index = sources.entry_source[entry]
            delay = sources.entry_delay[entry]  # [rad]
            phase_count = (
                ti.cast(step_number, ti.u32) * sources.phase_increment[index]
                + sources.phase_offset[index]
            )  # [2π / 2^32] wraps around exactly
            phase = ti.cast(phase_count, ti.f32) * _PHASE_UNIT - delay  # [rad]
            theta = (
                ti.cast(step_number - sources.start_integer[index], ti.f32)
                - sources.start_fraction[index]
            ) * sources.phase_per_step[index] - delay  # [rad]
            total += sources.entry_strength[entry] * _signal_rate(
                sources.kind[index],
                phase,
                theta,
                sources.ramp_phase[index],
                sources.envelope_width[index],
                sources.envelope_centre[index],
            )
            value_strength = sources.entry_value_strength[entry]  # [u] 0 unless one-sided
            if value_strength != 0.0:
                total += value_strength * _signal_value(
                    sources.kind[index],
                    phase,
                    theta,
                    sources.ramp_phase[index],
                    sources.envelope_width[index],
                    sources.envelope_centre[index],
                )
        old_value = previous_field[ix, iy]  # [u] u^(n+1) without Sources
        new_value = old_value + total  # [u]
        previous_field[ix, iy] = new_value
        if ti.static(update_intensity):
            # the stencil loop used old_value: redo the Intensity update with new_value
            intensity[ix, iy] = intensity[ix, iy] + intensity_rate * (
                new_value * new_value - old_value * old_value
            )


@ti.kernel
def _sample_bilinear(
    source: ti.template(),
    grid_x: ti.types.ndarray(ti.f32, ndim=1),
    grid_y: ti.types.ndarray(ti.f32, ndim=1),
    output: ti.types.ndarray(ti.f32, ndim=1),
):
    """Bilinear interpolation between cell centres at grid coordinates already clamped to
    [0, cells − 1] (cell centre (ix, iy) sits at grid coordinate (ix, iy))."""
    cells_x, cells_y = source.shape
    for sample in range(output.shape[0]):
        position_x = grid_x[sample]
        position_y = grid_y[sample]
        ix = ti.min(ti.cast(ti.floor(position_x), ti.i32), cells_x - 1)
        iy = ti.min(ti.cast(ti.floor(position_y), ti.i32), cells_y - 1)
        next_ix = ti.min(ix + 1, cells_x - 1)
        next_iy = ti.min(iy + 1, cells_y - 1)
        weight_x = position_x - ix  # [-]
        weight_y = position_y - iy  # [-]
        output[sample] = (1.0 - weight_x) * (
            (1.0 - weight_y) * source[ix, iy] + weight_y * source[ix, next_iy]
        ) + weight_x * (
            (1.0 - weight_y) * source[next_ix, iy] + weight_y * source[next_ix, next_iy]
        )


@ti.kernel
def _render(
    source: ti.template(),
    output: ti.types.ndarray(ti.u32, ndim=2),
    table: ti.types.ndarray(ti.u32, ndim=1),
    grid_left: ti.f32,
    grid_bottom: ti.f32,
    cells_per_pixel_x: ti.f32,
    cells_per_pixel_y: ti.f32,
    samples: ti.i32,
    visible_left: ti.f32,
    visible_bottom: ti.f32,
    visible_right: ti.f32,
    visible_top: ti.f32,
    value_low: ti.f32,
    value_scale: ti.f32,
    automatic_divisor: ti.f32,
) -> ti.f32:
    """One Frame: per pixel, s × s bilinear samples averaged, scaled and colormapped
    (``rendering.py``, which has the NumPy reference). output[row, column] receives packed RGBA,
    row 0 at the bottom; pixels outside the visible Scene get 0 (transparent).

    With an automatic_divisor > 0 the range is the automatic one, and value_low and value_scale
    are those of its fallback. Returns its high end [u] or [u²], or 0 if the given range was used.
    """
    cells_x, cells_y = source.shape
    table_size = table.shape[0]
    sample_weight = 1.0 / ti.cast(samples * samples, ti.f32)  # [-]
    largest = 0.0  # [u] or [u²]
    for row, column in ti.ndrange(output.shape[0], output.shape[1]):
        centre_x = grid_left + (ti.cast(column, ti.f32) + 0.5) * cells_per_pixel_x  # [cells]
        centre_y = grid_bottom + (ti.cast(row, ti.f32) + 0.5) * cells_per_pixel_y  # [cells]
        bits = ti.u32(_OUTSIDE_THE_SCENE)
        if (
            centre_x >= visible_left
            and centre_x <= visible_right
            and centre_y >= visible_bottom
            and centre_y <= visible_top
        ):
            total = 0.0
            for sample_y in range(samples):
                offset_y = (ti.cast(sample_y, ti.f32) + 0.5) / ti.cast(samples, ti.f32)  # [px]
                position_y = grid_bottom + (ti.cast(row, ti.f32) + offset_y) * cells_per_pixel_y
                position_y = ti.min(ti.max(position_y, visible_bottom), visible_top)
                index_y = ti.min(ti.max(position_y - 0.5, 0.0), ti.cast(cells_y - 1, ti.f32))
                iy = ti.min(ti.cast(ti.floor(index_y), ti.i32), cells_y - 1)
                next_iy = ti.min(iy + 1, cells_y - 1)
                weight_y = index_y - ti.cast(iy, ti.f32)  # [-]
                for sample_x in range(samples):
                    offset_x = (ti.cast(sample_x, ti.f32) + 0.5) / ti.cast(samples, ti.f32)
                    position_x = (
                        grid_left + (ti.cast(column, ti.f32) + offset_x) * cells_per_pixel_x
                    )
                    position_x = ti.min(ti.max(position_x, visible_left), visible_right)
                    index_x = ti.min(ti.max(position_x - 0.5, 0.0), ti.cast(cells_x - 1, ti.f32))
                    ix = ti.min(ti.cast(ti.floor(index_x), ti.i32), cells_x - 1)
                    next_ix = ti.min(ix + 1, cells_x - 1)
                    weight_x = index_x - ti.cast(ix, ti.f32)  # [-]
                    total += (1.0 - weight_x) * (
                        (1.0 - weight_y) * source[ix, iy] + weight_y * source[ix, next_iy]
                    ) + weight_x * (
                        (1.0 - weight_y) * source[next_ix, iy] + weight_y * source[next_ix, next_iy]
                    )
            value = total * sample_weight
            ti.atomic_max(largest, ti.abs(value))  # a parallel reduction
            bits = ti.bit_cast(value, ti.u32)
        output[row, column] = bits

    low = value_low
    scale = value_scale
    automatic_high = 0.0
    if automatic_divisor > 0.0 and largest / automatic_divisor >= SMALLEST_AUTOMATIC_RANGE:
        automatic_high = largest / automatic_divisor
        if value_low < 0.0:
            low = -automatic_high
        scale = 1.0 / (automatic_high - low)
    for row, column in ti.ndrange(output.shape[0], output.shape[1]):
        bits = output[row, column]
        colour = ti.u32(0)
        if bits != ti.u32(_OUTSIDE_THE_SCENE):
            value = ti.bit_cast(bits, ti.f32)
            scaled = ti.min(ti.max((value - low) * scale, 0.0), 1.0)
            index = ti.cast(scaled * ti.cast(table_size - 1, ti.f32) + 0.5, ti.i32)
            colour = table[ti.min(ti.max(index, 0), table_size - 1)]  # a NaN can't index outside
        output[row, column] = colour
    return automatic_high


class _KernelLauncher:
    """Launches one compiled kernel without Taichi's Python wrapper.

    The wrapper checks every argument, looks up the compiled kernel and its GPU code, and takes
    about 85 µs of the 155 µs per launch. Here the lookups happen once. What remains is what the
    wrapper ends with (``Kernel.launch_kernel``): a new launch context, the scalar arguments and
    the launch.

    **It relies on internals of Taichi 1.7.4**, the version pinned in pyproject.toml. Check it
    when upgrading: replacing a call by ``kernel(*templates, *scalars)`` is always correct.

    A launcher belongs to the fields it was made for. Drop it when they are freed.
    """

    def __init__(self, kernel, *arguments) -> None:
        """Compile the kernel for these arguments. Fields and other template arguments stay
        fixed; the values of the scalars only serve as examples."""
        primal = kernel._primal
        compiled = primal.compiled_kernels[primal.ensure_compiled(*arguments)]
        self._program = impl.get_runtime().prog
        self._code = self._program.compile_kernel(
            self._program.config(), self._program.get_device_caps(), compiled
        )
        self._context = compiled.make_launch_context()  # no arguments, so it can be used again
        self._launch = self._program.launch_kernel

    def __call__(self) -> None:
        """Queue one launch."""
        self._launch(self._code, self._context)


# ============================================
# SOURCES ON THE GPU
# ============================================


@ti.data_oriented
class _SourceBuffer:
    """The loaded GridSources on the GPU, in fields of fixed capacity (so a new set of Sources
    that fits compiles nothing).

    Per Source: its time signal parameters. Per entry (one Source in one cell): strength,
    value_strength and delay. Per segment (one cell): the cell and its range of entries, sorted by
    cell.
    """

    def __init__(self, source_capacity: int, entry_capacity: int) -> None:
        self.source_capacity = source_capacity
        self.entry_capacity = entry_capacity
        builder = ti.FieldsBuilder()
        self.kind = ti.field(ti.i32)
        self.phase_increment = ti.field(ti.u32)
        self.phase_offset = ti.field(ti.u32)
        self.start_integer = ti.field(ti.i32)
        self.start_fraction = ti.field(ti.f32)
        self.phase_per_step = ti.field(ti.f32)
        self.ramp_phase = ti.field(ti.f32)
        self.envelope_width = ti.field(ti.f32)
        self.envelope_centre = ti.field(ti.f32)
        for source_field in self._source_fields():
            builder.dense(ti.i, source_capacity).place(source_field)
        self.entry_source = ti.field(ti.i32)
        self.entry_strength = ti.field(ti.f32)
        self.entry_value_strength = ti.field(ti.f32)
        self.entry_delay = ti.field(ti.f32)
        self.segment_x = ti.field(ti.i32)
        self.segment_y = ti.field(ti.i32)
        self.segment_start = ti.field(ti.i32)
        self.segment_end = ti.field(ti.i32)
        for entry_field in self._entry_fields():
            builder.dense(ti.i, entry_capacity).place(entry_field)
        self.segment_count = ti.field(ti.i32)
        builder.place(self.segment_count)
        self._snode_tree = builder.finalize()

    def _source_fields(self):
        return (
            self.kind,
            self.phase_increment,
            self.phase_offset,
            self.start_integer,
            self.start_fraction,
            self.phase_per_step,
            self.ramp_phase,
            self.envelope_width,
            self.envelope_centre,
        )

    def _entry_fields(self):
        return (
            self.entry_source,
            self.entry_strength,
            self.entry_value_strength,
            self.entry_delay,
            self.segment_x,
            self.segment_y,
            self.segment_start,
            self.segment_end,
        )

    def fits(self, source_count: int, entry_count: int) -> bool:
        return source_count <= self.source_capacity and entry_count <= self.entry_capacity

    def upload(self, grid_sources: Sequence[GridSource], cells_y: int) -> None:
        """Copy GridSources in; they must fit. Entries are sorted by cell (stable, so a cell's
        entries keep the Source order) and grouped into segments."""
        source_values = {name: [] for name in _SOURCE_FIELD_NAMES}
        for grid_source_ in grid_sources:
            increment, offset = grid_source_.phase_fixed_point()
            start_integer = math.floor(grid_source_.start_steps)
            source_values["kind"].append(int(grid_source_.signal_kind))
            source_values["phase_increment"].append(increment)
            source_values["phase_offset"].append(offset)
            source_values["start_integer"].append(start_integer)
            source_values["start_fraction"].append(grid_source_.start_steps - start_integer)
            source_values["phase_per_step"].append(grid_source_.phase_per_step)
            source_values["ramp_phase"].append(grid_source_.ramp_phase)
            source_values["envelope_width"].append(grid_source_.envelope_width)
            source_values["envelope_centre"].append(grid_source_.envelope_centre)
        for name, source_field in zip(_SOURCE_FIELD_NAMES, self._source_fields(), strict=True):
            padded = np.zeros(self.source_capacity, dtype=to_numpy_type(source_field.dtype))
            padded[: len(grid_sources)] = source_values[name]
            source_field.from_numpy(padded)

        def concatenate(name: str, dtype) -> np.ndarray:
            parts = [getattr(source, name) for source in grid_sources]
            return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype=dtype)

        cell_x = concatenate("cell_x", np.int64)
        cell_y = concatenate("cell_y", np.int64)
        source_index = np.concatenate(
            [np.full(source.cell_count, index) for index, source in enumerate(grid_sources)]
            or [np.zeros(0)]
        ).astype(np.int32)
        linear_index = cell_x * cells_y + cell_y
        order = np.argsort(linear_index, kind="stable")
        sorted_index = linear_index[order]
        is_first = np.ones(sorted_index.size, dtype=bool)  # first entry of each cell
        is_first[1:] = sorted_index[1:] != sorted_index[:-1]
        segment_first = np.flatnonzero(is_first)
        segment_last = np.append(segment_first[1:], sorted_index.size)[: segment_first.size]
        entry_values = {
            "entry_source": source_index[order],
            "entry_strength": concatenate("strength", np.float64)[order],
            "entry_value_strength": concatenate("value_strength", np.float64)[order],
            "entry_delay": concatenate("delay", np.float64)[order],
            "segment_x": cell_x[order][segment_first],
            "segment_y": cell_y[order][segment_first],
            "segment_start": segment_first,
            "segment_end": segment_last,
        }
        for name, entry_field in zip(_ENTRY_FIELD_NAMES, self._entry_fields(), strict=True):
            padded = np.zeros(self.entry_capacity, dtype=to_numpy_type(entry_field.dtype))
            padded[: entry_values[name].size] = entry_values[name]
            entry_field.from_numpy(padded)
        self.segment_count[None] = int(segment_first.size)

    def destroy(self) -> None:
        self._snode_tree.destroy()


_SOURCE_FIELD_NAMES = (
    "kind",
    "phase_increment",
    "phase_offset",
    "start_integer",
    "start_fraction",
    "phase_per_step",
    "ramp_phase",
    "envelope_width",
    "envelope_centre",
)
_ENTRY_FIELD_NAMES = (
    "entry_source",
    "entry_strength",
    "entry_value_strength",
    "entry_delay",
    "segment_x",
    "segment_y",
    "segment_start",
    "segment_end",
)
_MINIMUM_SOURCE_CAPACITY = 8  # [-]
# a line across a 4096² grid needs about 8,200 cells, a one-sided one 3 times as many (it grows)
_MINIMUM_ENTRY_CAPACITY = 16_384  # [-]


def _capacity(needed: int, minimum: int) -> int:
    """The smallest power of two ≥ needed and ≥ minimum."""
    return max(minimum, 1 << max(needed - 1, 0).bit_length())


# ============================================
# SOLVER
# ============================================


class TaichiSolver(Solver):
    """The Solver interface on the GPU with Taichi. Call ``initialize_taichi()`` first."""

    def __init__(self, medium: Medium) -> None:
        if impl.get_runtime().prog is None:
            raise RuntimeError("Taichi is not initialized: call initialize_taichi() first")
        self._snode_tree = None
        self._medium: Medium | None = None
        self._step_number = 0
        self._source_buffer: _SourceBuffer | None = None
        self._grid_sources: tuple[GridSource, ...] = ()
        self._source_windows: tuple[tuple[int, int | None], ...] = ()
        self._source_cells: tuple[SourceCells, ...] = ()
        self._active_box: CellBox | None = None  # outside it u^n, u^(n−1) and I are all +0.0
        self._launchers: dict[tuple[bool, bool, bool], _KernelLauncher] = {}
        self.load_medium(medium)

    # --------------------------------------------
    # Medium and memory
    # --------------------------------------------

    def _allocate(self, shape: tuple[int, int], index_dtype) -> None:
        """Five float32 fields of the grid shape and the two Sponge Layer profiles, in a tree of
        their own, so close() frees them."""
        if max(shape) > MAXIMUM_GRID_CELLS:
            raise ValueError(f"the grid {shape} has more than {MAXIMUM_GRID_CELLS} cells per axis")
        builder = ti.FieldsBuilder()
        fields = [ti.field(ti.f32) for _ in range(3)]
        self._material_index = ti.field(index_dtype)
        fields.append(self._material_index)
        for grid_field in fields:
            builder.dense(ti.ij, shape).place(grid_field)  # one dense block per field (SoA)
        self._sponge_half_damping_x = ti.field(ti.f32)
        self._sponge_half_damping_y = ti.field(ti.f32)
        builder.dense(ti.i, shape[0]).place(self._sponge_half_damping_x)
        builder.dense(ti.i, shape[1]).place(self._sponge_half_damping_y)
        self._step_coefficient = ti.field(ti.f32)  # C per kind of cell
        self._half_damping = ti.field(ti.f32)  # d_m per kind of cell
        kinds = 256 if index_dtype == ti.u8 else 65536
        builder.dense(ti.i, kinds).place(self._step_coefficient)
        builder.dense(ti.i, kinds).place(self._half_damping)
        self._rate_value = ti.field(ti.f32)
        self._box_value = ti.field(ti.i64)
        self._step_values = (ti.field(ti.i32), ti.field(ti.i32))  # n for even n, for odd n
        for value in (self._rate_value, self._box_value, *self._step_values):
            builder.dense(ti.i, 1).place(value) if False else builder.place(value)
        self._snode_tree = builder.finalize()
        self._first_buffer, self._second_buffer, self._intensity, _ = fields
        self._addresses = dict(zip(fields, field_addresses(*fields), strict=True))
        self._box_address, *self._step_addresses = scalar_addresses(self._box_value, *self._step_values)
        self._set_buffer_roles(0)

    def _free(self) -> None:
        self._launchers.clear()
        if self._snode_tree is not None:
            self._snode_tree.destroy()
            self._snode_tree = None

    def load_medium(self, medium: Medium) -> None:
        if not isinstance(medium, Medium):
            raise TypeError(f"expected a Medium, got {type(medium).__name__}")
        index, coefficient, damping = medium_palette(medium.coefficient, medium.damping)
        index_dtype = ti.u8 if index.dtype == np.uint8 else ti.u16
        if (
            self._medium is None
            or medium.shape != self._medium.shape
            or self._material_index.dtype != index_dtype
        ):
            self._free()
            self._allocate(medium.shape, index_dtype)
        copy_to_gpu(self._addresses[self._material_index], index)
        self._step_coefficient.from_numpy(
            (COURANT_SQUARED * coefficient.astype(np.float64)).astype(np.float32)
        )
        self._half_damping.from_numpy(
            (damping.astype(np.float64) * (medium.time_step / 2.0)).astype(np.float32)
        )
        sponge_x, sponge_y = medium.sponge_half_damping()
        self._sponge_half_damping_x.from_numpy(sponge_x)
        self._sponge_half_damping_y.from_numpy(sponge_y)
        self._medium = medium
        self._host_index = index
        self._closed_axes = closed_axes(index == 0)
        self._rate_value[None] = medium.intensity_rate()  # [-]
        self._sent_box = None
        self._counted_step = None  # [-] the step number that the GPU has counted to
        self._clear_sources()
        self.reset()

    def _clear_sources(self) -> None:
        self._grid_sources = ()
        self._source_windows = ()
        self._source_cells = ()

    def load_sources(self, sources: Sequence[Source], design_wavelength: float) -> None:
        self._check_open()
        grid_sources = tuple(
            grid_source(source, self._medium, design_wavelength) for source in sources
        )
        entry_count = sum(source.cell_count for source in grid_sources)
        if self._source_buffer is None or not self._source_buffer.fits(
            len(grid_sources), entry_count
        ):
            self._launchers.clear()
            if self._source_buffer is not None:
                self._source_buffer.destroy()
            self._source_buffer = _SourceBuffer(
                _capacity(len(grid_sources), _MINIMUM_SOURCE_CAPACITY),
                _capacity(entry_count, _MINIMUM_ENTRY_CAPACITY),
            )
        self._source_buffer.upload(grid_sources, self.shape[1])
        self._grid_sources = grid_sources
        active_sources = [
            (source, window)
            for source in grid_sources
            if (window := source.active_steps()) is not None
        ]
        self._source_windows = tuple(window for _, window in active_sources)
        self._source_cells = tuple(
            SourceCells(
                CellBox(
                    int(source.cell_x.min()),
                    int(source.cell_x.max()) + 1,
                    int(source.cell_y.min()),
                    int(source.cell_y.max()) + 1,
                ),
                window[0],
            )
            for source, window in active_sources
        )

    @property
    def sources(self) -> tuple[GridSource, ...]:
        """The loaded Sources as rasterized onto the grid."""
        return self._grid_sources

    def _sources_active(self, step_number: int) -> bool:
        """Whether any Source may inject at the step from step_number. A pure function of the
        step number, so the kernel choice never breaks determinism."""
        for first, last in self._source_windows:
            if step_number >= first and (last is None or step_number <= last):
                return True
        return False

    def close(self) -> None:
        self._free()
        if self._source_buffer is not None:
            self._source_buffer.destroy()
            self._source_buffer = None
        self._clear_sources()
        self._medium = None

    def _check_open(self) -> None:
        if self._snode_tree is None:
            raise RuntimeError("this TaichiSolver is closed")

    @property
    def medium(self) -> Medium:
        self._check_open()
        return self._medium

    @property
    def step_number(self) -> int:
        return self._step_number

    # --------------------------------------------
    # State
    # --------------------------------------------

    def _set_buffer_roles(self, step_number: int) -> None:
        """Make u^n the first buffer if step_number is even, the second if odd. Stepping keeps
        this: each step swaps the roles and adds one to n. The kernel instance for each order
        thereby knows whether its step updates the Intensity (module docstring)."""
        if step_number % 2 == 0:
            self._field, self._previous_field = self._first_buffer, self._second_buffer
        else:
            self._field, self._previous_field = self._second_buffer, self._first_buffer

    def reset(self) -> None:
        self._check_open()
        for grid_field in (self._first_buffer, self._second_buffer, self._intensity):
            clear(self._addresses[grid_field], 4 * self.shape[0] * self.shape[1])
        self._step_number = 0
        self._set_buffer_roles(0)
        self._active_box = None

    def get_state(self) -> SolverState:
        self._check_open()
        ti.sync()  # a kernel Taichi has queued but not launched yet
        return SolverState(
            step_number=self._step_number,
            field=self._to_host(self._field),
            previous_field=self._to_host(self._previous_field),
            intensity=self._to_host(self._intensity),
        )

    def _to_host(self, grid_field) -> np.ndarray:
        array = np.empty(self.shape, dtype=np.float32)
        copy_to_host(array, self._addresses[grid_field])
        return array

    def set_state(self, state: SolverState) -> None:
        self._check_open()
        if state.shape != self.shape:
            raise ValueError(f"state has shape {state.shape}, the solver's grid is {self.shape}")
        if nonzero_in_reflective_cells(self._host_index, state.field, state.previous_field):
            raise ValueError("u must be 0 in reflective cells (coefficient 0), in both time levels")
        self._set_buffer_roles(state.step_number)
        ti.sync()
        copy_to_gpu(self._addresses[self._field], state.field)
        copy_to_gpu(self._addresses[self._previous_field], state.previous_field)
        copy_to_gpu(self._addresses[self._intensity], state.intensity)
        self._step_number = state.step_number
        self._active_box = nonzero_box((state.field, state.previous_field, state.intensity))

    # --------------------------------------------
    # Time stepping
    # --------------------------------------------

    def step(self, count: int = 1) -> None:
        self._check_open()
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"step count must be an integer ≥ 0, got {count!r}")
        remaining = count
        while remaining > 0:
            if remaining > 1 and self._sent_box is not None and self._settled(remaining):
                pairs = remaining // 2
                with_sources = self._sources_active(self._step_number)
                first = self._launcher(with_sources)
                self._field, self._previous_field = self._previous_field, self._field
                second = self._launcher(with_sources)
                self._field, self._previous_field = self._previous_field, self._field
                if with_sources and self._counted_step != self._step_number:
                    queue_int32(self._step_addresses[self._step_number % 2], self._step_number)
                launch = first._launch
                first_code, first_context = first._code, first._context
                second_code, second_context = second._code, second._context
                for _ in range(pairs):
                    launch(first_code, first_context)
                    launch(second_code, second_context)
                self._step_number += 2 * pairs
                if with_sources:
                    self._counted_step = self._step_number
                remaining -= 2 * pairs
                continue
            remaining -= 1
            self._active_box = advanced_box(
                self._active_box,
                self._step_number,
                1,
                self._source_cells,
                self.shape,
                self._closed_axes,
            )
            if self._active_box is not None:  # None: everything is and stays +0.0
                if self._active_box != self._sent_box:
                    queue_int64(self._box_address, _pack_box(self._active_box))
                    self._sent_box = self._active_box
                with_sources = self._sources_active(self._step_number)
                if with_sources:
                    if self._counted_step != self._step_number:
                        queue_int32(self._step_addresses[self._step_number % 2], self._step_number)
                    self._counted_step = self._step_number + 1
                self._launcher(with_sources)()
            # u^(n+1) now sits in the previous-field buffer: swap the roles (also after a
            # skipped step, whose buffers are all +0.0, to keep the order tied to n's parity)
            self._field, self._previous_field = self._previous_field, self._field
            self._step_number += 1

    def _settled(self, count: int) -> bool:
        """Whether the next count steps all use the whole grid and the same kernels."""
        box = self._active_box
        if box is None or box != self._sent_box or box.cell_count != self.shape[0] * self.shape[1]:
            return False
        first, last = self._step_number, self._step_number + count - 1
        return not any(
            first < start <= last or (stop is not None and first <= stop < last)
            for start, stop in self._source_windows
        )

    def _launcher(self, with_sources: bool) -> _KernelLauncher:
        """The step kernel for the current order of the field buffers, compiled on first use.

        u^n in the second buffer means n is odd, so this step updates the Intensity
        (``_set_buffer_roles``, ``scheme.updates_intensity``)."""
        field_is_first = self._field is self._first_buffer
        key = (with_sources, field_is_first)
        launcher = self._launchers.get(key)
        if launcher is None:
            arguments = (
                self._field,
                self._previous_field,
                self._intensity,
                self._material_index,
                self._step_coefficient,
                self._half_damping,
                self._sponge_half_damping_x,
                self._sponge_half_damping_y,
                not field_is_first,  # update_intensity
                self._rate_value,
                self._box_value,
            )
            if with_sources:
                launcher = _KernelLauncher(
                    _leapfrog_step_with_sources, *arguments, self._source_buffer, *(self._step_values if field_is_first else self._step_values[::-1])
                )
            else:
                launcher = _KernelLauncher(_leapfrog_step, *arguments)
            self._launchers[key] = launcher
        return launcher

    def synchronize(self) -> None:
        """Wait for the GPU. Taichi queues kernel launches, so ``step`` returns early.

        Note: ``ti.sync`` holds the GIL while it waits, so long queues stall other Python
        threads. Step in chunks of a few tens of ms and synchronize after each (WP1.8 notes)."""
        self._check_open()
        ti.sync()

    # --------------------------------------------
    # Rendering
    # --------------------------------------------

    def render(
        self,
        view: ViewRectangle,
        output_size: tuple[int, int],
        quantity: Quantity,
        colormap: np.ndarray,
        value_range: ValueRange,
    ) -> RenderedImage:
        """See ``Solver.render``. The kernel writes straight into a new host array: Taichi copies
        it to and from the GPU around the launch, which measured 1.7 ms for 1024² pixels and
        3.0 ms for 1920 × 1080, including the kernel (WP1.10 notes)."""
        self._check_open()
        geometry = self.render_geometry(view, output_size)
        automatic = isinstance(value_range, AutomaticRange)
        low, high = check_value_range(value_range.fallback if automatic else value_range)
        table = pack_colormap(colormap)
        source = self._field if Quantity(quantity) is Quantity.FIELD else self._intensity
        output = np.empty((geometry.height, geometry.width), dtype=np.uint32)
        automatic_high = _render(
            source,
            output,
            table,
            geometry.grid_left,
            geometry.grid_bottom,
            geometry.cells_per_pixel_x,
            geometry.cells_per_pixel_y,
            geometry.samples_per_pixel,
            geometry.visible_left,
            geometry.visible_bottom,
            geometry.visible_right,
            geometry.visible_top,
            low,
            1.0 / (high - low),
            value_range.divisor if automatic else 0.0,
        )
        return RenderedImage(
            pixels=output.view(np.uint8).reshape(geometry.height, geometry.width, 4),
            value_range=value_range.range_up_to(automatic_high) if automatic else (low, high),
        )

    def prepare_rendering(self) -> None:
        """Compile every instance of the render kernel (module docstring)."""
        self._check_open()
        output, table = np.empty((1, 1), dtype=np.uint32), np.zeros(1, dtype=np.uint32)
        for source in (self._first_buffer, self._second_buffer, self._intensity):
            _render(source, output, table, *(0.0,) * 4, 1, *(0.0,) * 5, 1.0, 0.0)  # one pixel
            time.sleep(GIL_PAUSE)

    # --------------------------------------------
    # Probes
    # --------------------------------------------

    def sample_line(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        sample_count: int,
        quantity: Quantity = Quantity.FIELD,
    ) -> np.ndarray:
        self._check_open()
        if not isinstance(sample_count, int) or sample_count < 1:
            raise ValueError(f"sample_count must be an integer ≥ 1, got {sample_count!r}")
        medium = self._medium
        cells_x, cells_y = medium.shape
        scene_x = np.linspace(start[0], end[0], sample_count)  # [m]
        scene_y = np.linspace(start[1], end[1], sample_count)  # [m]
        grid_x = (scene_x - medium.origin[0]) / medium.cell_size  # [-] 0 at the grid's left edge
        grid_y = (scene_y - medium.origin[1]) / medium.cell_size  # [-]
        tolerance = _EDGE_TOLERANCE_CELLS
        if (
            grid_x.min() < -tolerance
            or grid_x.max() > cells_x + tolerance
            or grid_y.min() < -tolerance
            or grid_y.max() > cells_y + tolerance
        ):
            raise ValueError(
                f"sample_line from {start} to {end} m reaches outside the grid, which spans x in "
                f"[{medium.origin[0]}, {medium.origin[0] + cells_x * medium.cell_size}] m and "
                f"y in [{medium.origin[1]}, {medium.origin[1] + cells_y * medium.cell_size}] m"
            )
        # shift to cell-centre coordinates and clamp: nearest centre beyond the outermost ones
        centre_x = np.clip(grid_x - 0.5, 0.0, cells_x - 1).astype(np.float32)  # [-]
        centre_y = np.clip(grid_y - 0.5, 0.0, cells_y - 1).astype(np.float32)  # [-]
        source = self._field if Quantity(quantity) is Quantity.FIELD else self._intensity
        output = np.empty(sample_count, dtype=np.float32)
        _sample_bilinear(source, centre_x, centre_y, output)
        return output
