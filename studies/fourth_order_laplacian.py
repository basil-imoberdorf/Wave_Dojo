"""Should the solver switch to a fourth-order Laplacian? Go/no-go study for WP1.14.

Compares the current scheme (SPEC §3.3: leapfrog in time, 5-point Laplacian) with leapfrog in
time and the fourth-order 9-point Laplacian (weights −1, 16, −30, 16, −1 over 12 along each axis,
reach two cells). Five parts, each runnable on its own:

``dispersion``  Bulk phase and group velocity on the grid, from the exact discrete dispersion
                relation sin²(ΩΔt/2) = ν² Σ_i g(s_i), s_i = sin²(k_i dx/2), ν = cΔt/dx, with
                g(s) = s (5-point) and g(s) = s + s²/3 (9-point). Worst error over directions,
                anisotropy (fastest minus slowest direction), and the resolution the fourth-order
                stencil needs for the current worst error. Vacuum and n = 1.5.
``lens``        V3's plano-convex Lens (SPEC §7, ``tests/test_solver_validation.py``) on the GPU
                with a Taichi prototype kernel for both stencils, against the exact-physics peak
                of ``studies/lens_focus_reference.py``, over a sweep of resolutions. The same
                rasterized Medium, Sponge Layer and Line Source cells as the real solver. Only the
                stencil, the Courant number and the Source scaling differ
                (``steady_axial_intensity``).
``mirror``      A concave Curved Mirror's focus over a sweep of resolutions, against the finest
                run. Reflective cells are staircased, so a coarse grid makes a rough mirror.
``leakage``     How much of a Pulse gets through a reflective layer m cells thick, in NumPy on
                small periodic grids: a layer along the grid axes at three angles of incidence,
                and a staircase layer along the diagonal (the rim of a thin Curved Mirror).
``cost``        Throughput of both prototype kernels at 2048² with the full Medium (5 float32
                fields, Intensity and damping as in the real kernel), and the bytes they move.

The time step is 95% of each stencil's vacuum stability limit: ν ≤ 1/√(2 g(1)), which is 1/√2
for the 5-point and √(3/8) for the 9-point stencil. Cost is counted in cell-updates, cells × steps
∝ N³/ν for N cells per vacuum wavelength, times the measured time per cell-update.

Usage: ``uv run python studies/fourth_order_laplacian.py [part ...]``
    part: any of dispersion, lens, mirror, leakage, cost (default: all five). ``lens``,
    ``mirror`` and ``cost`` need the GPU. Everything takes about 4 minutes on an RTX 2070 SUPER.
"""

import argparse
import dataclasses
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))  # studies/ is not a package
from lens_focus_reference import continuum_peak  # noqa: E402

SAFETY = 0.95  # [-] fraction of the stability limit (SPEC §3.3)


@dataclass(frozen=True)
class Stencil:
    """A symmetric Laplacian stencil along each axis. ``weights[o]`` multiplies the neighbours
    at offset ±o (o = 0 is the centre), in grid units (no 1/dx²). Its symbol along one axis is
    −4 g(s), s = sin²(k dx/2)."""

    name: str
    weights: tuple[float, ...]

    def symbol(self, s: np.ndarray) -> np.ndarray:
        """g(s) [-]."""
        if len(self.weights) == 2:
            return s
        return s + s**2 / 3.0

    def symbol_slope(self, s: np.ndarray) -> np.ndarray:
        """dg/ds [-]."""
        if len(self.weights) == 2:
            return np.ones_like(s)
        return 1.0 + 2.0 * s / 3.0

    @property
    def reach(self) -> int:
        """How many cells along an axis the stencil reads [-]."""
        return len(self.weights) - 1

    @property
    def courant_number(self) -> float:
        """Vacuum ν = c₀Δt/dx [-]: 95% of the 2D stability limit 1/√(2 g(1))."""
        return SAFETY / math.sqrt(2.0 * float(self.symbol(np.array(1.0))))


SECOND_ORDER = Stencil("2nd order", (-2.0, 1.0))
FOURTH_ORDER = Stencil("4th order", (-30.0 / 12.0, 16.0 / 12.0, -1.0 / 12.0))
STENCILS = (SECOND_ORDER, FOURTH_ORDER)
GLASS_INDEX = 1.5  # [-]
DEFAULT_RESOLUTION = 20.0  # [cells per vacuum wavelength] the example Projects


def step_phase(stencil: Stencil, wavevector_x, wavevector_y, refractive_index: float = 1.0):
    """Ω = ωΔt [rad] of a plane wave with grid wavevector (k_x dx, k_y dx) [rad per cell]."""
    courant = stencil.courant_number / refractive_index  # [-] local ν
    s_x = np.sin(np.asarray(wavevector_x) / 2) ** 2
    s_y = np.sin(np.asarray(wavevector_y) / 2) ** 2
    return 2.0 * np.arcsin(np.sqrt(courant**2 * (stencil.symbol(s_x) + stencil.symbol(s_y))))


# ============================================
# PART 1: DISPERSION
# Phase velocity Ω/(ν k), group velocity |∇_k Ω|/ν, both relative to the local c
# ============================================

DIRECTIONS = np.linspace(0.0, np.pi / 4, 181)  # [rad] the grid is symmetric beyond 45°


def velocities(
    stencil: Stencil, cells_per_vacuum_wavelength: float, refractive_index: float
) -> tuple[np.ndarray, np.ndarray]:
    """(phase velocity / c, group speed / c) [-] over DIRECTIONS."""
    courant = stencil.courant_number / refractive_index  # [-]
    wavenumber = 2 * np.pi * refractive_index / cells_per_vacuum_wavelength  # [rad per cell]
    k_x = wavenumber * np.cos(DIRECTIONS)
    k_y = wavenumber * np.sin(DIRECTIONS)
    s_x = np.sin(k_x / 2) ** 2
    s_y = np.sin(k_y / 2) ** 2
    q = courant**2 * (stencil.symbol(s_x) + stencil.symbol(s_y))  # [-] sin²(Ω/2)
    omega = 2.0 * np.arcsin(np.sqrt(q))  # [rad]
    phase = omega / (courant * wavenumber)
    # Ω = 2 asin √q: dΩ/dq = 1/√(q(1 − q)), dq/dk_x = ν² g'(s_x) sin(k_x)/2
    rate = 1.0 / np.sqrt(q * (1.0 - q))
    group_x = rate * courant**2 * stencil.symbol_slope(s_x) * np.sin(k_x) / 2
    group_y = rate * courant**2 * stencil.symbol_slope(s_y) * np.sin(k_y) / 2
    group = np.hypot(group_x, group_y) / courant
    return phase, group


def worst_phase_error(stencil: Stencil, resolution: float, refractive_index: float) -> float:
    """Largest |v_phase/c − 1| [-] over directions."""
    phase, _ = velocities(stencil, resolution, refractive_index)
    return float(np.max(np.abs(phase - 1)))


def needed_resolution(stencil: Stencil, tolerance: float, indices: tuple[float, ...]) -> float:
    """Smallest cells per vacuum wavelength [-] whose worst phase error is ≤ tolerance in every
    medium listed."""
    for resolution in np.linspace(3, 60, 5701):
        if all(worst_phase_error(stencil, resolution, n) <= tolerance for n in indices):
            return float(resolution)
    return float("nan")


def run_dispersion() -> None:
    print("PART 1: bulk dispersion (leapfrog time, 95% of each stencil's Courant limit)")
    for stencil in STENCILS:
        print(f"  {stencil.name}: vacuum Courant number ν = {stencil.courant_number:.4f}")
    print(
        "  errors in units of 10⁻³ of c. phase: worst |v_p/c − 1|; aniso: fastest − slowest "
        "direction; group: worst |v_g/c − 1|"
    )
    header = "  cells/λ  medium   " + "".join(
        f"{stencil.name + ': phase  aniso  group':>32}" for stencil in STENCILS
    )
    print(header)
    for refractive_index in (1.0, GLASS_INDEX):
        for resolution in (6, 8, 10, 12, 15, 20, 30):
            row = f"  {resolution:7d}  n = {refractive_index:<4}"
            for stencil in STENCILS:
                phase, group = velocities(stencil, resolution, refractive_index)
                row += (
                    f"{1e3 * np.max(np.abs(phase - 1)):>21.2f}"
                    f"{1e3 * np.ptp(phase):>6.2f}"
                    f"{1e3 * np.max(np.abs(group - 1)):>7.2f}"
                )
            print(row)
    print("  Fourth-order resolution for the current scheme's worst phase error at 20 cells/λ:")
    for indices, label in (((1.0,), "vacuum"), ((GLASS_INDEX,), "glass"), ((1.0, 1.5), "both")):
        tolerance = max(worst_phase_error(SECOND_ORDER, DEFAULT_RESOLUTION, n) for n in indices)
        resolution = needed_resolution(FOURTH_ORDER, tolerance, indices)
        ratio = cell_update_ratio(DEFAULT_RESOLUTION, resolution)
        print(
            f"    {label:6}: tolerance {tolerance:.2e}, {resolution:.1f} cells/λ, "
            f"{ratio:.1f}× fewer cell-updates"
        )
    print()


def cell_update_ratio(second_order_resolution: float, fourth_order_resolution: float) -> float:
    """Cell-updates of the 2nd-order run over those of the 4th-order run [-], N³/ν each."""
    second = second_order_resolution**3 / SECOND_ORDER.courant_number
    fourth = fourth_order_resolution**3 / FOURTH_ORDER.courant_number
    return second / fourth


# ============================================
# TAICHI PROTOTYPE KERNEL (parts lens and cost)
# The real kernel (taichi_solver._leapfrog_cell) with the stencil as a compile-time choice.
# ============================================


def make_step_kernel(stencil: Stencil):
    """A Taichi kernel for one time step plus the Source increments, as the real solver's
    ``_leapfrog_step_with_sources``, but with one shared time-signal rate for all Source cells
    (a Line Source without delays)."""
    import taichi as ti

    centre_weight = 2.0 * stencil.weights[0]  # [-] x and y share the centre
    side_weights = stencil.weights[1:]
    reach = stencil.reach

    @ti.kernel
    def step(
        field: ti.template(),
        previous_field: ti.template(),
        intensity: ti.template(),
        step_coefficient: ti.template(),
        half_damping: ti.template(),
        intensity_rate: ti.f32,
        source_x: ti.template(),
        source_y: ti.template(),
        source_strength: ti.template(),
        source_rate: ti.f32,
    ):
        cells_x, cells_y = field.shape
        for ix, iy in field:
            centre = field[ix, iy]  # [u] u^n
            laplacian = centre_weight * centre
            for offset in ti.static(range(1, reach + 1)):
                laplacian += side_weights[offset - 1] * (
                    field[(ix + offset) % cells_x, iy]
                    + field[(ix + cells_x - offset) % cells_x, iy]
                    + field[ix, (iy + offset) % cells_y]
                    + field[ix, (iy + cells_y - offset) % cells_y]
                )
            damping = half_damping[ix, iy]  # [-]
            next_value = (
                2.0 * centre
                - (1.0 - damping) * previous_field[ix, iy]
                + step_coefficient[ix, iy] * laplacian
            ) / (1.0 + damping)  # [u]
            previous_field[ix, iy] = next_value
            intensity[ix, iy] += intensity_rate * (next_value * next_value - intensity[ix, iy])
        for entry in source_x:
            ix = source_x[entry]
            iy = source_y[entry]
            old_value = previous_field[ix, iy]
            new_value = old_value + source_strength[entry] * source_rate
            previous_field[ix, iy] = new_value
            intensity[ix, iy] += intensity_rate * (new_value * new_value - old_value * old_value)

    return step


_COPY_ROW = []


def _copy_row():
    """The kernel that copies one row of a grid field into a 1D field (compiled once)."""
    import taichi as ti

    if not _COPY_ROW:

        @ti.kernel
        def copy_row(field: ti.template(), iy: ti.i32, buffer: ti.template()):
            for ix in buffer:
                buffer[ix] = field[ix, iy]

        _COPY_ROW.append(copy_row)
    return _COPY_ROW[0]


class PrototypeSolver:
    """Five grid fields, the Source cells and a row buffer, in a Taichi tree of their own."""

    def __init__(self, stencil, step_coefficient, half_damping, intensity_rate, sources):
        import taichi as ti

        self.ti = ti
        shape = step_coefficient.shape
        source_x, source_y, source_strength = sources
        builder = ti.FieldsBuilder()
        grid_fields = [ti.field(ti.f32) for _ in range(5)]
        for grid_field in grid_fields:
            builder.dense(ti.ij, shape).place(grid_field)
        self.source_x = ti.field(ti.i32)
        self.source_y = ti.field(ti.i32)
        self.source_strength = ti.field(ti.f32)
        builder.dense(ti.i, source_x.size).place(self.source_x, self.source_y, self.source_strength)
        self.row_buffer = ti.field(ti.f32)
        builder.dense(ti.i, shape[0]).place(self.row_buffer)
        self.tree = builder.finalize()
        (
            self.field,
            self.previous_field,
            self.intensity,
            self.step_coefficient,
            self.half_damping,
        ) = grid_fields
        self.step_coefficient.from_numpy(step_coefficient.astype(np.float32))
        self.half_damping.from_numpy(half_damping.astype(np.float32))
        self.source_x.from_numpy(source_x.astype(np.int32))
        self.source_y.from_numpy(source_y.astype(np.int32))
        self.source_strength.from_numpy(source_strength.astype(np.float32))
        self.intensity_rate = float(intensity_rate)
        self.kernel = make_step_kernel(stencil)

    def step(self, source_rate: float) -> None:
        self.kernel(
            self.field,
            self.previous_field,
            self.intensity,
            self.step_coefficient,
            self.half_damping,
            self.intensity_rate,
            self.source_x,
            self.source_y,
            self.source_strength,
            source_rate,
        )
        self.field, self.previous_field = self.previous_field, self.field

    def row(self, iy: int, first_x: int, count: int) -> np.ndarray:
        """u^n [u] in cells first_x … first_x + count − 1 of row iy."""
        _copy_row()(self.field, iy, self.row_buffer)
        return self.row_buffer.to_numpy()[first_x : first_x + count]

    def close(self) -> None:
        self.tree.destroy()


# ============================================
# PART 2: V3 LENS FOCUS AGAINST RESOLUTION
# ============================================

LENS_WAVELENGTH = 1e-6  # [m]
LENS_INDEX = 1.5  # [-]
LENS_HALF_APERTURE = 40.0  # [wavelengths]
LENS_FRESNEL_NUMBER = 10.0  # [-] f = a²/(λ F) = 160 λ, numerical aperture 0.25
LENS_EDGE_THICKNESS = 2.0  # [wavelengths]
LENS_RESOLUTIONS = {
    "2nd order": (12, 15, 18, 20, 24, 30),
    "4th order": (6, 8, 10, 12, 15, 18, 24),
}  # [cells per vacuum wavelength]


def lens_scene(cells_per_wavelength: float):
    """V3's Scene (tests/test_solver_validation.py) at the given resolution. Returns (Scene,
    paraxial focus x [m], focal length [m], rear vertex x [m])."""
    from wave_dojo.model import (
        ContinuousWave,
        CustomIndexMaterial,
        EdgeKind,
        Edges,
        Lens,
        LineSource,
        Pose,
        Scene,
        Source,
    )

    wavelength = LENS_WAVELENGTH
    half_aperture = LENS_HALF_APERTURE * wavelength  # [m]
    focal_length = half_aperture**2 / (LENS_FRESNEL_NUMBER * wavelength)  # [m]
    radius = focal_length * (LENS_INDEX - 1)  # [m]
    sag = radius - math.sqrt(radius**2 - half_aperture**2)  # [m]
    thickness = sag + LENS_EDGE_THICKNESS * wavelength  # [m]
    front_vertex_x = 8 * wavelength  # [m]
    rear_vertex_x = front_vertex_x + thickness  # [m]
    back_focal_distance = focal_length * (1 - (LENS_INDEX - 1) * thickness / (LENS_INDEX * radius))
    focus_x = rear_vertex_x + back_focal_distance  # [m]
    height = 2 * half_aperture + 20 * wavelength  # [m]
    width = focus_x + 30 * wavelength  # [m]
    scene = Scene(
        width=width,
        height=height,
        cell_size=wavelength / cells_per_wavelength,
        design_wavelength=wavelength,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=[
            Lens(
                pose=Pose(x=front_vertex_x + thickness / 2, y=height / 2),
                radius_1=radius,
                radius_2=math.inf,
                centre_thickness=thickness,
                clear_aperture=2 * half_aperture,
                material=CustomIndexMaterial(refractive_index=LENS_INDEX),
            )
        ],
        sources=[
            Source(
                pose=Pose(x=front_vertex_x - 4 * wavelength, y=height / 2),
                amplitude=1.0,
                shape=LineSource(length=2 * half_aperture),
                time_signal=ContinuousWave.with_default_ramp(wavelength),
            )
        ],
    )
    return scene, focus_x, focal_length, rear_vertex_x


def steady_axial_intensity(
    stencil: Stencil, scene, axis_y: float, first_x: float, last_x: float, path_length: float
) -> dict:
    """Run a Scene with one Continuous Wave Line Source on the prototype kernel until it is
    steady, then fit |U|² [u²] over two Periods in the row of cells containing y = axis_y [m],
    for the cells whose centres lie in [first_x, last_x] [m]. ``path_length`` [m] is the longest
    light path in the Scene: the run settles for 1.1 times it plus 10 Periods.

    Medium, Sponge Layer and the Line Source's cells come from the real rasterizer and
    ``grid_source``. For the 4th-order stencil the time step is shorter: the step coefficients
    use its Courant number, the Source's phase per step is recomputed, and its strengths are
    scaled by the ratio of the step coefficients. That keeps the amplitude within a few % of A
    (the exact normalization needs the 9-point lattice factor), which does not move a focus.
    """
    from wave_dojo.model import SPEED_OF_LIGHT
    from wave_dojo.raster import rasterize
    from wave_dojo.solver import Medium
    from wave_dojo.solver.sources import grid_source, quantized_phase_per_step, signal_rate

    wavelength = scene.design_wavelength
    cell_size = scene.cell_size
    rasterized = rasterize(scene)
    medium = Medium.from_rasterized(rasterized, wavelength)
    courant = stencil.courant_number  # [-]
    time_step = courant * cell_size / SPEED_OF_LIGHT  # [s]
    step_coefficient = courant**2 * medium.coefficient.astype(np.float64)  # [-] C
    # Materials plus Sponge Layer (since WP1.13 the Medium keeps the Sponge Layer apart)
    half_damping = rasterized.total_damping().astype(np.float64) * time_step / 2  # [-] d

    line = grid_source(scene.sources[0], medium, wavelength)
    assert not np.any(line.delay), "a Line Source has no delays"
    real_courant_squared = SECOND_ORDER.courant_number**2  # [-] what grid_source assumed
    strength = line.strength * courant**2 / real_courant_squared  # [u]
    angular_frequency = 2 * math.pi * SPEED_OF_LIGHT / wavelength  # [rad/s]
    phase_per_step = quantized_phase_per_step(angular_frequency * time_step)  # [rad]
    steps_per_period = 2 * math.pi / phase_per_step  # [-]
    intensity_rate = time_step / (2 * wavelength / SPEED_OF_LIGHT)  # [-] Δt/τ_I

    row = math.floor((axis_y - medium.origin[1]) / cell_size)
    first_cell = math.ceil((first_x - medium.origin[0]) / cell_size - 0.5)
    last_cell = math.floor((last_x - medium.origin[0]) / cell_size - 0.5)
    sample_count = last_cell - first_cell + 1
    positions_x = medium.origin[0] + (first_cell + np.arange(sample_count) + 0.5) * cell_size

    solver = PrototypeSolver(
        stencil,
        step_coefficient,
        half_damping,
        intensity_rate,
        (line.cell_x, line.cell_y, strength),
    )
    started = time.perf_counter()
    settle_periods = 1.1 * path_length / wavelength + 10  # [-]
    settle_steps = round(settle_periods * steps_per_period)
    sample_steps = round(2 * steps_per_period)
    phases = np.empty(sample_steps)  # [rad]
    samples = np.empty((sample_steps, sample_count))  # [u]
    try:
        for step_number in range(settle_steps + sample_steps):
            if step_number >= settle_steps:
                index = step_number - settle_steps
                phases[index] = step_number * phase_per_step
                samples[index] = solver.row(row, first_cell, sample_count)
            theta = np.array(step_number * phase_per_step)  # [rad]
            rate = float(signal_rate(line.signal_kind, theta, line.ramp_phase))
            solver.step(rate)
        solver.ti.sync()
    finally:
        solver.close()
    elapsed = time.perf_counter() - started  # [s]

    basis = np.stack([np.cos(phases), np.sin(phases), np.ones(sample_steps)], axis=1)
    coefficients, *_ = np.linalg.lstsq(basis, samples, rcond=None)
    complex_field = coefficients[0] - 1j * coefficients[1]  # [u] U, u = Re(U e^(iθ))
    intensity = np.abs(complex_field) ** 2  # [u²] |U|²
    return {
        "positions_x": positions_x,
        "complex_field": complex_field,
        "intensity": intensity,
        "peak_x": peak_position(positions_x, intensity),
        "peak_amplitude": math.sqrt(intensity.max()),
        "cells": medium.shape[0] * medium.shape[1],
        "steps": settle_steps + sample_steps,
        "seconds": elapsed,
    }


def peak_position(positions_x: np.ndarray, intensity: np.ndarray) -> float:
    """x [m] of the intensity maximum: the vertex of a parabola through the largest sample and
    its two neighbours (equally spaced positions)."""
    peak = int(np.argmax(intensity))
    left, middle, right = intensity[peak - 1 : peak + 2]
    shift = 0.5 * (left - right) / (left - 2 * middle + right)  # [samples]
    return float(positions_x[peak] + shift * (positions_x[1] - positions_x[0]))


def run_lens_case(stencil: Stencil, cells_per_wavelength: float) -> dict[str, float]:
    """The V3 measurement (steady |U|² on the axis, parabola vertex of the peak) with the
    prototype kernel. Returns the peak position relative to the paraxial focus in units of f,
    the peak amplitude and the run's size."""
    scene, focus_x, focal_length, rear_vertex_x = lens_scene(cells_per_wavelength)
    wavelength = scene.design_wavelength
    case = steady_axial_intensity(
        stencil,
        scene,
        axis_y=scene.height / 2,
        first_x=rear_vertex_x + 2 * wavelength,
        last_x=scene.width - 3 * wavelength,
        path_length=scene.width,
    )
    case["peak_error"] = (case["peak_x"] - focus_x) / focal_length
    return case


def crossing_resolution(resolutions, deviations, tolerance: float) -> float:
    """The resolution [cells/λ] from which on |deviation| stays ≤ tolerance, interpolated
    linearly in 1/N² between the measured points. If even the finest misses it, extrapolated
    with deviation = a + b/N² through the two finest points (NaN if that never gets there)."""
    resolutions = np.asarray(resolutions, dtype=float)
    deviations = np.asarray(deviations, dtype=float)
    magnitudes = np.abs(deviations)
    if magnitudes[-1] > tolerance:
        inverse_squares = 1 / resolutions[-2:] ** 2
        slope = (deviations[-1] - deviations[-2]) / (inverse_squares[1] - inverse_squares[0])
        limit = deviations[-1] - slope * inverse_squares[1]
        if abs(limit) >= tolerance:
            return float("nan")
        target = math.copysign(tolerance, deviations[-1])
        return float(1 / math.sqrt((target - limit) / slope))
    index = len(magnitudes) - 1
    while index > 0 and magnitudes[index - 1] <= tolerance:
        index -= 1
    if index == 0:
        return float(resolutions[0])  # already within at the coarsest: an upper bound
    coarse, fine = 1 / resolutions[index - 1] ** 2, 1 / resolutions[index] ** 2
    fraction = (magnitudes[index - 1] - tolerance) / (magnitudes[index - 1] - magnitudes[index])
    return float(1 / math.sqrt(coarse + fraction * (fine - coarse)))


def run_lens() -> dict[str, float]:
    from wave_dojo.solver.taichi_solver import initialize_taichi

    initialize_taichi()
    exact = continuum_peak(
        LENS_HALF_APERTURE,
        LENS_HALF_APERTURE**2 / LENS_FRESNEL_NUMBER,
        LENS_EDGE_THICKNESS,
        LENS_INDEX,
    )
    exact_error = (exact["peak"] - exact["back_focal_distance"]) / exact["focal_length"]
    print("PART 2: V3 Lens focus (f = 160 λ, NA 0.25, n = 1.5) against resolution")
    print(f"  exact 2D physics: intensity peak {exact_error:+.2%} of f from the paraxial focus")
    print(
        "  stencil    cells/λ  in glass  peak − paraxial  peak − exact  amplitude"
        "  cells  steps  time"
    )
    results = {}
    for stencil in STENCILS:
        deviations = []
        resolutions = LENS_RESOLUTIONS[stencil.name]
        for resolution in resolutions:
            case = run_lens_case(stencil, resolution)
            deviation = case["peak_error"] - exact_error
            deviations.append(deviation)
            print(
                f"  {stencil.name}  {resolution:7d}  {resolution / LENS_INDEX:8.1f}"
                f"  {case['peak_error']:+14.2%}  {deviation:+12.2%}"
                f"  {case['peak_amplitude']:7.2f} A"
                f"  {case['cells'] / 1e6:5.1f}M  {case['steps']:5d}  {case['seconds']:5.1f} s"
            )
        results[stencil.name] = (resolutions, deviations)
    second_resolutions, second_deviations = results[SECOND_ORDER.name]
    today = float(
        np.interp(
            1 / DEFAULT_RESOLUTION**2,
            1 / np.asarray(second_resolutions[::-1], dtype=float) ** 2,
            np.asarray(second_deviations[::-1]),
        )
    )
    print(f"  2nd order at the default {DEFAULT_RESOLUTION:.0f} cells/λ: {today:+.2%} of f off")
    summary = {"today": today}
    for label, tolerance in (("as today", abs(today)), ("2% of f", 0.02), ("1% of f", 0.01)):
        line = f"  resolution for |peak − exact| ≤ {tolerance:.2%} ({label}):"
        for stencil in STENCILS:
            resolutions, deviations = results[stencil.name]
            needed = crossing_resolution(resolutions, deviations, tolerance)
            summary[f"{stencil.name} {label}"] = needed
            extrapolated = " (extrapolated)" if needed > resolutions[-1] else ""
            line += f"  {stencil.name} {needed:.1f} cells/λ{extrapolated}"
        print(line)
    print()
    return summary


# ============================================
# PART 2b: CURVED MIRROR FOCUS AGAINST RESOLUTION
# Reflective cells are staircased (SPEC §3.2), so a coarser grid makes a rougher mirror, with
# either stencil. No exact reference: the runs are compared with the finest one.
# ============================================

MIRROR_HALF_APERTURE = 20.0  # [wavelengths]
MIRROR_FOCAL_LENGTH = 60.0  # [wavelengths] R = −2 f, numerical aperture 0.33
MIRROR_THICKNESS = 1.0  # [wavelengths] at least 2 cells at every resolution below
MIRROR_RESOLUTIONS = {
    "2nd order": (20, 32),
    "4th order": (8, 10, 12, 16, 24, 32),
}  # [cells per vacuum wavelength]


def mirror_scene(cells_per_wavelength: float):
    """A concave Curved Mirror lit by a plane wave from −x. Returns (Scene, paraxial focus x [m],
    focal length [m], vertex x [m])."""
    from wave_dojo.model import (
        ContinuousWave,
        CurvedMirror,
        EdgeKind,
        Edges,
        LineSource,
        Pose,
        Scene,
        Source,
    )

    wavelength = LENS_WAVELENGTH  # [m]
    half_aperture = MIRROR_HALF_APERTURE * wavelength  # [m]
    focal_length = MIRROR_FOCAL_LENGTH * wavelength  # [m]
    thickness = MIRROR_THICKNESS * wavelength  # [m]
    source_x = 5 * wavelength  # [m]
    vertex_x = source_x + focal_length + 15 * wavelength  # [m]
    height = 2 * half_aperture + 20 * wavelength  # [m]
    scene = Scene(
        width=vertex_x + thickness + 4 * wavelength,
        height=height,
        cell_size=wavelength / cells_per_wavelength,
        design_wavelength=wavelength,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=[
            CurvedMirror(
                pose=Pose(x=vertex_x + thickness / 2, y=height / 2),
                radius=-2 * focal_length,  # concave toward light from −x
                clear_aperture=2 * half_aperture,
                thickness=thickness,
            )
        ],
        sources=[
            Source(
                pose=Pose(x=source_x, y=height / 2),
                amplitude=1.0,
                shape=LineSource(length=2 * half_aperture),
                time_signal=ContinuousWave.with_default_ramp(wavelength),
            )
        ],
    )
    return scene, vertex_x - focal_length, focal_length, vertex_x


def run_mirror() -> None:
    from wave_dojo.solver.taichi_solver import initialize_taichi

    initialize_taichi()
    print(
        f"PART 2b: concave Curved Mirror focus (f = {MIRROR_FOCAL_LENGTH:.0f} λ, NA "
        f"{MIRROR_HALF_APERTURE / MIRROR_FOCAL_LENGTH:.2f}, staircased) against resolution"
    )
    cases = []
    for stencil in STENCILS:
        for resolution in MIRROR_RESOLUTIONS[stencil.name]:
            scene, focus_x, focal_length, vertex_x = mirror_scene(resolution)
            wavelength = scene.design_wavelength
            runs = [
                steady_axial_intensity(
                    stencil,
                    scene_variant,
                    axis_y=scene.height / 2,
                    first_x=focus_x - 0.4 * focal_length,
                    last_x=vertex_x - 5 * wavelength,
                    path_length=2 * scene.width,
                )
                for scene_variant in (scene, dataclasses.replace(scene, optical_elements=[]))
            ]
            # the soft Line Source's own wave runs along the axis too: subtract it, so only the
            # reflected wave remains (no λ/2 standing-wave fringes). Then divide by that free
            # wave's amplitude, which removes the 4th-order Source's approximate normalization.
            case = runs[0]
            reflected = runs[0]["complex_field"] - runs[1]["complex_field"]  # [u]
            incident = np.mean(np.abs(runs[1]["complex_field"]))  # [u]
            case["intensity"] = np.abs(reflected / incident) ** 2  # [-]
            case["peak_x"] = peak_position(case["positions_x"], case["intensity"])
            case["peak_amplitude"] = math.sqrt(case["intensity"].max())
            case["seconds"] += runs[1]["seconds"]
            case["peak_error"] = (case["peak_x"] - focus_x) / focal_length
            cases.append((stencil, resolution, case, focal_length, focus_x))
    _, _, finest, focal_length, focus_x = cases[-1]  # 4th order, finest
    window = np.abs(finest["positions_x"] - focus_x) < 0.3 * focal_length
    reference = finest["intensity"][window]
    print(
        "  stencil    cells/λ  peak − paraxial  peak − finest  peak amplitude  axial profile "
        "error  time"
    )
    for stencil, resolution, case, _, _ in cases:
        profile = np.interp(finest["positions_x"][window], case["positions_x"], case["intensity"])
        profile_error = np.sqrt(np.mean((profile - reference) ** 2)) / reference.max()
        print(
            f"  {stencil.name}  {resolution:7d}  {case['peak_error']:+15.2%}"
            f"  {case['peak_error'] - finest['peak_error']:+13.2%}"
            f"  {case['peak_amplitude'] / finest['peak_amplitude']:14.3f}"
            f"  {profile_error:20.2%}  {case['seconds']:5.1f} s"
        )
    print(
        "  The reflected wave only, in units of the incident amplitude. Peak amplitude relative to "
        "the finest run; axial profile error: RMS difference of |U|² within ±0.3 f of the focus, "
        "over the finest run's peak"
    )
    print()


# ============================================
# PART 3: LEAKAGE THROUGH A REFLECTIVE LAYER
# A Pulse-like packet (Gaussian envelope, width 2 λ) built from exact discrete plane waves, so it
# moves one way only. Layers of m cells with coefficient 0, as the rasterizer marks them.
# ============================================

LEAKAGE_RING_WAVELENGTHS = 40.0  # [-] length of the periodic grid along the propagation
LEAKAGE_ENVELOPE_WAVELENGTHS = 1.5  # [-] envelope width (standard deviation)
LEAKAGE_TRAVEL = 0.4  # [-] the packet's centre travels this fraction of the ring (from 1/4)
LEAKAGE_WINDOW_END = 0.8  # [-] the leaked wave is measured from the layer up to here, so the
# reflected wave, spread by dispersion, cannot wrap around into the window


def numpy_step(field, previous_field, step_coefficient, stencil: Stencil) -> np.ndarray:
    """u^(n+1) of the undamped leapfrog, every index wrapped (float64 reference)."""
    laplacian = 2.0 * stencil.weights[0] * field
    for offset, weight in enumerate(stencil.weights[1:], start=1):
        laplacian = laplacian + weight * (
            np.roll(field, offset, axis=0)
            + np.roll(field, -offset, axis=0)
            + np.roll(field, offset, axis=1)
            + np.roll(field, -offset, axis=1)
        )
    return 2.0 * field - previous_field + step_coefficient * laplacian


def packet_profiles(stencil, length, carrier, envelope_width, wavevector_of):
    """Complex profiles f⁰, f⁻¹ [-] along a ring coordinate of ``length`` points, for a packet
    centred at length/4 that moves toward larger coordinates. ``carrier`` [rad per point] is the
    central wavenumber along the coordinate, ``wavevector_of(κ)`` maps a wavenumber along the
    coordinate to the grid wavevector (k_x, k_y) [rad per cell]."""
    coordinate = np.arange(length)
    envelope = np.exp(-((coordinate - length / 4) ** 2) / (2 * envelope_width**2))
    spectrum = np.fft.fft(envelope * np.exp(1j * carrier * coordinate))
    kappa = 2 * np.pi * np.fft.fftfreq(length)  # [rad per point]
    omega = step_phase(stencil, *wavevector_of(kappa))  # [rad] Ω ≥ 0, so +κ moves forward
    now = np.fft.ifft(spectrum)
    before = np.fft.ifft(spectrum * np.exp(1j * omega))  # one step earlier
    return now, before


def leakage(stencil: Stencil, resolution: float, angle: float, thickness: int, diagonal: bool):
    """Peak |u| behind a reflective layer over the incident peak [-], measured when the incident
    packet's centre would be 0.15 L past the layer. Axis layer: columns [L/2, L/2 + m) of an
    L × M grid, periodic y carries k_y = 2π/M, and the angle of incidence is rounded to fit
    (returned). Diagonal layer: cells with (ix − iy) mod L in [L/2, L/2 + m), normal incidence,
    on an L × L grid. The 2nd-order stencil cannot leak at all, so its value is the
    measurement's floor."""
    wavenumber = 2 * np.pi / resolution  # [rad per cell] vacuum
    courant = stencil.courant_number
    if diagonal:
        # along d = ix − iy one point is 1/√2 cell, and the wavevector is (κ, −κ)
        length = round(LEAKAGE_RING_WAVELENGTHS * resolution * math.sqrt(2))
        carrier = wavenumber / math.sqrt(2)
        width = LEAKAGE_ENVELOPE_WAVELENGTHS * resolution * math.sqrt(2)
        now, before = packet_profiles(stencil, length, carrier, width, lambda k: (k, -k))
        ix, iy = np.meshgrid(np.arange(length), np.arange(length), indexing="ij")
        coordinate = (ix - iy) % length
        field = now.real[coordinate]
        previous_field = before.real[coordinate]
        actual_angle = math.pi / 4
        steps = round(LEAKAGE_TRAVEL * length / math.sqrt(2) / courant)
    else:
        length = round(LEAKAGE_RING_WAVELENGTHS * resolution / math.cos(angle))
        if angle == 0.0:
            rows, wavevector_y = 1, 0.0
        else:
            rows = max(1, round(2 * np.pi / (wavenumber * math.sin(angle))))
            wavevector_y = 2 * np.pi / rows  # [rad per cell]
        actual_angle = math.asin(wavevector_y / wavenumber)
        carrier = math.sqrt(wavenumber**2 - wavevector_y**2)
        width = LEAKAGE_ENVELOPE_WAVELENGTHS * resolution
        now, before = packet_profiles(
            stencil, length, carrier, width, lambda k: (k, np.full_like(k, wavevector_y))
        )
        phase_y = np.exp(1j * wavevector_y * np.arange(rows))
        field = (now[:, None] * phase_y[None, :]).real
        previous_field = (before[:, None] * phase_y[None, :]).real
        coordinate = np.broadcast_to(np.arange(length)[:, None], field.shape)
        steps = round(LEAKAGE_TRAVEL * length / (courant * math.cos(actual_angle)))
    layer = (coordinate >= length // 2) & (coordinate < length // 2 + thickness)
    step_coefficient = np.where(layer, 0.0, courant**2)
    field[layer] = 0.0
    previous_field[layer] = 0.0
    incident = np.abs(field).max()
    for _ in range(steps):
        field, previous_field = numpy_step(field, previous_field, step_coefficient, stencil), field
    behind = (coordinate >= length // 2 + thickness) & (coordinate < LEAKAGE_WINDOW_END * length)
    return float(np.abs(field[behind]).max() / incident), actual_angle


def run_leakage() -> None:
    print("PART 3: peak amplitude behind a reflective layer m cells thick, over the incident peak")
    print("  layer           cells/λ  angle   " + "".join(f"{f'm = {m}':>18}" for m in (1, 2, 3)))
    cases = [
        ("along an axis", 10, 0.0, False),
        ("along an axis", 10, math.radians(45), False),
        ("along an axis", 10, math.radians(70), False),
        ("along an axis", 20, 0.0, False),
        ("along an axis", 20, math.radians(45), False),
        ("diagonal", 10, math.radians(45), True),
    ]
    for label, resolution, angle, diagonal in cases:
        results = {stencil.name: [] for stencil in STENCILS}
        for stencil in STENCILS:
            for thickness in (1, 2, 3):
                value, actual_angle = leakage(stencil, resolution, angle, thickness, diagonal)
                results[stencil.name].append(value)
        incidence = "normal" if diagonal else f"{math.degrees(actual_angle):5.1f}°"
        cells = "".join(
            f"{results[SECOND_ORDER.name][index]:>8.0e} / {results[FOURTH_ORDER.name][index]:<7.1e}"
            for index in range(3)
        )
        print(f"  {label:14}  {resolution:7d}  {incidence:6}  {cells}")
    print("  (each entry: 2nd order / 4th order. A diagonal layer of m cells is m/√2 cells thick.)")
    print()


# ============================================
# PART 4: COST PER CELL-UPDATE
# ============================================

COST_GRID = 2048  # [cells] per side
COST_STEPS = 2000  # [-] timed steps per repetition
COST_REPEATS = 3  # [-] the best repetition counts


def run_cost() -> dict[str, float]:
    from wave_dojo.solver.taichi_solver import initialize_taichi

    initialize_taichi()
    print(f"PART 4: prototype kernel throughput at {COST_GRID}², full Medium, no Sources")
    shape = (COST_GRID, COST_GRID)
    ix = np.arange(COST_GRID)[:, None]
    coefficient = np.where(ix < COST_GRID // 2, 1.0, 1 / GLASS_INDEX**2) * np.ones(shape)
    border = np.minimum(ix, COST_GRID - 1 - ix) * np.ones(shape)  # [cells]
    damping = np.where(border < 80, 0.01 * (1 - border / 80) ** 2, 0.0)  # [-] a sponge
    throughput = {}
    for stencil in STENCILS:
        step_coefficient = stencil.courant_number**2 * coefficient
        sources = (np.zeros(1), np.zeros(1), np.zeros(1))
        solver = PrototypeSolver(stencil, step_coefficient, damping, 0.01, sources)
        try:
            for _ in range(200):  # compile and warm up
                solver.step(0.0)
            solver.ti.sync()
            best = math.inf
            for _ in range(COST_REPEATS):
                started = time.perf_counter()
                for _ in range(COST_STEPS):
                    solver.step(0.0)
                solver.ti.sync()
                best = min(best, time.perf_counter() - started)
        finally:
            solver.close()
        rate = COST_GRID**2 * COST_STEPS / best  # [cell-updates/s]
        throughput[stencil.name] = rate
        print(
            f"  {stencil.name}: {rate / 1e9:.1f} G cell-updates/s, "
            f"{1e6 * best / COST_STEPS:.0f} µs per step, "
            f"reads {4 * stencil.reach + 1} values of u^n per cell"
        )
    ratio = throughput[FOURTH_ORDER.name] / throughput[SECOND_ORDER.name]
    print(
        "  Both move 28 bytes per cell-update from memory if the neighbours hit the cache "
        "(u^n, u^(n−1), I, C, d read; u^(n+1), I written). Measured speed ratio 4th/2nd: "
        f"{ratio:.2f}"
    )
    print()
    return {"throughput ratio": ratio}


# ============================================
# SUMMARY
# ============================================


def summarize(lens: dict[str, float], cost: dict[str, float]) -> None:
    print("SUMMARY: speed of the 4th-order scheme at equal V3 focus accuracy")
    print(
        "  tolerance        2nd cells/λ  4th cells/λ  fewer cell-updates  × throughput  = speed-up"
    )
    for label in ("as today", "2% of f", "1% of f"):
        second = lens[f"{SECOND_ORDER.name} {label}"]
        fourth = lens[f"{FOURTH_ORDER.name} {label}"]
        updates = cell_update_ratio(second, fourth)
        speed_up = updates * cost["throughput ratio"]
        print(
            f"  {label:15}  {second:11.1f}  {fourth:11.1f}  {updates:18.1f}"
            f"  {cost['throughput ratio']:12.2f}  {speed_up:9.1f}×"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    all_parts = ("dispersion", "lens", "mirror", "leakage", "cost")
    parser.add_argument("parts", nargs="*", choices=all_parts, help="default: all")
    parts = parser.parse_args().parts or all_parts
    lens = cost = None
    if "dispersion" in parts:
        run_dispersion()
    if "leakage" in parts:
        run_leakage()
    if "cost" in parts:
        cost = run_cost()
    if "lens" in parts:
        lens = run_lens()
    if "mirror" in parts:
        run_mirror()
    if lens is not None and cost is not None:
        summarize(lens, cost)


if __name__ == "__main__":
    main()
