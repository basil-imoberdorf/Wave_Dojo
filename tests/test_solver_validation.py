"""Validation tests V1 (plane-wave speed), V2 (Snell's law), V3 (Lens focus), V4 (Sponge Layer),
V5 (energy), V6 (determinism), V7 (Diffraction grating) and V8 (prism), SPEC §7 (WP1.5, V2 in
WP1.6, V3 in WP1.9, V4 in WP1.7, V7 in WP4.2, V8 in WP4.4a)."""

import math

import numpy as np
import pytest

from wave_dojo.app import indices_on_grid, wavelength_runs
from wave_dojo.model import (
    SPEED_OF_LIGHT,
    AbsorbingMaterial,
    BasicShape,
    Circle,
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    EdgeKind,
    Edges,
    GaussianBeam,
    Lens,
    LineSource,
    Polygon,
    Pose,
    Pulse,
    Rectangle,
    ReflectiveMaterial,
    Scene,
    Source,
)
from wave_dojo.raster import rasterize, rasterize_several
from wave_dojo.solver import (
    COURANT_NUMBER,
    COURANT_SQUARED,
    Medium,
    Solver,
    SolverGroup,
    SolverState,
    discrete_angular_frequency,
    discrete_energy,
)
from wave_dojo.solver.scheme import stencil_symbol

CELL_SIZE = 100e-9  # [m]
DESIGN_WAVELENGTH = 1e-6  # [m] 10 cells per vacuum wavelength
GLASS = CustomIndexMaterial(refractive_index=1.5)


def precompute_medium(scene: Scene) -> Medium:
    """What a Precompute loads into the solver, with n corrected for the grid (SPEC §3.2)."""
    rasterized = rasterize(scene, refractive_indices=indices_on_grid(scene))
    return Medium.from_rasterized(rasterized, scene.design_wavelength)


def lens_scene(cells_x: int, cells_y: int, edges: Edges, extra_elements=()) -> Scene:
    """A biconvex glass Lens, a concave mirror and a glass block in a Scene of the given size."""
    return Scene(
        width=cells_x * CELL_SIZE,
        height=cells_y * CELL_SIZE,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=edges,
        optical_elements=[
            Lens(
                pose=Pose(x=0.35 * cells_x * CELL_SIZE, y=0.5 * cells_y * CELL_SIZE),
                radius_1=40 * CELL_SIZE,
                radius_2=-40 * CELL_SIZE,
                centre_thickness=14 * CELL_SIZE,
                clear_aperture=40 * CELL_SIZE,
                material=GLASS,
            ),
            CurvedMirror(
                pose=Pose(x=0.85 * cells_x * CELL_SIZE, y=0.5 * cells_y * CELL_SIZE),
                radius=-60 * CELL_SIZE,
                clear_aperture=40 * CELL_SIZE,
                thickness=3 * CELL_SIZE,
            ),
            BasicShape(
                pose=Pose(x=0.6 * cells_x * CELL_SIZE, y=0.2 * cells_y * CELL_SIZE, angle=0.4),
                geometry=Rectangle(width=20 * CELL_SIZE, height=10 * CELL_SIZE),
                material=CustomIndexMaterial(refractive_index=2.0),
            ),
            *extra_elements,
        ],
    )


def gaussian_state(medium: Medium, centre_cells, width_cells, shift_cells=0.0) -> SolverState:
    """A Gaussian bump u^n, with u^(n−1) the same bump shifted along −x (a moving bump)."""
    cells_x, cells_y = medium.shape
    ix, iy = np.meshgrid(np.arange(cells_x), np.arange(cells_y), indexing="ij")
    transparent = ~medium.reflective_mask

    def bump(offset_x: float) -> np.ndarray:
        distance_squared = (ix - centre_cells[0] + offset_x) ** 2 + (iy - centre_cells[1]) ** 2
        return np.exp(-distance_squared / (2 * width_cells**2)) * transparent

    return SolverState(
        step_number=0,
        field=bump(0.0),
        previous_field=bump(shift_cells),
        intensity=np.zeros(medium.shape),
    )


# ============================================
# V1: plane-wave speed
# ============================================


@pytest.mark.parametrize(
    ("cells_x", "cells_y", "modes_x", "modes_y", "refractive_index"),
    [
        pytest.param(200, 4, 20, 0, 1.0, id="along x, vacuum"),
        pytest.param(4, 200, 0, 20, 1.0, id="along y, vacuum"),
        pytest.param(200, 4, 20, 0, 1.5, id="along x, glass"),
        pytest.param(100, 100, 7, 7, 1.0, id="diagonal, vacuum"),
    ],
)
def test_v1_plane_wave_travels_at_the_discrete_phase_velocity(
    solver_class, cells_x, cells_y, modes_x, modes_y, refractive_index
):
    """A plane wave on a periodic grid, started with the *continuous* speed c₀/n, must travel at
    the scheme's own discrete phase velocity within 0.1% (SPEC §7 V1). 10 cells per vacuum
    wavelength, the default resolution."""
    shape = (cells_x, cells_y)
    medium = Medium(
        coefficient=np.full(shape, 1 / refractive_index**2),
        damping=np.zeros(shape),
        cell_size=CELL_SIZE,
        intensity_time_constant=1e-14,
    )
    wavevector_x = 2 * math.pi * modes_x / (cells_x * CELL_SIZE)  # [rad/m]
    wavevector_y = 2 * math.pi * modes_y / (cells_y * CELL_SIZE)  # [rad/m]
    wavenumber = math.hypot(wavevector_x, wavevector_y)  # [rad/m]
    time_step = medium.time_step  # [s]

    ix, iy = np.meshgrid(np.arange(cells_x), np.arange(cells_y), indexing="ij")
    phase = (wavevector_x * ix + wavevector_y * iy) * CELL_SIZE  # [rad]
    continuous_step_phase = math.sqrt(COURANT_SQUARED) / refractive_index * wavenumber * CELL_SIZE
    state = SolverState(
        step_number=0,
        field=np.cos(phase),  # cos(k·x − ωt) at t = 0
        previous_field=np.cos(phase + continuous_step_phase),  # at t = −Δt, continuous ω
        intensity=np.zeros(shape),
    )
    projection_kernel = np.exp(-1j * phase)

    steps_per_sample = 2  # phase advances < 1 rad between samples
    sample_count = 400  # about 50 Periods in vacuum
    sample_steps = np.arange(sample_count) * steps_per_sample
    measured_phase = np.empty(sample_count)  # [rad]
    with solver_class(medium) as solver:
        solver.set_state(state)
        for sample in range(sample_count):
            if sample:
                solver.step(steps_per_sample)
            measured_phase[sample] = np.angle(np.sum(solver.get_state().field * projection_kernel))
    # cos(k·x − ωt) projects onto exp(−i k·x) with phase −ωt
    phase_per_step = -np.polyfit(sample_steps, np.unwrap(measured_phase), 1)[0]  # [rad]
    measured_velocity = phase_per_step / time_step / wavenumber  # [m/s]

    discrete_velocity = (
        discrete_angular_frequency(wavevector_x, wavevector_y, CELL_SIZE, refractive_index)
        / wavenumber
    )  # [m/s]
    continuous_velocity = SPEED_OF_LIGHT / refractive_index  # [m/s]
    print(
        f"V1: measured/discrete - 1 = {measured_velocity / discrete_velocity - 1:+.1e}, "
        f"discrete/continuous - 1 = {discrete_velocity / continuous_velocity - 1:+.1e}"
    )
    # the test can tell the discrete speed from the continuous one. The fourth-order scheme is
    # close to the continuum (+0.16% in glass at 10 cells per vacuum wavelength, where its time
    # and space errors nearly cancel), but the measurement is good to about 2e-7
    discrete_error = abs(discrete_velocity / continuous_velocity - 1)  # [-]
    assert discrete_error > 1e-3
    assert abs(measured_velocity / discrete_velocity - 1) < 0.01 * discrete_error
    assert measured_velocity == pytest.approx(discrete_velocity, rel=1e-3)


# ============================================
# V2: Snell's law
# ============================================


def beam_energy_angle(amplitude, centres_x, centres_y, columns) -> float:
    """Direction [rad] of the beam's energy: the line through each column's centroid of |U|²."""
    intensity = np.abs(amplitude) ** 2
    centroids = []
    for column in columns:
        profile = intensity[column]
        peak = np.argmax(profile)
        window = slice(max(peak - 80, 0), peak + 81)  # ±5 vacuum wavelengths at 16 cells each
        centroids.append(np.sum(profile[window] * centres_y[window]) / np.sum(profile[window]))
    slope = np.polyfit(centres_x[columns], np.array(centroids), 1)[0]  # [-]
    return math.atan(slope)


def beam_wavevector_angle(amplitude, columns, rows, cell_size) -> float:
    """Direction [rad] of the beam's wavevector: the peak of the windowed, zero-padded 2D
    spectrum of U (time dependence e^(−iωt), so a wave e^(ik·x) peaks at +k)."""
    padding = 8  # [-] interpolates the spectrum, so the peak is found to a fraction of a bin
    window = np.outer(np.hanning(columns.size), np.hanning(rows.size))
    spectrum = np.abs(
        np.fft.fft2(
            amplitude[np.ix_(columns, rows)] * window,
            s=(padding * columns.size, padding * rows.size),
        )
    )
    peak_x, peak_y = np.unravel_index(np.argmax(spectrum), spectrum.shape)
    wavenumber_x = np.fft.fftfreq(padding * columns.size, cell_size)[peak_x]  # [1/m]
    wavenumber_y = np.fft.fftfreq(padding * rows.size, cell_size)[peak_y]  # [1/m]
    return math.atan2(wavenumber_y, wavenumber_x)


def test_v2_gaussian_beam_refracts_at_snells_angle(solver_class):
    """A collimated Gaussian Beam at 30° onto a flat n = 1.5 half-space refracts at
    asin(sin 30° / 1.5) = 19.47° within 1° (SPEC §7 V2).

    16 cells per vacuum wavelength (10.7 in glass), w₀ = 4λ (Rayleigh range 50λ in vacuum, 75λ
    in glass). U is the complex steady-state amplitude, fitted over two Periods.

    The grid is slightly anisotropic, so its energy does not flow exactly along the wavevector.
    Both directions are checked (measured in WP4.3, with n corrected for the grid):
    - wavevector, the quantity Snell's law constrains (k_y is conserved across the interface):
      19.52° (incident 30.26°). It is read from a spectrum with steps of about 0.3°, so it can't
      show the correction, which is 0.01° at this resolution;
    - energy, the beam a user sees: 19.43° (19.42° without the correction).
    """
    wavelength = 1e-6  # [m]
    cell_size = wavelength / 16  # [m]
    width = 50 * wavelength  # [m]
    height = 60 * wavelength  # [m]
    interface_x = 25 * wavelength  # [m] the glass fills x > interface_x
    hit_y = 22 * wavelength  # [m] where the beam's axis meets the interface
    incidence = math.radians(30.0)  # [rad]
    source_distance = 15 * wavelength  # [m] from the Source to the interface, along the axis
    glass = BasicShape(
        pose=Pose(x=interface_x + 20 * wavelength, y=height / 2),
        geometry=Rectangle(width=40 * wavelength, height=2 * height),  # clipped at the Scene
        material=CustomIndexMaterial(refractive_index=1.5),
    )
    beam = Source(
        pose=Pose(
            x=interface_x - source_distance * math.cos(incidence),
            y=hit_y - source_distance * math.sin(incidence),
            angle=incidence,
        ),
        amplitude=1.0,
        shape=GaussianBeam(waist=4 * wavelength),
        time_signal=ContinuousWave.with_default_ramp(wavelength),
    )
    scene = Scene(
        width=width,
        height=height,
        cell_size=cell_size,
        design_wavelength=wavelength,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=[glass],
        sources=[beam],
    )
    medium = precompute_medium(scene)
    centres_x = medium.origin[0] + (np.arange(medium.shape[0]) + 0.5) * cell_size  # [m]
    centres_y = medium.origin[1] + (np.arange(medium.shape[1]) + 0.5) * cell_size  # [m]
    with solver_class(medium) as solver:
        solver.load_sources(scene.sources, wavelength)
        phase_per_step = solver.sources[0].phase_per_step  # [rad]
        steps_per_period = 2 * math.pi / phase_per_step  # [-]
        # the far end of the glass is 15λ + 1.5 × 25λ of optical path away; then settle
        solver.step(round(65 * steps_per_period))
        sample_count = round(2 * steps_per_period)
        phases = np.empty(sample_count)  # [rad]
        samples = np.empty((sample_count, *medium.shape), dtype=np.float32)
        for sample in range(sample_count):
            phases[sample] = solver.step_number * phase_per_step
            samples[sample] = solver.get_state().field
            solver.step(1)
    basis = np.stack([np.cos(phases), np.sin(phases), np.ones(sample_count)], axis=1)
    coefficients, *_ = np.linalg.lstsq(basis, samples.reshape(sample_count, -1), rcond=None)
    # u = a cos ωt + b sin ωt = Re[(a + ib) e^(−iωt)]
    amplitude = (coefficients[0] + 1j * coefficients[1]).reshape(medium.shape)

    def between(centres: np.ndarray, low: float, high: float) -> np.ndarray:
        return np.flatnonzero((centres > low * wavelength) & (centres < high * wavelength))

    # incident beam: between the Source and the interface, clear of the reflected beam's centre
    incident_wavevector = beam_wavevector_angle(
        amplitude, between(centres_x, 15, 22), between(centres_y, 9, 24), cell_size
    )
    # refracted beam: in the glass, away from the interface and from the far Sponge Layer
    refracted_columns = between(centres_x, 29, 43)
    refracted_energy = beam_energy_angle(amplitude, centres_x, centres_y, refracted_columns)
    refracted_wavevector = beam_wavevector_angle(
        amplitude, refracted_columns, between(centres_y, 17, 37), cell_size
    )
    expected = math.degrees(math.asin(math.sin(incidence) / 1.5))  # [°] 19.47
    print(
        f"V2: incident wavevector {math.degrees(incident_wavevector):.2f}°, refracted "
        f"wavevector {math.degrees(refracted_wavevector):.2f}°, refracted energy "
        f"{math.degrees(refracted_energy):.2f}° (Snell {expected:.2f}°)"
    )
    assert math.degrees(incident_wavevector) == pytest.approx(30.0, abs=0.5)
    assert math.degrees(refracted_wavevector) == pytest.approx(expected, abs=1.0)
    assert math.degrees(refracted_energy) == pytest.approx(expected, abs=1.0)


# ============================================
# V3: Lens focus
# ============================================

# Exact 2D physics puts the intensity peak of the V3 Lens 3.77% of f short of the paraxial focus
# (spherical aberration and the diffraction focal shift; studies/lens_focus_reference.py)
V3_CONTINUUM_PEAK_ERROR = -0.0377  # [-] (peak − paraxial focus) / f
V3_CELLS_PER_WAVELENGTH_IN_GLASS = 6.0  # [-] the resolution warning threshold (SPEC §3.3)


def thick_lens_focus(
    radius_1: float, radius_2: float, thickness: float, refractive_index: float
) -> tuple[float, float]:
    """(effective focal length [m], back focal distance [m]) of a thick Lens in vacuum, by the
    lensmaker's equation. A flat surface has radius ``math.inf``."""
    n = refractive_index
    power = (n - 1) * (
        1 / radius_1 - 1 / radius_2 + (n - 1) * thickness / (n * radius_1 * radius_2)
    )  # [1/m]
    focal_length = 1 / power  # [m]
    return focal_length, focal_length * (1 - (n - 1) * thickness / (n * radius_1))


def test_v3_plano_convex_lens_focuses_within_10_percent_of_the_thick_lens_focal_length(
    solver_class,
):
    """A plane wave through a plano-convex Lens, n = 1.5, curved side first: the intensity peak
    on the axis lies within 10% of f from the thick-lens focus (SPEC §7 V3).

    Half aperture a = 40λ and f = 160λ: Fresnel number a²/(λf) = 10, numerical aperture 0.25.
    9 cells per vacuum wavelength, which is 6 in the glass: the resolution warning threshold,
    the worst case a user is allowed without a warning. The Line Source is as long as the
    aperture, so no light passes beside the Lens. |U|² is the steady-state intensity (the
    Intensity view's moving average of u² tends to |U|²/2), fitted over two Periods.

    Measured peak against the paraxial focus, in % of f:
    - exact 2D physics: −3.77 (marginal rays −7.80),
    - fourth-order scheme at 9 cells per wavelength: −5.16, so 1.39% of f short of the exact
      peak. It was −6.00, 2.23% short, before n was corrected for the grid (WP4.3), which made the
      glass look slightly denser. On fine grids both converge to the same −0.2% residual.
    """
    wavelength = 1e-6  # [m]
    refractive_index = 1.5  # [-]
    cell_size = wavelength / (V3_CELLS_PER_WAVELENGTH_IN_GLASS * refractive_index)  # [m]
    half_aperture = 40 * wavelength  # [m]
    fresnel_number = 10.0  # [-]
    focal_length = half_aperture**2 / (fresnel_number * wavelength)  # [m] 160 λ
    radius = focal_length * (refractive_index - 1)  # [m] plano-convex: f = R / (n − 1)
    sag = radius - math.sqrt(radius**2 - half_aperture**2)  # [m]
    thickness = sag + 2 * wavelength  # [m] edge thickness 2 λ
    front_vertex_x = 8 * wavelength  # [m]
    rear_vertex_x = front_vertex_x + thickness  # [m]
    thick_focal_length, back_focal_distance = thick_lens_focus(
        radius, math.inf, thickness, refractive_index
    )
    assert thick_focal_length == pytest.approx(focal_length)  # flat rear: f is independent of t
    focus_x = rear_vertex_x + back_focal_distance  # [m] paraxial focus
    height = 2 * half_aperture + 20 * wavelength  # [m]
    width = focus_x + 30 * wavelength  # [m]
    lens = Lens(
        pose=Pose(x=front_vertex_x + thickness / 2, y=height / 2),
        radius_1=radius,  # centre of curvature on the +x side: convex toward the light
        radius_2=math.inf,
        centre_thickness=thickness,
        clear_aperture=2 * half_aperture,
        material=CustomIndexMaterial(refractive_index=refractive_index),
    )
    plane_wave = Source(
        pose=Pose(x=front_vertex_x - 4 * wavelength, y=height / 2),
        amplitude=1.0,
        shape=LineSource(length=2 * half_aperture),
        time_signal=ContinuousWave.with_default_ramp(wavelength),
    )
    scene = Scene(
        width=width,
        height=height,
        cell_size=cell_size,
        design_wavelength=wavelength,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=[lens],
        sources=[plane_wave],
    )
    medium = precompute_medium(scene)
    with solver_class(medium) as solver:
        solver.load_sources(scene.sources, wavelength)
        # the row of cells along the axis, from 2 λ behind the Lens to 3 λ before the Edge,
        # read in one sample_line call through the cell centres (exact there)
        row = math.floor((height / 2 - medium.origin[1]) / cell_size)
        first_x = math.floor((rear_vertex_x + 2 * wavelength - medium.origin[0]) / cell_size)
        last_x = math.floor((width - 3 * wavelength - medium.origin[0]) / cell_size)
        sample_count = last_x - first_x + 1
        centre_y = medium.origin[1] + (row + 0.5) * cell_size  # [m]
        first = (medium.origin[0] + (first_x + 0.5) * cell_size, centre_y)
        last = (medium.origin[0] + (last_x + 0.5) * cell_size, centre_y)
        positions_x = first[0] + np.arange(sample_count) * cell_size  # [m]

        phase_per_step = solver.sources[0].phase_per_step  # [rad]
        steps_per_period = 2 * math.pi / phase_per_step  # [-]
        settle_periods = 1.1 * width / wavelength + 10  # [-] cross the Scene, then settle
        solver.step(round(settle_periods * steps_per_period))
        time_samples = round(2 * steps_per_period)
        phases = np.empty(time_samples)  # [rad]
        samples = np.empty((time_samples, sample_count))  # [u]
        for index in range(time_samples):
            phases[index] = solver.step_number * phase_per_step
            samples[index] = solver.sample_line(first, last, sample_count)
            solver.step(1)
    basis = np.stack([np.cos(phases), np.sin(phases), np.ones(time_samples)], axis=1)
    coefficients, *_ = np.linalg.lstsq(basis, samples, rcond=None)
    intensity = coefficients[0] ** 2 + coefficients[1] ** 2  # [u²] |U|²
    peak = int(np.argmax(intensity))
    left, middle, right = intensity[peak - 1 : peak + 2]
    shift = 0.5 * (left - right) / (left - 2 * middle + right)  # [cells] parabola vertex
    peak_x = positions_x[peak] + shift * cell_size  # [m]
    peak_error = (peak_x - focus_x) / focal_length  # [-]
    print(
        f"V3: f = {focal_length / wavelength:.1f} λ, intensity peak {peak_error:+.2%} of f from "
        f"the thick-lens focus (exact 2D physics {V3_CONTINUUM_PEAK_ERROR:+.2%}), peak "
        f"amplitude {math.sqrt(intensity.max()):.2f} A"
    )
    assert abs(peak_error) < 0.10
    # regression guard: the grid shortens the focus by its dispersion (1.4% of f here, 2.2% with
    # the uncorrected n), it never lengthens it
    assert -0.018 < peak_error - V3_CONTINUUM_PEAK_ERROR < 0.0
    assert intensity.max() > 25  # it really focuses: about 6.2 A on the axis


# ============================================
# V4: Sponge Layer
# ============================================

V4_PERIODS_TO_THE_EDGE = 20.0  # [-] path of the beam axis from the Source to the right Edge
V4_EXTENSION_WAVELENGTHS = 24.0  # [-] the reference Scene is this much wider


def pulse_reflection(
    solver_class: type[Solver],
    angle: float,
    cells_per_wavelength: float,
    waist_wavelengths: float = 4.0,
    sponge_damping_max: float | None = None,
) -> float:
    """Reflected amplitude of a Pulse at the absorbing right Edge, relative to the incident one.

    A collimated Gaussian Beam Pulse (default width, 2 Periods) hits the right Edge at ``angle``
    [rad] from its normal. Every Edge is absorbing. A reference Scene is the same but
    V4_EXTENSION_WAVELENGTHS wider, so its right Edge is out of reach while we measure: until
    something comes back from there, u_test − u_reference in the test's visible Scene is exactly
    what the test's right Edge reflected. The other Edges act the same in both runs and cancel.

    Returns max |u_test − u_reference| over the visible Scene and time, divided by the incident
    max |u_reference| within 2 λ of the right Edge. ``sponge_damping_max`` [1/s]: None uses the
    default σ_max.
    """
    cell_size = DESIGN_WAVELENGTH / cells_per_wavelength  # [m]
    size = 48 * DESIGN_WAVELENGTH  # [m] visible width and height of the test Scene
    distance = V4_PERIODS_TO_THE_EDGE * DESIGN_WAVELENGTH  # [m] along the beam axis
    source = Source(
        pose=Pose(
            x=size - distance * math.cos(angle),
            y=size / 2 - distance * math.sin(angle) / 2,  # the beam hits the Edge above centre
            angle=angle,
        ),
        amplitude=1.0,
        shape=GaussianBeam(waist=waist_wavelengths * DESIGN_WAVELENGTH),
        time_signal=Pulse.with_default_width(DESIGN_WAVELENGTH),
    )
    absorbing = Edges.uniform(EdgeKind.ABSORBING)

    def solver_for(width: float) -> Solver:
        scene = Scene(
            width=width,
            height=size,
            cell_size=cell_size,
            design_wavelength=DESIGN_WAVELENGTH,
            edges=absorbing,
            sources=(source,),
        )
        rasterized = rasterize(scene, sponge_damping_max)
        solver = solver_class(Medium.from_rasterized(rasterized, DESIGN_WAVELENGTH))
        solver.load_sources(scene.sources, DESIGN_WAVELENGTH)
        return solver

    extended_width = size + V4_EXTENSION_WAVELENGTHS * DESIGN_WAVELENGTH  # [m]
    with solver_for(size) as test, solver_for(extended_width) as reference:
        # the left and bottom Sponge Layers are as wide in both grids, so the test's visible
        # cells have the same indices in both
        visible_cells = round(size / cell_size)  # [-] each way
        sponge_cells = round(-test.medium.origin[0] / cell_size)  # [-]
        visible = (
            slice(sponge_cells, sponge_cells + visible_cells),
            slice(sponge_cells, sponge_cells + visible_cells),
        )
        near_edge = (
            slice(sponge_cells + visible_cells - round(2 * cells_per_wavelength), visible[0].stop),
            visible[1],
        )
        assert test.medium.origin == reference.medium.origin

        period = DESIGN_WAVELENGTH / SPEED_OF_LIGHT  # [s]
        # the Pulse peaks 8 Periods after its start, then reaches the Edge; stop 20 Periods
        # later, well before the reference's right Edge (2 × 24 λ further) can answer
        end_time = (8 + V4_PERIODS_TO_THE_EDGE + 20) * period  # [s]
        steps_per_sample = 1  # 10.3 samples per Period at 6 cells per wavelength
        incident = 0.0  # [u]
        reflected = 0.0  # [u]
        while test.time < end_time:
            test.step(steps_per_sample)
            reference.step(steps_per_sample)
            test_field = test.get_state().field
            reference_field = reference.get_state().field
            difference = test_field[visible] - reference_field[visible]  # [u]
            reflected = max(reflected, float(np.abs(difference).max()))
            incident = max(incident, float(np.abs(reference_field[near_edge]).max()))
    return reflected / incident


@pytest.mark.parametrize(
    ("angle_degrees", "limit"),
    [pytest.param(0.0, 0.02, id="normal incidence"), pytest.param(45.0, 0.05, id="45 degrees")],
)
def test_v4_sponge_layer_reflects_less_than_the_limit(solver_class, angle_degrees, limit):
    """SPEC §7 V4 with the default σ_max = ω, at 6 cells per wavelength (the resolution warning
    threshold, SPEC §3.3). The exact discrete reflection coefficient at the Design Wavelength
    (frequency domain, ``studies/sponge_layer_reflection.py``) is 7.9e-4 at 0° and 8.8e-4 at
    45° there (5.3e-4 and 8.2e-4 at 10 cells per wavelength). The beam spreads by a few degrees
    around its axis.
    """
    reflection = pulse_reflection(solver_class, math.radians(angle_degrees), cells_per_wavelength=6)
    print(f"V4 at {angle_degrees:.0f}°: reflected amplitude {reflection:.2e} of the incident")
    assert reflection < limit
    assert reflection < 2e-3  # regression guard: the layer works far better than V4 requires


# ============================================
# V5: energy
# ============================================


def test_v5_discrete_energy_drifts_less_than_1e_3_over_10000_steps(solver_class):
    """Closed reflective box with a Lens, a mirror, a glass block, a reflective circle and two
    reflective plates one cell thick (along y, and at 45° as a staircase), where the stencil
    leaves out ±2 neighbours (SPEC §3.3), no damping: the scheme's discrete energy stays within
    10⁻³ (SPEC §7 V5)."""
    reflector = BasicShape(
        pose=Pose(x=60 * CELL_SIZE, y=180 * CELL_SIZE),
        geometry=Circle(radius=12 * CELL_SIZE),
        material=ReflectiveMaterial(),
    )
    straight_plate = BasicShape(
        pose=Pose(x=20.5 * CELL_SIZE, y=200 * CELL_SIZE),  # covers exactly one column
        geometry=Rectangle(width=CELL_SIZE, height=60 * CELL_SIZE),
        material=ReflectiveMaterial(),
    )
    diagonal_plate = BasicShape(
        pose=Pose(x=120 * CELL_SIZE, y=60 * CELL_SIZE, angle=math.pi / 4),
        geometry=Rectangle(width=CELL_SIZE, height=60 * CELL_SIZE),
        material=ReflectiveMaterial(),
    )
    scene = lens_scene(
        256,
        256,
        Edges.uniform(EdgeKind.REFLECTIVE),
        [reflector, straight_plate, diagonal_plate],
    )
    rasterized = rasterize(scene)
    assert not rasterized.damping.any()
    medium = Medium.from_rasterized(rasterized, DESIGN_WAVELENGTH)
    reflective = medium.reflective_mask
    thin_along_x = reflective & ~np.roll(reflective, 1, axis=0) & ~np.roll(reflective, -1, axis=0)
    assert thin_along_x.sum() > 100  # the rule at reflective cells is exercised
    state = gaussian_state(medium, centre_cells=(40, 128), width_cells=3.0, shift_cells=0.5)
    step_coefficient = medium.step_coefficient()

    energies = []
    with solver_class(medium) as solver:
        solver.set_state(state)
        for _ in range(10):
            solver.step(1000)
            current = solver.get_state()
            energies.append(
                discrete_energy(current.field, current.previous_field, step_coefficient)
            )
    initial_energy = discrete_energy(state.field, state.previous_field, step_coefficient)
    relative_drift = np.abs(np.array(energies) / initial_energy - 1)
    print(f"V5: max relative energy drift over 10,000 steps = {relative_drift.max():.2e}")
    assert relative_drift.max() < 1e-3


# ============================================
# V6: determinism
# ============================================


@pytest.fixture(scope="module")
def damped_medium() -> Medium:
    """A Scene with every Material kind, Sponge Layers and a reflective Edge."""
    absorber = BasicShape(
        pose=Pose(x=50 * CELL_SIZE, y=90 * CELL_SIZE),
        geometry=Circle(radius=8 * CELL_SIZE),
        material=AbsorbingMaterial(damping=2e14),
    )
    edges = Edges(
        left=EdgeKind.ABSORBING,
        right=EdgeKind.ABSORBING,
        bottom=EdgeKind.REFLECTIVE,
        top=EdgeKind.ABSORBING,
    )
    scene = lens_scene(160, 120, edges, [absorber])
    medium = Medium.from_rasterized(rasterize(scene), DESIGN_WAVELENGTH)
    assert medium.damping.any() and medium.reflective_mask.any()
    return medium


def test_v6_two_runs_from_the_same_checkpoint_are_bit_identical(solver_class, damped_medium):
    checkpoint = gaussian_state(
        damped_medium, centre_cells=(70, 80), width_cells=3.0, shift_cells=0.5
    )
    with solver_class(damped_medium) as solver:
        solver.set_state(checkpoint)
        solver.step(1000)
        first = solver.get_state()
        solver.set_state(checkpoint)
        solver.step(1000)
        second = solver.get_state()
    assert first.step_number == 1000
    assert np.abs(first.field).max() > 1e-3  # the wave is still there
    assert first.is_identical_to(second)


def test_v6_split_runs_and_a_fresh_solver_give_the_same_bits(solver_class, damped_medium):
    """Stopping at an odd step, or taking a Checkpoint there, changes nothing (needed by WP1.8's
    seek). A new solver instance gives the same result too."""
    checkpoint = gaussian_state(
        damped_medium, centre_cells=(70, 80), width_cells=3.0, shift_cells=0.5
    )
    with solver_class(damped_medium) as solver:
        solver.set_state(checkpoint)
        solver.step(1000)
        straight = solver.get_state()

        solver.set_state(checkpoint)
        solver.step(377)
        solver.step(623)
        split = solver.get_state()

        solver.set_state(checkpoint)
        solver.step(377)
        intermediate = solver.get_state()  # a Checkpoint at an odd step
        solver.set_state(intermediate)
        solver.step(623)
        resumed = solver.get_state()
    with solver_class(damped_medium) as fresh_solver:
        fresh_solver.set_state(checkpoint)
        fresh_solver.step(1000)
        fresh = fresh_solver.get_state()
    assert straight.is_identical_to(split)
    assert straight.is_identical_to(resumed)
    assert straight.is_identical_to(fresh)


# ============================================
# V7: Diffraction grating
# ============================================

GREEN = 0.55e-6  # [m]


def plane_waves_on_a_line(
    samples: np.ndarray, phase_per_step: float, cell_size: float
) -> tuple[np.ndarray, np.ndarray]:
    """The plane waves that light in vacuum consists of where it passes an upright line.

    Args:
        samples: u [steps, cells] on the line, in every cell and in successive steps over two
            Periods, once the wave is steady [u].
        phase_per_step: ωΔt of the light [rad].
        cell_size: dx [m].

    Returns:
        Their directions [rad] from the x axis, and the power that each one carries through the line
        [arbitrary unit].

    On the line, u is the real part of U exp(−iωt), with U from a least-squares fit. The Fourier
    transform of U gives the k_y of the plane waves, and the scheme's dispersion relation,
    g(s_x) + g(s_y) = (sin(ωΔt/2) / Courant number)², their k_x.
    """
    steps, count = samples.shape
    phases = np.arange(steps) * phase_per_step  # [rad]
    basis = np.column_stack([np.cos(phases), np.sin(phases), np.ones(steps)])
    cosine, sine, _ = np.linalg.lstsq(basis, samples, rcond=None)[0]
    spectrum = np.fft.fft(cosine + 1j * sine, 8 * count)  # 8 times finer steps of k_y
    along_y = np.fft.fftfreq(8 * count, cell_size) * 2 * math.pi  # [rad/m] k_y
    of_the_wave = (math.sin(phase_per_step / 2) / COURANT_NUMBER) ** 2  # [-]
    remaining = of_the_wave - stencil_symbol(np.sin(along_y * cell_size / 2) ** 2)  # [-] g(s_x)
    travelling = remaining > 0  # the others fade away behind the element
    sine_squared = 1.5 * (np.sqrt(1 + 4 / 3 * remaining[travelling]) - 1)  # [-] s_x
    along_x = 2 / cell_size * np.arcsin(np.sqrt(sine_squared))  # [rad/m] k_x
    directions = np.arctan2(along_y[travelling], along_x)  # [rad]
    return directions, np.abs(spectrum[travelling]) ** 2 * np.cos(directions)


def steps_in_two_periods(phase_per_step: float) -> int:
    """[-] for light that advances by this phase [rad] per step."""
    return round(4 * math.pi / phase_per_step)


def waves_behind_a_grating(
    solver_class, grating: BasicShape | None, beam_angle: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """The plane waves that a collimated beam of 550 nm becomes behind an element in its way.

    Args:
        grating: at (12 µm, 30 µm) in a Scene of 36 × 60 µm with the default 10 cells per
            wavelength. None: the beam alone.
        beam_angle: the direction of the beam [rad], which hits the middle of the element.

    Returns:
        Their directions [rad] from the x axis, and the power that each one carries through an
        upright line 14 µm behind the element [arbitrary unit].
    """
    cell_size = GREEN / 10  # [m]
    beam = Source(
        pose=Pose(
            12e-6 - 6e-6 * math.cos(beam_angle), 30e-6 - 6e-6 * math.sin(beam_angle), beam_angle
        ),
        amplitude=1.0,
        shape=GaussianBeam(waist=5e-6),
        time_signal=ContinuousWave.with_default_ramp(GREEN),
    )
    scene = Scene(
        width=36e-6,
        height=60e-6,
        cell_size=cell_size,
        design_wavelength=GREEN,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=[] if grating is None else [grating],
        sources=[beam],
    )
    count = round(scene.height / cell_size)  # [-]
    line_x = (math.floor(26e-6 / cell_size) + 0.5) * cell_size  # [m]
    line = [(line_x, 0.5 * cell_size), (line_x, (count - 0.5) * cell_size)]  # [m]
    medium = precompute_medium(scene)
    with solver_class(medium) as solver:
        solver.load_sources(scene.sources, GREEN)
        phase_per_step = solver.sources[0].phase_per_step  # [rad]
        # light needs 73 µm for the steepest way to the line at most. Then the wave settles
        solver.step(round(200e-6 / SPEED_OF_LIGHT / solver.time_step))
        samples = []  # [u]
        for _ in range(steps_in_two_periods(phase_per_step)):
            samples.append(solver.sample_line(*line, count))
            solver.step(1)
    return plane_waves_on_a_line(np.array(samples), phase_per_step, cell_size)


@pytest.mark.parametrize(
    ("grating_degrees", "beam_degrees"),
    [(0, 0), (20, 20), (12, 0)],
    ids=["along x", "both rotated", "grating rotated"],
)
def test_v7_the_orders_of_a_grating_leave_where_its_equation_says(
    solver_class, grating_degrees, beam_degrees
):
    """The first orders of the grating from the Builder (d = 0.8 µm at 550 nm, reflective) are
    within 0.5° of sin θ = sin θ_in + m λ/d, with both angles from the grating's own axis (SPEC §7
    V7). That is sin θ = m λ/d where the light arrives along it.

    Measured: 0.32° at most. A wave on the grid is 0.5% longer at 10 cells per wavelength, which
    alone makes 0.27° at 43°."""
    turn, beam_angle = math.radians(grating_degrees), math.radians(beam_degrees)
    grating = BasicShape(
        pose=Pose(12e-6, 30e-6, turn),
        geometry=DiffractionGrating(
            spacing=0.8e-6, slit_width=0.4e-6, slit_count=24, thickness=GREEN
        ),
        material=ReflectiveMaterial(),
    )
    directions, power = waves_behind_a_grating(solver_class, grating, beam_angle)
    found = 0.0  # [arbitrary unit]
    for order in (-1, 0, 1):
        sine = math.sin(beam_angle - turn) + order * GREEN / 0.8e-6  # [-]
        expected = math.degrees(math.asin(sine) + turn)  # [°]
        near = np.abs(np.degrees(directions) - expected) < 6
        strong = near & (power > 0.1 * power[near].max())
        measured = math.degrees(np.average(directions[strong], weights=power[strong]))  # [°]
        share = power[near].sum() / power.sum()  # [-]
        print(f"V7: order {order:+d} at {measured:.2f}° ({expected:.2f}°), {share:.1%}")
        assert measured == pytest.approx(expected, abs=0.5)
        assert share > 0.05
        found += share
    # bars that differ by a cell send a little light in between
    assert found > 0.98


def test_a_glass_grating_that_delays_half_a_wavelength_sends_little_light_straight_on(solver_class):
    """The light through the bars then meets that through the slits upside down. With d = 0.8 µm,
    order 0 keeps 9.7% of the light, and 52% at half the thickness. (Thin and coarse gratings: 0 and
    50%, with 41% in either first order.)"""
    half_wave = GREEN / (2 * (1.5 - 1))  # [m] t = λ / (2 (n − 1))
    everything = waves_behind_a_grating(solver_class, None)[1].sum()
    straight_on, aside = [], []  # [-] shares of the light that arrives
    for thickness in (half_wave / 2, half_wave):
        grating = BasicShape(
            pose=Pose(12e-6, 30e-6),
            geometry=DiffractionGrating(
                spacing=0.8e-6, slit_width=0.4e-6, slit_count=24, thickness=thickness
            ),
            material=GLASS,
        )
        directions, power = waves_behind_a_grating(solver_class, grating)
        of_order_0 = np.abs(directions) < math.radians(10)
        straight_on.append(power[of_order_0].sum() / everything)
        aside.append(power[~of_order_0].sum() / everything)
    print(f"glass grating: straight on {straight_on}, aside {aside}")
    assert straight_on[0] == pytest.approx(0.5, abs=0.05)
    assert straight_on[1] < 0.15
    assert aside[1] > 0.75 and 0.9 < straight_on[1] + aside[1] < 1.01


# ============================================
# V8: EACH WAVELENGTH LEAVES A PRISM IN ITS OWN DIRECTION
# ============================================


PRIMARIES = {"red": 630e-9, "green": 532e-9, "blue": 467e-9}  # [m]


def direction_behind_the_prism(arrival: float, index: float) -> float:
    """Direction [rad] of light that arrived in another [rad], by Snell's law at both faces of an
    equilateral prism with its base below. Their normals point along ∓30°. n [-] is that of the
    glass."""
    tilt = math.pi / 6  # [rad]
    inside = -tilt + math.asin(math.sin(arrival + tilt) / index)  # [rad]
    return tilt + math.asin(index * math.sin(inside - tilt))


def test_v8_each_wavelength_leaves_a_prism_where_snells_law_says(solver_class):
    """One collimated white beam, computed as the program will do it: one run per wavelength, all
    at once. Every colour leaves within 0.5° of the direction for the true n at its wavelength
    (SPEC §7 V8). The glass has the strong dispersion of an Abbe number of 10, so red and blue
    leave 8° apart. With n at the Design Wavelength for all, both would be 4° off.

    At 12 cells per 467 nm. In the glass, green light runs along the x axis (minimum deviation)."""
    glass = CustomIndexMaterial(refractive_index=1.7, abbe_number=10.0)
    side, lead, waist = 55e-6, 34e-6, 8e-6  # [m]
    width, height = 92e-6, 74e-6  # [m]
    centre_x, centre_y = 59e-6, 45e-6  # [m] of the prism, halfway up
    cell_size = PRIMARIES["blue"] / 12  # [m]

    def true_index(colour: str) -> float:
        return glass.refractive_index_at(GREEN, PRIMARIES[colour])  # [-]

    arrival = math.asin(true_index("green") * math.sin(math.pi / 6)) - math.pi / 6  # [rad]
    half, top = side / 2, side * math.sqrt(3) / 4  # [m]
    prism = BasicShape(
        pose=Pose(centre_x, centre_y),
        geometry=Polygon(vertices=((-half, -top), (half, -top), (0.0, top))),
        material=glass,
    )
    lamp = Pose(  # the beam meets the middle of the first face
        centre_x - side / 4 - lead * math.cos(arrival), centre_y - lead * math.sin(arrival), arrival
    )
    scene = Scene(
        width=width,
        height=height,
        cell_size=cell_size,
        design_wavelength=GREEN,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=[prism],
        sources=[
            Source(
                pose=lamp,
                amplitude=1.0,
                shape=GaussianBeam(waist=waist, one_sided=True),
                time_signal=ContinuousWave.with_default_ramp(GREEN),
                wavelength=wavelength,
            )
            for wavelength in PRIMARIES.values()
        ],
    )
    runs = wavelength_runs(scene)
    assert [run.wavelength for run in runs] == list(PRIMARIES.values())
    rasterized = rasterize_several(scene, [run.refractive_indices for run in runs])
    count = round(height / cell_size)  # [-]
    line_x = (math.floor((centre_x + half + 1e-6) / cell_size) + 0.5) * cell_size  # [m]
    line = [(line_x, 0.5 * cell_size), (line_x, (count - 0.5) * cell_size)]  # [m]
    with SolverGroup(solver_class) as group:
        group.load(
            [Medium.from_rasterized(one, GREEN) for one in rasterized],
            [run.sources for run in runs],
            GREEN,
        )
        phases = [solver.sources[0].phase_per_step for solver in group.solvers]  # [rad]
        # 34 µm to the prism, 48 µm of optical path in it, 20 µm to the line. Then the light that
        # goes round in the prism once more settles
        group.step(round(150e-6 / SPEED_OF_LIGHT / group.time_step))
        samples = []  # [u] [step][run][cell]
        for _ in range(steps_in_two_periods(min(phases))):
            samples.append([solver.sample_line(*line, count) for solver in group.solvers])
            group.step(1)
    samples = np.array(samples)
    for run, (colour, phase_per_step) in enumerate(zip(PRIMARIES, phases, strict=True)):
        steps = steps_in_two_periods(phase_per_step)
        directions, power = plane_waves_on_a_line(samples[:steps, run], phase_per_step, cell_size)
        expected = math.degrees(direction_behind_the_prism(arrival, true_index(colour)))  # [°]
        near = np.abs(np.degrees(directions) - expected) < 4
        strong = near & (power > 0.1 * power[near].max())
        measured = math.degrees(np.average(directions[strong], weights=power[strong]))  # [°]
        share = power[near].sum() / power.sum()  # [-]
        print(f"V8: {colour} at {measured:.2f}° ({expected:.2f}°), {share:.1%} of the light")
        assert measured == pytest.approx(expected, abs=0.5)
        assert share > 0.9
