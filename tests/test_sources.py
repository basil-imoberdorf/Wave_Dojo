"""Sources on the grid, host side (WP1.6): time signals, normalization helpers and rasterization.

No GPU: these test ``wave_dojo.solver.sources``, the float64 reference the kernel is checked
against in ``test_solver_sources.py``.
"""

import math

import numpy as np
import pytest

from wave_dojo.model import (
    ContinuousWave,
    GaussianBeam,
    LineSource,
    PointSource,
    Pose,
    Pulse,
    Source,
    WavePacket,
)
from wave_dojo.solver import (
    COURANT_SQUARED,
    Medium,
    discrete_angular_frequency,
    reference_step,
    stable_time_step,
    stencil_symbol_slope,
)
from wave_dojo.solver.sources import (
    DIPOLE_REACH,
    PHASE_FIXED_POINT_STEPS,
    POINT_SOURCE_HANKEL,
    SignalKind,
    grid_source,
    grid_wavenumber,
    hankel_zero_magnitude,
    point_source_far_field_factor,
    signal_rate,
    signal_value,
    source_increment,
)

WAVELENGTH = 1e-6  # [m]
CELL_SIZE = WAVELENGTH / 12  # [m]
ANGULAR_FREQUENCY = 2 * math.pi * 299_792_458.0 / WAVELENGTH  # [rad/s]
SIGNAL_PARAMETERS = {
    SignalKind.CONTINUOUS_WAVE: {"ramp_phase": 3 * 2 * math.pi},
    SignalKind.PULSE: {"envelope_width": 2 * 2 * math.pi},
    SignalKind.WAVE_PACKET: {},
}


def uniform_medium(cells=(96, 64), coefficient=1.0, origin=(0.0, 0.0), visible_size=None):
    return Medium(
        coefficient=np.full(cells, coefficient, dtype=np.float32),
        damping=np.zeros(cells, dtype=np.float32),
        cell_size=CELL_SIZE,
        intensity_time_constant=2 * WAVELENGTH / 299_792_458.0,
        origin=origin,
        visible_size=visible_size,
    )


def continuous_source(shape, pose=None, amplitude=1.0, start_time=0.0):
    return Source(
        pose=pose or Pose(x=48 * CELL_SIZE, y=32 * CELL_SIZE),
        amplitude=amplitude,
        shape=shape,
        time_signal=ContinuousWave.with_default_ramp(WAVELENGTH),
        start_time=start_time,
    )


# ============================================
# TIME SIGNALS
# ============================================


@pytest.mark.parametrize("kind", list(SignalKind))
def test_signal_rate_is_the_derivative_of_the_signal(kind):
    """ds/dθ matches a central difference of s(θ) wherever s is smooth."""
    parameters = SIGNAL_PARAMETERS[kind]
    theta = np.linspace(0.01, 120.0, 20_001)  # [rad]
    step = 1e-5  # [rad]
    numerical = (
        signal_value(kind, theta + step, **parameters)
        - signal_value(kind, theta - step, **parameters)
    ) / (2 * step)
    analytic = signal_rate(kind, theta, **parameters)
    smooth = np.ones_like(theta, dtype=bool)
    if kind is SignalKind.WAVE_PACKET:
        smooth = np.abs(theta - 2 * math.pi) > 2 * step
    if kind is SignalKind.PULSE:
        smooth = np.abs(theta - 12 * parameters["envelope_width"]) > 2 * step
    np.testing.assert_allclose(analytic[smooth], numerical[smooth], atol=1e-6)


@pytest.mark.parametrize("kind", list(SignalKind))
def test_signals_are_zero_before_the_start(kind):
    theta = np.linspace(-50.0, -1e-9, 101)
    assert not np.any(signal_value(kind, theta, **SIGNAL_PARAMETERS[kind]))
    assert not np.any(signal_rate(kind, theta, **SIGNAL_PARAMETERS[kind]))


def test_signals_start_smoothly_and_have_the_spec_shapes():
    """SPEC §3.5: CW ramps in with sin², the Pulse peaks at t₀ = 4τ, the Wave Packet is one
    windowed cycle."""
    ramp_phase = SIGNAL_PARAMETERS[SignalKind.CONTINUOUS_WAVE]["ramp_phase"]
    theta = np.array([0.0, ramp_phase + math.pi / 2, 1000.0 + math.pi / 2])
    value = signal_value(SignalKind.CONTINUOUS_WAVE, theta, ramp_phase=ramp_phase)
    np.testing.assert_allclose(value, [0.0, 1.0, math.sin(1000.0 + math.pi / 2)], atol=1e-12)
    assert signal_rate(SignalKind.CONTINUOUS_WAVE, 0.0, ramp_phase=ramp_phase) == 0.0
    # Wave Packet: sin θ sin²(θ/2) on one Period, starting and ending with zero slope
    assert signal_rate(SignalKind.WAVE_PACKET, 0.0) == 0.0
    assert abs(signal_rate(SignalKind.WAVE_PACKET, 2 * math.pi)) < 1e-12
    assert signal_value(SignalKind.WAVE_PACKET, 2 * math.pi + 1e-9) == 0.0
    # Pulse: s = sin(θ − θ₀) exp(−(θ − θ₀)²/(2(ωτ)²)) with θ₀ = 4ωτ
    width = SIGNAL_PARAMETERS[SignalKind.PULSE]["envelope_width"]
    offset = np.array([-1.0, 0.0, math.pi / 2, 5.0])  # [rad] θ − θ₀
    np.testing.assert_allclose(
        signal_value(SignalKind.PULSE, 4 * width + offset, envelope_width=width),
        np.sin(offset) * np.exp(-(offset**2) / (2 * width**2)),
        rtol=1e-12,
    )


# ============================================
# NORMALIZATION HELPERS
# ============================================


def test_hankel_magnitude_matches_tabulated_bessel_values():
    """J₀ and Y₀ at x = 1 and 5 (Abramowitz & Stegun, Table 9.1)."""
    assert hankel_zero_magnitude(1.0) == pytest.approx(
        math.hypot(0.7651976866, 0.0882569642), rel=1e-9
    )
    assert hankel_zero_magnitude(5.0) == pytest.approx(
        math.hypot(-0.1775967713, -0.3085176252), rel=1e-9
    )
    # at kλ = 2π the asymptotic form √(2/(πx)) is already within 0.2%
    assert POINT_SOURCE_HANKEL == pytest.approx(1 / math.pi, rel=2e-3)


@pytest.mark.parametrize("refractive_index", [1.0, 1.5])
@pytest.mark.parametrize("angle", [0.0, 0.3, math.pi / 4, 2.0])
def test_grid_wavenumber_inverts_the_dispersion_relation(angle, refractive_index):
    wavenumber = grid_wavenumber(ANGULAR_FREQUENCY, angle, CELL_SIZE, refractive_index)
    recovered = discrete_angular_frequency(
        wavenumber * math.cos(angle), wavenumber * math.sin(angle), CELL_SIZE, refractive_index
    )
    assert recovered == pytest.approx(ANGULAR_FREQUENCY, rel=1e-12)
    # the fourth-order grid is nearly exact: its wavenumber is within 0.4% of the continuum's
    # (12 cells per wavelength in vacuum, 8 in glass)
    continuum = refractive_index * ANGULAR_FREQUENCY / 299_792_458.0
    assert wavenumber / continuum == pytest.approx(1.0, abs=4e-3)


def test_grid_wavenumber_rejects_a_grid_too_coarse_for_the_frequency():
    with pytest.raises(ValueError, match="too coarse"):
        grid_wavenumber(ANGULAR_FREQUENCY, 0.0, WAVELENGTH, 1.5)


# ============================================
# RASTERIZATION
# ============================================


def test_point_source_injects_into_the_cell_containing_it():
    medium = uniform_medium()
    source = continuous_source(PointSource(), pose=Pose(x=10.3 * CELL_SIZE, y=20.9 * CELL_SIZE))
    result = grid_source(source, medium, WAVELENGTH)
    assert (result.cell_x.tolist(), result.cell_y.tolist()) == ([10], [20])
    assert result.signal_kind is SignalKind.CONTINUOUS_WAVE
    assert result.phase_per_step == pytest.approx(ANGULAR_FREQUENCY * stable_time_step(CELL_SIZE))


def test_point_source_strength_and_its_dependence_on_the_medium():
    """4 C A / (F |H₀(2π)|), with C and the far-field factor F from the medium at the Source."""
    for refractive_index in (1.0, 1.5):
        medium = uniform_medium(coefficient=1 / refractive_index**2)
        result = grid_source(continuous_source(PointSource(), amplitude=2.0), medium, WAVELENGTH)
        far_field_factor = point_source_far_field_factor(
            ANGULAR_FREQUENCY, CELL_SIZE, refractive_index
        )
        expected = (4 * COURANT_SQUARED / refractive_index**2 * 2.0) / (
            far_field_factor * POINT_SOURCE_HANKEL
        )
        assert result.strength[0] == pytest.approx(expected, rel=1e-6)


def test_point_source_far_field_factor_tends_to_one_and_bounds_the_anisotropy():
    """Between the axis value √(k dx / (g'(s) sin(k_g dx))) and the diagonal one, both → 1 as
    dx → 0. The spread between them (the anisotropy) is ±0.08% at 10 cells per wavelength."""
    previous = math.inf
    for cells_per_wavelength in (8, 10, 12, 20, 40, 100):
        cell_size = WAVELENGTH / cells_per_wavelength  # [m]
        factor = point_source_far_field_factor(ANGULAR_FREQUENCY, cell_size, 1.0)
        axis_dx = grid_wavenumber(ANGULAR_FREQUENCY, 0.0, cell_size, 1.0) * cell_size
        slope = stencil_symbol_slope(math.sin(axis_dx / 2) ** 2)  # [-] g'(s)
        axis_factor = math.sqrt(2 * math.pi / cells_per_wavelength / (slope * math.sin(axis_dx)))
        assert 1.0 < axis_factor < factor < previous
        if cells_per_wavelength == 10:
            assert factor / axis_factor - 1 < 1e-3
        previous = factor
    assert factor == pytest.approx(1.0, abs=1e-4)


def test_sources_outside_the_visible_scene_or_in_reflective_cells_are_dropped():
    # visible Scene 64 × 32 cells inside a grid padded by 16 cells all round
    medium = uniform_medium(
        cells=(96, 64),
        origin=(-16 * CELL_SIZE, -16 * CELL_SIZE),
        visible_size=(64 * CELL_SIZE, 32 * CELL_SIZE),
    )
    outside = continuous_source(PointSource(), pose=Pose(x=-2 * CELL_SIZE, y=5 * CELL_SIZE))
    assert grid_source(outside, medium, WAVELENGTH).cell_count == 0
    assert grid_source(outside, medium, WAVELENGTH).active_steps() is None
    # a line reaching past the top Edge is clipped there (plus the half-cell bilinear spill)
    line = continuous_source(
        LineSource(length=40 * CELL_SIZE), pose=Pose(x=10.5 * CELL_SIZE, y=30 * CELL_SIZE)
    )
    result = grid_source(line, medium, WAVELENGTH)
    top_visible_row = 16 + 32 - 1  # [-] padded index
    assert result.cell_y.max() == top_visible_row + 1
    # reflective cells are never injected into
    coefficient = np.ones((96, 64), dtype=np.float32)
    coefficient[:, 40:] = 0.0
    mirrored = Medium(
        coefficient=coefficient,
        damping=np.zeros_like(coefficient),
        cell_size=CELL_SIZE,
        intensity_time_constant=1e-14,
    )
    vertical = continuous_source(
        LineSource(length=60 * CELL_SIZE), pose=Pose(x=20.5 * CELL_SIZE, y=32 * CELL_SIZE)
    )
    result = grid_source(vertical, mirrored, WAVELENGTH)
    assert result.cell_y.max() == 39
    assert np.all(coefficient[result.cell_x, result.cell_y] > 0)


def test_axis_aligned_line_on_cell_centres_fills_one_column_with_the_lattice_strength():
    """A line along y through cell centres: W = 1/dx per cell, strength 2 C g'(s) sin(k_grid dx)
    A, s = sin²(k_grid dx / 2)."""
    medium = uniform_medium()
    source = continuous_source(
        LineSource(length=20 * CELL_SIZE),
        pose=Pose(x=40.5 * CELL_SIZE, y=32 * CELL_SIZE),
        amplitude=1.5,
    )
    result = grid_source(source, medium, WAVELENGTH)
    assert set(result.cell_x.tolist()) == {40}
    grid_k_dx = grid_wavenumber(ANGULAR_FREQUENCY, 0.0, CELL_SIZE, 1.0) * CELL_SIZE  # [-]
    interior = (result.cell_y > 23) & (result.cell_y < 40)
    np.testing.assert_allclose(
        result.strength[interior],
        2
        * COURANT_SQUARED
        * stencil_symbol_slope(math.sin(grid_k_dx / 2) ** 2)
        * math.sin(grid_k_dx)
        * 1.5,
        rtol=1e-9,
    )


@pytest.mark.parametrize("angle", [0.0, 0.4, math.pi / 4, 2.5])
def test_line_deposit_keeps_the_total_and_follows_the_pose(angle):
    """Σ W dx² = line length (bilinear weights sum to one), and the weighted centre of the
    cells is the Source position, whatever the rotation."""
    medium = uniform_medium(cells=(128, 128))
    pose = Pose(x=64.3 * CELL_SIZE, y=63.8 * CELL_SIZE, angle=angle)
    source = continuous_source(LineSource(length=30 * CELL_SIZE), pose=pose)
    result = grid_source(source, medium, WAVELENGTH)
    weight = result.strength / result.strength.max()  # strength ∝ W here (uniform medium)
    centre_x = (np.sum(weight * (result.cell_x + 0.5)) / weight.sum()) * CELL_SIZE
    centre_y = (np.sum(weight * (result.cell_y + 0.5)) / weight.sum()) * CELL_SIZE
    assert centre_x == pytest.approx(pose.x, abs=1e-3 * CELL_SIZE)
    assert centre_y == pytest.approx(pose.y, abs=1e-3 * CELL_SIZE)
    # the cells lie along local y: their spread along local x stays within one cell
    normal_offset = (result.cell_x + 0.5 - pose.x / CELL_SIZE) * math.cos(angle) + (
        result.cell_y + 0.5 - pose.y / CELL_SIZE
    ) * math.sin(angle)
    assert np.abs(normal_offset).max() < 1.5


def test_gaussian_beam_profile_and_focus_delay():
    medium = uniform_medium(cells=(128, 128))
    waist = 8 * CELL_SIZE  # [m]
    focus = 30 * CELL_SIZE  # [m]
    pose = Pose(x=20.5 * CELL_SIZE, y=64.5 * CELL_SIZE)
    beam = continuous_source(GaussianBeam(waist=waist, focus_distance=focus), pose=pose)
    result = grid_source(beam, medium, WAVELENGTH)
    along = (result.cell_y + 0.5) * CELL_SIZE - pose.y  # [m] s
    assert np.abs(along).max() <= 2 * waist + CELL_SIZE  # length 4 w₀
    # the bilinear spread smooths the profile slightly, and the end cells are partly covered
    profile = result.strength / result.strength.max()
    interior = np.abs(along) < 2 * waist - CELL_SIZE
    np.testing.assert_allclose(
        profile[interior], np.exp(-(along[interior] ** 2) / waist**2), atol=0.005
    )
    # delay k (√(d² + s_end²) − √(d² + s²)): the centre fires last
    wavenumber = 2 * math.pi / WAVELENGTH
    expected = wavenumber * (math.hypot(focus, 2 * waist) - np.hypot(focus, along))
    # a cell's delay is the profile-weighted mean of its samples' delays: its effective position
    # sits up to 0.08 cell nearer the beam centre than its centre (0.018 rad here)
    np.testing.assert_allclose(result.delay[interior], expected[interior], atol=0.03)
    assert result.delay.min() >= 0.0
    assert np.argmax(result.delay) == np.argmin(np.abs(along))
    collimated = grid_source(
        continuous_source(GaussianBeam(waist=waist), pose=pose), medium, WAVELENGTH
    )
    assert not np.any(collimated.delay)
    # inside glass the delay uses the wavenumber in glass, so the focus stays at d
    glass = uniform_medium(cells=(128, 128), coefficient=1 / 1.5**2)
    in_glass = grid_source(beam, glass, WAVELENGTH)
    np.testing.assert_allclose(in_glass.delay, 1.5 * result.delay, rtol=1e-6)  # float32 1/n²


def test_damping_divides_the_strength():
    medium = uniform_medium()
    damped = Medium(
        coefficient=medium.coefficient,
        damping=np.full(medium.shape, 1e14, dtype=np.float32),
        cell_size=CELL_SIZE,
        intensity_time_constant=medium.intensity_time_constant,
    )
    source = continuous_source(PointSource())
    plain = grid_source(source, medium, WAVELENGTH).strength[0]
    half_damping = float(np.float32(1e14)) * medium.time_step / 2
    assert grid_source(source, damped, WAVELENGTH).strength[0] == pytest.approx(
        plain / (1 + half_damping), rel=1e-12
    )


# ============================================
# ONE-SIDED SOURCES
# ============================================


def emitted_plane_wave(result, medium, angle, refractive_index=1.0) -> complex:
    """The plane wave [u] that a line emits in a direction [rad]: its cells' phasors summed with
    the grid's own wavevector. The part per unit of s is real, that per unit of ds/dθ imaginary."""
    wavenumber = grid_wavenumber(ANGULAR_FREQUENCY, angle, medium.cell_size, refractive_index)
    phase = (
        wavenumber
        * medium.cell_size
        * ((result.cell_x - 48) * math.cos(angle) + (result.cell_y - 32) * math.sin(angle))
    )  # [rad] about the Source
    phasor = (result.value_strength + 1j * result.strength) * np.exp(-1j * result.delay)
    return complex(np.sum(phasor * np.exp(1j * phase)))


@pytest.mark.parametrize("refractive_index", [1.0, 1.5])
@pytest.mark.parametrize("angle", [0.0, 0.4, math.pi / 4, math.pi / 2, 2.5, math.pi, -1.2])
@pytest.mark.parametrize("offset", [0.0, 0.31, 0.5])
def test_a_one_sided_line_emits_the_two_sided_wave_forwards_and_none_backwards(
    angle, refractive_index, offset
):
    """The sum over the cells is the exact far field, so this checks the cancellation itself, at
    any angle and sub-cell position."""
    medium = uniform_medium(coefficient=1 / refractive_index**2)
    pose = Pose((48.5 + offset) * CELL_SIZE, (32.5 - offset) * CELL_SIZE, angle)
    fields = {
        one_sided: grid_source(
            continuous_source(LineSource(length=30 * CELL_SIZE, one_sided=one_sided), pose=pose),
            medium,
            WAVELENGTH,
        )
        for one_sided in (False, True)
    }
    two_sided = abs(emitted_plane_wave(fields[False], medium, angle, refractive_index))
    one_sided = abs(emitted_plane_wave(fields[True], medium, angle, refractive_index))
    backward = abs(emitted_plane_wave(fields[True], medium, angle + math.pi, refractive_index))
    assert one_sided == pytest.approx(two_sided, rel=1e-6)
    assert backward < 1e-6 * one_sided


def test_a_two_sided_source_has_no_part_that_follows_the_signal_itself():
    for shape in (PointSource(), LineSource(length=2e-6), GaussianBeam(waist=5e-7)):
        assert not np.any(
            grid_source(continuous_source(shape), uniform_medium(), WAVELENGTH).value_strength
        )


def test_the_dipole_reaches_two_cells_further_along_the_normal_only():
    medium = uniform_medium()
    pose = Pose(40.5 * CELL_SIZE, 32 * CELL_SIZE)
    line = grid_source(
        continuous_source(LineSource(length=20 * CELL_SIZE, one_sided=True), pose=pose),
        medium,
        WAVELENGTH,
    )
    assert set(line.cell_x.tolist()) == set(range(40 - DIPOLE_REACH, 40 + DIPOLE_REACH + 1))
    assert (line.cell_y.min(), line.cell_y.max()) == (21, 42)  # as a two-sided line
    cells = line.cell_x.astype(int) * medium.shape[1] + line.cell_y
    assert np.unique(cells).size == line.cell_count
    np.testing.assert_allclose(line.value_strength.sum(), 0.0, atol=1e-15)  # a dipole
    assert not np.any(line.value_strength[line.cell_x == 40])
    assert set(line.cell_x[line.strength != 0.0].tolist()) == {40}


def test_the_rays_of_a_focused_beam_each_cancel_backwards():
    """A line whose delays grow evenly emits one tilted plane wave, and backwards its mirror image.
    That is what each part of a focused beam does, so the dipole must grow as 1/cos φ."""
    medium = uniform_medium(cells=(128, 128))
    waist = 12 * CELL_SIZE  # [m]
    focus = 24 * CELL_SIZE  # [m]
    pose = Pose(40.5 * CELL_SIZE, 64.5 * CELL_SIZE)
    beam = GaussianBeam(waist=waist, focus_distance=focus, one_sided=True)
    result = grid_source(continuous_source(beam, pose=pose), medium, WAVELENGTH)
    for row in (64, 70, 76, 56):  # rays at 0°, 14°, 27° and −18°
        in_row = result.cell_y == row
        ray = math.atan2((row + 0.5) * CELL_SIZE - pose.y, focus)  # [rad]
        wavenumber = grid_wavenumber(ANGULAR_FREQUENCY, math.pi - ray, CELL_SIZE, 1.0)
        phase = wavenumber * math.cos(ray) * CELL_SIZE * (result.cell_x[in_row] - 40)  # [rad]
        phasor = result.value_strength[in_row] + 1j * result.strength[in_row]
        backward = abs(np.sum(phasor * np.exp(-1j * phase)))
        forward = abs(np.sum(phasor * np.exp(1j * phase)))
        assert backward < 1e-3 * forward, row
    # a focus right in front of the line would need an unlimited dipole
    extreme = GaussianBeam(waist=waist, focus_distance=1e-3 * CELL_SIZE, one_sided=True)
    result = grid_source(continuous_source(extreme, pose=pose), medium, WAVELENGTH)
    assert np.all(np.isfinite(result.value_strength))
    assert np.abs(result.value_strength).max() < 5 * np.abs(result.strength).max()


def test_the_dipole_never_reaches_past_a_mirror_or_around_the_grid():
    """Neither behind a reflective layer one cell thick, nor through a closed Edge."""
    coefficient = np.ones((96, 64), dtype=np.float32)
    coefficient[[0, -1], :] = 0.0  # reflective Edges left and right
    coefficient[50, :] = 0.0  # a thin mirror
    medium = Medium(
        coefficient=coefficient,
        damping=np.zeros_like(coefficient),
        cell_size=CELL_SIZE,
        intensity_time_constant=1e-14,
    )

    def columns(centre):
        shape = LineSource(length=20 * CELL_SIZE, one_sided=True)
        pose = Pose(centre * CELL_SIZE, 32 * CELL_SIZE)
        return set(
            grid_source(continuous_source(shape, pose=pose), medium, WAVELENGTH).cell_x.tolist()
        )

    assert columns(49.5) == {47, 48, 49}  # right in front of the mirror
    assert columns(51.5) == {51, 52, 53}  # right behind it
    assert columns(50.0) == {47, 48, 49}  # half in it
    assert columns(1.5) == {1, 2, 3}  # beside the left Edge
    assert columns(94.5) == {92, 93, 94}
    assert columns(0.5) == set()  # in the Edge's own cells


def test_the_float64_reference_leaves_nothing_behind_a_one_sided_line():
    """The whole chain in float64: a plane wave on a periodic axis, stepped by the reference."""
    cells = (300, 8)
    coefficient = np.ones(cells, dtype=np.float32)
    coefficient[[0, -1], :] = 0.0
    medium = Medium(
        coefficient=coefficient,
        damping=np.zeros(cells, dtype=np.float32),
        cell_size=CELL_SIZE,
        intensity_time_constant=1e-14,
    )
    source = continuous_source(
        LineSource(length=8 * CELL_SIZE, one_sided=True),
        pose=Pose(150.3 * CELL_SIZE, 4 * CELL_SIZE),
    )
    result = grid_source(source, medium, WAVELENGTH)
    arrays = (np.zeros(cells), np.zeros(cells), np.zeros(cells))
    for step_number in range(240):  # the wave has travelled 140 cells and not reached an Edge
        arrays = reference_step(
            *arrays,
            medium.step_coefficient(),
            medium.half_damping(),
            0.0,
            source_increment([result], step_number, cells),
            step_number=step_number,
        )
    field = arrays[0]  # [u]
    assert np.abs(field[160:220]).max() == pytest.approx(1.0, abs=0.02)  # steady
    assert np.abs(field[:146]).max() < 5e-3  # also the ramp, which holds other frequencies
    assert np.abs(field[120:140]).max() < 1e-4  # steady


# ============================================
# TIMING
# ============================================


def test_active_steps_bound_every_nonzero_increment():
    medium = uniform_medium(cells=(128, 128))
    pose = Pose(x=50.5 * CELL_SIZE, y=64 * CELL_SIZE)
    shape = GaussianBeam(waist=8 * CELL_SIZE, focus_distance=20 * CELL_SIZE)
    start_time = 13.37 * medium.time_step  # [s]
    for signal in (Pulse.with_default_width(WAVELENGTH), WavePacket()):
        source = Source(
            pose=pose, amplitude=1.0, shape=shape, time_signal=signal, start_time=start_time
        )
        result = grid_source(source, medium, WAVELENGTH)
        first, last = result.active_steps()
        nonzero = [n for n in range(0, last + 50) if np.any(result.increment(n))]
        assert first <= nonzero[0] and nonzero[-1] <= last
        assert nonzero[0] == 14  # θ(n) ≥ 0 from n = 14
        assert last - nonzero[-1] <= 2
    continuous = grid_source(continuous_source(shape, pose=pose), medium, WAVELENGTH)
    assert continuous.active_steps() == (0, None)


def test_fixed_point_phase_matches_the_float64_phase():
    medium = uniform_medium()
    for signal in (
        ContinuousWave.with_default_ramp(WAVELENGTH),
        Pulse.with_default_width(WAVELENGTH),
    ):
        source = Source(
            pose=Pose(x=CELL_SIZE * 30, y=CELL_SIZE * 30),
            amplitude=1.0,
            shape=PointSource(),
            time_signal=signal,
            start_time=7.3e-15,
        )
        result = grid_source(source, medium, WAVELENGTH)
        increment, offset = result.phase_fixed_point()
        for step_number in (0, 1, 999, 123_456, 2_000_000):
            fixed = (step_number * increment + offset) % PHASE_FIXED_POINT_STEPS
            phase = fixed / PHASE_FIXED_POINT_STEPS * 2 * math.pi
            exact = (result.local_phase(step_number) - result.envelope_centre) % (2 * math.pi)
            difference = (phase - exact + math.pi) % (2 * math.pi) - math.pi
            assert abs(difference) < 1e-9 * max(step_number, 1) + 1e-8


def test_source_increment_adds_overlapping_sources():
    medium = uniform_medium()
    source = continuous_source(PointSource(), pose=Pose(x=30.5 * CELL_SIZE, y=30.5 * CELL_SIZE))
    single = grid_source(source, medium, WAVELENGTH)
    step_number = 100
    total = source_increment([single, single], step_number, medium.shape)
    assert total[30, 30] == pytest.approx(2 * single.increment(step_number)[0], rel=1e-15)
    assert np.count_nonzero(total) == 1


def test_source_on_a_periodic_axis_wraps_its_bilinear_spill():
    medium = uniform_medium(cells=(64, 32))
    source = continuous_source(
        LineSource(length=32 * CELL_SIZE), pose=Pose(x=20.5 * CELL_SIZE, y=16 * CELL_SIZE)
    )
    result = grid_source(source, medium, WAVELENGTH)
    # the full-height line covers every row with equal weight
    assert sorted(result.cell_y.tolist()) == list(range(32))
    np.testing.assert_allclose(result.strength, result.strength[0], rtol=1e-12)
