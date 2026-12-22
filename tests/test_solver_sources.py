"""Sources in a solver (WP1.6): the injection kernel against the float64 reference,
determinism with Sources, and the acceptance criteria for amplitudes and focus (SPEC §3.5).

Amplitudes are measured by a least-squares fit of a cos ωt + b sin ωt + c to two Periods of a
Continuous Wave at steady state, read exactly at cell centres. (Between centres ``sample_line``
interpolates bilinearly, which would itself lower a plane wave's amplitude by up to
cos(k dx / 2).)
"""

import math

import numpy as np
import pytest

from wave_dojo.model import (
    ContinuousWave,
    EdgeKind,
    Edges,
    GaussianBeam,
    LineSource,
    PointSource,
    Pose,
    Pulse,
    Scene,
    Source,
    WavePacket,
)
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium, Solver, SolverState, reference_step
from wave_dojo.solver.sources import (
    POINT_SOURCE_HANKEL,
    hankel_zero_magnitude,
    signal_value,
    source_increment,
)

WAVELENGTH = 1e-6  # [m]
REFLECTIVE_EDGES = Edges.uniform(EdgeKind.REFLECTIVE)


def continuous_wave() -> ContinuousWave:
    return ContinuousWave.with_default_ramp(WAVELENGTH)


def scene_with(sources, width, height, cell_size, edges=REFLECTIVE_EDGES) -> Scene:
    return Scene(
        width=width,
        height=height,
        cell_size=cell_size,
        design_wavelength=WAVELENGTH,
        edges=edges,
        sources=tuple(sources),
    )


def loaded_solver(solver_class: type[Solver], scene: Scene) -> Solver:
    solver = solver_class(Medium.from_rasterized(rasterize(scene), WAVELENGTH))
    solver.load_sources(scene.sources, WAVELENGTH)
    return solver


def cell_values(solver: Solver, cells) -> np.ndarray:
    """u [u] at the centres of the given cells (ix, iy), where ``sample_line`` is exact. Much
    cheaper than copying the whole state."""
    medium = solver.medium
    values = np.empty(len(cells))
    for index, (cell_x, cell_y) in enumerate(cells):
        centre = (
            medium.origin[0] + (cell_x + 0.5) * medium.cell_size,
            medium.origin[1] + (cell_y + 0.5) * medium.cell_size,
        )
        values[index] = solver.sample_line(centre, centre, 1)[0]
    return values


def steady_amplitude(solver: Solver, cells, settle_periods: float, read=None) -> np.ndarray:
    """Amplitude [u] of the Continuous Wave at the given cells: run settle_periods from the
    start, then fit two Periods of samples. ``read(solver)`` may replace ``cell_values`` with a
    faster way of reading the same cells."""
    read = read or (lambda current: cell_values(current, cells))
    phase_per_step = solver.sources[0].phase_per_step  # [rad]
    steps_per_period = 2 * math.pi / phase_per_step  # [-]
    solver.step(round(settle_periods * steps_per_period))
    sample_count = round(2 * steps_per_period)
    samples = np.empty((sample_count, len(cells)))
    phases = np.empty(sample_count)  # [rad]
    for sample in range(sample_count):
        phases[sample] = solver.step_number * phase_per_step
        samples[sample] = read(solver)
        solver.step(1)
    basis = np.stack([np.cos(phases), np.sin(phases), np.ones(sample_count)], axis=1)
    coefficients, *_ = np.linalg.lstsq(basis, samples, rcond=None)
    return np.hypot(coefficients[0], coefficients[1])


def cell_of(solver: Solver, point) -> tuple[int, int]:
    medium = solver.medium
    return (
        math.floor((point[0] - medium.origin[0]) / medium.cell_size),
        math.floor((point[1] - medium.origin[1]) / medium.cell_size),
    )


# ============================================
# THE KERNEL AGAINST THE FLOAT64 REFERENCE
# ============================================


def mixed_scene(one_sided: bool = False) -> Scene:
    """A damped, partly reflective Scene with every Source shape and time signal, two of them
    sharing a cell, and start times between steps. The line-shaped ones may be one-sided."""
    cell_size = WAVELENGTH / 10  # [m]
    centre = Pose(x=20.5 * cell_size, y=20.5 * cell_size)
    pulse = Pulse(envelope_width=0.5 * WAVELENGTH / 299_792_458.0)  # short, so it ends soon
    return scene_with(
        [
            Source(pose=centre, amplitude=1.0, shape=PointSource(), time_signal=continuous_wave()),
            Source(
                pose=centre,
                amplitude=-0.7,
                shape=PointSource(),
                time_signal=pulse,
                start_time=2.3e-15,
            ),
            Source(
                pose=Pose(x=12.2 * cell_size, y=22 * cell_size, angle=0.35),
                amplitude=0.5,
                shape=GaussianBeam(
                    waist=5 * cell_size, focus_distance=15 * cell_size, one_sided=one_sided
                ),
                time_signal=WavePacket(),
                start_time=1.1e-15,
            ),
            Source(
                pose=Pose(x=30 * cell_size, y=14.7 * cell_size, angle=-1.1),
                amplitude=2.0,
                shape=LineSource(length=12 * cell_size, one_sided=one_sided),
                time_signal=continuous_wave(),
            ),
        ],
        width=40 * cell_size,
        height=36 * cell_size,
        cell_size=cell_size,
        edges=Edges(
            left=EdgeKind.REFLECTIVE,
            right=EdgeKind.ABSORBING,
            bottom=EdgeKind.ABSORBING,
            top=EdgeKind.REFLECTIVE,
        ),
    )


@pytest.fixture(scope="module", params=[False, True], ids=["two-sided", "one-sided"])
def one_sided(request) -> bool:
    return request.param


@pytest.fixture(scope="module")
def mixed_solver(solver_class, one_sided):
    with loaded_solver(solver_class, mixed_scene(one_sided)) as solver:
        yield solver


@pytest.mark.parametrize("start_step", [0, 1_000_003])
def test_each_step_with_sources_matches_the_reference(mixed_solver, start_step):
    """Single steps from the GPU state, compared with the float64 reference including the Source
    increment, over the Sources' whole active life. Starting at step 1,000,003 checks that the
    phase keeps its precision late in a run (fixed-point phase on the GPU)."""
    solver = mixed_solver
    medium = solver.medium
    sources = solver.sources
    assert len(sources) == 4 and all(source.cell_count for source in sources)
    solver.set_state(
        SolverState(
            step_number=start_step,
            field=np.zeros(medium.shape),
            previous_field=np.zeros(medium.shape),
            intensity=np.zeros(medium.shape),
        )
    )
    worst_field = 0.0
    worst_intensity = 0.0
    for _ in range(160):
        before = solver.get_state()
        solver.step(1)
        after = solver.get_state()
        field, _, intensity = reference_step(
            before.field,
            before.previous_field,
            before.intensity,
            medium.step_coefficient(),
            medium.half_damping(),
            medium.intensity_rate(),
            source_increment(sources, before.step_number, medium.shape),
            step_number=before.step_number,
        )
        worst_field = max(worst_field, np.abs(after.field - field).max())
        worst_intensity = max(worst_intensity, np.abs(after.intensity - intensity).max())
    scale = np.abs(field).max()  # [u]
    assert scale > 0.1
    print(f"max |GPU − reference|: field {worst_field:.1e}, Intensity {worst_intensity:.1e}")
    assert worst_field < 2e-5 * scale
    assert worst_intensity < 2e-5 * scale**2


def test_sources_never_touch_reflective_cells(mixed_solver):
    solver = mixed_solver
    solver.reset()
    solver.step(300)
    state = solver.get_state()
    assert not np.any(state.field[solver.medium.reflective_mask])


def test_split_runs_and_checkpoints_with_sources_give_the_same_bits(
    solver_class, mixed_solver, one_sided
):
    """V6 with Sources: injection depends only on the step number, so a run split at an odd
    step, resumed from a Checkpoint, or repeated on a fresh solver gives the same bits."""
    scene = mixed_scene(one_sided)
    solver = mixed_solver
    solver.reset()
    solver.step(700)
    straight = solver.get_state()
    solver.reset()
    solver.step(377)
    checkpoint = solver.get_state()
    solver.step(323)
    split = solver.get_state()
    solver.set_state(checkpoint)
    solver.step(323)
    resumed = solver.get_state()
    with loaded_solver(solver_class, scene) as fresh_solver:
        fresh_solver.set_state(checkpoint)
        fresh_solver.step(323)
        fresh = fresh_solver.get_state()
    assert np.abs(straight.field).max() > 0.1
    assert straight.is_identical_to(split)
    assert straight.is_identical_to(resumed)
    assert straight.is_identical_to(fresh)


def test_load_medium_removes_sources_and_load_sources_keeps_the_state(solver_class):
    scene = mixed_scene()
    with loaded_solver(solver_class, scene) as solver:
        solver.step(50)
        state = solver.get_state()
        solver.load_sources(scene.sources[:1], WAVELENGTH)
        assert solver.get_state().is_identical_to(state)
        assert len(solver.sources) == 1
        solver.load_sources([], WAVELENGTH)
        assert solver.sources == ()
        solver.step(3)
        solver.load_sources(scene.sources, WAVELENGTH)
        solver.load_medium(solver.medium)
        assert solver.sources == ()
        solver.step(50)
        assert not np.any(solver.get_state().field)


def test_more_sources_than_the_initial_capacity(solver_class):
    """Nine Point Sources outgrow the initial capacity of eight; the buffer grows."""
    cell_size = WAVELENGTH / 10  # [m]
    sources = [
        Source(
            pose=Pose(x=(4.5 + 3 * index) * cell_size, y=16.5 * cell_size),
            amplitude=1.0,
            shape=PointSource(),
            time_signal=continuous_wave(),
        )
        for index in range(9)
    ]
    scene = scene_with(sources, 32 * cell_size, 32 * cell_size, cell_size)
    with loaded_solver(solver_class, scene) as solver:
        solver.step(40)
        field = solver.get_state().field
        medium = solver.medium
        expected = SolverState.zeros(solver.shape)
        arrays = (expected.field, expected.previous_field, expected.intensity)
        for step_number in range(40):
            arrays = reference_step(
                *arrays,
                medium.step_coefficient(),
                medium.half_damping(),
                medium.intensity_rate(),
                source_increment(solver.sources, step_number, solver.shape),
                step_number=step_number,
            )
        assert len(solver.sources) == 9
    np.testing.assert_allclose(field, arrays[0], atol=1e-4 * np.abs(arrays[0]).max())


# ============================================
# ACCEPTANCE: AMPLITUDES (SPEC §3.5)
# ============================================


# 6: the resolution warning threshold, 10: the default (SPEC §3.3)
@pytest.mark.parametrize("cells_per_wavelength", [6, 10, 20])
@pytest.mark.parametrize("offset_cells", [0.0, 0.25, 0.5])
def test_line_source_emits_a_plane_wave_of_amplitude_a(
    solver_class, cells_per_wavelength, offset_cells
):
    """An infinite Line Source (full height of a periodic axis) emits plane waves of amplitude A
    in both directions, within 2%, wherever it sits relative to the cell centres."""
    cell_size = WAVELENGTH / cells_per_wavelength  # [m]
    width = 30 * WAVELENGTH  # [m] long enough that wall reflections arrive after the fit
    height = 2 * WAVELENGTH  # [m]
    source_x = (round(15 * cells_per_wavelength) + 0.5 + offset_cells) * cell_size  # [m]
    source = Source(
        pose=Pose(x=source_x, y=height / 2),
        amplitude=1.7,
        shape=LineSource(length=height),
        time_signal=continuous_wave(),
    )
    edges = Edges(periodic_y=True, left=EdgeKind.REFLECTIVE, right=EdgeKind.REFLECTIVE)
    with loaded_solver(
        solver_class, scene_with([source], width, height, cell_size, edges)
    ) as solver:
        cells = [
            cell_of(solver, (source_x + distance, height * fraction))
            for distance in (-3 * WAVELENGTH, 3 * WAVELENGTH, 6 * WAVELENGTH)
            for fraction in (0.1, 0.6)
        ]
        amplitude = steady_amplitude(solver, cells, settle_periods=10)
    print(f"Line Source amplitude / A: {np.round(amplitude / 1.7, 5)}")
    np.testing.assert_allclose(amplitude / 1.7, 1.0, atol=0.02)


@pytest.mark.parametrize("angle_degrees", [0.0, 30.0, 45.0, 117.0])
def test_rotated_line_source_emits_amplitude_a_in_its_centre_region(solver_class, angle_degrees):
    """A long finite Line Source at any rotation: plane wave of amplitude A within 2% near its
    centre, 3 wavelengths in front of it, 10 cells per wavelength (the default)."""
    cell_size = WAVELENGTH / 10  # [m]
    size = 50 * WAVELENGTH  # [m]
    pose = Pose(
        x=size / 2 + 0.123 * cell_size,
        y=size / 2 + 0.377 * cell_size,
        angle=math.radians(angle_degrees),
    )
    source = Source(
        pose=pose,
        amplitude=1.0,
        shape=LineSource(length=36 * WAVELENGTH),
        time_signal=continuous_wave(),
    )
    with loaded_solver(solver_class, scene_with([source], size, size, cell_size)) as solver:
        cells = [
            cell_of(solver, pose.to_scene(3 * WAVELENGTH, along))
            for along in np.linspace(-4 * WAVELENGTH, 4 * WAVELENGTH, 9)
        ]
        amplitude = steady_amplitude(solver, cells, settle_periods=8)
    print(f"{angle_degrees}°: amplitude / A from {amplitude.min():.4f} to {amplitude.max():.4f}")
    np.testing.assert_allclose(amplitude, 1.0, atol=0.02)


@pytest.mark.parametrize("cells_per_wavelength", [6, 10, 20])
def test_point_source_gives_amplitude_a_at_one_wavelength(solver_class, cells_per_wavelength):
    """Amplitude A at r = λ within 5% (SPEC §3.5), and the 2D Green's function's |H₀(kr)| decay
    further out, read at cells whose exact distance is used."""
    cell_size = WAVELENGTH / cells_per_wavelength  # [m]
    size = 40 * WAVELENGTH  # [m]
    source = Source(
        pose=Pose(x=size / 2, y=size / 2),
        amplitude=0.8,
        shape=PointSource(),
        time_signal=continuous_wave(),
    )
    with loaded_solver(solver_class, scene_with([source], size, size, cell_size)) as solver:
        centre_x = int(solver.sources[0].cell_x[0])
        centre_y = int(solver.sources[0].cell_y[0])
        cells = []
        for radius in (1, 2, 3):  # [wavelengths]
            for angle in (0.0, math.pi / 8, math.pi / 4):
                cells.append(
                    (
                        centre_x + round(radius * cells_per_wavelength * math.cos(angle)),
                        centre_y + round(radius * cells_per_wavelength * math.sin(angle)),
                    )
                )
        amplitude = steady_amplitude(solver, cells, settle_periods=10)
    distance = np.array([math.hypot(x - centre_x, y - centre_y) for x, y in cells]) * cell_size
    wavenumber = 2 * math.pi / WAVELENGTH  # [rad/m]
    expected = (
        0.8
        * np.array([hankel_zero_magnitude(wavenumber * value) for value in distance])
        / POINT_SOURCE_HANKEL
    )
    ratio = (amplitude / expected).reshape(3, 3)  # [radius, angle]
    print(f"Point Source amplitude / expected at 1, 2, 3 λ (rows): {np.round(ratio, 4)}")
    np.testing.assert_allclose(ratio[0], 1.0, atol=0.05)  # SPEC: A at one wavelength
    np.testing.assert_allclose(ratio[1:], 1.0, atol=0.02)  # the lattice factor fixes the far field


@pytest.mark.parametrize(
    ("signal", "cells_per_wavelength", "travel_wavelengths"),
    [
        pytest.param(Pulse.with_default_width(WAVELENGTH), 16, 4.0, id="Pulse"),
        # a single cycle is broadband (its spectrum reaches 2ω and beyond), so grid dispersion
        # reshapes it as it travels: 3% per wavelength travelled at 16 cells per wavelength,
        # 4 times less at 32. Check it close to the Source at a fine resolution.
        pytest.param(WavePacket(), 32, 1.0, id="Wave Packet"),
    ],
)
@pytest.mark.parametrize("is_one_sided", [False, True], ids=["two-sided", "one-sided"])
def test_line_source_emits_the_time_signal_itself(
    solver_class, signal, cells_per_wavelength, travel_wavelengths, is_one_sided
):
    """The source term is ds/dt, so a Line Source's wave is A s(t − x/c): the signal arrives
    with its own shape (within 2% of A) and leaves no static offset behind. The walls are far
    enough that no reflection reaches the probe during the run."""
    cell_size = WAVELENGTH / cells_per_wavelength  # [m]
    width = 80 * WAVELENGTH  # [m]
    height = 2 * WAVELENGTH  # [m]
    source_x = (cells_per_wavelength * 30 + 0.5) * cell_size  # [m]
    edges = Edges(periodic_y=True, left=EdgeKind.REFLECTIVE, right=EdgeKind.REFLECTIVE)
    source = Source(
        pose=Pose(x=source_x, y=height / 2),
        amplitude=1.3,
        shape=LineSource(length=height, one_sided=is_one_sided),
        time_signal=signal,
    )
    with loaded_solver(
        solver_class, scene_with([source], width, height, cell_size, edges)
    ) as solver:
        grid_source_ = solver.sources[0]
        probe = cell_of(solver, (source_x + travel_wavelengths * WAVELENGTH, height / 2))
        _, last_active = grid_source_.active_steps()
        travel_phase = 2 * math.pi * travel_wavelengths  # [rad]
        step_count = last_active + round((travel_phase + 4 * math.pi) / grid_source_.phase_per_step)
        trace = np.empty(step_count)
        for step_number in range(step_count):
            trace[step_number] = cell_values(solver, [probe])[0]
            solver.step(1)
    theta = grid_source_.local_phase(np.arange(step_count))  # [rad]
    best_error = math.inf
    for delay in np.linspace(travel_phase - 0.5 * math.pi, travel_phase + 0.5 * math.pi, 401):
        expected = 1.3 * signal_value(
            grid_source_.signal_kind,
            theta - delay,
            grid_source_.ramp_phase,
            grid_source_.envelope_width,
        )
        best_error = min(best_error, np.abs(trace - expected).max())
    print(f"max |u − A s(t − x/c)| / A = {best_error / 1.3:.4f}")
    assert best_error < 0.02 * 1.3
    assert np.abs(trace[-20:]).max() < 2e-3 * 1.3  # no static offset left behind


# ============================================
# ACCEPTANCE: GAUSSIAN BEAM FOCUS
# ============================================


# exact 2D scalar diffraction of the same aperture field (angular spectrum, WP1.6 notes)
EXACT_PEAK_WAVELENGTHS = {20.0: 19.64, 30.0: 29.02}


@pytest.mark.parametrize("focus_wavelengths", [20.0, 30.0])
def test_focused_gaussian_beam_peaks_within_10_percent_of_the_focus_distance(
    solver_class, focus_wavelengths
):
    """w₀ = 8λ and 6 cells per wavelength (the resolution warning threshold, the worst case).

    The intensity peak is not at d even in exact physics: with Fresnel number w₀²/(λd) of 2–3
    a beam peaks short of its geometric focus (paraxial estimate d / (1 + (d/z_R)²) with
    z_R = π w₀²/λ). Exact 2D diffraction of the same aperture field puts the peak at 19.64λ and
    29.02λ. The grid's dispersion shortens it further: 0.75λ and 1.16λ here (WP1.15), 0.12λ and
    0.17λ at 12 cells per wavelength. The 5-point Laplacian gave 0.5λ and 0.9λ at 12. With the
    5-point Laplacian at d = 40λ the peak was 8.6% short, too near the 10% limit for a
    regression test.
    """
    cell_size = WAVELENGTH / 6  # [m]
    waist = 8 * WAVELENGTH  # [m]
    focus = focus_wavelengths * WAVELENGTH  # [m]
    width = focus + 25 * WAVELENGTH  # [m]
    height = 48 * WAVELENGTH  # [m]
    source_x = 6 * WAVELENGTH  # [m]
    source = Source(
        pose=Pose(x=source_x, y=height / 2),
        amplitude=1.0,
        shape=GaussianBeam(waist=waist, focus_distance=focus),
        time_signal=continuous_wave(),
    )
    edges = Edges.uniform(EdgeKind.ABSORBING)
    with loaded_solver(
        solver_class, scene_with([source], width, height, cell_size, edges)
    ) as solver:
        # one row of cells along the axis, read in one call (exact at the centres)
        medium = solver.medium
        first_x, row = cell_of(solver, (source_x + 2 * WAVELENGTH, height / 2))
        last_x, _ = cell_of(solver, (width - 3 * WAVELENGTH, height / 2))
        cells = [(cell_x, row) for cell_x in range(first_x, last_x + 1)]
        centre_y = medium.origin[1] + (row + 0.5) * cell_size  # [m]
        first = (medium.origin[0] + (first_x + 0.5) * cell_size, centre_y)
        last = (medium.origin[0] + (last_x + 0.5) * cell_size, centre_y)
        distances = first[0] + np.arange(len(cells)) * cell_size - source_x  # [m]
        settle = (width - source_x) / WAVELENGTH + 6  # [Periods] cross the Scene, then settle
        amplitude = steady_amplitude(
            solver,
            cells,
            settle_periods=settle,
            read=lambda current: current.sample_line(first, last, len(cells)),
        )
    peak = np.argmax(amplitude)
    # parabola through the three samples around the maximum
    left, middle, right = amplitude[peak - 1 : peak + 2]
    shift = 0.5 * (left - right) / (left - 2 * middle + right)  # [cells]
    peak_distance = distances[peak] + shift * cell_size  # [m]
    rayleigh_range = math.pi * waist**2 / WAVELENGTH  # [m]
    predicted = focus / (1 + (focus / rayleigh_range) ** 2)  # [m]
    print(
        f"focus {focus_wavelengths:.0f} λ: peak at {peak_distance / WAVELENGTH:.2f} λ (exact "
        f"diffraction {EXACT_PEAK_WAVELENGTHS[focus_wavelengths]} λ, paraxial waist "
        f"{predicted / WAVELENGTH:.2f} λ), peak amplitude {amplitude.max():.2f} A"
    )
    assert peak_distance == pytest.approx(focus, rel=0.10)
    assert amplitude.max() > 1.5  # it really focuses


# ============================================
# ACCEPTANCE: INTENSITY EVERY SECOND STEP (WP1.13)
# ============================================


# measured 2026-12-21: largest step difference 3.17% at 6, 1.63% at 10 cells per wavelength
@pytest.mark.parametrize(("cells_per_wavelength", "step_limit"), [(6, 0.04), (10, 0.02)])
def test_intensity_every_second_step_matches_the_every_step_moving_average(
    solver_class, cells_per_wavelength, step_limit
):
    """A steady Continuous Wave plane wave: the solver's Intensity, updated every second step
    with twice the weight (SPEC §3.6), against the every-step moving average I ← I + (Δt/τ_I)
    (u² − I) computed on the host from the same u at every step.

    Their means over two Periods agree within 1% (WP1.13 acceptance; measured 6·10⁻⁵ at 10 and
    2·10⁻³ at 6 cells per wavelength). Step by step they differ by up to 1.6% at 10 and 3.2% at
    6 cells per wavelength: on the steps that don't update, the solver holds a value the
    every-step average has already moved on from, and that move is up to (Δt/τ_I) u² per step.
    No scheme that updates every second step can avoid it. The every-step average itself
    ripples by ±4% of its mean at twice the wave frequency."""
    cell_size = WAVELENGTH / cells_per_wavelength  # [m]
    width = 12 * WAVELENGTH  # [m]
    height = 1 * WAVELENGTH  # [m]
    source_x = 3 * WAVELENGTH  # [m]
    source = Source(
        pose=Pose(x=source_x, y=height / 2),
        amplitude=1.0,
        shape=LineSource(length=height),
        time_signal=continuous_wave(),
    )
    edges = Edges(periodic_y=True, left=EdgeKind.ABSORBING, right=EdgeKind.ABSORBING)
    with loaded_solver(
        solver_class, scene_with([source], width, height, cell_size, edges)
    ) as solver:
        cells_x = np.array(
            [
                cell_of(solver, (source_x + distance * WAVELENGTH, 0.3 * height))[0]
                for distance in (2.0, 4.3, 6.6)
            ]
        )
        cell_y = cell_of(solver, (source_x, 0.3 * height))[1]
        every_step_rate = solver.medium.intensity_rate() / 2  # [-] Δt/τ_I
        steps_per_period = 2 * math.pi / solver.sources[0].phase_per_step  # [-]
        compared_steps = round(2 * steps_per_period)
        total_steps = round(25 * steps_per_period)  # ramp 3 Periods, then ≫ τ_I = 2 Periods
        every_step = np.zeros(cells_x.size)  # [u²]
        every_step_values = []
        solver_values = []
        for step in range(total_steps):
            solver.step(1)
            state = solver.get_state()
            value = state.field[cells_x, cell_y].astype(np.float64)  # [u] u^(n+1)
            every_step += every_step_rate * (value**2 - every_step)
            if step >= total_steps - compared_steps:
                every_step_values.append(every_step.copy())
                solver_values.append(state.intensity[cells_x, cell_y].astype(np.float64))
    every_step_values = np.array(every_step_values)  # [u²] (step, cell)
    solver_values = np.array(solver_values)  # [u²]
    every_step_mean = every_step_values.mean(axis=0)  # [u²]
    mean_error = np.abs(solver_values.mean(axis=0) / every_step_mean - 1)  # [-]
    step_error = np.abs(solver_values - every_step_values).max(axis=0) / every_step_mean  # [-]
    ripple = (every_step_values.max(axis=0) - every_step_values.min(axis=0)) / every_step_mean
    print(
        f"{cells_per_wavelength} cells per wavelength: mean I {np.round(every_step_mean, 4)}, "
        f"error of the mean {mean_error.max():.1e}, largest step difference "
        f"{step_error.max():.2%}, ripple of the every-step average {ripple.max():.1%}"
    )
    np.testing.assert_allclose(every_step_mean, 0.5, rtol=0.03)  # a plane wave of amplitude 1
    assert mean_error.max() < 0.01
    assert step_error.max() < step_limit
