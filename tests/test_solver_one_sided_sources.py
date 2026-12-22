"""One-sided Sources in a solver (WP2.5a): what they emit forwards and backwards.

A one-sided Source is compared with the two-sided one in the same place, which emits the same wave
both ways. The amplitudes come from maps over the whole Scene: of a Continuous Wave's steady state.
"Backwards" is the largest value anywhere behind the Source, from 2 λ behind its line on, not only
on its axis. For a Pulse or Wave Packet it is the largest |u| along two lines behind it.
"""

import math

import numpy as np
import pytest
from test_solver_sources import (
    WAVELENGTH,
    cell_values,
    continuous_wave,
    loaded_solver,
    scene_with,
)

from wave_dojo.model import (
    BasicShape,
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    GaussianBeam,
    LineSource,
    Pose,
    Pulse,
    Rectangle,
    Scene,
    Source,
    WavePacket,
)
from wave_dojo.solver.sources import signal_value

CELL_SIZE = WAVELENGTH / 10  # [m] the default resolution
ABSORBING_EDGES = Edges.uniform(EdgeKind.ABSORBING)
SIGNALS = {
    "Continuous Wave": ContinuousWave.with_default_ramp(WAVELENGTH),
    "Pulse": Pulse.with_default_width(WAVELENGTH),
    "Wave Packet": WavePacket(),
}


def glass_everywhere(width: float, height: float, refractive_index: float) -> tuple:
    """A block of glass larger than the Scene, or nothing for vacuum."""
    if refractive_index == 1.0:
        return ()
    return (
        BasicShape(
            pose=Pose(width / 2, height / 2),
            geometry=Rectangle(width=2 * width, height=2 * height),
            material=CustomIndexMaterial(refractive_index=refractive_index),
        ),
    )


def beam_scene(shape, signal, size, angle=0.0, refractive_index=1.0) -> Scene:
    """A Source near the middle of a square Scene of a size [λ], off the cell centres."""
    extent = size * WAVELENGTH  # [m]
    source = Source(
        pose=Pose(extent / 2 + 0.123 * CELL_SIZE, extent / 2 + 0.377 * CELL_SIZE, angle),
        amplitude=1.0,
        shape=shape,
        time_signal=signal,
    )
    return Scene(
        width=extent,
        height=extent,
        cell_size=CELL_SIZE,
        design_wavelength=WAVELENGTH,
        edges=ABSORBING_EDGES,
        optical_elements=glass_everywhere(extent, extent, refractive_index),
        sources=(source,),
    )


def amplitude_map(solver, periods: float) -> np.ndarray:
    """The amplitude [u] of a Continuous Wave in every cell over the last two of so many Periods,
    from a least-squares fit of a cos ωt + b sin ωt + c."""
    phase_per_step = solver.sources[0].phase_per_step  # [rad]
    steps_per_period = 2 * math.pi / phase_per_step  # [-]
    sample_count = round(2 * steps_per_period)
    solver.step(round(periods * steps_per_period) - sample_count)
    phase = phase_per_step * (solver.step_number + 1 + np.arange(sample_count))  # [rad]
    fit = np.linalg.pinv(np.stack([np.cos(phase), np.sin(phase), np.ones(sample_count)], axis=1))
    phasor = np.zeros(solver.shape, dtype=complex)  # [u]
    for sample in range(sample_count):
        solver.step(1)
        phasor += solver.get_state().field * (fit[0, sample] + 1j * fit[1, sample])
    return np.abs(phasor)


def largest_along_lines(solver, periods: float, lines) -> list[np.ndarray]:
    """The largest |u| [u] of a Pulse or Wave Packet at points along some lines (start and end in
    Scene coordinates [m], number of points), which is much quicker to read than every cell."""
    steps_per_period = 2 * math.pi / solver.sources[0].phase_per_step  # [-]
    largest = [np.zeros(line[2]) for line in lines]  # [u]
    for _ in range(round(periods * steps_per_period)):
        solver.step(1)
        for values, line in zip(largest, lines, strict=True):
            np.maximum(values, np.abs(solver.sample_line(*line)), out=values)
    return largest


def local_coordinates(solver, pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    """The cell centres in a Pose's local frame [λ]."""
    medium = solver.medium
    x = medium.origin[0] + (np.arange(medium.shape[0]) + 0.5) * medium.cell_size - pose.x  # [m]
    y = medium.origin[1] + (np.arange(medium.shape[1]) + 0.5) * medium.cell_size - pose.y  # [m]
    x, y = np.meshgrid(x, y, indexing="ij")
    cosine, sine = math.cos(pose.angle), math.sin(pose.angle)
    return (x * cosine + y * sine) / WAVELENGTH, (y * cosine - x * sine) / WAVELENGTH


class EmittedWaves:
    """The amplitude maps of a one-sided and a two-sided Source of the same shape."""

    def __init__(
        self, solver_class, shape_class, parameters, signal, size, periods, **placement
    ) -> None:
        self.maps = {}
        for one_sided in (False, True):
            shape = shape_class(**parameters, one_sided=one_sided)
            scene = beam_scene(shape, signal, size, **placement)
            with loaded_solver(solver_class, scene) as solver:
                self.maps[one_sided] = amplitude_map(solver, periods)
                along, across = local_coordinates(solver, scene.sources[0].pose)
        reach = size / 2 - 6  # [λ] leaves out the Edges, also for a rotated Source
        near = (np.abs(across) < reach) & (np.abs(along) < reach)
        self.ahead = near & (along > 2)
        self.behind = near & (along < -2)
        self.on_axis = (np.abs(across) < 0.5) & (along > 2) & (along < 6)

    def forward(self, one_sided: bool) -> float:
        """The mean amplitude [u] on the axis, 2 to 6 λ ahead of the Source."""
        return float(self.maps[one_sided][self.on_axis].mean())

    def largest(self, region: np.ndarray, one_sided: bool = True) -> float:
        return float(self.maps[one_sided][region].max())


# ============================================
# ACCEPTANCE: A WIDE COLLIMATED BEAM
# ============================================

# largest backward amplitude / forward amplitude: the limits, with a margin over the measured ones
BACKWARD_LIMITS = {"Continuous Wave": 0.002, "Pulse": 0.004, "Wave Packet": 0.05}


@pytest.mark.parametrize("refractive_index", [1.0, 1.5])
@pytest.mark.parametrize("angle_degrees", [0.0, 30.0])
def test_a_wide_continuous_beam_leaves_forwards_only(solver_class, angle_degrees, refractive_index):
    """w₀ = 6 λ. The limit of WP2.5a is 1% backwards."""
    waves = EmittedWaves(
        solver_class,
        GaussianBeam,
        {"waist": 6 * WAVELENGTH},
        continuous_wave(),
        size=44,
        periods=26 * refractive_index,
        angle=math.radians(angle_degrees),
        refractive_index=refractive_index,
    )
    one, two = waves.forward(True), waves.forward(False)
    backward = waves.largest(waves.behind) / one  # [-]
    print(
        f"{angle_degrees:.0f}°, n = {refractive_index}: forward {one:.4f} A (two-sided "
        f"{two:.4f}), backward / forward {backward:.2e}"
    )
    assert waves.largest(waves.behind, one_sided=False) > 0.9 * two  # the two-sided one does emit
    assert one == pytest.approx(1.0, abs=0.01)
    assert one == pytest.approx(two, abs=0.001)
    assert backward < BACKWARD_LIMITS["Continuous Wave"]


@pytest.mark.parametrize("signal_name", ["Pulse", "Wave Packet"])
@pytest.mark.parametrize("refractive_index", [1.0, 1.5])
@pytest.mark.parametrize("angle_degrees", [0.0, 30.0])
def test_a_wide_beam_of_another_signal_leaves_mostly_forwards(
    solver_class, angle_degrees, refractive_index, signal_name
):
    """These signals hold more than one frequency, and the cancellation is exact only at the
    Source's own. The two-sided beam emits the same both ways."""
    size = 40  # [λ]
    angle = math.radians(angle_degrees)
    largest = {}
    for one_sided in (False, True):
        shape = GaussianBeam(waist=6 * WAVELENGTH, one_sided=one_sided)
        scene = beam_scene(shape, SIGNALS[signal_name], size, angle, refractive_index)
        pose = scene.sources[0].pose

        def line(start, end, pose=pose):
            """Between two points given in the Source's frame [λ], four points per cell."""
            count = round(40 * math.dist(start, end)) + 1
            return (
                pose.to_scene(*(WAVELENGTH * value for value in start)),
                pose.to_scene(*(WAVELENGTH * value for value in end)),
                count,
            )

        lines = [
            line((-14, 0), (6, 0)),  # the axis, 40 points per λ
            line((-2.5, -12), (-2.5, 12)),
        ]
        with loaded_solver(solver_class, scene) as solver:
            axis, across = largest_along_lines(solver, 14 + 15 * refractive_index, lines)
        ahead, behind = axis[16 * 40 :], axis[: 12 * 40]  # 2 to 6 λ ahead, 2 to 14 λ behind
        largest[one_sided] = ahead.mean(), max(behind.max(), across.max())
    forward, backward = largest[True]  # [u]
    print(
        f"{angle_degrees:.0f}°, n = {refractive_index}, {signal_name}: forward {forward:.4f} A "
        f"(two-sided {largest[False][0]:.4f}), backward / forward {backward / forward:.2e}"
    )
    assert largest[False][1] > 0.9 * largest[False][0]
    assert forward == pytest.approx(largest[False][0], rel=0.02)
    assert backward / forward < BACKWARD_LIMITS[signal_name]


@pytest.mark.parametrize("cells_per_wavelength", [6, 10, 20])
@pytest.mark.parametrize("offset_cells", [0.0, 0.25, 0.5])
def test_a_plane_wave_cancels_at_any_resolution(solver_class, cells_per_wavelength, offset_cells):
    """An infinite one-sided Line Source, wherever it sits relative to the cell centres."""
    cell_size = WAVELENGTH / cells_per_wavelength  # [m]
    centre_cell = 15 * cells_per_wavelength
    source = Source(
        pose=Pose((centre_cell + 0.5 + offset_cells) * cell_size, WAVELENGTH),
        amplitude=1.7,
        shape=LineSource(length=2 * WAVELENGTH, one_sided=True),
        time_signal=continuous_wave(),
    )
    edges = Edges(periodic_y=True, left=EdgeKind.REFLECTIVE, right=EdgeKind.REFLECTIVE)
    scene = scene_with([source], 30 * WAVELENGTH, 2 * WAVELENGTH, cell_size, edges)
    with loaded_solver(solver_class, scene) as solver:
        amplitude = amplitude_map(solver, periods=12)[:, 3]
    distance = 3 * cells_per_wavelength
    forward = amplitude[centre_cell + distance] / 1.7  # [-]
    backward = amplitude[centre_cell - distance] / 1.7  # [-]
    print(f"forward {forward:.5f} A, backward {backward:.1e} A")
    assert forward == pytest.approx(1.0, abs=1e-3)
    assert backward < 1e-3


@pytest.mark.parametrize("signal_name", ["Pulse", "Wave Packet"])
@pytest.mark.parametrize("refractive_index", [1.0, 1.5])
def test_the_forward_signal_is_as_accurate_as_a_two_sided_one(
    solver_class, refractive_index, signal_name
):
    """max |u − A s(t − x/c)| one wavelength ahead of an infinite Line Source, at the default
    resolution. (``test_line_source_emits_the_time_signal_itself`` holds both kinds of Source to
    2% on a finer grid.)"""
    width = 60 * WAVELENGTH  # [m]
    cell_size = CELL_SIZE  # [m]
    errors = {}
    for one_sided in (False, True):
        source = Source(
            pose=Pose(300.5 * cell_size, WAVELENGTH / 2),
            amplitude=1.0,
            shape=LineSource(length=WAVELENGTH, one_sided=one_sided),
            time_signal=SIGNALS[signal_name],
        )
        scene = Scene(
            width=width,
            height=WAVELENGTH,
            cell_size=cell_size,
            design_wavelength=WAVELENGTH,
            edges=Edges(periodic_y=True, left=EdgeKind.REFLECTIVE, right=EdgeKind.REFLECTIVE),
            optical_elements=glass_everywhere(width, WAVELENGTH, refractive_index),
            sources=(source,),
        )
        with loaded_solver(solver_class, scene) as solver:
            loaded = solver.sources[0]
            step_count = loaded.active_steps()[1] + round(4 * math.pi / loaded.phase_per_step)
            trace = np.empty(step_count)
            for step in range(step_count):
                trace[step] = cell_values(solver, [(310, 4)])[0]
                solver.step(1)
        theta = loaded.local_phase(np.arange(step_count))  # [rad]
        travel = 2 * math.pi * refractive_index  # [rad]
        errors[one_sided] = min(
            np.abs(
                trace
                - signal_value(
                    loaded.signal_kind, theta - delay, envelope_width=loaded.envelope_width
                )
            ).max()
            for delay in np.linspace(travel - 0.5, travel + 0.5, 401)
        )  # [u] at the best arrival time: the grid's wave speed is not exactly c
    print(
        f"n = {refractive_index}, {signal_name}: error {errors[True]:.4f} A one-sided, "
        f"{errors[False]:.4f} A two-sided"
    )
    assert errors[True] < 1.1 * errors[False] + 0.002


# ============================================
# WHAT STILL LEAVES BACKWARDS
# ============================================


@pytest.mark.parametrize(
    ("waist", "focus", "angle_degrees", "limit"),
    # measured, SPEC §3.5: 0.7%, 0.7% and 0.3% of the focus
    [(4, 8, 0.0, 0.01), (4, 8, 30.0, 0.01), (4, 16, 0.0, 0.005)],
)
def test_a_focused_beam_leaves_little_backwards(solver_class, waist, focus, angle_degrees, limit):
    waves = EmittedWaves(
        solver_class,
        GaussianBeam,
        {"waist": waist * WAVELENGTH, "focus_distance": focus * WAVELENGTH},
        continuous_wave(),
        size=50,
        periods=40,
        angle=math.radians(angle_degrees),
    )
    peak = waves.largest(waves.ahead)  # [u]
    backward = waves.largest(waves.behind)  # [u]
    one = waves.maps[True]
    power = np.sum(one[waves.behind] ** 2) / np.sum(one[waves.ahead] ** 2)  # [-]
    print(
        f"w₀ = {waist} λ, d = {focus} λ, {angle_degrees:.0f}°: focus {peak:.3f} A (two-sided "
        f"{waves.largest(waves.ahead, False):.3f}), backward {backward:.4f} A = "
        f"{backward / peak:.2%} of the focus, power {power:.1e}"
    )
    assert peak == pytest.approx(waves.largest(waves.ahead, False), rel=0.01)
    assert backward / peak < limit


@pytest.mark.parametrize(
    ("shape_class", "parameters", "limit"),
    [
        pytest.param(LineSource, {"length": 20 * WAVELENGTH}, 0.06, id="Line Source"),
        pytest.param(GaussianBeam, {"waist": 1 * WAVELENGTH}, 0.015, id="narrow beam"),
        pytest.param(GaussianBeam, {"waist": 3 * WAVELENGTH}, 0.004, id="beam"),
    ],
)
def test_what_a_collimated_source_leaves_backwards(solver_class, shape_class, parameters, limit):
    """The ends of a Line Source and a narrow beam radiate at large angles, where the
    cancellation is incomplete."""
    waves = EmittedWaves(
        solver_class, shape_class, parameters, continuous_wave(), size=44, periods=40
    )
    backward = waves.largest(waves.behind)  # [u]
    one = waves.maps[True]
    power = np.sum(one[waves.behind] ** 2) / np.sum(one[waves.ahead] ** 2)  # [-]
    print(f"{shape_class.__name__} {parameters}: backward {backward:.4f} A, power {power:.1e}")
    assert backward < limit


# ============================================
# ACCEPTANCE: WAVES PASS BACK THROUGH THE SOURCE
# ============================================


def test_the_wave_from_a_curved_mirror_passes_back_through_the_source(solver_class):
    """Behind a one-sided Source, only the wave that the Curved Mirror throws back is left. It must
    equal the reflected wave alone, which is what the mirror adds to a two-sided Source's field."""
    size = 40 * WAVELENGTH  # [m]
    pose = Pose(12 * WAVELENGTH + 0.123 * CELL_SIZE, size / 2 + 0.377 * CELL_SIZE)

    def scene(one_sided: bool, with_mirror: bool) -> Scene:
        mirror = CurvedMirror(
            pose=Pose(30 * WAVELENGTH, size / 2),
            radius=-40 * WAVELENGTH,
            clear_aperture=30 * WAVELENGTH,
            thickness=WAVELENGTH,
        )
        source = Source(
            pose=pose,
            amplitude=1.0,
            shape=GaussianBeam(waist=5 * WAVELENGTH, one_sided=one_sided),
            time_signal=continuous_wave(),
        )
        return Scene(
            width=size,
            height=size,
            cell_size=CELL_SIZE,
            design_wavelength=WAVELENGTH,
            edges=ABSORBING_EDGES,
            optical_elements=(mirror,) if with_mirror else (),
            sources=(source,),
        )

    fields = {}
    for one_sided, with_mirror in ((True, True), (False, True), (False, False)):
        with loaded_solver(solver_class, scene(one_sided, with_mirror)) as solver:
            steps_per_period = 2 * math.pi / solver.sources[0].phase_per_step  # [-]
            solver.step(round(70 * steps_per_period))  # the light arrives after about 45 Periods
            fields[one_sided, with_mirror] = solver.get_state().field.astype(np.float64)
            along, across = local_coordinates(solver, pose)
    behind = (along < -2) & (along > -11) & (np.abs(across) < 18)
    reflected = (fields[False, True] - fields[False, False])[behind]  # [u]
    difference = np.abs(fields[True, True][behind] - reflected).max()  # [u]
    print(
        f"reflected wave behind the Source: up to {np.abs(reflected).max():.3f} A, "
        f"one-sided − reflected: at most {difference:.4f} A"
    )
    assert np.abs(reflected).max() > 0.5
    assert difference < 0.01 * np.abs(reflected).max()
