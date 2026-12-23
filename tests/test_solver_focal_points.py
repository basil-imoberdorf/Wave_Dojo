"""The Expected focus (``app/expected_focus.py``) against the simulated brightest point (WP2.11).

A plane wave from a Line Source right in front of a Lens and as long as its aperture, as in V3, so
that no light passes beside it. In front of the mirror the Source has to be further away than the
focus. There it is as long as the Scene is high, or it would light the rim too weakly. The brightest
point is the maximum on the axis of the steady-state |U|², twice the time-averaged Intensity.

**The tolerance comes from V3, not from these results.** At 12 cells per wavelength, the known error
of the grid is 0.87% of f for the V3 Lens and 0.75% for a concave mirror (WP1.14 notes). Twice
that is allowed, because these elements have other shapes. Since n is corrected for the grid (WP4.3)
it is 0.59% for the V3 Lens. The tolerance stayed, because the Aspheric Lens is still 0.83% off on
a fine grid, which the correction can't change. The textbook focal point is further away than the
tolerance from the simulated brightest point in every case here, so it would fail the test.

**What the calculation leaves out** is small here, as the Fresnel numbers a²/(λ f) are 8 or more and
the rims thin. For less, the simulated focus lies closer to the Lens by up to 3% of f, on any grid
(WP2.11 notes), since a wave is weaker along a rim, and near the ends of a Line Source.

**The Aspheric Lens** (WP3.9) has no aberration for light from its flat side, so its brightest point
is close to its focal point, which there can't be told from the Expected focus on this grid. What it
is made for is tested instead: it is brighter than the same Lens with a circle.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from wave_dojo.app import BuilderItem, NewNodeDrag, indices_on_grid
from wave_dojo.app.focal_points import focal_points
from wave_dojo.model import (
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    Lens,
    LineSource,
    PointSource,
    Pose,
    Project,
    Scene,
    SimulationSettings,
    Source,
    surface_sag,
)
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium, Solver

WAVELENGTH = 1e-6  # [m]
CELLS_PER_WAVELENGTH = 12  # [-]
LENS_GRID_ERROR = 0.0087  # [-] of f, V3 at 12 cells per wavelength with the true n
MIRROR_GRID_ERROR = 0.0075  # [-] of f, a concave mirror at 12 cells per wavelength
ALLOWED = 2  # [-] times the known error
GLASS = CustomIndexMaterial(refractive_index=1.5)
SIDE_MARGIN = 10 * WAVELENGTH  # [m] between the rim and the Edges


def lens(radius_1: float, radius_2: float, half_aperture: float, conic_2: float = 0.0) -> Lens:
    """A Lens with the given sizes [wavelengths], and a rim 1 wavelength thick."""
    bulge = surface_sag(radius_1, half_aperture) - surface_sag(radius_2, half_aperture, conic_2)
    return Lens(
        pose=Pose(0.0, 0.0),
        radius_1=radius_1 * WAVELENGTH,
        radius_2=radius_2 * WAVELENGTH,
        conic_2=conic_2,
        centre_thickness=(bulge + 1) * WAVELENGTH,
        clear_aperture=2 * half_aperture * WAVELENGTH,
        material=GLASS,
    )


def axial_wave(
    solver_class: type[Solver],
    element: Lens | CurvedMirror | None,
    size: tuple[float, float],
    source_x: float,
    source_length: float,
    ends: tuple[float, float],
    cells_per_wavelength: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The steady wave on the axis of a Scene.

    Args:
        element: its Pose is at the height of the axis, or None.
        size: width and height of the Scene [m].
        source_x: where the Line Source is [m]. It emits toward +x.
        source_length: [m]. What reaches beyond the Scene is cut off.
        ends: the part of the axis [m].

    Returns:
        x [m] of the cells there, and their complex amplitudes [u].
    """
    cell_size = WAVELENGTH / cells_per_wavelength  # [m]
    scene = Scene(
        width=size[0],
        height=size[1],
        cell_size=cell_size,
        design_wavelength=WAVELENGTH,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=[] if element is None else [element],
        sources=[
            Source(
                pose=Pose(source_x, size[1] / 2),
                amplitude=1.0,
                shape=LineSource(length=source_length, one_sided=True),
                time_signal=ContinuousWave.with_default_ramp(WAVELENGTH),
            )
        ],
    )
    rasterized = rasterize(scene, refractive_indices=indices_on_grid(scene))
    medium = Medium.from_rasterized(rasterized, WAVELENGTH)
    with solver_class(medium) as solver:
        solver.load_sources(scene.sources, WAVELENGTH)
        row = math.floor((size[1] / 2 - medium.origin[1]) / cell_size)
        y = medium.origin[1] + (row + 0.5) * cell_size  # [m]
        first, last = (math.floor((end - medium.origin[0]) / cell_size) for end in ends)
        x = medium.origin[0] + (np.arange(first, last + 1) + 0.5) * cell_size  # [m]
        phase_per_step = solver.sources[0].phase_per_step  # [rad]
        steps_per_period = 2 * math.pi / phase_per_step  # [-]
        # to the far side and back, and time to settle
        solver.step(round((2 * size[0] / WAVELENGTH + 20) * steps_per_period))
        phases, samples = [], []  # [rad], [u]
        for _ in range(round(2 * steps_per_period)):
            phases.append(solver.step_number * phase_per_step)
            samples.append(solver.sample_line((x[0], y), (x[-1], y), len(x)))
            solver.step(1)
    basis = np.column_stack([np.cos(phases), np.sin(phases), np.ones(len(phases))])
    in_phase, quadrature, _ = np.linalg.lstsq(basis, np.array(samples), rcond=None)[0]
    return x, in_phase + 1j * quadrature


def brightest(x: np.ndarray, wave: np.ndarray) -> float:
    """x [m] of the highest |U|², between the cells by a parabola."""
    intensity = np.abs(wave) ** 2  # [u²]
    peak = int(np.argmax(intensity))
    left, middle, right = intensity[peak - 1 : peak + 2]
    return x[peak] + 0.5 * (left - right) / (left - 2 * middle + right) * (x[1] - x[0])


def wave_behind(
    solver_class: type[Solver], element: Lens, cells_per_wavelength: float
) -> tuple[np.ndarray, np.ndarray]:
    """The distances from the rear vertex [m] of a Lens, and the wave [u] there, for light along
    +x."""
    behind = focal_points(element, WAVELENGTH)[0]
    half_aperture = element.clear_aperture / 2  # [m]
    front_sag = surface_sag(element.radius_1, half_aperture, element.conic_1)  # [m]
    front = 6 * WAVELENGTH + max(0.0, -front_sag)  # [m] vertex
    rear = front + element.centre_thickness  # [m] vertex
    rim = rear + max(0.0, surface_sag(element.radius_2, half_aperture, element.conic_2))  # [m]
    width = rear + behind.distance + 15 * WAVELENGTH  # [m]
    height = element.clear_aperture + 2 * SIDE_MARGIN  # [m]
    placed = _at(element, (front + rear) / 2, height / 2)
    x, wave = axial_wave(
        solver_class,
        placed,
        (width, height),
        2 * WAVELENGTH,
        element.clear_aperture,
        (rim + WAVELENGTH, width - WAVELENGTH),
        cells_per_wavelength,
    )
    return x - rear, wave


def compare_lens(
    solver_class: type[Solver], element: Lens, cells_per_wavelength: float
) -> tuple[float, float, float]:
    """(textbook, expected, simulated) distance [m] of the focus behind a Lens for light along
    +x."""
    behind = focal_points(element, WAVELENGTH)[0]
    simulated = brightest(*wave_behind(solver_class, element, cells_per_wavelength))
    return behind.distance, behind.expected_distance, simulated


def compare_mirror(solver_class: type[Solver], element: CurvedMirror, cells_per_wavelength: float):
    """The same for a concave mirror. The incident wave is taken away, by a run without the mirror.
    With it, there are fringes half a wavelength apart, and the brightest one can be beside the
    focus."""
    (focus,) = focal_points(element, WAVELENGTH)
    source_x = 2 * WAVELENGTH  # [m]
    vertex = source_x + 12 * WAVELENGTH + focus.distance  # [m]
    size = (
        vertex + element.thickness + 3 * WAVELENGTH,
        element.clear_aperture + 4 * SIDE_MARGIN,
    )  # [m]
    placed = _at(element, vertex + element.thickness / 2, size[1] / 2)
    ends = (source_x + WAVELENGTH, vertex - WAVELENGTH)  # [m]
    (x, wave), (_, incident) = (
        axial_wave(solver_class, each, size, source_x, size[1], ends, cells_per_wavelength)
        for each in (placed, None)
    )
    return focus.distance, focus.expected_distance, vertex - brightest(x, wave - incident)


def _at(element, x: float, y: float):
    """An element with its centre at a point [m]."""
    return replace(element, pose=Pose(x, y))


LENSES = {  # sizes in wavelengths
    "plano-convex, curved side first, NA 0.3": lens(50.0, math.inf, 30.0),
    "plano-convex, flat side first, NA 0.3": lens(math.inf, -50.0, 30.0),
    "biconvex, NA 0.4": lens(75.0, -75.0, 30.0),
    "meniscus, NA 0.2": lens(55.0, 110.0, 42.0),
}
MIRROR = CurvedMirror(
    pose=Pose(0.0, 0.0),
    radius=-150 * WAVELENGTH,
    clear_aperture=60 * WAVELENGTH,
    thickness=2 * WAVELENGTH,
)


def check(textbook: float, expected: float, simulated: float, focal_length: float, limit: float):
    difference = (simulated - expected) / focal_length  # [-]
    print(
        f"f = {focal_length / WAVELENGTH:.1f}, from the vertex: textbook "
        f"{textbook / WAVELENGTH:.2f}, expected {expected / WAVELENGTH:.2f}, simulated "
        f"{simulated / WAVELENGTH:.2f} wavelengths, difference {difference:+.2%} of f"
    )
    assert abs(difference) < limit
    assert abs(simulated - textbook) / focal_length > limit  # the textbook value isn't enough


@pytest.mark.parametrize("name", LENSES)
def test_a_lens_is_brightest_at_the_expected_focus(solver_class, name):
    element = LENSES[name]
    focal_length = focal_points(element, WAVELENGTH)[0].focal_length  # [m]
    distances = compare_lens(solver_class, element, CELLS_PER_WAVELENGTH)
    check(*distances, focal_length, ALLOWED * LENS_GRID_ERROR)


def test_a_concave_mirror_is_brightest_at_the_expected_focus(solver_class):
    distances = compare_mirror(solver_class, MIRROR, CELLS_PER_WAVELENGTH)
    check(*distances, abs(MIRROR.radius) / 2, ALLOWED * MIRROR_GRID_ERROR)


def test_an_aspheric_lens_is_much_brighter_than_the_same_lens_with_a_circle(solver_class):
    """The Preset in a new Scene: f = 36 wavelengths (20 µm at 550 nm) and an aperture as wide as f,
    R₂ = −(n − 1) f and K₂ = −n². At least 1.5 times as bright (SPEC §6), at the Expected focus.

    With a circle, the Lens is half a disc, and its outer third reflects all light. Its dot isn't
    compared: it is 3.2% of f too far away, and still 2.7% on a grid of 32 cells per wavelength
    (WP3.9 notes). So the calculation is less accurate there, as it was before WP3.9."""
    index, focal_length, half_aperture = GLASS.refractive_index, 36.0, 18.0
    radius_2 = -(index - 1) * focal_length  # [wavelengths]
    heights = []  # [u²]
    for conic_2 in (-(index**2), 0.0):
        element = lens(math.inf, radius_2, half_aperture, conic_2)
        (focus, _) = focal_points(element, WAVELENGTH)
        distances, wave = wave_behind(solver_class, element, CELLS_PER_WAVELENGTH)
        simulated = brightest(distances, wave)  # [m]
        heights.append((np.abs(wave) ** 2).max())
        difference = (simulated - focus.expected_distance) / focus.focal_length  # [-]
        print(
            f"K = {conic_2}: textbook {focus.distance / WAVELENGTH:.2f}, expected "
            f"{focus.expected_distance / WAVELENGTH:.2f}, simulated {simulated / WAVELENGTH:.2f} "
            f"wavelengths, difference {difference:+.2%} of f, |U|² = {heights[-1]:.2f}"
        )
        assert focus.focal_length == pytest.approx(focal_length * WAVELENGTH, rel=1e-9)
        if conic_2:
            assert abs(difference) < ALLOWED * LENS_GRID_ERROR
    print(f"{heights[0] / heights[1]:.2f} times as bright")
    assert heights[0] > 1.5 * heights[1]


def test_a_parabolic_mirror_is_brightest_at_its_focal_point(solver_class):
    """The Preset in a new Scene, f = 21 wavelengths: at the Expected focus, which is at the Focal
    point. With a circle, both are 1.5 wavelengths closer to the mirror."""
    focal_length = 21 * WAVELENGTH  # [m]
    limit = ALLOWED * MIRROR_GRID_ERROR * focal_length  # [m]
    for conic, closer in ((-1.0, 0.0), (0.0, 1.5)):  # [-], [wavelengths]
        element = CurvedMirror(
            pose=Pose(0.0, 0.0),
            radius=-2 * focal_length,
            conic=conic,
            clear_aperture=48 * WAVELENGTH,
            thickness=2 * WAVELENGTH,
        )
        textbook, expected, simulated = compare_mirror(solver_class, element, CELLS_PER_WAVELENGTH)
        print(
            f"K = {conic}: textbook {textbook / WAVELENGTH:.2f}, expected "
            f"{expected / WAVELENGTH:.2f}, simulated {simulated / WAVELENGTH:.2f} wavelengths"
        )
        assert abs(simulated - expected) < limit
        assert abs(textbook - closer * WAVELENGTH - simulated) < limit


# ============================================
# A POINT SOURCE AT THE EXPECTED FOCUS
# ============================================


def wave_across(
    solver_class: type[Solver], element: Lens, source_x: float, size: tuple[float, float], x: float
) -> tuple[np.ndarray, np.ndarray]:
    """The steady wave of a Point Source along a line across the Scene.

    Args:
        element: with its Pose, on the axis at half the height of the Scene.
        source_x: where the Point Source is, on the axis [m].
        size: width and height of the Scene [m].
        x: where the line is [m].

    Returns:
        y [m] from the axis, and the complex amplitudes [u].
    """
    cell_size = WAVELENGTH / CELLS_PER_WAVELENGTH  # [m]
    scene = Scene(
        width=size[0],
        height=size[1],
        cell_size=cell_size,
        design_wavelength=WAVELENGTH,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=[element],
        sources=[
            Source(
                pose=Pose(source_x, size[1] / 2),
                amplitude=1.0,
                shape=PointSource(),
                time_signal=ContinuousWave.with_default_ramp(WAVELENGTH),
            )
        ],
    )
    rasterized = rasterize(scene, refractive_indices=indices_on_grid(scene))
    medium = Medium.from_rasterized(rasterized, WAVELENGTH)
    y = np.arange(-size[1] / 2 + WAVELENGTH, size[1] / 2 - WAVELENGTH, cell_size)  # [m]
    ends = ((x, size[1] / 2 + y[0]), (x, size[1] / 2 + y[-1]))  # [m]
    with solver_class(medium) as solver:
        solver.load_sources(scene.sources, WAVELENGTH)
        phase_per_step = solver.sources[0].phase_per_step  # [rad]
        steps_per_period = 2 * math.pi / phase_per_step  # [-]
        solver.step(round((2 * size[0] / WAVELENGTH + 20) * steps_per_period))
        phases, samples = [], []  # [rad], [u]
        for _ in range(round(2 * steps_per_period)):
            phases.append(solver.step_number * phase_per_step)
            samples.append(solver.sample_line(*ends, len(y)))
            solver.step(1)
    basis = np.column_stack([np.cos(phases), np.sin(phases), np.ones(len(phases))])
    in_phase, quadrature, _ = np.linalg.lstsq(basis, np.array(samples), rcond=None)[0]
    return y, in_phase + 1j * quadrature


def defocus(y: np.ndarray, wave: np.ndarray, half_width: float) -> float:
    """By how many wavelengths the wavefronts of a beam are bent [-], from its axis to half_width
    [m] beside it: a parabola through the phase, weighted with the Intensity, which leaves out the
    ripples of diffraction."""
    inside = np.abs(y) <= half_width
    phase = np.unwrap(np.angle(wave[inside]))  # [rad]
    weight = np.abs(wave[inside])  # [u]
    curvature = np.polyfit(y[inside] / half_width, phase, 2, w=weight)[0]  # [rad]
    return abs(curvature) / (2 * math.pi)


def test_a_point_source_snapped_to_the_dot_makes_a_parallel_beam(solver_class):
    """The acceptance criterion of WP3.13. Rayleigh calls wavefronts flat up to λ/4 from the axis to
    the rim: beyond that, one could see where the light is going to meet."""
    element = LENSES["plano-convex, flat side first, NA 0.3"]
    before = focal_points(element, WAVELENGTH)[1]  # for light from the rear
    source_x = 5 * WAVELENGTH  # [m]
    middle = source_x + before.expected_distance + element.centre_thickness / 2  # [m]
    rear = middle + element.centre_thickness / 2  # [m] vertex
    size = (rear + 12 * WAVELENGTH, element.clear_aperture + 2 * SIDE_MARGIN)  # [m]
    placed = _at(element, middle, size[1] / 2)

    # the Point Source gets there by a drag
    scene = Scene(
        width=size[0],
        height=size[1],
        cell_size=WAVELENGTH / CELLS_PER_WAVELENGTH,
        design_wavelength=WAVELENGTH,
        optical_elements=[placed],
    )
    project = Project(scene=scene, simulation=SimulationSettings(duration=1e-13))  # [s]
    pixel_size = size[0] / 1200  # [m per px]
    drag = NewNodeDrag(project, BuilderItem.POINT_SOURCE)
    placement = drag.placed_at(
        source_x + 4 * pixel_size,
        size[1] / 2 - 3 * pixel_size,
        pixel_size,
        view=(0.0, 0.0, *size),
    )
    assert placement.text.endswith("at the expected focus of Lens")
    snapped_x = placement.node.pose.x  # [m]
    assert snapped_x == pytest.approx(source_x, rel=0, abs=1e-12)

    bent = {}
    half_width = 0.8 * element.clear_aperture / 2  # [m]
    for name, x in (
        ("snapped", snapped_x),
        ("10% of f too far", snapped_x - 0.1 * before.focal_length),
        ("10% of f too near", snapped_x + 0.1 * before.focal_length),
    ):
        shift = max(0.0, 2 * WAVELENGTH - x)  # [m] so that it stays in the Scene
        wave = wave_across(
            solver_class,
            _at(element, middle + shift, size[1] / 2),
            x + shift,
            (size[0] + shift, size[1]),
            rear + shift + 6 * WAVELENGTH,
        )
        bent[name] = defocus(*wave, half_width)
    print(", ".join(f"{name}: {value:.3f} wavelengths" for name, value in bent.items()))
    assert bent["snapped"] < 0.25
    assert min(bent["10% of f too far"], bent["10% of f too near"]) > 2 * bent["snapped"]
