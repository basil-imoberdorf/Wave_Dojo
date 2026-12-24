"""Probes without Qt (SPEC §6, *The Scope*, WP3.10): what is sampled along them, in which step, and
the curves and numbers that the Scope makes of it.

The Simulation runs on the test's main thread, on every solver (``solver_class``).
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from test_app_previews import ALWAYS, make_previews
from test_app_simulation import room_for_five, small_project

from wave_dojo.app import (
    CurveScale,
    FrameRequest,
    ProbeSamples,
    Simulation,
    add_node,
    curve_numbers,
    curve_points,
    enabled_probes,
    followed,
    probe_line,
    probe_lines,
    render_frame,
    value_at,
)
from wave_dojo.model import (
    SPECTRUM,
    BasicShape,
    ContinuousWave,
    DiffractionGrating,
    EdgeKind,
    Edges,
    GaussianBeam,
    Pose,
    Probe,
    Project,
    ReflectiveMaterial,
    Scene,
    SimulationSettings,
    Source,
)
from wave_dojo.solver import Quantity

CELL = 50e-9  # [m]
RED, GREEN, BLUE = 630e-9, 532e-9, 467e-9  # [m]
SPEED_OF_LIGHT = 299_792_458.0  # [m/s]
WIDTH, HEIGHT = 80 * CELL, 40 * CELL  # [m]
UPRIGHT, ALONG_X = 0.0, -math.pi / 2  # [rad] local +y points up, or to the right
REFLECTIVE = Edges.uniform(EdgeKind.REFLECTIVE)  # no Sponge Layer, so the grid ends at the Edge
PROBES = (  # in the Scene of small_project, 60 × 50 cells of 55 nm
    Probe(pose=Pose(40.2 * 55e-9, 25e-9 * 55), length=20 * 55e-9),
    Probe(pose=Pose(30 * 55e-9, 25 * 55e-9, 1.1), length=500 * 55e-9),  # far beyond every Edge
)


def scene_of(width=WIDTH, height=HEIGHT, edges=None):
    return Scene(
        width=width,
        height=height,
        cell_size=CELL,
        design_wavelength=10 * CELL,
        edges=edges or Edges.uniform(EdgeKind.ABSORBING),
    )


def line_of(x, y, angle, length, scene=None):
    """The line of a Probe given in cells and rad."""
    probe = Probe(pose=Pose(x * CELL, y * CELL, angle), length=length * CELL)
    return probe_line(0, probe, scene or scene_of())


# ============================================
# INSIDE THE SCENE ONLY
# ============================================


def test_a_probe_inside_the_scene_is_sampled_from_end_to_end():
    line = line_of(30, 20, UPRIGHT, 10)
    np.testing.assert_allclose((*line.start, *line.end), np.array([30, 15, 30, 25]) * CELL)
    assert (line.start_position, line.end_position) == pytest.approx((-5 * CELL, 5 * CELL), abs=0)
    assert line.sample_count == 21  # two per cell, and both ends
    positions = line.positions()
    assert len(positions) == 21 and positions[10] == pytest.approx(0.0, abs=1e-20)


@pytest.mark.parametrize("angle", [0.0, 0.3, math.pi / 2, 2.5, math.pi, -1.0, ALONG_X])
def test_a_probe_beyond_the_scene_is_sampled_up_to_the_edges(angle):
    """And its positions still count from its own middle, toward its local +y."""
    line = line_of(30, 10, angle, 1000)
    pose = Pose(30 * CELL, 10 * CELL, angle)
    for point, position in ((line.start, line.start_position), (line.end, line.end_position)):
        assert point == pytest.approx(pose.to_scene(0.0, position), abs=1e-3 * CELL)
        assert 0.0 <= point[0] <= WIDTH and 0.0 <= point[1] <= HEIGHT
        on_an_edge = (point[0], WIDTH - point[0], point[1], HEIGHT - point[1])
        assert min(on_an_edge) == pytest.approx(0.0, abs=1e-3 * CELL)
    assert line.start_position < 0.0 < line.end_position


@pytest.mark.parametrize("angle", [UPRIGHT, math.pi, -math.pi])
def test_a_probe_on_an_edge_is_sampled(angle):
    for x in (0, 80):
        assert line_of(x, 20, angle, 10).sample_count >= 21


@pytest.mark.parametrize(("x", "y"), [(-1, 20), (81, 20), (30, -5.0), (30, 47), (1e6, 1e6)])
def test_a_probe_outside_the_scene_has_no_line(x, y):
    assert line_of(x, y, UPRIGHT, 10) is None


@pytest.mark.parametrize("width", [80.4, 80.5, 80.6, 79.7])
def test_no_sample_lies_outside_the_grid_whatever_the_size_of_the_scene(solver_class, width):
    """A Scene is rounded to whole cells, so it may reach beyond its grid, and at a reflective Edge
    there is nothing beyond. ``sample_line`` refuses such a point."""
    scene = scene_of(width * CELL, 40.45 * CELL, REFLECTIVE)
    project = replace(small_project(20), scene=scene)
    simulation = Simulation(solver_factory=solver_class, memory_limit=lambda held: 10**9)  # [byte]
    try:
        simulation.precompute(project)
        for angle in (0.0, 0.7, ALONG_X, 3.0):
            line = line_of(40, 20, angle, 1000, scene)
            values = simulation.waves.sample_line(line.start, line.end, line.sample_count)
            assert len(values) == line.sample_count
    finally:
        simulation.close()


def test_a_probe_that_is_switched_off_keeps_its_place():
    probes = [Probe(pose=Pose(x * CELL, 20 * CELL), length=CELL) for x in (10, 20, 30)]
    probes[1] = replace(probes[1], enabled=False)
    lines = probe_lines(enabled_probes(dict(enumerate(probes))), scene_of())
    assert [line.index for line in lines] == [0, 2]


# ============================================
# IN THE STEP OF THE IMAGES
# ============================================


@pytest.fixture(scope="module")
def small_simulation(solver_class):
    simulation = Simulation(solver_factory=solver_class, memory_limit=room_for_five)
    yield simulation
    simulation.close()


def lines_in(project):
    return probe_lines(dict(enumerate(PROBES)), project.scene)


def assert_same_samples(frame, solver):
    """The curves of a Frame are what ``sample_line`` gives in the solver's state."""
    assert [sample.line for sample in frame.samples] == list(frame.request.probes)
    for sample in frame.samples:
        line = sample.line
        assert set(sample.values) == {view.quantity for view in frame.request.views}
        for quantity, values in sample.values.items():
            expected = solver.sample_line(line.start, line.end, line.sample_count, quantity)
            np.testing.assert_array_equal(values, expected)
            assert len(values) == len(line.positions())


@pytest.mark.parametrize("step_number", [600, 305, 17])
def test_a_frame_brings_the_waves_along_each_probe_in_the_step_of_its_images(
    small_simulation, step_number
):
    project = small_project()
    small_simulation.precompute(project)
    views = make_previews(project, step_number)[0].views.at_the_moment
    frame = render_frame(small_simulation, FrameRequest(step_number, views, lines_in(project)))
    assert small_simulation.waves.step_number == step_number and len(frame.samples) == 2
    assert_same_samples(frame, small_simulation.waves)
    assert step_number < 100 or np.abs(frame.samples[1].values[Quantity.FIELD]).max() > 0.01


def test_only_what_the_views_show_is_sampled(small_simulation):
    project = small_project()
    small_simulation.precompute(project)
    field = make_previews(project, 300)[0].views.on_the_way
    frame = render_frame(small_simulation, FrameRequest(300, field, lines_in(project)))
    assert all(set(sample.values) == {Quantity.FIELD} for sample in frame.samples)


def test_previews_bring_the_same_curves_and_change_no_bit(small_simulation, solver_class):
    """With Previews on the way and at the moment, while a Probe is moved all the time."""
    project = small_project()
    plain = Simulation(solver_factory=solver_class, memory_limit=room_for_five)
    try:
        plain.precompute(project)
        previews, frames = make_previews(project, 305, on_the_way_from=ALWAYS)
        shift = 0.0  # [m]

        def drag(_done, _total):
            nonlocal shift
            shift += 1e-9
            moved = replace(PROBES[0], pose=replace(PROBES[0].pose, x=shift))
            lines = probe_lines({0: moved, 1: PROBES[1]}, project.scene)
            previews.views = replace(previews.views, probes=lines)

        small_simulation.precompute(project, None, drag, previews)
        at_the_moment = [frame for frame in frames if frame.request.step_number == 305]
        assert len(at_the_moment) > 1  # again at every Checkpoint after it, as after a zoom
        assert len({frame.request.probes for frame in at_the_moment}) == len(at_the_moment)
        for frame in frames:
            plain.seek(frame.request.step_number)
            assert_same_samples(frame, plain.waves)
        for step_number in (600, 510, 306):
            small_simulation.seek(step_number)
            plain.seek(step_number)
            state = small_simulation.waves.solvers[0].get_state()
            assert state.is_identical_to(plain.waves.solvers[0].get_state())
    finally:
        plain.close()


def test_a_probe_is_no_reason_to_draw_the_moment_again_unless_it_changed(small_simulation):
    project = small_project()
    previews, frames = make_previews(project, 40)
    previews.views = replace(previews.views, probes=lines_in(project))
    small_simulation.precompute(project, previews=previews)
    assert [frame.request.step_number for frame in frames] == [40]


# ============================================
# THE NUMBERS
# ============================================


def gaussian(middle, waist, length=200, start=-100):
    """An Intensity profile at two samples per cell, everything in cells."""
    positions = np.linspace(start, start + length, 2 * length + 1) * CELL  # [m]
    return positions, np.exp(-2 * ((positions / CELL - middle) / waist) ** 2)


@pytest.mark.parametrize("middle", [0.0, 0.26, -37.13, 41.9])
@pytest.mark.parametrize("waist", [6.0, 11.7, 40.0])
def test_the_numbers_of_a_gaussian_profile_are_right_within_one_percent(middle, waist):
    """I = 3 exp(−2 (y − y₀)² / w²) has the width w √(2 ln 2) at half its peak."""
    positions, values = gaussian(middle, waist)
    numbers = curve_numbers(positions, 3.0 * values)
    width = waist * math.sqrt(2 * math.log(2)) * CELL  # [m]
    assert numbers.peak == pytest.approx(3.0, rel=0.01)
    assert numbers.peak_position == pytest.approx(middle * CELL, abs=0.01 * width + 0.25 * CELL)
    assert numbers.width == pytest.approx(width, rel=0.01, abs=0)


@pytest.mark.parametrize("middle", [-98.0, 98.0, -100.0, 100.0])
def test_without_a_fall_to_half_the_peak_on_both_sides_there_is_no_width(middle):
    numbers = curve_numbers(*gaussian(middle, 12.0))
    assert numbers.width is None and numbers.peak == pytest.approx(1.0, rel=0.02)


def test_a_uniform_curve_has_a_peak_but_no_width_and_darkness_has_nothing():
    positions = np.arange(5.0)
    assert curve_numbers(positions, np.full(5, 2.0)).width is None
    assert curve_numbers(positions, np.zeros(5)) is None


def test_the_width_is_that_of_the_highest_of_several_peaks():
    positions, main = gaussian(20, 8.0)
    _, side = gaussian(-30, 30.0)
    numbers = curve_numbers(positions, main + 0.8 * side)
    alone = curve_numbers(positions, main)
    assert numbers.peak_position == alone.peak_position
    assert numbers.width == pytest.approx(alone.width, rel=0.01, abs=0)


def test_the_value_under_the_cursor():
    positions, values = np.array([-1.0, 0.0, 1.0]), np.array([0.0, 4.0, 2.0])
    assert value_at(positions, values, 0.5) == 3.0 and value_at(positions, values, 1.0) == 2.0
    assert value_at(positions, values, 1.01) is None and value_at(positions, values, -2) is None


# ============================================
# EXTREMES PER PIXEL
# ============================================


@pytest.mark.parametrize("samples_per_pixel", [2.53, 7.31, 9.97, 40.3])
def test_a_wave_far_finer_than_the_pixels_keeps_its_height(samples_per_pixel):
    """400 wavelengths of 20 samples. Every tenth sample alone could be zero everywhere."""
    positions = np.arange(8001) * CELL / 2  # [m]
    values = np.sin(2 * np.pi * np.arange(8001) / 20).astype(np.float32)
    column = samples_per_pixel * CELL / 2  # [m]
    x, y = curve_points(positions, values, column)
    assert len(x) == len(y) <= 2 * (8001 / samples_per_pixel + 1)
    assert np.all(np.diff(x) >= 0)
    for index in range(0, len(x), 2):  # each column has the extremes of its samples
        low = np.searchsorted(positions, positions[0] + (index // 2) * column)
        high = np.searchsorted(positions, positions[0] + (index // 2 + 1) * column)
        inside = values[low:high]
        assert sorted(y[index : index + 2]) == [inside.min(), inside.max()]
    if samples_per_pixel > 20:  # more than a wavelength in every column but the last
        assert np.all(np.abs(y[:-2]) > 0.99)


def test_the_highest_sample_is_always_drawn():
    generator = np.random.default_rng(1)
    for count in (1000, 1001, 4567):
        values = generator.random(count)
        _, y = curve_points(np.linspace(-1, 1, count), values, 2 / 321)
        assert (y.min(), y.max()) == (values.min(), values.max())


def test_a_curve_with_room_for_its_samples_is_drawn_as_it_is():
    positions, values = gaussian(0, 9.0)
    x, y = curve_points(positions, values, CELL)
    assert x is positions and y is values


# ============================================
# THE SCALE
# ============================================


def test_the_scale_grows_to_a_round_number_and_never_shrinks_by_itself():
    scale = CurveScale()
    assert scale.end == 1.0
    ends = []
    for largest in (0.0, 1e-9, 0.004, 0.0041, 0.3, 0.31, 0.2, 1.0, -1.01, 97.0, 0.0):
        scale.include(np.array([0.0, largest], dtype=np.float32))
        ends.append(scale.end)
    assert ends == [1.0, 0.001, 0.004, 0.005, 0.3, 0.4, 0.4, 1.0, 1.2, 100.0, 100.0]
    scale.reset()
    scale.include(np.array([0.05]))
    assert scale.end == 0.05


# ============================================
# AFTER AN EDIT, UNTIL THE NEXT FRAME
# ============================================


def curves(*places):
    """Curves of Probes at x [cells], or None for one that is Switched off."""
    probes = {
        index: Probe(pose=Pose(x * CELL, 20 * CELL), length=9 * CELL)
        for index, x in enumerate(places)
        if x is not None
    }
    return tuple(
        ProbeSamples(line, {Quantity.FIELD: np.full(line.sample_count, line.start[0] / CELL)})
        for line in probe_lines(probes, scene_of())
    )


@pytest.mark.parametrize(
    ("after", "expected"),
    [
        ((10, 20, 30), [(0, 10), (1, 20), (2, 30)]),
        ((20, 30), [(0, 20), (1, 30)]),  # the first was deleted
        ((10, 30, 20), [(0, 10), (1, 30), (2, 20)]),  # moved up in the tree
        ((10, 25, 30), [(0, 10), (1, 20), (2, 30)]),  # moved in the Scene
        ((10, None, 30), [(0, 10), (2, 30)]),
        ((10, 20, 30, 40), [(0, 10), (1, 20), (2, 30)]),
        ((), []),
    ],
)
def test_a_curve_stays_with_its_probe(after, expected):
    kept = followed(curves(10, 20, 30), [sample.line for sample in curves(*after)])
    found = [(sample.line.index, sample.values[Quantity.FIELD][0]) for sample in kept]
    assert found == [(index, pytest.approx(x)) for index, x in expected]


def test_twins_keep_their_places():
    kept = followed(curves(10, 10), [sample.line for sample in curves(10, 10)])
    assert [sample.line.index for sample in kept] == [0, 1]


def test_a_probe_changes_nothing_that_a_precompute_depends_on():
    from wave_dojo.app import simulation_inputs

    project = small_project()
    assert simulation_inputs(add_node(project, PROBES[0]).project) == simulation_inputs(project)


# ============================================
# BY WAVELENGTH
# ============================================


def test_only_the_split_probe_names_wavelengths_and_only_if_there_are_several():
    source = small_project().scene.sources[0]
    probes = {0: PROBES[0], 1: PROBES[1]}
    scene = small_project().scene
    white = replace(scene, sources=(replace(source, wavelength=SPECTRUM),))
    assert [line.wavelengths for line in probe_lines(probes, white, 1)] == [(), (RED, GREEN, BLUE)]
    for lines in (probe_lines(probes, white), probe_lines(probes, scene, 1)):
        assert [line.wavelengths for line in lines] == [(), ()]


def test_behind_a_grating_the_peaks_of_the_scope_lie_where_its_equation_says(solver_class):
    """WP4.7's acceptance: with white light, the peak of each wavelength on a Probe 40 µm behind the
    grating from the Builder is within 0.5° of sin θ = m λ/d. The curves are those of the Scope, and
    add up to the one of all waves together.

    The beam is collimated: the brightest point of a focused one lies aside of the direction, by
    coma (WP4.1). The Probe only reaches order +1, because the Scope gives the highest peak."""
    behind, x, y = 40e-6, 7e-6, 12e-6  # [m] the Probe behind the grating, and where that is
    probe = Probe(pose=Pose(x + behind, y + 1.05 * behind), length=1.3 * behind)
    grating = BasicShape(
        pose=Pose(x, y),
        geometry=DiffractionGrating(
            spacing=0.8e-6, slit_width=0.4e-6, slit_count=24, thickness=0.55e-6
        ),
        material=ReflectiveMaterial(),
    )
    beam = Source(
        pose=Pose(x - 5e-6, y),
        amplitude=1.0,
        shape=GaussianBeam(waist=5e-6, one_sided=True),
        time_signal=ContinuousWave.with_default_ramp(550e-9),
        wavelength=SPECTRUM,
    )
    scene = Scene(
        width=x + behind + 2e-6,
        height=y + 1.75 * behind,
        cell_size=BLUE / 12,
        design_wavelength=550e-9,
        optical_elements=(grating,),
        sources=(beam,),
        probes=(probe,),
    )
    # light of order +1 needs 65 µm to the Probe for red, and then the waves settle
    duration = 120e-6 / SPEED_OF_LIGHT  # [s]
    project = Project(scene=scene, simulation=SimulationSettings(duration=duration))
    simulation = Simulation(solver_factory=solver_class, memory_limit=lambda held: 2 * 10**9)
    try:
        last_step = simulation.precompute(project).last_step
        views = make_previews(project, last_step)[0].views.at_the_moment
        lines = probe_lines({0: probe}, scene, split=0)
        (samples,) = render_frame(simulation, FrameRequest(last_step, views, lines)).samples
    finally:
        simulation.close()
    apart = samples.by_wavelength[Quantity.INTENSITY]
    np.testing.assert_allclose(sum(apart), samples.values[Quantity.INTENSITY], rtol=1e-5)
    assert samples.line.wavelengths == (RED, GREEN, BLUE)
    for wavelength, values in zip(samples.line.wavelengths, apart, strict=True):
        numbers = curve_numbers(samples.line.positions(), values)
        height = probe.pose.y + numbers.peak_position - y  # [m] above the grating's axis
        measured = math.degrees(math.atan2(height, behind))  # [°]
        expected = math.degrees(math.asin(wavelength / 0.8e-6))  # [°]
        print(f"{wavelength * 1e9:.0f} nm: peak at {measured:.2f}° ({expected:.2f}°)")
        assert measured == pytest.approx(expected, abs=0.5)
