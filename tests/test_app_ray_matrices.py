"""All Lenses on an Optical Axis taken together (WP3.12): against the values of a single Lens, exact
rays close to the axis, the showcases of WP3.7, and Lenses calculated by hand.
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wave_dojo.app import (
    BuilderItem,
    LensSystem,
    MarkKind,
    NodeGroup,
    NodePath,
    add_node,
    builder_node,
    derived_values,
    focal_marks,
    focal_points,
    lens_system,
    new_project,
    selected_focal_marks,
)
from wave_dojo.app.defaults import LENS_PRESETS
from wave_dojo.app.edits import reversed_element
from wave_dojo.app.expected_focus import rays_through_lens
from wave_dojo.app.ray_matrices import other_elements
from wave_dojo.model import (
    AxisEntry,
    CustomIndexMaterial,
    Lens,
    LineSource,
    OpticalAxis,
    Pose,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "studies"))
import showcases  # noqa: E402

WAVELENGTH = showcases.WAVELENGTH  # [m]
GLASS = CustomIndexMaterial(refractive_index=1.5)
AXIS_PATH = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
SCENE = new_project(1800).scene


def biconvex(focal_length: float, aperture: float = 20e-6) -> Lens:
    """A symmetrical Lens of n = 1.5, for which f ≈ R [m]. Its rim is 0.5 µm thick."""
    half = aperture / 2  # [m]
    sag = focal_length - math.sqrt(focal_length**2 - half**2)  # [m]
    return Lens(
        radius_1=focal_length,
        radius_2=-focal_length,
        centre_thickness=2 * sag + 0.5e-6,
        clear_aperture=aperture,
        material=GLASS,
    )


def on_axis(*pairs, pose=None) -> OpticalAxis:
    """(Gap [m], element) for each."""
    return OpticalAxis(
        pose=pose or Pose(0.0, 0.0),
        entries=tuple(AxisEntry(gap=gap, element=element) for gap, element in pairs),
    )


def telescope(gap: float) -> OpticalAxis:
    """That of WP3.7 with another Gap [m] in front of the eyepiece."""
    axis = showcases.optical_axis(showcases.TELESCOPE, 15e-6, 30e-6)
    entries = list(axis.entries)
    entries[3] = replace(entries[3], gap=gap)
    return replace(axis, entries=tuple(entries))


def exact_focus(lenses, from_front: bool) -> tuple[float, float]:
    """(focal length, distance behind the last surface) [m] that a ray finds which arrives parallel
    to the axis, 1 nm beside it, by Snell's law at every surface."""
    surfaces = showcases.surfaces_of(lenses, 5e-6, showcases.REAL_OPTICS)
    if not from_front:
        surfaces = showcases.reversed_surfaces(surfaces)
    light = showcases.source("Ray", surfaces[0].x - 1e-6, 0.0, 0.0, LineSource(length=2e-9))
    rays = showcases.rays_from(light, 0.0, surfaces)
    height, slope = rays.y[-1], math.tan(rays.angle[-1])  # [m], [rad]
    return -1e-9 / slope, rays.x[-1] - height / slope - surfaces[-1].x


# ============================================
# THE MATRICES
# ============================================


@pytest.mark.parametrize("item", LENS_PRESETS)
def test_one_lens_has_the_values_of_its_own_panel(item):
    lens = replace(builder_node(item, SCENE, 0.0, 0.0), pose=None)
    system = lens_system(on_axis((7e-6, lens)), SCENE.design_wavelength)
    behind, before = focal_points(lens, SCENE.design_wavelength)
    assert not system.is_afocal
    assert system.focal_length == pytest.approx(behind.focal_length, rel=1e-12, abs=0)
    assert system.distance_behind == pytest.approx(behind.distance, rel=1e-12, abs=0)
    assert system.distance_before == pytest.approx(before.distance, rel=1e-12, abs=0)


def test_one_lens_agrees_with_exact_rays_close_to_the_axis():
    lens = replace(builder_node(BuilderItem.MENISCUS_LENS, SCENE, 0.0, 0.0), pose=None)
    index = lens.material.refractive_index_at(SCENE.design_wavelength)  # [-]
    rays = rays_through_lens(
        lens.radius_1, lens.radius_2, lens.centre_thickness, 1e-9, index, SCENE.design_wavelength
    )
    found = lens_system(on_axis((0.0, lens)), SCENE.design_wavelength).distance_behind  # [m]
    x, y = rays.x[rays.y != 0], rays.y[rays.y != 0]  # [m]
    exact = x - y * (rays.direction_x / np.where(rays.y != 0, rays.direction_y, 1))[rays.y != 0]
    assert np.allclose(exact, found, rtol=1e-5, atol=0)


@pytest.mark.parametrize("name", ["TRIPLET", "SINGLE_LENS", "OBJECTIVE", "EYEPIECE"])
@pytest.mark.parametrize("from_front", [True, False])
def test_the_showcases_agree_with_exact_rays_close_to_the_axis(name, from_front):
    lenses = getattr(showcases, name)
    system = lens_system(showcases.optical_axis(lenses, 5e-6, 0.0), WAVELENGTH)
    focal_length, distance = exact_focus(lenses, from_front)  # [m]
    found = system.distance_behind if from_front else system.distance_before  # [m]
    assert system.focal_length == pytest.approx(focal_length, rel=1e-6, abs=0)
    assert found == pytest.approx(distance, rel=1e-6, abs=0)
    assert system.a * system.d - system.b * system.c == pytest.approx(1.0, abs=1e-12)


def test_the_cooke_triplet():
    system = lens_system(showcases.optical_axis(showcases.TRIPLET, 40e-6, 48e-6), WAVELENGTH)
    assert not system.is_afocal
    assert system.focal_length == pytest.approx(100.0e-6, abs=0.05e-6)
    assert system.distance_behind == pytest.approx(84.8e-6, abs=0.05e-6)
    assert system.rear_vertex - system.front_vertex == pytest.approx(
        showcases.length_of(showcases.TRIPLET), rel=1e-12
    )


def test_two_lenses_of_33_micrometres():
    """Thin ones: 33 · (33 − 20) / (2 · 33 − 20) = 9.3 µm behind the second."""
    lens = biconvex(33e-6, aperture=4e-6)
    system = lens_system(on_axis((5e-6, lens), (20e-6, lens)), WAVELENGTH)
    assert system.distance_behind == pytest.approx(9e-6, abs=0.5e-6)
    assert system.distance_before == pytest.approx(system.distance_behind, rel=1e-12)


def test_what_is_off_is_empty_space_and_everything_else_is_named():
    lens, blocker = biconvex(33e-6), builder_node(BuilderItem.RECTANGLE, SCENE, 0.0, 0.0)
    blocker = replace(blocker, pose=None)
    width = blocker.geometry.width  # [m]
    axis = on_axis((5e-6, lens), (8e-6, blocker), (9e-6, lens))
    assert other_elements(axis) == (1,)
    assert lens_system(axis, WAVELENGTH) is None
    without = on_axis((5e-6, lens), (8e-6, replace(blocker, enabled=False)), (9e-6, lens))
    expected = lens_system(on_axis((5e-6, lens), (17e-6 + width, lens)), WAVELENGTH)
    assert other_elements(without) == ()
    found = lens_system(without, WAVELENGTH)
    assert found.distance_behind == pytest.approx(expected.distance_behind, rel=1e-12)
    assert found.rear_vertex == pytest.approx(expected.rear_vertex, rel=1e-12)
    assert lens_system(replace(without, enabled=False), WAVELENGTH) is None
    assert lens_system(on_axis(), WAVELENGTH) is None


def test_a_run_of_lenses_is_a_system_of_its_own():
    """What WP3.13 needs: the Lenses in front of a Gap and those behind it. Together they are
    afocal where the focal points of both runs meet."""
    axis = telescope(330.04e-6)
    objective = lens_system(axis, WAVELENGTH, end=3)
    eyepiece = lens_system(axis, WAVELENGTH, first=3)
    assert objective.focal_length == pytest.approx(279.48e-6, abs=0.01e-6)
    assert eyepiece.focal_length == pytest.approx(65.1e-6, abs=0.01e-6)
    exact_gap = objective.distance_behind + eyepiece.distance_before  # [m]
    assert exact_gap == pytest.approx(329.72e-6, abs=0.01e-6)
    assert eyepiece.front_vertex - objective.rear_vertex == pytest.approx(330.04e-6, rel=1e-12)
    assert lens_system(axis, WAVELENGTH, 3, 3) is None


def test_turning_everything_around_exchanges_the_two_sides():
    axis = showcases.optical_axis(showcases.TRIPLET, 5e-6, 0.0)
    gaps = [entry.gap for entry in axis.entries]  # [m]
    lenses = [reversed_element(entry.element) for entry in axis.entries[::-1]]
    turned = on_axis(*zip((5e-6, gaps[2], gaps[1]), lenses, strict=True))
    one, other = lens_system(axis, WAVELENGTH), lens_system(turned, WAVELENGTH)
    assert other.distance_behind == pytest.approx(one.distance_before, rel=1e-12)
    assert other.distance_before == pytest.approx(one.distance_behind, rel=1e-12)
    assert other.focal_length == pytest.approx(one.focal_length, rel=1e-12)


# ============================================
# AFOCAL OR NOT
# ============================================


def test_the_telescope_is_afocal_and_magnifies():
    system = lens_system(telescope(330.04e-6), WAVELENGTH)
    assert system.is_afocal
    assert system.magnification == pytest.approx(-4.3, abs=0.01)
    assert lens_system(telescope(329.72e-6), WAVELENGTH).is_afocal
    # a tilted ray through the first Lens leaves at that many times the angle
    surfaces = showcases.surfaces_of(showcases.TELESCOPE, 5e-6, showcases.REAL_OPTICS)
    light = showcases.source("Ray", 4e-6, 0.0, 1e-5, LineSource(length=1e-9))
    rays = showcases.rays_from(light, 0.0, surfaces)
    assert np.median(rays.angle) / 1e-5 == pytest.approx(system.magnification, rel=0.01)


@pytest.mark.parametrize(("gap", "afocal"), [(323, False), (325, True), (335, True), (337, False)])
def test_a_telescope_out_of_focus_is_not_afocal(gap, afocal):
    """The other condition alone would accept Gaps from 221 to 364 µm."""
    assert lens_system(telescope(gap * 1e-6), WAVELENGTH).is_afocal is afocal


@pytest.mark.parametrize("gap", [300e-6, 325e-6, 329e-6, 331e-6, 335e-6, 370e-6])
def test_afocal_doesn_t_depend_on_the_side_of_the_light(gap):
    system = lens_system(telescope(gap), WAVELENGTH)
    entries = telescope(gap).entries
    gaps = [15e-6, *(entry.gap for entry in entries[:0:-1])]  # [m]
    lenses = [reversed_element(entry.element) for entry in entries[::-1]]
    turned = lens_system(on_axis(*zip(gaps, lenses, strict=True)), WAVELENGTH)
    assert turned.is_afocal is system.is_afocal
    assert turned.magnification == pytest.approx(system.a, rel=1e-9)


def test_a_wide_beam_shows_a_focus_that_a_narrow_one_hides():
    """Two Lenses of f = 200 µm, 4 µm further apart than for a parallel beam. A beam of 20 µm
    can't tell. One of 120 µm has a focus 7 mm away, and 2 a²/λ is 13 mm."""
    narrow, wide = (
        lens_system(
            on_axis((5e-6, biconvex(200e-6, width)), (400e-6, biconvex(200e-6, width))), WAVELENGTH
        )
        for width in (20e-6, 120e-6)
    )
    assert abs(narrow.a * narrow.d - 1) < 0.1 and abs(wide.a * wide.d - 1) < 0.1
    assert narrow.is_afocal and not wide.is_afocal


def test_a_focus_on_the_last_vertex_is_not_afocal():
    """The second Lens stands in the focus of the first: there the beam has no width."""
    lens = biconvex(33e-6)
    distance = lens_system(on_axis((0.0, lens)), WAVELENGTH).distance_behind  # [m]
    system = lens_system(on_axis((0.0, lens), (distance, lens)), WAVELENGTH)
    assert abs(system.a) < 0.1
    assert not system.is_afocal


def test_a_weak_single_lens_keeps_its_values():
    system = lens_system(on_axis((0.0, biconvex(5e-3))), WAVELENGTH)
    assert system.focal_length > 2 * (10e-6) ** 2 / WAVELENGTH  # diffraction hides this one too
    assert not system.is_afocal


@pytest.mark.parametrize("size", [1e6, 1e150, 1e300])  # [m], and [-] for the index
def test_absurd_sizes_never_raise(size):
    usual = biconvex(33e-6)
    for odd in (
        replace(usual, centre_thickness=size),
        replace(usual, material=CustomIndexMaterial(refractive_index=size)),
        replace(usual, radius_1=min(size, 1e150), radius_2=math.inf),
    ):
        for axis in (on_axis((size, odd), (1e-6, usual)), on_axis((0.0, usual), (size, odd))):
            project = add_node(new_project(1800), axis).project
            for mark in focal_marks(axis, AXIS_PATH, WAVELENGTH):
                assert math.isfinite(mark.x) and math.isfinite(mark.y)
            assert derived_values(project, AXIS_PATH, "").values


# ============================================
# THE MARKS AND THE PANEL
# ============================================


def test_the_marks_of_an_axis_lie_on_it():
    axis = showcases.optical_axis(showcases.TRIPLET, 10e-6, 0.0)
    tilted = replace(axis, pose=Pose(50e-6, 20e-6, math.radians(90)))
    marks = [mark for mark in focal_marks(tilted, AXIS_PATH, WAVELENGTH) if mark.group is None]
    assert [mark.kind for mark in marks] == [MarkKind.FOCAL_POINT] * 2
    assert all(mark.path == AXIS_PATH and mark.angle == tilted.pose.angle for mark in marks)
    system: LensSystem = lens_system(axis, WAVELENGTH)
    ahead = 20e-6 + system.rear_vertex + system.distance_behind  # [m] the axis points upwards
    back = 20e-6 + 10e-6 - system.distance_before  # [m]
    assert (marks[0].x, marks[0].y) == pytest.approx((50e-6, ahead), abs=1e-15)
    assert (marks[1].x, marks[1].y) == pytest.approx((50e-6, back), abs=1e-15)
    afocal = focal_marks(telescope(330.04e-6), AXIS_PATH, WAVELENGTH)
    assert afocal and all(mark.group is not None for mark in afocal)  # only those of its parts


def panel_of(axis):
    project = add_node(new_project(1800), axis).project
    calculated = derived_values(project, AXIS_PATH, "")
    return {value.label: value.text for value in calculated.values}, calculated.notes


def test_the_panel_of_an_axis():
    values, notes = panel_of(showcases.optical_axis(showcases.TRIPLET, 10e-6, 30e-6))
    assert values == {
        "Focal length": "100 µm",
        "Focal point, light from the front": "84.83 µm behind the last vertex",
        "Focal point, light from the rear": "74.69 µm before the first vertex",
    }
    assert len(notes) == 1
    values, notes = panel_of(telescope(330.04e-6))
    assert values["Focal length"] == "afocal"
    assert values["Magnification"] == "\N{MINUS SIGN}4.298 ×"
    assert len(notes) == 1


def test_the_panel_says_why_an_axis_has_no_focal_length():
    lens = biconvex(33e-6)
    blocker = replace(builder_node(BuilderItem.RECTANGLE, SCENE, 0.0, 0.0), pose=None, name="Slit")
    for axis, reason in (
        (on_axis((1e-6, lens), (1e-6, blocker)), "none, because Slit is not a Lens"),
        (replace(on_axis((1e-6, lens)), enabled=False), "none, the Optical Axis is switched off"),
        (on_axis((1e-6, replace(lens, enabled=False))), "none, no Lens on it is switched on"),
        (
            on_axis((1e-6, replace(lens, radius_1=math.inf, radius_2=math.inf))),
            "none, it doesn't focus",
        ),
    ):
        assert panel_of(axis) == ({"Focal length": reason}, ())
    assert panel_of(on_axis()) == ({}, ())


def test_marks_on_an_axis_show_only_for_what_is_selected():
    axis = on_axis((5e-6, biconvex(33e-6)), (20e-6, biconvex(33e-6)), pose=Pose(10e-6, 16e-6))
    scene = add_node(new_project(1800), axis).project.scene
    second = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0, 1)
    assert selected_focal_marks(scene, None) == ()
    assert {mark.path for mark in selected_focal_marks(scene, AXIS_PATH)} == {AXIS_PATH}
    marks = selected_focal_marks(scene, second)
    assert {mark.path for mark in marks} == {second}
    assert len(marks) == 4  # a crosshair and a dot on both sides
    assert selected_focal_marks(scene, NodePath(NodeGroup.SCENE)) == ()
