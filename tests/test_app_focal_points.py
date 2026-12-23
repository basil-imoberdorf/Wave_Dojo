"""Focal points, their marks, and what the Properties panel says about them (WP2.11)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from wave_dojo.app import (
    BuilderItem,
    MarkKind,
    NodeGroup,
    NodePath,
    add_node,
    builder_node,
    derived_values,
    focal_marks,
    focal_points,
    new_project,
    scene_focal_marks,
    selected_focal_marks,
)
from wave_dojo.app.defaults import LENS_PRESETS
from wave_dojo.app.edits import reversed_element
from wave_dojo.model import (
    AxisEntry,
    CurvedMirror,
    CustomIndexMaterial,
    Lens,
    OpticalAxis,
    Pose,
)

MICROMETRE = 1e-6  # [m]
WAVELENGTH = 550e-9  # [m]
GLASS = CustomIndexMaterial(refractive_index=1.5)
PATH = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
SCENE = new_project(1800).scene


def lens(radius_1, radius_2, thickness=5e-6, aperture=20e-6, pose=None) -> Lens:
    """Lengths in m."""
    return Lens(
        pose=pose,
        radius_1=radius_1,
        radius_2=radius_2,
        centre_thickness=thickness,
        clear_aperture=aperture,
        material=GLASS,
    )


def traced_focus(element: Lens, index: float, from_front: bool) -> tuple[float, float]:
    """(focal length, distance from the last vertex) [m] by ray transfer matrices: a ray at
    height 1 m, parallel to the axis, refracted at one surface after the other. Angles in rad."""
    surfaces = [element.radius_1, element.radius_2]
    if not from_front:
        surfaces = [-radius for radius in reversed(surfaces)]
    front, rear = (
        np.array([[1.0, 0.0], [-(after - before) / (radius * after), before / after]])
        for radius, before, after in ((surfaces[0], 1.0, index), (surfaces[1], index, 1.0))
    )
    glass = np.array([[1.0, element.centre_thickness], [0.0, 1.0]])
    height, angle = rear @ glass @ front @ np.array([1.0, 0.0])
    return -1.0 / angle, -height / angle


# ============================================
# THE TEXTBOOK VALUES
# ============================================


@pytest.mark.parametrize("item", LENS_PRESETS)
def test_the_presets_focus_where_matrix_optics_says(item):
    element = builder_node(item, SCENE, 0.0, 0.0)
    index = element.material.refractive_index_at(SCENE.design_wavelength)  # [-]
    points = focal_points(element, SCENE.design_wavelength)
    assert [point.from_front for point in points] == [True, False]
    diverging = item in (BuilderItem.BICONCAVE_LENS, BuilderItem.PLANO_CONCAVE_LENS)
    for point in points:
        focal_length, distance = traced_focus(element, index, point.from_front)  # [m]
        assert point.focal_length == pytest.approx(focal_length, rel=1e-9, abs=0)
        assert point.distance == pytest.approx(distance, rel=1e-9, abs=0)
        assert point.is_virtual is diverging
        assert (point.expected_distance is None) is diverging
        side = 1 if point.from_front else -1
        assert point.local_x == pytest.approx(
            side * (element.centre_thickness / 2 + distance), rel=1e-9, abs=0
        )
        if not diverging:
            if item is BuilderItem.ASPHERIC_LENS and point.from_front:
                # no aberration, and only diffraction pulls the brightest point closer
                assert 0.98 * distance < point.expected_distance < distance
            elif item is BuilderItem.ASPHERIC_LENS:
                # the wrong way round, the rays from further out cross the axis further away
                assert distance < point.expected_distance < 1.5 * distance
            else:
                assert 0.7 * distance < point.expected_distance < distance


def test_a_lens_calculated_by_hand():
    """R₁ = 30, R₂ = −60, t = 6 µm, n = 1.5: 1/f = 0.5 (1/30 + 1/60 − 0.5 · 6 / (1.5 · 1800)) =
    0.5 (0.05 − 1/900) = 11/450, so f = 40.909 µm. Behind it f (1 − 0.5 · 6 / 45) = 38.182 µm,
    before it f (1 − 0.5 · 6 / 90) = 39.545 µm."""
    behind, before = focal_points(lens(30e-6, -60e-6, 6e-6), WAVELENGTH)
    assert behind.focal_length == pytest.approx(450e-6 / 11, rel=1e-12, abs=0)
    assert behind.distance == pytest.approx(420e-6 / 11, rel=1e-12, abs=0)
    assert before.distance == pytest.approx(435e-6 / 11, rel=1e-12, abs=0)


def test_an_asymmetric_lens_is_expected_to_focus_better_with_its_curved_side_first():
    element = builder_node(BuilderItem.PLANO_CONVEX_LENS, SCENE, 0.0, 0.0)
    curved_first, flat_first = focal_points(element, SCENE.design_wavelength)
    shifts = [
        (point.distance - point.expected_distance) / point.focal_length
        for point in (curved_first, flat_first)
    ]  # [-]
    assert shifts[1] > 2 * shifts[0] > 0


def test_a_mirror_focuses_half_its_radius_before_its_front():
    concave = CurvedMirror(radius=-60e-6, clear_aperture=20e-6, thickness=2e-6)
    (point,) = focal_points(concave, WAVELENGTH)
    assert (point.distance, point.local_x) == pytest.approx((30e-6, -31e-6), rel=1e-12, abs=0)
    assert 0.9 * 30e-6 < point.expected_distance < 30e-6
    (point,) = focal_points(replace(concave, radius=60e-6), WAVELENGTH)
    assert point.is_virtual and point.expected_distance is None
    assert (point.distance, point.local_x) == pytest.approx((-30e-6, 29e-6), rel=1e-12, abs=0)


def test_conic_constants_move_the_expected_focus_and_not_the_focal_point():
    """And each belongs to its surface: Reverse exchanges what light from both sides finds."""
    circles = lens(40e-6, -60e-6, 9e-6, 30e-6)
    conics = replace(circles, conic_1=-1.7, conic_2=3.0)
    before, after = focal_points(circles, WAVELENGTH), focal_points(conics, WAVELENGTH)
    for old, new in zip(before, after, strict=True):
        assert (new.focal_length, new.distance) == (old.focal_length, old.distance)
        assert abs(new.expected_distance - old.expected_distance) > 0.01 * old.focal_length
    turned = focal_points(reversed_element(conics), WAVELENGTH)
    for one, other in zip(after, turned[::-1], strict=True):
        assert one.distance == other.distance
        assert one.expected_distance == other.expected_distance
    mirror = CurvedMirror(radius=-60e-6, clear_aperture=50e-6, thickness=2e-6)
    circle, parabola = (
        focal_points(replace(mirror, conic=conic), WAVELENGTH)[0] for conic in (0.0, -1.0)
    )
    assert circle.distance == parabola.distance == pytest.approx(30e-6)
    assert 30e-6 - circle.expected_distance > 10 * (30e-6 - parabola.expected_distance) > 0


def test_nothing_without_power():
    assert focal_points(lens(math.inf, math.inf), WAVELENGTH) == ()
    flat = CurvedMirror(radius=math.inf, clear_aperture=20e-6, thickness=2e-6)
    assert focal_points(flat, WAVELENGTH) == ()
    prism = builder_node(BuilderItem.POLYGON, SCENE, 0.0, 0.0)
    assert focal_points(prism, WAVELENGTH) == ()


def test_bending_a_surface_through_flat_never_goes_wrong():
    """The focal length passes through infinity."""
    for curvature in (*np.linspace(-1e5, 1e5, 41), 1e-3, -1e-3, 1e-12, 5e-324):  # [1/m]
        radius = math.inf if abs(curvature) < 1e-300 else 1 / curvature  # [m]
        element = lens(radius, math.inf, 12e-6, pose=Pose(1e-5, 1e-5, 0.3))
        for mark in focal_marks(element, PATH, WAVELENGTH):
            assert math.isfinite(mark.x) and math.isfinite(mark.y)
        for point in focal_points(element, WAVELENGTH):
            assert (point.distance > 0) == (curvature > 0)


@pytest.mark.parametrize("size", [1e6, 1e150, 1e200, 1e300])  # [m], and [-] for the index
def test_absurd_sizes_give_marks_at_real_places_or_none(size):
    """All of these can be typed. The model has no radius above about 1e150 m."""
    radius = min(size, 1e150)  # [m]
    usual = lens(30e-6, -60e-6, pose=Pose(0.0, 0.0))
    for element in (
        replace(usual, radius_1=radius),
        replace(usual, centre_thickness=size),
        replace(usual, material=CustomIndexMaterial(refractive_index=size)),
        CurvedMirror(pose=Pose(0.0, 0.0), radius=-radius, clear_aperture=20e-6, thickness=size),
        replace(usual, conic_1=-size, conic_2=-size),
        CurvedMirror(
            pose=Pose(0.0, 0.0), radius=-60e-6, conic=-size, clear_aperture=20e-6, thickness=1e-6
        ),
    ):
        for mark in focal_marks(element, PATH, WAVELENGTH):
            assert math.isfinite(mark.x) and math.isfinite(mark.y)


# ============================================
# THE MARKS
# ============================================


def test_the_marks_turn_and_move_with_their_element():
    element = lens(30e-6, -60e-6, 6e-6, pose=Pose(50e-6, 20e-6, math.radians(90)))
    marks = focal_marks(element, PATH, WAVELENGTH)
    kinds = [mark.kind for mark in marks]
    assert kinds == [MarkKind.FOCAL_POINT, MarkKind.EXPECTED_FOCUS] * 2
    assert all(mark.path == PATH and mark.angle == element.pose.angle for mark in marks)
    # the light goes up: behind the Lens is above it
    assert (marks[0].x, marks[0].y) == pytest.approx((50e-6, 23e-6 + 420e-6 / 11), abs=1e-15)
    assert (marks[2].x, marks[2].y) == pytest.approx((50e-6, 17e-6 - 435e-6 / 11), abs=1e-15)
    assert marks[0].y > marks[1].y > 23e-6


def test_a_diverging_lens_has_two_virtual_focal_points_and_no_dot():
    element = builder_node(BuilderItem.BICONCAVE_LENS, SCENE, 50e-6, 16e-6)
    marks = focal_marks(element, PATH, WAVELENGTH)
    assert [mark.kind for mark in marks] == [MarkKind.VIRTUAL_FOCAL_POINT] * 2
    assert marks[0].x < 50e-6 < marks[1].x  # light from the left seems to come from the left


def test_the_elements_on_an_optical_axis_have_marks_only_while_selected():
    attached = lens(30e-6, -60e-6, 6e-6)
    axis = OpticalAxis(pose=Pose(10e-6, 16e-6), entries=(AxisEntry(gap=4e-6, element=attached),))
    project = add_node(
        add_node(new_project(1800), axis).project, replace(attached, pose=Pose(0, 0))
    )
    scene = project.project.scene
    assert [mark.path for mark in scene_focal_marks(scene)] == [NodePath(PATH.group, 1)] * 4
    assert selected_focal_marks(scene, NodePath(PATH.group, 1)) == ()  # it shows them anyway
    marks = selected_focal_marks(scene, NodePath(PATH.group, 0, 0))
    assert [mark.path for mark in marks] == [NodePath(PATH.group, 0, 0)] * 4
    # rear vertex at 10 + 4 + 6 µm
    assert (marks[0].x, marks[0].y) == pytest.approx((20e-6 + 420e-6 / 11, 16e-6), abs=1e-15)


def test_what_is_off_has_no_marks():
    attached = lens(30e-6, -60e-6, 6e-6)
    entries = tuple(
        AxisEntry(gap=4e-6, element=replace(attached, enabled=enabled)) for enabled in (True, False)
    )
    axis = OpticalAxis(pose=Pose(10e-6, 16e-6), entries=entries)
    assert len(focal_marks(axis, PATH, WAVELENGTH)) == 2  # as if the second weren't there
    scene = add_node(new_project(1800), axis).project.scene
    assert len(selected_focal_marks(scene, NodePath(PATH.group, 0, 0))) == 4
    assert selected_focal_marks(scene, NodePath(PATH.group, 0, 1)) == ()
    switched_off = replace(axis, enabled=False)
    assert focal_marks(switched_off, PATH, WAVELENGTH) == ()
    scene = add_node(new_project(1800), switched_off).project.scene
    assert selected_focal_marks(scene, NodePath(PATH.group, 0, 0)) == ()
    alone = replace(attached, pose=Pose(0, 0))
    assert focal_marks(alone, PATH, WAVELENGTH) != ()
    assert focal_marks(replace(alone, enabled=False), PATH, WAVELENGTH) == ()


def test_other_nodes_have_none():
    for item in (BuilderItem.RECTANGLE, BuilderItem.LINE_SOURCE):
        assert focal_marks(builder_node(item, SCENE, 0.0, 0.0), PATH, WAVELENGTH) == ()


# ============================================
# THE PROPERTIES PANEL
# ============================================


def shown(element):
    project = add_node(new_project(1800), element).project
    calculated = derived_values(project, PATH, "")
    return {value.label: value.text for value in calculated.values}, calculated.notes


def test_the_panel_gives_the_distances_from_the_lens_and_says_what_the_dot_assumes():
    element = lens(30e-6, -60e-6, 6e-6, pose=Pose(0.0, 0.0))
    values, notes = shown(element)
    behind, before = focal_points(element, SCENE.design_wavelength)
    assert values["Focal length"] == "40.91 µm"
    assert values["Focal point, light from the front"] == "38.18 µm behind the rear"
    assert values["Focal point, light from the rear"] == "39.55 µm before the front"
    for point, side, place in (
        (behind, "front", "behind the rear"),
        (before, "rear", "before the front"),
    ):
        number, _, rest = values[f"Expected focus, light from the {side}"].partition(" µm ")
        assert rest == place
        assert float(number) * MICROMETRE == pytest.approx(point.expected_distance, rel=1e-3, abs=0)
    assert len(notes) == 1 and "fills the whole aperture" in notes[0]


def test_the_panel_for_a_diverging_lens_a_mirror_and_a_plate():
    values, notes = shown(lens(-30e-6, 60e-6, 1e-6, pose=Pose(0.0, 0.0)))
    assert values["Focal length"].startswith("\N{MINUS SIGN}")
    assert values["Focal point, light from the front"].endswith("before the rear (virtual)")
    assert values["Expected focus, light from the front"] == "none, the light spreads"
    assert notes == ()
    mirror = CurvedMirror(pose=Pose(0.0, 0.0), radius=-60e-6, clear_aperture=20e-6, thickness=2e-6)
    values, notes = shown(mirror)
    assert values["Focal length"] == "30 µm"
    assert values["Focal point"] == "30 µm in front of the mirror"
    assert values["Expected focus"].endswith("in front of the mirror") and notes
    values, notes = shown(lens(math.inf, math.inf, pose=Pose(0.0, 0.0)))
    assert values["Focal length"] == "none, it doesn't focus" and notes == ()
