"""Focal points that flat mirrors reflect (SPEC §6, WP3.20), without Qt: where they are, compared
with images calculated by hand, what snaps to them, and that a Newtonian telescope can be built by
dragging.

"By hand" is a formula that the program doesn't use: with points as complex numbers, the image of p
in a line through q at the angle φ is q + exp(2iφ) · conj(p − q).
"""

import cmath
import math
from dataclasses import replace
from pathlib import Path

import pytest

from wave_dojo.app import (
    BuilderItem,
    Grip,
    MarkKind,
    NewNodeDrag,
    NodeDrag,
    NodeGroup,
    NodePath,
    add_node,
    builder_node,
    derived_values,
    flat_sides,
    focal_points,
    lens_system,
    light_path,
    new_project,
    node_at,
    replace_node,
    scene_focal_marks,
    selected_focal_marks,
    switch_node,
)
from wave_dojo.app.flat_mirrors import MAXIMUM_REFLECTIONS
from wave_dojo.app.snapping import Attraction, reflected_focal_marks
from wave_dojo.model import (
    AxisEntry,
    BasicShape,
    CurvedMirror,
    DiffractionGrating,
    OpticalAxis,
    Polygon,
    Pose,
    Rectangle,
    ReflectiveMaterial,
)
from wave_dojo.model.project_json import load_project

UM = 1e-6  # [m]
PIXEL = 0.1 * UM  # [m per px]
WAVELENGTH = 550e-9  # [m]
EVERYTHING = (-1.0, -1.0, 1.0, 1.0)  # [m] a view that shows it all
EXACT = {"rel": 0, "abs": 1e-12}  # [m]
EXAMPLE = Path(__file__).parents[1] / "examples/newtonian_telescope.json"

FIRST, SECOND, THIRD = (NodePath(NodeGroup.OPTICAL_ELEMENTS, index) for index in range(3))
MAIN_AXIS, FLAT, EYEPIECE_AXIS = FIRST, SECOND, THIRD
MAIN_MIRROR = replace(MAIN_AXIS, attached_index=0)
EYEPIECE = replace(EYEPIECE_AXIS, attached_index=0)


# ============================================
# HELPERS
# ============================================


def image(point: complex, on_line: complex, line_angle: float) -> complex:
    """The mirror image by hand. The angle [rad] is that of the line."""
    return on_line + cmath.exp(2j * line_angle) * (point - on_line).conjugate()


def flat(surface: complex, facing: float, height=20 * UM, thickness=3 * UM, **changes):
    """A reflective rectangle whose front surface has its middle at a point [m] and faces in a
    direction [rad]."""
    middle = surface - thickness / 2 * cmath.exp(1j * facing)
    return BasicShape(
        name=changes.pop("name", "Flat"),
        pose=Pose(middle.real, middle.imag, facing),
        geometry=Rectangle(width=thickness, height=height),
        material=ReflectiveMaterial(),
        **changes,
    )


def lens(x=0.0, y=0.0, angle=0.0, **changes):
    """The Builder's Biconvex Lens at a place [m]."""
    node = builder_node(BuilderItem.BICONVEX_LENS, new_project(1800).scene, 0.0, 0.0)
    return replace(node, pose=Pose(x, y, angle), **changes)


def project_with(*nodes):
    project = new_project(1800)
    for node in nodes:
        project = add_node(project, node).project
    return project


def marks(project, kind=MarkKind.FOCAL_POINT, selection=None):
    found = scene_focal_marks(project.scene) + selected_focal_marks(project.scene, selection)
    return [mark for mark in found if mark.kind is kind]


def place_of(mark) -> complex:
    return complex(mark.x, mark.y)


def close(one: complex, other: complex) -> bool:
    return abs(one - other) <= 1e-12


# ============================================
# WHERE THE REFLECTED FOCAL POINT IS
# ============================================


@pytest.mark.parametrize("tilt", [0.0, 25.0, 90.0, -140.0])  # [°] of the Lens
@pytest.mark.parametrize("turn", [45.0, -45.0, 20.0, 0.0])  # [°] of the mirror from the light
@pytest.mark.parametrize("front", [True, False])  # which way the light goes
def test_a_tilted_mirror_reflects_the_focal_point_and_the_dot(tilt, turn, front):
    element = lens(40 * UM, 20 * UM, math.radians(tilt))
    behind, before = focal_points(element, WAVELENGTH)
    point = behind if front else before
    way = cmath.exp(1j * element.pose.angle) * (1 if front else -1)
    vertex = complex(40, 20) * UM + way * element.centre_thickness / 2
    surface = vertex + way * 0.4 * point.distance
    facing = cmath.phase(-way) + math.radians(turn)
    project = project_with(element, flat(surface, facing))
    for kind, distance in (
        (MarkKind.FOCAL_POINT, point.distance),
        (MarkKind.EXPECTED_FOCUS, point.expected_distance),
    ):
        expected = image(vertex + way * distance, surface, facing + math.pi / 2)
        straight = marks(project_with(element), kind)
        found = marks(project, kind)
        assert len(found) == len(straight) == 2
        (reflected,) = (mark for mark in found if mark.reflected_by)
        assert reflected.reflected_by == "Flat"
        assert close(place_of(reflected), expected)
        # the light goes there from the surface, by the law of reflection
        assert cmath.phase((expected - surface) / cmath.exp(1j * reflected.angle)) == (
            pytest.approx(0.0, abs=1e-9)
        )
        (other,) = (mark for mark in found if not mark.reflected_by)
        assert other in straight  # the light to the other side is as before


def test_two_mirrors_in_a_row():
    element = lens(10 * UM, 10 * UM)
    (point, _) = focal_points(element, WAVELENGTH)
    vertex = complex(10 * UM + element.centre_thickness / 2, 10 * UM)
    first = vertex + 0.3 * point.distance
    second = first + 0.3 * point.distance * cmath.exp(1j * math.radians(100))
    first_faces = cmath.phase(cmath.exp(1j * math.radians(100)) - 1)
    second_faces = cmath.phase(cmath.exp(1j * math.radians(30)) - cmath.exp(1j * math.radians(100)))
    project = project_with(
        element,
        flat(second, second_faces, name="Two", height=8 * UM),
        flat(first, first_faces, name="One", height=8 * UM),
    )
    once = image(vertex + point.distance, first, first_faces + math.pi / 2)
    twice = image(once, second, second_faces + math.pi / 2)
    assert close(twice, second + 0.4 * point.distance * cmath.exp(1j * math.radians(30)))
    (mark,) = (mark for mark in marks(project) if mark.reflected_by)
    assert mark.reflected_by == "One and Two" and close(place_of(mark), twice)
    assert "reflected by One and Two" in mark.text


def test_the_common_focal_point_of_several_lenses_and_that_of_a_curved_mirror():
    strong = lens()
    axis = OpticalAxis(
        pose=Pose(5 * UM, 5 * UM, 0.3),
        entries=tuple(
            AxisEntry(gap=gap * UM, element=replace(strong, pose=None)) for gap in (3, 1)
        ),
    )
    system = lens_system(axis, WAVELENGTH)
    way = cmath.exp(0.3j)
    origin = complex(5, 5) * UM
    surface = origin + way * (system.rear_vertex + 0.5 * system.distance_behind)
    facing = cmath.phase(-way) + 0.6
    project = project_with(axis, flat(surface, facing))
    focus = origin + way * (system.rear_vertex + system.distance_behind)
    common = [mark for mark in marks(project, selection=FIRST) if mark.group is None]
    assert close(place_of(common[0]), image(focus, surface, facing + math.pi / 2))
    assert common[0].label == "all 2 Lenses, reflected"
    assert not common[1].reflected_by
    # a concave mirror sends its light back
    mirror = CurvedMirror(
        pose=Pose(80 * UM, 10 * UM), radius=-100 * UM, clear_aperture=20 * UM, thickness=2 * UM
    )
    surface = complex(50, 10) * UM
    project = project_with(mirror, flat(surface, math.radians(45)))
    (mark,) = marks(project)
    assert close(place_of(mark), complex(50, 10 + 50 - 29) * UM)


def test_what_does_not_turn_the_light():
    element = lens(20 * UM, 10 * UM)
    (point, _) = focal_points(element, WAVELENGTH)
    vertex = complex(20 * UM + element.centre_thickness / 2, 10 * UM)
    half_way = vertex + point.distance / 2
    mirror = flat(half_way, math.radians(135), height=10 * UM)
    before = marks(project_with(element))
    assert marks(project_with(element, mirror)) != before
    glass = lens().material
    circle = builder_node(BuilderItem.CIRCLE, new_project(1800).scene, half_way.real, 10 * UM)
    for harmless in (
        replace(mirror, enabled=False),
        replace(mirror, material=glass),
        replace(circle, material=ReflectiveMaterial()),  # it isn't flat
        flat(half_way + 8j * UM, math.radians(135), height=10 * UM),  # beside the axis
        flat(vertex + 1.2 * point.distance, math.radians(135)),  # behind the focal point
    ):
        assert marks(project_with(element, harmless)) == before
    # nor is there any light that a virtual focal point would get
    diverging = replace(
        element, radius_1=-30 * UM, radius_2=30 * UM, centre_thickness=2 * UM, clear_aperture=9 * UM
    )
    virtual = MarkKind.VIRTUAL_FOCAL_POINT
    around = [flat(complex(20 + side * 5, 10) * UM, 0.0) for side in (-1, 1)]
    assert marks(project_with(diverging, *around), virtual) == marks(
        project_with(diverging), virtual
    )


def test_the_surface_counts_and_only_from_outside():
    """The middle of a thick mirror is somewhere else, and a polygon can have either order."""
    corners = [(0.0, -5e-6), (4e-6, -5e-6), (4e-6, 5e-6), (0.0, 5e-6)]
    for vertices in (corners, corners[::-1]):
        shape = BasicShape(
            pose=Pose(30e-6, 10e-6),
            geometry=Polygon(vertices=vertices),
            material=ReflectiveMaterial(),
        )
        sides = flat_sides(shape, FIRST)
        path = light_path((40e-6, 10e-6), (1.0, 0.0), 20e-6, sides)
        assert path.point == pytest.approx((20e-6, 10e-6), **EXACT) and len(path.sides) == 1
        path = light_path((26e-6, 10e-6), (-1.0, 0.0), 20e-6, sides)  # from the other side
        assert path.point == pytest.approx((42e-6, 10e-6), **EXACT)
        path = light_path((40e-6, 10e-6), (1.0, 0.0), 8e-6, sides)  # it begins inside
        assert path.sides == () and path.point == (40e-6, 10e-6)
    bent = CurvedMirror(pose=Pose(30e-6, 10e-6), radius=-1.0, clear_aperture=10e-6, thickness=4e-6)
    assert flat_sides(bent, FIRST) == ()
    bars = DiffractionGrating(spacing=1e-6, slit_width=0.5e-6, slit_count=9, thickness=1e-6)
    grating = BasicShape(pose=Pose(30e-6, 10e-6), geometry=bars, material=ReflectiveMaterial())
    assert flat_sides(grating, FIRST) == ()  # it splits the light instead
    assert len(flat_sides(replace(bent, radius=math.inf), FIRST)) == 4


def test_mirrors_that_face_each_other_come_to_an_end():
    pair = [flat(0j, 0.0), flat(10 * UM + 0j, math.pi)]
    sides = tuple(side for node in pair for side in flat_sides(node, FIRST))
    path = light_path((1e-3, 0.0), (1.0, 0.0), 1e-3, sides)
    assert len(path.sides) == MAXIMUM_REFLECTIONS


def test_the_panel_says_that_the_light_is_reflected():
    project = load_project(EXAMPLE)
    notes = derived_values(project, MAIN_MIRROR, "no estimate").notes
    assert any("reflected by Flat mirror" in note for note in notes)
    off = switch_node(project, FLAT).project
    assert not any("reflected" in note for note in derived_values(off, MAIN_MIRROR, "").notes)
    assert not any("reflected" in note for note in derived_values(project, EYEPIECE, "").notes)


# ============================================
# THE FLAT MIRROR ITSELF
# ============================================


def crosshair(found, owner):
    (mark,) = (mark for mark in found if mark.kind is MarkKind.FOCAL_POINT and mark.owner == owner)
    return place_of(mark)


def test_a_selected_flat_mirror_shows_what_it_reflects():
    project = load_project(EXAMPLE)
    found = reflected_focal_marks(project, FLAT)
    assert {mark.owner for mark in found} == {"Main mirror"}  # the eyepiece's light stops before it
    assert close(crosshair(found, "Main mirror"), complex(24, 35 + 37) * UM)
    assert found[0].label == "Main mirror, reflected"
    for path in (MAIN_AXIS, MAIN_MIRROR, None, NodePath(NodeGroup.SOURCES, 0)):
        assert reflected_focal_marks(project, path) == ()
    assert reflected_focal_marks(switch_node(project, FLAT).project, FLAT) == ()


@pytest.mark.parametrize("grip", [Grip.MOVE, Grip.ROTATE])
def test_the_marks_follow_a_flat_mirror_that_is_moved_or_turned(grip):
    """Also those of a Lens on no axis, and those of what is on one."""
    beside = lens(60 * UM, 120 * UM, name="Beside")
    project = add_node(load_project(EXAMPLE), beside).project
    pose = node_at(project, FLAT).pose
    drag = NodeDrag(project, FLAT, grip, pose.x + 5 * UM, pose.y)
    for step in range(4):
        cursor = (pose.x + 5 * UM + step * UM, pose.y + 1.5 * step * UM)
        placement = drag.placed_at(*cursor, PIXEL, exact=True)
        assert placement.all_marks
        after = drag.edit(placement).project
        expected = scene_focal_marks(after.scene) + reflected_focal_marks(after, FLAT)
        assert set(placement.marks) == set(expected)
        assert crosshair(placement.marks, "Main mirror")
    # out of the way, there is nothing left to reflect
    placement = drag.placed_at(100 * UM, 150 * UM, PIXEL, exact=True)
    if grip is Grip.MOVE:
        assert {mark.owner for mark in placement.marks} == {"Beside"}


def test_a_drag_without_flat_mirrors_is_as_before():
    project = project_with(lens(20 * UM, 10 * UM))
    placement, _ = moved(project, FIRST, (25 * UM, 12 * UM))
    assert placement.marks is None and not placement.all_marks


# ============================================
# SNAPPING
# ============================================


def moved(project, path, target, **modifiers):
    """(Placement, Edit) of a drag that would bring the node's position to a point [m]."""
    node = node_at(project, replace(path, attached_index=None))
    pose = node.placed_elements()[path.attached_index].pose if path.is_attached else node.pose
    drag = NodeDrag(project, path, Grip.MOVE, pose.x, pose.y)
    placement = drag.placed_at(*target, PIXEL, view=EVERYTHING, **modifiers)
    return placement, drag.edit(placement)


def distance_of_the_foci(project) -> float:
    """Between the focal point of the main mirror and that of the eyepiece [m]."""
    main = crosshair(selected_focal_marks(project.scene, MAIN_MIRROR), "Main mirror")
    eyepiece = [
        place_of(mark)
        for mark in selected_focal_marks(project.scene, EYEPIECE)
        if mark.kind is MarkKind.FOCAL_POINT
    ]
    return min(abs(main - each) for each in eyepiece)


def test_the_foci_of_the_example_meet():
    assert distance_of_the_foci(load_project(EXAMPLE)) <= 1e-12


@pytest.mark.parametrize("pixels", [-5.9, -2.0, 0.4, 5.9])
@pytest.mark.parametrize("shift", [False, True])
def test_the_telescope_can_be_built_by_dragging(pixels, shift):
    """With the eyepiece and its axis moved away, both come back exactly."""
    project = load_project(EXAMPLE)
    axis = node_at(project, EYEPIECE_AXIS)
    (entry,) = axis.entries
    away = replace(
        axis,
        pose=Pose(axis.pose.x + 23.456 * UM, axis.pose.y + 1.2 * UM, axis.pose.angle),
        entries=(replace(entry, gap=entry.gap + 21.987 * UM),),
    )
    project = replace_node(project, EYEPIECE_AXIS, away, "").project
    assert distance_of_the_foci(project) > 20 * UM
    # the axis first, across its line
    target = (24 * UM + pixels * PIXEL, away.pose.y)
    placement, edit = moved(project, EYEPIECE_AXIS, target, straight=shift)
    assert "through the focal point of Main mirror, reflected by Flat mirror" in placement.text
    assert node_at(edit.project, EYEPIECE_AXIS).pose.x == pytest.approx(24 * UM, **EXACT)
    # then the eyepiece, along it
    project = edit.project
    eyepiece = node_at(project, EYEPIECE_AXIS).placed_elements()[0].pose
    goal = 35 * UM + entry.gap + 3.5 * UM  # [m] of its middle
    placement, edit = moved(project, EYEPIECE, (eyepiece.x, goal + pixels * PIXEL), straight=shift)
    assert "meets that of Main mirror, reflected by Flat mirror" in placement.text
    assert [snap.kind for snap in placement.snaps] == [Attraction.FOCAL_POINT]
    assert distance_of_the_foci(edit.project) <= 1e-12
    ring = complex(*placement.snaps[0].point)
    on_it = [mark for mark in placement.marks if abs(place_of(mark) - ring) <= 1e-12]
    assert {mark.owner for mark in on_it} == {"Main mirror", "Eyepiece"}


@pytest.mark.parametrize("pixels", [-5.0, 0.0, 5.0])
def test_the_main_mirror_can_be_focused_too(pixels):
    """Its light is turned on the way to the eyepiece's focal point, so its place is found through
    the flat mirror."""
    project = load_project(EXAMPLE)
    axis = node_at(project, MAIN_AXIS)
    (entry,) = axis.entries
    away = replace(axis, entries=(replace(entry, gap=entry.gap - 7.7 * UM),))
    project = replace_node(project, MAIN_AXIS, away, "").project
    placement, edit = moved(project, MAIN_MIRROR, (138 * UM + pixels * PIXEL, 35 * UM))
    assert "focal point, reflected by Flat mirror, meets that of Eyepiece" in placement.text
    assert distance_of_the_foci(edit.project) <= 1e-12
    assert node_at(edit.project, MAIN_AXIS).entries[0].gap == pytest.approx(137 * UM, **EXACT)


def test_a_new_axis_a_source_a_probe_and_a_free_lens_find_the_reflected_focus():
    project = load_project(EXAMPLE)
    focus = complex(24, 72) * UM
    near = (focus.real + 2 * PIXEL, focus.imag - 3 * PIXEL)
    alone = switch_node(project, EYEPIECE_AXIS).project
    for item in (BuilderItem.POINT_SOURCE, BuilderItem.PROBE):
        placement = NewNodeDrag(alone, item).placed_at(*near, PIXEL, view=EVERYTHING)
        assert place_of(placement.node.pose) == pytest.approx(focus, **EXACT)
        assert "reflected by Flat mirror" in placement.text
    # the place that the light doesn't reach any more doesn't attract
    old = (-13 * UM + 2 * PIXEL, 35 * UM + 20 * PIXEL)
    assert (
        NewNodeDrag(alone, BuilderItem.POINT_SOURCE).placed_at(*old, PIXEL, view=EVERYTHING).snaps
        == ()
    )
    # a Lens on no axis, turned toward the light
    free = replace(node_at(project, EYEPIECE_AXIS).placed_elements()[0], name="Free")
    away = replace(free, pose=Pose(90 * UM, 120 * UM, math.pi / 2))
    beside = add_node(replace_scene_elements(project, 2), away).project
    goal = free.pose
    placement, _ = moved(beside, THIRD, (goal.x + 3 * PIXEL, goal.y - 2 * PIXEL))
    assert (placement.node.pose.x, placement.node.pose.y) == pytest.approx(
        (goal.x, goal.y), **EXACT
    )


def replace_scene_elements(project, count):
    """A Project with only the first Optical Elements."""
    elements = project.scene.optical_elements[:count]
    return replace(project, scene=replace(project.scene, optical_elements=elements))


@pytest.mark.parametrize("angle", [60.0, 90.0, 135.0])  # [°] of the axis
def test_a_dragged_axis_finds_focal_points_across_its_line(angle):
    element = lens(40 * UM, 20 * UM)
    axis = OpticalAxis(name="Rail", pose=Pose(80 * UM, 2 * UM, math.radians(angle)))
    project = project_with(element, axis)
    point = max(marks(project), key=lambda mark: mark.x)
    across = cmath.exp(1j * (axis.pose.angle + math.pi / 2))
    along = cmath.exp(1j * axis.pose.angle)
    target = place_of(point) - 15 * UM * along + 4 * PIXEL * across
    placement, _ = moved(project, SECOND, (target.real, target.imag))
    assert "through the focal point of" in placement.text
    pose = placement.node.pose
    assert pose.to_local(point.x, point.y)[1] == pytest.approx(0.0, **EXACT)
    assert abs(place_of(pose) - target) < 5 * PIXEL
    placement, _ = moved(project, SECOND, (target.real, target.imag), exact=True)
    assert placement.snaps == ()


def test_a_mirror_between_two_lenses_on_an_axis_cuts_them_off():
    """And one behind both changes nothing for them."""
    element = replace(lens(), pose=None)
    rail = OpticalAxis(
        name="Rail",
        pose=Pose(0.0, 16 * UM),
        entries=(AxisEntry(gap=5 * UM, element=element), AxisEntry(gap=5 * UM, element=element)),
    )
    front, rear = lens_system(rail, WAVELENGTH, 0, 1), lens_system(rail, WAVELENGTH, 1, 2)
    gap = front.distance_behind + rear.distance_before
    (_, before), (_, end) = rail.vertices()[0], rail.vertices()[1]
    width = end - rail.vertices()[1][0]
    middle = before + gap + width / 2  # [m] of the second Lens where it is in focus
    second = replace(FIRST, attached_index=1)
    for place, attracts in ((before + gap / 4, False), (middle + 30 * UM, True)):
        mirror = flat(complex(place, 16 * UM), math.radians(135), height=6 * UM, thickness=1 * UM)
        project = project_with(rail, mirror)
        placement, edit = moved(project, second, (middle + 2 * PIXEL, 16 * UM))
        assert ("focal point meets that of" in placement.text) is attracts
        if attracts:
            found = node_at(edit.project, FIRST).entries[1].gap
            assert found == pytest.approx(gap, **EXACT)
