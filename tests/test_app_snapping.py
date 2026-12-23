"""Snapping to focal points and to the positions of other nodes, without Qt (SPEC §6, WP3.13): the
rule alone, the acceptance criteria, and everything that is not to attract.
"""

import math
import sys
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
    focal_marks,
    focal_points,
    lens_system,
    new_project,
    node_at,
    replace_node,
    scene_focal_marks,
    switch_node,
)
from wave_dojo.app.snapping import (
    REACH,
    Attraction,
    Attractor,
    Snap,
    ranked,
)
from wave_dojo.model import AxisEntry, OpticalAxis, Pose, Project

sys.path.insert(0, str(Path(__file__).parents[1] / "studies"))
import showcases  # noqa: E402

UM = 1e-6  # [m]
PIXEL = 0.055 * UM  # [m per px] the whole new Scene in the view
WAVELENGTH = 550e-9  # [m]
STEP = 0.1 * UM  # [m] the tidy step
EVERYTHING = (-1.0, -1.0, 1.0, 1.0)  # [m] a view that shows it all
EXACT = {"rel": 0, "abs": 1e-12}  # [m]
FIRST = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
SECOND = NodePath(NodeGroup.OPTICAL_ELEMENTS, 1)
SOURCE = NodePath(NodeGroup.SOURCES, 0)
PROBE = NodePath(NodeGroup.PROBES, 0)
TILTS = pytest.mark.parametrize("tilt", [0.0, 30.0, 180.0, 90.0])  # [°] of the axis
LENS, POINT = BuilderItem.BICONVEX_LENS, BuilderItem.POINT_SOURCE


def project_with(*nodes) -> Project:
    """99 × 33 µm with nodes added."""
    project = new_project(1800)
    for node in nodes:
        project = add_node(project, node).project
    return project


def item(kind, x, y=8.0, angle=0.0, **changes):
    """A Builder item at a point [µm], away from the centre line at 16.5 µm unless asked for."""
    node = builder_node(kind, new_project(1800).scene, x * UM, y * UM)
    return replace(node, pose=replace(node.pose, angle=math.radians(angle)), **changes)


def lens(x, focal_length, y=8.0, angle=0.0, **changes):
    """A biconvex Lens with about this focal length [µm], 10 µm high."""
    index = item(LENS, x).material.refractive_index_at(WAVELENGTH)  # [-]
    radius = 2 * (index - 1) * focal_length * UM  # [m]
    sizes = {"radius_1": radius, "radius_2": -radius, "clear_aperture": 10 * UM}
    return item(LENS, x, y, angle, centre_thickness=3 * UM, **sizes, **changes)


def moved(project, path, target, start=None, view=EVERYTHING, pixel_size=PIXEL, **modifiers):
    """(Placement, Edit) of a drag that would bring the node's position to a point [m]."""
    pose = placed(project, path).pose
    drag = NodeDrag(project, path, Grip.MOVE, pose.x, pose.y)
    placement = drag.placed_at(*target, pixel_size, view=view, **modifiers)
    return placement, drag.edit(placement)


def placed(project, path):
    """The node with its Pose, also if it is attached."""
    if path.is_attached:
        axis = node_at(project, replace(path, attached_index=None))
        return axis.placed_elements()[path.attached_index]
    return node_at(project, path)


def off(point, x=0.0, y=0.0):
    """A point [m] so many px beside another."""
    return point[0] + x * PIXEL, point[1] + y * PIXEL


def marks_of(project) -> dict:
    """The marks that are drawn of the first element, from left to right, by their kind."""
    found = {}
    for mark in sorted(scene_focal_marks(project.scene), key=lambda mark: mark.x):
        found.setdefault(mark.kind, []).append((mark.x, mark.y))
    return found


# ============================================
# THE RULE ALONE
# ============================================


def attractor(kind, distance, aside=0.0):
    snap = Snap(kind=kind, point=(0.0, 0.0), text="")
    return Attractor(distance=distance, place=0.0, snap=snap, aside=aside)


def test_focal_points_come_before_positions_and_then_the_nearest_wins():
    near, far = (attractor(Attraction.POSITION, distance) for distance in (1.0, 3.0))
    focus, other_focus = (attractor(Attraction.FOCAL_POINT, distance) for distance in (4.0, 5.0))
    beyond = attractor(Attraction.FOCAL_POINT, 6.1)
    found = ranked([far, beyond, other_focus, near, focus], 6.0)
    assert found == [focus, other_focus, near, far]
    assert ranked([far], 2.9) == []


def test_of_two_at_the_same_place_the_text_names_the_one_that_is_closer():
    far, near = (
        attractor(Attraction.POSITION, 2e-7, 9e-6),
        attractor(Attraction.POSITION, 2e-7 + 1e-22, 1e-6),
    )
    assert ranked([far, near], 1.0)[0] is near


# ============================================
# A POINT SOURCE AND THE MARKS
# ============================================


@pytest.mark.parametrize("angle", [0.0, 25.0, 180.0])
@pytest.mark.parametrize("kind", [MarkKind.FOCAL_POINT, MarkKind.EXPECTED_FOCUS])
def test_a_point_source_snaps_to_crosshairs_and_dots(angle, kind):
    project = project_with(item(LENS, 50, 12, angle), item(POINT, 5, 2))
    label = "focal point" if kind is MarkKind.FOCAL_POINT else "expected focus"
    assert len(marks_of(project)[kind]) == 2  # one on each side
    for mark in marks_of(project)[kind]:
        for beside in ((0, 0), (3, -3), (-4, 4)):
            placement, edit = moved(project, SOURCE, off(mark, *beside))
            pose = node_at(edit.project, SOURCE).pose
            assert (pose.x, pose.y) == pytest.approx(mark, **EXACT)  # not rounded
            assert placement.text.endswith(f", at the {label} of Lens 1")
            (snap,) = placement.snaps
            assert snap.kind is Attraction.FOCAL_POINT and snap.point == pytest.approx(mark)
        beyond, _ = moved(project, SOURCE, off(mark, 5, 5))  # 7 px
        assert all(snap.kind is not Attraction.FOCAL_POINT for snap in beyond.snaps)


def test_a_new_point_source_snaps_too():
    project = project_with(item(LENS, 50, 12))
    mark = marks_of(project)[MarkKind.EXPECTED_FOCUS][0]
    new = NewNodeDrag(project, POINT)
    placement = new.placed_at(*off(mark, 3, 3), PIXEL, view=EVERYTHING)
    pose = node_at(new.edit(placement).project, SOURCE).pose
    assert (pose.x, pose.y) == pytest.approx(mark, **EXACT)
    # a double-click shows nothing before it happens, so nothing attracts either
    view = tuple(
        value + shift
        for value, shift in zip(
            (mark[0], mark[1], mark[0], mark[1]),
            (-9 * UM, -9 * UM, 9.1 * UM, 9.1 * UM),
            strict=True,
        )
    )
    assert new.placed_in(view, PIXEL).snaps == ()


@pytest.mark.parametrize("angle", [0.0, 25.0])
@pytest.mark.parametrize("kind", [MarkKind.FOCAL_POINT, MarkKind.EXPECTED_FOCUS])
def test_the_middle_of_a_probe_snaps_to_crosshairs_and_dots(angle, kind):
    """It keeps its direction and its length."""
    project = project_with(item(LENS, 50, 12, angle), item(BuilderItem.PROBE, 5, 2, 70.0))
    before = node_at(project, PROBE)
    label = "focal point" if kind is MarkKind.FOCAL_POINT else "expected focus"
    for mark in marks_of(project)[kind]:
        for beside in ((0, 0), (3, -3), (-4, 4)):
            placement, edit = moved(project, PROBE, off(mark, *beside))
            after = node_at(edit.project, PROBE)
            assert (after.pose.x, after.pose.y) == pytest.approx(mark, **EXACT)
            assert (after.pose.angle, after.length) == (before.pose.angle, before.length)
            start, end = after.endpoints()
            middle = tuple((one + other) / 2 for one, other in zip(start, end, strict=True))
            assert middle == pytest.approx(mark, **EXACT)
            assert placement.text.endswith(f", at the {label} of Lens 1")
            assert [snap.kind for snap in placement.snaps] == [Attraction.FOCAL_POINT]
        beyond, _ = moved(project, PROBE, off(mark, 5, 5))  # 7 px
        assert all(snap.kind is not Attraction.FOCAL_POINT for snap in beyond.snaps)
        placement, _ = moved(project, PROBE, off(mark, 2, 2), exact=True)  # Alt
        assert placement.snaps == ()
        pose = placement.node.pose
        assert (pose.x, pose.y) == pytest.approx(off(mark, 2, 2), **EXACT)
    new = NewNodeDrag(project, BuilderItem.PROBE).placed_at(
        *off(mark, 3, 3), PIXEL, view=EVERYTHING
    )
    assert (new.node.pose.x, new.node.pose.y) == pytest.approx(mark, **EXACT)


def test_a_probe_attracts_no_focal_point():
    """Neither a Point Source has any use there, nor is a dragged Lens to stick to a Probe."""
    probe = item(BuilderItem.PROBE, 20, 6)
    project = project_with(item(LENS, 50, 12), item(POINT, 5, 2), probe)
    placement, _ = moved(project, SOURCE, off((probe.pose.x, probe.pose.y), 2, 2))
    assert [snap.kind for snap in placement.snaps] == [Attraction.POSITION] * 2
    element = node_at(project, FIRST)
    for mark in scene_focal_marks(project.scene):
        target = (
            element.pose.x + probe.pose.x - mark.x + 2 * PIXEL,
            element.pose.y + probe.pose.y - mark.y,
        )
        placement, _ = moved(project, FIRST, target)
        assert all(snap.kind is Attraction.POSITION for snap in placement.snaps)


@pytest.mark.parametrize("mirror", [BuilderItem.CONCAVE_MIRROR, BuilderItem.CONVEX_MIRROR])
def test_mirrors_have_one_side(mirror):
    project = project_with(item(mirror, 60, 12), item(POINT, 5, 2))
    kinds = marks_of(project)
    virtual = mirror is BuilderItem.CONVEX_MIRROR
    (mark,) = kinds[MarkKind.VIRTUAL_FOCAL_POINT if virtual else MarkKind.FOCAL_POINT]
    placement, _ = moved(project, SOURCE, off(mark, 2, 2))
    assert placement.text.endswith("focal point of Curved Mirror 1")
    assert ("virtual" in placement.text) is virtual
    assert (placement.node.pose.x, placement.node.pose.y) == pytest.approx(mark, **EXACT)


@pytest.mark.parametrize("angle", [0.0, 25.0])
def test_a_lens_brings_its_marks_to_a_point_source(angle):
    project = project_with(item(LENS, 50, 12, angle), item(POINT, 20, 6))
    element = node_at(project, FIRST)
    source = (20 * UM, 6 * UM)
    for mark in scene_focal_marks(project.scene):
        target = (
            element.pose.x + source[0] - mark.x + 3 * PIXEL,
            element.pose.y + source[1] - mark.y - 3 * PIXEL,
        )
        placement, edit = moved(project, FIRST, target)
        assert placement.text.endswith("on Point Source 1")
        after = focal_marks(node_at(edit.project, FIRST), FIRST, WAVELENGTH)
        same = [each for each in after if each.kind is mark.kind]
        assert min(math.dist((each.x, each.y), source) for each in same) < 1e-12


def test_other_sources_and_shapes_have_no_business_with_focal_points():
    for kind in (BuilderItem.GAUSSIAN_BEAM, BuilderItem.LINE_SOURCE, BuilderItem.CIRCLE):
        project = project_with(item(LENS, 50, 12), item(kind, 5, 2))
        path = SECOND if kind is BuilderItem.CIRCLE else SOURCE
        placement, _ = moved(project, path, off(marks_of(project)[MarkKind.FOCAL_POINT][0], 2, 2))
        assert all(snap.kind is Attraction.POSITION for snap in placement.snaps)


# ============================================
# TWO LENSES
# ============================================


def test_two_free_lenses_become_a_beam_expander():
    project = project_with(lens(20, 12), lens(80, 25, 20))
    first, second = (node_at(project, path) for path in (FIRST, SECOND))
    behind, before = (focal_points(each, WAVELENGTH) for each in (first, second))
    distance = behind[0].local_x - before[1].local_x  # [m] between their middles
    x = 20 * UM + distance
    placement, edit = moved(project, SECOND, (x + 4 * PIXEL, 8 * UM + 3 * PIXEL))
    pose = node_at(edit.project, SECOND).pose
    assert (pose.x, pose.y) == pytest.approx((x, 8 * UM), **EXACT)
    assert placement.text.endswith("focal point meets that of Lens 1")
    axis = OpticalAxis(
        pose=Pose(0.0, 8 * UM),
        entries=(
            AxisEntry(gap=0.0, element=replace(first, pose=None)),
            AxisEntry(gap=distance - 3 * UM, element=replace(second, pose=None)),
        ),
    )
    assert lens_system(axis, WAVELENGTH).is_afocal
    # with both foci on the same side they have no use together
    same = 20 * UM + behind[0].local_x - before[0].local_x  # [m]
    placement, _ = moved(project, SECOND, (same + 2 * PIXEL, 8 * UM + 20 * PIXEL))
    assert placement.snaps == ()


def rail(tilt, *lenses, **changes) -> OpticalAxis:
    """An axis at an angle [°] with (Gap [µm], Lens) on it, through the middle of the Scene."""
    angle = math.radians(tilt)
    entries = tuple(
        AxisEntry(gap=gap * UM, element=replace(each, pose=None)) for gap, each in lenses
    )
    x, y = 49.5 - 45 * math.cos(angle), 14.0 - 45 * math.sin(angle)
    return OpticalAxis(name="Rail", pose=Pose(x * UM, y * UM, angle), entries=entries, **changes)


def at(axis, along, across=0.0):
    """A point [m] at a distance along the axis and across it [m]."""
    return axis.pose.to_scene(along, across)


def confocal_gap(project, index=1, with_those_behind=False):
    """The Gap [m] in front of an element where it is afocal with all in front of it."""
    axis = node_at(project, FIRST)
    front = lens_system(axis, WAVELENGTH, 0, index)
    rear = lens_system(axis, WAVELENGTH, index, None if with_those_behind else index + 1)
    return front.distance_behind + rear.distance_before


def on_axis(index):
    return replace(FIRST, attached_index=index)


def slide(project, index, gap, pixels=0.0, **options):
    """A drag of an attached element to where the Gap in front of it would be this one [m] and so
    many px more."""
    axis = node_at(project, FIRST)
    way = gap - axis.entries[index].gap + pixels * PIXEL  # [m]
    pose = placed(project, on_axis(index)).pose
    target = replace(axis.pose, x=pose.x, y=pose.y).to_scene(way, 0.0)
    return moved(project, on_axis(index), target, **options)


@TILTS
@pytest.mark.parametrize("shift", [False, True])
def test_two_lenses_on_an_axis_become_a_beam_expander(tilt, shift):
    project = project_with(rail(tilt, (10, lens(0, 12)), (20, lens(0, 25)), (40, lens(0, 9))))
    project = switch_node(project, on_axis(2)).project  # only its place counts
    gap = confocal_gap(project)
    assert abs(gap - round(gap / STEP) * STEP) > 0.01 * UM  # the tidy step would miss it
    for pixels in (-5.9, -2, 0, 5.9):
        placement, edit = slide(project, 1, gap, pixels, straight=shift)
        axis = node_at(edit.project, FIRST)
        assert axis.entries[1].gap == pytest.approx(gap, **EXACT)
        assert lens_system(axis, WAVELENGTH).is_afocal
        assert "focal point meets that of Lens" in placement.text
        assert placement.guide_axis is not None
    for pixels in (-6.5, 6.5):
        placement, edit = slide(project, 1, gap, pixels, straight=shift)
        assert placement.snaps == ()
        steps = node_at(edit.project, FIRST).entries[1].gap / STEP
        assert steps == pytest.approx(round(steps), abs=1e-6)


@TILTS
def test_the_front_one_of_two_can_be_dragged_as_well(tilt):
    project = project_with(rail(tilt, (25, lens(0, 12)), (20, lens(0, 25))))
    gap = confocal_gap(project)
    before = placed(project, on_axis(1)).pose
    placement, edit = slide(project, 0, 25 * UM - (gap - 20 * UM), 4)
    assert lens_system(node_at(edit.project, FIRST), WAVELENGTH).is_afocal
    assert node_at(edit.project, FIRST).entries[1].gap == pytest.approx(gap, **EXACT)
    after = placed(edit.project, on_axis(1)).pose
    assert (after.x, after.y) == pytest.approx((before.x, before.y), **EXACT)
    # with Shift, the other one moves along, so nothing can meet
    placement, _ = slide(project, 0, 25 * UM - (gap - 20 * UM), 4, straight=True)
    assert placement.snaps == ()


@TILTS
def test_a_new_lens_snaps_while_it_is_being_attached(tilt):
    """Two Lenses from the Builder, and nothing but drags."""
    project = project_with(rail(tilt))
    axis = node_at(project, FIRST)
    first = NewNodeDrag(project, BuilderItem.PLANO_CONVEX_LENS)
    project = first.edit(first.placed_at(*at(axis, 8 * UM), PIXEL, view=EVERYTHING)).project
    axis = node_at(project, FIRST)
    system = lens_system(axis, WAVELENGTH)
    new = NewNodeDrag(project, LENS)
    own = lens_system(
        rail(0, (0, builder_node(LENS, project.scene, 0.0, 0.0))), WAVELENGTH
    )  # behaves the same both ways
    middle = (own.front_vertex + own.rear_vertex) / 2  # [m]
    along = system.rear_vertex + system.distance_behind + own.distance_before + middle  # [m]
    placement = new.placed_at(*at(axis, along + 4 * PIXEL, 3 * PIXEL), PIXEL, view=EVERYTHING)
    assert "focal point meets that of Lens 1" in placement.text
    project = new.edit(placement).project
    system = lens_system(node_at(project, FIRST), WAVELENGTH)
    assert system.lens_count == 2 and system.is_afocal
    assert abs(system.c) * 40 * UM < 1e-9  # not nearly, but as exactly as numbers go


# ============================================
# THE TELESCOPE
# ============================================

TELESCOPE_PIXEL = 0.27 * UM  # [m per px] the whole Scene in the view


def telescope() -> Project:
    project = showcases.telescope_project("gaussian", ("straight", "tilted"), 10)
    entries = list(project.scene.optical_elements[0].entries)
    entries[3] = replace(entries[3], gap=300 * UM)
    return replace_node(
        project, FIRST, replace(node_at(project, FIRST), entries=tuple(entries)), ""
    ).project


def test_the_eyepiece_of_the_telescope_ends_exactly_in_focus():
    project = telescope()
    pose = placed(project, on_axis(3)).pose
    for pixels in (-5, 0.3, 5):
        shift = 29.72 * UM + pixels * TELESCOPE_PIXEL
        placement, edit = moved(
            project,
            on_axis(3),
            (pose.x + shift, pose.y),
            pixel_size=TELESCOPE_PIXEL,
            straight=True,
        )
        axis = node_at(edit.project, FIRST)
        assert axis.entries[3].gap == pytest.approx(329.72 * UM, rel=0, abs=0.005 * UM)
        assert axis.entries[3].gap == pytest.approx(confocal_gap(project, 3, True), **EXACT)
        assert [entry.gap for entry in axis.entries[4:]] == [0.0, 1 * UM, 0.0]
        system = lens_system(axis, WAVELENGTH)
        assert system.is_afocal and system.magnification == pytest.approx(-4.3, abs=0.01)
        assert "focal point meets that of the 3 Lenses in front" in placement.text


def test_the_telescope_leaves_room_between_what_attracts():
    """How much of the way along the Scene a new Probe is attracted, beside the axis and on it.
    There it meets the focal points of the Lenses, too (0.7% before WP3.16)."""
    project = telescope()
    scene = project.scene
    view = (0.0, 0.0, scene.width, scene.height)
    count = round(scene.width / TELESCOPE_PIXEL)  # [px]
    shares = []
    for y in (45 * UM, scene.height / 2):
        new = NewNodeDrag(project, BuilderItem.PROBE)
        found = [
            new.placed_at((column + 0.4) * TELESCOPE_PIXEL, y, TELESCOPE_PIXEL, view=view).snaps
            for column in range(count)
        ]
        shares.append(sum(map(bool, found)) / count)
    print(f"attracted: {shares[0]:.1%} beside the axis, {shares[1]:.1%} on it")
    assert shares[0] < 0.07 and shares[1] < 0.04


# ============================================
# A POINT SOURCE ON AN AXIS
# ============================================


@TILTS
def test_a_point_source_on_an_axis_sees_all_lenses_on_each_side_together(tilt):
    project = project_with(
        rail(tilt, (25, lens(0, 12)), (3, lens(0, 25)), (35, lens(0, 9))), item(POINT, 2, 2)
    )
    axis = node_at(project, FIRST)
    whole = lens_system(axis, WAVELENGTH)
    pair, last = lens_system(axis, WAVELENGTH, 0, 2), lens_system(axis, WAVELENGTH, 2)
    single = lens_system(axis, WAVELENGTH, 0, 1)
    for along, text in (
        (whole.front_vertex - whole.distance_before, "the 3 Lenses behind"),
        (pair.rear_vertex + pair.distance_behind, "the 2 Lenses in front"),
        (last.front_vertex - last.distance_before, "Lens"),
    ):
        if along < 0:
            continue
        placement, _ = moved(project, SOURCE, at(axis, along + 3 * PIXEL, 2 * PIXEL))
        pose = placement.node.pose
        assert (pose.x, pose.y) == pytest.approx(at(axis, along), **EXACT)
        assert f"focal point of {text}" in placement.text and placement.guide_axis is not None
    # what the first Lens would do alone is of no interest, as the second one is in the way
    alone = single.rear_vertex + single.distance_behind  # [m]
    placement, _ = moved(project, SOURCE, at(axis, alone))
    assert "of Lens 1" not in placement.text


@TILTS
def test_a_probe_on_an_axis_snaps_to_where_all_lenses_together_focus(tilt):
    """The image plane of an objective, and it stands across the axis there."""
    project = project_with(
        rail(tilt, (25, lens(0, 30)), (3, lens(0, 60))),
        item(BuilderItem.PROBE, 2, 2, tilt),
    )
    axis = node_at(project, FIRST)
    whole = lens_system(axis, WAVELENGTH)
    focus = whole.rear_vertex + whole.distance_behind  # [m] along the axis
    placement, _ = moved(project, PROBE, at(axis, focus + 3 * PIXEL, 2 * PIXEL))
    pose = placement.node.pose
    assert (pose.x, pose.y) == pytest.approx(at(axis, focus), **EXACT)
    assert pose.angle == pytest.approx(axis.pose.angle, abs=1e-12)
    assert "focal point of the 2 Lenses in front" in placement.text


@TILTS
def test_a_single_lens_on_an_axis_has_its_dot_too(tilt):
    project = project_with(rail(tilt, (40, lens(0, 20))), item(POINT, 2, 2))
    axis = node_at(project, FIRST)
    dots = [
        mark
        for mark in focal_marks(axis.placed_elements()[0], on_axis(0), WAVELENGTH)
        if mark.kind is MarkKind.EXPECTED_FOCUS
    ]
    for dot in dots:
        placement, _ = moved(project, SOURCE, off((dot.x, dot.y), 1, -2))
        pose = placement.node.pose
        assert (pose.x, pose.y) == pytest.approx((dot.x, dot.y), **EXACT)
        assert "at the expected focus of Lens" in placement.text
        # and with the Source there, the Lens comes back to it
        source = replace(node_at(project, SOURCE), pose=pose)
        other = replace_node(project, SOURCE, source, "").project
        away = slide(other, 0, 43 * UM)[1].project
        assert slide(away, 0, 40 * UM, 2)[0].text.endswith("expected focus on Point Source 1")


def test_a_point_source_behind_another_lens_does_not_attract():
    """The light of a Source in front of the first Lens arrives differently at the second one."""
    second = lens(0, 25)
    before = -focal_points(second, WAVELENGTH)[1].local_x  # [m] from its middle to its focus
    project = project_with(rail(0, (20, lens(0, 60)), (5, second)), item(POINT, 4.5 + 10, 14))
    axis = node_at(project, FIRST)
    centre = 10 * UM + before  # [m] along the axis: its focal point would be on the Source
    gap = centre - 1.5 * UM - 23 * UM
    assert 0 < gap
    assert not any("Point Source" in snap.text for snap in slide(project, 1, gap)[0].snaps)
    alone = replace_node(
        project, FIRST, replace(axis, entries=(replace(axis.entries[1], gap=20 * UM),)), ""
    ).project
    assert "on Point Source 1" in slide(alone, 0, gap + 23 * UM)[0].text


# ============================================
# POSITIONS
# ============================================


def test_the_x_and_the_y_of_other_nodes_attract_on_their_own():
    project = project_with(
        item(BuilderItem.CIRCLE, 30.03, 5.07), item(BuilderItem.PROBE, 61.51, 25.02), item(POINT, 2)
    )
    for (x, y), expected, count, text in (
        ((30.2, 11.0), (30.03, 11.0), 1, "x = 30.03 µm, y = 11 µm, same x as Circle 1"),
        ((50.0, 24.9), (50.0, 25.02), 1, "x = 50 µm, y = 25.02 µm, same y as Probe 1"),
        ((30.2, 24.9), (30.03, 25.02), 2, "same x as Circle 1, same y as Probe 1"),
        ((50.04, 11.04), (50.0, 11.0), 0, "x = 50 µm, y = 11 µm"),
    ):
        placement, edit = moved(project, SOURCE, (x * UM, y * UM))
        pose = node_at(edit.project, SOURCE).pose
        assert (pose.x, pose.y) == pytest.approx((expected[0] * UM, expected[1] * UM), **EXACT)
        assert len(placement.snaps) == count and placement.text.endswith(text)
        if count == 1 and x == 30.2:
            assert pose.x == node_at(project, FIRST).pose.x  # the same bits


@TILTS
def test_on_an_axis_the_place_beside_another_node_attracts(tilt):
    project = project_with(rail(tilt, (10, lens(0, 40))), item(BuilderItem.CIRCLE, 60.03, 21.07))
    axis = node_at(project, FIRST)
    circle = node_at(project, SECOND).pose
    along, _ = axis.pose.to_local(circle.x, circle.y)  # [m]
    middle = along - 1.5 * UM  # [m] the Gap with which the middle of the Lens is there
    placement, edit = slide(project, 0, middle, 4)
    pose = placed(edit.project, on_axis(0)).pose
    assert axis.pose.to_local(pose.x, pose.y)[0] == pytest.approx(along, **EXACT)
    word = {0: "same x as", 180: "same x as", 90: "same y as"}.get(tilt, "beside")
    assert placement.text.endswith(f"{word} Circle 1")
    assert placement.snaps[0].point == (circle.x, circle.y)


def test_with_shift_only_the_way_that_is_left_attracts():
    project = project_with(item(BuilderItem.CIRCLE, 30.03, 5.07), item(POINT, 60.0123, 9.0456))
    placement, _ = moved(project, SOURCE, (30.2 * UM, 9.3 * UM), straight=True)
    assert (placement.node.pose.x, placement.node.pose.y) == (30.03 * UM, 9.0456 * UM)
    placement, _ = moved(project, SOURCE, (60.2 * UM, 5.2 * UM), straight=True)
    assert (placement.node.pose.x, placement.node.pose.y) == (60.0123 * UM, 5.07 * UM)
    # a focal point only if it is on the way
    project = project_with(lens(50, 15, 9.0), item(POINT, 5, 9.0), item(POINT, 5, 9.2))
    mark = marks_of(project)[MarkKind.FOCAL_POINT][0]
    for index, on_it in ((0, True), (1, False)):
        path = replace(SOURCE, index=index)
        start = node_at(project, path).pose
        placement, _ = moved(project, path, (mark[0] + 2 * PIXEL, start.y), straight=True)
        assert (placement.node.pose.x == pytest.approx(mark[0], **EXACT)) is on_it
        assert placement.node.pose.y == start.y


def test_a_dragged_axis_is_attracted_only_across_its_line():
    project = project_with(
        rail(0, (10, lens(0, 20))), item(BuilderItem.GAUSSIAN_BEAM, 30.03, 24.07)
    )
    drag = NodeDrag(project, FIRST, Grip.MOVE, 0.0, 0.0)
    pose = node_at(project, FIRST).pose
    shift = (30.03 * UM - pose.x, 24.07 * UM - pose.y + 3 * PIXEL)
    placement = drag.placed_at(*shift, PIXEL, view=EVERYTHING)
    beam = node_at(project, SOURCE).pose
    assert placement.node.pose.y == beam.y and placement.node.pose.x == 30e-6
    assert placement.text.endswith("same y as Gaussian Beam 1") and len(placement.snaps) == 1
    new = NewNodeDrag(project, BuilderItem.OPTICAL_AXIS)
    placement = new.placed_at(30 * UM, 24.2 * UM, PIXEL, view=EVERYTHING)
    assert placement.node.pose == Pose(0.0, beam.y)
    tilted = replace_node(project, FIRST, rail(20), "").project
    pose = node_at(tilted, FIRST).pose
    placement, _ = moved(tilted, FIRST, (30.1 * UM, 24.1 * UM))
    assert placement.snaps == ()


# ============================================
# WHAT COMES FIRST
# ============================================


def test_the_centre_line_decides_the_height_and_a_focal_point_the_way_along_it():
    centre = new_project(1800).scene.height / 2  # [m]
    project = project_with(item(LENS, 50, centre / UM), item(POINT, 5, 2))
    mark = marks_of(project)[MarkKind.FOCAL_POINT][0]
    placement, _ = moved(project, SOURCE, off(mark, 4, 5))  # together 6.4 px
    assert placement.on_centre_line and placement.node.pose.y == centre
    assert placement.node.pose.x == pytest.approx(mark[0], **EXACT)
    # 3 px beside the line the focal point is out of reach, as the line comes first
    project = project_with(item(LENS, 50, (centre + 3 * PIXEL) / UM), item(POINT, 5, 2))
    mark = marks_of(project)[MarkKind.FOCAL_POINT][0]
    placement, _ = moved(project, SOURCE, mark)
    assert placement.on_centre_line and placement.snaps == ()
    # unless one zooms in
    placement, _ = moved(project, SOURCE, mark, pixel_size=PIXEL / 3)
    assert not placement.on_centre_line and placement.snaps


def test_a_focal_point_wins_over_a_position_that_is_nearer():
    project = project_with(item(LENS, 50, 12), item(POINT, 5, 2))
    mark = marks_of(project)[MarkKind.FOCAL_POINT][0]
    circle = item(BuilderItem.CIRCLE, mark[0] / UM + 3 * PIXEL / UM, 28)
    project = add_node(project, circle).project
    placement, _ = moved(project, SOURCE, off(mark, 3, 0))
    assert placement.node.pose.x == pytest.approx(mark[0], **EXACT)
    placement, _ = moved(project, SOURCE, off(mark, 7, 0))  # it can still be reached
    assert placement.node.pose.x == circle.pose.x


def test_there_is_no_flicker_between_two_targets():
    """Over a whole sweep in tenths of a pixel, each target is there once and without a break, and
    the way back gives the same."""
    project = project_with(item(LENS, 50, 12), item(POINT, 5, 2))
    mark = marks_of(project)[MarkKind.FOCAL_POINT][0]
    for number, offset in enumerate((5, 9, 17), start=1):  # [px]
        name, x = f"Circle {number}", (mark[0] + offset * PIXEL) / UM
        circle = item(BuilderItem.CIRCLE, x, 28, name=name)
        project = add_node(project, circle).project
    pose = node_at(project, SOURCE).pose
    drag = NodeDrag(project, SOURCE, Grip.MOVE, pose.x, pose.y)

    def sweep(tenths):
        return [
            drag.placed_at(*off(mark, tenth / 10, 0), PIXEL, view=EVERYTHING) for tenth in tenths
        ]

    there = sweep(range(-100, 300))
    assert there == sweep(range(299, -101, -1))[::-1]
    names = [each.snaps[0].text if each.snaps else "" for each in there]
    changes = [name for before, name in zip([None, *names], names, strict=False) if name != before]
    assert changes == [
        "same y as Lens 1",
        "at the focal point of Lens 1",
        "same x as Circle 1",
        "same x as Circle 2",
        "same x as Circle 3",
        "same y as Lens 1",
    ]


# ============================================
# WHAT DOESN'T ATTRACT
# ============================================


def test_alt_switches_all_of_it_off():
    project = project_with(
        rail(0, (10, lens(0, 12)), (20, lens(0, 25))), lens(50, 20, 26), item(POINT, 5, 2)
    )
    gap = confocal_gap(project)
    assert slide(project, 1, gap, 2)[0].snaps
    placement, edit = slide(project, 1, gap, 2, exact=True)
    assert placement.snaps == ()
    assert node_at(edit.project, FIRST).entries[1].gap == pytest.approx(gap + 2 * PIXEL, **EXACT)
    mark = marks_of(project)[MarkKind.FOCAL_POINT][0]
    assert moved(project, SOURCE, off(mark, 2, 2))[0].snaps
    placement, _ = moved(project, SOURCE, off(mark, 2, 2), exact=True)
    assert placement.snaps == ()
    pose = placement.node.pose
    assert (pose.x, pose.y) == pytest.approx(off(mark, 2, 2), **EXACT)


def test_what_is_switched_off_does_not_attract():
    project = project_with(item(LENS, 50, 12), item(POINT, 5, 2))
    mark = marks_of(project)[MarkKind.FOCAL_POINT][0]
    dark = switch_node(project, FIRST).project
    for target in (off(mark, 1, 1), (50 * UM + PIXEL, 2 * UM)):
        assert moved(project, SOURCE, target)[0].snaps
        assert moved(dark, SOURCE, target)[0].snaps == ()
    # but a Source that is off itself can be put in its place
    assert moved(switch_node(project, SOURCE).project, SOURCE, off(mark, 1, 1))[0].snaps
    axis = project_with(rail(0, (10, lens(0, 12)), (20, lens(0, 25))))
    gap = confocal_gap(axis)
    assert slide(axis, 1, gap)[0].snaps
    for path in (FIRST, on_axis(0), on_axis(1)):
        assert slide(switch_node(axis, path).project, 1, gap)[0].snaps == ()


def test_what_is_outside_the_view_does_not_attract():
    project = project_with(item(BuilderItem.CIRCLE, 30.03, 5.0), item(LENS, 50, 12), item(POINT, 5))
    above = (30.2 * UM, 25 * UM)
    assert moved(project, SOURCE, above)[0].snaps
    placement, _ = moved(project, SOURCE, above, view=(0.0, 6 * UM, 99 * UM, 33 * UM))
    assert placement.snaps == () and placement.node.pose.x == pytest.approx(30.2 * UM, **EXACT)
    mark = marks_of(project)[MarkKind.FOCAL_POINT][0]
    view = (mark[0] + 1 * PIXEL, 0.0, 99 * UM, 33 * UM)
    placement, _ = moved(project, SOURCE, off(mark, 2, 0), view=view)
    assert [snap.kind for snap in placement.snaps] == [Attraction.POSITION]  # its y


def test_a_node_does_not_attract_itself_or_what_moves_along():
    project = project_with(item(LENS, 50.03, 12.04))
    placement, _ = moved(project, FIRST, (50.05 * UM, 20 * UM))
    assert placement.snaps == () and placement.node.pose.x == pytest.approx(50 * UM, **EXACT)
    # an axis takes its Lens along
    project = project_with(rail(0, (10, lens(0, 12))))
    pose = node_at(project, FIRST).pose
    assert moved(project, FIRST, (pose.x + 1 * UM, pose.y + 0.1 * UM))[0].snaps == ()
    # those behind move along with Shift, and those on the axis have no place in common
    project = project_with(rail(0, (10, lens(0, 12)), (20, lens(0, 25)), (10, lens(0, 25))))
    for shift in (False, True):
        for gap in range(12, 30, 2):
            for snap in slide(project, 1, gap * UM, straight=shift)[0].snaps:
                assert snap.kind is Attraction.FOCAL_POINT
    # off its axis, the elements that stay are nodes like all others
    pose = placed(project, on_axis(0)).pose
    placement, _ = moved(project, on_axis(1), (pose.x + 2 * PIXEL, pose.y + 12 * UM))
    assert placement.text.startswith("Detached: ") and placement.text.endswith("same x as Lens 1")


def test_a_place_without_room_does_not_attract():
    """The focal points would meet where another Lens is in the way: the drag ends at its
    neighbour as always."""
    project = project_with(rail(0, (10, lens(0, 12)), (5, lens(0, 25)), (1, lens(0, 25))))
    axis = node_at(project, FIRST)
    gap = lens_system(axis, WAVELENGTH, 0, 1).distance_behind + (
        lens_system(axis, WAVELENGTH, 1, 2).distance_before
    )
    assert gap > 6 * UM
    placement, edit = slide(project, 1, gap)
    assert placement.snaps == () and "behind = 0 µm (limit)" in placement.text
    assert node_at(edit.project, FIRST).entries[1].gap == pytest.approx(6 * UM, **EXACT)
    # a Lens that is being attached would push the next one back
    small = project_with(rail(0, (10, lens(0, 12)), (gap / UM - 1, lens(0, 25))), lens(50, 25, 28))
    axis = node_at(small, FIRST)
    front = lens_system(axis, WAVELENGTH, 0, 1)
    along = front.rear_vertex + gap + 1.5 * UM  # [m] of its middle
    placement, _ = moved(small, SECOND, at(axis, along))
    assert placement.snaps == ()


def test_a_mirror_among_the_lenses_leaves_no_common_focus():
    mirror = item(BuilderItem.CONCAVE_MIRROR, 0)
    project = project_with(rail(0, (10, mirror), (20, lens(0, 25)), (10, lens(0, 25))))
    for gap in range(1, 30):
        assert slide(project, 1, gap * UM)[0].snaps == () or "Mirror" not in (
            slide(project, 1, gap * UM)[0].text
        )
    # a mirror behind a Lens sends parallel light back
    project = project_with(rail(0, (5, lens(0, 12)), (20, mirror)))
    front = lens_system(node_at(project, FIRST), WAVELENGTH, 0, 1)
    gap = front.distance_behind + focal_points(mirror, WAVELENGTH)[0].distance
    placement, edit = slide(project, 1, gap, 3)
    assert "focal point meets that of Lens" in placement.text
    assert node_at(edit.project, FIRST).entries[1].gap == pytest.approx(gap, **EXACT)


def test_the_reach_follows_the_zoom():
    project = project_with(item(BuilderItem.CIRCLE, 30.03, 5.0), item(POINT, 5, 25))
    for pixel_size in (PIXEL, PIXEL / 10):
        for pixels, near in ((0.95 * REACH, True), (1.05 * REACH, False)):
            target = (30.03 * UM + pixels * pixel_size, 25 * UM)
            placement, _ = moved(project, SOURCE, target, pixel_size=pixel_size)
            assert bool(placement.snaps) is near


# ============================================
# WHERE TWO OPTICAL AXES CROSS (WP3.19)
# ============================================


def folded(tilt=0.0, turned=-90.0) -> tuple[Project, tuple[float, float]]:
    """An axis with a Lens, a second one that crosses it 40 µm behind its origin and has a Lens
    20 µm before the crossing, and the crossing [m]."""
    first = rail(tilt, (10, lens(0, 12)))
    crossing = at(first, 40 * UM)
    angle = first.pose.angle + math.radians(turned)
    x, y = (crossing[0] - 30.0 * UM * math.cos(angle), crossing[1] - 30.0 * UM * math.sin(angle))
    second = replace(rail(0, (8, lens(0, 15))), name="Eyepiece", pose=Pose(x, y, angle))
    return project_with(first, second), crossing


def common_foci(project, path) -> list[tuple[float, float]]:
    """The crosshairs of an attached element [m]."""
    return [
        (mark.x, mark.y)
        for mark in focal_marks(placed(project, path), path, WAVELENGTH)
        if mark.kind in (MarkKind.FOCAL_POINT, MarkKind.VIRTUAL_FOCAL_POINT)
    ]


def slide_focus_to(project, path, point, pixels=0.0, **options):
    """A drag that would bring the nearer crosshair of an attached element so many px beside a
    point [m] of its axis."""
    axis = node_at(project, replace(path, attached_index=None))
    pose = placed(project, path).pose
    goal, _ = axis.pose.to_local(*point)  # [m]
    way = min(
        (goal - axis.pose.to_local(*focus)[0] for focus in common_foci(project, path)), key=abs
    )
    target = replace(axis.pose, x=pose.x, y=pose.y).to_scene(way + pixels * PIXEL, 0.0)
    return moved(project, path, target, **options)


@TILTS
@pytest.mark.parametrize("turned", [-90.0, 90.0, 50.0])
@pytest.mark.parametrize("shift", [False, True])
def test_a_focal_point_snaps_to_where_two_axes_cross(tilt, turned, shift):
    project, crossing = folded(tilt, turned)
    for path, name in ((on_axis(0), "Eyepiece"), (replace(SECOND, attached_index=0), "Rail")):
        for pixels in (-5.9, 0.3, 5.9):
            placement, edit = slide_focus_to(project, path, crossing, pixels, straight=shift)
            assert [snap.kind for snap in placement.snaps] == [Attraction.CROSSING]
            assert f"focal point at the crossing with {name}" in placement.text
            assert placement.snaps[0].point == pytest.approx(crossing, **EXACT)
            nearest = min(math.dist(focus, crossing) for focus in common_foci(edit.project, path))
            assert nearest < 1e-12
        placement, _ = slide_focus_to(project, path, crossing, 6.5, straight=shift)
        assert Attraction.CROSSING not in [snap.kind for snap in placement.snaps]


def test_what_stands_on_the_line_snaps_to_the_crossing():
    project, crossing = folded()
    for kind in (POINT, BuilderItem.LINE_SOURCE, BuilderItem.PROBE):
        new = NewNodeDrag(project, kind)
        placement = new.placed_at(*off(crossing, 4, 3), PIXEL, view=EVERYTHING)
        assert "at the crossing with" in placement.text
        pose = placement.node.pose
        assert (pose.x, pose.y) == pytest.approx(crossing, **EXACT)


def test_crossings_that_do_not_attract():
    project, crossing = folded()
    eyepiece = replace(SECOND, attached_index=0)

    def kinds(changed, **options):
        placement, _ = slide_focus_to(changed, eyepiece, crossing, 2, **options)
        return [snap.kind for snap in placement.snaps]

    assert kinds(project) == [Attraction.CROSSING]
    assert kinds(project, exact=True) == []
    assert Attraction.CROSSING not in kinds(switch_node(project, FIRST).project)
    assert Attraction.CROSSING not in kinds(project, view=(-1.0, crossing[1] + 1 * UM, 1.0, 1.0))
    # an axis begins at its origin
    late = replace(node_at(project, FIRST), pose=Pose(crossing[0] + 1 * UM, crossing[1], 0.0))
    assert Attraction.CROSSING not in kinds(replace_node(project, FIRST, late, "").project)
    # parallel ones never cross
    beside = replace(node_at(project, FIRST), pose=node_at(project, SECOND).pose)
    assert Attraction.CROSSING not in kinds(replace_node(project, FIRST, beside, "").project)
    # another Lens between the dragged one and the crossing
    axis = node_at(project, SECOND)
    more = replace(
        axis,
        entries=(*axis.entries, AxisEntry(gap=4 * UM, element=replace(lens(0, 30), pose=None))),
    )
    assert Attraction.CROSSING not in kinds(replace_node(project, SECOND, more, "").project)
