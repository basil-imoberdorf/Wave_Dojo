"""Docking on an Optical Axis and the focal marks of cemented groups, without Qt (SPEC §6, WP3.18):
where a sign stands and which one, what contact attracts, and whose focal points show.
"""

import math
from dataclasses import replace

import pytest

from wave_dojo.app import (
    BuilderItem,
    ContactKind,
    Grip,
    MarkKind,
    NewNodeDrag,
    NodeDrag,
    NodeGroup,
    NodePath,
    add_node,
    axis_contacts,
    builder_node,
    derived_values,
    focal_marks,
    lens_groups,
    lens_system,
    new_project,
    node_at,
    overlap_texts,
    placed_signs,
    replace_node,
    scene_contacts,
    selected_focal_marks,
    switch_node,
)
from wave_dojo.app.contacts import common_name
from wave_dojo.app.node_dragging import handles
from wave_dojo.app.snapping import Attraction, Attractor, Snap, ranked
from wave_dojo.model import (
    AxisEntry,
    BasicShape,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    Lens,
    LibraryMaterial,
    OpticalAxis,
    Polygon,
    Pose,
    Rectangle,
)
from wave_dojo.raster import overlap_places, rasterize

UM = 1e-6  # [m]
PIXEL = 0.055 * UM  # [m per px]
EVERYTHING = (-1.0, -1.0, 1.0, 1.0)  # [m] a view that shows it all
AXIS = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
GLASS = CustomIndexMaterial(refractive_index=1.5)
TILTS = pytest.mark.parametrize("tilt", [0.0, 30.0, 180.0, 90.0])  # [°] of the axis
CEMENTED, MISMATCHED, OVERLAPPING = (
    ContactKind.CEMENTED,
    ContactKind.MISMATCHED,
    ContactKind.OVERLAPPING,
)


def on_axis(index):
    return replace(AXIS, attached_index=index)


def lens(radius_1, radius_2, name="Lens", thickness=4, aperture=10, **changes) -> Lens:
    """Radii and sizes in µm."""
    return Lens(
        name=name,
        radius_1=radius_1 * UM,
        radius_2=radius_2 * UM,
        centre_thickness=thickness * UM,
        clear_aperture=aperture * UM,
        material=GLASS,
        **changes,
    )


def rail(*entries, tilt=0.0, **changes):
    """A new Project with an axis at an angle [°] through the middle of the Scene, with (Gap [µm],
    element) on it."""
    angle = math.radians(tilt)
    x, y = 49.5 - 14 * math.cos(angle), 16.6 - 14 * math.sin(angle)
    axis = OpticalAxis(
        name="Rail",
        pose=Pose(x * UM, y * UM, angle),
        entries=tuple(AxisEntry(gap=gap * UM, element=each) for gap, each in entries),
        **changes,
    )
    return add_node(new_project(1800), axis).project


def user_telescope():
    """The seven Lenses that the user put together by hand on 2026-12-23. The fifth misses the
    fourth by 0.34 µm."""
    zk7, fluoride, flint, crown = (
        LibraryMaterial(name=name) for name in ("N-ZK7", "S-FPL53", "F2", "N-BK7")
    )
    entries = []
    for number, (gap, radius_1, radius_2, thickness, aperture, material) in enumerate(
        (
            (43.1, 120, 63.43, 2.857, 41, zk7),
            (0, 63.43, -138.86, 5.429, 41, fluoride),
            (0, -138.86, -537.14, 2.857, 41, zk7),
            (330.04, math.inf, 55, 2.5, 36, flint),
            (0.34, 55, -55, 9, 36, crown),
            (1, 55, -55, 9, 36, crown),
            (0, -55, math.inf, 2.5, 36, flint),
        ),
        start=1,
    ):
        element = lens(radius_1, radius_2, f"Lens {number}", thickness, aperture)
        entries.append(AxisEntry(gap=gap * UM, element=replace(element, material=material)))
    project = new_project(1800)
    scene = replace(
        project.scene,
        width=462 * UM,
        height=60 * UM,
        design_wavelength=450e-9,
        cell_size=45e-9,
        optical_elements=(OpticalAxis(pose=Pose(8 * UM, 30 * UM), entries=tuple(entries)),),
    )
    return replace(project, scene=scene)


def slide(project, index, gap, pixels=0.0, pixel_size=PIXEL, **options):
    """(Placement, axis after the Edit) of a drag that would leave this Gap [m] in front, and so
    many px more."""
    axis = node_at(project, AXIS)
    pose = axis.placed_elements()[index].pose
    way = gap - axis.entries[index].gap + pixels * pixel_size  # [m]
    drag = NodeDrag(project, on_axis(index), Grip.MOVE, pose.x, pose.y)
    target = replace(axis.pose, x=pose.x, y=pose.y).to_scene(way, 0.0)
    placement = drag.placed_at(*target, pixel_size, view=EVERYTHING, **options)
    return placement, node_at(drag.edit(placement).project, AXIS)


def signs(contacts):
    """(index of the front one, kind, whether the drag decides it) of each."""
    return [(each.path.attached_index, each.kind, each.is_new) for each in contacts]


# ============================================
# THE SIGNS OF A SCENE
# ============================================


def test_the_users_telescope_has_one_open_edge():
    project = user_telescope()
    assert signs(scene_contacts(project.scene)) == [
        (0, CEMENTED, False),
        (1, CEMENTED, False),
        (5, CEMENTED, False),
    ]
    pixel_size = 0.26 * UM  # [m per px] the whole Scene in the view
    for pixels in (-4, 0, 4):
        placement, axis = slide(project, 4, 0.0, pixels, pixel_size, straight=True)
        assert axis.entries[4].gap == 0.0  # exactly
        assert [entry.gap for entry in axis.entries[5:]] == [1 * UM, 0.0]
        assert (3, CEMENTED, True) in signs(placement.contacts)
        assert len(placement.contacts) == 4  # the others are still there
        assert "cemented to Lens 4" in placement.text
    names = [group.name for group in lens_groups(axis, 450e-9)]
    assert names == ["Lens 1–3", "Lens 4–5", "Lens 6–7"]
    placement, axis = slide(project, 4, 0.0, 6.5, pixel_size, straight=True)
    assert axis.entries[4].gap > 1 * UM and not any(each.is_new for each in placement.contacts)


@TILTS
@pytest.mark.parametrize(
    ("gap", "radius", "expected"),
    [
        (0.0, -25.0, [(0, CEMENTED, False)]),
        (0.001, -25.0, [(0, CEMENTED, False)]),  # counts as none, for the grid too
        (0.0, 30.0, [(0, MISMATCHED, False)]),
        (0.002, -25.0, []),  # nearly, but it isn't
        (5.0, -25.0, []),
    ],
)
def test_the_sign_of_two_lenses(tilt, gap, radius, expected):
    project = rail((5, lens(30, -25)), (gap, lens(radius, 40)), tilt=tilt)
    contacts = scene_contacts(project.scene)
    assert signs(contacts) == expected
    axis = node_at(project, AXIS)
    for contact in contacts:
        along, across = axis.pose.to_local(*contact.sign_point(PIXEL))  # [m]
        height = 28 * PIXEL  # [m]
        sag = -height * height / (2 * 25 * UM)  # [m] of the common surface, nearly
        assert across == pytest.approx(-height, rel=0, abs=1e-15)
        if contact.kind is CEMENTED:
            assert along == pytest.approx(9 * UM + sag, rel=0, abs=2e-9)
        small = axis.pose.to_local(*contact.sign_point(1 * UM))  # zoomed out it stays on the edge
        assert small[1] == pytest.approx(-0.45 * 5 * UM, rel=0, abs=1e-15)


def test_signs_in_a_thin_lens_make_room_for_each_other():
    project = rail(*((5 * (not i), lens(30 * (-1) ** i, -30 * (-1) ** i)) for i in range(4)))
    contacts, axis = scene_contacts(project.scene), node_at(project, AXIS)

    def sides(pixel_size):
        """Of each sign: whether it is above the axis."""
        signs = placed_signs(contacts, pixel_size)
        return [axis.pose.to_local(x, y)[1] > 0 for _, x, y in signs]

    assert sides(0.05 * UM) == [False] * 3  # 80 px of glass between two of them
    assert sides(0.3 * UM) == [False, True, False]  # 13 px
    assert sides(1 * UM) == []  # the Lenses reach only 5 px from the axis


def test_what_is_switched_off_touches_nothing():
    project = rail((5, lens(30, -25)), (0, lens(-25, 40)), (0, lens(40, 60)))
    assert len(scene_contacts(project.scene)) == 2
    middle = switch_node(project, on_axis(1)).project
    assert scene_contacts(middle.scene) == ()
    assert scene_contacts(switch_node(project, AXIS).project.scene) == ()
    # dragged itself, or toward one that is off: it stops, but docks nowhere
    for index in (1, 2):
        placement, axis = slide(middle, index, 0.0, -20)
        assert axis.entries[index].gap == 0.0 and "(limit)" in placement.text
        assert placement.contacts == () and "cemented" not in placement.text


def test_nothing_is_cemented_to_a_grating():
    """Its front looks like a rectangle's, but between the bars it is open."""
    plate = BasicShape(geometry=Rectangle(width=4 * UM, height=10 * UM), material=GLASS)
    grating = BasicShape(
        geometry=DiffractionGrating(
            spacing=1 * UM, slit_width=0.5 * UM, slit_count=9, thickness=1 * UM
        ),
        material=GLASS,
    )
    project = rail((5, plate), (0, grating), (0, plate))
    assert [each.kind for each in scene_contacts(project.scene)] == [MISMATCHED, MISMATCHED]


def test_shapes_and_mirrors_have_signs_too():
    plate = BasicShape(geometry=Rectangle(width=4 * UM, height=10 * UM), material=GLASS)
    prism = BasicShape(
        geometry=Polygon(vertices=((0.0, 0.0), (5 * UM, -4 * UM), (5 * UM, 4 * UM))),
        material=GLASS,
    )
    mirror = CurvedMirror(radius=-40 * UM, clear_aperture=10 * UM, thickness=2 * UM)
    project = rail((5, lens(30, math.inf)), (0, plate), (0, prism), (0, mirror))
    kinds = [each.kind for each in scene_contacts(project.scene)]
    assert kinds == [CEMENTED, MISMATCHED, MISMATCHED]
    for contact in scene_contacts(project.scene):
        assert all(map(math.isfinite, contact.sign_point(PIXEL)))


# ============================================
# DURING A DRAG
# ============================================


@TILTS
@pytest.mark.parametrize("shift", [False, True])
@pytest.mark.parametrize(
    ("radius", "kind", "words"),
    [
        (-25.0, CEMENTED, "cemented to Front"),
        (30.0, MISMATCHED, "touches Front, but the surfaces don't match"),
        (-12.0, OVERLAPPING, "collides with Front"),
    ],
)
def test_the_drag_says_what_letting_go_would_do(tilt, shift, radius, kind, words):
    project = rail(
        (3, lens(30, -25, "Front")),
        (4, lens(radius, 40, "Dragged")),
        (5, lens(50, -50, "Last")),
        tilt=tilt,
    )
    for pixels in (-9, -3, 0, 5):
        placement, axis = slide(project, 1, 0.0, pixels, straight=shift)
        assert axis.entries[1].gap == 0.0
        assert signs(placement.contacts) == [(0, kind, True)]
        assert placement.text.endswith(words)
        # the same as the grid says after the release
        after = replace(project.scene, optical_elements=(axis,))
        assert bool(rasterize(after).overlaps) == (kind is OVERLAPPING)
    if shift:
        assert axis.entries[2].gap == 5 * UM
    placement, axis = slide(project, 1, 1 * UM, straight=shift)
    assert signs(placement.contacts) == [] and axis.entries[1].gap == pytest.approx(1 * UM)


def test_rims_can_collide_across_a_gap():
    """A strongly hollow surface in front of a flat one: the vertices are 0.4 µm apart, the rims
    reach 1.1 µm too far."""
    project = rail((5, lens(60, 9, "Hollow", 3, 10)), (6, lens(math.inf, -40, "Flat")))
    placement, axis = slide(project, 1, 0.4 * UM, exact=True)
    assert axis.entries[1].gap == pytest.approx(0.4 * UM)
    assert signs(placement.contacts) == [(0, OVERLAPPING, True)]
    assert placement.text.endswith("collides with Hollow")
    after = replace(project, scene=replace(project.scene, optical_elements=(axis,)))
    (sentence,) = overlap_texts(after, overlap_places(after.scene))
    assert "Hollow" in sentence and "Flat" in sentence


@TILTS
def test_contact_attracts_at_both_ends_and_alt_switches_it_off(tilt):
    first, last = lens(30, -25, "First"), lens(40, 60, "Last")
    project = rail((3, first), (4, lens(-25, 40, "Middle")), (4, last), tilt=tilt)
    for pixels in (-5.5, 5.5):
        placement, axis = slide(project, 1, 8 * UM, pixels)
        assert axis.entries[2].gap == 0.0 and axis.entries[1].gap == pytest.approx(8 * UM)
        assert signs(placement.contacts) == [(1, CEMENTED, True)]
        _, axis = slide(project, 1, 0.0, 5.5)
        assert axis.entries[1].gap == 0.0
    placement, axis = slide(project, 1, 0.0, 3, exact=True)
    assert axis.entries[1].gap == pytest.approx(3 * PIXEL, rel=1e-9)
    assert placement.contacts == () and placement.snaps == ()


@TILTS
def test_what_is_dropped_or_attached_docks_as_well(tilt):
    project = rail((12, lens(30, math.inf, "First")), tilt=tilt)
    axis = node_at(project, AXIS)
    new = NewNodeDrag(project, BuilderItem.RECTANGLE)
    half = builder_node(BuilderItem.RECTANGLE, project.scene, 0, 0).geometry.width / 2  # [m]
    for pixels in (-5, 5):
        point = axis.pose.to_scene(16 * UM + half + pixels * PIXEL, 3 * PIXEL)
        placement = new.placed_at(*point, PIXEL, view=EVERYTHING)
        assert signs(placement.contacts) == [(0, CEMENTED, True)]
        assert node_at(new.edit(placement).project, AXIS).entries[1].gap == 0.0
    point = axis.pose.to_scene(12 * UM - half - 4 * PIXEL, 3 * PIXEL)  # in front of it
    placement = new.placed_at(*point, PIXEL, view=EVERYTHING)
    assert node_at(new.edit(placement).project, AXIS).entries[1].gap == 0.0
    assert signs(placement.contacts) == [(0, MISMATCHED, True)]


def test_the_signs_go_with_what_makes_room():
    """A new element pushes two cemented Lenses back: they keep their sign, which moves along."""
    project = rail((3, lens(30, -25)), (1, lens(math.inf, -30)), (0, lens(-30, 60)))
    axis = node_at(project, AXIS)
    new = NewNodeDrag(project, BuilderItem.RECTANGLE)
    placement = new.placed_at(*axis.pose.to_scene(7.8 * UM, 0.0), PIXEL, view=EVERYTHING)
    assert placement.others
    assert signs(placement.contacts) == [
        (0, MISMATCHED, True),
        (1, CEMENTED, True),
        (2, CEMENTED, False),
    ]


def test_an_element_that_leaves_takes_its_signs_along():
    project = rail(*((3 * (not i), lens(30 * (-1) ** i, -30 * (-1) ** i)) for i in range(4)))
    assert len(scene_contacts(project.scene)) == 3
    pose = node_at(project, AXIS).placed_elements()[0].pose
    drag = NodeDrag(project, on_axis(0), Grip.MOVE, pose.x, pose.y)
    placement = drag.placed_at(pose.x, pose.y + 5 * UM, PIXEL, view=EVERYTHING)
    assert placement.axis_place is None
    assert signs(placement.contacts) == [(0, CEMENTED, False), (1, CEMENTED, False)]


def test_bending_a_surface_until_it_matches():
    """While a size is dragged, the signs say the same."""
    project = rail((3, lens(30, -25, "Front")), (0, lens(-26, 40, "Rear")))
    path, view = on_axis(1), (30 * UM, 5 * UM, 60 * UM, 30 * UM)
    _, shape_handles = handles(project, path, view, PIXEL)
    handle = next(each for each in shape_handles if each.quantity == "radius_1")
    drag = NodeDrag(project, path, handle, handle.x, handle.y)
    found = set()
    for pixels in range(-12, 13):
        placement = drag.placed_at(handle.x + pixels * PIXEL, handle.y, PIXEL)
        (contact,) = placement.contacts
        assert contact.is_new
        found.add(contact.kind)
    assert OVERLAPPING in found and MISMATCHED in found


def test_the_nearer_one_of_contact_and_focal_point_wins():
    def attractor(kind, distance):
        return Attractor(distance=distance, place=0.0, snap=Snap(kind=kind, point=(0, 0), text=""))

    contact, focus, position = (
        attractor(kind, distance)
        for kind, distance in (
            (Attraction.CONTACT, 3.0),
            (Attraction.FOCAL_POINT, 2.0),
            (Attraction.POSITION, 1.0),
        )
    )
    assert ranked([position, contact, focus], 6.0) == [focus, contact, position]
    assert ranked([position, contact, replace(focus, distance=4.0)], 6.0)[0] is contact


def test_contact_and_focus_can_both_be_reached():
    """The focal points meet 4 px behind the place where the Lenses touch."""
    front = lens(30, -30, "Front")
    rear = lens(math.inf, 20, "Rear", 2)  # diverging: its virtual focal point goes there
    system = lens_system(node_at(rail((3, front), (0, rear)), AXIS), 550e-9, 0, 1)
    low, high = 8.0, 30.0  # [µm] a stronger one has to be closer to the focus
    for _ in range(60):
        radius = (low + high) / 2
        alone = lens_system(node_at(rail((3, lens(math.inf, radius, "Rear", 2))), AXIS), 550e-9)
        gap = system.distance_behind + alone.distance_before
        low, high = (low, radius) if gap < 4 * PIXEL else (radius, high)
    assert gap == pytest.approx(4 * PIXEL)
    rear = lens(math.inf, radius, "Rear", 2)
    project = rail((3, front), (10, rear))
    gaps = {}
    for pixels in (-7, -1, 1, 1.9, 2.1, 5, 9):
        placement, axis = slide(project, 1, 0.0, pixels)
        gaps[pixels] = axis.entries[1].gap
    assert [gaps[each] for each in (-7, -1, 1, 1.9)] == [0.0] * 4
    assert [gaps[each] for each in (2.1, 5, 9)] == pytest.approx([gap] * 3, rel=0, abs=1e-12)


# ============================================
# WHOSE FOCAL POINTS
# ============================================


def places(system):
    """Where a system focuses, along the axis from its origin [m]."""
    return (
        system.rear_vertex + system.distance_behind,
        system.front_vertex - system.distance_before,
    )


@TILTS
def test_the_members_of_a_group_show_the_marks_of_the_group(tilt):
    project = rail(
        (3, lens(30, -25, "Lens 1")),
        (0, lens(-25, 60, "Lens 2", 2)),
        (6, lens(40, -40, "Lens 3")),
        tilt=tilt,
    )
    axis, wavelength = node_at(project, AXIS), project.scene.design_wavelength
    expected = [
        axis.pose.to_scene(place, 0.0) for place in places(lens_system(axis, wavelength, 0, 2))
    ]
    for index in (0, 1):
        marks = selected_focal_marks(project.scene, on_axis(index))
        assert [(mark.x, mark.y) for mark in marks] == [
            pytest.approx(point, rel=0, abs=1e-12) for point in expected
        ]
        assert {mark.owner for mark in marks} == {"Lens 1–2"}
        assert all(mark.label.startswith("Lens 1–2") and mark.group is None for mark in marks)
    alone = selected_focal_marks(project.scene, on_axis(2))
    assert len(alone) == 4 and all(mark.label == "" for mark in alone)
    # no longer cemented: each has its own
    apart = replace(axis, entries=(axis.entries[0], replace(axis.entries[1], gap=1 * UM)))
    scene = replace_node(project, AXIS, apart).project.scene
    assert {mark.owner for mark in selected_focal_marks(scene, on_axis(0))} == {"Lens 1"}


def test_a_selected_axis_shows_whose_every_mark_is():
    project = user_telescope()
    axis, wavelength = node_at(project, AXIS), project.scene.design_wavelength
    marks = selected_focal_marks(project.scene, AXIS)
    # afocal: nothing in common. Five parts with two each, and no dots
    owners = ["Lens 1–3", "Lens 4", "Lens 5", "Lens 6–7"]
    assert [mark.owner for mark in marks] == [owner for owner in owners for _ in range(2)]
    assert [mark.group for mark in marks[::2]] == [0, 1, 2, 3]
    assert [mark.members for mark in marks[::2]] == [(0, 1, 2), (3,), (4,), (5, 6)]
    assert all(mark.is_labelled for mark in marks)
    assert MarkKind.EXPECTED_FOCUS not in {mark.kind for mark in marks}
    virtual = [mark for mark in marks if mark.kind is MarkKind.VIRTUAL_FOCAL_POINT]
    assert {mark.label for mark in virtual} == {"Lens 4, virtual"}
    assert all("no dot" in mark.text for mark in virtual)
    for number, (first, end) in enumerate(((0, 3), (3, 4), (4, 5), (5, 7))):
        expected = places(lens_system(axis, wavelength, first, end))
        found = [mark.x - axis.pose.x for mark in marks[2 * number : 2 * number + 2]]
        assert found == pytest.approx(expected, rel=0, abs=1e-12)


def test_the_common_focal_points_come_first_and_belong_to_all():
    mirror = CurvedMirror(name="M", radius=-40 * UM, clear_aperture=10 * UM, thickness=2 * UM)
    two = [(3, lens(30, -30, "A")), (20, lens(40, -40, "B"))]
    marks = selected_focal_marks(rail(*two).scene, AXIS)
    assert [(mark.owner, mark.group) for mark in marks[::2]] == [
        ("all 2 Lenses", None),
        ("A", 0),
        ("B", 1),
    ]
    # something else than a Lens: nothing in common, but each has its own
    marks = selected_focal_marks(rail(*two, (30, mirror)).scene, AXIS)
    assert [(mark.owner, mark.group) for mark in marks] == [
        ("A", 0),
        ("A", 0),
        ("B", 1),
        ("B", 1),
        ("M", 2),
    ]
    # a single one: its focal points are the common ones, and show once
    marks = selected_focal_marks(rail(two[0]).scene, AXIS)
    assert [(mark.owner, mark.group) for mark in marks] == [("A", None)] * 2


def test_short_names_for_groups():
    assert common_name(["Lens 4"]) == "Lens 4"
    assert common_name(["Lens 4", "Lens 5"]) == "Lens 4–5"
    assert common_name(["Lens 9", "Lens 10", "Lens 11"]) == "Lens 9–11"
    assert common_name(["Lens 3", "Lens 1"]) == "Lens 3 + Lens 1"
    assert common_name(["Crown", "Flint"]) == "Crown + Flint"
    assert common_name(["Front", "Middle", "Rear"]) == "Front to Rear"


def test_the_panel_names_the_group():
    project = user_telescope()
    values = {value.label: value.text for value in derived_values(project, on_axis(1), "").values}
    assert values["Cemented group"] == "Lens 1, Lens 2, Lens 3"
    assert values["Focal length (group)"] == "279.4 µm"
    assert "Expected focus, light from the front" not in values
    assert "Focal length of this Lens alone" in values
    calculated = derived_values(project, on_axis(1), "")
    assert any("whole group" in note for note in calculated.notes)
    values = {value.label: value.text for value in derived_values(project, on_axis(4), "").values}
    assert "Cemented group" not in values and "Focal length" in values


# ============================================
# WHERE FOCAL POINTS MEET
# ============================================


def met(placement):
    """The marks at the ring of a placement, within 10⁻¹² m."""
    (ring,) = [snap.point for snap in placement.snaps if snap.kind is Attraction.FOCAL_POINT]
    return [mark for mark in placement.marks if math.dist((mark.x, mark.y), ring) < 1e-12]


@TILTS
@pytest.mark.parametrize("shift", [False, True])
def test_two_marks_lie_on_each_other_in_the_ring(tilt, shift):
    project = rail((3, lens(30, -30, "A", 3)), (0, lens(-30, 200, "B", 2)), tilt=tilt)
    axis, wavelength = node_at(project, AXIS), project.scene.design_wavelength
    front = lens_system(axis, wavelength)
    entries = (*axis.entries, AxisEntry(gap=30 * UM, element=lens(40, -40, "C")))
    project = replace_node(project, AXIS, replace(axis, entries=entries)).project
    rear = lens_system(node_at(project, AXIS), wavelength, 2)
    gap = front.distance_behind + rear.distance_before  # [m]
    for pixels in (-5, 0.3, 5):
        placement, _ = slide(project, 2, gap, pixels, straight=shift)
        marks = met(placement)
        assert {mark.owner for mark in marks} == {"2 Lenses in front", "C"}
        assert {mark.group for mark in marks} == {0, None}
    # they are there before they meet
    placement, _ = slide(project, 2, gap, 40, straight=shift)
    assert not placement.snaps
    assert {mark.owner for mark in placement.marks} == {"2 Lenses in front", "C"}


def test_the_eyepiece_shows_the_marks_of_all_that_is_dragged():
    project = user_telescope()
    axis, wavelength = node_at(project, AXIS), project.scene.design_wavelength
    front, rear = lens_system(axis, wavelength, 0, 3), lens_system(axis, wavelength, 3)
    gap = front.distance_behind + rear.distance_before  # [m]
    placement, _ = slide(project, 3, gap, 3, 0.26 * UM, straight=True)
    assert {mark.label for mark in met(placement)} == {"3 Lenses in front", "4 dragged Lenses"}


def test_a_probe_in_a_common_focus_shows_whose_it_is():
    """The axis isn't selected then, so its marks don't show otherwise."""
    project = rail((3, lens(30, -30, "A")), (3, lens(30, -30, "B")))
    axis = node_at(project, AXIS)
    place, _ = places(lens_system(axis, project.scene.design_wavelength))
    x, y = axis.pose.to_scene(place, 0.0)
    new = NewNodeDrag(project, BuilderItem.PROBE)
    placement = new.placed_at(x + 3 * PIXEL, y, PIXEL, view=EVERYTHING)
    (mark,) = met(placement)
    assert mark.label == "2 Lenses in front"


def test_the_axis_as_a_whole_keeps_its_signs_and_marks():
    axis = node_at(user_telescope(), AXIS)
    assert len(axis_contacts(axis, AXIS, 450e-9)) == 3
    assert len(focal_marks(axis, AXIS, 450e-9)) == 8
