"""Moving and rotating nodes without Qt (SPEC §6, WP2.7): where the selected node can be taken hold
of, where its rotation handle is, and which Pose follows from the cursor and the modifier keys. The
shape handles are in ``test_app_shape_handles.py``.
"""

import math
from dataclasses import replace

import pytest

from wave_dojo.app import (
    BuilderItem,
    Document,
    Grip,
    NewNodeDrag,
    NodeDrag,
    NodeGroup,
    NodePath,
    add_node,
    builder_node,
    cells_per_vacuum_wavelength,
    middle_of_view,
    new_project,
    node_at,
    node_at_point,
    node_outlines,
    place_node,
    resting_point,
    shift_node,
)
from wave_dojo.app.node_dragging import (
    CENTRE_LINE_REACH,
    ROTATION_HANDLE_GAP,
    ROTATION_HANDLE_MARGIN,
    ROTATION_HANDLE_RADIUS,
    grip_at,
    rotation_handle,
)
from wave_dojo.app.number_text import field_text
from wave_dojo.model import (
    AxisEntry,
    BasicShape,
    CustomIndexMaterial,
    OpticalAxis,
    Pose,
    Probe,
    Rectangle,
)

MICROMETRE = 1e-6  # [m]
STEP = 0.1e-6  # [m] the tidy step at 550 nm
ELEMENT = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
SOURCE = NodePath(NodeGroup.SOURCES, 0)
PROBE = NodePath(NodeGroup.PROBES, 0)
GLASS = CustomIndexMaterial(refractive_index=1.5)
FAR, NEAR = 0.055e-6, 0.005e-6  # [m per px] the whole Scene in the view, and 11 times closer


def project_with(*nodes):
    """99 × 33 µm with nodes added."""
    project = new_project(1800)
    for node in nodes:
        project = add_node(project, node).project
    return project


def item(kind, x=30e-6, y=16.5e-6, angle=0.0):
    node = builder_node(kind, new_project(1800).scene, x, y)
    return replace(node, pose=Pose(x, y, angle))


def rectangle(width, height, x=30e-6, y=16.5e-6, angle=0.0):
    shape = Rectangle(width=width, height=height)
    return BasicShape(pose=Pose(x, y, angle), geometry=shape, material=GLASS)


def axis_with(*gaps, pose=None):
    entries = tuple(
        AxisEntry(gap=gap, element=replace(rectangle(2e-6, 10e-6), pose=None)) for gap in gaps
    )
    return OpticalAxis(pose=pose or Pose(10e-6, 12e-6), entries=entries)


def view_around(x, y, pixel_size, width=1800, height=600):
    """What a view of width × height [px] centred on a point [m] shows."""
    half_width, half_height = width / 2 * pixel_size, height / 2 * pixel_size  # [m]
    return (x - half_width, y - half_height, x + half_width, y + half_height)


def drag(project, path, start, end, pixel_size=FAR, grip=Grip.MOVE, **modifiers):
    """The Placement of a drag from one point [µm] to another."""
    start, end = ([value * MICROMETRE for value in point] for point in (start, end))
    return NodeDrag(project, path, grip, *start).placed_at(*end, pixel_size, **modifiers)


def shown(pose):
    """What the Properties panel shows: x and y [µm] and the angle [°]."""
    values = (pose.x * 1e6, pose.y * 1e6, math.degrees(pose.angle))
    return tuple(field_text(value) for value in values)


# ============================================
# MOVING
# ============================================


@pytest.mark.parametrize("pixel_size", [FAR, NEAR])
def test_the_resulting_position_is_rounded_not_the_distance(pixel_size):
    project = project_with(item(BuilderItem.BICONVEX_LENS, 30.04e-6, 10.07e-6, 0.3))
    placed = drag(project, ELEMENT, (31.0, 11.0), (33.333, 8.0), pixel_size)
    assert placed.node.pose == Pose(32.4e-6, 7.1e-6, 0.3)  # 32.373 and 7.07 µm
    assert shown(placed.node.pose)[:2] == ("32.4", "7.1")
    assert placed.text == "x = 32.4 µm, y = 7.1 µm"
    assert replace(placed.node, pose=node_at(project, ELEMENT).pose) == node_at(project, ELEMENT)


def test_every_dragged_position_has_the_digits_of_a_typed_one():
    project = project_with(item(BuilderItem.POINT_SOURCE, 0.0, 0.0))
    for tenths in range(-50, 1000, 7):
        placed = drag(project, SOURCE, (0.0, 0.0), (tenths / 10 + 0.031, 5.0), NEAR)
        assert placed.node.pose.x == float(f"{tenths}e-7")
        assert math.copysign(1.0, placed.node.pose.x) == (1.0 if tenths >= 0 else -1.0)


def test_alt_leaves_out_rounding_and_the_centre_line():
    project = project_with(item(BuilderItem.BICONVEX_LENS, 30e-6, 10e-6))
    placed = drag(project, ELEMENT, (30.0, 10.0), (32.345, 16.512), exact=True)
    assert placed.node.pose.x == pytest.approx(32.345e-6, rel=1e-12)
    assert placed.node.pose.y == pytest.approx(16.512e-6, rel=1e-12)
    assert not placed.on_centre_line


@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize(
    ("end", "kept"), [((40.0, 12.0), "y"), ((31.0, 25.0), "x"), ((20.0, 9.0), "y")]
)
def test_shift_keeps_the_other_coordinate_exactly(end, kept, exact):
    pose = Pose(30.0123456e-6, 10.0654321e-6)
    project = project_with(rectangle(5e-6, 5e-6, pose.x, pose.y))
    placed = drag(project, ELEMENT, (30.0, 10.0), end, straight=True, exact=exact).node.pose
    assert getattr(placed, kept) == getattr(pose, kept)
    other = "x" if kept == "y" else "y"
    assert getattr(placed, other) != getattr(pose, other)


@pytest.mark.parametrize("pixel_size", [FAR, NEAR])
def test_the_centre_line_attracts_from_a_few_pixels_away(pixel_size):
    scene = replace(new_project(1800).scene, height=33.13e-6)  # its middle is at no round number
    centre = scene.height / 2
    near = centre + 0.9 * CENTRE_LINE_REACH * pixel_size
    assert resting_point(scene, 40.04e-6, near, pixel_size) == (40e-6, centre)
    beyond = centre + 1.1 * CENTRE_LINE_REACH * pixel_size + STEP
    x, y = resting_point(scene, 40.04e-6, beyond, pixel_size)
    assert y != centre and y == pytest.approx(beyond, abs=STEP / 2)
    assert resting_point(scene, 40.04e-6, near, pixel_size, exact=True) == (40.04e-6, near)


def test_the_guide_line_shows_while_the_node_is_on_the_centre_line():
    project = project_with(item(BuilderItem.BICONVEX_LENS, 30e-6, 10e-6))
    centre = project.scene.height / 2
    on_it = drag(project, ELEMENT, (30.0, 10.0), (30.0, 16.7))
    assert on_it.on_centre_line and on_it.node.pose.y == centre
    assert not drag(project, ELEMENT, (30.0, 10.0), (30.0, 20.0)).on_centre_line
    # along the line with Shift, although nothing attracts there
    project = place_node(project, ELEMENT, Pose(30e-6, centre)).project
    assert drag(project, ELEMENT, (30, 16), (50, 17), straight=True).on_centre_line


def test_an_optical_axis_takes_its_elements_along():
    project = project_with(axis_with(5e-6, 3e-6))
    before = project.scene.placed_optical_elements()
    placed = drag(project, ELEMENT, (12.0, 12.0), (15.0, 9.0)).node
    assert placed.pose == Pose(13e-6, 9e-6)
    for old, new in zip(before, placed.placed_elements(), strict=True):
        assert (new.pose.x - old.pose.x, new.pose.y - old.pose.y) == pytest.approx((3e-6, -3e-6))
    turned = drag(project, ELEMENT, (20.0, 12.0), (10.0, 22.0), grip=Grip.ROTATE).node
    assert shown(turned.pose) == ("10", "12", "90")
    assert turned.placed_elements()[0].pose.y == pytest.approx(18e-6)
    with pytest.raises(ValueError, match="Optical Axis"):
        NodeDrag(project, replace(ELEMENT, attached_index=0), Grip.MOVE, 0.0, 0.0)


@pytest.mark.parametrize("wavelength", [None, 450e-9])
def test_moving_a_source_changes_no_other_number(wavelength):
    source = replace(item(BuilderItem.GAUSSIAN_BEAM), wavelength=wavelength)
    project = project_with(source)
    moved = NodeDrag(project, SOURCE, Grip.MOVE, 0.0, 0.0)
    placement = moved.placed_at(3.21e-6, -4.56e-6, FAR)
    pose, edit = placement.node.pose, moved.edit(placement)
    scene = edit.project.scene
    assert scene.cell_size == project.scene.cell_size
    assert cells_per_vacuum_wavelength(scene) == cells_per_vacuum_wavelength(project.scene)
    assert scene.sources == (replace(source, pose=pose, name=scene.sources[0].name),)
    assert edit.selection == SOURCE and edit.label == "Move Gaussian Beam 1"


# ============================================
# ROTATING
# ============================================


def test_a_rotation_follows_the_angle_of_the_cursor_about_the_position():
    project = project_with(rectangle(5e-6, 10e-6, 30e-6, 10e-6, math.radians(10)))
    turn = dict(project=project, path=ELEMENT, start=(30.0, 20.0), grip=Grip.ROTATE)
    quarter = drag(end=(25.0, 10.0), **turn)  # the distance makes no difference
    assert shown(quarter.node.pose) == ("30", "10", "100") and quarter.text == "Rotation 100°"
    assert quarter.node.pose.angle == math.radians(100.0)  # as if it had been typed
    odd = (30.0 - 10 * math.sin(math.radians(33.4)), 10.0 + 10 * math.cos(math.radians(33.4)))
    assert shown(drag(end=odd, **turn).node.pose)[2] == "43"
    assert shown(drag(end=odd, straight=True, **turn).node.pose)[2] == "45"
    assert shown(drag(end=odd, straight=True, exact=True, **turn).node.pose)[2] == "45"
    angle = drag(end=odd, exact=True, **turn).node.pose.angle
    assert math.degrees(angle) == pytest.approx(43.4)
    # the handle stays under the cursor, up to the rounding
    x, y = drag(end=odd, exact=True, **turn).rotation_handle
    assert (x, y) == pytest.approx((odd[0] * 1e-6, odd[1] * 1e-6))


def test_angles_stay_between_minus_and_plus_180_degrees():
    project = project_with(rectangle(5e-6, 10e-6, 30e-6, 10e-6, math.radians(170)))
    for turned, expected in ((10, "180"), (15, "-175"), (180, "-10"), (-170, "0"), (-175, "-5")):
        end = [c + 5 * f(math.radians(turned)) for c, f in ((30, math.cos), (10, math.sin))]
        placed = drag(project, ELEMENT, (35.0, 10.0), end, grip=Grip.ROTATE)
        assert shown(placed.node.pose)[2] == expected
    assert drag(project, ELEMENT, (35, 10), (30, 10), grip=Grip.ROTATE).node.pose.angle == (
        pytest.approx(math.radians(170))
    )


@pytest.mark.parametrize("start_angle", [0.0, 37.4, -120.0])  # [°]
def test_a_rotation_snaps_to_the_right_angles(start_angle):
    pose = Pose(30e-6, 10e-6, math.radians(start_angle))
    project = project_with(rectangle(5e-6, 10e-6, pose.x, pose.y, pose.angle))

    def turned_to(angle, **modifiers):  # [°]
        end = math.radians(angle - start_angle)  # [rad] from where the drag begins
        point = (30 + 8 * math.cos(end), 10 + 8 * math.sin(end))
        placed = drag(project, ELEMENT, (35, 10), point, grip=Grip.ROTATE, **modifiers)
        return placed.node.pose.angle

    for right_angle, stored in ((0, 0), (90, 90), (180, 180), (270, -90), (-90, -90), (-180, 180)):
        for offset in (-3.0, -2.6, -0.4, 0.0, 1.2, 3.0):  # [°]
            assert turned_to(right_angle + offset) == math.radians(stored)
            exact = turned_to(right_angle + offset, exact=True)
            away = math.remainder(exact - math.radians(right_angle + offset), 2 * math.pi)
            assert away == pytest.approx(0.0, abs=1e-9)
        for offset in (-4.0, -3.6, 3.6, 4.0):  # the next ones that can be reached
            expected = math.radians(stored + math.copysign(4.0, offset))
            away = math.remainder(turned_to(right_angle + offset) - expected, 2 * math.pi)
            assert away == pytest.approx(0.0, abs=1e-9)
    assert turned_to(48.7) == math.radians(49.0)  # nothing else attracts
    assert turned_to(86.0, straight=True) == math.radians(90.0)
    assert turned_to(80.0, straight=True) == math.radians(75.0)


# ============================================
# THE HANDLE
# ============================================


def handle_of(project, path=ELEMENT, view=None, pixel_size=FAR):
    scene = project.scene
    view = view or view_around(scene.width / 2, scene.height / 2, pixel_size)
    return rotation_handle(project, path, view, pixel_size)


def test_only_what_looks_different_when_it_turns_has_a_handle():
    for kind, has_one in (
        (BuilderItem.POINT_SOURCE, False),
        (BuilderItem.CIRCLE, False),
        (BuilderItem.ELLIPSE, True),
        (BuilderItem.LINE_SOURCE, True),
        (BuilderItem.BICONVEX_LENS, True),
        (BuilderItem.CONCAVE_MIRROR, True),
    ):
        project = project_with(item(kind))
        path = SOURCE if project.scene.sources else ELEMENT
        assert (handle_of(project, path) is not None) is has_one, kind
    project = project_with(axis_with(5e-6), Probe(pose=Pose(50e-6, 16e-6), length=5e-6))
    assert handle_of(project, PROBE) is not None and handle_of(project, ELEMENT) is not None
    assert handle_of(project, replace(ELEMENT, attached_index=0)) is None
    assert handle_of(project, None) is None
    assert handle_of(project, NodePath(NodeGroup.SCENE)) is None


@pytest.mark.parametrize("angle", [0.0, 0.7, 3.0])
@pytest.mark.parametrize("size", [1e-9, 0.2e-6, 5e-6])  # [m] from 0.02 to 90 px
def test_the_handle_never_covers_its_node(size, angle):
    project = project_with(rectangle(size, size, 50e-6, 16.5e-6, angle))
    x, y = handle_of(project)
    (outline,) = node_outlines(node_at(project, ELEMENT), ELEMENT, FAR, project.scene)
    distance = outline.lines[0].distance_to(x, y) / FAR  # [px]
    assert ROTATION_HANDLE_GAP - 0.5 <= distance <= ROTATION_HANDLE_GAP * math.sqrt(2) + 1
    assert distance > ROTATION_HANDLE_RADIUS
    view = view_around(49.5e-6, 16.5e-6, FAR)
    assert grip_at(project, ELEMENT, 50e-6, 16.5e-6, view, FAR) is Grip.MOVE
    assert grip_at(project, ELEMENT, x, y, view, FAR) is Grip.ROTATE


def inside(view, point, margin):
    x_min, y_min, x_max, y_max = view
    return (
        x_min + margin <= point[0] <= x_max - margin
        and y_min + margin <= point[1] <= y_max - margin
    )


def test_the_handle_can_be_reached_wherever_a_part_of_the_node_is_in_view():
    """Every size, angle, zoom and place in the view, and both heights a view can have."""
    count = 0
    for size in (0.3e-6, 5e-6, 33e-6, 500e-6):  # [m]
        for angle in (0.0, 0.4, 2.0, -1.2):
            project = project_with(rectangle(size / 3, size, 50e-6, 16.5e-6, angle))
            pose = node_at(project, ELEMENT).pose
            for pixel_size in (0.25e-9, NEAR, FAR, 0.5e-6):
                for along_x, along_y in ((0, 0), (0.45, 0.48), (-0.49, 0.1), (0.3, -0.49)):
                    for height in (100, 600):
                        x = pose.x + along_x * 1800 * pixel_size
                        y = pose.y + along_y * height * pixel_size
                        view = view_around(x, y, pixel_size, height=height)
                        handle = rotation_handle(project, ELEMENT, view, pixel_size)
                        assert inside(view, handle, 0.999 * ROTATION_HANDLE_MARGIN * pixel_size)
                        assert (
                            math.dist(handle, (pose.x, pose.y))
                            >= 0.999 * ROTATION_HANDLE_GAP * pixel_size
                        )
                        assert grip_at(project, ELEMENT, *handle, view, pixel_size) is Grip.ROTATE
                        count += 1
    assert count == 4 * 4 * 4 * 4 * 2


def test_a_node_near_the_border_has_its_handle_on_the_other_side():
    project = project_with(rectangle(2e-6, 4e-6, 50e-6, 32.5e-6))
    view = (0.0, 0.0, 99e-6, 33e-6)
    x, y = rotation_handle(project, ELEMENT, view, FAR)
    assert (x, y) == pytest.approx((50e-6, 30.5e-6 - ROTATION_HANDLE_GAP * FAR))


def test_no_handle_for_a_node_outside_the_view():
    project = project_with(rectangle(5e-6, 5e-6, 50e-6, 16.5e-6))
    assert handle_of(project, view=view_around(10e-6, 10e-6, NEAR), pixel_size=NEAR) is None
    # in the middle of it, where no outline is to be seen, there is one
    assert handle_of(project, view=view_around(50e-6, 16e-6, 1e-9), pixel_size=1e-9) is not None


# ============================================
# TAKING HOLD
# ============================================


def test_the_selected_node_is_taken_also_where_another_one_covers_it():
    project = project_with(
        rectangle(10e-6, 20e-6), rectangle(8e-6, 18e-6), item(BuilderItem.LINE_SOURCE)
    )
    view = view_around(49.5e-6, 16.5e-6, FAR)
    centre = (30e-6, 16.5e-6)
    assert node_at_point(project, *centre, FAR) == SOURCE  # what a click selects
    for path in (ELEMENT, NodePath(NodeGroup.OPTICAL_ELEMENTS, 1), SOURCE):
        assert grip_at(project, path, *centre, view, FAR) is Grip.MOVE
    assert grip_at(project, ELEMENT, 34.9e-6, 12e-6, view, FAR) is Grip.MOVE
    assert grip_at(project, SOURCE, 34.9e-6, 16.5e-6, view, FAR) is None  # beside its line
    assert grip_at(project, None, *centre, view, FAR) is None
    assert grip_at(project, NodePath(NodeGroup.SCENE), *centre, view, FAR) is None


def test_an_axis_is_taken_by_its_line_or_its_elements_and_an_attached_element_is_locked():
    project = project_with(axis_with(5e-6, 3e-6))
    view = view_around(49.5e-6, 16.5e-6, FAR)
    attached = replace(ELEMENT, attached_index=0)
    on_the_line, on_the_first = (60e-6, 12e-6), (16e-6, 15e-6)
    assert grip_at(project, ELEMENT, *on_the_line, view, FAR) is Grip.MOVE
    assert grip_at(project, ELEMENT, *on_the_first, view, FAR) is Grip.MOVE
    assert grip_at(project, attached, *on_the_first, view, FAR) is Grip.LOCKED
    assert grip_at(project, attached, *on_the_line, view, FAR) is None
    assert grip_at(project, ELEMENT, 60e-6, 20e-6, view, FAR) is None


# ============================================
# ARROW KEYS
# ============================================


def test_arrow_keys_move_by_the_tidy_step_from_wherever_the_node_is():
    project = project_with(rectangle(5e-6, 5e-6, 12.34e-6, 0.0, 0.3))
    for _ in range(3):
        project = shift_node(project, ELEMENT, 1, 0).project
    assert node_at(project, ELEMENT).pose == Pose(12.64e-6, 0.0, 0.3)
    for _ in range(3):
        project = shift_node(project, ELEMENT, 0, -1).project
    assert node_at(project, ELEMENT).pose == Pose(12.64e-6, -0.3e-6, 0.3)
    with pytest.raises(ValueError, match="Pose of its own"):
        axis = project_with(axis_with(5e-6))
        shift_node(axis, replace(ELEMENT, attached_index=0), 1, 0)


def test_arrow_moves_there_and_back_leave_no_edit():
    document = Document(project_with(rectangle(5e-6, 5e-6, 12.34e-6, 1e-6)))
    before = document.project
    for steps in (1, 1, 1, -1, -1, -1):
        document.apply(shift_node(document.project, ELEMENT, steps, 0), merge_key="arrows")
        assert (document.undo_label is None) == (document.project.scene == before.scene)
    assert document.project.scene == before.scene


# ============================================
# NEW NODES
# ============================================


@pytest.mark.parametrize("kind", BuilderItem)
def test_a_new_node_goes_to_the_resting_point_with_its_defaults(kind):
    project = project_with(item(BuilderItem.BICONVEX_LENS, 30e-6, 10e-6))
    scene, pixel_size = project.scene, 5e-8
    drag = NewNodeDrag(project, kind)
    for x, y in ((40.04e-6, 9.97e-6), (40e-6, scene.height / 2 + 5 * pixel_size), (-3e-6, 50e-6)):
        for exact in (False, True):
            placement = drag.placed_at(x, y, pixel_size, exact=exact)
            place = resting_point(scene, x, y, pixel_size, exact)
            assert placement.node == builder_node(kind, scene, *place)
            assert placement.on_centre_line == (place[1] == scene.height / 2)
            edit = drag.edit(placement)
            assert edit.selection == drag.path
            assert node_at(edit.project, drag.path) == placement.node
            assert edit.project.scene.cell_size == scene.cell_size


def test_the_middle_of_a_view():
    scene = new_project(1800).scene  # 99 × 33 µm
    for view, expected in (
        ((-2e-6, -2e-6, 101e-6, 35e-6), (49.5e-6, 16.5e-6)),
        ((10e-6, 4e-6, 30e-6, 8e-6), (20e-6, 6e-6)),
        ((90e-6, 4e-6, 130e-6, 8e-6), (94.5e-6, 6e-6)),  # mostly beside the Scene
        ((200e-6, 4e-6, 220e-6, 8e-6), (210e-6, 6e-6)),  # nothing of it in view
    ):
        assert middle_of_view(scene, view) == pytest.approx(expected, rel=1e-12)
