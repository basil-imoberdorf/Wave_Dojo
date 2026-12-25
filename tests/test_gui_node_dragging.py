"""Moving, rotating and reshaping nodes with the mouse and the arrow keys in the editor window
(SPEC §6, WP2.7, WP2.10): which events drag, pan or select, that a drag is one Edit or none, that
no way of interrupting one leaves it hanging, and that no Precompute starts during it.

Offscreen, with a fake worker whose Frames are white. The arithmetic is tested without Qt in
``test_app_node_dragging.py`` and ``test_app_shape_handles.py``.
"""

import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_fakes import FakeDialogs, FakeWorker  # noqa: E402
from gui_mouse import (  # noqa: E402
    CIRCLE_PATH,
    LEFT,
    LENS_PATH,
    NO_BUTTON,
    SOURCE_PATH,
    SOURCE_X,
    click,
    drag,
    move,
    pixels,
    position,
    press,
    project_with_nodes,
    release,
    send,
    settle,
)
from precompute_fakes import control_delays  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFocusEvent, QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    EDIT_DELAY,
    SIMULATION_PATH,
    BuilderItem,
    MarkKind,
    PrecomputePhase,
    add_node,
    builder_node,
    focal_marks,
    handles,
    lens_system,
    line_colour,
    node_at,
    place_node,
    replace_node,
    rotation_handle,
    scene_focal_marks,
    selected_order_rays,
)
from wave_dojo.gui import node_dragging  # noqa: E402
from wave_dojo.gui import views as views_module  # noqa: E402
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.gui.overlays import (  # noqa: E402
    GROUP_COLOURS,
    GUIDE_COLOUR,
    MARK_COLOUR,
    REFUSED_COLOUR,
    SNAP_RING_RADIUS,
    Viewport,
    _place_in,
)
from wave_dojo.model import (  # noqa: E402
    SPECTRUM,
    AxisEntry,
    BasicShape,
    CustomIndexMaterial,
    Lens,
    OpticalAxis,
    Pose,
    Rectangle,
)
from wave_dojo.model.project_json import load_project  # noqa: E402

Key, Event = Qt.Key, QEvent.Type
SHIFT, ALT = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.AltModifier
AXIS_PATH = replace(CIRCLE_PATH, index=2)
START = Pose(30e-6, 16.5e-6)  # of the Lens
NEWTONIAN = Path(__file__).parents[1] / "examples/newtonian_telescope.json"


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_exception_in_a_slot(monkeypatch):
    """Qt prints an exception raised in a slot and carries on, so the test would pass."""
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *arguments: errors.append(arguments))
    yield
    assert errors == []


@pytest.fixture
def window(application, tmp_path, monkeypatch):
    """Shows a finished Precompute, paused, with the Lens selected. Outdated images get no time in
    colour: otherwise they turn grey 0.2 s after an edit, now and then between two pictures that a
    test compares."""
    monkeypatch.setitem(pg.CONFIG_OPTIONS, "mouseRateLimit", 0)
    monkeypatch.setattr(node_dragging, "REPAINT_INTERVAL_MS", 0)
    monkeypatch.setattr(views_module, "OUTDATED_DELAY", 0.0)
    dialogs = FakeDialogs()
    dialogs.save_choice = SaveChoice.DISCARD
    window = EditorWindow(FakeWorker(), tmp_path, project_with_nodes(), None, dialogs)
    window.resize(1500, 900)
    window.show()
    window.start()
    window.worker.finish()
    settle()
    window.player.pause()
    window.document.select(LENS_PATH)
    settle()
    yield window
    window.close()


def pose_of(window, path=LENS_PATH):
    return node_at(window.document.project, path).pose


def pixel(view, x, y):
    """A point [µm] of the Scene in a view [px]."""
    return position(view, x * 1e-6, y * 1e-6)


def handle_in(window, view, path=LENS_PATH):
    """Where the handle of a node is [px]."""
    viewport = view.plot_widget._viewport()[0]
    handle = rotation_handle(
        window.document.project, path, viewport.rectangle(0.0), viewport.pixel_size
    )
    return position(view, *handle)


def shape_handles_in(window, view):
    """Where the shape handles of the selected node are [px], by the size they change. The key of a
    Polygon's vertex is its number."""
    viewport = view.plot_widget._viewport()[0]
    path = window.document.selection
    found = handles(window.document.project, path, viewport.rectangle(0.0), viewport.pixel_size)[1]
    return {
        handle.place if handle.quantity == "vertices" else handle.quantity: position(
            view, handle.x, handle.y
        )
        for handle in found
    }


def is_idle(window):
    """Whether nothing of a drag is left: no state, no outline, and Precomputes may start."""
    plots = [view.plot_widget for view in window.views.views]
    return (
        not window.views.dragging.active
        and not window.views.overlays.dragging
        and not window.precomputes._held
        and all(plot._press is None for plot in plots)
        and window.statusBar().currentMessage() == ""
    )


def add_axis(window):
    """An Optical Axis from (70, 8) µm with a rectangle 5 to 7 µm behind its origin."""
    glass = CustomIndexMaterial(refractive_index=1.5)
    element = BasicShape(geometry=Rectangle(width=2e-6, height=6e-6), material=glass)
    axis = OpticalAxis(pose=Pose(70e-6, 8e-6), entries=(AxisEntry(gap=5e-6, element=element),))
    window.document.apply(add_node(window.document.project, axis))
    settle()


# ============================================
# MOVE AND ROTATE
# ============================================


@pytest.mark.parametrize("zoom", [None, 0.01])  # [µm per px] the whole Scene, and 7 times closer
@pytest.mark.parametrize("name", ["field_view", "intensity_view"])
def test_a_drag_gives_the_expected_pose_for_every_modifier_key(window, name, zoom):
    view = getattr(window.views, name)
    if zoom is not None:
        window.views.show_area((31.0, 14.0), zoom)
        settle()
    grab = (30.4, 15.0)  # [µm] on the Lens, not at its middle
    for modifiers, expected in (
        (Qt.KeyboardModifier.NoModifier, (32.1, 13.9)),
        (SHIFT, (30.0, 13.9)),
        (ALT, (32.123, 13.877)),
        (SHIFT | ALT, (30.0, 13.877)),
    ):
        end = pixel(view, grab[0] + 2.123, grab[1] - 2.623)
        start = pixel(view, *grab)
        drag(view, start, start + QPointF(3, 3), start + QPointF(-40, 9), end, modifiers=modifiers)
        pose = pose_of(window)
        assert (pose.x * 1e6, pose.y * 1e6) == pytest.approx(expected, abs=1e-9)
        assert pose.angle == 0.0 and is_idle(window)
        assert window.document.undo_label == "Move Lens 1"
        window.undo()
        assert pose_of(window) == START
    assert window.document.undo_label is None


@pytest.mark.parametrize("name", ["field_view", "intensity_view"])
def test_the_handle_rotates_about_the_position(window, name):
    view = getattr(window.views, name)
    centre = position(view, START.x, START.y)
    for modifiers, expected in ((Qt.KeyboardModifier.NoModifier, 33.0), (SHIFT, 30.0), (ALT, 33.3)):
        start = handle_in(window, view)
        arm = start - centre  # straight up
        angle = -math.radians(33.3)  # counter-clockwise, with y down on the screen
        end = centre + QPointF(
            arm.x() * math.cos(angle) - arm.y() * math.sin(angle),
            arm.x() * math.sin(angle) + arm.y() * math.cos(angle),
        )
        drag(view, start, start + QPointF(-9, 0), end, modifiers=modifiers)
        pose = pose_of(window)
        assert (pose.x, pose.y) == (START.x, START.y)
        assert math.degrees(pose.angle) == pytest.approx(expected, abs=1e-6)
        assert window.document.undo_label == "Rotate Lens 1" and is_idle(window)
        window.undo()


def test_a_drag_is_one_edit_however_long(window):
    view = window.views.field_view
    start = pixel(view, 30, 14)
    events = []
    window.document.add_listener(events.append)
    points = [start + QPointF(4 * step, 30 * math.sin(step / 5)) for step in range(1, 60)]
    drag(view, start, *points)
    assert len(events) == 1
    window.undo()
    assert window.document.undo_label is None and pose_of(window) == START
    # there and back is none
    drag(view, start, start + QPointF(50, 50), start)
    assert window.document.undo_label is None and len(events) == 2


def test_a_drag_elsewhere_or_with_the_middle_button_pans(window):
    view = window.views.field_view
    before = window.document.project
    window.document.select(CIRCLE_PATH)
    for start, button in (
        (pixel(view, 30, 16.5), LEFT),  # on the Lens, which isn't selected
        (pixel(view, 45, 25), LEFT),
        (pixel(view, 60, 16.5), Qt.MouseButton.MiddleButton),  # on the selected circle
    ):
        centre = view.centre()  # [µm]
        send(view, Event.MouseButtonPress, start, button, button)
        for shift in (6, 30, 60):
            move(view, start + QPointF(shift, 0), buttons=button)
        send(view, Event.MouseButtonRelease, start + QPointF(60, 0), button, NO_BUTTON)
        settle()
        assert view.centre()[0] == pytest.approx(centre[0] - 60 * view.scale(), rel=1e-6)
    assert window.document.project is before and window.document.selection == CIRCLE_PATH


def test_a_node_released_near_the_centre_line_sits_exactly_on_it(window):
    view = window.views.field_view
    window.document.apply(place_node(window.document.project, LENS_PATH, Pose(30e-6, 10e-6)))
    settle()
    middle = window.document.project.scene.height / 2
    near = pixel(view, 40, middle * 1e6) + QPointF(0, 3)  # 3 px below the line
    start = pixel(view, 30, 10)
    drag(view, start, near)
    assert pose_of(window) == Pose(pose_of(window).x, middle)
    window.undo()
    drag(view, start, near, modifiers=ALT)
    assert pose_of(window).y != middle
    assert pose_of(window).y == pytest.approx(middle, abs=4 * view.scale() * 1e-6)


def test_the_guide_line_and_the_outline_follow_in_both_views(window):
    view = window.views.intensity_view
    start = pixel(view, 30, 14)
    guide = np.array(GUIDE_COLOUR.getRgb()[:3])

    def has_guide(view):
        point = pixel(view, 80, 16.5)
        strip = pixels(view)[int(point.y()) - 2 : int(point.y()) + 3, int(point.x())].astype(int)
        return bool((np.abs(strip - guide).max(axis=1) < 60).any())

    press(view, start)
    move(view, start + QPointF(200, 60))
    settle()
    assert not any(has_guide(view) for view in window.views.views)
    for each in window.views.views:
        # the front of the Lens at its new place
        lens = window.views.dragging._placement.node
        tip = lens.pose.x - lens.centre_thickness / 2
        point = position(each, tip, lens.pose.y)
        row = pixels(each)[int(point.y()), int(point.x()) - 4 : int(point.x()) + 5]
        assert np.any(row != 255)
    move(view, start + QPointF(200, 0))
    settle()
    assert all(has_guide(view) for view in window.views.views)


@pytest.mark.parametrize("zoom", [None, 0.02])  # [µm per px]
@pytest.mark.parametrize("grip", ["move", "rotate", "clear_aperture", "radius_1"])
def test_only_what_the_outline_covers_is_painted_again(window, grip, zoom):
    """So it must know of every pixel it draws, or it would leave a trace. The views' own picture
    can't be read offscreen, so the pixels it changes are compared with the area it reports."""
    if zoom is not None:
        window.views.show_area((33.0, 24.0), zoom)
        settle()
    view = window.views.field_view
    plot, dragging = view.plot_widget, window.views.dragging
    if grip == "move":
        start = pixel(view, 30, 22)
    elif grip == "rotate":
        start = handle_in(window, view)
    else:
        start = shape_handles_in(window, view)[grip]
    press(view, start)
    move(view, start + QPointF(10, 0))
    window.views.overlays.set_visible(False)
    for shift in (QPointF(40, 70), QPointF(-100, 30), QPointF(60, 0)):
        move(view, start + shift)
        settle()
        with_outline = pixels(view)
        viewport, shown = plot._viewport()
        covered = np.zeros(with_outline.shape[:2], dtype=bool)
        for area in plot._moving_areas:
            area = area.translated(shown.topLeft())
            covered[area.top() : area.bottom() + 1, area.left() : area.right() + 1] = True
        outline, dragging.outline = dragging.outline, type(dragging.outline)()
        changed = np.any(pixels(view) != with_outline, axis=2)
        dragging.outline = outline
        assert np.count_nonzero(changed) > 150 and not np.any(changed & ~covered)
    window.views.overlays.set_visible(True)
    release(view, start)


def test_the_shared_overlays_are_not_made_again_on_the_way(window):
    view = window.views.field_view
    image = view.plot_widget.overlay_image
    start = pixel(view, 30, 14)
    press(view, start)
    move(view, start + QPointF(10, 0))
    settle()
    counts = (window.views.overlays.build_count, image.draw_count)
    for step in range(20):
        move(view, start + QPointF(10 + 5 * step, step))
        settle()
    assert (window.views.overlays.build_count, image.draw_count) == counts
    release(view, start)


def test_a_fast_mouse_does_not_paint_the_outline_at_every_move(window, monkeypatch):
    monkeypatch.setattr(node_dragging, "REPAINT_INTERVAL_MS", 100)
    view = window.views.field_view
    texts = []
    window.views.dragging.moved.connect(texts.append)
    start = pixel(view, 30, 14)
    press(view, start)
    for step in range(100):
        move(view, start + QPointF(10 + step, 0))
    assert len(texts) == 1
    wait(0.15)
    assert len(texts) == 2 and texts[-1] == window.views.dragging._placement.text
    release(view, start + QPointF(200, 0))  # the last position counts, shown or not
    assert pose_of(window).x == pytest.approx(30e-6 + 200e-6 * view.scale(), abs=0.05e-6)
    assert texts[-1] == ""


def test_during_playback_the_outline_moves_with_the_frames(window, monkeypatch):
    monkeypatch.setattr(node_dragging, "REPAINT_INTERVAL_MS", 100)
    view, point = begin(window)
    texts = []
    window.views.dragging.moved.connect(texts.append)
    for step in range(1, 5):
        move(view, point + QPointF(10 * step, 0))
        move(view, point + QPointF(10 * step + 5, 0))
        assert len(texts) == step - 1
        window.views.show_frame(window.player.last_frame, window.player.run)
        assert len(texts) == step
    release(view, point)


# ============================================
# RESHAPE
# ============================================

# item, where the size is in the node, how it is called, which way to drag [px, y down],
# the size after 40 px in units of the size before + distance [m]
RESHAPES = [
    (BuilderItem.RECTANGLE, "width", ("geometry", "width"), (40, 7), 2),
    (BuilderItem.RECTANGLE, "height", ("geometry", "height"), (7, -40), 2),
    (BuilderItem.CIRCLE, "radius", ("geometry", "radius"), (40, 7), 1),
    (BuilderItem.ELLIPSE, "semi_axis_x", ("geometry", "semi_axis_x"), (40, 7), 1),
    (BuilderItem.ELLIPSE, "semi_axis_y", ("geometry", "semi_axis_y"), (7, -40), 1),
    (BuilderItem.BICONVEX_LENS, "clear_aperture", ("clear_aperture",), (7, 40), -2),
    (BuilderItem.BICONVEX_LENS, "centre_thickness", ("centre_thickness",), (40, 7), 2),
    (BuilderItem.CONCAVE_MIRROR, "clear_aperture", ("clear_aperture",), (7, 40), -2),
    (BuilderItem.CONCAVE_MIRROR, "thickness", ("thickness",), (40, 7), 2),
    (BuilderItem.LINE_SOURCE, "length", ("shape", "length"), (7, -40), 2),
    (BuilderItem.GAUSSIAN_BEAM, "waist", ("shape", "waist"), (7, -40), 1),
]


def select_new(window, kind):
    """A Builder item at (75, 16.5) µm, selected."""
    node = builder_node(kind, window.document.project.scene, 75e-6, 16.5e-6)
    window.document.apply(add_node(window.document.project, node))
    settle()
    return window.document.selection


def value_at(window, field):
    value = node_at(window.document.project, window.document.selection)
    for name in field:
        value = getattr(value, name)
    return value


@pytest.mark.parametrize(("kind", "quantity", "field", "way", "rate"), RESHAPES)
def test_dragging_a_shape_handle_changes_the_size(window, kind, quantity, field, way, rate):
    path = select_new(window, kind)
    view = window.views.field_view
    before = node_at(window.document.project, path)
    old = value_at(window, field)
    start = shape_handles_in(window, view)[quantity]
    end = start + QPointF(*way)
    press(view, start)
    for point in (start + QPointF(0, 9), start + QPointF(-60, 2), end):
        move(view, point)
        settle()
    label, _, number = window.statusBar().currentMessage().partition(" = ")
    release(view, end)
    settle()
    new = value_at(window, field)
    expected = old + rate * 40 * view.scale() * 1e-6
    assert new == pytest.approx(expected, abs=0.0501e-6) and new != old
    assert node_at(window.document.project, path).pose == before.pose
    # the panel shows the same number as the status bar did
    assert number == f"{field_of(window, *field).text()} µm"
    assert window.document.undo_label == f"Change {label} of {before.name}"
    assert window.document.selection == path and is_idle(window)
    window.undo()
    assert node_at(window.document.project, path) == before
    assert window.document.undo_label == f"Add {before.name}"


def test_bending_a_lens_until_it_diverges(window):
    view = window.views.intensity_view
    start = shape_handles_in(window, view)["radius_1"]
    lens = node_at(window.document.project, LENS_PATH)
    height = 0.7 * lens.clear_aperture / 2  # [m]
    sag = lens.radius_1 - math.sqrt(lens.radius_1**2 - height**2)  # [m]
    pixels_to_flat = sag * 1e6 / view.scale()
    drag(view, start, start - QPointF(pixels_to_flat, 0))
    assert node_at(window.document.project, LENS_PATH).radius_1 == math.inf
    assert field_of(window, "radius_1").text() == "∞"
    window.undo()
    drag(view, start, start - QPointF(2 * pixels_to_flat, 0))
    bent = node_at(window.document.project, LENS_PATH)
    assert bent.radius_1 == pytest.approx(-lens.radius_1, rel=0.06)
    assert replace(bent, radius_1=lens.radius_1) == lens
    window.undo()
    assert node_at(window.document.project, LENS_PATH) == lens


def test_the_focal_marks_follow_a_lens_that_is_moved_and_bent(window):
    """In both views, before the button is released. The Project keeps the old Lens until then."""

    def has_mark(view, mark):
        point = position(view, mark.x, mark.y)
        row, column = int(point.y()), int(point.x())
        square = pixels(view)[row - 12 : row + 13, column - 12 : column + 13, :3].astype(int)
        return bool((np.abs(square - np.array(MARK_COLOUR.getRgb()[:3])).max(axis=2) < 40).any())

    view = window.views.field_view
    before = scene_focal_marks(window.document.project.scene)
    for start, shift in (
        (pixel(view, 30, 22), QPointF(60, 90)),
        (shape_handles_in(window, view)["radius_1"], QPointF(6, 0)),
    ):
        press(view, start)
        move(view, start + shift / 2)
        move(view, start + shift)
        settle()
        lens = window.views.dragging._placement.node
        marks = focal_marks(lens, LENS_PATH, window.document.project.scene.design_wavelength)
        assert len(marks) == 4 and marks != before
        width = window.document.project.scene.width
        shown = [mark for mark in marks if 0 < mark.x < width]
        assert len(shown) >= 2
        assert all(has_mark(each, mark) for each in window.views.views for mark in shown)
        assert scene_focal_marks(window.document.project.scene) == before
        window.views.dragging.cancel()
        release(view, start)
        assert scene_focal_marks(window.document.project.scene) == before


def test_dragging_a_vertex(window):
    path = select_new(window, BuilderItem.POLYGON)
    view = window.views.field_view
    before = value_at(window, ("geometry", "vertices"))
    start = shape_handles_in(window, view)[1]
    drag(view, start, start + QPointF(30, 20))
    after = value_at(window, ("geometry", "vertices"))
    moved = 30 * view.scale(), -20 * view.scale()  # [µm]
    for axis in range(2):
        assert after[1][axis] * 1e6 == pytest.approx(
            before[1][axis] * 1e6 + moved[axis], abs=0.0501
        )
    assert (after[0], after[2]) == (before[0], before[2])
    assert window.document.selection == path
    assert window.document.undo_label == "Change Vertices of Polygon 1"


def test_a_shape_handle_of_a_rotated_node_and_a_cursor_along_its_way(window):
    path = select_new(window, BuilderItem.RECTANGLE)
    view = window.views.field_view
    shapes = Qt.CursorShape
    for degrees, for_width, for_height in (
        (0, shapes.SizeHorCursor, shapes.SizeVerCursor),
        (45, shapes.SizeBDiagCursor, shapes.SizeFDiagCursor),
        (85, shapes.SizeVerCursor, shapes.SizeHorCursor),
        (-50, shapes.SizeFDiagCursor, shapes.SizeBDiagCursor),
        (180, shapes.SizeHorCursor, shapes.SizeVerCursor),
    ):
        pose = Pose(75e-6, 16.5e-6, math.radians(degrees))
        window.document.apply(place_node(window.document.project, path, pose))
        settle()
        found = shape_handles_in(window, view)
        for quantity, shape in (("width", for_width), ("height", for_height)):
            move(view, found[quantity], buttons=NO_BUTTON)
            assert view.plot_widget.viewport().cursor().shape() == shape, (degrees, quantity)
        move(view, position(view, pose.x, pose.y), buttons=NO_BUTTON)
        assert view.plot_widget.viewport().cursor().shape() == shapes.SizeAllCursor
    pose = Pose(75e-6, 16.5e-6, math.radians(30))
    window.document.apply(place_node(window.document.project, path, pose))
    settle()
    old = value_at(window, ("geometry", "width"))
    start = shape_handles_in(window, view)["width"]
    # 40 px outwards, and any distance across
    outwards = QPointF(math.cos(pose.angle), -math.sin(pose.angle))
    across = QPointF(-outwards.y(), outwards.x())
    drag(view, start, start + 40 * outwards + 25 * across)
    new = value_at(window, ("geometry", "width"))
    assert new == pytest.approx(old + 80 * view.scale() * 1e-6, abs=0.0501e-6)


@pytest.mark.parametrize("way", ["there and back", "Esc", "a click"])
def test_a_reshape_that_changes_nothing(window, way):
    view = window.views.field_view
    before = window.document.project
    start = shape_handles_in(window, view)["clear_aperture"]
    if way == "there and back":
        drag(view, start, start + QPointF(0, 50), start)
    elif way == "a click":
        drag(view, start, start + QPointF(2, 2))
    else:
        press(view, start)
        move(view, start + QPointF(0, 50))
        assert window.precomputes._held and window.views.dragging.active
        assert window.document.project is before  # nothing is applied on the way
        QTest.keyClick(view.plot_widget, Key.Key_Escape)
        release(view, start + QPointF(0, 50))
    settle()
    assert window.document.project.scene == before.scene and window.document.undo_label is None
    assert window.document.selection == LENS_PATH and is_idle(window)


def test_reshaping_at_a_limit_is_an_edit_like_any_other(window):
    view = window.views.field_view
    start = shape_handles_in(window, view)["centre_thickness"]
    press(view, start)
    move(view, start - QPointF(300, 0))
    settle()
    text = window.statusBar().currentMessage()
    assert text.startswith("Centre thickness = ") and text.endswith(" µm (limit)")
    release(view, start - QPointF(300, 0))
    assert node_at(window.document.project, LENS_PATH).edge_thickness < 0.1e-6
    assert is_idle(window)


def test_reshaping_drops_an_invalid_draft_and_says_so(window):
    view = window.views.field_view
    type_into(field_of(window, "clear_aperture"), "1000")
    start = shape_handles_in(window, view)["centre_thickness"]
    drag(view, start, start + QPointF(40, 0))
    assert not window.properties.has_draft
    assert "Not applied" in window.statusBar().currentMessage()


def test_handles_are_drawn_where_they_can_be_taken(window):
    """White, at every handle of the Lens, and none while it is dragged."""
    view = window.views.field_view
    window.document.select(None)
    settle()
    without = pixels(view)
    window.document.select(LENS_PATH)
    settle()
    points = [*shape_handles_in(window, view).values(), handle_in(window, view)]
    assert len(points) == 5
    with_handles = pixels(view)

    def differs(point):
        row, column = round(point.y()), round(point.x())
        box = np.s_[row - 5 : row + 6, column - 5 : column + 6]
        return np.count_nonzero(np.any(with_handles[box] != without[box], axis=2))

    assert all(differs(point) > 30 for point in points)
    start = pixel(view, 30, 14)
    press(view, start)
    move(view, start + QPointF(300, 60))
    settle()
    with_handles = pixels(view)
    thickness = shape_handles_in(window, view)["centre_thickness"]
    row = with_handles[round(thickness.y()), round(thickness.x()) + 3 : round(thickness.x()) + 6]
    release(view, start)
    assert np.all(row == 255)  # the white Frame beside the thin outline


# ============================================
# WHAT IS MEANT
# ============================================


def test_a_covered_node_that_is_selected_is_dragged_but_a_click_selects_the_upper_one(window):
    view = window.views.field_view
    window.document.apply(place_node(window.document.project, CIRCLE_PATH, START))
    window.document.select(LENS_PATH)
    settle()
    start = pixel(view, 30, 16.5)  # in the Lens and in the circle, which lies above
    drag(view, start, start + QPointF(100, 0))
    assert pose_of(window).x > 35e-6 and pose_of(window, CIRCLE_PATH) == START
    window.undo()
    window.document.select(LENS_PATH)
    settle()
    drag(view, start, start + QPointF(2, 2))  # a click with a shaky hand
    assert window.document.selection == CIRCLE_PATH and pose_of(window) == START


def test_a_click_on_the_handle_changes_nothing(window):
    view = window.views.field_view
    before = window.document.project
    drag(view, handle_in(window, view))
    assert window.document.selection == LENS_PATH and window.document.project is before


def test_a_click_and_a_quick_drag_move_the_node(window):
    """The second press comes as a double-click."""
    view = window.views.field_view
    window.document.select(None)
    click(view, START.x, 14e-6)
    start = pixel(view, 30, 14)
    send(view, Event.MouseButtonDblClick, start, LEFT, LEFT)
    move(view, start + QPointF(50, 0))
    release(view, start + QPointF(50, 0))
    assert pose_of(window).x > 31e-6 and is_idle(window)


def test_hidden_overlays_can_only_be_panned(window):
    view = window.views.field_view
    window.overlays_action.trigger()
    centre = view.centre()
    start = pixel(view, 30, 16.5)
    drag(view, start, start + QPointF(50, 0))
    assert pose_of(window) == START and view.centre() != centre


def test_with_the_axis_selected_a_drag_of_an_element_moves_the_whole_axis(window):
    view = window.views.field_view
    add_axis(window)
    window.document.select(AXIS_PATH)
    settle()
    start = pixel(view, 76, 9)
    drag(view, start, start + QPointF(50, 0))
    assert pose_of(window, AXIS_PATH).x > 72e-6
    start = handle_in(window, view, AXIS_PATH)
    centre = position(view, pose_of(window, AXIS_PATH).x, pose_of(window, AXIS_PATH).y)
    drag(view, start, centre + QPointF(-60, 0))
    assert math.degrees(pose_of(window, AXIS_PATH).angle) == pytest.approx(90)


# ============================================
# ON AN OPTICAL AXIS
# ============================================

FIRST, SECOND = (replace(AXIS_PATH, attached_index=index) for index in (0, 1))


def add_rail(window, tilt=0.0, enabled=True):
    """An axis from (40, 5) µm with two rectangles, 2 µm thick and 6 µm high, at 11 and 21 µm. The
    circle of the Scene goes out of the way. Returns the axis's Pose."""
    glass = CustomIndexMaterial(refractive_index=1.5)
    block = BasicShape(geometry=Rectangle(width=2e-6, height=6e-6), material=glass)
    entries = (
        AxisEntry(gap=10e-6, element=replace(block, name="A")),
        AxisEntry(gap=8e-6, element=replace(block, name="B")),
    )
    pose = Pose(40e-6, 5e-6, math.radians(tilt))
    axis = OpticalAxis(name="Rail", pose=pose, entries=entries, enabled=enabled)
    project = place_node(window.document.project, CIRCLE_PATH, Pose(12e-6, 26e-6)).project
    window.document.apply(add_node(project, axis))
    settle()
    return pose


def along(view, pose, distance, across=0.0):
    """A point at a distance along an axis and across it [µm], in a view [px]."""
    return position(view, *pose.to_scene(distance * 1e-6, across * 1e-6))


def placed_on(window, path=AXIS_PATH):
    """How far along the axis its elements are [µm], by name."""
    axis = node_at(window.document.project, path)
    return {
        element.name: axis.pose.to_local(element.pose.x, element.pose.y)[0] * 1e6
        for element in axis.placed_elements()
    }


TILTS = pytest.mark.parametrize("tilt", [0.0, 30.0])  # [°] of the axis


@TILTS
@pytest.mark.parametrize("enabled", [True, False])
def test_dragging_along_the_axis_with_and_without_shift(window, tilt, enabled):
    view = window.views.field_view
    pose = add_rail(window, tilt, enabled)
    window.document.select(FIRST)
    settle()
    before = window.document.project
    start, end = along(view, pose, 11, 2), along(view, pose, 14, 2.5)
    for modifiers, second in ((Qt.KeyboardModifier.NoModifier, 21), (SHIFT, 24)):
        press(view, start, modifiers)
        move(view, start + (end - start) / 2, modifiers)
        move(view, end, modifiers)
        settle()
        text = window.statusBar().currentMessage()
        assert text == f"On Rail: Gap in front = 13 µm, behind = {second - 16} µm"
        assert window.document.project.scene == before.scene
        release(view, end, modifiers)
        settle()
        assert placed_on(window) == pytest.approx({"A": 14, "B": second}, abs=0.051)
        assert window.document.undo_label == "Move A" and window.document.selection == FIRST
        assert is_idle(window)
        window.undo()
        assert window.document.project.scene == before.scene
    # there it stops, and says so
    press(view, start)
    move(view, along(view, pose, 40, 2))
    settle()
    assert "behind = 0 µm (limit)" in window.statusBar().currentMessage()
    release(view, along(view, pose, 40, 2))
    assert placed_on(window) == pytest.approx({"A": 19, "B": 21}, abs=1e-6)


@TILTS
def test_pulling_an_element_off_and_putting_it_back(window, tilt):
    view = window.views.field_view
    pose = add_rail(window, tilt)
    window.document.select(FIRST)
    settle()
    away = 75 * view.scale()  # [µm] 75 px, which isn't near the centre line
    drag(view, along(view, pose, 11, 2), along(view, pose, 11, 3), along(view, pose, 11, 2 + away))
    detached = replace(AXIS_PATH, index=3)
    assert window.document.selection == detached and window.document.undo_label == "Detach A"
    assert node_at(window.document.project, detached).pose.angle == pose.angle
    assert placed_on(window) == pytest.approx({"B": 21}, abs=1e-6)
    # near the line the outline jumps onto it, and Esc leaves everything as it was
    before = window.document.project
    place = node_at(before, detached).pose  # on a tidy step of x and y, so not quite at 11
    beside = pose.to_local(place.x, place.y)[0] * 1e6  # [µm] along the axis
    start, near = along(view, pose, 11, 2 + away), along(view, pose, 26, 2 + 4 * view.scale())
    press(view, start)
    move(view, near)
    settle()
    assert window.statusBar().currentMessage().startswith("On Rail: Gap in front = ")
    QTest.keyClick(view.plot_widget, Key.Key_Escape)
    release(view, near)
    assert window.document.project is before and is_idle(window)
    drag(view, start, near)
    assert window.document.selection == SECOND
    assert window.document.undo_label == "Attach A to Rail"
    assert placed_on(window) == pytest.approx({"B": 21, "A": beside + 15}, abs=0.051)
    for _ in range(3):  # one Edit each, after that of the axis itself
        window.undo()
    assert window.document.undo_label is None


def test_the_views_know_the_new_path_before_anything_can_repaint_them(window, monkeypatch):
    """A progress bar paints the window at once, in the middle of an Edit. After attaching, the old
    path may lead nowhere."""
    add_rail(window)
    window.document.select(FIRST)
    window.detach_action.trigger()
    settle()
    show_state, seen = window.precompute_bar.show_state, []

    def note_and_show(controller):
        seen.append((window.views.overlays.selection, window.document.selection))
        window.views.field_view.plot_widget.viewport().repaint()
        show_state(controller)

    monkeypatch.setattr(window.precompute_bar, "show_state", note_and_show)
    window.undo()
    assert seen and all(shown == selected for shown, selected in seen)


def test_the_outline_on_an_axis_covers_all_that_moves(window):
    """What is drawn during the drag lies in the area that is painted again: the outlines of those
    behind and the axis as a guide line too."""
    view = window.views.field_view
    pose = add_rail(window, 30.0)
    window.document.select(FIRST)
    settle()
    press(view, along(view, pose, 11, 2), SHIFT)
    move(view, along(view, pose, 12, 2), SHIFT)
    move(view, along(view, pose, 15, 2), SHIFT)
    window.views.overlays.set_visible(False)
    settle()
    with_outline = pixels(view)
    viewport, shown = view.plot_widget._viewport()
    covered = np.zeros(with_outline.shape[:2], dtype=bool)
    for area in view.plot_widget._moving_areas:
        area = area.translated(shown.topLeft())
        covered[area.top() : area.bottom() + 1, area.left() : area.right() + 1] = True
    dragging = window.views.dragging
    outline, dragging.outline = dragging.outline, type(dragging.outline)()
    changed = np.any(pixels(view) != with_outline, axis=2)
    dragging.outline = outline
    assert not np.any(changed & ~covered)
    assert np.count_nonzero(covered) < 0.5 * covered.size  # not simply everything
    green = np.abs(with_outline.astype(int) - np.array(GUIDE_COLOUR.getRgb()[:3])).max(axis=2) < 60
    assert np.count_nonzero(green) > 300
    for distance in (15, 25):  # the rim of A and of B at their new places
        rim = along(view, pose, distance, 3)
        row, column = int(rim.y()), int(rim.x())
        assert changed[row - 2 : row + 3, column - 2 : column + 3].any()
    window.views.overlays.set_visible(True)
    release(view, along(view, pose, 15, 2), SHIFT)


def near(image, colour) -> int:
    """How many pixels of a picture have nearly this colour."""
    difference = np.abs(image.astype(int) - np.array(colour.getRgb()[:3])).max(axis=2)
    return int(np.count_nonzero(difference < 12))


@pytest.mark.parametrize("tilt", [0.0, 30.0])
@pytest.mark.parametrize("bent", [False, True])
def test_a_drag_shows_whether_it_docks_and_leaves_no_trace(window, tilt, bent):
    """Two Lenses pushed together: with the same surface green, else red. What is painted lies in
    the areas that are painted again, and nothing of it stays."""
    view = window.views.field_view
    pose = add_rail(window, tilt)
    glass = CustomIndexMaterial(refractive_index=1.5)
    lens = Lens(
        radius_1=20e-6,
        radius_2=-20e-6,
        centre_thickness=3e-6,
        clear_aperture=9e-6,
        material=glass,
    )
    second = replace(lens, radius_1=-20e-6 if not bent else 20e-6, radius_2=math.inf)
    for path, element in ((FIRST, lens), (SECOND, second)):
        old = node_at(window.document.project, path)
        window.document.apply(
            replace_node(window.document.project, path, replace(element, name=old.name))
        )
    window.document.select(SECOND)
    settle()
    middle = placed_on(window)["B"]
    touching = placed_on(window)["A"] + 3
    start, end = along(view, pose, middle, 2), along(view, pose, touching + 0.05, 2)
    press(view, start)
    move(view, along(view, pose, middle - 1, 2))
    settle()
    assert near(pixels(view), REFUSED_COLOUR) == 0  # nothing touches yet
    move(view, end)
    settle()
    text = window.statusBar().currentMessage()
    assert ("cemented to A" in text) is not bent
    assert (near(pixels(view), REFUSED_COLOUR) > 10) is bent
    window.views.overlays.set_visible(False)
    settle()
    during = pixels(view)
    _, shown = view.plot_widget._viewport()
    covered = np.zeros(during.shape[:2], dtype=bool)
    for area in view.plot_widget._moving_areas:
        area = area.translated(shown.topLeft())
        covered[area.top() : area.bottom() + 1, area.left() : area.right() + 1] = True
    dragging = window.views.dragging
    outline, dragging.outline = dragging.outline, type(dragging.outline)()
    changed = np.any(pixels(view) != during, axis=2)
    dragging.outline = outline
    assert changed.any() and not np.any(changed & ~covered)
    window.views.overlays.set_visible(True)
    release(view, end)
    settle()
    assert node_at(window.document.project, AXIS_PATH).entries[1].gap == 0.0
    painted = pixels(view)
    view.plot_widget.viewport().repaint()  # all of it anew
    settle()
    np.testing.assert_array_equal(pixels(view), painted)
    assert near(painted, REFUSED_COLOUR) == near(painted, GUIDE_COLOUR) == 0
    assert len(window.views.overlays.contacts()) == 1


@pytest.mark.parametrize("angle", [0.0, 0.7])
def test_the_rays_of_a_grating_follow_a_drag_and_leave_no_trace(window, angle):
    """What is painted lies in the area that is painted again, which is the whole view: hundreds of
    small ones along the rays made the drag slow. At rest, a tooltip names a ray."""
    view = window.views.field_view
    project = window.document.project
    node = builder_node(BuilderItem.DIFFRACTION_GRATING, project.scene, 0.0, 0.0)
    middle = 0.5 * project.scene.width, 0.45 * project.scene.height  # [m]
    added = add_node(project, replace(node, pose=Pose(*middle, angle)))
    window.document.apply(added)
    settle()
    overlays = window.views.overlays
    rays = overlays.order_rays()
    assert len(rays) == 6
    ray = rays[2]
    point = tuple(0.3 * start + 0.7 * end for start, end in zip(ray.start, ray.end, strict=True))
    assert any(text.startswith("Order +1 of") for text in overlays.texts_at(*point, 1e-7))
    assert overlays.texts_at(*ray.start, 1e-7) == ()  # where all rays meet

    window.views.overlays.set_visible(False)
    settle()
    without = pixels(view)
    window.views.overlays.set_visible(True)
    settle()
    on_the_ray = position(view, *point)
    row, column = int(on_the_ray.y()), int(on_the_ray.x())
    around = np.s_[row - 2 : row + 3, column - 2 : column + 3]
    assert np.any(pixels(view)[around] != without[around])

    start = position(view, *middle)
    press(view, start)
    move(view, start + QPointF(15, 4))
    move(view, start + QPointF(33, 9))
    settle()
    outline = window.views.dragging.outline
    assert overlays.order_rays() == () and len(outline._order_rays) == 6
    assert outline._order_rays[0].start != rays[0].start
    during = pixels(view)
    _, shown = view.plot_widget._viewport()
    covered = np.zeros(during.shape[:2], dtype=bool)
    for area in view.plot_widget._moving_areas:
        area = area.translated(shown.topLeft())
        covered[area.top() : area.bottom() + 1, area.left() : area.right() + 1] = True
    assert len(view.plot_widget._moving_areas) <= 2  # where it was, and where it is
    dragging = window.views.dragging
    dragging.outline = type(outline)()
    changed = np.any(pixels(view) != during, axis=2)
    dragging.outline = outline
    assert np.count_nonzero(changed) > 1000 and not np.any(changed & ~covered)
    release(view, start + QPointF(33, 9))
    settle()
    assert [each.start for each in overlays.order_rays()] == [
        each.start for each in selected_order_rays(window.document.project.scene, added.selection)
    ]
    painted = pixels(view)
    view.plot_widget.viewport().repaint()  # all of it anew
    settle()
    np.testing.assert_array_equal(pixels(view), painted)


def test_the_marks_move_with_a_flat_mirror_and_none_stays_behind(window):
    """The view draws none of its own while a flat mirror is dragged, as it may turn the light of
    any. A selected one shows the focal points on axes that it reflects."""
    window.document.open(load_project(NEWTONIAN))
    window.views.fit_scene()
    settle()
    overlays, view = window.views.overlays, window.views.intensity_view
    flat = replace(LENS_PATH, index=1)
    window.document.select(flat)
    settle()
    at_rest = overlays.marks()
    assert at_rest and {mark.owner for mark in at_rest} == {"Main mirror"}
    texts = overlays.texts_at(at_rest[0].x, at_rest[0].y, 1e-7)
    assert any("reflected by Flat mirror" in text for text in texts)
    pose = pose_of(window, flat)
    start = position(view, pose.x, pose.y)
    press(view, start)
    move(view, start + QPointF(12, 0))
    move(view, start + QPointF(25, 0))
    settle()
    moving = window.views.dragging.outline._marks
    assert overlays.marks() == () and {mark.owner for mark in moving} == {"Main mirror"}
    assert moving[0].x - at_rest[0].x > 10e-7
    assert near(pixels(view), MARK_COLOUR) + near(pixels(view), GROUP_COLOURS[1]) > 10
    window.views.dragging.cancel()
    release(view, start)
    settle()
    assert overlays.marks() == at_rest and is_idle(window)
    # a drop leaves them where the drag has shown them
    drag(view, start, start + QPointF(12, 0), start + QPointF(25, 0))
    settle()
    assert set(overlays.marks()) == set(moving)


def test_arrow_keys_along_the_axis_are_one_edit(window):
    view = window.views.field_view
    add_rail(window)
    window.document.select(FIRST)
    settle()
    before = window.document.project
    view.plot_widget.setFocus()
    QTest.keyClick(view.plot_widget, Key.Key_Up)
    assert window.document.project is before
    assert "only moves along it" in window.statusBar().currentMessage()
    for _ in range(3):
        QTest.keyClick(view.plot_widget, Key.Key_Right)
    assert placed_on(window) == pytest.approx({"A": 11.3, "B": 21}, abs=1e-6)
    window.undo()
    assert window.document.project.scene == before.scene


def test_a_size_of_an_attached_element(window):
    view = window.views.field_view
    add_rail(window)
    window.document.select(FIRST)
    settle()
    found = shape_handles_in(window, view)
    assert set(found) == {"width", "height"}
    drag(view, found["width"], found["width"] + QPointF(30, 0))
    grown = 30 * view.scale()  # [µm]
    assert value_at(window, ("geometry", "width")) * 1e6 == pytest.approx(2 + grown, abs=0.051)
    expected = {"A": 11 + grown / 2, "B": 21 + grown}
    assert placed_on(window) == pytest.approx(expected, abs=0.051)
    window.undo()
    assert placed_on(window) == pytest.approx({"A": 11, "B": 21}, abs=1e-6)


def test_detach_and_remove_axis_in_the_menus(window):
    detach, remove = window.detach_action, window.remove_axis_action
    add_rail(window)
    before = window.document.project.scene.placed_optical_elements()
    for path, can_detach, can_remove in (
        (LENS_PATH, False, False),
        (SOURCE_PATH, False, False),
        (FIRST, True, False),
        (AXIS_PATH, False, True),
        (None, False, False),
    ):
        window.document.select(path)
        assert (detach.isEnabled(), remove.isEnabled()) == (can_detach, can_remove), path
    window.document.select(FIRST)
    detach.trigger()
    settle()
    assert window.document.undo_label == "Detach A"
    assert window.document.selection == replace(AXIS_PATH, index=3)
    window.undo()
    window.document.select(AXIS_PATH)
    remove.trigger()
    settle()
    assert window.document.project.scene.optical_elements == before
    assert window.document.selection is None


# ============================================
# SNAPPING TO OTHER NODES
# ============================================


def painted_beyond(window, view):
    """(how many pixels the dragged outline changes, whether one of them is outside the area that is
    painted again, a picture with the outline)."""
    window.views.overlays.set_visible(False)
    settle()
    with_outline = pixels(view)
    viewport, shown = view.plot_widget._viewport()
    covered = np.zeros(with_outline.shape[:2], dtype=bool)
    for area in view.plot_widget._moving_areas:
        area = area.translated(shown.topLeft())
        covered[area.top() : area.bottom() + 1, area.left() : area.right() + 1] = True
    dragging = window.views.dragging
    outline, dragging.outline = dragging.outline, type(dragging.outline)()
    changed = np.any(pixels(view) != with_outline, axis=2)
    dragging.outline = outline
    window.views.overlays.set_visible(True)
    return np.count_nonzero(changed), bool(np.any(changed & ~covered)), with_outline


def is_green(picture, point):
    """Whether something in the colour of the guide lines is within 2 px of a point [px]."""
    row, column = round(point.y()), round(point.x())
    near = picture[row - 2 : row + 3, column - 2 : column + 3].astype(int)
    return bool((np.abs(near - np.array(GUIDE_COLOUR.getRgb()[:3])).max(axis=2) < 60).any())


def test_a_point_source_snaps_to_a_mark_with_a_ring_around_it(window):
    view = window.views.field_view
    lens = replace(node_at(window.document.project, LENS_PATH), pose=Pose(30e-6, 12e-6, 0.3))
    project = replace_node(window.document.project, LENS_PATH, lens, "").project
    point = builder_node(BuilderItem.POINT_SOURCE, project.scene, 80e-6, 5e-6)
    edit = add_node(project, point)
    window.document.apply(edit)
    settle()
    assert window.document.selection == edit.selection
    mark = next(
        mark
        for mark in scene_focal_marks(edit.project.scene)
        if mark.kind is MarkKind.EXPECTED_FOCUS and mark.x > 30e-6
    )
    at_mark, start = position(view, mark.x, mark.y), pixel(view, 80, 5)
    press(view, start)
    move(view, start + QPointF(20, 0))
    move(view, at_mark + QPointF(3, -3))
    settle()
    assert window.statusBar().currentMessage().endswith("at the expected focus of Lens 1")
    changed, beyond, picture = painted_beyond(window, view)
    assert changed > 150 and not beyond
    for way in (QPointF(SNAP_RING_RADIUS, 0), QPointF(0, -SNAP_RING_RADIUS)):
        assert is_green(picture, at_mark + way)
    release(view, at_mark + QPointF(3, -3))
    pose = pose_of(window, edit.selection)
    assert (pose.x, pose.y) == pytest.approx((mark.x, mark.y), rel=0, abs=1e-12)
    assert window.document.undo_label == "Move Point Source 1" and is_idle(window)
    window.undo()
    drag(view, start, at_mark + QPointF(3, -3), modifiers=ALT)
    assert pose_of(window, edit.selection).x != pytest.approx(mark.x, rel=0, abs=1e-7)


def test_a_ring_shows_where_two_axes_cross(window):
    """A Probe on the line of one axis, near where the second one crosses it."""
    view = window.views.field_view
    add_rail(window)
    upright = OpticalAxis(name="Upright", pose=Pose(76.03e-6, 25e-6, -math.pi / 2), entries=())
    project = add_node(window.document.project, upright).project
    probe = builder_node(BuilderItem.PROBE, project.scene, 85e-6, 20e-6)
    edit = add_node(project, probe)
    window.document.apply(edit)
    settle()
    start, crossing = pixel(view, 85, 20), pixel(view, 76.03, 5)
    press(view, start)
    move(view, start + QPointF(0, 20))
    near = crossing + QPointF(3, -2)  # nearer to the rail than to the other axis
    move(view, near)
    settle()
    assert window.statusBar().currentMessage().endswith("at the crossing with Upright")
    _, beyond, picture = painted_beyond(window, view)
    assert not beyond
    for way in (QPointF(0, SNAP_RING_RADIUS), QPointF(0, -SNAP_RING_RADIUS)):
        assert is_green(picture, crossing + way)
    release(view, near)
    pose = pose_of(window, edit.selection)
    assert (pose.x, pose.y) == pytest.approx((76.03e-6, 5e-6), rel=0, abs=1e-12)


def test_a_line_leads_to_the_node_with_the_same_x(window):
    view = window.views.field_view
    window.document.apply(place_node(window.document.project, CIRCLE_PATH, Pose(60.03e-6, 6e-6)))
    window.document.select(LENS_PATH)
    settle()
    start, end = pixel(view, 30, 16.5), pixel(view, 60.03, 26) + QPointF(3, 0)
    press(view, start)
    move(view, end)
    settle()
    assert window.statusBar().currentMessage().endswith("same x as Circle 1")
    _, beyond, picture = painted_beyond(window, view)
    assert not beyond
    assert is_green(picture, pixel(view, 60.03, 6)) and is_green(picture, pixel(view, 60.03, 13))
    release(view, end)
    assert pose_of(window).x == 60.03e-6
    # what the view doesn't show attracts nothing
    window.undo()
    window.views.show_area((60.0, 30.0), 0.01)
    settle()
    start = pixel(view, 60.3, 29)
    window.document.apply(place_node(window.document.project, LENS_PATH, Pose(60.3e-6, 28e-6)))
    settle()
    drag(view, start, pixel(view, 60.07, 30.5))
    assert pose_of(window).x == pytest.approx(60.1e-6, rel=0, abs=0.051e-6)


def test_two_lenses_on_an_axis_become_afocal_by_a_drag(window):
    view = window.views.field_view
    project = window.document.project
    lens = replace(
        builder_node(BuilderItem.BICONVEX_LENS, project.scene, 0.0, 0.0),
        pose=None,
        clear_aperture=6e-6,
        centre_thickness=2e-6,
    )
    lenses = [replace(lens, radius_1=radius, radius_2=-radius) for radius in (15e-6, 30e-6)]
    entries = tuple(
        AxisEntry(gap=gap, element=each) for gap, each in zip((5e-6, 20e-6), lenses, strict=True)
    )
    window.document.apply(
        add_node(project, OpticalAxis(name="Rail", pose=Pose(10e-6, 27e-6), entries=entries))
    )
    window.document.select(SECOND)
    settle()

    def system():
        axis = node_at(window.document.project, AXIS_PATH)
        return axis, lens_system(axis, project.scene.design_wavelength)

    axis, before = system()
    front = lens_system(axis, project.scene.design_wavelength, 0, 1)
    rear = lens_system(axis, project.scene.design_wavelength, 1)
    gap = front.distance_behind + rear.distance_before  # [m]
    assert not before.is_afocal
    start = position(view, 10e-6 + 28e-6, 27e-6)
    end = start + QPointF((gap - 20e-6) / (view.scale() * 1e-6) + 4, 0)
    press(view, start)
    move(view, end)
    settle()
    assert "focal point meets that of Lens" in window.statusBar().currentMessage()
    release(view, end)
    axis, after = system()
    assert axis.entries[1].gap == pytest.approx(gap, rel=0, abs=1e-12) and after.is_afocal
    window.undo()
    assert system()[1] == before


# ============================================
# INTERRUPTIONS
# ============================================


def begin(window):
    """A drag of the Lens under way. Returns the view and where the mouse is [px]."""
    view = window.views.field_view
    start = pixel(view, 30, 14)
    press(view, start)
    move(view, start + QPointF(60, 20))
    assert window.views.dragging.active and window.precomputes._held
    return view, start + QPointF(60, 20)


def test_esc_cancels_the_drag_and_keeps_the_selection(window):
    before = window.document.project
    view, point = begin(window)
    QTest.keyClick(view.plot_widget, Key.Key_Escape)
    assert not window.views.dragging.active
    # Esc still down repeats, and the button is still down too
    repeated = QKeyEvent(Event.KeyPress, Key.Key_Escape, Qt.KeyboardModifier.NoModifier, "", True)
    QApplication.sendEvent(view.plot_widget, repeated)
    centre = view.centre()
    move(view, point + QPointF(80, 0))
    release(view, point + QPointF(80, 0))
    settle()
    assert window.document.project is before and window.document.undo_label is None
    assert window.document.selection == LENS_PATH and is_idle(window)
    assert view.centre() == centre  # it doesn't go on as a pan
    QTest.keyClick(view.plot_widget, Key.Key_Escape)
    assert window.document.selection is None


@pytest.mark.parametrize(
    ("key", "modifiers"),
    [
        (Key.Key_Z, Qt.KeyboardModifier.ControlModifier),
        (Key.Key_Delete, Qt.KeyboardModifier.NoModifier),
        (Key.Key_D, Qt.KeyboardModifier.ControlModifier),
        (Key.Key_Right, Qt.KeyboardModifier.NoModifier),
        (Key.Key_Space, Qt.KeyboardModifier.NoModifier),
        (Key.Key_Home, Qt.KeyboardModifier.NoModifier),
    ],
)
def test_no_other_key_does_anything_during_a_drag(window, key, modifiers):
    window.document.apply(place_node(window.document.project, CIRCLE_PATH, Pose(61e-6, 15e-6)))
    window.document.select(LENS_PATH)
    settle()
    before = window.document.project
    view, point = begin(window)
    QTest.keyClick(view.plot_widget, key, modifiers)
    settle()
    assert window.document.project is before and window.views.dragging.active
    release(view, point)
    assert window.document.undo_label == "Move Lens 1" and is_idle(window)
    assert pose_of(window, CIRCLE_PATH) == Pose(61e-6, 15e-6)
    QTest.keyClick(view.plot_widget, Key.Key_Delete)  # and afterwards they work again
    assert window.document.undo_label == "Delete Lens 1"


def test_shift_and_alt_count_as_soon_as_they_are_pressed(window):
    view, point = begin(window)

    def outline():
        return window.views.dragging._placement.node.pose

    free = outline()
    assert free.y != START.y
    QTest.keyPress(view.plot_widget, Key.Key_Shift)
    assert outline() == Pose(free.x, START.y)
    QTest.keyRelease(view.plot_widget, Key.Key_Shift, SHIFT)
    assert outline() == free
    QTest.keyPress(view.plot_widget, Key.Key_Alt)
    assert outline() != free and outline().x == pytest.approx(free.x, abs=0.05e-6)
    QTest.keyRelease(view.plot_widget, Key.Key_Alt, ALT)
    assert outline() == free
    release(view, point)
    assert pose_of(window) == free


def test_letting_go_of_alt_after_a_drag_does_not_open_the_menu_bar(window):
    view, point = begin(window)
    plot = view.plot_widget
    repeated = QKeyEvent(Event.ShortcutOverride, Key.Key_Alt, ALT, "", True)
    first = QKeyEvent(Event.ShortcutOverride, Key.Key_Alt, ALT)
    assert QApplication.sendEvent(plot, first) and first.isAccepted()
    release(view, point, ALT)
    QApplication.sendEvent(plot, repeated)
    assert repeated.isAccepted()
    plain = QKeyEvent(Event.ShortcutOverride, Key.Key_Alt, ALT)
    plain.ignore()
    QApplication.sendEvent(plot, plain)
    assert not plain.isAccepted()  # without a drag, Alt still leads to the menus


def lose_the_release(window, view, point):
    move(view, point + QPointF(5, 5), buttons=NO_BUTTON)


def lose_the_keyboard(window, view, point):
    reason = Qt.FocusReason.ActiveWindowFocusReason
    QApplication.sendEvent(view.plot_widget, QFocusEvent(Event.FocusOut, reason))


def change_the_selection(window, view, point):
    window.document.select(CIRCLE_PATH)
    window.document.select(LENS_PATH)


def close_the_view(window, view, point):
    window.set_view_visible(view.quantity, False)
    window.set_view_visible(view.quantity, True)


@pytest.mark.parametrize(
    "interrupt", [lose_the_release, lose_the_keyboard, change_the_selection, close_the_view]
)
def test_an_interrupted_drag_ends_and_changes_nothing(window, interrupt):
    before = window.document.project.scene
    view, point = begin(window)
    interrupt(window, view, point)
    settle()
    assert not window.views.dragging.active and not window.precomputes._held
    release(view, point)
    settle()
    assert window.document.project.scene is before and is_idle(window)
    drag(view, pixel(view, 30, 14), pixel(view, 40, 14))  # the next one works
    assert pose_of(window).x == pytest.approx(40e-6) and is_idle(window)


def test_a_change_of_the_scene_ends_the_drag(window):
    view, point = begin(window)
    window.document.apply(place_node(window.document.project, CIRCLE_PATH, Pose(50e-6, 9e-6)))
    release(view, point)
    assert pose_of(window) == START and is_idle(window)


def test_a_second_press_after_a_lost_release_starts_anew(window):
    view, _ = begin(window)
    start = pixel(view, 30, 18)
    drag(view, start, start + QPointF(0, 40))
    assert pose_of(window).x == START.x and pose_of(window).y < START.y
    window.undo()
    assert window.document.undo_label is None and is_idle(window)


def test_other_buttons_during_a_drag_do_nothing(window):
    view, point = begin(window)
    centre = view.centre()
    for button in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
        send(view, Event.MouseButtonPress, point, button, LEFT | button)
        move(view, point + QPointF(20, 0), buttons=LEFT | button)
        assert window.views.dragging.active
        send(view, Event.MouseButtonRelease, point, button, LEFT)
        assert window.views.dragging.active
    # the left one goes first
    middle = Qt.MouseButton.MiddleButton
    send(view, Event.MouseButtonPress, point, middle, LEFT | middle)
    send(view, Event.MouseButtonRelease, point, LEFT, middle)
    assert window.document.undo_label == "Move Lens 1" and is_idle(window)
    move(view, point + QPointF(50, 0), buttons=middle)
    send(view, Event.MouseButtonRelease, point, middle, NO_BUTTON)
    settle()
    assert view.centre() == centre and is_idle(window)


def test_a_left_press_while_the_middle_button_pans_goes_on_panning(window):
    view = window.views.field_view
    middle = Qt.MouseButton.MiddleButton
    start, centre = pixel(view, 30, 14), view.centre()
    send(view, Event.MouseButtonPress, start, middle, middle)
    move(view, start + QPointF(20, 0), buttons=middle)
    send(view, Event.MouseButtonPress, start + QPointF(20, 0), LEFT, LEFT | middle)
    move(view, start + QPointF(60, 0), buttons=LEFT | middle)
    send(view, Event.MouseButtonRelease, start + QPointF(60, 0), LEFT, middle)
    send(view, Event.MouseButtonRelease, start + QPointF(60, 0), middle, NO_BUTTON)
    settle()
    assert pose_of(window) == START and view.centre()[0] < centre[0] and is_idle(window)


def test_releasing_outside_the_window_puts_the_node_there(window):
    view, _ = begin(window)
    outside = pixel(view, 30, 14) + QPointF(-3000, 0)
    move(view, outside)
    release(view, outside)
    settle()
    assert pose_of(window).x < 0 and window.document.selection == LENS_PATH and is_idle(window)
    window.undo()
    assert pose_of(window) == START


# ============================================
# THE PRECOMPUTE
# ============================================


def wait(duration):
    """Let the event loop run for a wall-clock time [s]."""
    end = time.perf_counter() + duration
    while time.perf_counter() < end:
        QApplication.processEvents()
        time.sleep(0.005)


@pytest.mark.parametrize("cancelled", [False, True])
def test_no_precompute_starts_during_a_drag_and_one_after_its_end(window, cancelled):
    jobs = window.worker.jobs
    loop = control_delays(window)
    window.document.apply(place_node(window.document.project, CIRCLE_PATH, Pose(61e-6, 15e-6)))
    window.document.select(LENS_PATH)  # that Edit's Precompute is waiting
    view, point = begin(window)
    loop.advance(10 * EDIT_DELAY)
    assert len(jobs) == 1 and window.precomputes.phase is PrecomputePhase.SETTLING
    if cancelled:
        QTest.keyClick(view.plot_widget, Key.Key_Escape)
    release(view, point)
    settle()
    loop.advance(0.98 * EDIT_DELAY)
    assert len(jobs) == (2 if cancelled else 1)
    loop.advance(10 * EDIT_DELAY)
    assert len(jobs) == 2 and jobs[1].project.scene == window.document.project.scene


# ============================================
# ARROW KEYS AND TYPING
# ============================================


def test_arrow_keys_move_the_node_while_a_view_has_the_keyboard(window):
    plot = window.views.intensity_view.plot_widget
    plot.setFocus()
    keys = [Key.Key_Right] * 3 + [Key.Key_Up] * 2 + [Key.Key_Left]
    for key in keys:
        QTest.keyClick(plot, key)
    pose = pose_of(window)
    assert (pose.x, pose.y) == (30.2e-6, 16.7e-6)
    assert window.document.undo_label == "Move Lens 1" and window.document.selection == LENS_PATH
    QTest.keyClick(plot, Key.Key_Down, Qt.KeyboardModifier.ControlModifier)  # in the tree's order
    assert window.document.undo_label == "Move Lens 1 down"
    window.undo()
    window.undo()
    assert pose_of(window) == START and window.document.undo_label is None


def test_arrow_keys_elsewhere_do_not_move_the_node(window):
    window.tree.setFocus()
    QTest.keyClick(window.tree, Key.Key_Down)
    assert window.document.selection == CIRCLE_PATH
    window.document.select(LENS_PATH)
    settle()
    field = field_of(window, "pose", "x")
    field.setFocus()
    QTest.keyClick(field, Key.Key_Right)
    assert pose_of(window) == START and window.document.undo_label is None


def field_of(window, *path):
    lines = window.properties._lines
    return next(line.widget_for(path) for line in lines if line.widget_for(path) is not None)


def type_into(field, text):
    QTest.mouseClick(field, LEFT)
    field.selectAll()
    QTest.keyClicks(field, text)


def test_the_panel_shows_round_numbers_after_a_drag(window):
    view = window.views.field_view
    start = pixel(view, 30, 14)
    drag(view, start, start + QPointF(77, 41))
    for name in "xy":
        whole, _, fraction = field_of(window, "pose", name).text().partition(".")
        assert whole.isdigit() and len(fraction) <= 1


def test_a_press_applies_what_is_being_typed_before_the_drag(window):
    view = window.views.field_view
    type_into(field_of(window, "clear_aperture"), "10")
    start = pixel(view, 30, 16.5)
    drag(view, start, start + QPointF(100, 0))
    node = node_at(window.document.project, LENS_PATH)
    assert node.clear_aperture == 10e-6 and node.pose.x > 35e-6
    assert window.document.undo_label == "Move Lens 1"
    window.undo()
    assert node_at(window.document.project, LENS_PATH).clear_aperture == 10e-6


@pytest.mark.parametrize("way", ["mouse", "arrow keys"])
def test_moving_keeps_an_invalid_draft(window, way):
    view = window.views.field_view
    type_into(field_of(window, "clear_aperture"), "1000")
    start = pixel(view, 30, 16.5)
    if way == "mouse":
        drag(view, start, start + QPointF(100, 0))
    else:
        view.plot_widget.setFocus()
        QTest.keyClick(view.plot_widget, Key.Key_Right)
    assert pose_of(window).x > START.x and window.properties.has_draft
    assert field_of(window, "clear_aperture").text() == "1000"
    assert field_of(window, "pose", "x").text() != "30"


def test_moving_drops_a_draft_of_the_position_and_says_so(window):
    view = window.views.field_view
    type_into(field_of(window, "pose", "x"), "here")
    start = pixel(view, 30, 16.5)
    drag(view, start, start + QPointF(100, 0))
    assert not window.properties.has_draft and pose_of(window).x > START.x
    assert "Not applied" in window.statusBar().currentMessage()


def test_moving_a_source_keeps_the_grid(window):
    view = window.views.field_view
    window.document.select(SOURCE_PATH)
    settle()
    cell_size = window.document.project.scene.cell_size
    start = position(view, SOURCE_X, 14e-6)
    drag(view, start, start + QPointF(40, 3))
    assert pose_of(window, SOURCE_PATH).x > SOURCE_X
    assert window.document.project.scene.cell_size == cell_size


@pytest.mark.parametrize("way", ["the button in the status bar", "the Simulation settings"])
def test_simulation_settings_survive_every_edit_in_the_views(window, way):
    """The views once kept the settings from before, and the next drag or new node brought them
    back: the automatic Precompute switched itself on again (WP2.9)."""
    simulation = window.document.project.simulation
    if way == "the button in the status bar":
        QTest.mouseClick(window.precompute_bar.automatic_button, LEFT)
        changed = replace(simulation, auto_precompute=False)
    else:
        changed = replace(simulation, auto_precompute=False, duration=2 * simulation.duration)
        window.document.apply(
            replace_node(window.document.project, SIMULATION_PATH, changed, "Change")
        )
        window.document.select(LENS_PATH)
    settle()
    assert window.document.project.simulation == changed

    view = window.views.field_view
    start = position(view, START.x, START.y)
    drag(view, start, start + QPointF(30, 0), start + QPointF(60, 0))
    assert pose_of(window) != START
    assert window.document.project.simulation == changed

    nodes = len(window.document.project.scene.optical_elements)
    window.builder.double_clicked.emit(BuilderItem.CIRCLE)
    settle()
    assert len(window.document.project.scene.optical_elements) == nodes + 1
    assert window.document.project.simulation == changed

    QTest.keyClick(view.plot_widget, Key.Key_Left)
    assert window.document.project.simulation == changed
    assert not window.precompute_bar.automatic_button.isChecked()


# ============================================
# SEVERAL WAVELENGTHS
# ============================================


def in_white_light(window, abbe_number=10.0):
    """The Source emits the Spectrum, and the Lens spreads colours more than any glass."""
    project = window.document.project
    source = replace(node_at(project, SOURCE_PATH), wavelength=SPECTRUM)
    glass = CustomIndexMaterial(refractive_index=1.7, abbe_number=abbe_number)
    lens = replace(node_at(project, LENS_PATH), material=glass)
    project = replace_node(project, SOURCE_PATH, source).project
    window.document.apply(replace_node(project, LENS_PATH, lens))
    window.document.select(LENS_PATH)
    settle()


def test_the_crosshairs_of_the_wavelengths_follow_a_drag_and_leave_no_trace(window):
    """Moved, bent and dropped on an Optical Axis. At rest, a tooltip names the wavelength."""
    in_white_light(window)
    overlays, view = window.views.overlays, window.views.intensity_view
    at_rest = overlays.light_marks()
    assert len(at_rest) == 6 and {mark.colour for mark in at_rest} == {
        "#ff0000",
        "#00ff00",
        "#0000ff",
    }
    for mark in at_rest:
        texts = overlays.texts_at(mark.x, mark.y, 1e-8)
        assert mark.text in texts
        spot = position(view, mark.x, mark.y)
        if view.plot_widget.viewport().rect().contains(spot.toPoint()):
            row, column = int(spot.y()), int(spot.x())
            around = pixels(view)[row - 7 : row + 8, column - 7 : column + 8]
            shown = QColor(line_colour(mark.colour)).getRgb()[:3]
            assert (np.abs(around.astype(int) - shown).max(axis=2) < 40).any(), mark.text

    pose = pose_of(window, LENS_PATH)
    start = position(view, pose.x, pose.y)
    press(view, start)
    move(view, start + QPointF(15, 4))
    move(view, start + QPointF(33, 9))
    settle()
    outline = window.views.dragging.outline
    moving = outline._light_marks
    assert overlays.light_marks() == () and len(moving) == 6
    assert moving[0].x - at_rest[0].x > 1e-6  # [m]
    changed, beyond, _ = painted_beyond(window, view)
    assert changed > 100 and not beyond
    release(view, start + QPointF(33, 9))
    settle()
    assert overlays.light_marks() == moving
    painted = pixels(view)
    view.plot_widget.viewport().repaint()  # all of it anew
    settle()
    np.testing.assert_array_equal(pixels(view), painted)

    before = overlays.light_marks()
    drag(view, *(shape_handles_in(window, view)["radius_1"] + QPointF(x, 0) for x in (0, 5, 9)))
    assert len(overlays.light_marks()) == 6 and overlays.light_marks() != before


def test_the_crosshairs_of_a_lens_that_is_dragged_along_its_axis(window):
    in_white_light(window)
    lens = replace(node_at(window.document.project, LENS_PATH), pose=None)
    axis = OpticalAxis(pose=Pose(5e-6, 8e-6), entries=[AxisEntry(gap=20e-6, element=lens)])
    added = add_node(window.document.project, axis)
    window.document.apply(added)
    path = replace(added.selection, attached_index=0)
    window.document.select(path)
    settle()
    overlays, view = window.views.overlays, window.views.field_view
    assert len(overlays.light_marks()) == 6
    (placed,) = node_at(window.document.project, added.selection).placed_elements()
    start = position(view, placed.pose.x, placed.pose.y)
    press(view, start)
    move(view, start + QPointF(15, 0))
    move(view, start + QPointF(40, 0))
    settle()
    moving = window.views.dragging.outline._light_marks
    release(view, start + QPointF(40, 0))
    settle()
    assert len(moving) == 6 and overlays.light_marks() == moving


def test_the_rays_of_a_grating_have_the_colours_of_the_light(window):
    in_white_light(window)
    project = window.document.project
    node = builder_node(BuilderItem.DIFFRACTION_GRATING, project.scene, 60e-6, 16.5e-6)
    window.document.apply(add_node(project, node))
    settle()
    rays = window.views.overlays.order_rays()
    assert len(rays) == 14
    view = window.views.intensity_view
    for ray in rays:
        if ray.order == 1 and not ray.is_reflected:
            middle = [(a + b) / 2 for a, b in zip(ray.start, ray.end, strict=True)]  # [m]
            spot = position(view, *middle)
            row, column = int(spot.y()), int(spot.x())
            around = pixels(view)[row - 3 : row + 4, column - 3 : column + 4].astype(int)
            strongest = "#ff0000 #00ff00 #0000ff".split().index(ray.colour)
            others = np.delete(around, strongest, axis=2).max(axis=2)
            assert (around[..., strongest] - others).max() > 60, ray.text


def test_a_dragged_grating_is_drawn_once_for_both_views(window):
    """Its many bars and rays take too long to be drawn for each view and each new Frame. After a
    zoom, no old picture shows, and nothing is kept after the drag."""
    in_white_light(window)
    project = window.document.project
    node = builder_node(BuilderItem.DIFFRACTION_GRATING, project.scene, 60e-6, 16.5e-6)
    window.document.apply(add_node(project, node))
    settle()
    views = window.views.views
    view = window.views.field_view
    start = position(view, 60e-6, 16.5e-6)
    press(view, start)
    move(view, start + QPointF(12, 0))
    settle()
    outline = window.views.dragging.outline  # every drag has its own
    count = outline.picture_count
    move(view, start + QPointF(40, 10))
    settle()
    assert outline.picture_count == count + 1
    painted = [pixels(each) for each in views]
    for each in views:
        each.plot_widget.viewport().repaint()  # as for a new Frame
    settle()
    assert outline.picture_count == count + 1
    for each, before in zip(views, painted, strict=True):
        np.testing.assert_array_equal(pixels(each), before)
        changed, beyond, _ = painted_beyond(window, each)
        assert changed > 100 and not beyond

    (low, high), _ = view.view_box.viewRange()  # [µm]
    window.views.show_area(((low + high) / 2, 16.5), (high - low) / 2 / 1.0e6)
    settle()
    assert outline.picture_count > count + 1
    release(view, start + QPointF(40, 10))
    settle()
    assert outline._pictures == [] and outline._spare_images == []


@pytest.mark.parametrize("ratio", [1.0, 1.25, 1.5, 2.0])
def test_a_picture_serves_a_view_only_if_it_shows_all_of_it(ratio):
    pixel = 0.1e-6  # [m]
    picture = Viewport(-4 * pixel, 4 * pixel, pixel, (108, 58), ratio)
    view = Viewport(0.0, 0.0, pixel, (100, 50), ratio)
    assert _place_in(picture, view) == QPointF(4.0, 4.0)
    beside = _place_in(picture, replace(view, top=0.4 * pixel, size=(100, 51)))
    assert beside.x() == 4.0 and abs(beside.y() - 3.6) <= 0.5 / ratio
    assert (beside.y() * ratio).is_integer()
    for other in (
        replace(view, left=-5 * pixel),
        replace(view, top=6 * pixel),
        replace(view, size=(105, 50)),
        replace(view, pixel_size=1.01 * pixel),
        replace(view, pixel_ratio=ratio + 0.25),
    ):
        assert _place_in(picture, other) is None
