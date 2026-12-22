"""Moving and rotating nodes with the mouse and the arrow keys in the editor window (SPEC §6,
WP2.7): which events drag, pan or select, that a drag is one Edit or none, that no way of
interrupting one leaves it hanging, and that no Precompute starts during it.

Offscreen, with a fake worker whose Frames are white. The arithmetic is tested without Qt in
``test_app_node_dragging.py``.
"""

import math
import os
import sys
import time
from dataclasses import replace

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
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QFocusEvent, QKeyEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    EDIT_DELAY,
    SIMULATION_PATH,
    BuilderItem,
    PrecomputePhase,
    add_node,
    node_at,
    place_node,
    replace_node,
    rotation_handle,
)
from wave_dojo.gui import node_dragging  # noqa: E402
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.gui.overlays import GUIDE_COLOUR  # noqa: E402
from wave_dojo.model import (  # noqa: E402
    AxisEntry,
    BasicShape,
    CustomIndexMaterial,
    OpticalAxis,
    Pose,
    Rectangle,
)

Key, Event = Qt.Key, QEvent.Type
SHIFT, ALT = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.AltModifier
AXIS_PATH = replace(CIRCLE_PATH, index=2)
START = Pose(30e-6, 16.5e-6)  # of the Lens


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
    """Shows a finished Precompute, paused, with the Lens selected."""
    monkeypatch.setitem(pg.CONFIG_OPTIONS, "mouseRateLimit", 0)
    monkeypatch.setattr(node_dragging, "REPAINT_INTERVAL_MS", 0)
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
@pytest.mark.parametrize("grip", ["move", "rotate"])
def test_only_what_the_outline_covers_is_painted_again(window, grip, zoom):
    """So it must know of every pixel it draws, or it would leave a trace. The views' own picture
    can't be read offscreen, so the pixels it changes are compared with the area it reports."""
    if zoom is not None:
        window.views.show_area((33.0, 24.0), zoom)
        settle()
    view = window.views.field_view
    plot, dragging = view.plot_widget, window.views.dragging
    start = pixel(view, 30, 22) if grip == "move" else handle_in(window, view)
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
        assert np.count_nonzero(changed) > 200 and not np.any(changed & ~covered)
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


def test_a_node_on_an_optical_axis_stays_and_the_status_bar_says_why(window):
    view = window.views.field_view
    add_axis(window)
    attached = replace(AXIS_PATH, attached_index=0)
    window.document.select(attached)
    settle()
    before, centre = window.document.project, view.centre()
    start = pixel(view, 76, 9)
    drag(view, start, start + QPointF(50, 0))
    assert "on an Optical Axis" in window.statusBar().currentMessage()
    window.statusBar().clearMessage()
    QTest.keyClick(view.plot_widget, Key.Key_Right)
    assert "Gap" in window.statusBar().currentMessage()
    assert window.document.project is before and view.centre() == centre
    window.statusBar().clearMessage()
    assert is_idle(window)

    window.document.select(AXIS_PATH)  # the axis goes with everything on it
    settle()
    drag(view, start, start + QPointF(50, 0))
    assert pose_of(window, AXIS_PATH).x > 72e-6
    start = handle_in(window, view, AXIS_PATH)
    centre = position(view, pose_of(window, AXIS_PATH).x, pose_of(window, AXIS_PATH).y)
    drag(view, start, centre + QPointF(-60, 0))
    assert math.degrees(pose_of(window, AXIS_PATH).angle) == pytest.approx(90)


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
    window.document.apply(place_node(window.document.project, CIRCLE_PATH, Pose(61e-6, 15e-6)))
    window.document.select(LENS_PATH)  # that Edit's Precompute is waiting
    view, point = begin(window)
    wait(1.4 * EDIT_DELAY)
    assert len(jobs) == 1 and window.precomputes.phase is PrecomputePhase.SETTLING
    if cancelled:
        QTest.keyClick(view.plot_widget, Key.Key_Escape)
    release(view, point)
    assert len(jobs) == (2 if cancelled else 1)
    wait(1.2 * EDIT_DELAY)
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
