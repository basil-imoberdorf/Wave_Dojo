"""Resizing the Scene with the mouse in the editor window (SPEC §6, WP3.17): which events drag an
Edge, that the picture stays where it is on the screen, that the drag is one Edit or none, and what
the status bar says of the cost meanwhile.

Offscreen, with a fake worker whose Frames are white. The rules are tested without Qt in
``test_app_edits.py`` and ``test_app_edge_dragging.py``.
"""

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
    LENS_PATH,
    SOURCE_PATH,
    Hands,
    click,
    drag,
    move,
    pixels,
    position,
    press,
    project_with_nodes,
    release,
    settle,
)
from precompute_fakes import control_delays  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    EDIT_DELAY,
    SCENE_PATH,
    BuilderItem,
    Edit,
    NodeGroup,
    NodePath,
    PrecomputePhase,
    add_node,
    builder_node,
    node_at,
    place_node,
)
from wave_dojo.app import precompute_controller as controller_module  # noqa: E402
from wave_dojo.gui import node_dragging  # noqa: E402
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.model import OpticalAxis, Pose  # noqa: E402

Cursor = Qt.CursorShape
ALT = Qt.KeyboardModifier.AltModifier
PROBE_PATH = NodePath(NodeGroup.PROBES, 0)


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
def dialogs():
    dialogs = FakeDialogs()
    dialogs.save_choice = SaveChoice.DISCARD
    return dialogs


@pytest.fixture
def window(application, tmp_path, monkeypatch, dialogs):
    """Shows a finished Precompute of 99 × 33 µm with a Probe, paused, with nothing selected."""
    monkeypatch.setitem(pg.CONFIG_OPTIONS, "mouseRateLimit", 0)
    monkeypatch.setattr(node_dragging, "REPAINT_INTERVAL_MS", 0)
    project = project_with_nodes()
    probe = builder_node(BuilderItem.PROBE, project.scene, 80e-6, 16.5e-6)
    project = add_node(project, probe).project
    window = EditorWindow(FakeWorker(), tmp_path, project, None, dialogs)
    window.resize(1500, 900)
    window.show()
    window.start()
    window.worker.finish()
    settle()
    window.player.pause()
    window.activateWindow()  # offscreen, every window that opens is the active one: the Scope
    settle()
    yield window
    window.close()


def pixel(view, x, y):
    """A point [µm] of the Scene in a view [px]."""
    return position(view, x * 1e-6, y * 1e-6)


def size_of(window):
    """The size of the Scene [µm]."""
    scene = window.document.project.scene
    return scene.width * 1e6, scene.height * 1e6


def zoom_to(window, x, y, scale=0.03):
    """Show the surroundings of a point [µm] at a scale [µm per px]."""
    window.views.show_area((x, y), scale)
    settle()


def is_idle(window):
    """Whether nothing of a drag is left."""
    return (
        not window.views.dragging.active
        and not window.views.overlays.dragging
        and not window.precomputes._held
        and all(view.plot_widget._press is None for view in window.views.views)
        and window.statusBar().currentMessage() == ""
    )


# ============================================
# THE DRAG
# ============================================


@pytest.mark.parametrize("name", ["field_view", "intensity_view"])
@pytest.mark.parametrize(
    ("start", "way", "expected"),  # [µm]
    [
        ((99, 10), (12.34, 3), (111.3, 33)),
        ((50, 33), (3, -6.26), (99, 26.7)),
        ((99, 33), (5.04, 6.26), (104, 39.3)),
    ],
)
def test_the_right_and_top_edge_do_what_typing_the_size_does(
    window, dialogs, name, start, way, expected
):
    view, before = getattr(window.views, name), window.document.project
    begin, end = pixel(view, *start), pixel(view, start[0] + way[0], start[1] + way[1])
    drag(view, begin, begin + QPointF(2, 2), end)
    assert size_of(window) == pytest.approx(expected, abs=1e-9)
    assert window.document.undo_label == "Resize Scene" and is_idle(window)
    assert window.document.selection is None
    dragged = window.document.project
    window.undo()
    assert window.document.project == before and window.document.undo_label is None
    hands = Hands(window, dialogs)
    hands.click_node(SCENE_PATH)
    hands.type(f"{expected[0]:.10g}", "width")
    hands.type(f"{expected[1]:.10g}", "height")
    assert window.document.project == dragged


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("name", ["field_view", "intensity_view"])
def test_the_left_and_bottom_edge(window, dialogs, name, scaled):
    """The nodes move together, or with Scale positions as after typing the size."""
    hands = Hands(window, dialogs)
    if scaled:
        hands.click_node(SCENE_PATH)
        hands.click(hands.widget("scale_positions"))
    view, before = getattr(window.views, name), window.document.project
    begin = pixel(view, 0, 0)
    drag(view, begin, begin + QPointF(-9, 9), pixel(view, -11.2, -5.4))
    width, height = size_of(window)
    assert (width, height) == pytest.approx((110.2, 38.4) if scaled else (110, 38.5), abs=1e-9)
    for path in (LENS_PATH, CIRCLE_PATH, SOURCE_PATH, PROBE_PATH):
        old, new = (node_at(project, path).pose for project in (before, window.document.project))
        expected = (
            (old.x * width / 99, old.y * height / 33) if scaled else (old.x + 11e-6, old.y + 5.5e-6)
        )
        assert (new.x, new.y) == pytest.approx(expected, rel=1e-12)
    window.undo()
    assert window.document.project == before and window.document.undo_label is None


def test_the_keys_alt_and_shift(window):
    view = window.views.field_view
    zoom_to(window, 99, 16)
    begin = pixel(view, 99, 15)
    end = pixel(view, 101.234, 17)
    drag(view, begin, begin + QPointF(9, 0), end, modifiers=ALT)
    assert size_of(window)[0] == pytest.approx(101.234, abs=1e-6)
    window.undo()
    drag(view, begin, begin + QPointF(9, 0), end, modifiers=Qt.KeyboardModifier.ShiftModifier)
    assert size_of(window) == pytest.approx((101.2, 33), abs=1e-9)


def test_esc_leaves_everything(window):
    view, before = window.views.field_view, window.document.project
    begin = pixel(view, 0, 0)
    press(view, begin)
    move(view, begin + QPointF(60, -30))
    settle()
    assert window.views.dragging.active and window.statusBar().currentMessage()
    QTest.keyClick(view.plot_widget, Qt.Key.Key_Escape)
    settle()
    assert is_idle_but_pressed(window)
    move(view, begin + QPointF(90, -30))
    release(view, begin + QPointF(90, -30))
    settle()
    assert (
        window.document.project is before and window.document.undo_label is None and is_idle(window)
    )


def is_idle_but_pressed(window):
    return not window.views.dragging.active and window.statusBar().currentMessage() == ""


def test_the_limit_is_one_cell(window):
    view = window.views.field_view
    begin = pixel(view, 99, 33)
    press(view, begin)
    move(view, begin + QPointF(-3000, 3000))
    settle()
    assert window.statusBar().currentMessage().startswith("Scene 0.1 × 0.1 µm (limit)")
    release(view, begin + QPointF(-3000, 3000))
    settle()
    assert size_of(window) == pytest.approx((0.1, 0.1)) and is_idle(window)
    # and from there back again
    begin = pixel(view, 0.1, 0.1)
    drag(view, begin, begin + QPointF(9, -9), begin + QPointF(90, -60))
    assert min(size_of(window)) > 0.1


# ============================================
# WHAT IS TAKEN
# ============================================


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (0, 10, Cursor.SizeHorCursor),
        (99, 10, Cursor.SizeHorCursor),
        (50, 0, Cursor.SizeVerCursor),
        (50, 33, Cursor.SizeVerCursor),
        (0, 0, Cursor.SizeBDiagCursor),
        (99, 33, Cursor.SizeBDiagCursor),
        (0, 33, Cursor.SizeFDiagCursor),
        (99, 0, Cursor.SizeFDiagCursor),
        (50, 8, Cursor.ArrowCursor),
    ],
)
def test_the_cursor_says_which_way(window, x, y, expected):
    for view in window.views.views:
        move(view, pixel(view, x, y), buttons=Qt.MouseButton.NoButton)
        assert view.plot_widget.viewport().cursor().shape() == expected


def test_what_belongs_to_the_selected_node_comes_before_the_edge(window):
    view = window.views.field_view
    window.document.apply(place_node(window.document.project, CIRCLE_PATH, Pose(97e-6, 10e-6)))
    settle()
    begin = pixel(view, 99, 10)
    assert window.document.selection == CIRCLE_PATH
    drag(view, begin, begin + QPointF(-30, 0), begin + QPointF(-60, 0))
    assert window.document.undo_label == "Move Circle 1"
    assert size_of(window) == pytest.approx((99, 33))
    window.undo()
    # not selected: the Edge, though the circle covers it. A click selects it all the same
    window.document.select(None)
    drag(view, begin, begin + QPointF(30, 0), begin + QPointF(60, 0))
    assert window.document.undo_label == "Resize Scene"
    window.undo()
    window.document.select(None)
    click(view, 98.9e-6, 10e-6)
    assert window.document.selection == CIRCLE_PATH


def test_an_optical_axis_that_starts_at_the_left_edge(window):
    """Selected, its line and its handles go first. Beside it, the Edge is free."""
    view = window.views.field_view
    axis = OpticalAxis(pose=Pose(0.0, 16.5e-6))
    window.document.apply(add_node(window.document.project, axis))
    settle()
    path, begin = window.document.selection, pixel(view, 0, 16.5)
    drag(view, begin, begin + QPointF(0, 20), begin + QPointF(0, 40))
    assert window.document.undo_label.startswith("Move ")
    window.undo()
    begin = pixel(view, 0, 8)
    drag(view, begin, begin + QPointF(-20, 0), pixel(view, -11, 8))
    assert window.document.undo_label == "Resize Scene"
    assert node_at(window.document.project, path).pose.x == pytest.approx(11e-6, abs=1e-12)
    assert window.document.selection == path


def test_a_click_on_an_edge_is_a_click(window):
    window.document.select(LENS_PATH)
    settle()
    click(window.views.field_view, 99e-6, 8e-6)
    assert window.document.undo_label is None and window.document.selection != LENS_PATH


def test_hidden_overlays_leave_the_edges_alone(window):
    view = window.views.field_view
    window.views.overlays.set_visible(False)
    begin, centre = pixel(view, 99, 10), view.centre()
    drag(view, begin, begin + QPointF(-30, 0), begin + QPointF(-60, 0))
    assert window.document.undo_label is None and view.centre()[0] > centre[0]


# ============================================
# THE VIEWS
# ============================================


def on_screen(view, project):
    """Where every node of a Project is in a view [px]."""
    scene = project.scene
    nodes = (*scene.sources, *scene.optical_elements, *scene.probes)
    points = [position(view, node.pose.x, node.pose.y) for node in nodes]
    return np.array([(point.x(), point.y()) for point in points])


def test_a_zoomed_picture_stays_where_it_is(window):
    """Also after undo and redo, and for every Edge."""
    view = window.views.field_view
    zoom_to(window, 0, 16)
    nodes, right = on_screen(view, window.document.project), pixel(view, 99, 0)
    begin = pixel(view, 0, 15)
    drag(view, begin, begin + QPointF(-9, 0), pixel(view, -5.5, 15))
    assert size_of(window)[0] == pytest.approx(104.5)
    for step in (None, window.undo, window.redo):
        if step is not None:
            step()
            settle()
        project = window.document.project
        np.testing.assert_allclose(on_screen(view, project), nodes, atol=1e-6)
        width = project.scene.width * 1e6
        assert pixel(view, width, 0).x() == pytest.approx(right.x(), abs=1e-6)
    window.undo()
    zoom_to(window, 99, 16)
    nodes, left = on_screen(view, window.document.project), pixel(view, 0, 0)
    begin = pixel(view, 99, 15)
    drag(view, begin, begin + QPointF(9, 0), begin + QPointF(90, 0))
    np.testing.assert_allclose(on_screen(view, window.document.project), nodes, atol=1e-6)
    assert pixel(view, 0, 0).x() == pytest.approx(left.x(), abs=1e-6)


def test_views_that_fit_the_scene_fit_the_new_one(window):
    view = window.views.field_view
    begin = pixel(view, 0, 10)
    drag(view, begin, begin + QPointF(-9, 0), pixel(view, -33, 10))
    width = size_of(window)[0]
    assert width == pytest.approx(132)
    assert view.centre() == pytest.approx((width / 2, 16.5), abs=1e-6)
    left, right = pixel(view, 0, 0).x(), pixel(view, width, 0).x()
    size = view.plot_widget.viewport().width()
    assert 0 <= left < right <= size


def image_corner(view):
    """Where the bottom left corner of the Scene of the image is on the screen [px]."""
    item = view.frame_item
    point = item.mapToScene(item.scene_rectangle.topLeft())
    return point.x(), point.y()


@pytest.mark.parametrize("zoomed", [False, True])
def test_waves_from_before_stay_with_the_nodes(window, zoomed):
    """Without automatic Precompute, the Outdated waves are shown on and on, and new Frames of them
    are asked for in their own coordinates."""
    views, loop = window.views, control_delays(window)
    view = views.field_view
    window.set_automatic_precompute(False)
    settle()
    if zoomed:
        zoom_to(window, 5, 3)
    window.player.seek(100)
    settle()
    before = window.document.project
    corner, lines = image_corner(view), views.probe_lines(window.player.run)
    begin = pixel(view, 0, 0)
    drag(view, begin, begin + QPointF(-9, 9), pixel(view, -11, -5.5))
    loop.advance(2 * EDIT_DELAY)
    assert window.precomputes.phase is PrecomputePhase.MANUAL and len(window.worker.jobs) == 1
    assert view.frame_item.is_outdated

    def lies_right():
        """The corner of the old Scene is where the nodes say."""
        shift = window.document.coordinate_shift  # [m]
        point = position(view, *shift)
        assert image_corner(view) == pytest.approx((point.x(), point.y()), abs=1e-6)

    lies_right()
    if zoomed:
        assert image_corner(view) == pytest.approx(corner, abs=1e-6)
    # a new Frame of the old waves: the part on the screen, in the coordinates of their Scene
    window.player.seek(200)
    settle()
    lies_right()
    request = window.player.last_frame.request
    wanted = [(value * 1e-6 - 11e-6) for value in view.view_box.viewRange()[0]]
    shown = request.views[0].view
    assert (shown[0], shown[2]) == pytest.approx(wanted, abs=1e-9)
    assert request.probes == lines
    assert window.scope._samples and views.probe_lines(window.player.run) == lines
    window.undo()
    settle()
    assert window.document.project == before and not view.frame_item.is_outdated
    assert (view.frame_item.x(), view.frame_item.y()) == (0.0, 0.0)
    assert image_corner(view) == pytest.approx(corner, abs=1e-6)
    # the same Scene again, but by another Edit: its waves lie where they were computed
    window.redo()
    window.document.apply(Edit(project=before, selection=None, label="Back"))
    settle()
    assert window.document.coordinate_shift == pytest.approx((11e-6, 5.5e-6))
    assert (view.frame_item.x(), view.frame_item.y()) == (0.0, 0.0)
    assert not view.frame_item.is_outdated and views.probe_lines(window.player.run) == lines


def test_new_waves_after_the_left_edge_lie_in_the_new_scene(window):
    loop = control_delays(window)
    view = window.views.field_view
    begin = pixel(view, 0, 10)
    drag(view, begin, begin + QPointF(-9, 0), pixel(view, -11, 10))
    assert view.frame_item.x() == pytest.approx(11.0)
    loop.advance(2 * EDIT_DELAY)
    assert len(window.worker.jobs) == 2
    window.worker.finish()
    loop.advance(0.0)
    settle()
    assert view.frame_item.x() == 0.0 and not view.frame_item.is_outdated
    assert view.frame_item.scene_rectangle.width() == pytest.approx(110)
    assert window.player.run.coordinate_shift == pytest.approx((11e-6, 0.0))


@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("zoom", [None, 0.03])  # [µm per px]
def test_the_outline_covers_all_that_it_paints(window, zoom, scaled):
    view = window.views.field_view
    if zoom is not None:
        zoom_to(window, 0, 5, zoom)
    plot, dragging = view.plot_widget, window.views.dragging
    dragging.scale_positions = lambda: scaled
    begin = pixel(view, 0, 0)
    press(view, begin)
    move(view, begin + QPointF(9, 0))
    window.views.overlays.set_visible(False)
    for way in (QPointF(60, -70), QPointF(-40, 20), QPointF(90, -20)):
        move(view, begin + way)
        settle()
        with_outline = pixels(view)
        shown = plot._viewport()[1]
        covered = np.zeros(with_outline.shape[:2], dtype=bool)
        for area in plot._moving_areas:
            area = area.translated(shown.topLeft())
            covered[area.top() : area.bottom() + 1, area.left() : area.right() + 1] = True
        outline, dragging.outline = dragging.outline, type(dragging.outline)()
        changed = np.any(pixels(view) != with_outline, axis=2)
        dragging.outline = outline
        assert np.count_nonzero(changed) > 150 and not np.any(changed & ~covered)
    window.views.overlays.set_visible(True)
    release(view, begin)


def test_out_of_the_view_and_the_wheel_on_the_way(window):
    """The cursor may leave the window, and zooming out during the drag makes room."""
    view = window.views.field_view
    zoom_to(window, 99, 16)
    begin = pixel(view, 99, 15)
    press(view, begin)
    move(view, begin + QPointF(4000, 0))
    settle()
    assert window.views.dragging._placement.width == pytest.approx(219e-6, abs=0.2e-6)
    move(view, begin + QPointF(100, 0))
    settle()
    viewport = view.plot_widget.viewport()
    cursor = begin + QPointF(100, 0)
    wheel = QWheelEvent(
        cursor,
        QPointF(viewport.mapToGlobal(cursor)),
        QPoint(),
        QPoint(0, -360),
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(viewport, wheel)
    settle()
    assert view.scale() > 0.03 and window.views.dragging.active
    end = pixel(view, 120, 15)
    move(view, end)
    release(view, end)
    settle()
    assert size_of(window) == pytest.approx((120, 33), abs=0.051) and is_idle(window)


# ============================================
# THE PRECOMPUTE AND WHAT IT COSTS
# ============================================


@pytest.mark.parametrize("cancelled", [False, True])
def test_nothing_is_precomputed_before_the_release(window, cancelled):
    jobs, loop = window.worker.jobs, control_delays(window)
    view = window.views.field_view
    begin = pixel(view, 99, 10)
    press(view, begin)
    for step in range(5):
        move(view, begin + QPointF(10 + 10 * step, 0))
        settle()
        loop.advance(10 * EDIT_DELAY)
    assert len(jobs) == 1 and size_of(window) == pytest.approx((99, 33))
    if cancelled:
        QTest.keyClick(view.plot_widget, Qt.Key.Key_Escape)
    release(view, begin + QPointF(50, 0))
    settle()
    loop.advance(10 * EDIT_DELAY)
    assert len(jobs) == (1 if cancelled else 2)
    assert jobs[-1].project.scene == window.document.project.scene


def text_at(window, width):
    """What the status bar says with the right Edge dragged to a width [µm]."""
    view = window.views.field_view
    begin = pixel(view, 99, 10)
    press(view, begin)
    end = begin + QPointF((width - 99) / view.scale(), 0)
    move(view, begin + QPointF(9, 0))
    move(view, end)
    settle()
    text = window.statusBar().currentMessage()
    release(view, end)
    settle()
    return text


def test_the_status_bar_says_what_it_costs(window):
    text = text_at(window, 198)
    assert text.startswith("Scene 198")
    for part in ("× 33 µm: ", "× 600 cells", "Precompute about ", " of GPU memory"):
        assert part in text
    assert "waits" not in text


def test_above_the_time_limit(window, monkeypatch):
    monkeypatch.setattr(controller_module, "AUTOMATIC_TIME_LIMIT", 0.05)
    loop = control_delays(window)
    assert "it waits for the Precompute button" in text_at(window, 1500)
    loop.advance(2 * EDIT_DELAY)
    assert window.precomputes.phase is PrecomputePhase.TOO_LONG
    assert size_of(window)[0] > 1400


@pytest.mark.parametrize("width", [2e5, 1e9, 1e14])  # [µm]
def test_above_the_memory_limit_and_absurdly_wide(window, width):
    """Said, not forbidden, as for a typed size."""
    text = text_at(window, width)
    assert "too large to Precompute" in text or "a Precompute is impossible" in text
    assert size_of(window)[0] == pytest.approx(width, rel=1e-3) and is_idle(window)
    window.undo()
    assert size_of(window) == pytest.approx((99, 33))


def test_a_fast_mouse_does_not_estimate_at_every_move(window, monkeypatch):
    monkeypatch.setattr(node_dragging, "REPAINT_INTERVAL_MS", 100)
    costs, cost_of = [], window.views.dragging.cost_of
    window.views.dragging.cost_of = lambda project: costs.append(1) or cost_of(project)
    view = window.views.field_view
    begin = pixel(view, 99, 10)
    press(view, begin)
    for step in range(100):
        move(view, begin + QPointF(10 + step, 0))
    assert len(costs) == 1
    end = time.perf_counter() + 0.15
    while time.perf_counter() < end:
        QApplication.processEvents()
    assert len(costs) == 2
    release(view, begin + QPointF(200, 0))  # the last position counts, shown or not
    expected = 99 + 200 * view_scale_before(window, view)
    assert size_of(window)[0] == pytest.approx(expected, abs=0.06)


def view_scale_before(window, view):
    """[µm per px] with the Scene of 99 µm fitted, as during the drag."""
    window.undo()
    settle()
    scale = view.scale()
    window.redo()
    return scale


# ============================================
# THE PROPERTIES PANEL
# ============================================


def test_the_panel_follows_and_a_draft_of_the_width_is_dropped(window, dialogs):
    hands = Hands(window, dialogs)
    hands.click_node(SCENE_PATH)
    view = window.views.field_view
    begin = pixel(view, 99, 10)
    drag(view, begin, begin + QPointF(9, 0), pixel(view, 110, 10))
    assert hands.widget("width").text() == "110"
    hands.type("-5", "width")  # invalid, so it stays a Draft
    assert hands.panel.editor.has_draft and size_of(window)[0] == pytest.approx(110)
    begin = pixel(view, 110, 10)
    drag(view, begin, begin + QPointF(-9, 0), pixel(view, 90, 10))
    assert size_of(window)[0] == pytest.approx(90) and hands.widget("width").text() == "90"


def test_an_edit_in_between_keeps_the_nodes_together(window):
    """Two drags of the left Edge, one of them back: the bits of every coordinate are as before."""
    before, view = window.document.project, window.views.field_view
    zoom_to(window, 0, 10)
    begin = pixel(view, 0, 10)
    end = pixel(view, -5.5, 10)
    drag(view, begin, begin + QPointF(-9, 0), end)
    drag(view, end, end + QPointF(9, 0), begin)
    scene = window.document.project.scene
    assert scene.width == pytest.approx(before.scene.width, abs=1e-18)
    assert replace(scene, width=before.scene.width) == before.scene
