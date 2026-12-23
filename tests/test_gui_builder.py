"""The Builder in the editor window (SPEC §6, WP2.8): every item can be dropped into every Scene,
what is dropped is selected and seen everywhere at once, no interrupted drag adds or leaves
anything, and the first Source starts the Precompute.

Offscreen, with a fake worker whose Frames are white. The items' defaults are tested in
``test_app_defaults.py``, the arithmetic of a drop in ``test_app_node_dragging.py``.
"""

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
    LEFT,
    LENS_PATH,
    NO_BUTTON,
    add_item,
    carry_item,
    drop_item,
    move,
    pixels,
    position,
    project_with_nodes,
    send_to_item,
    settle,
    show_views_on_screen,
)
from precompute_fakes import control_delays  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QFocusEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    BUILDER_GROUPS,
    EDIT_DELAY,
    BuilderItem,
    PrecomputePhase,
    builder_node,
    new_project,
    node_at,
    place_node,
    resting_point,
    tidy_step,
)
from wave_dojo.gui import node_dragging  # noqa: E402
from wave_dojo.gui.builder import DESCRIPTIONS, scene_hint  # noqa: E402
from wave_dojo.gui.builder_icons import ICON_SIZE  # noqa: E402
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import RIGHT_PANEL_WIDTH, EditorWindow  # noqa: E402
from wave_dojo.model import Pose  # noqa: E402
from wave_dojo.model.project_json import (  # noqa: E402
    load_project,
    project_from_json,
    project_to_json,
)

EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.json"))
Event = QEvent.Type
ALT = Qt.KeyboardModifier.AltModifier
LINE, LENS = BuilderItem.LINE_SOURCE, BuilderItem.BICONVEX_LENS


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
def open_window(application, tmp_path, monkeypatch):
    """Opens an editor window with a Project."""
    monkeypatch.setitem(pg.CONFIG_OPTIONS, "mouseRateLimit", 0)
    monkeypatch.setattr(node_dragging, "REPAINT_INTERVAL_MS", 0)
    windows = []

    def open_project(project):
        dialogs = FakeDialogs()
        dialogs.save_choice = SaveChoice.DISCARD
        window = EditorWindow(FakeWorker(), tmp_path, project, None, dialogs)
        windows.append(window)
        window.resize(1500, 900)
        window.show()
        window.start()
        window.scope.close()  # the examples have a Probe, and the Scope would cover the views
        settle()
        show_views_on_screen(window)
        return window

    yield open_project
    for window in windows:
        window.close()


@pytest.fixture
def empty(open_window):
    """A window with a new Project."""
    return open_window(new_project(1800))


@pytest.fixture
def window(open_window):
    """Shows a finished Precompute, paused, with the Lens selected."""
    window = open_window(project_with_nodes())
    window.worker.finish()
    settle()
    window.player.pause()
    window.document.select(LENS_PATH)
    settle()
    return window


def wait(duration):
    """Let the event loop run for a wall-clock time [s]."""
    end = time.perf_counter() + duration
    while time.perf_counter() < end:
        QApplication.processEvents()
        time.sleep(0.005)


def is_idle(window):
    """Whether nothing of a drag is left."""
    return (
        not window.views.dragging.active
        and window.views.dragging.outline._moving is None
        and not window.precomputes._held
        and not any(button.isDown() for button in window.builder.buttons.values())
        and all(button._pressed_at is None for button in window.builder.buttons.values())
    )


def shown_area(window):
    return [(view.centre(), view.scale()) for view in window.views.views]


# ============================================
# DROPPING
# ============================================


@pytest.mark.parametrize("path", [None, *EXAMPLES], ids=lambda path: path.stem if path else "new")
def test_every_item_can_be_dropped_into_every_scene(open_window, path):
    window = open_window(new_project(1800) if path is None else load_project(path))
    before, area = window.document.project, shown_area(window)
    scene = before.scene
    step = tidy_step(scene.design_wavelength)
    x, y = 0.4 * scene.width, 0.3 * scene.height  # [m] nothing is near, so nothing attracts
    views = window.views.visible_views  # the telescope shows only the Intensity
    for index, item in enumerate(BuilderItem):
        view = views[index % len(views)]
        add_item(window, item, view, x, y)
        project, selection = window.document.project, window.document.selection
        node = node_at(project, selection)
        expected = (0.0 if item is BuilderItem.OPTICAL_AXIS else x, y)  # [m]
        assert (node.pose.x, node.pose.y) == pytest.approx(expected, abs=0.51 * step + 1e-12)
        assert (node.pose.x / step, node.pose.y / step) == pytest.approx(
            (round(node.pose.x / step), round(node.pose.y / step)), abs=1e-6
        )
        assert node == builder_node(item, scene, node.pose.x, node.pose.y)
        assert project_from_json(project_to_json(project)) == project
        assert window.document.undo_label == f"Add {node.name}" and is_idle(window)
        assert shown_area(window) == area
        window.undo()
        assert window.document.project == before


def test_a_dropped_node_is_selected_and_seen_everywhere_as_one_edit(window):
    changes = []
    window.document.add_listener(changes.append)
    view = window.views.intensity_view
    window.views.show_area((45.0, 14.0), 0.02)  # zoomed in
    settle()
    area = shown_area(window)
    add_item(window, LENS, view, 45.04e-6, 12.02e-6)
    path = window.document.selection
    node = node_at(window.document.project, path)
    assert node.name == "Lens 2" and node.pose == Pose(45e-6, 12e-6) and len(changes) == 1
    assert window.properties.title.text() == "Lens 2"
    assert window.tree.currentItem().text(0) == "Lens 2"
    assert window.views.overlays.selection == path
    assert any(outline.path == path for outline in window.views.overlays.outlines(2e-8))
    assert shown_area(window) == area
    # the arrow keys move it at once
    QTest.keyClick(window.views.field_view.plot_widget, Qt.Key.Key_Right)
    assert node_at(window.document.project, path).pose.x == pytest.approx(45.1e-6)


def test_the_centre_line_attracts_a_new_node_and_alt_switches_it_off(empty):
    view = empty.views.field_view
    middle = empty.document.project.scene.height / 2  # [m]
    beside = middle + 4 * view.scale() * 1e-6  # [m] 4 px
    point = position(view, 20.03e-6, beside)
    carry_item(empty, LENS, view, point)
    placement = empty.views.dragging._placement
    assert placement.on_centre_line and placement.node.pose == Pose(20e-6, middle)
    assert empty.statusBar().currentMessage() == placement.text
    plot = view.plot_widget
    QTest.keyPress(plot, Qt.Key.Key_Alt)  # it counts as soon as it is pressed
    placement = empty.views.dragging._placement
    assert not placement.on_centre_line
    assert placement.node.pose.y == pytest.approx(beside, abs=1e-12)
    QTest.keyRelease(plot, Qt.Key.Key_Alt, ALT)
    assert empty.views.dragging._placement.on_centre_line
    drop_item(empty, LENS, view, point, ALT)
    pose = empty.document.project.scene.optical_elements[0].pose
    assert (pose.x, pose.y) == pytest.approx((20.03e-6, beside), abs=1e-12)


def test_the_outline_shows_in_both_views_only_while_the_cursor_is_over_one(empty):
    views = empty.views.views
    empty_pictures = [pixels(view) for view in views]
    point = position(views[0], 60e-6, 10e-6)
    carry_item(empty, LENS, views[0], point)
    settle()
    for view, before in zip(views, empty_pictures, strict=True):
        assert np.count_nonzero(np.any(pixels(view) != before, axis=2)) > 200
    beside = QPointF(-2, 50)  # [px] on the panel to the left
    send_to_item(empty, LENS, Event.MouseMove, views[0], beside, NO_BUTTON, LEFT)
    settle()
    for view, before in zip(views, empty_pictures, strict=True):
        assert np.array_equal(pixels(view), before)
    assert empty.views.dragging.active and empty.statusBar().currentMessage() == ""
    send_to_item(empty, LENS, Event.MouseMove, views[1], point, NO_BUTTON, LEFT)  # and back
    assert empty.views.dragging.outline._moving is not None
    drop_item(empty, LENS, views[1], point)
    assert len(empty.document.project.scene.optical_elements) == 1


def test_a_double_click_adds_in_the_middle_of_the_view(empty):
    scene = empty.document.project.scene
    for centre, expected in (
        (None, (scene.width / 2, scene.height / 2)),
        ((30.03, 9.98), resting_point(scene, 30.03e-6, 9.98e-6, 1e-8)),
    ):
        if centre is not None:
            empty.views.show_area(centre, 0.01)
            settle()
        area = shown_area(empty)
        QTest.mouseDClick(empty.builder.buttons[LENS], LEFT)
        settle()
        node = node_at(empty.document.project, empty.document.selection)
        assert (node.pose.x, node.pose.y) == pytest.approx(expected, abs=0.051e-6)
        assert shown_area(empty) == area and is_idle(empty)
    assert len(empty.document.project.scene.optical_elements) == 2


def test_an_axis_and_what_is_dropped_near_it(empty):
    """The axis sets only its height. Elements are attached, forwards, with one Edit each."""
    view, middle = empty.views.field_view, empty.document.project.scene.height / 2  # [m]
    add_item(empty, BuilderItem.OPTICAL_AXIS, view, 40e-6, 10e-6)
    axis = node_at(empty.document.project, empty.document.selection)
    assert axis.name == "Optical Axis 1" and axis.pose == Pose(0.0, 10e-6)
    empty.undo()
    QTest.mouseDClick(empty.builder.buttons[BuilderItem.OPTICAL_AXIS], LEFT)
    settle()
    path = empty.document.selection
    assert node_at(empty.document.project, path).pose == Pose(0.0, middle)
    beside = middle + 4 * view.scale() * 1e-6  # [m] 4 px
    for x, index in ((30e-6, 0), (70e-6, 1), (50e-6, 1)):
        add_item(empty, LENS, view, x, beside)
        assert empty.document.selection == replace(path, attached_index=index)
        assert empty.document.undo_label.startswith("Add Lens") and is_idle(empty)
    placed = empty.document.project.scene.placed_optical_elements()
    assert [lens.pose.x for lens in placed] == pytest.approx([30e-6, 50e-6, 70e-6], abs=0.051e-6)
    assert {lens.pose.y for lens in placed} == {middle}
    add_item(empty, LENS, view, 20e-6, beside, modifiers=ALT)
    assert empty.document.selection.attached_index is None
    # a Source snaps onto the line, and doesn't belong to it
    add_item(empty, LINE, view, 10e-6, beside)
    assert empty.document.project.scene.sources[0].pose.y == middle


def test_a_click_adds_nothing_and_says_what_to_do(empty):
    QTest.mouseClick(empty.builder.buttons[LENS], LEFT)
    assert empty.document.undo_label is None and is_idle(empty)
    assert "Biconvex Lens: drag it onto a view" in empty.statusBar().currentMessage()
    QTest.mouseDClick(empty.builder.buttons[LENS], LEFT)
    assert empty.statusBar().currentMessage() == ""


def test_adding_a_node_brings_hidden_overlays_back(empty):
    empty.overlays_action.setChecked(False)
    point = position(empty.views.field_view, 30e-6, 10e-6)
    carry_item(empty, LENS, empty.views.field_view, point)
    QTest.keyClick(empty.views.field_view.plot_widget, Qt.Key.Key_Escape)
    assert not empty.views.overlays.visible
    drop_item(empty, LENS, empty.views.field_view, point)
    add_item(empty, LENS, empty.views.field_view, 30e-6, 10e-6)
    assert empty.views.overlays.visible and empty.overlays_action.isChecked()


# ============================================
# WHAT INTERRUPTS A DRAG
# ============================================


@pytest.mark.parametrize("target", ["panel", "header", "axis", "outside", "covered"])
def test_a_drop_outside_the_views_adds_nothing(window, target):
    before, view = window.document.project, window.views.field_view
    on_view = position(view, 45e-6, 10e-6)
    carry_item(window, LENS, view, on_view)
    cover = None
    if target == "covered":  # another window lies over the view
        cover = QWidget(None, Qt.WindowType.ToolTip)  # without the focus, or it ends the drag
        cover.setGeometry(window.geometry())
        cover.show()
        settle()
        assert window.views.dragging.active
    points = {
        "panel": QPointF(-200, 50),
        "header": QPointF(300, -10),
        "axis": QPointF(10, 100),
        "outside": QPointF(-5000, 100),
        "covered": on_view,
    }
    drop_item(window, LENS, view, points[target])
    if cover is not None:
        cover.close()
    assert window.document.project is before and is_idle(window)
    assert window.document.selection == LENS_PATH and window.document.undo_label is None


def press_escape(window, view):
    QTest.keyClick(view.plot_widget, Qt.Key.Key_Escape)


def lose_the_keyboard(window, view):
    reason = Qt.FocusReason.ActiveWindowFocusReason
    QApplication.sendEvent(view.plot_widget, QFocusEvent(Event.FocusOut, reason))


def lose_the_release_over_a_view(window, view):
    move(view, position(view, 40e-6, 10e-6), buttons=NO_BUTTON)


def lose_the_release_over_the_builder(window, view):
    send_to_item(window, LENS, Event.MouseMove, None, QPointF(5, 5), NO_BUTTON, NO_BUTTON)


def close_the_builder(window, view):
    window.builder_panel.close()
    window.builder_panel.show()


def close_the_view(window, view):
    window.set_view_visible(view.quantity, False)
    window.set_view_visible(view.quantity, True)


@pytest.mark.parametrize(
    "interrupt",
    [
        press_escape,
        lose_the_keyboard,
        lose_the_release_over_a_view,
        lose_the_release_over_the_builder,
        close_the_builder,
        close_the_view,
    ],
)
def test_an_interrupted_drag_adds_nothing_and_leaves_nothing(window, interrupt):
    before, view = window.document.project.scene, window.views.field_view
    point = position(view, 45e-6, 10e-6)
    carry_item(window, LENS, view, point)
    assert window.views.dragging.active and window.precomputes._held
    interrupt(window, view)
    settle()
    assert is_idle(window) and window.statusBar().currentMessage() == ""
    send_to_item(window, LENS, Event.MouseMove, view, point, NO_BUTTON, LEFT)  # still held
    drop_item(window, LENS, view, point)
    assert window.document.project.scene is before and is_idle(window)
    assert window.document.selection == LENS_PATH
    add_item(window, LENS, view, 45e-6, 10e-6)  # the next one works
    assert len(window.document.project.scene.optical_elements) == 3 and is_idle(window)


def test_a_change_of_the_scene_ends_the_drag(window):
    view = window.views.field_view
    point = position(view, 45e-6, 10e-6)
    carry_item(window, LENS, view, point)
    window.document.apply(place_node(window.document.project, LENS_PATH, Pose(20e-6, 9e-6)))
    drop_item(window, LENS, view, point)
    assert len(window.document.project.scene.optical_elements) == 2 and is_idle(window)


def test_other_buttons_and_keys_do_nothing_during_a_drag(window):
    view, right = window.views.field_view, Qt.MouseButton.RightButton
    point = position(view, 45e-6, 10e-6)
    carry_item(window, LENS, view, point)
    send_to_item(window, LENS, Event.MouseButtonPress, view, point, right, LEFT | right)
    send_to_item(window, LENS, Event.MouseButtonRelease, view, point, right, LEFT)
    for key in (Qt.Key.Key_Delete, Qt.Key.Key_Space):
        QTest.keyClick(view.plot_widget, key)
    assert window.views.dragging.active and not window.player.playing
    drop_item(window, LENS, view, point)
    assert window.document.undo_label == "Add Lens 2"


# ============================================
# THE PRECOMPUTE, TYPING AND THE HINT
# ============================================


def test_the_first_source_starts_the_precompute_and_plays_from_the_start(empty):
    jobs, view = empty.worker.jobs, empty.views.field_view
    loop = control_delays(empty)
    add_item(empty, LENS, view, 40e-6, 16.5e-6)
    loop.advance(10 * EDIT_DELAY)
    assert jobs == [] and empty.precomputes.phase is PrecomputePhase.NO_SOURCE
    add_item(empty, LINE, view, 8e-6, 16.5e-6)
    source = empty.document.project.scene.sources[0]
    assert source.shape.one_sided and source.pose.angle == 0.0 and source.wavelength is None
    loop.advance(10 * EDIT_DELAY)
    assert len(jobs) == 1 and jobs[0].project.scene == empty.document.project.scene
    empty.worker.finish()
    loop.run_all()
    QApplication.processEvents()
    assert empty.player.playing and empty.worker.frame_steps[0] < 50
    wait(0.1)
    assert empty.player.clock.step_number > 0


def test_no_precompute_starts_during_a_drag(window):
    jobs, view = window.worker.jobs, window.views.field_view
    loop = control_delays(window)
    window.document.apply(place_node(window.document.project, LENS_PATH, Pose(31e-6, 16.5e-6)))
    point = position(view, 45e-6, 10e-6)
    carry_item(window, LENS, view, point)
    loop.advance(10 * EDIT_DELAY)
    assert len(jobs) == 1
    drop_item(window, LENS, view, point)
    loop.advance(0.98 * EDIT_DELAY)
    assert len(jobs) == 1  # the drop is an Edit of its own
    loop.advance(10 * EDIT_DELAY)
    assert len(jobs) == 2 and jobs[1].project.scene == window.document.project.scene


def type_into(window, name, text):
    lines = window.properties._lines
    field = next(line.widget_for((name,)) for line in lines if line.widget_for((name,)))
    QTest.mouseClick(field, LEFT)
    field.selectAll()
    QTest.keyClicks(field, text)


def test_a_press_applies_what_is_being_typed(window):
    type_into(window, "clear_aperture", "10")
    add_item(window, LENS, window.views.field_view, 45e-6, 10e-6)
    assert node_at(window.document.project, LENS_PATH).clear_aperture == 10e-6
    assert window.document.undo_label == "Add Lens 2"
    window.undo()
    assert node_at(window.document.project, LENS_PATH).clear_aperture == 10e-6


@pytest.mark.parametrize("way", ["drop", "double-click"])
def test_an_invalid_draft_survives_until_the_new_node_is_selected(window, way):
    type_into(window, "clear_aperture", "1000")
    view = window.views.field_view
    carry_item(window, LENS, view, position(view, 45e-6, 10e-6))
    press_escape(window, view)
    drop_item(window, LENS, view, position(view, 45e-6, 10e-6))
    assert window.properties.has_draft
    if way == "drop":
        add_item(window, LENS, view, 45e-6, 10e-6)
    else:
        QTest.mouseDClick(window.builder.buttons[LENS], LEFT)
    assert not window.properties.has_draft and window.document.undo_label == "Add Lens 2"
    assert "Not applied" in window.statusBar().currentMessage()


def test_the_hint_says_what_to_do_until_there_is_a_source(empty):
    def titles():
        return {None if (hint := view.plot_widget.hint) is None else hint[0] for view in views}

    views = empty.views.views
    assert titles() == {"Drag a Source from the Builder onto this view"}
    empty.builder_panel.close()
    assert "View → Builder" in views[0].plot_widget.hint[1]
    empty.builder_panel.show()
    assert "View → Builder" not in views[0].plot_widget.hint[1]
    with_hint = pixels(views[0])
    add_item(empty, LENS, views[0], 40e-6, 16.5e-6)
    assert titles() == {"There is no Source yet, so there are no waves"}
    add_item(empty, LINE, views[0], 8e-6, 16.5e-6)
    assert titles() == {None}
    empty.undo()
    empty.undo()
    assert np.array_equal(pixels(views[0]), with_hint)


def test_the_hint_does_not_promise_waves_without_the_automatic_precompute():
    project = new_project(1800)
    assert "by themselves" in scene_hint(project, True)[1]
    manual = replace(project, simulation=replace(project.simulation, auto_precompute=False))
    assert "press Precompute" in scene_hint(manual, True)[1]


# ============================================
# THE PANEL
# ============================================


def test_every_item_has_its_own_picture_and_a_description(empty):
    buttons = empty.builder.buttons
    assert list(buttons) == [item for items in BUILDER_GROUPS.values() for item in items]
    pictures = set()
    for item, button in buttons.items():
        assert button.text() == item and DESCRIPTIONS[item] in button.toolTip()
        image = button.icon().pixmap(ICON_SIZE).toImage()
        pictures.add(bytes(image.constBits()))
    assert len(pictures) == len(buttons)


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_panel_fits_scrolls_and_works_on_either_side(empty, side):
    if side == "left":
        empty.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, empty.builder_panel)
    empty.resize(1900, 600)  # offscreen letters are wide, and need more room than real ones
    empty.resizeDocks([empty.builder_panel], [RIGHT_PANEL_WIDTH], Qt.Orientation.Horizontal)
    settle()
    builder = empty.builder
    assert side == "left" or builder.width() == RIGHT_PANEL_WIDTH
    assert builder.widget().width() <= builder.viewport().width()  # nothing is cut off
    assert builder.verticalScrollBar().maximum() > 0
    builder.ensureWidgetVisible(builder.buttons[LINE])
    settle()
    add_item(empty, LINE, empty.views.field_view, 8e-6, 10e-6)
    assert len(empty.document.project.scene.sources) == 1
