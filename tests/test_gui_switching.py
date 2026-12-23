"""Switched off and Reverse in the editor window (SPEC §6, WP3.8): the eye in the Project tree, the
key H, the menus, the pale dashed outline, and what the views say when no Source is on.

Offscreen, with a fake worker whose Frames are white. What the edits do to the Project is tested
without Qt in ``test_app_edits.py``, and what the waves ignore in ``test_switched_off.py``.
"""

import os
import sys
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
    SOURCE_X,
    Hands,
    click,
    move,
    pixels,
    position,
    press,
    project_with_nodes,
    release,
    settle,
)
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLineEdit  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    SCENE_PATH,
    BuilderItem,
    NodeGroup,
    NodePath,
    PrecomputePhase,
    add_node,
    builder_node,
    node_at,
    reversed_element,
    switch_node,
)
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.model import AxisEntry, OpticalAxis, Pose, Probe  # noqa: E402

Key = Qt.Key
AXIS_PATH = NodePath(NodeGroup.OPTICAL_ELEMENTS, 2)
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


def scene_with_every_kind():
    """A Lens, a circle, a Line Source, an Optical Axis with a plano-convex Lens, and a Probe."""
    project = project_with_nodes()
    lens = builder_node(BuilderItem.PLANO_CONVEX_LENS, project.scene, 0.0, 0.0)
    entries = (AxisEntry(gap=5e-6, element=replace(lens, pose=None, name="Relay")),)
    axis = OpticalAxis(name="Rail", pose=Pose(70e-6, 5e-6), entries=entries)
    project = add_node(project, axis).project
    return add_node(project, Probe(name="Screen", pose=Pose(90e-6, 20e-6), length=9e-6)).project


@pytest.fixture
def hands(application, tmp_path, monkeypatch):
    """At a window with a finished Precompute, paused. pyqtgraph drops mouse moves that come too
    fast."""
    monkeypatch.setitem(pg.CONFIG_OPTIONS, "mouseRateLimit", 0)
    dialogs = FakeDialogs()
    dialogs.save_choice = SaveChoice.DISCARD
    window = EditorWindow(FakeWorker(), tmp_path, scene_with_every_kind(), None, dialogs)
    window.resize(1500, 900)
    window.show()
    window.start()
    window.activateWindow()  # offscreen, a window that opens is always the active one: the Scope
    window.worker.finish()
    settle()
    window.player.pause()
    settle()
    yield Hands(window, dialogs)
    window.close()


def is_on(hands, path):
    return node_at(hands.project, path).enabled


# ============================================
# THE EYE
# ============================================


@pytest.mark.parametrize("selection", [None, CIRCLE_PATH, SCENE_PATH])
@pytest.mark.parametrize(
    "path", [LENS_PATH, SOURCE_PATH, PROBE_PATH, AXIS_PATH, replace(AXIS_PATH, attached_index=0)]
)
def test_a_click_on_the_eye_switches_and_leaves_the_selection_alone(hands, path, selection):
    hands.document.select(selection)
    before = hands.project
    hands.click_eye(path)
    assert not is_on(hands, path) and hands.edits == 1
    assert hands.document.selection == selection
    assert hands.document.undo_label.startswith("Switch ")
    hands.click_eye(path)
    assert hands.project == before and hands.document.selection == selection
    hands.document.undo()
    assert not is_on(hands, path)


def test_two_quick_clicks_on_an_eye_switch_twice_and_rename_nothing(hands):
    before = hands.project
    hands.click_eye(CIRCLE_PATH)
    hands.click_eye(CIRCLE_PATH, double=True)  # Qt reports the second one as a double-click
    assert hands.edits >= 2
    assert not hands.tree.findChildren(QLineEdit)
    hands.document.undo()
    while hands.document.undo_label is not None:
        hands.document.undo()
    assert hands.project == before


def test_the_scene_and_the_titles_have_no_eye(hands):
    hands.click_eye(SCENE_PATH)
    assert hands.document.selection == SCENE_PATH and hands.edits == 0  # a click like any other
    for item in hands.tree.items():
        has_eye = item.data(0, Qt.ItemDataRole.UserRole).enabled is not None
        assert bool(item.toolTip(1)) == has_eye


def test_the_eye_says_what_is_set_and_the_name_whether_the_waves_ignore_it(hands):
    relay = replace(AXIS_PATH, attached_index=0)
    item = hands.tree.item_at(relay)
    bright = item.foreground(0).color()

    def picture():
        rectangle = hands.tree.visualItemRect(item)
        rectangle.setLeft(hands.tree.columnViewportPosition(1))
        rectangle.setRight(hands.tree.viewport().width())
        image = hands.tree.viewport().grab(rectangle).toImage()
        return bytes(image.constBits())

    seen = [picture()]
    assert "switch it off" in item.toolTip(1)
    hands.click_eye(AXIS_PATH)
    assert item.foreground(0).color() != bright and "Optical Axis" in item.toolTip(1)
    seen.append(picture())
    hands.click_eye(relay)
    assert "switch it on" in item.toolTip(1)
    seen.append(picture())
    hands.click_eye(AXIS_PATH)
    assert item.foreground(0).color() != bright
    hands.click_eye(relay)
    assert item.foreground(0).color() == bright and picture() == seen[0]
    assert len(set(seen)) == 3


def test_an_eye_first_applies_what_is_typed_and_keeps_a_draft(hands):
    hands.click_node(LENS_PATH)
    hands.begin("Condenser", "name")
    hands.click_eye(LENS_PATH)
    assert node_at(hands.project, LENS_PATH).name == "Condenser" and not is_on(hands, LENS_PATH)
    hands.type("0.001", "radius_1")  # smaller than the Lens is high
    assert hands.panel.has_draft
    hands.click_eye(LENS_PATH)
    hands.click_eye(SOURCE_PATH)
    assert hands.panel.has_draft and is_on(hands, LENS_PATH)


# ============================================
# THE KEY H
# ============================================


def test_h_switches_the_selected_node_in_the_tree_and_in_both_views(hands):
    hands.click_node(CIRCLE_PATH)
    hands.press(Key.Key_H)
    assert not is_on(hands, CIRCLE_PATH) and hands.document.selection == CIRCLE_PATH
    for view in hands.window.views.views:
        view.plot_widget.setFocus()
        before = is_on(hands, CIRCLE_PATH)
        QTest.keyClick(view.plot_widget, Key.Key_H)
        assert is_on(hands, CIRCLE_PATH) is not before
        assert hands.document.selection == CIRCLE_PATH


def test_h_types_a_letter_in_every_text_field(hands):
    hands.click_node(CIRCLE_PATH)
    hands.type("mirror hatch", "name")
    assert node_at(hands.project, CIRCLE_PATH).name == "mirror hatch" and hands.edits == 1
    hands.tree.setFocus()
    hands.press(Key.Key_F2)
    (editor,) = hands.tree.findChildren(QLineEdit)
    editor.selectAll()
    QTest.keyClicks(editor, "hhh")
    QTest.keyClick(editor, Key.Key_Return)
    settle()
    assert node_at(hands.project, CIRCLE_PATH).name == "hhh"
    assert hands.edits == 2 and is_on(hands, CIRCLE_PATH)


def test_h_does_nothing_where_the_arrow_keys_do_not_move_the_node(hands):
    hands.click_node(CIRCLE_PATH)
    header = hands.window.views.field_view.header
    for widget in (header.colormap_box, header.gain_slider, hands.window.transport.speed_box):
        widget.setFocus()
        assert QApplication.focusWidget() is widget
        colormap = header.colormap_box.currentIndex()
        hands.press(Key.Key_H)
        assert hands.edits == 0 and header.colormap_box.currentIndex() == colormap
    hands.document.select(None)
    hands.tree.setFocus()
    hands.press(Key.Key_H)
    assert hands.edits == 0


def test_a_key_that_is_held_down_switches_once(hands):
    assert not hands.window.switch_action.autoRepeat()


def test_h_does_nothing_during_a_drag(hands):
    view = hands.window.views.field_view
    middle = hands.project.scene.height / 2  # [m]
    click(view, 60e-6, middle)
    assert hands.document.selection == CIRCLE_PATH
    start = position(view, 60e-6, middle)
    press(view, start)
    move(view, start + QPointF(20, 0))
    move(view, start + QPointF(40, 0))
    QTest.keyClick(view.plot_widget, Key.Key_H)
    assert hands.edits == 0
    release(view, start + QPointF(40, 0))
    settle()
    assert hands.edits == 1 and is_on(hands, CIRCLE_PATH)


def test_letters_do_not_search_the_tree(hands):
    """Whoever looks for "Chopper" by typing would switch something off at the h."""
    hands.click_node(LENS_PATH)
    hands.press(Key.Key_C)
    assert hands.document.selection == LENS_PATH and hands.edits == 0


# ============================================
# THE MENUS
# ============================================


def test_the_menu_says_what_it_would_do(hands):
    window, relay = hands.window, replace(AXIS_PATH, attached_index=0)
    assert window.switch_action in window.menuBar().actions()[1].menu().actions()
    switch, reverse = window.switch_action, window.reverse_action
    for path in (None, SCENE_PATH):
        hands.document.select(path)
        assert not switch.isEnabled() and not reverse.isEnabled()
    hands.document.select(relay)
    assert switch.isEnabled() and switch.text() == "&Switch off"
    switch.trigger()
    assert switch.text() == "&Switch on" and not is_on(hands, relay)
    hands.document.select(AXIS_PATH)
    assert switch.text() == "&Switch off"
    switch.trigger()
    switch.trigger()
    switch.trigger()
    hands.document.select(relay)
    switch.trigger()
    assert is_on(hands, relay) and switch.text() == "&Switch off"  # its own setting


def test_reverse_is_there_for_what_looks_different_from_behind(hands):
    reverse, relay = hands.window.reverse_action, replace(AXIS_PATH, attached_index=0)
    for path in (LENS_PATH, CIRCLE_PATH, SOURCE_PATH, PROBE_PATH, AXIS_PATH):  # LENS: biconvex
        hands.document.select(path)
        assert not reverse.isEnabled()
    hands.document.select(relay)
    assert reverse.isEnabled()
    before, lens = hands.project, node_at(hands.project, relay)
    reverse.trigger()
    assert node_at(hands.project, relay) == reversed_element(lens) != lens
    assert hands.document.selection == relay and hands.document.undo_label == "Reverse Relay"
    reverse.trigger()
    assert hands.project == before


# ============================================
# THE VIEWS
# ============================================


def line_samples(hands, view):
    """The brightest channel [0–255] along the Line Source's line, away from its arrow."""
    height = hands.project.scene.height  # [m]
    top, bottom = (position(view, SOURCE_X, height * part) for part in (0.75, 0.6))
    return pixels(view)[int(top.y()) : int(bottom.y()), int(top.x())].astype(int)


def test_what_is_off_has_a_paler_line_with_gaps_that_the_waves_show_through(hands):
    for view in hands.window.views.views:
        solid = line_samples(hands, view)
        assert np.all(solid[:, 2] > 200) and np.all(solid[:, 0] < 120)  # cyan all along
    # another Source is on, so there are Frames, white ones
    second = builder_node(BuilderItem.POINT_SOURCE, hands.project.scene, 1e-6, 1e-6)
    both = add_node(hands.project, second).project
    hands.document.open(switch_node(both, SOURCE_PATH).project)
    hands.window.worker.finish()
    settle()
    for view in hands.window.views.views:
        dashed = line_samples(hands, view)
        gaps = np.all(dashed == 255, axis=1)
        assert 0.3 < gaps.mean() < 0.6, view
        darkest = dashed[~gaps][:, 2].min(), dashed[~gaps][:, 0].min()
        assert darkest[0] < 200 and 30 < darkest[1]  # half grey


def test_the_marks_of_a_lens_go_with_it(hands):
    overlays = hands.window.views.overlays
    assert {mark.path for mark in overlays.marks()} >= {LENS_PATH}
    hands.click_eye(LENS_PATH)
    assert LENS_PATH not in {mark.path for mark in overlays.marks()}


def test_a_click_takes_what_is_on_and_the_tree_what_is_off(hands):
    """Two circles in the same place, the upper one off, as in the Cooke triplet."""
    copy = replace(node_at(hands.project, CIRCLE_PATH), name="Circle 2")
    hands.document.apply(add_node(hands.project, copy))
    upper = hands.document.selection
    hands.click_eye(upper)
    view = hands.window.views.field_view
    middle = hands.project.scene.height / 2  # [m]
    click(view, 60e-6, middle)
    assert hands.document.selection == CIRCLE_PATH
    # the one selected in the tree can be dragged, though it lies below
    hands.click_node(upper)
    start = position(view, 60e-6, middle)
    press(view, start)
    for shift in (10, 30):
        move(view, start + QPointF(0, shift))
    release(view, start + QPointF(0, 30))
    settle()
    assert node_at(hands.project, upper).pose.y < middle
    assert node_at(hands.project, CIRCLE_PATH).pose.y == middle


# ============================================
# NO SOURCE IS ON
# ============================================


def test_with_every_source_off_the_views_say_why_there_are_no_waves(hands):
    window, view = hands.window, hands.window.views.field_view
    jobs = len(window.worker.jobs)
    hands.click_eye(SOURCE_PATH)
    assert window.precomputes.phase is PrecomputePhase.NO_SOURCE
    title, text = view.plot_widget.hint
    assert title == "All Sources are switched off, so there are no waves" and "eye" in text
    assert "switched off" in window.status_label.text()
    assert not window.precompute_bar.precompute_button.isEnabled()
    hands.click_eye(SOURCE_PATH)
    assert view.plot_widget.hint is None
    assert window.precomputes.phase is PrecomputePhase.READY  # the kept Checkpoints
    assert len(window.worker.jobs) == jobs
    settle()
    assert window.player.enabled


def test_the_hint_is_there_when_such_a_project_is_opened(hands):
    project = switch_node(hands.project, SOURCE_PATH).project
    hands.document.open(project)
    settle()
    assert hands.window.views.field_view.plot_widget.hint[0].startswith("All Sources")
