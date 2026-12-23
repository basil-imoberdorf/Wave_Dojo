"""The Optical Axis for optical design in the editor window (WP3.12, SPEC §6): dragging entries in
the Project tree, the button that cements two Lenses, the icons where elements overlap, and which
focal marks show.

Offscreen, with a fake worker whose Frames are white. What the functions behind them calculate is
tested without Qt, in ``test_app_ray_matrices.py``, ``test_app_edits.py``,
``test_app_property_editor.py`` and ``test_raster_cemented.py``.
"""

import os
import sys
from dataclasses import replace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_fakes import FakeDialogs, FakeWorker  # noqa: E402
from gui_mouse import (  # noqa: E402
    CIRCLE_PATH,
    LENS_PATH,
    SOURCE_PATH,
    Hands,
    click,
    pixels,
    position,
    project_with_nodes,
    settle,
)
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QHelpEvent, QMouseEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QToolTip  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    SCENE_PATH,
    ContactKind,
    NodeGroup,
    NodePath,
    add_node,
    move_node_down,
    move_node_up,
    node_at,
    overlap_texts,
    place_node,
    placed_signs,
    replace_node,
)
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.gui.overlays import GROUP_COLOURS, MARK_COLOUR, OVERLAP_COLOUR  # noqa: E402
from wave_dojo.gui.project_tree import EYE_COLUMN, EYE_COLUMN_WIDTH  # noqa: E402
from wave_dojo.model import (  # noqa: E402
    AxisEntry,
    CustomIndexMaterial,
    Lens,
    OpticalAxis,
    Pose,
    Probe,
)

Key = Qt.Key
LEFT, NO_BUTTON = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
AXIS_PATH = NodePath(NodeGroup.OPTICAL_ELEMENTS, 2)
PROBE_PATHS = [NodePath(NodeGroup.PROBES, index) for index in range(3)]
GLASS = CustomIndexMaterial(refractive_index=1.5)


def attached(index):
    return replace(AXIS_PATH, attached_index=index)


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


def scene_with_an_axis():
    """A Lens and a circle, then an axis with three Lenses, the first two of which touch, and three
    Probes."""
    project = project_with_nodes()
    lens = Lens(
        radius_1=30e-6,
        radius_2=-25e-6,
        centre_thickness=3e-6,
        clear_aperture=9e-6,
        material=GLASS,
    )
    entries = tuple(
        AxisEntry(gap=gap, element=replace(lens, name=name))
        for gap, name in ((2e-6, "First"), (0.0, "Second"), (5e-6, "Third"))
    )
    project = add_node(
        project, OpticalAxis(name="Rail", pose=Pose(68e-6, 6e-6), entries=entries)
    ).project
    for index in range(3):
        probe = Probe(
            name=f"Screen {index}", pose=Pose((80 + 4 * index) * 1e-6, 25e-6), length=5e-6
        )
        project = add_node(project, probe).project
    return project


@pytest.fixture
def hands(application, tmp_path):
    dialogs = FakeDialogs()
    dialogs.save_choice = SaveChoice.DISCARD
    window = EditorWindow(FakeWorker(), tmp_path, scene_with_an_axis(), None, dialogs)
    window.resize(1500, 1000)
    window.show()
    window.start()
    window.activateWindow()  # offscreen, a window that opens is always the active one: the Scope
    window.worker.finish()
    settle()
    window.player.pause()
    settle()
    yield Hands(window, dialogs)
    window.close()


# ============================================
# DRAGGING IN THE PROJECT TREE
# ============================================


class TreeMouse:
    """Presses, moves and releases the left button in the tree. Also hears what the tree says."""

    def __init__(self, hands):
        self.tree = hands.tree
        self.clicked, self.dragged = [], []
        self.tree.node_clicked.connect(self.clicked.append)
        self.tree.node_dragged.connect(lambda path, places: self.dragged.append((path, places)))

    def send(self, kind, point, button, buttons):
        viewport = self.tree.viewport()
        point = QPointF(point)
        event = QMouseEvent(
            kind,
            point,
            QPointF(viewport.mapToGlobal(point)),
            button,
            buttons,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(viewport, event)

    def line(self, path, part=0.5, column=0):
        """A point [px] on a line, at a part of its height from the top."""
        rectangle = self.tree.visualItemRect(self.tree.item_at(path))
        x = rectangle.center().x()
        if column == EYE_COLUMN:
            x = self.tree.columnViewportPosition(EYE_COLUMN) + EYE_COLUMN_WIDTH // 2
        return QPoint(x, round(rectangle.top() + part * rectangle.height()))

    def press(self, point):
        self.send(QEvent.Type.MouseButtonPress, point, LEFT, LEFT)

    def move(self, point):
        self.send(QEvent.Type.MouseMove, point, NO_BUTTON, LEFT)

    def release(self, point):
        self.send(QEvent.Type.MouseButtonRelease, point, LEFT, NO_BUTTON)
        settle()

    def drag(self, start, end):
        self.press(start)
        self.move((start + end) / 2)
        self.move(end)
        self.release(end)


@pytest.mark.parametrize(
    ("path", "target", "part", "places"),
    [
        (LENS_PATH, AXIS_PATH, 0.2, 1),  # above the middle of the axis with what is on it
        (LENS_PATH, attached(2), 0.9, 2),
        (AXIS_PATH, LENS_PATH, 0.1, -2),
        (attached(0), attached(2), 0.9, 2),
        (attached(2), attached(1), 0.1, -1),
        (PROBE_PATHS[0], PROBE_PATHS[1], 0.9, 1),
        (PROBE_PATHS[2], PROBE_PATHS[0], 0.1, -2),
        # beyond the ends of its list: neither attached nor detached
        (attached(1), LENS_PATH, 0.1, -1),
        (LENS_PATH, PROBE_PATHS[2], 0.9, 2),
        (attached(0), PROBE_PATHS[2], 0.9, 2),
    ],
)
def test_a_drag_does_what_the_keys_do(hands, path, target, part, places):
    """The acceptance criterion."""
    before, edits = hands.project, hands.edits
    mouse = TreeMouse(hands)
    mouse.drag(mouse.line(path), mouse.line(target, part))
    expected, selection = before, path
    for _ in range(abs(places)):
        step = (move_node_up if places < 0 else move_node_down)(expected, selection)
        expected, selection = step.project, step.selection
    assert mouse.dragged == [(path, places)]
    assert hands.project == expected != before
    assert hands.document.selection == selection
    assert hands.edits == edits + 1
    assert mouse.clicked == []  # the Scope would come to the front
    hands.window.undo()
    assert hands.project == before


def test_a_small_move_is_still_a_click(hands):
    mouse = TreeMouse(hands)
    start = mouse.line(PROBE_PATHS[1])
    mouse.drag(start, start + QPoint(2, 1))
    assert (mouse.clicked, mouse.dragged) == ([PROBE_PATHS[1]], [])


def test_back_to_its_own_place_changes_nothing(hands):
    before, edits = hands.project, hands.edits
    mouse = TreeMouse(hands)
    start = mouse.line(LENS_PATH)
    mouse.press(start)
    mouse.move(mouse.line(CIRCLE_PATH, 0.9))
    mouse.move(start)
    mouse.release(start)
    assert hands.project is before and hands.edits == edits
    assert (mouse.clicked, mouse.dragged) == ([], [])


def test_a_press_on_an_eye_never_drags(hands):
    mouse = TreeMouse(hands)
    order = [node.name for node in hands.project.scene.optical_elements]
    mouse.drag(mouse.line(LENS_PATH, column=EYE_COLUMN), mouse.line(PROBE_PATHS[0]))
    assert mouse.dragged == [] and mouse.clicked == []
    assert [node.name for node in hands.project.scene.optical_elements] == order
    assert not node_at(hands.project, LENS_PATH).enabled  # it was switched, as by a click
    mouse.drag(mouse.line(LENS_PATH), mouse.line(CIRCLE_PATH, 0.9))
    assert mouse.dragged == [(LENS_PATH, 1)]


def test_a_line_shows_where_it_would_go_and_escape_cancels(hands):
    before = hands.project
    mouse = TreeMouse(hands)

    def picture():
        return hands.tree.viewport().grab().toImage()

    hands.tree.setFocus()
    mouse.press(mouse.line(LENS_PATH))
    settle()
    unmoved = picture()
    mouse.move(mouse.line(CIRCLE_PATH, 0.9))
    assert picture() != unmoved
    hands.press(Key.Key_Z, Qt.KeyboardModifier.ControlModifier)  # nothing changes meanwhile
    hands.press(Key.Key_H)
    assert hands.project is before
    hands.press(Key.Key_Escape)
    assert picture() == unmoved
    assert hands.document.selection == LENS_PATH  # and it isn't deselected
    mouse.release(mouse.line(CIRCLE_PATH, 0.9))
    assert mouse.dragged == [] and hands.project is before
    hands.press(Key.Key_Escape)
    assert hands.document.selection is None


@pytest.mark.parametrize("path", [SCENE_PATH, None], ids=["the Scene", "a title"])
def test_what_is_in_no_list_can_t_be_dragged(hands, path):
    mouse = TreeMouse(hands)
    start = mouse.line(path)
    mouse.drag(start, mouse.line(LENS_PATH))
    assert mouse.dragged == []


def test_typed_values_are_applied_before_a_drag(hands):
    hands.click_node(LENS_PATH)
    hands.begin("8", "clear_aperture")
    mouse = TreeMouse(hands)
    mouse.drag(mouse.line(LENS_PATH), mouse.line(CIRCLE_PATH, 0.9))
    moved = hands.project.scene.optical_elements[1]
    assert (moved.name, moved.clear_aperture) == ("Lens 1", 8e-6)


# ============================================
# CEMENTING
# ============================================


def test_the_button_stands_beside_the_radius_that_touches(hands):
    hands.click_node(attached(1))
    front, rear = hands.line("element", "radius_1"), hands.line("element", "radius_2")
    assert front.cement_button.isVisible() and front.cement_button.isEnabled()
    assert "rear of First" in front.cement_button.toolTip()
    assert not rear.cement_button.isVisible()  # 5 µm from the third
    edits = hands.edits
    hands.click(front.cement_button)
    lens = node_at(hands.project, attached(1))
    assert (lens.radius_1, lens.conic_1) == (-25e-6, 0.0)
    assert hands.edits == edits + 1
    assert front.cement_button.isVisible() and not front.cement_button.isEnabled()
    hands.type("0.2", "gap")
    assert not front.cement_button.isVisible()
    hands.click_node(LENS_PATH)
    assert not hands.line("radius_1").cement_button.isVisible()


def test_an_impossible_surface_is_explained_at_the_bottom_of_the_panel(hands):
    first = replace(node_at(hands.project, attached(0)), radius_1=8e-6, radius_2=8e-6)
    thin = replace(
        node_at(hands.project, attached(1)), radius_1=np.inf, radius_2=np.inf, centre_thickness=1e-6
    )
    hands.document.apply(replace_node(hands.project, attached(0), first))
    hands.document.apply(replace_node(hands.project, attached(1), thin))
    settle()
    before = hands.project
    hands.click(hands.line("element", "radius_1").cement_button)
    assert hands.project is before
    assert hands.panel.footer.isVisible()
    assert "surfaces cross" in hands.panel.message.text()
    hands.click(hands.panel.discard_button)
    assert hands.widget("element", "radius_1").text() == "∞"
    assert not hands.panel.has_draft


# ============================================
# OVERLAP ICONS
# ============================================


def overlapping(hands):
    """Move the circle onto the Lens."""
    pose = node_at(hands.project, LENS_PATH).pose
    moved = place_node(hands.project, CIRCLE_PATH, Pose(pose.x + 3e-6, pose.y))
    hands.document.apply(replace(moved, selection=None))
    settle()


def coloured(view, colour) -> int:
    """How many pixels of a view have exactly this colour."""
    return int(np.count_nonzero(np.all(pixels(view) == colour.getRgb()[:3], axis=-1)))


def tooltip_at(view, x, y) -> str:
    """The tooltip that Qt shows when the mouse rests at a point [m] of a view."""
    viewport = view.plot_widget.viewport()
    point = position(view, x, y).toPoint()
    QToolTip.hideText()
    event = QHelpEvent(QEvent.Type.ToolTip, point, viewport.mapToGlobal(point))
    QApplication.sendEvent(viewport, event)
    return QToolTip.text() if QToolTip.isVisible() else ""


def test_an_icon_marks_an_overlap_before_any_precompute(hands):
    """Also in manual mode: it belongs to the present Scene."""
    window = hands.window
    window.set_automatic_precompute(False)
    assert all(coloured(view, OVERLAP_COLOUR) == 0 for view in window.views.views)
    overlapping(hands)
    (place,) = window.views.overlays.overlaps()
    for view in window.views.views:
        assert coloured(view, OVERLAP_COLOUR) > 40
        text = tooltip_at(view, place.x, place.y)
        assert "Circle 1" in text and "Lens 1" in text
        beside = position(view, place.x + 8e-6, place.y + 12e-6)
        assert view.plot_widget.tooltip_at(beside) == ""
    hands.click_node(CIRCLE_PATH)
    assert hands.panel.calculated.warnings == (text,)  # the same words in the panel
    window.undo()
    settle()
    assert window.views.overlays.overlaps() == ()
    assert coloured(window.views.field_view, OVERLAP_COLOUR) == 0
    window.redo()
    window.overlays_action.setChecked(False)
    settle()
    assert coloured(window.views.field_view, OVERLAP_COLOUR) == 0
    view = window.views.field_view
    assert view.plot_widget.tooltip_at(position(view, place.x, place.y)) == ""


def test_a_click_goes_through_an_icon(hands):
    overlapping(hands)
    (place,) = hands.window.views.overlays.overlaps()
    click(hands.window.views.field_view, place.x, place.y)
    assert hands.document.selection == CIRCLE_PATH


def test_an_overlap_of_two_attached_elements_is_marked(hands):
    """The first two Lenses touch at their vertices. The front of the second bends toward the first
    less than that bends away, until it is cemented or curved the other way."""
    overlays = hands.window.views.overlays
    assert overlays.overlaps() == ()
    second = node_at(hands.project, attached(1))
    hands.document.apply(replace_node(hands.project, attached(1), replace(second, radius_1=-12e-6)))
    (sentence,) = overlap_texts(hands.project, overlays.overlaps())
    assert sentence.startswith("Second overlaps First")
    hands.click_node(attached(1))
    hands.click(hands.line("element", "radius_1").cement_button)
    assert overlays.overlaps() == ()


# ============================================
# FOCAL MARKS
# ============================================


def test_marks_on_an_axis_follow_the_selection(hands):
    overlays, view = hands.window.views.overlays, hands.window.views.field_view

    def marked():
        return {mark.path for mark in overlays.marks()}

    hands.document.select(None)
    assert marked() == {LENS_PATH}
    settle()
    pink = coloured(view, MARK_COLOUR)
    hands.click_node(attached(1))
    assert marked() == {LENS_PATH, attached(1)}
    settle()
    assert coloured(view, MARK_COLOUR) > pink
    hands.click_node(AXIS_PATH)
    assert marked() == {LENS_PATH, AXIS_PATH}
    values = {value.label for value in hands.panel.calculated.values}
    assert "Focal length" in values
    hands.click_node(SOURCE_PATH)
    assert marked() == {LENS_PATH}


def test_the_parts_of_a_selected_axis_have_colours_of_their_own(hands):
    """First and Second touch without matching, so three Lenses are three parts. Once they are
    cemented, they are one, and both show its marks."""
    window, view = hands.window, hands.window.views.field_view
    overlays = window.views.overlays
    hands.click_node(AXIS_PATH)
    settle()
    assert {mark.group for mark in overlays.marks() if mark.path != LENS_PATH} == {None, 0, 1, 2}
    # the tinted outlines are in the picture, not only the marks
    assert all(coloured(view, colour) > 40 for colour in GROUP_COLOURS[:3])
    in_view = [mark for mark in overlays.marks() if mark.x < hands.project.scene.width]
    assert len(in_view) > 3
    for mark in in_view:
        if mark.path != LENS_PATH:
            assert mark.owner in view.plot_widget.tooltip_at(position(view, mark.x, mark.y))
    second, first = (node_at(hands.project, attached(index)) for index in (1, 0))
    cemented = replace(second, radius_1=first.radius_2, conic_1=first.conic_2)
    hands.document.apply(replace_node(hands.project, attached(1), cemented))
    hands.click_node(AXIS_PATH)
    settle()
    assert {mark.group for mark in overlays.marks() if mark.path != LENS_PATH} == {None, 0, 1}
    shown = []
    for index in (0, 1):
        hands.click_node(attached(index))
        shown.append([(mark.x, mark.y) for mark in overlays.marks() if mark.path != LENS_PATH])
        assert "Focal length (group)" in {each.label for each in hands.panel.calculated.values}
    assert shown[0] == shown[1] and len(shown[0]) == 2
    hands.document.select(None)
    settle()
    assert all(coloured(view, colour) == 0 for colour in GROUP_COLOURS)


def test_a_sign_says_in_its_tooltip_what_touches(hands):
    window, view = hands.window, hands.window.views.field_view
    hands.document.select(None)
    settle()
    (contact,) = window.views.overlays.contacts()
    assert contact.kind is ContactKind.MISMATCHED
    pixel_size = view.plot_widget.pixel_size()  # [m]
    ((_, x, y),) = placed_signs((contact,), pixel_size)
    text = tooltip_at(view, x, y)
    assert "First" in text and "Second" in text and "match" in text
    window.overlays_action.setChecked(False)
    settle()
    assert view.plot_widget.tooltip_at(position(view, x, y)) == ""
