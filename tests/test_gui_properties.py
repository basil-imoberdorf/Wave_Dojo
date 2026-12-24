"""The Project tree and the Properties panel in the editor window (SPEC §6, WP2.5), worked with keys
and mouse clicks.

Offscreen, with a fake worker. What the fields are and what they do to the Project is tested
without Qt in ``test_app_property_editor.py``.
"""

import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_fakes import FakeDialogs, FakeWorker  # noqa: E402
from gui_mouse import Hands, settle  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QContextMenuEvent, QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLineEdit, QMenu  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    DISPLAY_PATH,
    SCENE_PATH,
    SIMULATION_PATH,
    BuilderItem,
    NodeGroup,
    NodePath,
    add_node,
    builder_node,
    delete_node,
    new_project,
    node_at,
    precompute_controller,
)
from wave_dojo.app.project_tree import listed_paths  # noqa: E402
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.gui.text_fields import TypedField  # noqa: E402
from wave_dojo.model import (  # noqa: E402
    AxisEntry,
    CustomIndexMaterial,
    Lens,
    OpticalAxis,
    Pose,
)
from wave_dojo.model.project_json import load_project  # noqa: E402

EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.json"))
LENS = Lens(
    name="Lens 1",
    pose=Pose(30e-6, 16.5e-6),
    radius_1=10e-6,
    radius_2=float("inf"),
    centre_thickness=5e-6,
    clear_aperture=15e-6,
    material=CustomIndexMaterial(refractive_index=1.5),
)
LENS_PATH = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
CIRCLE_PATH = NodePath(NodeGroup.OPTICAL_ELEMENTS, 1)
SOURCE_PATH = NodePath(NodeGroup.SOURCES, 0)
CONTROL = Qt.KeyboardModifier.ControlModifier
SHIFT = Qt.KeyboardModifier.ShiftModifier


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
def make_hands(application, tmp_path):
    windows = []

    def make(project, worker=None):
        dialogs = FakeDialogs()
        window = EditorWindow(worker or FakeWorker(), tmp_path / "user", project, None, dialogs)
        window.resize(1400, 900)
        window.show()
        window.start()
        window.activateWindow()  # offscreen, every window that opens is the active one: the Scope
        settle()
        windows.append((window, dialogs))
        return Hands(window, dialogs)

    yield make
    for window, dialogs in windows:
        dialogs.save_choice = SaveChoice.DISCARD
        window.close()


def example_scene():
    """A Lens that a Circle overlaps, and a beam."""
    project = new_project(1800)
    for node in (
        LENS,
        builder_node(BuilderItem.CIRCLE, project.scene, 31e-6, 16.5e-6),
        builder_node(BuilderItem.GAUSSIAN_BEAM, project.scene, 5e-6, 16.5e-6),
    ):
        project = add_node(project, node).project
    return project


@pytest.fixture
def hands(make_hands):
    hands = make_hands(example_scene())
    hands.click_node(LENS_PATH)
    return hands


# ============================================
# Typing
# ============================================


@pytest.mark.parametrize("as_frequency", [False, True], ids=["wavelength", "frequency"])
@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_tabbing_through_all_fields_of_an_example_changes_nothing(make_hands, path, as_frequency):
    """The acceptance criterion, with the Tab key, also with a Source of another wavelength."""
    project = load_project(path)
    odd = replace(project.scene.sources[0], wavelength=443.123456789012e-9)  # [m]
    hands = make_hands(add_node(project, odd).project)
    before = hands.project
    if as_frequency:
        hands.click_node(SCENE_PATH)
        hands.click(hands.widget("type_frequency"))
    nodes = (SCENE_PATH, SIMULATION_PATH, DISPLAY_PATH, *listed_paths(before))
    for node in nodes:
        hands.click_node(node)
        assert hands.document.selection == node
        fields = [field for line in hands.panel._lines for field in line.typed_fields()]
        fields = [field for field in fields if field.isEnabled()]  # Tab skips greyed ones
        fields[0].setFocus()
        seen = []
        for _ in range(100):  # until the keyboard has left the panel
            focused = QApplication.focusWidget()
            if focused is None or not hands.panel.isAncestorOf(focused):
                break
            seen.append(focused)
            hands.press(Qt.Key.Key_Tab)
            if QApplication.focusWidget() is seen[0]:
                break
        assert [field for field in seen if isinstance(field, TypedField)] == fields
    assert hands.project is before
    assert hands.edits == 0


@pytest.mark.parametrize("key", [Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Tab])
def test_a_value_applies_when_typing_is_finished_and_not_before(hands, key):
    before = hands.project
    hands.begin("12,3", "pose", "x")
    assert hands.project is before
    hands.press(key)
    assert hands.node == replace(LENS, pose=Pose(12.3e-6, 16.5e-6))
    assert hands.edits == 1
    assert hands.widget("pose", "x").text() == "12.3"


def test_enter_leaves_the_field_and_tab_goes_to_the_next(hands):
    hands.type("31", "pose", "x")
    assert not isinstance(QApplication.focusWidget(), QLineEdit)
    hands.type("32", "pose", "x", key=Qt.Key.Key_Tab)
    assert QApplication.focusWidget() is hands.widget("pose", "y")


def test_leaving_a_field_for_another_node_applies_to_the_node_it_belongs_to(hands):
    circle = node_at(hands.project, CIRCLE_PATH)
    hands.begin("12", "pose", "x")
    hands.click_node(CIRCLE_PATH)
    assert hands.document.selection == CIRCLE_PATH
    assert node_at(hands.project, LENS_PATH).pose.x == 12e-6
    assert hands.node == circle
    assert hands.widget("pose", "x").text() == "31"


def test_a_click_beside_the_fields_applies(hands):
    hands.begin("12", "pose", "x")
    QTest.mouseClick(hands.panel._content, Qt.MouseButton.LeftButton, pos=QPoint(2, 2))
    settle()
    assert hands.node.pose.x == 12e-6


def test_escape_restores_the_text_then_leaves_the_field(hands):
    before = hands.project
    field = hands.begin("99", "pose", "x")
    hands.press(Qt.Key.Key_Escape)
    assert field.text() == "30" and QApplication.focusWidget() is field
    hands.press(Qt.Key.Key_Escape)
    assert QApplication.focusWidget() is not field
    assert hands.project is before and hands.edits == 0


def test_shortcuts_dont_fire_while_typing(hands):
    before = hands.project
    field = hands.begin("12", "pose", "x")
    playing = hands.window.player.playing
    for key, modifiers in (
        (Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier),
        (Qt.Key.Key_D, CONTROL),
        (Qt.Key.Key_Up, CONTROL),
        (Qt.Key.Key_Down, CONTROL),
        (Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier),
        (Qt.Key.Key_Left, Qt.KeyboardModifier.NoModifier),
        (Qt.Key.Key_F2, Qt.KeyboardModifier.NoModifier),
        (Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier),
    ):
        hands.press(key, modifiers)
        assert QApplication.focusWidget() is field, key
    assert hands.project is before
    assert hands.document.selection == LENS_PATH
    assert hands.window.player.playing == playing
    assert field.text() == "1 2"


def test_control_z_takes_back_typing_first_and_then_the_last_edit(hands):
    hands.type("12", "pose", "x")
    field = hands.begin("99", "pose", "x")
    hands.press(Qt.Key.Key_Z, CONTROL)
    assert field.text() != "99" and hands.node.pose.x == 12e-6
    hands.press(Qt.Key.Key_Escape)
    hands.press(Qt.Key.Key_Z, CONTROL)
    assert hands.node.pose.x == 30e-6
    assert field.text() == "30" and QApplication.focusWidget() is field
    hands.press(Qt.Key.Key_Y, CONTROL)
    assert hands.node.pose.x == 12e-6


def test_what_is_being_typed_is_saved(hands, tmp_path):
    hands.dialogs.path_to_save = tmp_path / "saved.json"
    hands.begin("12", "pose", "x")
    hands.press(Qt.Key.Key_S, CONTROL)
    assert node_at(load_project(tmp_path / "saved.json"), LENS_PATH).pose.x == 12e-6


def test_closing_asks_about_what_is_being_typed(hands):
    hands.begin("12", "pose", "x")
    hands.dialogs.save_choice = SaveChoice.CANCEL
    hands.window.close()
    assert hands.dialogs.asked[-1:] == ["save changes"]


@pytest.mark.parametrize("text", ["1e6", "1e12", "1e300", "1e-300", "-1e30", "abc", "", "nan"])
def test_absurd_input_never_breaks_anything(hands, text):
    """In every number field of every node, and the panel can be used afterwards."""
    before = hands.project
    for node in (SCENE_PATH, SIMULATION_PATH, LENS_PATH, CIRCLE_PATH, SOURCE_PATH):
        hands.click_node(node)
        count = sum(len(line.typed_fields()) for line in hands.panel._lines)
        for index in range(count):
            fields = [field for line in hands.panel._lines for field in line.typed_fields()]
            field = fields[index]
            field.setFocus()
            field.selectAll()
            QTest.keyClicks(field, text) if text else QTest.keyClick(field, Qt.Key.Key_Backspace)
            hands.press(Qt.Key.Key_Return)
            while hands.window.undo_action.isEnabled():
                hands.window.undo_action.trigger()
            assert hands.project is before or hands.project == before
            assert not hands.panel.has_draft
            hands.document.select(node)
            settle()


# ============================================
# The Draft
# ============================================


def test_radius_first_then_the_aperture(hands):
    """The acceptance criterion, typed."""
    before = hands.project
    hands.type("5", "radius_1")
    assert hands.project is before
    assert hands.widget("radius_1").property("unapplied")
    assert not hands.widget("clear_aperture").property("unapplied")
    assert hands.panel.footer.isVisible()
    assert "Front radius R₁" in hands.panel.message.text()
    assert QApplication.focusWidget() is hands.widget("radius_1")  # there is something to correct
    hands.type("8", "clear_aperture")
    assert hands.node == replace(LENS, radius_1=5e-6, clear_aperture=8e-6)
    assert hands.edits == 1
    assert not hands.panel.footer.isVisible()
    assert not hands.widget("radius_1").property("unapplied")


def test_undo_discards_a_draft_before_it_takes_back_an_edit(hands):
    hands.type("12", "pose", "x")
    hands.type("5", "radius_1")
    assert "typed values" in hands.window.undo_action.text()
    hands.press(Qt.Key.Key_Z, CONTROL)
    assert not hands.panel.has_draft
    assert hands.widget("radius_1").text() == "10"
    assert hands.node.pose.x == 12e-6
    assert "typed values" not in hands.window.undo_action.text()
    hands.press(Qt.Key.Key_Z, CONTROL)
    assert hands.node.pose.x == 30e-6


@pytest.mark.parametrize("way", ["escape", "button"])
def test_a_draft_can_be_discarded(hands, way):
    hands.type("5", "radius_1")
    if way == "escape":
        hands.press(Qt.Key.Key_Escape)
    else:
        hands.click(hands.panel.discard_button)
    assert hands.widget("radius_1").text() == "10"
    assert not hands.panel.footer.isVisible() and hands.edits == 0


def test_a_draft_that_is_left_is_dropped_and_the_status_bar_says_so(hands):
    before = hands.project
    hands.type("5", "radius_1")
    hands.click_node(CIRCLE_PATH)
    assert hands.project is before
    assert "Front radius R₁" in hands.window.statusBar().currentMessage()


def test_deleting_the_node_with_a_draft(hands):
    hands.type("5", "radius_1")
    hands.window.delete_action.trigger()
    settle()
    assert len(hands.project.scene.optical_elements) == 1
    assert not hands.panel.has_draft and hands.document.selection is None
    assert hands.panel.hint.isVisible() and hands.panel._lines == []
    hands.window.undo()
    assert hands.project.scene.optical_elements[0] == LENS


def test_an_edit_from_elsewhere_removes_the_node_being_typed_in(hands):
    """As when a view or the builder changes the document while a field has the keyboard."""
    hands.begin("12", "pose", "x")
    hands.document.apply(delete_node(hands.project, LENS_PATH))
    settle()
    assert len(hands.project.scene.optical_elements) == 1
    assert hands.edits == 1  # and "12" went nowhere


# ============================================
# Kinds, buttons, vertices
# ============================================


def choose(hands, label, *path):
    """Choose an option of a dropdown with the keyboard, as a popup needs a real screen."""
    box = hands.widget(*path)
    box.setFocus()
    box.setCurrentIndex(box.findText(label))
    box.activated.emit(box.currentIndex())
    settle()


def test_another_kind_brings_its_fields_and_the_keyboard_stays(hands):
    choose(hands, "N-BK7", "material")
    labels = [line.placed.field.label for line in hands.panel._lines]
    assert "Refractive index n" not in labels
    assert QApplication.focusWidget() is hands.widget("material")
    choose(hands, "Custom n", "material")
    assert hands.widget("material", "refractive_index").isVisible()
    assert hands.edits == 2


def test_the_flat_button(hands):
    hands.click(hands.line("radius_1").special_button)
    assert hands.node.radius_1 == float("inf") and hands.widget("radius_1").text() == "∞"
    hands.click(hands.line("radius_1").special_button)
    assert not hands.panel.has_draft
    assert hands.node.radius_1 != float("inf")


def test_a_typed_conic_constant_names_the_curve_beside_it(hands):
    line = hands.line("conic_1")
    assert (hands.widget("conic_1").text(), line.unit.text()) == ("0", "circle")
    hands.type("-2.25", "conic_1")
    assert hands.node == replace(LENS, conic_1=-2.25) and hands.edits == 1
    assert line.unit.text() == "hyperbola" and hands.line("conic_2").unit.text() == "flat"
    # the name follows a change of the radius, too
    hands.click(hands.line("radius_1").special_button)
    assert hands.line("conic_1").unit.text() == "flat" and hands.node.conic_1 == -2.25


def test_a_button_applies_what_is_being_typed_first(hands):
    hands.begin("12", "pose", "x")
    hands.click(hands.line("radius_1").special_button)
    assert hands.node.pose.x == 12e-6 and hands.node.radius_1 == float("inf")
    assert hands.edits == 2


def test_the_buttons_of_a_position(hands):
    scene = hands.project.scene
    hands.type("3", "pose", "y")
    hands.begin("12", "pose", "x")
    hands.click(hands.line("pose", "y").centre_button)  # applies what is being typed first
    assert hands.node.pose == Pose(12e-6, scene.height / 2)
    hands.click(hands.line("pose", "x").centre_button)
    assert hands.node.pose == Pose(scene.width / 2, scene.height / 2)
    edits = hands.edits
    hands.click(hands.widget("pose", "relative_positions"))
    assert hands.widget("pose", "x").text() == "0.5" and hands.edits == edits
    hands.click_node(SOURCE_PATH)  # the same for every node
    assert hands.line("pose", "x").unit.text().startswith("× width")
    hands.type("0.2", "pose", "x")
    assert hands.node.pose.x == pytest.approx(0.2 * scene.width, rel=1e-15)


def test_the_table_of_vertices(make_hands):
    project = new_project(1800)
    polygon = builder_node(BuilderItem.POLYGON, project.scene, 30e-6, 16.5e-6)
    hands = make_hands(add_node(project, polygon).project)
    hands.click_node(LENS_PATH)
    table = hands.panel._lines[-2]
    assert not any(button.isEnabled() for button in table.remove_buttons)
    hands.click(table.add_buttons[0])
    assert len(hands.node.geometry.vertices) == 4
    hands.type("1,5", "geometry", "vertices", 1, 1)
    assert hands.node.geometry.vertices[1][1] == 1.5e-6
    table = hands.line("geometry", "vertices", 0, 0)
    hands.click(table.remove_buttons[1])
    assert hands.node == polygon or len(hands.node.geometry.vertices) == 3


def test_the_wheel_scrolls_past_a_dropdown(hands):
    before = hands.project
    box = hands.widget("material")
    wheel = QWheelEvent(
        QPointF(5, 5),
        QPointF(box.mapToGlobal(QPoint(5, 5))),
        QPoint(),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(box, wheel)
    assert hands.project is before


# ============================================
# Derived values
# ============================================


def test_derived_values_follow_the_scene_and_not_the_progress(make_hands, monkeypatch):
    monkeypatch.setattr(precompute_controller, "EDIT_DELAY", 0.001)
    worker = FakeWorker()
    hands = make_hands(example_scene(), worker)
    hands.click_node(SCENE_PATH)

    def shown():
        return {value.label: value.text for value in hands.panel.calculated.values}

    assert shown()["Cell size"] == "0.055 µm" and "Precompute time" in shown()
    hands.type("20", "cells_per_wavelength")
    assert shown()["Cell size"] == "0.0275 µm"

    calls = []
    monkeypatch.setattr(hands.panel, "_calculate", lambda: calls.append(1))
    hands.window._show_precompute()
    hands.window._show_precompute()
    assert calls == []


def test_a_design_wavelength_outside_the_range_of_a_material(make_hands):
    project = new_project(1800)
    lens = builder_node(BuilderItem.PLANO_CONVEX_LENS, project.scene, 30e-6, 16.5e-6)
    hands = make_hands(add_node(project, lens).project)
    hands.click_node(SCENE_PATH)
    hands.type("9", "design_wavelength")
    assert hands.panel.has_draft and "N-BK7" in hands.panel.message.text()
    hands.type("0.6", "design_wavelength")
    scene = hands.project.scene
    assert scene.design_wavelength == 0.6e-6
    assert scene.design_wavelength / scene.cell_size == pytest.approx(10)


# ============================================
# Layout
# ============================================


@pytest.mark.parametrize("node", [SCENE_PATH, LENS_PATH, SOURCE_PATH])
def test_a_short_panel_scrolls_and_cuts_nothing_off(hands, node):
    """The width can't be tested here, as Qt has much wider letters offscreen."""
    window = hands.window
    window.resizeDocks([window.tree_panel], [300], Qt.Orientation.Horizontal)
    window.resizeDocks([window.properties_panel], [200], Qt.Orientation.Vertical)
    hands.click_node(node)
    settle()
    assert window.properties_panel.width() <= 300
    area = hands.panel.scroll_area
    assert area.verticalScrollBar().maximum() > 0
    for line in hands.panel._lines:
        needed = line.label.heightForWidth(line.label.width())
        assert line.label.height() >= needed
        for field in line.typed_fields():
            assert field.height() >= field.minimumSizeHint().height()


# ============================================
# The Project tree
# ============================================


def test_the_tree_and_the_document_share_the_selection(hands):
    hands.document.select(SOURCE_PATH)
    settle()
    assert hands.tree.currentItem() is hands.tree.item_at(SOURCE_PATH)
    assert hands.panel.title.text() == "Gaussian Beam 1"
    hands.document.select(None)
    settle()
    assert hands.tree.selectedItems() == [] and hands.panel.hint.isVisible()


def test_the_shortcuts_of_the_tree(hands):
    hands.press(Qt.Key.Key_D, CONTROL)
    names = [node.name for node in hands.project.scene.optical_elements]
    assert len(names) == 3 and hands.document.selection.index in (1, 2)
    hands.press(Qt.Key.Key_Delete)
    assert hands.project.scene.optical_elements[0] == LENS
    hands.click_node(LENS_PATH)
    hands.press(Qt.Key.Key_Down, CONTROL)
    assert hands.document.selection == CIRCLE_PATH and hands.node == LENS
    hands.press(Qt.Key.Key_Down, CONTROL)  # at the end: nothing, and no other node is selected
    assert hands.document.selection == CIRCLE_PATH and hands.node == LENS
    assert not hands.window.move_down_action.isEnabled()
    hands.press(Qt.Key.Key_Up, CONTROL)
    assert hands.document.selection == LENS_PATH and hands.node == LENS


def test_nothing_can_be_done_with_the_scene_or_the_settings(hands):
    for path in (SCENE_PATH, SIMULATION_PATH, DISPLAY_PATH, None):
        hands.document.select(path)
        assert not any(action.isEnabled() for action in hands.window.node_actions)


def name_editor(hands):
    return next(
        (editor for editor in hands.tree.viewport().findChildren(QLineEdit) if editor.isVisible()),
        None,
    )


@pytest.mark.parametrize("key", [Qt.Key.Key_Return, Qt.Key.Key_Tab])
def test_rename_in_place(hands, key):
    hands.press(Qt.Key.Key_F2)
    editor = name_editor(hands)
    assert editor.text() == "Lens 1"
    editor.selectAll()
    QTest.keyClicks(editor, "Main lens")
    QTest.keyClick(editor, Qt.Key.Key_Delete)
    QTest.keyClick(editor, Qt.Key.Key_D, CONTROL)
    assert len(hands.project.scene.optical_elements) == 2
    QTest.keyClick(editor, key)
    settle()
    assert hands.node == replace(LENS, name="Main lens") and hands.edits == 1
    assert hands.tree.currentItem().text(0) == "Main lens"
    assert name_editor(hands) is None
    assert hands.widget("name").text() == "Main lens"


def test_a_rename_brings_a_closed_tree_back(hands):
    hands.window.tree_panel.close()
    hands.window.rename_action.trigger()
    settle()
    assert hands.window.tree_panel.isVisible() and name_editor(hands) is not None


def test_escape_ends_a_rename_and_the_shown_number_isnt_part_of_the_name(hands):
    hands.press(Qt.Key.Key_F2)
    QTest.keyClicks(name_editor(hands), "x")
    QTest.keyClick(name_editor(hands), Qt.Key.Key_Escape)
    settle()
    assert hands.edits == 0 and name_editor(hands) is None

    hands.document.select(CIRCLE_PATH)
    hands.type("Lens 1", "name")
    assert hands.tree.item_at(LENS_PATH).text(0) == "Lens 1 #1"
    hands.click_node(LENS_PATH)
    hands.press(Qt.Key.Key_F2)
    assert name_editor(hands).text() == "Lens 1"


def test_a_name_being_typed_in_the_tree_is_saved(hands, tmp_path):
    hands.dialogs.path_to_save = tmp_path / "saved.json"
    hands.press(Qt.Key.Key_F2)
    name_editor(hands).selectAll()
    QTest.keyClicks(name_editor(hands), "Main lens")
    QTest.keyClick(name_editor(hands), Qt.Key.Key_S, CONTROL)
    settle()
    saved = load_project(tmp_path / "saved.json")
    assert node_at(saved, LENS_PATH).name == "Main lens"


def test_the_context_menu_selects_the_node_and_has_the_actions(hands):
    def open_menu(path):
        position = hands.tree.visualItemRect(hands.tree.item_at(path)).center()
        reason = QContextMenuEvent.Reason.Mouse
        event = QContextMenuEvent(reason, position, hands.tree.viewport().mapToGlobal(position))
        QApplication.sendEvent(hands.tree.viewport(), event)
        return next((menu for menu in hands.tree.findChildren(QMenu) if menu.isVisible()), None)

    menu = open_menu(CIRCLE_PATH)
    assert hands.document.selection == CIRCLE_PATH
    assert [action.text().replace("&", "") for action in menu.actions()] == [
        "Rename",
        "Duplicate",
        "Delete",
        "Move up",
        "Move down",
        "Switch off",
        "Reverse",
        "Detach from axis",
        "Remove axis, keep elements",
    ]
    menu.close()
    settle()
    assert open_menu(SCENE_PATH) is None


def test_collapsed_groups_stay_collapsed_when_nodes_are_added(hands):
    hands.tree.item_at(SOURCE_PATH).parent().setExpanded(False)
    hands.window.duplicate_action.trigger()
    settle()
    assert not hands.tree.item_at(SOURCE_PATH).parent().isExpanded()
    assert hands.tree.item_at(CIRCLE_PATH).parent().isExpanded()


def test_an_element_on_an_optical_axis(make_hands):
    lens = replace(LENS, pose=None)
    axis = OpticalAxis(
        name="Axis",
        pose=Pose(10e-6, 16.5e-6),
        entries=(AxisEntry(gap=2e-6, element=lens), AxisEntry(gap=3e-6, element=lens)),
    )
    hands = make_hands(add_node(new_project(1800), axis).project)
    first, second = (NodePath(NodeGroup.OPTICAL_ELEMENTS, 0, index) for index in (0, 1))
    hands.click_node(first)
    hands.type("4", "gap")
    assert hands.project.scene.optical_elements[0].entries[0].gap == 4e-6
    hands.click_node(first)
    hands.press(Qt.Key.Key_Down, CONTROL)
    assert hands.document.selection == second
    hands.press(Qt.Key.Key_Delete)
    assert len(hands.project.scene.optical_elements[0].entries) == 1


# ============================================
# Wavelength or frequency (WP2.5b)
# ============================================


def test_the_other_of_wavelength_and_frequency_is_greyed_out(hands):
    before = hands.project
    hands.click_node(SOURCE_PATH)
    wavelength, frequency = ("wavelength",), ("frequency",)
    assert hands.widget(*wavelength).text() == "0.55"
    assert hands.widget(*frequency).text() == "545.0771964"
    assert hands.widget(*wavelength).isEnabled() and not hands.widget(*frequency).isEnabled()
    hands.click(hands.widget("type_frequency"))
    assert hands.widget(*frequency).isEnabled() and not hands.widget(*wavelength).isEnabled()
    hands.click_node(SCENE_PATH)  # the choice is the same for the Design Wavelength
    assert not hands.widget("design_wavelength").isEnabled()
    assert hands.project is before and hands.edits == 0
    hands.click_node(SOURCE_PATH)
    hands.type("666.2", *frequency)
    assert hands.node.wavelength == pytest.approx(450.0037e-9, rel=1e-6) and hands.edits == 1
    assert hands.panel.calculated.notes == ()  # glass has its own n for this light


def test_switching_while_a_wavelength_is_being_typed(hands):
    hands.click_node(SOURCE_PATH)
    hands.begin("0.45", "wavelength")
    hands.click(hands.widget("type_frequency"))
    assert hands.node.wavelength == 450e-9 and hands.edits == 1
    assert hands.widget("frequency").text() == "666.2054622"


# ============================================
# THE SPECTRUM (WP4.5)
# ============================================


def test_a_source_gets_the_spectrum_and_the_status_bar_says_what_it_does_to_the_grid(hands):
    before = hands.project
    hands.click_node(SOURCE_PATH)
    choose(hands, "Spectrum", "light")
    assert hands.node.has_spectrum and hands.edits == 1
    assert "12 cells per wavelength instead of 10" in hands.window.statusBar().currentMessage()
    names = [line.placed.path[-1] for line in hands.panel._lines]
    assert not {"wavelength", "frequency", "type_frequency", "colour"} & set(names)
    assert "3 times as long" in " ".join(hands.panel.calculated.notes)
    hands.document.undo()
    settle()
    assert hands.project == before
    assert "10 cells per wavelength again" in hands.window.statusBar().currentMessage()
    assert hands.widget("wavelength").text() == "0.55"


def test_the_list_of_the_spectrum(hands):
    hands.click_node(SCENE_PATH)
    line = next(line for line in hands.panel._lines if line.placed.path == ("spectrum",))
    assert [field.text() for _, field in line.fields] == ["0.63", "0.532", "0.467"]
    assert [one.shown for one in line.colours] == ["#ff0000", "#00ff00", "#0000ff"]
    hands.type("450 nm", "spectrum", 2, "wavelength")
    assert hands.node.spectrum[2].wavelength == 450e-9 and hands.edits == 1
    hands.click(line.add_button)
    line = hands.line("spectrum", 0, "wavelength")
    assert len(line.fields) == len(hands.node.spectrum) == 4
    hands.click(line.remove_buttons[3])
    line = hands.line("spectrum", 0, "wavelength")
    assert len(line.fields) == len(hands.node.spectrum) == 3
    hands.click(line.eyes[0])
    hands.click(line.eyes[1])
    assert [entry.enabled for entry in hands.node.spectrum] == [False, False, True]
    assert not line.eyes[2].isEnabled() and not line.remove_buttons[2].isEnabled()
    assert line.eyes[0].isEnabled() and line.remove_buttons[0].isEnabled()
    edits = hands.edits
    hands.click(line.eyes[2])
    assert hands.edits == edits and hands.node.spectrum[2].enabled
    hands.click(line.eyes[0])
    assert line.eyes[2].isEnabled() and line.remove_buttons[2].isEnabled()


def test_a_wavelength_that_is_there_twice_is_marked_and_not_applied(hands):
    hands.click_node(SCENE_PATH)
    before = hands.project
    hands.type("0.532", "spectrum", 0, "wavelength")
    assert hands.project is before and hands.panel.has_draft
    hands.press(Qt.Key.Key_Escape)
    hands.type("0.6", "spectrum", 0, "wavelength")
    assert hands.node.spectrum[0].wavelength == 600e-9 and not hands.panel.has_draft


def test_a_button_of_the_spectrum_applies_what_is_being_typed_first(hands):
    hands.click_node(SCENE_PATH)
    hands.begin("450 nm", "spectrum", 2, "wavelength")
    hands.click(hands.line("spectrum", 0, "wavelength").add_button)
    assert hands.node.spectrum[2].wavelength == 450e-9 and len(hands.node.spectrum) == 4


def test_a_colour_is_picked_in_the_dialog_and_automatic_goes_back(hands):
    hands.click_node(SCENE_PATH)
    red = hands.line("spectrum", 0, "wavelength").colours[0]
    assert red.automatic.isChecked()
    hands.click(red.swatch)  # cancelled
    assert hands.dialogs.asked == ["colour instead of #ff0000"] and hands.edits == 0
    hands.dialogs.colour_choice = "#ff8800"
    hands.click(red.swatch)
    assert hands.node.spectrum[0].colour == red.shown == "#ff8800"
    assert not red.automatic.isChecked() and hands.edits == 1
    hands.click(red.automatic)
    assert hands.node.spectrum[0].colour is None and red.shown == "#ff0000"


def test_the_colour_of_a_source_with_its_own_wavelength(hands):
    hands.click_node(SOURCE_PATH)
    choose(hands, "Own wavelength", "light")
    line = next(line for line in hands.panel._lines if line.placed.path == ("colour",))
    assert line.buttons.shown == "#00ff00"
    hands.dialogs.colour_choice = "#00ffff"
    hands.click(line.buttons.swatch)
    assert hands.node.colour == line.buttons.shown == "#00ffff"
    hands.click(line.buttons.automatic)
    assert hands.node.colour is None
    hands.click(line.buttons.automatic)  # switched off, the colour stays and no longer follows
    assert hands.node.colour == "#00ff00"
