"""A Scene to click in, a simulated mouse for the views of the editor window (test_gui_overlays,
test_gui_node_dragging, test_gui_builder), and ``Hands``, which work in the Project tree and the
Properties panel (test_gui_properties, test_gui_scenario). Every event stays inside Qt: the real
cursor never moves.
"""

import time

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from wave_dojo.app import (
    BuilderItem,
    NodeGroup,
    NodePath,
    add_node,
    builder_node,
    new_project,
    node_at,
)
from wave_dojo.app.number_text import MICROMETRE
from wave_dojo.gui.project_tree import EYE_COLUMN, EYE_COLUMN_WIDTH
from wave_dojo.model import BasicShape, Circle, CustomIndexMaterial, Pose

LENS_PATH = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
CIRCLE_PATH = NodePath(NodeGroup.OPTICAL_ELEMENTS, 1)
SOURCE_PATH = NodePath(NodeGroup.SOURCES, 0)
SOURCE_X = 10e-6  # [m]
LEFT, NO_BUTTON = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
NO_KEY = Qt.KeyboardModifier.NoModifier


def settle():
    for _ in range(5):
        QApplication.processEvents()


def wait_until(condition, timeout: float = 10.0) -> None:
    """Let the event loop run until a condition holds. Fails if it doesn't within a time [s].

    Use it for whatever a timer of the application does. A fixed wait is too short now and then,
    because on a busy PC the timers are late."""
    deadline = time.perf_counter() + timeout
    while not condition():
        assert time.perf_counter() < deadline, f"not reached within {timeout} s"
        QApplication.processEvents()
        time.sleep(0.005)


def project_with_nodes():
    """99 × 33 µm with a Line Source at x = 10 µm, a Lens at 30 µm and a circle at 60 µm."""
    project = new_project(1800)
    middle = project.scene.height / 2  # [m]
    glass = CustomIndexMaterial(refractive_index=1.5)
    circle = BasicShape(
        pose=Pose(60e-6, middle), geometry=Circle(radius=5e-6), material=glass, name="Circle 1"
    )
    for node in (
        builder_node(BuilderItem.BICONVEX_LENS, project.scene, 30e-6, middle),
        circle,
        builder_node(BuilderItem.LINE_SOURCE, project.scene, SOURCE_X, middle),
    ):
        project = add_node(project, node).project
    return project


def position(view, x, y):
    """Where a point [m] of the Scene is in a view: logical pixels of its viewport."""
    return view.view_box.mapViewToScene(QPointF(x / MICROMETRE, y / MICROMETRE))


def send(view, kind, point, button, buttons, modifiers=NO_KEY):
    """One mouse event at a pixel of a view."""
    viewport = view.plot_widget.viewport()
    event = QMouseEvent(
        kind, point, QPointF(viewport.mapToGlobal(point)), button, buttons, modifiers
    )
    QApplication.sendEvent(viewport, event)


def press(view, point, modifiers=NO_KEY):
    send(view, QEvent.Type.MouseButtonPress, point, LEFT, LEFT, modifiers)


def move(view, point, modifiers=NO_KEY, buttons=LEFT):
    send(view, QEvent.Type.MouseMove, point, NO_BUTTON, buttons, modifiers)


def release(view, point, modifiers=NO_KEY):
    send(view, QEvent.Type.MouseButtonRelease, point, LEFT, NO_BUTTON, modifiers)


def drag(view, start, *points, modifiers=NO_KEY):
    """Press at a point [px], move over others, and release at the last one."""
    press(view, start, modifiers)
    for point in points:
        move(view, point, modifiers)
    release(view, (points or (start,))[-1], modifiers)
    settle()


def show_views_on_screen(window):
    """Bring the views onto Qt's offscreen screen, which is only 800 × 800 px. A Builder item asks
    Qt what is under the cursor, and beyond the screen there is nothing."""
    window.resize(1500, 780)
    window.move(-window.tree_panel.width(), 0)
    settle()


def send_to_item(window, item, kind, view, point, button, buttons, modifiers=NO_KEY):
    """One mouse event of a Builder item, which hears of the mouse wherever it is. The point is a
    pixel of a view, or of the item if the view is None."""
    widget = window.builder.buttons[item]
    on_screen = (widget if view is None else view.plot_widget.viewport()).mapToGlobal(point)
    event = QMouseEvent(
        kind, widget.mapFromGlobal(on_screen), on_screen, button, buttons, modifiers
    )
    QApplication.sendEvent(widget, event)


def carry_item(window, item, view, *points, modifiers=NO_KEY):
    """Take a Builder item to a view and over some pixels of it, without letting go."""
    start = QPointF(20, 20)  # [px] on the item
    send_to_item(window, item, QEvent.Type.MouseButtonPress, None, start, LEFT, LEFT, modifiers)
    away = start + QPointF(-10, 0)
    send_to_item(window, item, QEvent.Type.MouseMove, None, away, NO_BUTTON, LEFT, modifiers)
    for point in points:
        send_to_item(window, item, QEvent.Type.MouseMove, view, point, NO_BUTTON, LEFT, modifiers)


def drop_item(window, item, view, point, modifiers=NO_KEY):
    """Release a Builder item at a pixel of a view."""
    kind = QEvent.Type.MouseButtonRelease
    send_to_item(window, item, kind, view, point, LEFT, NO_BUTTON, modifiers)
    settle()


def add_item(window, item, view, x, y, modifiers=NO_KEY):
    """Drag a Builder item to a point [m] of the Scene in a view."""
    point = position(view, x, y)
    carry_item(window, item, view, point + QPointF(9, 9), point, modifiers=modifiers)
    drop_item(window, item, view, point, modifiers)


def click(view, x, y):
    """Click on a point [m] of the Scene."""
    QTest.mouseClick(view.plot_widget.viewport(), LEFT, pos=position(view, x, y).toPoint())
    settle()


def pixels(view) -> np.ndarray:
    """The plot as it is on screen, (height, width, 3) uint8 RGB."""
    image = view.plot_widget.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    data = np.frombuffer(image.constBits(), dtype=np.uint8)
    return data.reshape(image.height(), image.bytesPerLine() // 4, 4)[:, : image.width(), :3].copy()


class Hands:
    """A user at the window: selects in the tree, clicks into fields and types."""

    def __init__(self, window, dialogs):
        self.window = window
        self.dialogs = dialogs
        self.document = window.document
        self.panel = window.properties
        self.tree = window.tree

    @property
    def project(self):
        return self.document.project

    @property
    def node(self):
        return node_at(self.project, self.document.selection)

    @property
    def edits(self):
        """How many Edits can be undone."""
        return self.document._position

    def click_node(self, path):
        item = self.tree.item_at(path)
        self.tree.scrollToItem(item)
        QTest.mouseClick(
            self.tree.viewport(),
            Qt.MouseButton.LeftButton,
            pos=self.tree.visualItemRect(item).center(),
        )
        settle()

    def click_eye(self, path, double=False):
        """Click on the eye of a node, which switches it off or on."""
        item = self.tree.item_at(path)
        self.tree.scrollToItem(item)
        middle = self.tree.visualItemRect(item).center()  # [px]
        middle.setX(self.tree.columnViewportPosition(EYE_COLUMN) + EYE_COLUMN_WIDTH // 2)
        press = QTest.mouseDClick if double else QTest.mouseClick
        press(self.tree.viewport(), Qt.MouseButton.LeftButton, pos=middle)
        settle()

    def line(self, *path):
        return next(line for line in self.panel._lines if line.widget_for(path) is not None)

    def widget(self, *path):
        return self.line(*path).widget_for(path)

    def click(self, widget):
        self.panel.scroll_area.ensureWidgetVisible(widget)
        settle()
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton)
        settle()

    def begin(self, text, *path):
        """Type into a field without finishing."""
        field = self.widget(*path)
        self.click(field)
        field.selectAll()
        QTest.keyClicks(field, text)
        return field

    def press(self, key, modifiers=Qt.KeyboardModifier.NoModifier):
        """Press a key wherever the keyboard is."""
        QTest.keyClick(QApplication.focusWidget() or self.window, key, modifiers)
        settle()

    def type(self, text, *path, key=Qt.Key.Key_Return):
        self.begin(text, *path)
        self.press(key)
