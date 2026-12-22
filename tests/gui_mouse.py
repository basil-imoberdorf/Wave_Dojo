"""A Scene to click in, and a simulated mouse for the views of the editor window (test_gui_overlays,
test_gui_node_dragging). Every event stays inside Qt: the real cursor never moves.
"""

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
)
from wave_dojo.gui.scene_plot import MICROMETRE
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


def click(view, x, y):
    """Click on a point [m] of the Scene."""
    QTest.mouseClick(view.plot_widget.viewport(), LEFT, pos=position(view, x, y).toPoint())
    settle()


def pixels(view) -> np.ndarray:
    """The plot as it is on screen, (height, width, 3) uint8 RGB."""
    image = view.plot_widget.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    data = np.frombuffer(image.constBits(), dtype=np.uint8)
    return data.reshape(image.height(), image.bytesPerLine() // 4, 4)[:, : image.width(), :3].copy()
