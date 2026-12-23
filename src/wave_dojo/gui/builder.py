"""The Builder (SPEC §6): the panel whose items are dragged onto a view, and the hint in a Scene
without a Source.

**Ordinary mouse events, no ``QDrag``.** Qt sends all mouse events to the widget where the button
was pressed until it is released, also from outside the window. So an item hears of the whole drag
and tells ``LinkedViews`` where the cursor is. ``QDrag`` is made for data that goes to other
programs. On Windows it runs an event loop of its own inside the press, in which playback and the
worker's results would have to keep working, and it leaves Esc and Alt to the system. This way a
new node goes through ``NodeDragging`` like one that is moved: the same outline, the same keys and
the same ways to end.

**Nothing hangs.** The state of the drag is in ``NodeDragging``. An item only remembers its press,
and forgets it when the drag has ended, whatever ended it (``NodeDragging.ended``).
"""

import math

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QHideEvent, QMouseEvent
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from wave_dojo.app import BUILDER_GROUPS, BuilderItem
from wave_dojo.gui.builder_icons import ICON_SIZE, builder_icon
from wave_dojo.gui.scene_plot import DRAG_DISTANCE
from wave_dojo.gui.views import LinkedViews
from wave_dojo.model import Project

COLUMNS = 2
MARGIN = 6  # [px]
MINIMUM_ITEM_WIDTH = 90  # [px] a panel dragged narrower cuts off the longest names
HEADING_SCALE = 1.15  # [-] size of a heading's letters
INSTRUCTION = "Drag an item onto a view."
# Lenses, mirrors and shapes each begin a new row
ROW_STARTS = (BuilderItem.CONCAVE_MIRROR, BuilderItem.RECTANGLE, BuilderItem.OPTICAL_AXIS)

_MATERIALS = "Its Material can also be a mirror or an absorber, for example to block light."
DESCRIPTIONS = {
    BuilderItem.BICONVEX_LENS: "Curved outwards on both sides. Brings parallel light to a focus.",
    BuilderItem.PLANO_CONVEX_LENS: (
        "Curved outwards on the left, flat on the right. Brings parallel light from the left to a "
        "focus."
    ),
    BuilderItem.BICONCAVE_LENS: "Curved inwards on both sides. Spreads parallel light.",
    BuilderItem.PLANO_CONCAVE_LENS: (
        "Curved inwards on the left, flat on the right. Spreads parallel light."
    ),
    BuilderItem.MENISCUS_LENS: (
        "Both sides are curved the same way, the left one more. Brings parallel light to a focus."
    ),
    BuilderItem.ASPHERIC_LENS: (
        "Flat on the left, a hyperbola on the right. Brings all parallel light from the left to "
        "one point, also from far off its axis, where a circle would miss it. Its conic constant "
        "is −n², and it stays as it is when you choose another glass or Design Wavelength. "
        "Then change it, too."
    ),
    BuilderItem.CONCAVE_MIRROR: (
        "Hollow on the left. Sends parallel light from the left back to a focus."
    ),
    BuilderItem.CONVEX_MIRROR: "Bulges to the left. Spreads the light that it sends back.",
    BuilderItem.PARABOLIC_MIRROR: (
        "Hollow on the left, as a parabola. Sends all parallel light from the left back to one "
        "point, also from far off its axis, where a circle would miss it."
    ),
    BuilderItem.RECTANGLE: f"A block of glass. {_MATERIALS}",
    BuilderItem.CIRCLE: f"A disc of glass. {_MATERIALS}",
    BuilderItem.ELLIPSE: f"An oval of glass. {_MATERIALS}",
    BuilderItem.POLYGON: (
        "A shape with any corners. It starts as a triangle of glass, a prism, and its corners can "
        f"be changed in the Properties panel. {_MATERIALS}"
    ),
    BuilderItem.DIFFRACTION_GRATING: (
        "A row of mirrors with slits between them. Splits a beam from the left into several beams, "
        "called orders. The closer the slits, the larger the angles between them. Its Material can "
        "also be an absorber, or glass, which wastes less light."
    ),
    BuilderItem.OPTICAL_AXIS: (
        "A line that keeps Lenses and mirrors in a row. It runs from the left Edge through "
        "the whole Scene, and you choose its height. What you drop near it, or drag there, is "
        "attached. Then it can be moved along the line, and pulling it far away detaches it."
    ),
    BuilderItem.POINT_SOURCE: "Sends out circular waves in all directions.",
    BuilderItem.LINE_SOURCE: (
        "Sends straight waves to the right: a wide beam of parallel light, equally strong "
        "everywhere."
    ),
    BuilderItem.GAUSSIAN_BEAM: (
        "Sends a narrow beam to the right, like a laser: strongest in the middle, fading towards "
        "its sides."
    ),
    BuilderItem.PROBE: (
        "Measures the waves along a line and changes nothing in them. The Scope shows them as "
        "curves, with the peak of the intensity and its width."
    ),
}


def scene_hint(project: Project, builder_shown: bool) -> tuple[str, str] | None:
    """What the views say while no Source emits, as a title and a text. None: nothing."""
    scene = project.scene
    if scene.enabled_sources:
        return None
    if scene.sources:
        return (
            "All Sources are switched off, so there are no waves",
            "Switch one on: click the eye beside it in the Project tree, or select it and press H.",
        )
    if scene.optical_elements:
        title = "There is no Source yet, so there are no waves"
        text = "Drag one from the Builder onto this view, for example a Line Source."
    else:
        title = "Drag a Source from the Builder onto this view"
        text = "For example a Line Source near the left border, and then a Lens to its right."
    if project.simulation.auto_precompute:
        text += " The waves start by themselves."
    else:
        text += " Then press Precompute."
    if not builder_shown:
        text += "\nThe Builder is closed. Open it with View → Builder."
    return title, text


class _ItemButton(QToolButton):
    """One item: its picture above its name. See the module docstring."""

    def __init__(self, item: BuilderItem, builder: "Builder", views: LinkedViews) -> None:
        super().__init__()
        self.item = item
        self._builder = builder
        self._views = views
        self._pressed_at: QPointF | None = None  # [px] on the screen
        self._is_drag = False  # the mouse has moved by DRAG_DISTANCE since
        self.setText(item)
        self.setIcon(builder_icon(item, self.devicePixelRatioF()))
        self.setIconSize(ICON_SIZE)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.setAutoRaise(True)
        self.setToolTip(  # rich text is broken into lines
            f"<b>{item}</b><p>{DESCRIPTIONS[item]}</p>"
            "<p>Drag it onto a view, or double-click it to add it in the middle.</p>"
        )
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(MINIMUM_ITEM_WIDTH)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setMouseTracking(True)  # to notice a release that got lost

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        event.accept()
        if event.button() != Qt.MouseButton.LeftButton:
            return  # during a drag, too, another button does nothing
        self._views.dragging.cancel()  # of an earlier drag whose release got lost
        self._builder.pressed.emit()
        self._pressed_at = event.globalPosition()
        self._is_drag = False
        self.setDown(True)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        event.accept()
        if self._pressed_at is None:
            return
        if not event.buttons() & Qt.MouseButton.LeftButton:  # the release got lost
            self._views.dragging.cancel()
            self.forget_press()
            return
        distance = math.dist(event.globalPosition().toTuple(), self._pressed_at.toTuple())  # [px]
        if not self._is_drag and distance >= DRAG_DISTANCE:
            self._is_drag = True
            QToolTip.hideText()  # it would lie between the cursor and the view
            self._views.begin_adding(self.item)
        if self._is_drag:
            self._follow_cursor(event)

    def _follow_cursor(self, event: QMouseEvent) -> None:
        exact = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        over_a_view = self._views.carry_to(event.globalPosition(), exact)
        shape = Qt.CursorShape.DragCopyCursor if over_a_view else Qt.CursorShape.ForbiddenCursor
        if self.cursor().shape() != shape:
            self.setCursor(shape)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        event.accept()
        if event.button() != Qt.MouseButton.LeftButton or self._pressed_at is None:
            return
        if self._is_drag:
            self._follow_cursor(event)
            self._views.dragging.drop()  # its end calls forget_press
        else:
            self.forget_press()
            self._builder.clicked.emit(self.item)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        event.accept()
        if event.button() == Qt.MouseButton.LeftButton:
            self._builder.double_clicked.emit(self.item)

    def forget_press(self) -> None:
        """Look as if the mouse had never been here."""
        self._pressed_at = None
        self.setDown(False)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802 (Qt override)
        if self._pressed_at is not None:  # Qt won't report the release
            self._views.dragging.cancel()
            self.forget_press()
        super().hideEvent(event)


class Builder(QScrollArea):
    """All items in their groups. Drags go to ``views`` directly, and what comes of them is reported
    by ``views.dragging``."""

    pressed = Signal()  # the left button on an item, before anything follows from it
    clicked = Signal(object)  # a BuilderItem that was not dragged
    double_clicked = Signal(object)  # a BuilderItem

    def __init__(self, views: LinkedViews) -> None:
        super().__init__()
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.buttons: dict[BuilderItem, _ItemButton] = {}

        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        layout.setSpacing(2)
        instruction = QLabel(INSTRUCTION)
        instruction.setWordWrap(True)
        layout.addWidget(instruction)
        for name, items in BUILDER_GROUPS.items():
            heading = QLabel(name)
            font = heading.font()
            font.setBold(True)
            font.setPointSizeF(HEADING_SCALE * font.pointSizeF())
            heading.setFont(font)
            heading.setContentsMargins(0, MARGIN, 0, 0)
            layout.addWidget(heading)
            layout.addLayout(self._grid(items, views))
        layout.addStretch(1)
        self.setWidget(content)
        views.dragging.ended.connect(self._forget_presses)

    def _grid(self, items: tuple[BuilderItem, ...], views: LinkedViews) -> QGridLayout:
        grid = QGridLayout()
        grid.setSpacing(2)
        row, column = 0, 0
        for item in items:
            if column == COLUMNS or (item in ROW_STARTS and column > 0):
                row, column = row + 1, 0
            button = self.buttons[item] = _ItemButton(item, self, views)
            grid.addWidget(button, row, column)
            column += 1
        for column in range(COLUMNS):
            grid.setColumnStretch(column, 1)
        return grid

    def _forget_presses(self) -> None:
        for button in self.buttons.values():
            button.forget_press()
