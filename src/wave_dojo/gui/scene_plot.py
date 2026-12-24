"""ScenePlot: the pyqtgraph plot of one view, with the Scene overlays over the Frame (SPEC §6).

**What a Frame costs (WP2.6).** Every Frame repaints the whole plot, on the GUI thread, 60 times per
second. Two things that nobody can see took a third of that time, and are left out here:

- Qt painted everything below the plot first, back to the window. The plot now says that it fills
  its area by itself (``WA_OpaquePaintEvent``).
- pyqtgraph filled the background below the image. ``drawBackground`` leaves out what the image
  covers (``FrameItem.covered_rectangle``).

The overlays come last (``drawForeground``), as a ready picture (``OverlayImage``). They are always
at the present zoom, also while the Frame below is still an older one, stretched.

**Clicks.** ``clicked`` reports a press and release of the left button without a drag in between.
The mouse has to move ``DRAG_DISTANCE`` before a press becomes a drag, however long it takes. By
pyqtgraph's own rule, any movement half a second after the press counts as one.

**Dragging a node (WP2.7).** Whether a drag acts on the selected node or pans is decided where it
begins. A press of the left button on the node or one of its handles never reaches pyqtgraph: from
then on, until the button is released, every mouse event belongs to this class (``_Press``), which
passes it on to ``NodeDragging``. Everything else goes to pyqtgraph as before, whose ``ViewBox``
pans. So the two can't get into each other's way, also with several buttons down.

**The Edges of the Scene** are dragged in the same way. A click on one is a click like any other.

**A new node from the Builder** is dragged by the mouse events of its item (``gui/builder.py``), as
that is where the button was pressed. ``point_below`` tells it where in the Scene the cursor is.

**The hint** (``show_hint``) says what to do in a Scene without a Source. It is only painted, so the
mouse goes through it.

**The note** (``note``) is a short text in the lower left corner, asked for at every paint, because
it depends on the zoom.

**Tooltips.** Over an overlap icon, the tooltip names the two elements.

**The keyboard during a drag.** The view takes it with the press, or when a Builder item sets off,
so the keys work the same for both. While a node is dragged, only Esc, Shift and Alt do something.
The view claims all other keys too (Qt asks it before any shortcut, with a ``ShortcutOverride``
event), so Undo or Delete can't pull the node away from under the drag.
Losing the keyboard cancels it.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import pyqtgraph as pg
from pyqtgraph.GraphicsScene.mouseEvents import MouseClickEvent
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFocusEvent,
    QFont,
    QFontMetrics,
    QHideEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
)
from PySide6.QtWidgets import QApplication, QToolTip

from wave_dojo.app import Grip, MovedEdges, ShapeHandle
from wave_dojo.app.number_text import MICROMETRE
from wave_dojo.gui.node_dragging import NodeDragging
from wave_dojo.gui.overlays import OverlayImage, SceneOverlays, Viewport

BACKGROUND = "#262626"  # around the Scene, distinct from the black of u = 0
DRAG_DISTANCE = 5  # [px] the mouse moves this far before a click becomes a drag
HINT_TEXT = QColor(235, 235, 235)
HINT_FILL = QColor(20, 20, 20, 190)
HINT_WIDTH = 560  # [px] at most, longer lines are broken
HINT_MARGIN = 14  # [px] between the text and the border of its box
HINT_HEIGHT = 0.12  # [-] of the plot: how far its box is from the top, off the centre line
HINT_TITLE_SCALE = 1.4  # [-] size of the first line's letters
NOTE_MARGIN = 6  # [px] around the note, inside its box and outside

_LEFT = Qt.MouseButton.LeftButton
_SHIFT, _ALT = Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.AltModifier
_MODIFIER_KEYS = {Qt.Key.Key_Shift: _SHIFT, Qt.Key.Key_Alt: _ALT}
_ARROWS = {  # [tidy steps] along x and y
    Qt.Key.Key_Left: (-1, 0),
    Qt.Key.Key_Right: (1, 0),
    Qt.Key.Key_Up: (0, 1),
    Qt.Key.Key_Down: (0, -1),
}
_CURSORS = {
    Grip.MOVE: Qt.CursorShape.SizeAllCursor,
    Grip.ROTATE: Qt.CursorShape.PointingHandCursor,
}
_CURSORS_ALONG = (  # a line at 0°, 45°, 90° and 135°, counter-clockwise from the right
    Qt.CursorShape.SizeHorCursor,
    Qt.CursorShape.SizeBDiagCursor,
    Qt.CursorShape.SizeVerCursor,
    Qt.CursorShape.SizeFDiagCursor,
)


def _cursor_for(grip: Grip | ShapeHandle | MovedEdges | None) -> Qt.CursorShape:
    """The mouse cursor that says what a drag would do: for a size, the direction nearest to the
    one that changes it."""
    if isinstance(grip, MovedEdges):
        return _CURSORS_ALONG[round(math.degrees(math.atan2(grip.y, grip.x)) / 45.0) % 4]
    if not isinstance(grip, ShapeHandle):
        return _CURSORS.get(grip, Qt.CursorShape.ArrowCursor)
    if grip.direction is None:
        return Qt.CursorShape.CrossCursor
    angle = math.degrees(math.atan2(grip.direction[1], grip.direction[0]))  # [°]
    return _CURSORS_ALONG[round(angle / 45.0) % 4]


@dataclass
class _Press:
    """The left button is down on the selected node, or on an Edge of the Scene."""

    grip: Grip | ShapeHandle | MovedEdges
    position: QPointF  # [px] where it was pressed
    cursor: QPointF  # [px] where the mouse is now
    is_drag: bool = False  # it has moved by DRAG_DISTANCE, whatever became of the drag since


class ScenePlot(pg.PlotWidget):
    """See the module docstring. Its axes are in µm.

    Args:
        overlays: what to draw over the Frame.
        dragging: the drag of the selected node, shared with the other view.
    """

    clicked = Signal(float, float)  # where, x and y [m] in the Scene
    left_pressed = Signal()  # before it is decided what the press does
    arrow_pressed = Signal(int, int)  # an arrow key, as tidy steps along x and y

    def __init__(self, overlays: SceneOverlays, dragging: NodeDragging) -> None:
        super().__init__(background=BACKGROUND)
        # pyqtgraph lets Qt keep the ground once it is painted. But ``drawBackground`` leaves out
        # what the waves cover. That changes with zoom and Scene, and an old hole would stay
        self.setCacheMode(self.CacheModeFlag.CacheNone)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.view_box: pg.ViewBox = self.getPlotItem().getViewBox()
        self._overlays = overlays
        self.overlay_image = OverlayImage(overlays)
        self._dragging = dragging
        self._press: _Press | None = None
        self._moving_areas: list[QRect] = []  # [px] where the dragged outline was drawn last
        self.frame_item = None  # the FrameItem, once there is one
        self.hint: tuple[str, str] | None = None  # a title and a text
        self.note: Callable[[], str] | None = None  # gives the note, or "" for none
        scene = self.scene()
        scene.setMoveDistance(DRAG_DISTANCE)
        scene.minDragTime = math.inf  # [s]
        scene.sigMouseClicked.connect(self._on_clicked)

    def pixel_size(self) -> float:
        """The zoom [m per logical pixel]."""
        (x_min, x_max), _ = self.view_box.viewRange()  # [µm]
        return (x_max - x_min) * MICROMETRE / max(self.view_box.width(), 1.0)

    def _plot_area(self) -> QRectF:
        """Where the Scene is drawn, without the axes [px]."""
        return self.view_box.sceneBoundingRect()

    # ============================================
    # Painting. The painter's coordinates are logical pixels of the widget.
    # ============================================

    def _covered_by_the_frame(self) -> QRect:
        """The whole pixels [px] that the Frame's image will fill completely."""
        covered = QRectF() if self.frame_item is None else self.frame_item.covered_rectangle()
        if covered.isEmpty():
            return QRect()
        on_screen = self.frame_item.mapRectToScene(covered) & self._plot_area()
        left, top = math.ceil(on_screen.left()) + 1, math.ceil(on_screen.top()) + 1
        right, bottom = math.floor(on_screen.right()) - 1, math.floor(on_screen.bottom()) - 1
        return QRect(left, top, max(right - left, 0), max(bottom - top, 0))

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802 (Qt override)
        brush = self.backgroundBrush()
        exposed = rect.toAlignedRect()
        covered = self._covered_by_the_frame() & exposed
        if covered.isEmpty():
            painter.fillRect(exposed, brush)
            return
        left, width = exposed.left(), exposed.width()  # [px]
        below = covered.top() + covered.height()  # [px]
        beside = covered.left() + covered.width()  # [px]
        for strip in (
            QRect(left, exposed.top(), width, covered.top() - exposed.top()),
            QRect(left, below, width, exposed.top() + exposed.height() - below),
            QRect(left, covered.top(), covered.left() - left, covered.height()),
            QRect(beside, covered.top(), left + width - beside, covered.height()),
        ):
            if not strip.isEmpty():
                painter.fillRect(strip, brush)

    def _viewport(self) -> tuple[Viewport, QRect]:
        """What the plot shows now, and the whole pixels of the widget it shows it on."""
        area = self._plot_area()
        shown = area.toAlignedRect()
        (x_min, _), (_, y_max) = self.view_box.viewRange()  # [µm]
        pixel_size = self.pixel_size()  # [m]
        viewport = Viewport(
            left=x_min * MICROMETRE - (area.left() - shown.left()) * pixel_size,
            top=y_max * MICROMETRE + (area.top() - shown.top()) * pixel_size,
            pixel_size=pixel_size,
            size=(shown.width(), shown.height()),
            pixel_ratio=self.devicePixelRatioF(),
        )
        return viewport, shown

    def shown_part(self) -> Viewport:
        """What the plot shows now."""
        return self._viewport()[0]

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802 (Qt override)
        viewport, shown = self._viewport()
        self.overlay_image.paint(painter, viewport, shown.left(), shown.top(), rect)
        self._draw_hint(painter, shown)
        self._draw_note(painter, shown)
        outline = self._dragging.outline
        self._moving_areas = outline.areas(viewport)
        if self._moving_areas:
            painter.save()
            painter.setClipRect(shown, Qt.ClipOperation.IntersectClip)
            painter.translate(shown.topLeft())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            outline.paint(painter, viewport)
            painter.restore()

    def show_hint(self, hint: tuple[str, str] | None) -> None:
        """Show a title and a text over the Scene, or nothing."""
        if hint != self.hint:
            self.hint = hint
            self.viewport().update()

    def _draw_hint(self, painter: QPainter, shown: QRect) -> None:
        width = min(HINT_WIDTH, shown.width() - 4 * HINT_MARGIN)  # [px]
        if self.hint is None or width <= 0:
            return
        title_font = QFont(self.font())
        title_font.setPointSizeF(HINT_TITLE_SCALE * title_font.pointSizeF())
        title_font.setBold(True)
        flags = Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap
        fonts = (title_font, self.font())
        parts = [
            QFontMetrics(font).boundingRect(QRect(0, 0, width, 10_000), flags, text)
            for font, text in zip(fonts, self.hint, strict=True)
        ]
        text_width = max(part.width() for part in parts)  # [px]
        height = sum(part.height() for part in parts) + HINT_MARGIN // 2  # [px]
        left = shown.left() + (shown.width() - text_width) // 2  # [px]
        top = shown.top() + round(HINT_HEIGHT * shown.height()) + HINT_MARGIN  # [px]
        box = QRect(left, top, text_width, height)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(HINT_FILL)
        margins = (-HINT_MARGIN, -HINT_MARGIN, HINT_MARGIN, HINT_MARGIN)
        painter.drawRoundedRect(box.adjusted(*margins), HINT_MARGIN / 2, HINT_MARGIN / 2)
        painter.setPen(HINT_TEXT)
        for font, part, text in zip(fonts, parts, self.hint, strict=True):
            painter.setFont(font)
            painter.drawText(QRect(left, top, text_width, part.height()), flags, text)
            top += part.height() + HINT_MARGIN // 2
        painter.restore()

    def _draw_note(self, painter: QPainter, shown: QRect) -> None:
        text = "" if self.note is None else self.note()
        if not text:
            return
        size = QFontMetrics(self.font()).size(Qt.TextFlag.TextSingleLine, text)
        box = QRect(0, 0, size.width() + 2 * NOTE_MARGIN, size.height() + NOTE_MARGIN)
        box.moveBottomLeft(shown.bottomLeft() + QPoint(NOTE_MARGIN, -NOTE_MARGIN))
        painter.save()
        painter.setFont(self.font())
        painter.fillRect(box, HINT_FILL)
        painter.setPen(HINT_TEXT)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def repaint_moving_outline(self) -> None:
        """Paint the dragged outline where it is now, and what it covers on the screen."""
        viewport, shown = self._viewport()
        for area in (*self._moving_areas, *self._dragging.outline.areas(viewport)):
            self.viewport().update(area.translated(shown.topLeft()))

    # ============================================
    # The mouse
    # ============================================

    def _scene_point(self, position: QPointF) -> tuple[float, float]:
        """The point of the Scene [m] at a pixel of the widget."""
        point = self.view_box.mapSceneToView(position)  # [µm]
        return point.x() * MICROMETRE, point.y() * MICROMETRE

    def point_below(self, global_position: QPointF) -> tuple[float, float] | None:
        """The point of the Scene [m] at a position on the screen [px]. None: the plot isn't there,
        or something covers it, for example another window."""
        position = self.viewport().mapFromGlobal(global_position)
        if (
            not self._plot_area().contains(position)
            or QApplication.widgetAt(global_position.toPoint()) is not self.viewport()
        ):
            return None
        return self._scene_point(position)

    def _on_clicked(self, event: MouseClickEvent) -> None:
        position = event.scenePos()  # [px] where the button was pressed
        if event.button() == _LEFT and self._plot_area().contains(position):
            self.clicked.emit(*self._scene_point(position))

    def _grip_at(self, position: QPointF) -> Grip | ShapeHandle | MovedEdges | None:
        """What a drag from a pixel does with the selected node or the Scene. None: it pans."""
        if not self._plot_area().contains(position):
            return None
        return self._dragging.grip_at(*self._scene_point(position), self.shown_part())

    def _takes_press(self, event: QMouseEvent) -> bool:
        """Whether a press belongs to the selected node, to an Edge, or to a drag that has begun
        already."""
        if self._press is not None and event.button() != _LEFT:
            return True  # another button during the drag does nothing
        self._press = None  # a second left press: the release of the first got lost
        self._dragging.cancel()
        if event.button() != _LEFT:
            return False
        self.left_pressed.emit()
        if event.buttons() != _LEFT:
            return False  # the other button is panning
        grip = self._grip_at(event.position())
        if grip is None:
            return False
        self._press = _Press(grip, event.position(), event.position())
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        return True

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        if self._takes_press(event):
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        """The second press of two quick ones, for example of a click to select and a drag."""
        if self._takes_press(event):
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        press = self._press
        if press is None:
            if not event.buttons():
                self._dragging.cancel()  # of a new node, whose release got lost
                self._show_cursor(event.position())
            super().mouseMoveEvent(event)
            return
        event.accept()
        if not event.buttons() & _LEFT:
            self._press = None  # the release got lost
            self._dragging.cancel()
            return
        press.cursor = event.position()
        distance = math.dist(press.cursor.toTuple(), press.position.toTuple())  # [px]
        if not press.is_drag and distance >= DRAG_DISTANCE:
            press.is_drag = True
            self._dragging.begin(press.grip, *self._scene_point(press.position))
        self._follow_cursor(event.modifiers())

    def _follow_cursor(self, modifiers: Qt.KeyboardModifier) -> None:
        """Let the drag follow the cursor. Does nothing if there is none."""
        if self._press is not None and self._dragging.active:
            x, y = self._scene_point(self._press.cursor)  # [m]
            straight, exact = bool(modifiers & _SHIFT), bool(modifiers & _ALT)
            self._dragging.move_to(x, y, self.shown_part(), straight, exact)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        press = self._press
        if press is None:
            super().mouseReleaseEvent(event)
            return
        event.accept()
        if event.button() != _LEFT:
            return
        press.cursor = event.position()
        self._follow_cursor(event.modifiers())
        self._press = None
        if press.is_drag:
            self._dragging.drop()
        elif press.grip is Grip.MOVE or isinstance(press.grip, MovedEdges):
            # a click, which does nothing on a handle
            self.clicked.emit(*self._scene_point(press.position))
        self._show_cursor(event.position())

    def _show_cursor(self, position: QPointF) -> None:
        """Let the cursor say what a drag from here would do."""
        shape = _cursor_for(self._grip_at(position))
        if self.viewport().cursor().shape() != shape:
            self.viewport().setCursor(shape)

    def viewportEvent(self, event: QEvent) -> bool:  # noqa: N802 (Qt override)
        """Qt asks for a tooltip when the mouse has rested somewhere for a moment."""
        if event.type() == QEvent.Type.ToolTip and self._press is None:
            text = self.tooltip_at(QPointF(event.pos()))
            if text:
                QToolTip.showText(event.globalPos(), text, self.viewport())
                event.accept()
                return True
            QToolTip.hideText()
        return super().viewportEvent(event)

    def tooltip_at(self, position: QPointF) -> str:
        """What the icons, signs and focal marks at a pixel of the widget mean."""
        if not self._plot_area().contains(position):
            return ""
        sentences = self._overlays.texts_at(*self._scene_point(position), self.pixel_size())
        return "\n".join(sentences)

    # ============================================
    # The keyboard
    # ============================================

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride:
            # Alt that is still down after a drag would open the menu bar when it is let go
            held_alt = event.key() == Qt.Key.Key_Alt and event.isAutoRepeat()
            if self._dragging.active or held_alt:
                event.accept()
                return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt override)
        if self._dragging.active:
            event.accept()
            if event.key() == Qt.Key.Key_Escape:
                self._dragging.cancel()
            elif event.key() in _MODIFIER_KEYS:
                self._change_modifiers(event.modifiers() | _MODIFIER_KEYS[event.key()])
            return
        plain = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if event.key() in _ARROWS and not plain:
            event.accept()
            self.arrow_pressed.emit(*_ARROWS[event.key()])
            return
        super().keyPressEvent(event)

    def _change_modifiers(self, modifiers: Qt.KeyboardModifier) -> None:
        self._dragging.change_modifiers(bool(modifiers & _SHIFT), bool(modifiers & _ALT))

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt override)
        if self._dragging.active and event.key() in _MODIFIER_KEYS:
            event.accept()
            self._change_modifiers(event.modifiers() & ~_MODIFIER_KEYS[event.key()])
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802 (Qt override)
        self._dragging.cancel()
        super().focusOutEvent(event)

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802 (Qt override)
        self._dragging.cancel()
        super().hideEvent(event)
