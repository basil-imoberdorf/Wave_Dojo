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
"""

import math

import pyqtgraph as pg
from pyqtgraph.GraphicsScene.mouseEvents import MouseClickEvent
from PySide6.QtCore import QRect, QRectF, Qt, Signal
from PySide6.QtGui import QPainter

from wave_dojo.gui.overlays import OverlayImage, SceneOverlays, Viewport

MICROMETRE = 1e-6  # [m]
BACKGROUND = "#262626"  # around the Scene, distinct from wildfire's black at u = 0
DRAG_DISTANCE = 5  # [px] the mouse moves this far before a click becomes a drag


class ScenePlot(pg.PlotWidget):
    """See the module docstring. Its axes are in µm.

    Args:
        overlays: what to draw over the Frame.
    """

    clicked = Signal(float, float)  # where, x and y [m] in the Scene

    def __init__(self, overlays: SceneOverlays) -> None:
        super().__init__(background=BACKGROUND)
        self.viewport().setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.view_box: pg.ViewBox = self.getPlotItem().getViewBox()
        self.overlay_image = OverlayImage(overlays)
        self.frame_item = None  # the FrameItem, once there is one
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
        on_screen = self.view_box.childGroup.mapRectToScene(covered) & self._plot_area()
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

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:  # noqa: N802 (Qt override)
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
        self.overlay_image.paint(painter, viewport, shown.left(), shown.top(), rect)

    # ============================================
    # The mouse
    # ============================================

    def _on_clicked(self, event: MouseClickEvent) -> None:
        position = event.scenePos()  # [px] where the button was pressed
        if event.button() == Qt.MouseButton.LeftButton and self._plot_area().contains(position):
            point = self.view_box.mapSceneToView(position)  # [µm]
            self.clicked.emit(point.x() * MICROMETRE, point.y() * MICROMETRE)
