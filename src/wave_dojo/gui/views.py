"""The Field view and Intensity view: a pyqtgraph plot that shows rendered Frames (SPEC §6).

Coordinates in the plots are µm (the interface unit, SPEC §2). Requests to the solver are in m.

``FrameItem`` draws a Frame's RGBA image as a QImage over the Scene rectangle it was rendered
for. The image already has the view's size in device pixels and its final colours, so it is
drawn 1:1, without pyqtgraph's level and lookup-table processing. While a new Frame for a
changed zoom is on its way, the old one is stretched over its own rectangle.
"""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QGraphicsRectItem

from wave_dojo.app import ViewRequest
from wave_dojo.app.colormaps import Colormap
from wave_dojo.solver import Quantity

MICROMETRE = 1e-6  # [m]
BACKGROUND = "#262626"  # around the Scene, distinct from wildfire's black at u = 0
SCENE_OUTLINE = QColor(110, 110, 110)
MINIMUM_VIEW_CELLS = 8  # [cells] the deepest zoom shows this many cells across


class FrameItem(pg.GraphicsObject):
    """Draws one RGBA image ((height, width, 4) uint8, row 0 at the bottom) over a rectangle in
    view coordinates [µm]."""

    def __init__(self) -> None:
        super().__init__()
        self._buffer: np.ndarray | None = None
        self._image: QImage | None = None
        self._rectangle = QRectF()
        self.paint_count = 0  # [-] for measurements

    def set_frame(self, image: np.ndarray, rectangle: QRectF) -> None:
        height, width, _ = image.shape
        self._buffer = np.ascontiguousarray(image)  # the QImage borrows this memory
        # Transparent pixels are (0, 0, 0, 0) and all others opaque, so the colours are valid
        # premultiplied ones, which Qt draws without converting them first.
        self._image = QImage(
            self._buffer.data, width, height, 4 * width, QImage.Format.Format_RGBA8888_Premultiplied
        )
        if rectangle != self._rectangle:
            self.prepareGeometryChange()
            self._rectangle = QRectF(rectangle)
        self.update()

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt override)
        return self._rectangle

    def paint(self, painter: QPainter, *arguments) -> None:
        if self._image is None:
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        # QImage row 0 goes to the rectangle's smallest y, which the view box shows at the bottom
        painter.drawImage(self._rectangle, self._image)
        self.paint_count += 1


class WaveView(pg.PlotWidget):
    """One view: a plot with locked aspect ratio, axes in µm, and a FrameItem.

    Args:
        title: shown above the plot.
        quantity: what the view shows, u or I.
        colormap: its colormap.
        scene_size: (width, height) [m] of the visible Scene.
        cell_size: dx [m], which sets the deepest zoom.
    """

    def __init__(
        self,
        title: str,
        quantity: Quantity,
        colormap: Colormap,
        scene_size: tuple[float, float],
        cell_size: float,
    ) -> None:
        super().__init__(background=BACKGROUND)
        self.quantity = quantity
        self.colormap = colormap
        width, height = (size / MICROMETRE for size in scene_size)  # [µm]
        plot = self.getPlotItem()
        plot.setTitle(title)
        plot.setLabel("bottom", "x", units="µm")
        plot.setLabel("left", "y", units="µm")
        for axis in ("bottom", "left"):
            plot.getAxis(axis).enableAutoSIPrefix(False)
        plot.hideButtons()
        self.view_box: pg.ViewBox = plot.getViewBox()
        self.view_box.setMenuEnabled(False)
        self.view_box.setAspectLocked(True)
        # No pan limits: with the aspect ratio locked, they would keep a wide view from zooming
        # out far enough to show the Scene's full height.
        minimum_range = MINIMUM_VIEW_CELLS * cell_size / MICROMETRE  # [µm]
        self.view_box.setLimits(minXRange=minimum_range, minYRange=minimum_range)
        self.frame_item = FrameItem()
        self.view_box.addItem(self.frame_item)
        outline = QGraphicsRectItem(QRectF(0.0, 0.0, width, height))
        pen = QPen(SCENE_OUTLINE)
        pen.setCosmetic(True)  # one screen pixel wide at any zoom
        outline.setPen(pen)
        self.view_box.addItem(outline)
        self._scene_rectangle = QRectF(0.0, 0.0, width, height)  # [µm]
        self.fit_scene()

    def fit_scene(self) -> None:
        """Zoom so that the whole visible Scene fits the view."""
        self.view_box.setRange(rect=self._scene_rectangle, padding=0.02)

    def scale(self) -> float:
        """Zoom [µm per logical pixel], the same along x and y (aspect ratio locked)."""
        (x_min, x_max), _ = self.view_box.viewRange()  # [µm]
        return (x_max - x_min) / max(self.view_box.width(), 1.0)

    def centre(self) -> tuple[float, float]:
        """Centre of the view [µm]."""
        (x_min, x_max), (y_min, y_max) = self.view_box.viewRange()  # [µm]
        return ((x_min + x_max) / 2, (y_min + y_max) / 2)

    def show_area(self, centre: tuple[float, float], scale: float) -> None:
        """Centre the view on a point [µm] at a zoom [µm per logical pixel]."""
        half_width = scale * self.view_box.width() / 2  # [µm]
        half_height = scale * self.view_box.height() / 2  # [µm]
        self.view_box.setRange(
            xRange=(centre[0] - half_width, centre[0] + half_width),
            yRange=(centre[1] - half_height, centre[1] + half_height),
            padding=0.0,
        )

    def view_request(self, value_range: tuple[float, float]) -> ViewRequest | None:
        """What to render for the view as it is on screen now, in device pixels. None while it
        has no area (hidden or collapsed)."""
        if not self.isVisible():
            return None
        size = self.view_box.size()  # [px] logical
        ratio = self.devicePixelRatioF()  # [-] device pixels per logical pixel
        width = round(size.width() * ratio)  # [px]
        height = round(size.height() * ratio)  # [px]
        if width < 1 or height < 1:
            return None
        (x_min, x_max), (y_min, y_max) = self.view_box.viewRange()  # [µm]
        return ViewRequest(
            quantity=self.quantity,
            view=(x_min * MICROMETRE, y_min * MICROMETRE, x_max * MICROMETRE, y_max * MICROMETRE),
            output_size=(width, height),
            colormap=self.colormap,
            value_range=value_range,
        )

    def show_frame(self, image: np.ndarray, request: ViewRequest) -> None:
        x_min, y_min, x_max, y_max = (value / MICROMETRE for value in request.view)  # [µm]
        self.frame_item.set_frame(image, QRectF(x_min, y_min, x_max - x_min, y_max - y_min))
