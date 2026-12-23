"""CellsItem: the grid cells over the waves of one view (SPEC §6, *Grid cells*).

``WaveView`` makes one when the switch in the View menu is on, and removes it when it is off. So
there is nothing to paint, and nothing to ask, while the cells aren't shown.

The cells come with the Frame that they lie over (``app/grid_cells.py``) and share its fate: they
are gone while it is greyed out, because then they are no more the present Scene's than its waves.
After a zoom, they stay in their place in the Scene until the next Frame, like its image, but aren't
painted once they are too small.
"""

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QLineF, QRectF
from PySide6.QtGui import QColor, QImage, QPainter, QPen

from wave_dojo.app import MINIMUM_CELL_WIDTH, GridCells, shaded_image
from wave_dojo.app.number_text import MICROMETRE

GRID_LINE = QColor(128, 128, 128, 120)  # between the cells, seen on black and on white
_ROUNDING_TOLERANCE = 1e-6  # [-] relative


class CellsItem(pg.GraphicsObject):
    """Draws ``GridCells`` in view coordinates [µm].

    Args:
        frame_item: the ``FrameItem`` with the waves. The cells lie directly over its image, and
            below everything else.
    """

    def __init__(self, frame_item: pg.GraphicsObject) -> None:
        super().__init__(frame_item)
        self._frame_item = frame_item
        self.cells: GridCells | None = None
        self._rectangle = QRectF()  # [µm]
        self._buffer: np.ndarray | None = None
        self._image: QImage | None = None
        self._lines: list[QLineF] = []  # [µm]

    def show_cells(self, cells: GridCells | None) -> None:
        """Take over the cells of a new Frame."""
        if cells is self.cells or (cells is not None and cells.is_same_as(self.cells)):
            return
        self.prepareGeometryChange()
        self.cells = cells
        self._rectangle, self._image, self._lines = QRectF(), None, []
        if cells is not None:
            self._buffer = np.ascontiguousarray(shaded_image(cells))  # the QImage borrows it
            height, width, _ = self._buffer.shape  # [px]
            self._image = QImage(
                self._buffer.data,
                width,
                height,
                4 * width,
                QImage.Format.Format_RGBA8888_Premultiplied,
            )
            columns, rows = cells.shape
            left, bottom, size = (
                value / MICROMETRE for value in (cells.left, cells.bottom, cells.cell_size)
            )  # [µm]
            right, top = left + columns * size, bottom + rows * size  # [µm]
            self._rectangle = QRectF(left, bottom, right - left, top - bottom)
            self._lines = [
                QLineF(left + column * size, bottom, left + column * size, top)
                for column in range(columns + 1)
            ] + [
                QLineF(left, bottom + row * size, right, bottom + row * size)
                for row in range(rows + 1)
            ]
        self.update()

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt override)
        return self._rectangle

    def paint(self, painter: QPainter, *arguments) -> None:
        if self._image is None or self._frame_item.is_outdated:
            return
        on_screen = painter.transform().mapRect(self._rectangle)  # [px] logical
        cell_width = on_screen.width() / self.cells.shape[0]  # [px]
        if cell_width < MINIMUM_CELL_WIDTH * (1.0 - _ROUNDING_TOLERANCE):
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        # image row 0 goes to the rectangle's smallest y, which the view box shows at the bottom
        painter.drawImage(self._rectangle, self._image)
        pen = QPen(GRID_LINE)
        pen.setCosmetic(True)  # one screen pixel wide at any zoom
        painter.setPen(pen)
        painter.drawLines(self._lines)
