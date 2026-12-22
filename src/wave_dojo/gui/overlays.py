"""Drawing the Scene overlays (SPEC §6): the outlines of ``app/overlays.py`` as sharp lines over the
waves.

**Colours and lines.** Every line has a dark halo, so that it stands out on any colormap: a white
line would vanish on Red-White-Blue. All halos are drawn first, so that none covers another line.
The selected node comes last, with thicker lines.

**Caching.** Every Frame repaints the whole view, and drawing smooth lines takes several times as
long as copying an image. So there are two caches, and a Frame only copies:

- ``SceneOverlays`` belongs to both views and keeps the outlines until the Scene or the zoom
  changes,
- ``OverlayImage`` belongs to one view and keeps a transparent picture of them, until those change,
  or the part of the Scene that the view shows, its size or the selection. Most of the picture is
  empty, so only the tiles with something in them are copied.
"""

import math
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF

from wave_dojo.app import (
    NodePath,
    Outline,
    OverlayStyle,
    edge_outlines,
    pieces_within,
    scene_outlines,
)
from wave_dojo.model import Scene

LINE_COLOURS = {
    OverlayStyle.TRANSPARENT: QColor(205, 205, 205),
    OverlayStyle.REFLECTIVE: QColor(255, 255, 255),
    OverlayStyle.ABSORBING: QColor(190, 125, 255),
    OverlayStyle.PERIODIC: QColor(255, 220, 0),
    OverlayStyle.SOURCE: QColor(0, 230, 255),
    OverlayStyle.PROBE: QColor(255, 150, 0),
    OverlayStyle.OPTICAL_AXIS: QColor(190, 190, 190),
}
HALO_COLOUR = QColor(0, 0, 0, 200)
LINE_WIDTH = 1.5  # [px] logical, like all sizes here
SINGLE_LINE_WIDTH = 2.5  # [px] of Sources and Probes, a single line that has to stand out
SELECTED_EXTRA_WIDTH = 2.0  # [px] added for the selected node
HALO_WIDTH = 1.5  # [px] on each side of a line
ZOOM_TOLERANCE = 1e-6  # [-] relative: zooms this close share their outlines
DASHES = (7.0, 5.0)  # [px] line and gap of an Optical Axis
CLIP_MARGIN = 12.0  # [px] lines go on this far beyond the picture, so that no end shows
TILE_SIZE = 64  # [px] device pixels


class SceneOverlays:
    """What to draw over the waves, for both views: the outlines of a Scene, and which node is
    selected. ``revision`` changes with everything that changes the picture."""

    def __init__(self, scene: Scene) -> None:
        self._scene = scene
        self._outlines: tuple[float, tuple[Outline, ...]] | None = None  # (pixel size [m], they)
        self.selection: NodePath | None = None
        self.visible = True
        self.revision = 0  # [-]
        self.build_count = 0  # [-] for tests: how often the outlines were made

    def show_scene(self, scene: Scene) -> None:
        if scene is not self._scene:  # a change of the Display settings keeps the Scene
            self._scene = scene
            self._outlines = None
            self.revision += 1

    def show_selection(self, selection: NodePath | None) -> None:
        if selection != self.selection:
            self.selection = selection
            self.revision += 1

    def set_visible(self, visible: bool) -> None:
        if visible != self.visible:
            self.visible = visible
            self.revision += 1

    def outlines(self, pixel_size: float) -> tuple[Outline, ...]:
        """All outlines at a zoom [m per logical pixel], from below to above."""
        # The zoom follows from each view's range, so it is a rounding error off between the two
        # views and while panning.
        if self._outlines is None or not math.isclose(
            self._outlines[0], pixel_size, rel_tol=ZOOM_TOLERANCE
        ):
            outlines = (*edge_outlines(self._scene), *scene_outlines(self._scene, pixel_size))
            self._outlines = (pixel_size, outlines)
            self.build_count += 1
        return self._outlines[1]


@dataclass(frozen=True)
class Viewport:
    """The part of the Scene in a picture, and the picture's size."""

    left: float  # [m]
    top: float  # [m]
    pixel_size: float  # [m per logical pixel]
    size: tuple[int, int]  # [px] logical (width, height)
    pixel_ratio: float  # [-] device pixels per logical pixel

    def rectangle(self, margin: float) -> tuple[float, float, float, float]:
        """(x_min, y_min, x_max, y_max) [m], widened by a margin [px]."""
        width, height = self.size
        extra = margin * self.pixel_size  # [m]
        return (
            self.left - extra,
            self.top - height * self.pixel_size - extra,
            self.left + width * self.pixel_size + extra,
            self.top + extra,
        )

    def to_pixels(self, points: np.ndarray) -> QPolygonF:
        """Points [m] in logical pixels from the top left corner."""
        x = (points[:, 0] - self.left) / self.pixel_size
        y = (self.top - points[:, 1]) / self.pixel_size
        return QPolygonF([QPointF(*point) for point in zip(x.tolist(), y.tolist(), strict=True)])


class OverlayImage:
    """The picture of the overlays in one view."""

    def __init__(self, overlays: SceneOverlays) -> None:
        self._overlays = overlays
        self._key: tuple[int, Viewport] | None = None
        self._image = QImage()
        self._tiles: list[QRect] = []  # [px] device pixels: the parts that aren't empty
        self.draw_count = 0  # [-] for tests: how often the lines were drawn

    def paint(
        self, painter: QPainter, viewport: Viewport, left: int, top: int, exposed: QRectF
    ) -> None:
        """Copy the picture, after drawing it if it has changed.

        Args:
            painter: its coordinates are logical pixels.
            viewport: what the picture shows.
            left, top: where the picture's top left corner goes [px].
            exposed: the area [px] that has to be painted.
        """
        if not self._overlays.visible or min(viewport.size) < 1:
            return
        key = (self._overlays.revision, viewport)
        if key != self._key:
            self._draw(viewport)
            self._key = key
        ratio = viewport.pixel_ratio
        for tile in self._tiles:
            target = QRectF(
                left + tile.x() / ratio,
                top + tile.y() / ratio,
                tile.width() / ratio,
                tile.height() / ratio,
            )
            if target.intersects(exposed):
                painter.drawImage(target, self._image, QRectF(tile))

    def _draw(self, viewport: Viewport) -> None:
        ratio = viewport.pixel_ratio
        width, height = viewport.size
        size = QSize(round(width * ratio), round(height * ratio))  # [px] device pixels
        image = self._image
        if image.size() != size:  # new memory takes longer to fill than to draw in
            self._image = image = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(ratio)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        draw_outlines(
            painter,
            self._overlays.outlines(viewport.pixel_size),
            viewport,
            self._overlays.selection,
        )
        painter.end()
        image.setDevicePixelRatio(1.0)  # from here on, only copied
        self._tiles = _tiles_in_use(image)
        self.draw_count += 1


@dataclass(frozen=True)
class _Paths:
    """An Outline as a painter needs it."""

    style: OverlayStyle
    lines: QPainterPath
    filled: QPainterPath
    dash_start: float  # [px] of the visible part, along the line


def _paths(outline: Outline, viewport: Viewport) -> _Paths:
    lines, filled = QPainterPath(), QPainterPath()
    dash_start = 0.0  # [px]
    for line in outline.lines:
        if line.filled:  # as small as a dot, so there is nothing to cut off
            filled.addPolygon(viewport.to_pixels(line.points))
            filled.closeSubpath()
            continue
        for piece in pieces_within(line, viewport.rectangle(CLIP_MARGIN)):
            lines.addPolygon(viewport.to_pixels(piece.points))
            if piece.closed:
                lines.closeSubpath()
            dash_start = piece.start / viewport.pixel_size
    return _Paths(outline.style, lines, filled, dash_start)


def _pen(colour: QColor, width: float) -> QPen:
    line, cap, join = Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin
    return QPen(colour, width, line, cap, join)


def draw_outlines(
    painter: QPainter,
    outlines: tuple[Outline, ...],
    viewport: Viewport,
    selection: NodePath | None = None,
) -> None:
    """Draw outlines with their halos, those of the selected node on top and thicker.

    The painter's coordinates are logical pixels from the viewport's top left corner."""
    for selected in (False, True):
        group = [
            _paths(outline, viewport)
            for outline in outlines
            if (outline.path == selection) is selected
        ]
        widths = [_line_width(paths.style, selected) for paths in group]  # [px]
        for paths, width in zip(group, widths, strict=True):
            painter.strokePath(_joined(paths), _pen(HALO_COLOUR, width + 2 * HALO_WIDTH))
        for paths, width in zip(group, widths, strict=True):
            pen = _pen(LINE_COLOURS[paths.style], width)
            painter.fillPath(paths.filled, pen.color())
            painter.strokePath(paths.filled, pen)
            if paths.style is OverlayStyle.OPTICAL_AXIS:  # a pen counts dashes in its widths
                pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                pen.setDashPattern([length / width for length in DASHES])
                pen.setDashOffset(paths.dash_start % sum(DASHES) / width)
            painter.strokePath(paths.lines, pen)


def _line_width(style: OverlayStyle, selected: bool) -> float:
    """The width [px] of a line, without its halo."""
    single = style in (OverlayStyle.SOURCE, OverlayStyle.PROBE)
    return (SINGLE_LINE_WIDTH if single else LINE_WIDTH) + SELECTED_EXTRA_WIDTH * selected


def _joined(paths: _Paths) -> QPainterPath:
    """Everything in one path: a halo stroked at once is equally dark where its parts meet."""
    joined = QPainterPath(paths.lines)
    joined.addPath(paths.filled)
    return joined


def _tiles_in_use(image: QImage) -> list[QRect]:
    """Rectangles [px] that together hold every pixel of an ARGB image that isn't empty: the
    tiles with something in them, those side by side joined into one."""
    width, height = image.width(), image.height()  # [px]
    pixels = np.frombuffer(image.constBits(), dtype=np.uint32)
    pixels = pixels.reshape(height, image.bytesPerLine() // 4)[:, :width]
    tiles = []
    for top in range(0, height, TILE_SIZE):
        used_columns = pixels[top : top + TILE_SIZE].any(axis=0)
        starts = np.arange(0, width, TILE_SIZE)
        used = np.logical_or.reduceat(used_columns, starts)
        changes = np.flatnonzero(np.diff(np.concatenate([[False], used, [False]])))
        for first, end in changes.reshape(-1, 2):
            left, right = int(first) * TILE_SIZE, min(int(end) * TILE_SIZE, width)
            tiles.append(QRect(left, top, right - left, min(TILE_SIZE, height - top)))
    return tiles
