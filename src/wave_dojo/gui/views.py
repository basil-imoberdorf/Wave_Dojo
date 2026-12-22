"""The Field view and Intensity view: a pyqtgraph plot that shows rendered Frames (SPEC §6).

Coordinates in the plots are µm (the interface unit, SPEC §2). Requests to the solver are in m.

``FrameItem`` draws a Frame's RGBA image as a QImage over the Scene rectangle it was rendered
for. The image already has the view's size in device pixels and its final colours, so it is
drawn 1:1, without pyqtgraph's level and lookup-table processing. While a new Frame for a
changed zoom is on its way, the old one is stretched over its own rectangle.

``LinkedViews`` stacks the two views and keeps them at the same zoom. It shows a Project: its
Scene's size, its Display settings, and Frames of it.
"""

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QGraphicsRectItem, QSplitter

from wave_dojo.app import (
    Frame,
    FrameRequest,
    ViewRequest,
    available_colormaps,
    fixed_value_range,
)
from wave_dojo.app.colormaps import Colormap
from wave_dojo.model import (
    DisplaySettings,
    FieldColormap,
    IntensityColormap,
    Project,
    ScaleMode,
)
from wave_dojo.solver import Quantity

MICROMETRE = 1e-6  # [m]
BACKGROUND = "#262626"  # around the Scene, distinct from wildfire's black at u = 0
SCENE_OUTLINE = QColor(110, 110, 110)
MINIMUM_VIEW_CELLS = 8  # [cells] the deepest zoom shows this many cells across
FIT_PADDING = 0.02  # [-] space around a fitted Scene, per side, in Scene sizes
LEFT_AXIS_WIDTH = 52  # [px] fixed, so that the plots keep their width while zooming
MINIMUM_VIEW_HEIGHT = 120  # [px] a view can't be dragged smaller; the View menu hides it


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

    def clear(self) -> None:
        """Draw nothing."""
        self._buffer = self._image = None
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
        plot = self.getPlotItem()
        plot.setTitle(title)
        plot.setLabel("bottom", "x", units="µm")
        plot.setLabel("left", "y", units="µm")
        for axis in ("bottom", "left"):
            plot.getAxis(axis).enableAutoSIPrefix(False)
        plot.getAxis("left").setWidth(LEFT_AXIS_WIDTH)
        plot.hideButtons()
        self.view_box: pg.ViewBox = plot.getViewBox()
        self.view_box.setMenuEnabled(False)
        self.view_box.setAspectLocked(True)
        # No pan limits: with the aspect ratio locked, they would keep a wide view from zooming
        # out far enough to show the Scene's full height.
        self.frame_item = FrameItem()
        self.view_box.addItem(self.frame_item)
        self._outline = QGraphicsRectItem()
        pen = QPen(SCENE_OUTLINE)
        pen.setCosmetic(True)  # one screen pixel wide at any zoom
        self._outline.setPen(pen)
        self.view_box.addItem(self._outline)
        self.set_scene(scene_size, cell_size)
        self.fit_scene()

    def set_scene(self, scene_size: tuple[float, float], cell_size: float) -> None:
        """Show a Scene of another size. The arguments are those of the class. The zoom stays."""
        width, height = (size / MICROMETRE for size in scene_size)  # [µm]
        self.scene_rectangle = QRectF(0.0, 0.0, width, height)  # [µm]
        self._outline.setRect(self.scene_rectangle)
        minimum_range = MINIMUM_VIEW_CELLS * cell_size / MICROMETRE  # [µm]
        self.view_box.setLimits(minXRange=minimum_range, minYRange=minimum_range)

    def fit_scene(self) -> None:
        """Zoom so that the whole visible Scene fits the view."""
        rectangle = self.scene_rectangle
        self.show_area((rectangle.center().x(), rectangle.center().y()), self.fitting_scale())

    def fitting_scale(self) -> float:
        """The zoom [µm per logical pixel] at which the whole visible Scene just fits."""
        rectangle = self.scene_rectangle
        return (1 + 2 * FIT_PADDING) * max(
            rectangle.width() / max(self.view_box.width(), 1.0),
            rectangle.height() / max(self.view_box.height(), 1.0),
        )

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


class LinkedViews(QSplitter):
    """The Field view above the Intensity view, at the same zoom (SPEC §6).

    **Zoom.** Both views show the same centre at the same µm per pixel. (pyqtgraph's own axis
    links align views by their position on screen, which for two views stacked vertically fights
    the locked aspect ratio.) The area is kept here: when a view gets another size, because the
    window, a panel or the other view changed, it goes back to that area. As long as the user
    hasn't zoomed or panned, that means the whole Scene stays fitted.

    **What is shown** follows from the Project given to ``show_project``: call it after every
    change of the Scene or the Display settings.
    """

    def __init__(self, project: Project) -> None:
        super().__init__(Qt.Orientation.Vertical)
        self.setChildrenCollapsible(False)
        self._project = project
        self.notes: tuple[str, ...] = ()  # what the Project asks for and the views can't show yet
        scene, display = project.scene, self._supported(project.display)
        self.field_view = WaveView(
            "Field view",
            Quantity.FIELD,
            display.field_colormap,
            (scene.width, scene.height),
            scene.cell_size,
        )
        self.intensity_view = WaveView(
            "Intensity view",
            Quantity.INTENSITY,
            display.intensity_colormap,
            (scene.width, scene.height),
            scene.cell_size,
        )
        self.views = (self.field_view, self.intensity_view)
        self._area: tuple[tuple[float, float], float] | None = None  # None: the Scene fitted
        self._applying = False
        self._sizes = {view: view.view_box.size() for view in self.views}  # [px]
        for view in self.views:
            view.setMinimumHeight(MINIMUM_VIEW_HEIGHT)
            self.addWidget(view)
            # the signals' arguments differ between pyqtgraph versions: ignore them all
            view.view_box.sigRangeChanged.connect(
                lambda *_arguments, view=view: self._on_range_changed(view)
            )
            view.view_box.sigResized.connect(lambda *_arguments, view=view: self._on_resized(view))
        self._show_visible_views()

    # --------------------------------------------
    # The Project
    # --------------------------------------------

    def _supported(self, display: DisplaySettings) -> DisplaySettings:
        """The Display settings with the colormaps that come with WP2.3 replaced by the defaults.
        ``notes`` names those, and the auto scale. The Project itself keeps its settings."""
        available = available_colormaps()
        changes = {}
        notes = []
        if display.field_colormap not in available:
            changes["field_colormap"] = FieldColormap.WILDFIRE
            notes.append(f"colormap {display.field_colormap} comes later in M2, showing wildfire")
        if display.intensity_colormap not in available:
            changes["intensity_colormap"] = IntensityColormap.MAGMA
            notes.append(f"colormap {display.intensity_colormap} comes later in M2, showing magma")
        if display.scale_mode is not ScaleMode.FIXED:
            notes.append("auto scale comes later in M2, showing the fixed scale")
        self.notes = tuple(notes)
        return replace(display, **changes) if changes else display

    def show_project(self, project: Project) -> None:
        """Take over a changed Project. Frames shown stay until new ones arrive or ``clear``."""
        previous = self._project.scene
        self._project = project
        scene, display = project.scene, self._supported(project.display)
        self.field_view.colormap = display.field_colormap
        self.intensity_view.colormap = display.intensity_colormap
        size = (scene.width, scene.height)
        if (*size, scene.cell_size) != (previous.width, previous.height, previous.cell_size):
            for view in self.views:
                view.set_scene(size, scene.cell_size)
            self._apply_area()
        self._show_visible_views()

    @property
    def visible_views(self) -> tuple[WaveView, ...]:
        """The views that aren't hidden: always at least one."""
        return tuple(view for view in self.views if not view.isHidden())

    def _show_visible_views(self) -> None:
        display = self._project.display
        show_intensity = display.intensity_view_visible
        # a file may hide both, but one always stays
        self.field_view.setHidden(not display.field_view_visible and show_intensity)
        self.intensity_view.setHidden(not show_intensity)

    def frame_request(self, step_number: int) -> FrameRequest | None:
        """The Frame of a step [-] that the visible views need, as they are on screen now."""
        gain = self._project.display.gain
        requests = [
            view.view_request(fixed_value_range(self._project, view.quantity, gain))
            for view in self.views
        ]
        views = tuple(request for request in requests if request is not None)
        return FrameRequest(step_number=step_number, views=views) if views else None

    def show_frame(self, frame: Frame) -> None:
        view_of = {view.quantity: view for view in self.views}
        for image, request in zip(frame.images, frame.request.views, strict=True):
            view_of[request.quantity].show_frame(image, request)

    def clear(self) -> None:
        """Remove the Frames, leaving the empty Scene."""
        for view in self.views:
            view.frame_item.clear()

    # --------------------------------------------
    # Zoom
    # --------------------------------------------

    def fit_scene(self) -> None:
        """Zoom so that the whole Scene fits both views, and keep it fitted."""
        self._area = None
        self._apply_area()

    def show_area(self, centre: tuple[float, float], scale: float) -> None:
        """Centre the views on a point [µm] at a zoom [µm per logical pixel]."""
        self._area = (centre, scale)
        self._apply_area()

    def _apply_area(self) -> None:
        if self._area is None:
            rectangle = self.field_view.scene_rectangle
            centre = (rectangle.center().x(), rectangle.center().y())  # [µm]
            scale = max(view.fitting_scale() for view in self.visible_views)
        else:
            centre, scale = self._area
        self._applying = True
        try:
            for view in self.views:
                view.show_area(centre, scale)
        finally:
            self._applying = False

    def _on_range_changed(self, view: WaveView) -> None:
        """The user zoomed or panned one view: the other follows."""
        resized = view.view_box.size() != self._sizes[view]  # then _on_resized comes next
        if self._applying or resized or view.isHidden():
            return
        self.show_area(view.centre(), view.scale())

    def _on_resized(self, view: WaveView) -> None:
        self._sizes[view] = view.view_box.size()
        self._apply_area()
