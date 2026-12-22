"""The Field view and Intensity view: a pyqtgraph plot that shows rendered Frames (SPEC §6).

Coordinates in the plots are µm (the interface unit, SPEC §2). Requests to the solver are in m.

``FrameItem`` draws a Frame's RGBA image as a QImage over the Scene rectangle it was rendered
for. The image already has the view's size in device pixels and its final colours, so it is
drawn 1:1, without pyqtgraph's level and lookup-table processing. While a new Frame for a
changed zoom is on its way, the old one is stretched over its own rectangle.

**Outdated Frames** (SPEC §4.1) lose their colours, their contrast and their dark tones, and get
stripes across. Without the stripes, the dark parts of a colormap, which often fill most of a view,
would hardly change. ``LinkedViews`` decides it per view by comparing the run an image came from
with the current one, so an image that is still on screen when a new run begins stays grey until
its own replacement arrives.

``WaveView`` is one view: its header strip (``view_header.py``) above the plot (``scene_plot.py``,
which also draws the Scene overlays and reports clicks). A Frame brings its value range along, so
the colour bar in the header always belongs to the image below it.

``LinkedViews`` stacks the two views and keeps them at the same zoom. It shows a Project: its
Scene's size and overlays, its Display settings, and Frames of it. The overlays are always the
present Scene's, also over an Outdated Frame.
"""

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsRectItem, QSplitter, QVBoxLayout, QWidget

from wave_dojo.app import (
    BuilderItem,
    Edit,
    Frame,
    FrameRequest,
    NewNodeDrag,
    NodePath,
    PrecomputeRun,
    ViewRequest,
    colormap_of,
    middle_of_view,
    scale_unit,
    value_range_of,
)
from wave_dojo.app.number_text import MICROMETRE
from wave_dojo.gui.node_dragging import NodeDragging
from wave_dojo.gui.overlays import SceneOverlays
from wave_dojo.gui.scene_plot import ScenePlot
from wave_dojo.gui.view_header import ViewHeader
from wave_dojo.model import DisplaySettings, Project
from wave_dojo.solver import Quantity
from wave_dojo.solver.rendering import RenderedImage

SCENE_OUTLINE = QColor(110, 110, 110)  # below the overlays, so it shows when they are hidden
MINIMUM_VIEW_CELLS = 8  # [cells] the deepest zoom shows this many cells across
FIT_PADDING = 0.02  # [-] space around a fitted Scene, per side, in Scene sizes
LEFT_AXIS_WIDTH = 52  # [px] fixed, so that the plots keep their width while zooming
MINIMUM_VIEW_HEIGHT = 150  # [px] a view can't be dragged smaller; the View menu hides it
OUTDATED_GREYS = (88, 168)  # [-] of 255: what black and white become in an Outdated Frame
OUTDATED_STRIPE = QColor(38, 38, 38, 90)
OUTDATED_STRIPE_PERIOD = 72  # [px] along x and y, far wider than the waves on screen usually are
OUTDATED_STRIPE_WIDTH = 14  # [px]


def greyed_out(image: np.ndarray) -> np.ndarray:
    """An RGBA image ((height, width, 4) uint8, premultiplied) without its colours and most of its
    contrast. Transparent pixels stay transparent. Takes 18 ms for a fullscreen view: fine once
    per edit, but not for playback, which is never Outdated."""
    lightness = image[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)  # [0, 255]
    darkest, lightest = OUTDATED_GREYS
    grey = darkest + lightness * ((lightest - darkest) / 255.0)
    alpha = image[..., 3]
    greyed = np.empty_like(image)
    greyed[..., :3] = (grey * (alpha > 0))[..., np.newaxis]
    greyed[..., 3] = alpha
    return greyed


def _stripes() -> QBrush:
    """Diagonal stripes, to be painted in screen pixels."""
    size = OUTDATED_STRIPE_PERIOD  # [px]
    tile = QPixmap(size, size)
    tile.fill(QColor(0, 0, 0, 0))
    painter = QPainter(tile)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(OUTDATED_STRIPE, OUTDATED_STRIPE_WIDTH))
    for shift in (-size, 0, size):  # the line x + y = size + shift, beyond the tile's corners
        painter.drawLine(shift - size, 2 * size, shift + 2 * size, -size)
    painter.end()
    return QBrush(tile)


class FrameItem(pg.GraphicsObject):
    """Draws one RGBA image ((height, width, 4) uint8, row 0 at the bottom) over a rectangle in
    view coordinates [µm]."""

    def __init__(self) -> None:
        super().__init__()
        self._scene_rectangle = QRectF()  # [µm]
        self._buffer: np.ndarray | None = None
        self._image: QImage | None = None
        self._rectangle = QRectF()
        self._outdated = False
        self._greyed: tuple[np.ndarray, QImage] | None = None  # made when it is first painted
        self.paint_count = 0  # [-] for measurements

    @property
    def is_outdated(self) -> bool:
        """Whether the image is drawn greyed out."""
        return self._outdated

    def set_outdated(self, outdated: bool) -> None:
        """Grey out the image, and those that follow, or show its own colours."""
        if outdated != self._outdated:
            self._outdated = outdated
            self.update()

    @property
    def scene_rectangle(self) -> QRectF:
        """Where the Scene of the image lies [µm]. Beyond it, the image is transparent."""
        return self._scene_rectangle

    @scene_rectangle.setter
    def scene_rectangle(self, rectangle: QRectF) -> None:
        if rectangle != self._scene_rectangle:
            self._scene_rectangle = rectangle
            self.update()

    def set_frame(self, image: np.ndarray, rectangle: QRectF) -> None:
        height, width, _ = image.shape
        was_empty = self.is_empty
        self._buffer = np.ascontiguousarray(image)  # the QImage borrows this memory
        # Transparent pixels are (0, 0, 0, 0) and all others opaque, so the colours are valid
        # premultiplied ones, which Qt draws without converting them first.
        self._image = QImage(
            self._buffer.data, width, height, 4 * width, QImage.Format.Format_RGBA8888_Premultiplied
        )
        self._greyed = None
        if rectangle != self._rectangle:
            self.prepareGeometryChange()
            self._rectangle = QRectF(rectangle)
            self.update()
        elif was_empty or self._scene_rectangle.isEmpty():
            self.update()
        else:  # as in playback: beyond the Scene nothing changes, so nothing is painted again
            self.update(rectangle.intersected(self._scene_rectangle))

    @property
    def is_empty(self) -> bool:
        return self._image is None

    def covered_rectangle(self) -> QRectF:
        """The area [µm] whose pixels are all opaque: the Scene, as far as the image shows it,
        less one pixel of the image on each side. Empty if there is none."""
        if self._image is None:
            return QRectF()
        width = self._rectangle.width() / self._image.width()  # [µm] of one pixel
        height = self._rectangle.height() / self._image.height()  # [µm]
        covered = self._rectangle.intersected(self._scene_rectangle)
        return covered.adjusted(width, height, -width, -height)

    def clear(self) -> None:
        """Draw nothing."""
        self._buffer = self._image = self._greyed = None
        self.update()

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt override)
        return self._rectangle

    def paint(self, painter: QPainter, *arguments) -> None:
        if self._image is None:
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        # QImage row 0 goes to the rectangle's smallest y, which the view box shows at the bottom
        if self._outdated:
            self._paint_outdated(painter)
        else:
            painter.drawImage(self._rectangle, self._image)
        self.paint_count += 1

    def _paint_outdated(self, painter: QPainter) -> None:
        if self._greyed is None:
            pixels = greyed_out(self._buffer)
            height, width, _ = pixels.shape
            image = QImage(
                pixels.data, width, height, 4 * width, QImage.Format.Format_RGBA8888_Premultiplied
            )
            self._greyed = (pixels, image)  # the QImage borrows the pixels
        painter.drawImage(self._rectangle, self._greyed[1])
        # stripes over the Scene, not over the empty space around it, equally wide at any zoom
        scene = self._rectangle.intersected(self.scene_rectangle)
        on_screen = painter.transform().mapRect(scene)
        painter.save()
        painter.resetTransform()
        painter.fillRect(on_screen, _stripes())
        painter.restore()


class WaveView(QWidget):
    """One view: its header above a plot with locked aspect ratio, axes in µm, and a FrameItem.

    Args:
        quantity: what the view shows, u or I.
        scene_size: (width, height) [m] of the visible Scene.
        cell_size: dx [m], which sets the deepest zoom.
        overlays: what to draw over the waves.
        dragging: the drag of the selected node, shared with the other view.
    """

    def __init__(
        self,
        quantity: Quantity,
        scene_size: tuple[float, float],
        cell_size: float,
        overlays: SceneOverlays,
        dragging: NodeDragging,
    ) -> None:
        super().__init__()
        self.quantity = quantity
        self.header = ViewHeader(quantity)
        self.plot_widget = ScenePlot(overlays, dragging)
        self.setFocusProxy(self.plot_widget)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(self.plot_widget, stretch=1)
        plot = self.plot_widget.getPlotItem()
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
        self.frame_run: PrecomputeRun | None = None  # where the image came from
        self.view_box.addItem(self.frame_item)
        self.plot_widget.frame_item = self.frame_item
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

    def view_request(self, project: Project) -> ViewRequest | None:
        """What to render for the view as it is on screen now, in device pixels, with the
        Project's Display settings. None while it has no area (hidden or collapsed)."""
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
            colormap=colormap_of(project.display, self.quantity),
            value_range=value_range_of(project, self.quantity),
            scale_unit=scale_unit(project, self.quantity),
        )

    def show_display(self, display: DisplaySettings) -> None:
        """Show the Display settings in the controls. The image and its colour bar follow with
        the next Frame. Without a Frame, the colour bar shows the colormap alone."""
        self.header.show_display(display)
        if self.frame_item.is_empty:
            self.header.colour_bar.show_range(colormap_of(display, self.quantity), None)

    def show_frame(
        self, image: RenderedImage, request: ViewRequest, run: PrecomputeRun | None
    ) -> None:
        """Show a rendered image of a run and the value range it was coloured with."""
        self.frame_run = run
        if run is not None:
            scene = run.project.scene
            self.frame_item.scene_rectangle = QRectF(
                0.0, 0.0, scene.width / MICROMETRE, scene.height / MICROMETRE
            )
        x_min, y_min, x_max, y_max = (value / MICROMETRE for value in request.view)  # [µm]
        self.frame_item.set_frame(image.pixels, QRectF(x_min, y_min, x_max - x_min, y_max - y_min))
        self.header.colour_bar.show_range(request.colormap, image.value_range, request.scale_unit)

    def clear(self) -> None:
        """Remove the image."""
        self.frame_run = None
        self.frame_item.clear()


class LinkedViews(QSplitter):
    """The Field view above the Intensity view, at the same zoom (SPEC §6).

    **Zoom.** Both views show the same centre at the same µm per pixel. (pyqtgraph's own axis
    links align views by their position on screen, which for two views stacked vertically fights
    the locked aspect ratio.) The area is kept here: when a view gets another size, because the
    window, a panel or the other view changed, it goes back to that area. As long as the user
    hasn't zoomed or panned, that means the whole Scene stays fitted.

    **What is shown** follows from the Project given to ``show_project``: call it after every
    change of the Scene or the Display settings. ``show_selection`` marks the selected node.

    **Dragging.** ``dragging`` reports what the user does with the selected node, or with a new one
    from the Builder (``begin_adding``, ``carry_to``). Its outline moves in both views.
    """

    clicked = Signal(float, float, float)  # x and y [m] in the Scene, and the zoom [m per pixel]
    left_pressed = Signal()  # the left button, before anything follows from it
    arrow_pressed = Signal(int, int)  # an arrow key, as tidy steps along x and y

    def __init__(self, project: Project) -> None:
        super().__init__(Qt.Orientation.Vertical)
        self.setChildrenCollapsible(False)
        self._project = project
        self._current_run: PrecomputeRun | None = None
        scene = project.scene
        self.overlays = SceneOverlays(project)
        self.dragging = NodeDragging(project, self.overlays)
        self.field_view, self.intensity_view = (
            WaveView(
                quantity,
                (scene.width, scene.height),
                scene.cell_size,
                self.overlays,
                self.dragging,
            )
            for quantity in (Quantity.FIELD, Quantity.INTENSITY)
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
            view.plot_widget.clicked.connect(
                lambda x, y, view=view: self.clicked.emit(x, y, view.plot_widget.pixel_size())
            )
            view.plot_widget.left_pressed.connect(self.left_pressed)
            view.plot_widget.arrow_pressed.connect(self.arrow_pressed)
            self.dragging.moved.connect(view.plot_widget.repaint_moving_outline)
        for signal in (self.dragging.began, self.dragging.ended):
            signal.connect(self._repaint)  # the handle, and the node where it was
        self._show_display()

    # --------------------------------------------
    # The Project
    # --------------------------------------------

    def show_project(self, project: Project) -> None:
        """Take over a changed Project. Frames shown stay until new ones arrive or ``clear``."""
        previous, scene = self._project.scene, project.scene
        self._project = project
        self.dragging.show_project(project)
        self.overlays.show_project(project)
        self._repaint()
        size = (scene.width, scene.height)
        if (*size, scene.cell_size) != (previous.width, previous.height, previous.cell_size):
            for view in self.views:
                view.set_scene(size, scene.cell_size)
            self._apply_area()
        self._show_display()

    def show_selection(self, path: NodePath | None) -> None:
        """Mark a node of the Project shown, or none."""
        if path != self.overlays.selection:
            self.dragging.cancel()
        self.overlays.show_selection(path)
        self._repaint()

    def set_overlays_visible(self, visible: bool) -> None:
        """Show or hide everything that is drawn over the waves."""
        self.overlays.set_visible(visible)
        self._repaint()

    def _repaint(self) -> None:
        for view in self.views:
            view.plot_widget.viewport().update()

    @property
    def visible_views(self) -> tuple[WaveView, ...]:
        """The views that aren't hidden: always at least one."""
        return tuple(view for view in self.views if not view.isHidden())

    def _show_display(self) -> None:
        """Bring the headers and the visible views up to date with the Display settings."""
        display = self._project.display
        for view in self.views:
            view.show_display(display)
        show_intensity = display.intensity_view_visible
        # a file may hide both, but one always stays
        self.field_view.setHidden(not display.field_view_visible and show_intensity)
        self.intensity_view.setHidden(not show_intensity)
        for view in self.views:  # the last visible view can't be closed
            view.header.close_button.setEnabled(self.visible_views != (view,))

    def frame_request(
        self, step_number: int, computed_project: Project | None = None
    ) -> FrameRequest | None:
        """The Frame that the visible views need, as they are on screen now.

        Args:
            step_number: the step to show [-].
            computed_project: what the Checkpoints were computed from, default: the Project shown.
                The value range follows from its Sources, with the present Display settings.
        """
        project = self._project
        if computed_project is not None and computed_project is not project:
            project = replace(computed_project, display=project.display)
        requests = [view.view_request(project) for view in self.views]
        views = tuple(request for request in requests if request is not None)
        return FrameRequest(step_number=step_number, views=views) if views else None

    def show_frame(self, frame: Frame, run: PrecomputeRun | None = None) -> None:
        """Show a Frame computed from a run's Checkpoints."""
        view_of = {view.quantity: view for view in self.views}
        for image, request in zip(frame.images, frame.request.views, strict=True):
            view_of[request.quantity].show_frame(image, request, run)
        self._grey_out()
        self.dragging.follow_frame()

    def set_current_run(self, run: PrecomputeRun | None) -> None:
        """Say which run is the present Scene's, if any. The images of all others are greyed out,
        now and when they arrive."""
        self._current_run = run
        self._grey_out()

    def _grey_out(self) -> None:
        for view in self.views:
            view.frame_item.set_outdated(view.frame_run is not self._current_run)

    def clear(self) -> None:
        """Remove the Frames, leaving the empty Scene."""
        for view in self.views:
            view.clear()
            view.show_display(self._project.display)
        self._grey_out()

    def show_hint(self, hint: tuple[str, str] | None) -> None:
        """Show a title and a text in both views, or nothing."""
        for view in self.views:
            view.plot_widget.show_hint(hint)

    # --------------------------------------------
    # New nodes from the Builder
    # --------------------------------------------

    def begin_adding(self, item: BuilderItem) -> None:
        """A Builder item sets off. ``dragging`` knows about it from here on, to drop or cancel."""
        self.visible_views[0].setFocus()  # it handles Esc and Alt, and keeps other keys away
        self.dragging.begin_new(item)

    def carry_to(self, global_position: QPointF, exact: bool) -> bool:
        """The Builder item is at a position on the screen [px], with Alt down or not (``exact``).
        Returns whether it would be added there."""
        for view in self.visible_views:
            plot = view.plot_widget
            point = plot.point_below(global_position)  # [m]
            if point is not None:
                self.dragging.move_to(*point, plot.pixel_size(), straight=False, exact=exact)
                return self.dragging.active
        self.dragging.leave()
        return False

    def edit_to_add(self, item: BuilderItem) -> Edit:
        """The Edit that adds a Builder item in the middle of the views, which all show the same
        centre."""
        view = self.visible_views[0]
        (x_min, x_max), (y_min, y_max) = view.view_box.viewRange()  # [µm]
        shown = tuple(value * MICROMETRE for value in (x_min, y_min, x_max, y_max))  # [m]
        drag = NewNodeDrag(self._project, item)
        point = middle_of_view(self._project.scene, shown)  # [m]
        return drag.edit(drag.placed_at(*point, view.plot_widget.pixel_size()).node.pose)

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
