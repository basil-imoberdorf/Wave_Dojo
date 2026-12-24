"""The Field view and Intensity view: a pyqtgraph plot that shows rendered Frames (SPEC §6).

Coordinates in the plots are µm (the interface unit, SPEC §2). Requests to the solver are in m.

``FrameItem`` draws a Frame's RGBA image as a QImage over the Scene rectangle it was rendered
for. The image already has the view's size in device pixels and its final colours, so it is
drawn 1:1, without pyqtgraph's level and lookup-table processing. While a new Frame for a
changed zoom is on its way, the old one is stretched over its own rectangle.

**Outdated Frames** (SPEC §4.1) lose their colours, their contrast and their dark tones, and get
stripes across. Without the stripes, the dark parts of a colormap, which often fill most of a view,
would hardly change. ``LinkedViews`` decides it per view by comparing what an image was computed
from with the present Scene, so an image that is still on screen when a new run begins stays
Outdated until its own replacement arrives.

**An image may keep its colours for OUTDATED_DELAY after it became Outdated**, if new waves are
expected, so that a quick Precompute replaces it without a flash of grey. The time counts per image
and from the edit that made it Outdated. Further edits don't prolong it, and an image that is grey
stays grey.

``WaveView`` is one view: its header strip (``view_header.py``) above the plot (``scene_plot.py``,
which also draws the Scene overlays and reports clicks). A Frame brings its value range along, so
the colour bar in the header always belongs to the image below it.

**The grid cells** (``show_grid_cells``) come with a Frame, too, but only on request: while the
switch is off, no request asks for them and no ``CellsItem`` exists. A note in the corner of the
plot says why none are to be seen.

**Raw values** (``interpolated`` is False) are drawn by the solver, so only the request changes.

**Colours of light** needs a colour for every wave in the solver. Which waves there are follows from
the Scene that they were computed from, and what colours they have from the present one, so a new
colour shows with the next Frame.

``LinkedViews`` stacks the two views and keeps them at the same zoom. It shows a Project: its
Scene's size and overlays, its Display settings, and Frames of it. The overlays are always the
present Scene's, also over an Outdated Frame.

**When the left or bottom Edge was dragged**, every place on the screen has other coordinates than
before (``Document.coordinate_shift``). The picture stays where it is all the same: the area shown
moves along, and so do images of waves from before (``FrameItem.setPos``). What is asked for and
drawn of such waves is in the coordinates of their own Scene.
"""

import math
import time
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGraphicsRectItem, QSplitter, QVBoxLayout, QWidget

from wave_dojo.app import (
    MINIMUM_CELL_WIDTH,
    BuilderItem,
    Edit,
    Frame,
    FrameRequest,
    GridCells,
    NewNodeDrag,
    NodeGroup,
    NodePath,
    PreviewViews,
    ProbeLine,
    SimulationInputs,
    ViewRequest,
    WaveOrigin,
    cell_width_on_screen,
    cells_are_large_enough,
    colormap_of,
    colours_of_waves,
    enabled_probes,
    has_several_wavelengths,
    held_range,
    is_coloured_light,
    probe_lines,
    scale_unit,
    shifted_pose,
    value_range_of,
)
from wave_dojo.app.number_text import MICROMETRE
from wave_dojo.gui.grid_cells import CellsItem
from wave_dojo.gui.node_dragging import NodeDragging
from wave_dojo.gui.overlays import SceneOverlays
from wave_dojo.gui.scene_plot import ScenePlot
from wave_dojo.gui.view_header import ViewHeader
from wave_dojo.model import DisplaySettings, Probe, Project, Scene
from wave_dojo.solver import Quantity
from wave_dojo.solver.rendering import AutomaticRange, LightColours, RenderedImage

SCENE_OUTLINE = QColor(110, 110, 110)  # below the overlays, so it shows when they are hidden
MINIMUM_VIEW_CELLS = 8  # [cells] the deepest zoom shows this many cells across
FIT_PADDING = 0.02  # [-] space around a fitted Scene, per side, in Scene sizes
LEFT_AXIS_WIDTH = 52  # [px] fixed, so that the plots keep their width while zooming
MINIMUM_VIEW_HEIGHT = 150  # [px] a view can't be dragged smaller; the View menu hides it
OUTDATED_DELAY = 0.2  # [s] that an Outdated Frame may stay in colour (SPEC §4.1)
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
        self.frame_origin: WaveOrigin | None = None  # what the image was computed from
        # [s] when the image became Outdated. None: it isn't. −∞: it has been greyed out
        self.outdated_since: float | None = None
        self._largest: float | None = None  # [-] |value| in the last image with the auto scale
        self.several_wavelengths = False  # in the present Scene, for the choice of the colormap
        self.view_box.addItem(self.frame_item)
        self.plot_widget.frame_item = self.frame_item
        self.cells_item: CellsItem | None = None  # only while the grid cells are switched on
        self.interpolated = True  # False: Frames show the raw value of each cell
        self._outline = QGraphicsRectItem()
        pen = QPen(SCENE_OUTLINE)
        pen.setCosmetic(True)  # one screen pixel wide at any zoom
        self._outline.setPen(pen)
        self.view_box.addItem(self._outline)
        self.set_scene(scene_size, cell_size)
        self.fit_scene()

    def set_scene(self, scene_size: tuple[float, float], cell_size: float) -> None:
        """Show a Scene of another size. The arguments are those of the class. The zoom stays."""
        self._cell_size = cell_size  # [m]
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

    def view_request(
        self,
        project: Project,
        on_the_way: bool = False,
        shift: tuple[float, float] = (0.0, 0.0),
        colours: LightColours | None = None,
    ) -> ViewRequest | None:
        """What to render for the view as it is on screen now, in device pixels, with the
        Project's Display settings. None while it has no area (hidden or collapsed).

        Args:
            project: what the waves were computed from, with the Display settings to use.
            on_the_way: whether it is for waves on their way to the moment shown. Then the auto
                scale keeps the range of the last Frame (``held_range``).
            shift: how much larger [m] x and y are in the present Scene than in that of the
                Project.
            colours: of the waves, for *Colours of light*. None: those of the Project itself."""
        if not self.isVisible():
            return None
        size = self.view_box.size()  # [px] logical
        ratio = self.devicePixelRatioF()  # [-] device pixels per logical pixel
        width = round(size.width() * ratio)  # [px]
        height = round(size.height() * ratio)  # [px]
        if width < 1 or height < 1:
            return None
        (x_min, x_max), (y_min, y_max) = self.view_box.viewRange()  # [µm]
        unit = scale_unit(project, self.quantity)  # [u] or [u²]
        colormap = colormap_of(project.display, self.quantity, self.several_wavelengths)
        coloured_light = is_coloured_light(colormap)
        value_range = value_range_of(project, self.quantity, coloured_light)
        if on_the_way:
            value_range = held_range(value_range, unit, self._largest)
        return ViewRequest(
            quantity=self.quantity,
            view=(
                x_min * MICROMETRE - shift[0],
                y_min * MICROMETRE - shift[1],
                x_max * MICROMETRE - shift[0],
                y_max * MICROMETRE - shift[1],
            ),
            output_size=(width, height),
            colormap=colormap,
            value_range=value_range,
            scale_unit=unit,
            with_cells=self.cells_item is not None
            and cells_are_large_enough(project.scene.cell_size, self.scale() * MICROMETRE),
            interpolated=self.interpolated,
            light_colours=(colours or colours_of_waves(project.scene, project.scene))
            if coloured_light
            else None,
        )

    def show_grid_cells(self, visible: bool) -> None:
        """Show the grid cells of the Frames that follow, or remove them."""
        if visible == (self.cells_item is not None):
            return
        if visible:
            self.cells_item = CellsItem(self.frame_item)
            self.plot_widget.note = self._note_about_cells
        else:
            self.cells_item.scene().removeItem(self.cells_item)
            self.cells_item = self.plot_widget.note = None
        self.plot_widget.viewport().update()

    def _note_about_cells(self) -> str:
        """Why the grid cells can't be seen, though they are switched on. Empty: they can."""
        pixel_size = self.scale() * MICROMETRE  # [m]
        if not cells_are_large_enough(self._cell_size, pixel_size):
            factor = MINIMUM_CELL_WIDTH / cell_width_on_screen(self._cell_size, pixel_size)  # [-]
            tenths = math.ceil(10 * factor - 1e-6)  # rounded up, but not for a rounding error
            return f"Grid cells: zoom in {tenths / 10:.1f}×"
        if self.frame_item.is_empty or self.frame_item.is_outdated:
            return "Grid cells: they come with the new waves"
        return ""

    def show_display(self, display: DisplaySettings, several: bool = False) -> None:
        """Show the Display settings in the controls. The image and its colour bar follow with
        the next Frame. Without a Frame, the colour bar shows the colormap alone. ``several``:
        whether more than one wavelength is in use."""
        self.several_wavelengths = several
        self.header.show_display(display, several)
        if self.frame_item.is_empty:
            colormap = colormap_of(display, self.quantity, several)
            self.header.colour_bar.show_range(colormap, None)

    def show_frame(
        self,
        image: RenderedImage,
        request: ViewRequest,
        origin: WaveOrigin | None,
        cells: GridCells | None = None,
    ) -> None:
        """Show a rendered image, computed from ``origin``, and the value range it was coloured
        with. The grid cells are None if the request didn't ask for them."""
        if not self.computed_from(None if origin is None else origin.inputs):
            self.outdated_since = -math.inf  # it gets no time in colour unless it is valid
        self.frame_origin = origin
        if isinstance(request.value_range, AutomaticRange):
            high = image.value_range[1] * request.value_range.divisor  # [u] or [u²]
            self._largest = high / request.scale_unit
        if origin is not None:
            scene = origin.project.scene
            self.frame_item.scene_rectangle = QRectF(
                0.0, 0.0, scene.width / MICROMETRE, scene.height / MICROMETRE
            )
        x_min, y_min, x_max, y_max = (value / MICROMETRE for value in request.view)  # [µm]
        self.frame_item.set_frame(image.pixels, QRectF(x_min, y_min, x_max - x_min, y_max - y_min))
        if self.cells_item is not None:
            self.cells_item.show_cells(cells)
        self.header.colour_bar.show_range(request.colormap, image.value_range, request.scale_unit)

    def clear(self) -> None:
        """Remove the image."""
        self.frame_origin = None
        self.outdated_since = None
        self._largest = None
        self.frame_item.clear()
        if self.cells_item is not None:
            self.cells_item.show_cells(None)

    def computed_from(self, inputs: SimulationInputs | None) -> bool:
        """Whether the image was computed from exactly these inputs."""
        own = None if self.frame_origin is None else self.frame_origin.inputs
        return own is inputs or own == inputs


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

    **Probes.** Every request names the lines along the Probes, too, those of the present Scene with
    the dragged one where it is now. ``frame_shown`` hands the Frame on to the Scope.
    """

    clicked = Signal(float, float, float)  # x and y [m] in the Scene, and the zoom [m per pixel]
    frame_shown = Signal(object, object)  # a Frame, and its WaveOrigin or None
    outdated_changed = Signal()  # an image was greyed out, or got its colours back
    cleared = Signal()  # there are no Frames any more
    left_pressed = Signal()  # the left button, before anything follows from it
    arrow_pressed = Signal(int, int)  # an arrow key, as tidy steps along x and y

    def __init__(self, project: Project) -> None:
        super().__init__(Qt.Orientation.Vertical)
        self.setChildrenCollapsible(False)
        self._project = project
        self._coordinate_shift = (0.0, 0.0)  # [m] that of the document
        self._valid_inputs: SimulationInputs | None = None
        self._waves_expected = False
        # the Scene of the waves, the present one, and the colours that follow from them
        self._light_colours: tuple[Scene, Scene, LightColours] | None = None
        self._by_wavelength = False  # the selected Probe is sampled for each wavelength alone, too
        self._grey_timer = QTimer(self)  # for images whose time in colour runs out
        self._grey_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._grey_timer.setSingleShot(True)
        self._grey_timer.timeout.connect(self._grey_out)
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

    def show_project(
        self, project: Project, coordinate_shift: tuple[float, float] = (0.0, 0.0)
    ) -> None:
        """Take over a changed Project. Frames shown stay until new ones arrive or ``clear``. The
        shift [m] is ``Document.coordinate_shift``."""
        previous, scene = self._project.scene, project.scene
        self._project = project
        if coordinate_shift != self._coordinate_shift:
            self._follow_coordinates(coordinate_shift)
        self.dragging.show_project(project)
        self.overlays.show_project(project)
        self._repaint()
        size = (scene.width, scene.height)
        if (*size, scene.cell_size) != (previous.width, previous.height, previous.cell_size):
            for view in self.views:
                view.set_scene(size, scene.cell_size)
            self._apply_area()
        self._show_display()

    def _follow_coordinates(self, coordinate_shift: tuple[float, float]) -> None:
        """Every place has other coordinates now. Keep showing the same ones."""
        before, self._coordinate_shift = self._coordinate_shift, coordinate_shift
        if self._area is not None:
            (x, y), scale = self._area  # [µm], [µm per px]
            more_x, more_y = (
                (new - old) / MICROMETRE for new, old in zip(coordinate_shift, before, strict=True)
            )  # [µm]
            self._area = ((x + more_x, y + more_y), scale)
            self._apply_area()
        self._place_images()

    def _shift_since(self, origin: WaveOrigin | None) -> tuple[float, float]:
        """How much larger [m] x and y of a place are in the present Scene than in the one that
        waves were computed from. Waves that are valid lie where they are, however the Scene came
        to be the same again."""
        if origin is None or self._valid_inputs == origin.inputs:
            return (0.0, 0.0)
        return tuple(
            now - then
            for now, then in zip(self._coordinate_shift, origin.coordinate_shift, strict=True)
        )

    def _place_images(self) -> None:
        """Put the images where their waves are in the present Scene."""
        for view in self.views:
            x, y = self._shift_since(view.frame_origin)  # [m]
            view.frame_item.setPos(x / MICROMETRE, y / MICROMETRE)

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

    def set_grid_cells_visible(self, visible: bool) -> None:
        """Show or hide the grid cells in both views. They come with the next Frame."""
        for view in self.views:
            view.show_grid_cells(visible)

    def set_raw_values_visible(self, visible: bool) -> None:
        """Show the raw value of each cell in both views, or interpolate between them. It comes with
        the next Frame."""
        for view in self.views:
            view.interpolated = not visible

    def set_by_wavelength(self, by_wavelength: bool) -> None:
        """Whether to sample the waves along the selected Probe for each wavelength alone, too, for
        the Scope. It comes with the next Frame."""
        self._by_wavelength = by_wavelength

    @property
    def split_probe(self) -> int | None:
        """The place among the Scene's Probes of the one that is sampled for each wavelength alone.
        None: there is none."""
        path = self.overlays.selection
        if not self._by_wavelength or path is None or path.group is not NodeGroup.PROBES:
            return None
        return path.index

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
        several = has_several_wavelengths(self._project.scene)
        for view in self.views:
            view.show_display(display, several)
        show_intensity = display.intensity_view_visible
        # a file may hide both, but one always stays
        self.field_view.setHidden(not display.field_view_visible and show_intensity)
        self.intensity_view.setHidden(not show_intensity)
        for view in self.views:
            view.header.show_alone(self.visible_views == (view,))

    def frame_request(
        self, step_number: int, origin: WaveOrigin | None = None
    ) -> FrameRequest | None:
        """The Frame that the visible views need, as they are on screen now.

        Args:
            step_number: the step to show [-].
            origin: what the Checkpoints were computed from, default: the Project shown. The value
                range follows from its Sources, with the present Display settings.
        """
        views = self._view_requests(
            None if origin is None else origin.project, shift=self._shift_since(origin)
        )
        if not views:
            return None
        probes = self.probe_lines(origin)
        return FrameRequest(step_number=step_number, views=views, probes=probes)

    def preview_views(self, computed_project: Project) -> PreviewViews:
        """What the visible views need of a running Precompute of the present Scene, as they are on
        screen now."""
        return PreviewViews(
            at_the_moment=self._view_requests(computed_project),
            on_the_way=self._view_requests(computed_project, on_the_way=True),
            probes=probe_lines(self.probes_shown(), computed_project.scene, self.split_probe),
        )

    @property
    def scene_shown(self) -> Scene:
        """The present Scene."""
        return self._project.scene

    def probes_shown(self) -> dict[int, Probe]:
        """The Probes that are switched on, by their place among all Probes. One that is being
        dragged is as a drop would leave it now, also a new one that isn't in the Scene yet."""
        probes = dict(enumerate(self._project.scene.probes))
        dragged = self.dragging.dragged
        if dragged is not None and dragged[0].group is NodeGroup.PROBES:
            probes[dragged[0].index] = dragged[1]
        return enabled_probes(probes)

    def probe_lines(self, origin: WaveOrigin | None = None) -> tuple[ProbeLine, ...]:
        """What to sample along the Probes in the waves of a Precompute, default: one of the Project
        shown."""
        if origin is None:
            return probe_lines(self.probes_shown(), self._project.scene, self.split_probe)
        x, y = self._shift_since(origin)  # [m]
        probes = {
            index: replace(probe, pose=shifted_pose(probe.pose, -x, -y))
            for index, probe in self.probes_shown().items()
        }
        return probe_lines(probes, origin.project.scene, self.split_probe)

    def _view_requests(
        self,
        computed_project: Project | None,
        on_the_way: bool = False,
        shift: tuple[float, float] = (0.0, 0.0),
    ) -> tuple[ViewRequest, ...]:
        """One per visible view, of waves computed from a Project, default: the one shown. The
        other arguments are those of ``WaveView.view_request``."""
        project = self._project
        if computed_project is not None and computed_project is not project:
            project = replace(computed_project, display=project.display)
        colours = self._colours_of(project.scene)
        requests = (view.view_request(project, on_the_way, shift, colours) for view in self.views)
        return tuple(request for request in requests if request is not None)

    def _colours_of(self, computed_scene: Scene) -> LightColours:
        """The colours of the waves of a Scene (``colours_of_waves``). They are asked for at every
        Frame, so they are kept until one of the two Scenes is another one."""
        present, kept = self._project.scene, self._light_colours
        if kept is None or kept[0] is not computed_scene or kept[1] is not present:
            colours = colours_of_waves(computed_scene, present)
            kept = self._light_colours = (computed_scene, present, colours)
        return kept[2]

    def show_frame(self, frame: Frame, origin: WaveOrigin | None = None) -> None:
        """Show a Frame, and remember what it was computed from: a run, or the Precompute under
        way."""
        view_of = {view.quantity: view for view in self.views}
        for image, request in zip(frame.images, frame.request.views, strict=True):
            cells = frame.cells.get(request.quantity)
            view_of[request.quantity].show_frame(image, request, origin, cells)
        self._place_images()
        self._grey_out()
        self.dragging.follow_frame()
        self.frame_shown.emit(frame, origin)

    def set_valid_inputs(self, inputs: SimulationInputs | None, waves_expected: bool) -> None:
        """Say what an image must have been computed from to show the present Scene's waves. All
        others are Outdated, those on screen and those that still arrive.

        Args:
            inputs: None: there are no such waves.
            waves_expected: whether Frames of the present Scene will follow by themselves. Only
                then may an Outdated image keep its colours for OUTDATED_DELAY."""
        self._valid_inputs = inputs
        self._waves_expected = waves_expected
        self._place_images()
        self._grey_out()

    def _grey_out(self) -> None:
        """Grey out the Outdated images whose time in colour is over, and come back for the
        others."""
        now = time.perf_counter()  # [s]
        before = [view.frame_item.is_outdated for view in self.views]
        times_left = []  # [s]
        for view in self.views:
            if view.frame_item.is_empty or view.computed_from(self._valid_inputs):
                view.outdated_since = None
                view.frame_item.set_outdated(False)
                continue
            if view.outdated_since is None:
                view.outdated_since = now
            time_left = view.outdated_since + OUTDATED_DELAY - now  # [s]
            if self._waves_expected and time_left > 0:
                times_left.append(time_left)
            else:
                view.outdated_since = -math.inf
                view.frame_item.set_outdated(True)
        if times_left:
            self._grey_timer.start(math.ceil(1000 * min(times_left)))  # [ms]
        else:
            self._grey_timer.stop()
        if before != [view.frame_item.is_outdated for view in self.views]:
            if self.field_view.cells_item is not None:
                self._repaint()  # the note about the cells
            self.outdated_changed.emit()

    def clear(self) -> None:
        """Remove the Frames, leaving the empty Scene."""
        for view in self.views:
            view.clear()
            view.show_display(self._project.display, view.several_wavelengths)
        self._grey_out()
        self.cleared.emit()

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
                self.dragging.move_to(*point, plot.shown_part(), straight=False, exact=exact)
                return self.dragging.active
        self.dragging.leave()
        return False

    def edit_to_add(self, item: BuilderItem) -> Edit:
        """The Edit that adds a Builder item without dragging it. The views all show the same
        centre."""
        view = self.visible_views[0]
        (x_min, x_max), (y_min, y_max) = view.view_box.viewRange()  # [µm]
        shown = tuple(value * MICROMETRE for value in (x_min, y_min, x_max, y_max))  # [m]
        drag = NewNodeDrag(self._project, item)
        return drag.edit(drag.placed_in(shown, view.plot_widget.pixel_size()))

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
