"""Drawing the Scene overlays (SPEC §6): the outlines of ``app/overlays.py`` as sharp lines over the
waves.

**Colours and lines.** Every line has a dark halo, so that it stands out on any colormap: a white
line would vanish on Red-White-Blue. All halos are drawn first, so that none covers another line.
The selected node comes last, with thicker lines.

**What is Switched off** is dashed and paler, and what is filled otherwise, such as a Point Source,
is hollow. Its halo has the same gaps, so that the waves show through them.

**Caching.** Every Frame repaints the whole view, and drawing smooth lines takes several times as
long as copying an image. So there are two caches, and a Frame only copies:

- ``SceneOverlays`` belongs to both views and keeps the outlines until the Scene or the zoom
  changes,
- ``OverlayImage`` belongs to one view and keeps a transparent picture of them, until those change,
  or the part of the Scene that the view shows, its size or the selection. Most of the picture is
  empty, so only the tiles with something in them are copied.

**A dragged node** is drawn apart, by ``MovingOutline``, over everything else. It changes with every
mouse move, and one outline is quickly drawn. Making the whole picture again costs about 10 ms.
Below it, the picture shows the node where the waves still see it: thin, and without its handles.

**Dragged Edges** of the Scene are drawn in the same way, by ``MovingEdges``.

**Handles** come above all outlines, white with a dark border: an arrow bent into a circle on a dark
disc for the rotation, small squares for sizes, and small round ones on the surfaces that they bend.
They are smaller than a Point Source's dot, which is cyan.

**Focal marks** (``app/focal_points.py``) lie between the outlines and the handles, in a colour of
their own: a crosshair at every Focal point and a small dot at every Expected focus. The crosshair
is open in the middle, so that it doesn't hide the light there, and the dot fits in where both are
at the same place. It turns with its element. That of a virtual Focal point is dashed and dimmer.

- *Whose they are.* Pink is what stands alone or is selected as a whole, also all Lenses of a
  selected Optical Axis together. What only a part of an axis does has one of ``GROUP_COLOURS``, and
  so have the outlines of the elements that it belongs to. Colours alone are not enough: there are
  only four, and not everybody can tell them apart. So a label beside the mark has the name. Labels
  make room for each other (``_labels``), first above the mark, then below it, then further away
  with a line to it.
- A tooltip explains each mark (``texts_at``).
- *Of each wavelength in use* (``app/chromatic_shift.py``), the selected node has a crosshair of
  half the size, in the colour of the light. It fits into the open middle of the pink one. Its
  tooltip names the wavelength.

**Rays of the orders** (``app/diffraction_orders.py``) leave a selected Diffraction grating, thin
and in the colours of the light, below all outlines. A tooltip names order and wavelength. While the
grating is dragged, ``MovingOutline`` draws them.

**Docking signs** (``app/contacts.py``) cross the edge where two neighbours on an Optical Axis
touch: "=" where they are cemented, "≠" where their surfaces don't match. While an element is
dragged, those that a release would make are larger and on a dark disc: a green "=" docks, a red "≠"
touches without matching, and a red "×" collides. Every meaning has a shape of its own, because red
and green look alike to many people. The present signs of that axis are left out during the drag, so
that no old one lies beside a new one, and ``MovingOutline`` draws all.

**Overlap icons**, amber triangles with an exclamation mark, stand where two elements overlap, of
the present Scene also before its Precompute. They are drawn below the handles, and the mouse goes
through them. Only ``texts_at`` knows them, and the signs and focal marks, for the tooltip.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import accumulate

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)

from wave_dojo.app import (
    ROTATION_HANDLE_RADIUS,
    SCENE_PATH,
    Contact,
    ContactKind,
    EdgeDrag,
    Edit,
    FocalMark,
    MarkKind,
    NodePath,
    OrderRay,
    Outline,
    OverlayStyle,
    Placement,
    ShapeHandle,
    axis_contacts,
    axis_line,
    edge_outlines,
    focal_marks,
    handles,
    line_colour,
    node_outlines,
    order_rays,
    overlap_texts,
    placed_signs,
    scene_contacts,
    scene_focal_marks,
    scene_outlines,
    selected_focal_marks,
    selected_order_rays,
    selected_wavelength_marks,
    wavelength_marks,
)
from wave_dojo.app.overlays import Line, all_pieces_within, pieces_within
from wave_dojo.app.snapping import Attraction, reflected_focal_marks
from wave_dojo.model import OpticalAxis, Project, Scene
from wave_dojo.raster import OverlapPlace, overlap_places

# Of the Probes in the order of the tree, here and in the Scope. The sixth has that of the first
# again. ΔE (OKLab ×100) between two of them is at least 18, and 10 for people with red-green colour
# blindness. To everything else that is drawn it is at least 15 (blue to the violet of absorbers).
PROBE_COLOURS = (
    QColor(255, 150, 0),  # orange
    QColor(79, 125, 255),  # blue
    QColor(232, 64, 44),  # red
    QColor(0, 160, 120),  # sea green, far darker than the guide line
    QColor(150, 90, 150),  # plum, far greyer than the violet of absorbers
)
LINE_COLOURS = {
    OverlayStyle.TRANSPARENT: QColor(205, 205, 205),
    OverlayStyle.REFLECTIVE: QColor(255, 255, 255),
    OverlayStyle.ABSORBING: QColor(190, 125, 255),
    OverlayStyle.PERIODIC: QColor(255, 220, 0),
    OverlayStyle.SOURCE: QColor(0, 230, 255),
    OverlayStyle.PROBE: PROBE_COLOURS[0],
    OverlayStyle.OPTICAL_AXIS: QColor(190, 190, 190),
}
HALO_COLOUR = QColor(0, 0, 0, 200)
LINE_WIDTH = 1.5  # [px] logical, like all sizes here
SINGLE_LINE_WIDTH = 2.5  # [px] of Sources and Probes, a single line that has to stand out
SELECTED_EXTRA_WIDTH = 2.0  # [px] added for the selected node
HALO_WIDTH = 1.5  # [px] on each side of a line
ZOOM_TOLERANCE = 1e-6  # [-] relative: zooms this close share their outlines
DASHES = (7.0, 5.0)  # [px] line and gap of an Optical Axis
SWITCHED_OFF_DASHES = (4.0, 4.0)  # [px] line and gap of everything that is Switched off
PALE_GREY = 110  # [-] of 255: what is Switched off has its colour mixed with as much of this grey
CLIP_MARGIN = 12.0  # [px] lines go on this far beyond the picture, so that no end shows
TILE_SIZE = 64  # [px] device pixels
MOVING_MARGIN = 14.0  # [px] around the points of a dragged outline: its lines, handle and rings
HANDLE_COLOUR = QColor(255, 255, 255)
ARROW_RADIUS = 6.0  # [px] of the arrow bent into a circle, on the rotation handle
ARROW_START = 75.0  # [°] counter-clockwise from the right
ARROW_SPAN = 270.0  # [°]
ARROW_HEAD = 7.0  # [px] its length and width
SIZE_HANDLE_WIDTH = 7.0  # [px] of the square
BENDING_HANDLE_RADIUS = 4.0  # [px]
MARK_COLOUR = QColor(255, 70, 190)  # the crosshairs and dots of the focal marks
VIRTUAL_MARK_COLOUR = QColor(215, 150, 195)
# Of the parts of a selected Optical Axis in their order, the fifth again the first. OKLab ΔE ×100
# between two of them is at least 13, and to all other lines at least 7. No green, red or pink: they
# mean something else. Names beside the marks do the rest.
GROUP_COLOURS = (
    QColor(135, 185, 255),  # sky blue
    QColor(255, 250, 150),  # pale lemon
    QColor(255, 165, 130),  # salmon
    QColor(160, 195, 85),  # olive
)
MARK_HALO_COLOUR = QColor(0, 0, 0, 235)
MARK_LINE_WIDTH = 2.0  # [px]
CROSSHAIR_GAP = 5.0  # [px] from its middle to where its four arms begin
CROSSHAIR_ARM = 8.0  # [px] length of an arm
VIRTUAL_DASH = 2.7  # [px] a dashed arm is a dash, a space and a dash of this length
FOCUS_DOT_RADIUS = 2.7  # [px]
SELECTED_MARK_GROWTH = 1.3  # [-] marks of the selected node are larger by this factor
LIGHT_MARK_SIZE = 0.5  # [-] the crosshairs of single wavelengths are smaller by this factor
VIEW_COUNT = 2  # [-] Field and Intensity
# [px] a whole number of device pixels at every usual scale of a screen: 1.25, 1.5, 1.75
PICTURE_MARGIN = 4
MARK_MARGIN = 21.0  # [px] a mark reaches no further from its point
MARK_REACH = 9.0  # [px] the tooltip of a mark appears from this far away
LABEL_FONT_SIZE = 12  # [px]
LABEL_HEIGHT = 17.0  # [px] of the box
LABEL_MARGIN = 4.0  # [px] left and right of the text, in its box
LABEL_LONGEST = 150.0  # [px] of the text: a longer name is cut
LABEL_DISTANCE = 19.0  # [px] from the mark to the box of its label
LABEL_ROWS = 4  # [-] above the mark, and as many below
LABEL_FILL = QColor(0, 0, 0, 200)
PINK_LABEL_COLOUR = QColor(255, 150, 215)  # lighter than the marks, to be read more easily
RAY_OPACITY = 200  # [-] of 255: a ray is a little fainter than a Source
RAY_HALO_COLOUR = QColor(0, 0, 0, 110)
RAY_WIDTH = 1.2  # [px]
RAY_REACH = 5.0  # [px] the tooltip of a ray appears from this far away
RAY_ROOM = 30.0  # [px] but not this close to the grating, where all of them meet
SIGN_LENGTH = 11.0  # [px] of the bars of "="
SIGN_SPACING = 5.0  # [px] between them
SIGN_WIDTH = 2.0  # [px] of a line
SIGN_GROWTH = 1.25  # [-] a sign that a release would make is larger by this factor
SIGN_DISC_RADIUS = 11.0  # [px] behind it
SIGN_MARGIN = 13.0  # [px] a sign reaches no further from its point
SIGN_COLOUR = QColor(240, 240, 240)
REFUSED_COLOUR = QColor(255, 85, 75)
OVERLAP_COLOUR = QColor(255, 176, 32)
OVERLAP_SIGN_COLOUR = QColor(30, 24, 10)  # the exclamation mark
OVERLAP_ICON_SIZE = 17.0  # [px] width and height of the triangle
GUIDE_COLOUR = QColor(110, 255, 140)  # the centre line or an axis that a dragged node is on
GUIDE_WIDTH = 2.0  # [px]
GUIDE_AREAS = 16  # [-] boxes that cover a guide line, as a single one would be the whole view
SNAP_RING_RADIUS = 11.0  # [px] around the place where a dragged node's focal point meets another
SNAP_DOT_RADIUS = 3.5  # [px] at the position of another node that a dragged one lines up with


class SceneOverlays:
    """What to draw over the waves, for both views: the outlines of a Project's Scene, and which
    node is selected. ``revision`` changes with everything that changes the picture."""

    def __init__(self, project: Project) -> None:
        self._project = project
        self._outlines: tuple[float, tuple[Outline, ...]] | None = None  # (pixel size [m], they)
        self._marks: tuple[FocalMark, ...] | None = None  # those that always show
        self._selected_marks: tuple[FocalMark, ...] | None = None
        self._light_marks: tuple[FocalMark, ...] | None = None
        self._order_rays: tuple[OrderRay, ...] | None = None
        self._overlaps: tuple[OverlapPlace, ...] | None = None
        self._contacts: tuple[Contact, ...] | None = None
        self.selection: NodePath | None = None
        self.dragging = False  # the selected node is drawn elsewhere, by a MovingOutline
        self.marks_elsewhere = False  # so are all focal marks, because a flat mirror is dragged
        self.visible = True
        self.revision = 0  # [-]
        self.build_count = 0  # [-] for tests: how often the outlines were made

    def show_project(self, project: Project) -> None:
        previous, self._project = self._project, project
        if project.scene is not previous.scene:  # a change of the Display settings keeps the Scene
            self._outlines = self._marks = self._selected_marks = None
            self._overlaps = self._contacts = self._order_rays = self._light_marks = None
            self.revision += 1

    def show_selection(self, selection: NodePath | None) -> None:
        if selection != self.selection:
            self.selection = selection
            self._selected_marks = self._order_rays = self._light_marks = None
            self.revision += 1

    def show_dragging(self, dragging: bool) -> None:
        if dragging != self.dragging:
            self.dragging = dragging
            self.revision += 1

    def show_marks_elsewhere(self, elsewhere: bool) -> None:
        if elsewhere != self.marks_elsewhere:
            self.marks_elsewhere = elsewhere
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
            scene = self._project.scene
            outlines = (*edge_outlines(scene), *scene_outlines(scene, pixel_size))
            self._outlines = (pixel_size, outlines)
            self.build_count += 1
        return self._outlines[1]

    def marks(self) -> tuple[FocalMark, ...]:
        """The focal marks of all Lenses and Curved Mirrors on no Optical Axis, and those of an
        Optical Axis or an element on one, if it is selected. A selected flat mirror has those on
        axes whose light it turns. Without those of a dragged node, which go with it."""
        if self.marks_elsewhere:
            return ()
        if self._marks is None:
            self._marks = scene_focal_marks(self._project.scene)
        if self._selected_marks is None:
            self._selected_marks = selected_focal_marks(
                self._project.scene, self.selection
            ) + reflected_focal_marks(self._project, self.selection)
        if self.dragging:
            return tuple(mark for mark in self._marks if mark.path != self.selection)
        return (*self._marks, *self._selected_marks)

    def light_marks(self) -> tuple[FocalMark, ...]:
        """The crosshairs of single wavelengths of the selected node, unless it is dragged."""
        if self.dragging:
            return ()
        if self._light_marks is None:
            self._light_marks = selected_wavelength_marks(self._project.scene, self.selection)
        return self._light_marks

    def order_rays(self) -> tuple[OrderRay, ...]:
        """The rays of the selected Diffraction grating, unless it is dragged."""
        if self.dragging:
            return ()
        if self._order_rays is None:
            self._order_rays = selected_order_rays(self._project.scene, self.selection)
        return self._order_rays

    def contacts(self) -> tuple[Contact, ...]:
        """Where neighbours on Optical Axes touch, but for an axis on which something is dragged."""
        if self._contacts is None:
            self._contacts = scene_contacts(self._project.scene)
        if self.dragging and self.selection is not None:
            dragged = replace(self.selection, attached_index=None)
            return tuple(
                contact
                for contact in self._contacts
                if replace(contact.path, attached_index=None) != dragged
            )
        return self._contacts

    def overlaps(self) -> tuple[OverlapPlace, ...]:
        """Where two elements of the present Scene overlap."""
        if self._overlaps is None:
            try:
                self._overlaps = overlap_places(self._project.scene)
            except (ArithmeticError, MemoryError):  # numbers near the largest there are
                self._overlaps = ()
        return self._overlaps

    def texts_at(self, x: float, y: float, pixel_size: float) -> tuple[str, ...]:
        """What the overlap icons, docking signs, focal marks and rays at a point [m] mean, a
        sentence for each, but only for the nearest ray. The zoom is in m per logical pixel."""
        if not self.visible:
            return ()

        def is_near(place_x: float, place_y: float, reach: float) -> bool:
            return max(abs(place_x - x), abs(place_y - y)) <= reach * pixel_size

        hit = [
            place for place in self.overlaps() if is_near(place.x, place.y, OVERLAP_ICON_SIZE / 2)
        ]
        signs = [
            contact.text()
            for contact, sign_x, sign_y in placed_signs(self.contacts(), pixel_size)
            if is_near(sign_x, sign_y, SIGN_LENGTH / 2)
        ]
        marks = [
            mark.text
            for marks, reach in (
                (self.marks(), MARK_REACH),
                (self.light_marks(), MARK_REACH * LIGHT_MARK_SIZE),
            )
            for mark in marks
            if is_near(mark.x, mark.y, reach)
        ]
        distances = {
            Line(np.array([ray.start, ray.end])).distance_to(x, y): ray.text
            for ray in self.order_rays()
            if math.dist(ray.start, (x, y)) >= RAY_ROOM * pixel_size
        }  # [m]
        nearest = min(distances, default=math.inf)
        rays = [distances[nearest]] if nearest <= RAY_REACH * pixel_size else []
        return (*overlap_texts(self._project, hit), *signs, *marks, *rays)

    def draw_handles(self, painter: QPainter, viewport: "Viewport") -> None:
        """Draw the handles that the selected node has in this view."""
        if self.dragging or self.selection is None:
            return
        view, pixel_size = viewport.rectangle(0.0), viewport.pixel_size  # [m]
        rotation, shape_handles = handles(self._project, self.selection, view, pixel_size)
        for handle in shape_handles:
            _draw_shape_handle(painter, viewport, handle)
        if rotation is not None:
            _draw_rotation_handle(painter, viewport, rotation)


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
        return self.all_to_pixels([points])[0]

    def all_to_pixels(self, lines: list[np.ndarray]) -> list[QPolygonF]:
        """``to_pixels`` for the points [m] of many lines, faster than one after the other."""
        if not lines:
            return []
        points = np.concatenate(lines)  # [m]
        x = (points[:, 0] - self.left) / self.pixel_size
        y = (self.top - points[:, 1]) / self.pixel_size
        corners = [QPointF(*point) for point in zip(x.tolist(), y.tolist(), strict=True)]
        ends = accumulate(len(line) for line in lines)
        return [
            QPolygonF(corners[end - len(line) : end]) for line, end in zip(lines, ends, strict=True)
        ]

    def bounds(self, points: np.ndarray, margin: float) -> QRect:
        """The box around points [m], widened by a margin [px], in whole pixels. It is cut off far
        outside the picture, as Qt's integers end where a deep zoom doesn't."""
        x = (points[:, 0] - self.left) / self.pixel_size
        y = (self.top - points[:, 1]) / self.pixel_size
        left, right = np.clip([x.min() - margin, x.max() + margin], -1e6, 1e6).tolist()
        top, bottom = np.clip([y.min() - margin, y.max() + margin], -1e6, 1e6).tolist()
        return QRectF(left, top, right - left, bottom - top).toAlignedRect()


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
        overlays = self._overlays
        selection = None if overlays.dragging else overlays.selection
        marks = overlays.marks()
        outlines = overlays.outlines(viewport.pixel_size)
        draw_order_rays(painter, overlays.order_rays(), viewport)
        draw_outlines(painter, outlines, viewport, selection, _group_colours(marks))
        draw_contacts(painter, overlays.contacts(), viewport)
        draw_focal_marks(painter, (*marks, *overlays.light_marks()), viewport, selection)
        _draw_overlap_icons(painter, viewport, overlays.overlaps())
        overlays.draw_handles(painter, viewport)
        painter.end()
        image.setDevicePixelRatio(1.0)  # from here on, only copied
        self._tiles = _tiles_in_use(image)
        self.draw_count += 1


def _place_in(picture: Viewport, view: Viewport) -> QPointF | None:
    """Where a view begins in a picture [px], rounded to the device's pixels, or None if the picture
    doesn't show all of it at the same scale."""
    if picture.pixel_ratio != view.pixel_ratio or not math.isclose(
        picture.pixel_size, view.pixel_size, rel_tol=1e-9
    ):
        return None
    ratio = view.pixel_ratio
    x = round((view.left - picture.left) / view.pixel_size * ratio) / ratio  # [px]
    y = round((picture.top - view.top) / view.pixel_size * ratio) / ratio  # [px]
    fits_x = 0 <= x <= picture.size[0] - view.size[0]
    fits_y = 0 <= y <= picture.size[1] - view.size[1]
    return QPointF(x, y) if fits_x and fits_y else None


class MovingOutline:
    """What is drawn while a node is dragged: its outline and its focal marks as they would become,
    the rays of a Diffraction grating, the handle that is dragged, if any, the outlines of what else
    moves on its Optical Axis, a guide line while the node is on the Scene's centre line or on an
    axis, what it has snapped to: a ring where focal points meet, and a line to a node with the same
    x or y, and the docking signs. One for both views."""

    def __init__(self) -> None:
        self._moving: tuple[NodePath, Placement, Scene] | None = None
        # (pixel size [m], those of the node, those of what moves with it)
        self._outlines: tuple[float, tuple[Outline, ...], tuple[Outline, ...]] | None = None
        self._marks: tuple[FocalMark, ...] = ()
        self._light_marks: tuple[FocalMark, ...] = ()
        self._order_rays: tuple[OrderRay, ...] = ()
        self._contacts: tuple[Contact, ...] = ()
        # what a grating looks like, with what each picture shows, and memory for more of them
        self._pictures: list[tuple[Viewport, QImage]] = []
        self._spare_images: list[QImage] = []
        self.picture_count = 0  # [-] for tests: how often such a picture was drawn

    def show(self, path: NodePath, placement: Placement, scene: Scene) -> None:
        """Draw a node, which needn't be in the Scene, at a placement."""
        self._moving = (path, placement, scene)
        self._outlines = None
        self._forget_pictures()
        wavelength = scene.design_wavelength  # [m]
        self._marks, self._contacts = placement.marks, placement.contacts
        if self._marks is None:
            self._marks = focal_marks(placement.node, path, wavelength)
        place = placement.axis_place
        self._light_marks = wavelength_marks(
            placement.node if place is None else place.axis,
            path,
            scene,
            placement.flat_sides,
            None if place is None else place.index,
        )
        self._order_rays = order_rays(placement.node, path, scene)
        if isinstance(placement.node, OpticalAxis):
            self._contacts = axis_contacts(placement.node, path, wavelength)

    def clear(self) -> None:
        self._moving = self._outlines = None
        self._marks = self._light_marks = self._contacts = self._order_rays = ()
        self._pictures.clear()
        self._spare_images.clear()

    def _forget_pictures(self) -> None:
        images = [image for _, image in self._pictures]
        self._spare_images = [*images, *self._spare_images][:VIEW_COUNT]
        self._pictures.clear()

    def _outlines_at(self, pixel_size: float) -> tuple[tuple[Outline, ...], tuple[Outline, ...]]:
        """The outlines of the node, and those of what moves with it."""
        path, placement, scene = self._moving
        if self._outlines is None or not math.isclose(
            self._outlines[0], pixel_size, rel_tol=ZOOM_TOLERANCE
        ):
            others = tuple(
                outline
                for other in placement.others
                for outline in node_outlines(other, path, pixel_size, scene)
            )
            outlines = node_outlines(placement.node, path, pixel_size, scene)
            self._outlines = (pixel_size, outlines, others)
        return self._outlines[1:]

    def _guide_line(self, pixel_size: float) -> np.ndarray | None:
        """The two ends [m] of the guide line, if there is one."""
        _, placement, scene = self._moving
        if placement.guide_axis is not None:
            return axis_line(placement.guide_axis, pixel_size, scene).points
        return _centre_line(scene) if placement.on_centre_line else None

    def _snap_lines(self) -> list[np.ndarray]:
        """From the position of every node that the dragged one lines up with to its own [m]."""
        _, placement, _ = self._moving
        pose = placement.node.pose
        return [
            np.array([snap.point, (pose.x, pose.y)])
            for snap in placement.snaps
            if snap.kind is Attraction.POSITION
        ]

    def _snap_rings(self) -> list[np.ndarray]:
        """Where the focal points of the dragged node meet others, or two axes cross [m]."""
        _, placement, _ = self._moving
        return [
            np.array([snap.point])
            for snap in placement.snaps
            if snap.kind in (Attraction.FOCAL_POINT, Attraction.CROSSING)
        ]

    def paint(self, painter: QPainter, viewport: Viewport) -> None:
        """The painter's coordinates are logical pixels from the viewport's top left corner."""
        if self._moving is None:
            return
        if not self._order_rays:
            self._draw(painter, viewport)
            return
        # A grating has many bars and rays: 100 slits in the light of three wavelengths take 5 ms,
        # and in both views that left no time for 60 Frames per second. So it is drawn once for
        # both. They may show the Scene half a pixel apart, and then the lines are off by that
        for shown, picture in self._pictures:
            corner = _place_in(shown, viewport)
            if corner is not None:
                painter.drawImage(-corner, picture)
                return
        if len(self._pictures) >= VIEW_COUNT:  # the views were moved or zoomed meanwhile
            self._forget_pictures()
        margin = PICTURE_MARGIN * viewport.pixel_size  # [m]
        width, height = viewport.size
        wider = replace(
            viewport,
            left=viewport.left - margin,
            top=viewport.top + margin,
            size=(width + 2 * PICTURE_MARGIN, height + 2 * PICTURE_MARGIN),
        )
        picture = self._picture(wider)
        self._pictures.append((wider, picture))
        painter.drawImage(QPointF(-PICTURE_MARGIN, -PICTURE_MARGIN), picture)

    def _picture(self, viewport: Viewport) -> QImage:
        """What ``_draw`` draws, on a transparent ground."""
        ratio = viewport.pixel_ratio
        size = QSize(*(round(length * ratio) for length in viewport.size))  # [px] device pixels
        # new memory takes longer to fill than to draw in
        image = self._spare_images.pop() if self._spare_images else QImage()
        if image.size() != size:
            image = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(ratio)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self._draw(painter, viewport)
        painter.end()
        self.picture_count += 1
        return image

    def _draw(self, painter: QPainter, viewport: Viewport) -> None:
        path, placement, _ = self._moving
        draw_order_rays(painter, self._order_rays, viewport)
        guide = self._guide_line(viewport.pixel_size)
        for points in ([] if guide is None else [guide]) + self._snap_lines():
            line = viewport.to_pixels(points)
            for colour, width in (
                (HALO_COLOUR, GUIDE_WIDTH + 2 * HALO_WIDTH),
                (GUIDE_COLOUR, GUIDE_WIDTH),
            ):
                painter.setPen(QPen(colour, width))
                painter.drawPolyline(line)
        outlines, others = self._outlines_at(viewport.pixel_size)
        draw_outlines(painter, others, viewport)
        draw_outlines(painter, outlines, viewport, path, _group_colours(self._marks))
        draw_contacts(painter, self._contacts, viewport)
        draw_focal_marks(painter, (*self._marks, *self._light_marks), viewport, path)
        for points in self._snap_lines():
            _draw_snap_dot(painter, viewport.to_pixels(points)[0])
        for points in self._snap_rings():
            _draw_snap_ring(painter, viewport.to_pixels(points)[0])
        if placement.shape_handle is not None:
            _draw_shape_handle(painter, viewport, placement.shape_handle)
        if placement.rotation_handle is not None:
            _draw_rotation_handle(painter, viewport, placement.rotation_handle)

    def areas(self, viewport: Viewport) -> list[QRect]:
        """The parts of a view [px] that ``paint`` draws in."""
        if self._moving is None:
            return []
        everything = QRect(0, 0, *viewport.size)
        if self._order_rays:
            # They cross all of it. Painting only in boxes along them (16 per ray) made a drag
            # uneven: up to 43 ms between two Frames instead of 18 (95th percentile)
            return [everything]
        _, placement, _ = self._moving
        outlines, others = self._outlines_at(viewport.pixel_size)
        groups = [np.concatenate([line.points for each in outlines for line in each.lines])]
        groups += [np.concatenate([line.points for line in each.lines]) for each in others]
        guide = self._guide_line(viewport.pixel_size)
        for line in ([] if guide is None else [guide]) + self._snap_lines():
            points = np.linspace(*line, GUIDE_AREAS + 1)
            groups += [points[index : index + 2] for index in range(GUIDE_AREAS)]
        groups += self._snap_rings()
        if placement.shape_handle is not None:
            handle = placement.shape_handle
            groups.append(np.array([(handle.x, handle.y), handle.foot]))
        if placement.rotation_handle is not None:
            groups.append(np.array([placement.rotation_handle]))
        areas = [viewport.bounds(points, MOVING_MARGIN) & everything for points in groups]
        marks = (*self._marks, *self._light_marks)
        for mark in _marks_in(marks, viewport):
            areas.append(viewport.bounds(np.array([(mark.x, mark.y)]), MARK_MARGIN) & everything)
        for label in _labels(marks, viewport):
            areas.append(label.area.toAlignedRect() & everything)
        for _, x, y in placed_signs(self._contacts, viewport.pixel_size):
            areas.append(viewport.bounds(np.array([(x, y)]), SIGN_MARGIN) & everything)
        return areas


class MovingEdges:
    """What is drawn while Edges of the Scene are dragged: all four as they would become, and the
    nodes if they move, too. One for both views, with the methods of ``MovingOutline``."""

    def __init__(self) -> None:
        self._moving: tuple[EdgeDrag, Edit] | None = None
        self._outlines: tuple[float, tuple[Outline, ...]] | None = None  # (pixel size [m], they)

    def show(self, drag: EdgeDrag, edit: Edit) -> None:
        """Draw the Scene as an Edit of the drag would leave it."""
        self._moving, self._outlines = (drag, edit), None

    def clear(self) -> None:
        self._moving = self._outlines = None

    def _outlines_at(self, pixel_size: float) -> tuple[Outline, ...]:
        if self._outlines is None or not math.isclose(
            self._outlines[0], pixel_size, rel_tol=ZOOM_TOLERANCE
        ):
            drag, edit = self._moving
            self._outlines = (pixel_size, drag.outlines(edit, pixel_size))
        return self._outlines[1]

    def paint(self, painter: QPainter, viewport: Viewport) -> None:
        """The painter's coordinates are logical pixels from the viewport's top left corner."""
        if self._moving is not None:
            draw_outlines(painter, self._outlines_at(viewport.pixel_size), viewport, SCENE_PATH)

    def areas(self, viewport: Viewport) -> list[QRect]:
        """The parts of a view [px] that ``paint`` draws in."""
        if self._moving is None:
            return []
        everything = QRect(0, 0, *viewport.size)
        areas = [
            viewport.bounds(np.concatenate([line.points for line in outline.lines]), MOVING_MARGIN)
            & everything
            for outline in self._outlines_at(viewport.pixel_size)
        ]
        return [area for area in areas if not area.isEmpty()]


def probe_colour(index: int) -> QColor:
    """The colour of a Probe, from its place among the Scene's Probes."""
    return PROBE_COLOURS[index % len(PROBE_COLOURS)]


def _centre_line(scene: Scene) -> np.ndarray:
    """The two ends [m] of the Scene's horizontal centre line."""
    return np.array([(0.0, scene.height / 2), (scene.width, scene.height / 2)])


def _marks_in(marks: tuple[FocalMark, ...], viewport: Viewport) -> list[FocalMark]:
    """The marks that a picture shows. A weak Lens has its Focal point far outside."""
    x_min, y_min, x_max, y_max = viewport.rectangle(MARK_MARGIN)  # [m]
    return [mark for mark in marks if x_min <= mark.x <= x_max and y_min <= mark.y <= y_max]


def _crosshair(centre: QPointF, angle: float, size: float, dashed: bool) -> QPainterPath:
    """Four arms around a point [px], along and across an axis at an angle [rad]. ``size`` is a
    factor [-]."""
    begin, end = CROSSHAIR_GAP * size, (CROSSHAIR_GAP + CROSSHAIR_ARM) * size  # [px]
    dash = VIRTUAL_DASH * size  # [px]
    pieces = ((begin, begin + dash), (end - dash, end)) if dashed else ((begin, end),)
    path = QPainterPath()
    for quarter in range(4):
        direction = angle + quarter * math.pi / 2  # [rad] counter-clockwise, with y down
        along = QPointF(math.cos(direction), -math.sin(direction))  # [-]
        for start, stop in pieces:
            path.moveTo(centre + start * along)
            path.lineTo(centre + stop * along)
    return path


def _mark_colour(mark: FocalMark) -> QColor:
    """Paler for a virtual one, unless it has the colour of its light."""
    if mark.wavelength is not None:
        return QColor(line_colour(mark.colour))
    virtual = mark.kind is MarkKind.VIRTUAL_FOCAL_POINT
    if mark.group is None:
        return VIRTUAL_MARK_COLOUR if virtual else MARK_COLOUR
    colour = _group_colour(mark.group)
    if not virtual:
        return colour
    return QColor(*((2 * part + 160) // 3 for part in colour.toTuple()[:3]))


def _group_colour(number: int) -> QColor:
    return GROUP_COLOURS[number % len(GROUP_COLOURS)]


def _group_colours(marks: tuple[FocalMark, ...]) -> dict[NodePath, QColor]:
    """The colours for the outlines of the elements on an Optical Axis that has these marks."""
    return {
        NodePath(mark.path.group, mark.path.index, member): _group_colour(mark.group)
        for mark in marks
        for member in mark.members
    }


@dataclass(frozen=True)
class _Label:
    """The name beside a focal mark."""

    text: str
    colour: QColor
    box: QRectF  # [px]
    line: tuple[QPointF, QPointF] | None  # [px] to a mark that is further away

    @property
    def area(self) -> QRectF:
        """All that it covers [px]."""
        if self.line is None:
            return self.box.adjusted(-1, -1, 1, 1)
        return self.box.united(QRectF(*self.line).normalized()).adjusted(-3, -3, 3, 3)


def _label_font() -> QFont:
    font = QFont()
    font.setPixelSize(LABEL_FONT_SIZE)
    return font


@lru_cache(maxsize=256)
def _label_text(text: str) -> tuple[str, float]:
    """A text as it fits into a label, and its width [px]."""
    metrics = QFontMetricsF(_label_font())
    text = metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, LABEL_LONGEST)
    return text, metrics.horizontalAdvance(text)


def _labels(marks: tuple[FocalMark, ...], viewport: Viewport) -> list[_Label]:
    """The names beside those marks in a picture that have one, all of them inside it. None covers
    another one or a mark, and a name for which there is no room is left out."""
    shown = _marks_in(marks, viewport)
    picture = QRectF(0, 0, *viewport.size)
    named = sorted((mark for mark in shown if mark.label), key=lambda mark: (mark.x, mark.y))
    if not named:
        return []
    half = CROSSHAIR_GAP + CROSSHAIR_ARM  # [px]
    centres = {id(mark): viewport.to_pixels(np.array([(mark.x, mark.y)]))[0] for mark in shown}
    taken = [
        QRectF(centre.x() - half, centre.y() - half, 2 * half, 2 * half)
        for centre in centres.values()
    ]
    labels = []
    for mark in named:
        centre = centres[id(mark)]
        if not picture.contains(centre):
            continue
        text, text_width = _label_text(mark.label)
        width = text_width + 2 * LABEL_MARGIN  # [px]
        for row in range(2 * LABEL_ROWS):  # above, below, further above, ...
            distance = LABEL_DISTANCE + (row // 2) * (LABEL_HEIGHT + 2)  # [px]
            side = -1 if row % 2 == 0 else 1  # [-] y points down
            top = centre.y() + side * distance - (LABEL_HEIGHT if side < 0 else 0)  # [px]
            left = min(max(centre.x() - width / 2, 2.0), picture.width() - width - 2)  # [px]
            box = QRectF(left, top, width, LABEL_HEIGHT)
            if not any(box.intersects(other) for other in taken):
                break
        else:
            continue
        line = None
        if row >= 2:
            near = centre + QPointF(0, side * (half + 2))
            line = (near, centre + QPointF(0, side * distance))
        taken.append(box)
        colour = PINK_LABEL_COLOUR if mark.group is None else _mark_colour(mark)
        labels.append(_Label(text, colour, box, line))
    return labels


def _draw_labels(painter: QPainter, labels: list[_Label]) -> None:
    painter.save()
    painter.setFont(_label_font())
    for label in labels:
        if label.line is not None:
            for colour, width in ((HALO_COLOUR, 1 + 2 * HALO_WIDTH), (label.colour, 1.0)):
                painter.setPen(QPen(colour, width))
                painter.drawLine(*label.line)
        background = QPainterPath()
        background.addRoundedRect(label.box, 3, 3)
        painter.fillPath(background, LABEL_FILL)
        painter.setPen(label.colour)
        painter.drawText(label.box, Qt.AlignmentFlag.AlignCenter, label.text)
    painter.restore()


def draw_contacts(painter: QPainter, contacts: tuple[Contact, ...], viewport: Viewport) -> None:
    """Draw the docking signs. The painter's coordinates are those of ``draw_outlines``."""
    x_min, y_min, x_max, y_max = viewport.rectangle(SIGN_MARGIN)  # [m]
    signs = placed_signs(contacts, viewport.pixel_size)
    for contact, x, y in sorted(signs, key=lambda sign: sign[0].is_new):
        if x_min <= x <= x_max and y_min <= y <= y_max:
            (centre,) = viewport.to_pixels(np.array([(x, y)]))  # [px]
            _draw_sign(painter, centre, contact)


def _draw_sign(painter: QPainter, centre: QPointF, contact: Contact) -> None:
    """An equals sign, an unequal sign or a cross at a place in the picture [px]. The bars cross the
    edge, so they are parallel to the axis."""
    along = QPointF(math.cos(contact.angle), -math.sin(contact.angle))  # [-] with y down
    across = QPointF(-along.y(), along.x())  # [-]
    size = SIGN_GROWTH if contact.is_new else 1.0  # [-]
    half, beside = SIGN_LENGTH / 2 * size, SIGN_SPACING / 2 * size  # [px]
    sign = QPainterPath()
    if contact.kind is ContactKind.OVERLAPPING:
        for direction in (along + across, along - across):
            sign.moveTo(centre - 0.8 * half * direction)
            sign.lineTo(centre + 0.8 * half * direction)
    else:
        for shift in (-beside * across, beside * across):
            sign.moveTo(centre + shift - half * along)
            sign.lineTo(centre + shift + half * along)
        if contact.kind is ContactKind.MISMATCHED:
            slash = 0.55 * half * along - 1.05 * half * across  # [px]
            sign.moveTo(centre - slash)
            sign.lineTo(centre + slash)
    colour = SIGN_COLOUR
    if contact.is_new:
        colour = GUIDE_COLOUR if contact.kind is ContactKind.CEMENTED else REFUSED_COLOUR
        disc = QPainterPath()
        disc.addEllipse(centre, SIGN_DISC_RADIUS, SIGN_DISC_RADIUS)
        painter.fillPath(disc, HALO_COLOUR)
    width = SIGN_WIDTH * size  # [px]
    for shade, reach in ((HALO_COLOUR, width + 2 * HALO_WIDTH), (colour, width)):
        pen = _pen(shade, reach)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.strokePath(sign, pen)


def draw_focal_marks(
    painter: QPainter,
    marks: tuple[FocalMark, ...],
    viewport: Viewport,
    selection: NodePath | None = None,
) -> None:
    """Draw crosshairs and dots with their halos, those of the selected node on top and larger, and
    then the names. A dot comes above a crosshair, and those of single wavelengths come last. The
    painter's coordinates are those of ``draw_outlines``."""
    shown = _marks_in(marks, viewport)
    shown.sort(
        key=lambda mark: (
            mark.wavelength is not None,
            mark.path == selection,
            mark.kind is MarkKind.EXPECTED_FOCUS,
        )
    )
    for mark in shown:
        (centre,) = viewport.to_pixels(np.array([(mark.x, mark.y)]))  # [px]
        is_selected = mark.path == selection and mark.group is None
        size = SELECTED_MARK_GROWTH if is_selected else 1.0  # [-]
        if mark.wavelength is not None:
            size = LIGHT_MARK_SIZE
        mark_colour = _mark_colour(mark)
        if mark.kind is MarkKind.EXPECTED_FOCUS:
            radius = FOCUS_DOT_RADIUS * size  # [px]
            for colour, reach in ((MARK_HALO_COLOUR, radius + HALO_WIDTH), (mark_colour, radius)):
                dot = QPainterPath()
                dot.addEllipse(centre, reach, reach)
                painter.fillPath(dot, colour)
            continue
        virtual = mark.kind is MarkKind.VIRTUAL_FOCAL_POINT
        arms = _crosshair(centre, mark.angle, size, dashed=virtual)
        for colour, width in (
            (MARK_HALO_COLOUR, MARK_LINE_WIDTH + 2 * HALO_WIDTH),
            (mark_colour, MARK_LINE_WIDTH),
        ):
            pen = _pen(colour, width)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            painter.strokePath(arms, pen)
    _draw_labels(painter, _labels(marks, viewport))


def draw_order_rays(painter: QPainter, rays: tuple[OrderRay, ...], viewport: Viewport) -> None:
    """Draw the rays of a Diffraction grating's orders. The painter's coordinates are those of
    ``draw_outlines``."""
    # Not as one path: Qt looks for every crossing in it, which took 24 ms for 42 rays that all
    # meet in one point
    segments: dict[str, list[QLineF]] = {}  # [px] by colour
    points, colours = [], []  # [m] both ends of what the picture shows of each ray
    for ray in rays:
        line = Line(np.array([ray.start, ray.end]))
        for piece in pieces_within(line, viewport.rectangle(CLIP_MARGIN)):
            points.append(piece.points)
            colours.append(ray.colour)
    for colour, polygon in zip(colours, viewport.all_to_pixels(points), strict=True):
        segments.setdefault(colour, []).append(QLineF(polygon.at(0), polygon.at(1)))
    halos = [segment for of_a_colour in segments.values() for segment in of_a_colour]
    drawn = [(RAY_HALO_COLOUR, RAY_WIDTH + 2 * HALO_WIDTH, halos)]
    for name, of_a_colour in segments.items():
        colour = QColor(line_colour(name))
        colour.setAlpha(RAY_OPACITY)
        drawn.append((colour, RAY_WIDTH, of_a_colour))
    for colour, width, segments_of_it in drawn:
        pen = _pen(colour, width)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        painter.drawLines(segments_of_it)


def _draw_overlap_icons(
    painter: QPainter, viewport: Viewport, overlaps: tuple[OverlapPlace, ...]
) -> None:
    """A warning triangle at every overlap that the picture shows. Drawn by hand: loading the font
    that has such a character takes 0.16 s."""
    half = OVERLAP_ICON_SIZE / 2  # [px]
    x_min, y_min, x_max, y_max = viewport.rectangle(OVERLAP_ICON_SIZE)  # [m]
    for place in overlaps:
        if not (x_min <= place.x <= x_max and y_min <= place.y <= y_max):
            continue
        (centre,) = viewport.to_pixels(np.array([(place.x, place.y)]))  # [px]
        triangle = QPainterPath()
        corners = [QPointF(0.0, -half), QPointF(half, half), QPointF(-half, half)]  # [px]
        triangle.addPolygon(QPolygonF([centre + corner for corner in corners]))
        triangle.closeSubpath()
        for colour, width in ((HALO_COLOUR, 2 + 2 * HALO_WIDTH), (OVERLAP_COLOUR, 2.0)):
            pen = _pen(colour, width)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.strokePath(triangle, pen)
        painter.fillPath(triangle, OVERLAP_COLOUR)
        sign = QPainterPath(centre + QPointF(0.0, -0.35 * half))
        sign.lineTo(centre + QPointF(0.0, 0.3 * half))
        painter.strokePath(sign, _pen(OVERLAP_SIGN_COLOUR, 2.0))
        dot = QPainterPath()
        dot.addEllipse(centre + QPointF(0.0, 0.7 * half), 1.2, 1.2)
        painter.fillPath(dot, OVERLAP_SIGN_COLOUR)


def _draw_snap_dot(painter: QPainter, centre: QPointF) -> None:
    """At a place in the picture [px]: the node here is what a dragged one lines up with."""
    for colour, radius in (
        (HALO_COLOUR, SNAP_DOT_RADIUS + HALO_WIDTH),
        (GUIDE_COLOUR, SNAP_DOT_RADIUS),
    ):
        dot = QPainterPath()
        dot.addEllipse(centre, radius, radius)
        painter.fillPath(dot, colour)


def _draw_snap_ring(painter: QPainter, centre: QPointF) -> None:
    """At a place in the picture [px]: focal points meet here."""
    ring = QPainterPath()
    ring.addEllipse(centre, SNAP_RING_RADIUS, SNAP_RING_RADIUS)
    painter.strokePath(ring, _pen(HALO_COLOUR, GUIDE_WIDTH + 2 * HALO_WIDTH))
    painter.strokePath(ring, _pen(GUIDE_COLOUR, GUIDE_WIDTH))


def _draw_rotation_handle(
    painter: QPainter, viewport: Viewport, position: tuple[float, float]
) -> None:
    """An arrow bent into a circle around a position [m]."""
    (centre,) = viewport.to_pixels(np.array([position]))  # [px]
    disc = QPainterPath()
    disc.addEllipse(centre, ROTATION_HANDLE_RADIUS, ROTATION_HANDLE_RADIUS)
    painter.fillPath(disc, HALO_COLOUR)
    radius = ARROW_RADIUS  # [px]
    ring = QRectF(centre.x() - radius, centre.y() - radius, 2 * radius, 2 * radius)
    shaft = QPainterPath()
    shaft.arcMoveTo(ring, ARROW_START)
    shaft.arcTo(ring, ARROW_START, ARROW_SPAN)
    pen = _pen(HANDLE_COLOUR, LINE_WIDTH)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    painter.strokePath(shaft, pen)
    end = math.radians(ARROW_START + ARROW_SPAN)  # [rad] counter-clockwise, with y down
    outwards = QPointF(math.cos(end), -math.sin(end))  # [-]
    onwards = QPointF(-math.sin(end), -math.cos(end))  # [-] along the circle
    neck = centre + radius * outwards  # [px]
    half_width = ARROW_HEAD / 2 * outwards  # [px]
    head = QPainterPath()
    head.addPolygon(QPolygonF([neck + half_width, neck + ARROW_HEAD * onwards, neck - half_width]))
    painter.fillPath(head, HANDLE_COLOUR)


def _draw_shape_handle(painter: QPainter, viewport: Viewport, handle: ShapeHandle) -> None:
    """A small square that turns with the node, or a round one on a surface to bend. A handle
    beside its node has a line to it."""
    centre, foot = viewport.to_pixels(np.array([(handle.x, handle.y), handle.foot]))  # [px]
    if handle.gap:
        stem = QPainterPath(foot)
        stem.lineTo(centre)
        for colour, width in (
            (HALO_COLOUR, LINE_WIDTH + 2 * HALO_WIDTH),
            (HANDLE_COLOUR, LINE_WIDTH),
        ):
            pen = _pen(colour, width)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)  # it ends at the node's outline
            painter.strokePath(stem, pen)
    shape = QPainterPath()
    if handle.bends:
        shape.addEllipse(centre, BENDING_HANDLE_RADIUS, BENDING_HANDLE_RADIUS)
    else:
        x, y = handle.direction or (1.0, 0.0)  # [-] y up
        along = SIZE_HANDLE_WIDTH / 2 * QPointF(x, -y)  # [px]
        across = SIZE_HANDLE_WIDTH / 2 * QPointF(y, x)  # [px]
        corners = (along + across, along - across, -along - across, -along + across)
        shape.addPolygon(QPolygonF([centre + corner for corner in corners]))
        shape.closeSubpath()
    painter.strokePath(shape, _pen(HALO_COLOUR, 2 * HALO_WIDTH))
    painter.fillPath(shape, HANDLE_COLOUR)


@dataclass(frozen=True)
class _Paths:
    """An Outline as a painter needs it."""

    style: OverlayStyle
    line_colour: QColor  # as long as it is on
    switched_off: bool
    lines: tuple[QPainterPath, ...]  # the visible parts
    dash_starts: tuple[float, ...]  # [px] of each part along its line: dashes stay while panning
    closed: tuple[bool, ...]  # whether each part is a whole outline, which touches no other part
    filled: QPainterPath

    @property
    def dashes(self) -> tuple[float, float] | None:
        """Line and gap [px], or None for a solid line."""
        if self.switched_off:
            return SWITCHED_OFF_DASHES
        return DASHES if self.style is OverlayStyle.OPTICAL_AXIS else None

    def strokes(self, with_filled: bool = False) -> Iterator[QPainterPath]:
        """What to stroke for solid lines. Parts that may touch are joined: a halo that is stroked
        at once is equally dark where they meet. But for the bars of a Diffraction grating, one
        after the other is three times faster."""
        touching = QPainterPath(self.filled) if with_filled else QPainterPath()
        for path, closed in zip(self.lines, self.closed, strict=True):
            if closed:
                yield path
            else:
                touching.addPath(path)
        yield touching

    @property
    def colour(self) -> QColor:
        if not self.switched_off:
            return self.line_colour
        return QColor(*((part + PALE_GREY) // 2 for part in self.line_colour.toTuple()[:3]))


def _paths(outline: Outline, viewport: Viewport, colour: QColor | None = None) -> _Paths:
    """``colour``: instead of that of its style."""
    lines, dash_starts, filled = [], [], QPainterPath()
    for line in outline.lines:
        if line.filled:  # as small as a dot, so there is nothing to cut off
            filled.addPolygon(viewport.to_pixels(line.points))
            filled.closeSubpath()
    solid = [line for line in outline.lines if not line.filled]
    pieces = all_pieces_within(solid, viewport.rectangle(CLIP_MARGIN))
    polygons = viewport.all_to_pixels([piece.points for piece in pieces])
    for piece, polygon in zip(pieces, polygons, strict=True):
        path = QPainterPath()
        path.addPolygon(polygon)
        if piece.closed:
            path.closeSubpath()
        lines.append(path)
        dash_starts.append(piece.start / viewport.pixel_size)
    colour = colour or LINE_COLOURS[outline.style]
    if outline.style is OverlayStyle.PROBE:
        colour = probe_colour(outline.path.index)
    return _Paths(
        style=outline.style,
        line_colour=colour,
        switched_off=outline.switched_off,
        lines=tuple(lines),
        dash_starts=tuple(dash_starts),
        closed=tuple(piece.closed for piece in pieces),
        filled=filled,
    )


def _pen(colour: QColor, width: float) -> QPen:
    line, cap, join = Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin
    return QPen(colour, width, line, cap, join)


def draw_outlines(
    painter: QPainter,
    outlines: tuple[Outline, ...],
    viewport: Viewport,
    selection: NodePath | None = None,
    colours: dict[NodePath, QColor] | None = None,
) -> None:
    """Draw outlines with their halos, those of the selected node on top and thicker. ``colours``
    has those of nodes that don't have the colour of their style.

    The painter's coordinates are logical pixels from the viewport's top left corner."""
    for selected in (False, True):
        group = [
            _paths(outline, viewport, (colours or {}).get(outline.path))
            for outline in outlines
            if (outline.path == selection) is selected
        ]
        widths = [_line_width(paths.style, selected) for paths in group]  # [px]
        for paths, width in zip(group, widths, strict=True):
            halo = _pen(HALO_COLOUR, width + 2 * HALO_WIDTH)
            if paths.switched_off:
                painter.strokePath(paths.filled, halo)
                _stroke_dashed(painter, paths, halo)
            else:
                for path in paths.strokes(with_filled=True):
                    painter.strokePath(path, halo)
        for paths, width in zip(group, widths, strict=True):
            pen = _pen(paths.colour, width)
            if not paths.switched_off:
                painter.fillPath(paths.filled, pen.color())
            painter.strokePath(paths.filled, pen)
            if paths.dashes is None:
                for path in paths.strokes():
                    painter.strokePath(path, pen)
            else:
                _stroke_dashed(painter, paths, pen)


def _stroke_dashed(painter: QPainter, paths: _Paths, pen: QPen) -> None:
    """Draw the lines of an outline with its dashes."""
    dashes, width = paths.dashes, pen.widthF()  # [px]
    pen = QPen(pen)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    pen.setDashPattern([length / width for length in dashes])  # a pen counts them in its widths
    for path, start in zip(paths.lines, paths.dash_starts, strict=True):
        pen.setDashOffset(start % sum(dashes) / width)
        painter.strokePath(path, pen)


def _line_width(style: OverlayStyle, selected: bool) -> float:
    """The width [px] of a line, without its halo."""
    single = style in (OverlayStyle.SOURCE, OverlayStyle.PROBE)
    return (SINGLE_LINE_WIDTH if single else LINE_WIDTH) + SELECTED_EXTRA_WIDTH * selected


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
