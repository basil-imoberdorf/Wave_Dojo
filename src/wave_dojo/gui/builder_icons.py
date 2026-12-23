"""The small pictures of the Builder's items, drawn in code (SPEC §6).

They show what an item does to light that comes from the left, where a new Source sends it: rays
through a Lens meet or spread, and so do those that a mirror sends back. The two items with a conic
surface have more rays, which all meet in one point, as they really do. A Diffraction grating splits
one ray into three. The outlines come from the
model and ``raster/geometry.py``, like those in the views, but far more curved than the real items,
whose surfaces look almost flat at this size. A Probe is shown with the curve that it gives, and an
Optical Axis with two Lenses on it. The colours are those of the Scene overlays.

Lengths are in icon units: an icon is ``HEIGHT`` units high, and (0, 0) is its middle, with y up.
"""

import math

import numpy as np
from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

from wave_dojo.app import BuilderItem, OverlayStyle
from wave_dojo.gui.overlays import LINE_COLOURS
from wave_dojo.model import (
    BasicShape,
    Circle,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    Ellipse,
    Lens,
    Polygon,
    Rectangle,
    ReflectiveMaterial,
    surface_sag,
)
from wave_dojo.raster.geometry import PlacedElement, outlines

ICON_SIZE = QSize(76, 46)  # [px] logical
HEIGHT = 2.0  # [units]
LINE_WIDTH = 1.5  # [px]
RAY_WIDTH = 1.2  # [px]
CURVE_TOLERANCE = 0.002  # [units]

GLASS_LINE = LINE_COLOURS[OverlayStyle.TRANSPARENT]
GLASS_FILL = QColor(150, 185, 215, 120)
MIRROR = LINE_COLOURS[OverlayStyle.REFLECTIVE]
LIGHT = LINE_COLOURS[OverlayStyle.SOURCE]
PROBE = LINE_COLOURS[OverlayStyle.PROBE]
AXIS = LINE_COLOURS[OverlayStyle.OPTICAL_AXIS]
RAY = QColor(LIGHT.red(), LIGHT.green(), LIGHT.blue(), 190)

_GLASS = CustomIndexMaterial(refractive_index=1.5)
_APERTURE = 1.8  # [units] of Lenses and mirrors
_RAY_HEIGHTS = (0.5, -0.5)  # [units] above the axis
_MANY_RAY_HEIGHTS = (0.75, 0.4, -0.4, -0.75)  # [units] where all rays meet in one point
_START, _END = -1.6, 1.6  # [units] where the rays begin and end
_FOCUS = 1.45  # [units] behind a Lens, where the rays meet
_MIRROR_X = 0.55  # [units] so that there is room for the light in front of it
_REFLECTED = {-1.0: 1.25, 1.0: 0.72}  # [units] along x, of a ray from a concave or convex mirror
_GRATING_X = -0.35  # [units] so that there is room for the light behind it
_ORDER_ANGLE = math.radians(38)  # [rad] about that of a new Diffraction grating
_ORDER_LENGTH = 1.45  # [units]
_BEAM_HALF_WIDTHS = {BuilderItem.LINE_SOURCE: 0.85, BuilderItem.GAUSSIAN_BEAM: 0.5}  # [units]


def _lens(radius_1: float, radius_2: float, thickness: float, conic_2: float = 0.0) -> Lens:
    return Lens(
        radius_1=radius_1,
        radius_2=radius_2,
        conic_2=conic_2,
        centre_thickness=thickness,
        clear_aperture=_APERTURE,
        material=_GLASS,
    )


_ELEMENTS: dict[BuilderItem, PlacedElement] = {  # all in units
    BuilderItem.BICONVEX_LENS: _lens(1.25, -1.25, 0.85),
    BuilderItem.PLANO_CONVEX_LENS: _lens(1.05, math.inf, 0.65),
    BuilderItem.BICONCAVE_LENS: _lens(-1.25, 1.25, 0.18),
    BuilderItem.PLANO_CONCAVE_LENS: _lens(-1.05, math.inf, 0.18),
    BuilderItem.MENISCUS_LENS: _lens(1.0, 1.8, 0.45),
    BuilderItem.ASPHERIC_LENS: _lens(math.inf, -0.55, 0.62, conic_2=-(1.5**2)),
    BuilderItem.CONCAVE_MIRROR: CurvedMirror(radius=-1.5, clear_aperture=_APERTURE, thickness=0.14),
    BuilderItem.CONVEX_MIRROR: CurvedMirror(radius=2.2, clear_aperture=_APERTURE, thickness=0.14),
    BuilderItem.PARABOLIC_MIRROR: CurvedMirror(
        radius=-1.5, conic=-1.0, clear_aperture=_APERTURE, thickness=0.14
    ),
    BuilderItem.RECTANGLE: BasicShape(geometry=Rectangle(width=0.7, height=1.6), material=_GLASS),
    BuilderItem.CIRCLE: BasicShape(geometry=Circle(radius=0.75), material=_GLASS),
    BuilderItem.ELLIPSE: BasicShape(
        geometry=Ellipse(semi_axis_x=0.45, semi_axis_y=0.85), material=_GLASS
    ),
    BuilderItem.POLYGON: BasicShape(
        geometry=Polygon(vertices=((-0.9, -0.7), (0.9, -0.7), (0.0, 0.86))), material=_GLASS
    ),
    BuilderItem.DIFFRACTION_GRATING: BasicShape(
        geometry=DiffractionGrating(spacing=0.4, slit_width=0.2, slit_count=4, thickness=0.14),
        material=ReflectiveMaterial(),
    ),
}
_CONVERGING = (
    BuilderItem.BICONVEX_LENS,
    BuilderItem.PLANO_CONVEX_LENS,
    BuilderItem.MENISCUS_LENS,
)


def builder_icon(item: BuilderItem, pixel_ratio: float) -> QIcon:
    """The picture of an item.

    Args:
        item: which one.
        pixel_ratio: device pixels per logical pixel of the screen [-].
    """
    pixmap = QPixmap(ICON_SIZE * pixel_ratio)
    pixmap.setDevicePixelRatio(pixel_ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(ICON_SIZE.width() / 2, ICON_SIZE.height() / 2)
    unit = ICON_SIZE.height() / HEIGHT  # [px]
    painter.scale(unit, -unit)
    match _ELEMENTS.get(item):
        case Lens() as lens if item is BuilderItem.ASPHERIC_LENS:
            _draw_aspheric_lens(painter, lens)
        case Lens() as lens:
            _draw_lens(painter, lens, item in _CONVERGING)
        case CurvedMirror() as mirror:
            _draw_mirror(painter, mirror)
        case BasicShape(geometry=DiffractionGrating()) as grating:
            _draw_grating(painter, grating)
        case BasicShape() as shape:
            _draw_outline(painter, shape, GLASS_LINE, GLASS_FILL)
        case None if item is BuilderItem.PROBE:
            _draw_probe(painter)
        case None if item is BuilderItem.OPTICAL_AXIS:
            _draw_axis(painter)
        case None:
            _draw_source(painter, item)
    painter.end()
    return QIcon(pixmap)


def _pen(colour: QColor, width: float) -> QPen:
    """A pen of a width [px], whatever the painter's scale."""
    pen = QPen(colour, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
    pen.setCosmetic(True)
    return pen


def _draw_line(painter: QPainter, *points: tuple[float, float]) -> None:
    painter.drawPolyline(QPolygonF([QPointF(*point) for point in points]))


def _draw_arrow_head(
    painter: QPainter, tip: tuple[float, float], direction: float, size: float = 0.22
) -> None:
    """A filled triangle in the pen's colour that points along a direction [rad]."""
    corners = [
        QPointF(
            tip[0] - size * math.cos(direction + side), tip[1] - size * math.sin(direction + side)
        )
        for side in (0.5, -0.5)
    ]
    painter.setBrush(QBrush(painter.pen().color()))
    painter.drawPolygon(QPolygonF([QPointF(*tip), *corners]))
    painter.setBrush(Qt.BrushStyle.NoBrush)


def _draw_outline(
    painter: QPainter, element: PlacedElement, line: QColor, fill: QColor, shift: float = 0.0
) -> None:
    """An element, shifted along x."""
    painter.setPen(_pen(line, LINE_WIDTH))
    painter.setBrush(fill)
    for x, y in outlines(element, CURVE_TOLERANCE):
        points = np.column_stack([x + shift, y]).tolist()
        painter.drawPolygon(QPolygonF([QPointF(*point) for point in points]))
    painter.setBrush(Qt.BrushStyle.NoBrush)


def _draw_lens(painter: QPainter, lens: Lens, converging: bool) -> None:
    """Parallel rays bend once, in the middle of the Lens: a sketch, not a calculation."""
    painter.setPen(_pen(RAY, RAY_WIDTH))
    for height in _RAY_HEIGHTS:
        # towards the focus behind the Lens, or away from the one in front of it
        slope = (-1.0 if converging else 1.0) * height / _FOCUS  # [-]
        end_height = height + slope * _END
        if abs(end_height) > 0.95:  # it ends at the border of the icon
            end_x = (math.copysign(0.95, height) - height) / slope
            end_height = math.copysign(0.95, height)
        else:
            end_x = _END
        _draw_line(painter, (_START, height), (0.0, height), (end_x, end_height))
    _draw_outline(painter, lens, GLASS_LINE, GLASS_FILL)


def _draw_aspheric_lens(painter: QPainter, lens: Lens) -> None:
    """The rays bend where they leave the Lens, at its rear surface, and meet in one point. This is
    exact, for the index and the conic constant that belong together."""
    rear = lens.centre_thickness / 2  # [units] the vertex
    focus = rear - lens.radius_2 / (_GLASS.refractive_index - 1.0)  # [units]
    painter.setPen(_pen(RAY, RAY_WIDTH))
    for height in _MANY_RAY_HEIGHTS:
        leaves = rear + surface_sag(lens.radius_2, height, lens.conic_2)  # [units]
        slope = height / (leaves - focus)  # [-]
        end_height = height + slope * (_END - leaves)
        _draw_line(painter, (_START, height), (leaves, height), (_END, end_height))
    _draw_outline(painter, lens, GLASS_LINE, GLASS_FILL)


def _draw_mirror(painter: QPainter, mirror: CurvedMirror) -> None:
    """The rays come back: to the focus halfway to the centre of curvature, or away from it."""
    radius = mirror.radius  # [units]
    front = _MIRROR_X - mirror.thickness / 2  # [units] the vertex
    focus = front + radius / 2  # [units]
    painter.setPen(_pen(RAY, RAY_WIDTH))
    for height in _RAY_HEIGHTS if mirror.conic == 0.0 else _MANY_RAY_HEIGHTS:
        hit = front + surface_sag(radius, height, mirror.conic)  # [units]
        slope = height / (hit - focus)  # [-] of the line through the focus
        end_x = hit - _REFLECTED[math.copysign(1.0, radius)]  # [units]
        end = (end_x, height + slope * (end_x - hit))
        _draw_line(painter, (_START, height), (hit, height), end)
        _draw_arrow_head(painter, end, math.atan2(end[1] - height, end[0] - hit))
    _draw_outline(painter, mirror, MIRROR, MIRROR, shift=_MIRROR_X)
    painter.setPen(_pen(QColor(150, 150, 150), RAY_WIDTH))  # strokes on the side that is no mirror
    for height in np.linspace(-0.78, 0.78, 7).tolist():
        sag = surface_sag(radius, height, mirror.conic)  # [units]
        rear = _MIRROR_X + mirror.thickness / 2 + sag  # [units]
        _draw_line(painter, (rear + 0.05, height), (rear + 0.25, height - 0.16))


def _draw_grating(painter: QPainter, grating: BasicShape) -> None:
    """A ray from the left goes on in three directions."""
    painter.setPen(_pen(RAY, RAY_WIDTH))
    _draw_line(painter, (_START, 0.0), (_GRATING_X, 0.0))
    for angle in (-_ORDER_ANGLE, 0.0, _ORDER_ANGLE):
        end = (_GRATING_X + _ORDER_LENGTH * math.cos(angle), _ORDER_LENGTH * math.sin(angle))
        _draw_line(painter, (_GRATING_X, 0.0), end)
        _draw_arrow_head(painter, end, angle)
    _draw_outline(painter, grating, MIRROR, MIRROR, shift=_GRATING_X)


def _draw_source(painter: QPainter, item: BuilderItem) -> None:
    if item is BuilderItem.POINT_SOURCE:
        for radius, strength in ((0.4, 230), (0.66, 160), (0.92, 90)):  # [units], [-] of 255
            painter.setPen(_pen(_faded(strength), RAY_WIDTH))
            painter.drawEllipse(QPointF(0.0, 0.0), radius, radius)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(LIGHT)
        painter.drawEllipse(QPointF(0.0, 0.0), 0.16, 0.16)
        return
    line_x = -0.9  # [units]
    half_width = _BEAM_HALF_WIDTHS[item]
    for index, strength in enumerate((230, 190, 150, 110)):  # wave crests, one behind the other
        x = line_x + 0.4 * (index + 1)  # [units]
        if item is BuilderItem.LINE_SOURCE:
            painter.setPen(_pen(_faded(strength), RAY_WIDTH))
            _draw_line(painter, (x, -half_width), (x, half_width))
            continue
        for low, high in ((0.0, 0.2), (0.2, 0.35), (0.35, 0.5)):  # a beam fades to its sides
            fade = math.exp(-(((low + high) / 2 / 0.3) ** 2))  # [-]
            painter.setPen(_pen(_faded(strength * fade), RAY_WIDTH + 1.5 * fade))
            _draw_line(painter, (x, low), (x, high))
            _draw_line(painter, (x, -low), (x, -high))
    painter.setPen(_pen(LIGHT, 2 * LINE_WIDTH))
    _draw_line(painter, (line_x, -half_width), (line_x, half_width))
    painter.setPen(_pen(LIGHT, LINE_WIDTH))
    _draw_line(painter, (line_x, 0.0), (1.2, 0.0))
    _draw_arrow_head(painter, (1.4, 0.0), 0.0, size=0.34)


def _draw_probe(painter: QPainter) -> None:
    """The line, and the light along it as a curve: bright in the middle, with a weaker ring."""
    line_x = -0.55  # [units]
    painter.setPen(_pen(QColor(150, 150, 150), RAY_WIDTH))
    _draw_line(painter, (line_x + 0.25, -0.85), (line_x + 0.25, 0.85))
    heights = np.linspace(-0.85, 0.85, 80)  # [units]
    waves = np.sinc(heights / 0.38) ** 2  # [-]
    painter.setPen(_pen(PROBE, LINE_WIDTH))
    curve = np.column_stack([line_x + 0.25 + 1.2 * waves, heights]).tolist()
    _draw_line(painter, *(tuple(point) for point in curve))
    painter.setPen(_pen(PROBE, 2 * LINE_WIDTH))
    _draw_line(painter, (line_x, -0.85), (line_x, 0.85))


def _draw_axis(painter: QPainter) -> None:
    """A dashed line that begins at the left, through two Lenses."""
    for lens, x in ((_lens(1.25, -1.25, 0.85), -0.6), (_lens(1.6, -1.6, 0.6), 0.75)):  # [units]
        _draw_outline(painter, lens, GLASS_LINE, GLASS_FILL, shift=x)
    pen = _pen(AXIS, LINE_WIDTH)
    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
    pen.setDashPattern([4.0, 2.5])  # in widths of the pen
    painter.setPen(pen)
    _draw_line(painter, (_START, 0.0), (_END, 0.0))
    painter.setPen(_pen(AXIS, LINE_WIDTH))
    _draw_line(painter, (_START, -0.3), (_START, 0.3))


def _faded(strength: float) -> QColor:
    """The colour of light with an opacity [-] of 255."""
    return QColor(LIGHT.red(), LIGHT.green(), LIGHT.blue(), round(strength))
