"""Shapes of Optical Elements in their local frames, as vectorized inside tests (SPEC §5).

Each placed Optical Element (a Lens, Curved Mirror or Basic Shape) is described here by
- ``local_bounds(element)``: its bounding box in its local frame [m], and
- ``contains(element, local_x, local_y)``: a boolean array saying which points [m], given in the
  local frame, lie inside it. Points on the boundary count as inside,
- ``boundary_points(element, spacing)``: points everywhere on its boundary, for the rasterizer,
- ``outlines(element, tolerance)``: its boundary as closed lines, for the interface: one, and for a
  Diffraction grating one for every bar. Both take a surface's points from the formula of the inside
  test, so what is drawn is what the grid holds,
- ``covers(element, local_x, local_y)``: which points belong to it for the user, who can take hold
  of a grating by its slits, too.

The conventions are those of ``wave_dojo.model.elements``: a Lens or Curved Mirror has its front
vertex at local x = -t/2, light travels along local +x, and a radius R > 0 has its centre of
curvature on the +x side.
"""

import math

import numpy as np

from wave_dojo.model import (
    BasicShape,
    Circle,
    CurvedMirror,
    DiffractionGrating,
    Ellipse,
    Lens,
    Polygon,
    Rectangle,
    surface_sag,
)

MAXIMUM_OUTLINE_POINTS = 100_000  # [-] per curve, reached only by shapes far larger than a Scene

type PlacedElement = Lens | CurvedMirror | BasicShape


def surface_sag_array(radius: float, height: np.ndarray, conic: float) -> np.ndarray:
    """Axial distance [m] from a surface's vertex to the surface at each height [m].

    Same result as ``surface_sag``, written as y² / (R (1 + √(1 − (1 + K) y²/R²))) so it stays
    accurate when |R| ≫ y and gives 0 for a flat surface (R = inf). Heights must satisfy
    (1 + K) y² <= R². The factor 1 + K comes first: it is exactly 1 for a circle, whose cells must
    keep their bits.
    """
    height_squared = height * height  # [m²]
    scaled = (1.0 + conic) * height_squared  # [m²]
    return height_squared / (radius * (1.0 + np.sqrt(1.0 - scaled / (radius * radius))))


def local_bounds(element: PlacedElement) -> tuple[float, float, float, float]:
    """Bounding box (x_min, x_max, y_min, y_max) [m] of the element in its local frame."""
    match element:
        case Lens():
            half_aperture = element.clear_aperture / 2  # [m]
            half_thickness = element.centre_thickness / 2  # [m]
            front_sag = surface_sag(element.radius_1, half_aperture, element.conic_1)  # [m]
            rear_sag = surface_sag(element.radius_2, half_aperture, element.conic_2)  # [m]
            front_rim = -half_thickness + front_sag  # [m]
            rear_rim = half_thickness + rear_sag  # [m]
            # a surface's sag grows monotonically with |y|: its extremes are at the vertex or rim
            return (
                min(-half_thickness, front_rim),
                max(half_thickness, rear_rim),
                -half_aperture,
                half_aperture,
            )
        case CurvedMirror():
            half_aperture = element.clear_aperture / 2  # [m]
            half_thickness = element.thickness / 2  # [m]
            front_sag = surface_sag(element.radius, half_aperture, element.conic)  # [m]
            front_rim = -half_thickness + front_sag  # [m]
            return (
                min(-half_thickness, front_rim),
                max(-half_thickness, front_rim) + element.thickness,
                -half_aperture,
                half_aperture,
            )
        case BasicShape(geometry=Rectangle() as rectangle):
            return (
                -rectangle.width / 2,
                rectangle.width / 2,
                -rectangle.height / 2,
                rectangle.height / 2,
            )
        case BasicShape(geometry=Circle() as circle):
            return (-circle.radius, circle.radius, -circle.radius, circle.radius)
        case BasicShape(geometry=Ellipse() as ellipse):
            return (
                -ellipse.semi_axis_x,
                ellipse.semi_axis_x,
                -ellipse.semi_axis_y,
                ellipse.semi_axis_y,
            )
        case BasicShape(geometry=Polygon() as polygon):
            x_values = [x for x, _ in polygon.vertices]
            y_values = [y for _, y in polygon.vertices]
            return (min(x_values), max(x_values), min(y_values), max(y_values))
        case BasicShape(geometry=DiffractionGrating() as grating):
            return (
                -grating.thickness / 2,
                grating.thickness / 2,
                -grating.height / 2,
                grating.height / 2,
            )
    raise TypeError(f"Cannot rasterize a {type(element).__name__}")


def _surface_positions(element: PlacedElement, local_y: np.ndarray):
    """Where the front and the rear surface are at each height off the axis [m].

    Returns whether the element reaches that far, and local x of both surfaces [m]. Only for
    elements with ``end_surfaces``: a Lens, a Curved Mirror or a rectangle."""
    match element:
        case Lens():
            half_aperture = element.clear_aperture / 2  # [m]
            half_thickness = element.centre_thickness / 2  # [m]
            within_aperture = np.abs(local_y) <= half_aperture
            height = np.clip(local_y, -half_aperture, half_aperture)  # [m] keeps the sqrt real
            front_sag = surface_sag_array(element.radius_1, height, element.conic_1)  # [m]
            rear_sag = surface_sag_array(element.radius_2, height, element.conic_2)  # [m]
            return within_aperture, -half_thickness + front_sag, half_thickness + rear_sag
        case CurvedMirror():
            half_aperture = element.clear_aperture / 2  # [m]
            within_aperture = np.abs(local_y) <= half_aperture
            height = np.clip(local_y, -half_aperture, half_aperture)  # [m]
            front_sag = surface_sag_array(element.radius, height, element.conic)  # [m]
            front = -element.thickness / 2 + front_sag  # [m]
            return within_aperture, front, front + element.thickness
        case BasicShape(geometry=Rectangle() as rectangle):
            within_height = np.abs(local_y) <= rectangle.height / 2
            return within_height, -(rectangle.width / 2), rectangle.width / 2
    raise TypeError(f"A {type(element).__name__} has no front and rear surface")


def contains(element: PlacedElement, local_x: np.ndarray, local_y: np.ndarray) -> np.ndarray:
    """Which points (local_x, local_y) [m], in the element's local frame, lie inside it."""
    match element:
        case Lens() | CurvedMirror() | BasicShape(geometry=Rectangle()):
            within, front, rear = _surface_positions(element, local_y)
            return within & (local_x >= front) & (local_x <= rear)
        case BasicShape(geometry=Circle() as circle):
            return local_x * local_x + local_y * local_y <= circle.radius * circle.radius
        case BasicShape(geometry=Ellipse() as ellipse):
            scaled_x = local_x / ellipse.semi_axis_x  # [-]
            scaled_y = local_y / ellipse.semi_axis_y  # [-]
            return scaled_x * scaled_x + scaled_y * scaled_y <= 1.0
        case BasicShape(geometry=Polygon() as polygon):
            return _polygon_contains(polygon.vertices, local_x, local_y)
        case BasicShape(geometry=DiffractionGrating() as grating):
            return _grating_contains(grating, local_x, local_y)
    raise TypeError(f"Cannot rasterize a {type(element).__name__}")


def covers(element: PlacedElement, local_x: float, local_y: float) -> bool:
    """Whether a point [m], in the element's local frame, belongs to the element for the user: it
    lies inside it, or in a slit of a Diffraction grating."""
    if isinstance(element, BasicShape) and isinstance(element.geometry, DiffractionGrating):
        x_min, x_max, y_min, y_max = local_bounds(element)
        return x_min <= local_x <= x_max and y_min <= local_y <= y_max
    return bool(contains(element, np.float64(local_x), np.float64(local_y)))


def cemented_contains(
    element: PlacedElement,
    local_x: np.ndarray,
    local_y: np.ndarray,
    neighbour: PlacedElement,
    neighbour_x: np.ndarray,
    neighbour_y: np.ndarray,
) -> np.ndarray:
    """``contains`` for an element whose front surface is cemented to the rear one of a neighbour.

    The common surface is that of the neighbour, as far as it reaches: a point isn't in front of
    its rear surface, or it is behind it. Two tests, each with the surface where rounding puts it,
    would leave points on the surface to both elements or to none.

    Args:
        element, neighbour: the one behind the surface, and the one in front of it.
        local_x, local_y: the points [m] in the element's local frame.
        neighbour_x, neighbour_y: the same points [m] in that of the neighbour.
    """
    within, front, rear = _surface_positions(element, local_y)
    beside_neighbour, _, common_surface = _surface_positions(neighbour, neighbour_y)
    behind = np.where(beside_neighbour, neighbour_x > common_surface, local_x >= front)
    return within & behind & (local_x <= rear)


def _polygon_contains(
    vertices: tuple[tuple[float, float], ...], local_x: np.ndarray, local_y: np.ndarray
) -> np.ndarray:
    """Even-odd rule: a point is inside when a ray toward +x crosses the boundary an odd number
    of times. Edges are half-open in y, so a ray through a vertex is counted once."""
    inside = np.zeros(np.broadcast(local_x, local_y).shape, dtype=bool)
    for index, (x_start, y_start) in enumerate(vertices):
        x_end, y_end = vertices[(index + 1) % len(vertices)]
        if y_start == y_end:
            continue  # a horizontal edge is never crossed by a horizontal ray
        spans_ray = (y_start > local_y) != (y_end > local_y)
        crossing_x = x_start + (local_y - y_start) * (x_end - x_start) / (y_end - y_start)  # [m]
        inside ^= spans_ray & (local_x < crossing_x)
    return inside


def _grating_contains(
    grating: DiffractionGrating, local_x: np.ndarray, local_y: np.ndarray
) -> np.ndarray:
    """A point is inside if it is in the bar whose middle is nearest along y."""
    half_count = grating.slit_count / 2  # [-]
    nearest_bar = np.floor(local_y / grating.spacing + (half_count + 0.5))  # [-]
    nearest_bar = np.clip(nearest_bar, 0.0, float(grating.slit_count))
    offset = local_y - (nearest_bar - half_count) * grating.spacing  # [m]
    return (np.abs(offset) <= grating.bar_width / 2) & (np.abs(local_x) <= grating.thickness / 2)


def boundary_points(element: PlacedElement, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Points (local_x, local_y) [m] along the element's whole boundary, in its local frame.

    Consecutive points along each piece of the boundary (a surface, a rim, a polygon edge, an
    ellipse) are at most ``spacing`` [m] apart, measured along the boundary, and every piece
    gets its end points. So every point of the boundary lies within spacing / 2 of a returned
    point. The rasterizer uses them to find the cells that need sub-cell samples.
    """
    match element:
        case Lens():
            half_aperture = element.clear_aperture / 2  # [m]
            half_thickness = element.centre_thickness / 2  # [m]
            front_x, front_y = _surface_points(
                element.radius_1, element.conic_1, -half_thickness, half_aperture, spacing
            )
            rear_x, rear_y = _surface_points(
                element.radius_2, element.conic_2, half_thickness, half_aperture, spacing
            )
            rims = _rims(front_x, rear_x, front_y, spacing)  # both surfaces end at the same heights
            return _join([(front_x, front_y), (rear_x, rear_y), *rims])
        case CurvedMirror():
            half_aperture = element.clear_aperture / 2  # [m]
            front_x, front_y = _surface_points(
                element.radius, element.conic, -element.thickness / 2, half_aperture, spacing
            )
            rear_x = front_x + element.thickness  # [m]
            return _join(
                [(front_x, front_y), (rear_x, front_y), *_rims(front_x, rear_x, front_y, spacing)]
            )
        case BasicShape(geometry=Rectangle() as rectangle):
            return _polygon_points(_corners(rectangle.width, rectangle.height), spacing)
        case BasicShape(geometry=Circle() as circle):
            return _ellipse_points(circle.radius, circle.radius, spacing)
        case BasicShape(geometry=Ellipse() as ellipse):
            return _ellipse_points(ellipse.semi_axis_x, ellipse.semi_axis_y, spacing)
        case BasicShape(geometry=Polygon() as polygon):
            return _polygon_points(polygon.vertices, spacing)
        case BasicShape(geometry=DiffractionGrating() as grating):
            bar_x, bar_y = _polygon_points(_corners(grating.thickness, grating.bar_width), spacing)
            positions = np.array(grating.bar_positions())  # [m]
            return np.tile(bar_x, len(positions)), np.add.outer(positions, bar_y).ravel()
    raise TypeError(f"Cannot rasterize a {type(element).__name__}")


def _corners(width: float, height: float) -> tuple[tuple[float, float], ...]:
    """Those of a rectangle [m] around the local origin, counter-clockwise."""
    right, top = width / 2, height / 2  # [m]
    return (-right, -top), (right, -top), (right, top), (-right, top)


def outlines(element: PlacedElement, tolerance: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The element's outline as closed lines in its local frame. Each is given by the corners
    (local_x, local_y) [m] of a polygon, in order, the first one not repeated at the end.

    The corners lie on the true boundary, and no point of the boundary is further than
    ``tolerance`` [m] from the lines. Straight pieces have no points between their ends.
    """
    if isinstance(element, BasicShape) and isinstance(element.geometry, DiffractionGrating):
        grating = element.geometry
        bar_x, bar_y = np.array(_corners(grating.thickness, grating.bar_width)).T
        return [(bar_x, position + bar_y) for position in grating.bar_positions()]
    return [_outline_points(element, tolerance)]


def _outline_points(element: PlacedElement, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """``outlines`` for an element in one piece."""
    match element:
        case Lens():
            surfaces = (
                (element.radius_1, element.conic_1, -element.centre_thickness / 2),
                (element.radius_2, element.conic_2, element.centre_thickness / 2),
            )
        case CurvedMirror():
            surfaces = (
                (element.radius, element.conic, -element.thickness / 2),
                (element.radius, element.conic, element.thickness / 2),
            )
        case BasicShape(geometry=Rectangle() as rectangle):
            corners = np.array(_corners(rectangle.width, rectangle.height))
            return corners[:, 0], corners[:, 1]
        case BasicShape(geometry=Circle(radius=radius)):
            chord = _chord_length(radius, 2 * math.pi * radius, tolerance)  # [m]
            x, y = _ellipse_points(radius, radius, chord)
            return x[:-1], y[:-1]
        case BasicShape(geometry=Ellipse(semi_axis_x=semi_axis_x, semi_axis_y=semi_axis_y)):
            # An ellipse is a squeezed circle, and squeezing only brings the chords closer.
            radius = max(semi_axis_x, semi_axis_y)  # [m]
            chord = _chord_length(radius, 2 * math.pi * radius, tolerance)  # [m]
            x, y = _ellipse_points(semi_axis_x, semi_axis_y, chord)
            return x[:-1], y[:-1]
        case BasicShape(geometry=Polygon() as polygon):
            corners = np.array(polygon.vertices)
            return corners[:, 0], corners[:, 1]
        case _:
            raise TypeError(f"Cannot outline a {type(element).__name__}")
    half_aperture = element.clear_aperture / 2  # [m]
    (front_x, front_y), (rear_x, rear_y) = (
        _surface_points(
            radius,
            conic,
            vertex_x,
            half_aperture,
            _surface_chord_length(radius, conic, half_aperture, tolerance),
        )
        for radius, conic, vertex_x in surfaces
    )
    # up along the front surface and down along the rear one; the rims are the lines between
    return np.concatenate([front_x, rear_x[::-1]]), np.concatenate([front_y, rear_y[::-1]])


def _chord_length(smallest_radius: float, curve_length: float, tolerance: float) -> float:
    """The longest step [m] along a curve whose chord stays within a tolerance [m] of the curve: an
    arc of length a bulges by at most a² / (8 ρ), with the smallest radius of curvature ρ [m]. No
    curve gets more than ``MAXIMUM_OUTLINE_POINTS`` steps over its length [m]."""
    return max(math.sqrt(8 * smallest_radius * tolerance), curve_length / MAXIMUM_OUTLINE_POINTS)


def _surface_chord_length(
    radius: float, conic: float, half_aperture: float, tolerance: float
) -> float:
    """``_chord_length`` for a surface, all in m but the conic constant. Its radius of curvature at
    the height h is (R² − K h²)^(3/2) / R²: smallest at the vertex, or at the rim if K > 0."""
    if math.isinf(radius):
        return math.inf
    slope_squared = (half_aperture / radius) ** 2  # [-]
    narrowing = max(1.0 - max(conic, 0.0) * slope_squared, 0.0)  # [-]
    smallest_radius = abs(radius) * narrowing**1.5  # [m]
    curve_length = 2 * (half_aperture + abs(surface_sag(radius, half_aperture, conic)))  # [m]
    return _chord_length(smallest_radius, curve_length, tolerance)


def _point_count(length: float, spacing: float) -> int:
    """Number of points [-] that put at most spacing between neighbours over a length [m]."""
    return max(2, math.ceil(length / spacing) + 1)


def _surface_points(
    radius: float, conic: float, vertex_x: float, half_aperture: float, spacing: float
):
    """Points [m] on a surface (vertex at (vertex_x, 0)) over |y| ≤ half_aperture, at most
    ``spacing`` apart along it, x from the same sag formula as the inside test.

    From the vertex outwards they are evenly spaced in w = |s| + |y|, with the sag s. A piece of
    the surface is never longer than its extents along x and y together, and those add up to the
    step of w. That holds for every conic, also a deep one, and takes at most √2 times as many
    points as necessary. With y = w − |s|, the conic y² = 2 |R| s − (1 + K) s² gives

        |s| = w² / (|R| + w + √(R² + 2 |R| w − (1 + K) w²)).
    """
    if math.isinf(radius):
        count = _point_count(2 * half_aperture, spacing)
        height = np.linspace(-half_aperture, half_aperture, count)  # [m]
        return np.full(count, vertex_x), height
    size = abs(radius)  # [m]
    extent = half_aperture + abs(surface_sag(radius, half_aperture, conic))  # [m]
    way = np.linspace(0.0, extent, _point_count(extent, spacing))  # [m] w
    root = np.sqrt(size * size + 2.0 * size * way - (1.0 + conic) * way * way)  # [m]
    upper = np.clip(way - way * way / (size + way + root), 0.0, half_aperture)  # [m]
    upper[-1] = half_aperture  # exactly, for the rims
    height = np.concatenate([-upper[:0:-1], upper])  # [m] the vertex once
    return vertex_x + surface_sag_array(radius, height, conic), height


def _rims(front_x: np.ndarray, rear_x: np.ndarray, height: np.ndarray, spacing: float):
    """The two straight rims of a Lens or Curved Mirror: from the front to the rear surface at
    the surfaces' first (y = −h) and last (y = +h) points."""
    return [
        _segment_points(front_x[index], height[index], rear_x[index], height[index], spacing)
        for index in (0, -1)
    ]


def _segment_points(x_start, y_start, x_end, y_end, spacing):
    """Points [m] along a straight segment, at most spacing apart, ends included."""
    length = math.hypot(x_end - x_start, y_end - y_start)  # [m]
    fraction = np.linspace(0.0, 1.0, _point_count(length, spacing))  # [-]
    return x_start + fraction * (x_end - x_start), y_start + fraction * (y_end - y_start)


def _polygon_points(vertices, spacing: float):
    """Points [m] along every edge of a closed polygon."""
    pieces = []
    for index, (x_start, y_start) in enumerate(vertices):
        x_end, y_end = vertices[(index + 1) % len(vertices)]
        pieces.append(_segment_points(x_start, y_start, x_end, y_end, spacing))
    return _join(pieces)


def _ellipse_points(semi_axis_x: float, semi_axis_y: float, spacing: float):
    """Points [m] around an ellipse. Its arc length per radian is at most the larger semi-axis,
    so equal angle steps of spacing / max(a, b) keep the points at most spacing apart."""
    count = _point_count(2 * math.pi * max(semi_axis_x, semi_axis_y), spacing)
    angle = np.linspace(0.0, 2 * math.pi, count)  # [rad]
    return semi_axis_x * np.cos(angle), semi_axis_y * np.sin(angle)


def _join(pieces) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x, _ in pieces]),
        np.concatenate([np.asarray(y, dtype=np.float64).ravel() for _, y in pieces]),
    )
