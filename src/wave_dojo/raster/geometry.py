"""Shapes of Optical Elements in their local frames, as vectorized inside tests (SPEC §5).

Each placed Optical Element (a Lens, Curved Mirror or Basic Shape) is described here by
- ``local_bounds(element)``: its bounding box in its local frame [m], and
- ``contains(element, local_x, local_y)``: a boolean array saying which points [m], given in the
  local frame, lie inside it. Points on the boundary count as inside.

The conventions are those of ``wave_dojo.model.elements``: a Lens or Curved Mirror has its front
vertex at local x = -t/2, light travels along local +x, and a radius R > 0 has its centre of
curvature on the +x side.
"""

import numpy as np

from wave_dojo.model import (
    BasicShape,
    Circle,
    CurvedMirror,
    Ellipse,
    Lens,
    Polygon,
    Rectangle,
    surface_sag,
)

type PlacedElement = Lens | CurvedMirror | BasicShape


def surface_sag_array(radius: float, height: np.ndarray) -> np.ndarray:
    """Axial distance [m] from a surface's vertex to the surface at each height [m].

    Same result as ``surface_sag``, written as y² / (R (1 + √(1 − y²/R²))) so it stays accurate
    when |R| ≫ y and gives 0 for a flat surface (R = inf). Heights must satisfy |y| <= |R|.
    """
    height_squared = height * height  # [m²]
    return height_squared / (radius * (1.0 + np.sqrt(1.0 - height_squared / (radius * radius))))


def local_bounds(element: PlacedElement) -> tuple[float, float, float, float]:
    """Bounding box (x_min, x_max, y_min, y_max) [m] of the element in its local frame."""
    match element:
        case Lens():
            half_aperture = element.clear_aperture / 2  # [m]
            half_thickness = element.centre_thickness / 2  # [m]
            front_rim = -half_thickness + surface_sag(element.radius_1, half_aperture)  # [m]
            rear_rim = half_thickness + surface_sag(element.radius_2, half_aperture)  # [m]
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
            front_rim = -half_thickness + surface_sag(element.radius, half_aperture)  # [m]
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
    raise TypeError(f"Cannot rasterize a {type(element).__name__}")


def contains(element: PlacedElement, local_x: np.ndarray, local_y: np.ndarray) -> np.ndarray:
    """Which points (local_x, local_y) [m], in the element's local frame, lie inside it."""
    match element:
        case Lens():
            half_aperture = element.clear_aperture / 2  # [m]
            half_thickness = element.centre_thickness / 2  # [m]
            within_aperture = np.abs(local_y) <= half_aperture
            height = np.clip(local_y, -half_aperture, half_aperture)  # [m] keeps the sqrt real
            front = -half_thickness + surface_sag_array(element.radius_1, height)  # [m]
            rear = half_thickness + surface_sag_array(element.radius_2, height)  # [m]
            return within_aperture & (local_x >= front) & (local_x <= rear)
        case CurvedMirror():
            half_aperture = element.clear_aperture / 2  # [m]
            within_aperture = np.abs(local_y) <= half_aperture
            height = np.clip(local_y, -half_aperture, half_aperture)  # [m]
            front = -element.thickness / 2 + surface_sag_array(element.radius, height)  # [m]
            return within_aperture & (local_x >= front) & (local_x <= front + element.thickness)
        case BasicShape(geometry=Rectangle() as rectangle):
            return (np.abs(local_x) <= rectangle.width / 2) & (
                np.abs(local_y) <= rectangle.height / 2
            )
        case BasicShape(geometry=Circle() as circle):
            return local_x * local_x + local_y * local_y <= circle.radius * circle.radius
        case BasicShape(geometry=Ellipse() as ellipse):
            scaled_x = local_x / ellipse.semi_axis_x  # [-]
            scaled_y = local_y / ellipse.semi_axis_y  # [-]
            return scaled_x * scaled_x + scaled_y * scaled_y <= 1.0
        case BasicShape(geometry=Polygon() as polygon):
            return _polygon_contains(polygon.vertices, local_x, local_y)
    raise TypeError(f"Cannot rasterize a {type(element).__name__}")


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
