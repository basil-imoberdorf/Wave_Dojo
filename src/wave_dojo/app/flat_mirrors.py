"""Flat mirrors in the way of light that travels along an axis to a focal point (SPEC §6, *Focal
points*). Without Qt.

**The rule.** Light that meets a flat reflective surface before it is focused goes on in the
reflected direction. The focal point is then the mirror image at that *surface*, not at the middle
of the shape. Behind a second flat mirror it is the image of the image, and so on
(``light_path``). Only the ray on the axis counts, however wide the light is.

**What is flat** (``flat_sides``): every side of a reflective rectangle or polygon, and those of a
Curved Mirror whose radius is infinite. A side reflects only what comes from outside. What is
Switched off has no sides.

**Left out:** everything else in the way, as for all focal marks: curved mirrors, Lenses, absorbers,
and the Edges of the Scene. After ``MAXIMUM_REFLECTIONS`` the light goes straight on, so that two
mirrors that face each other come to an end.

Positions are in m, in the Scene, and directions are unit vectors.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

from wave_dojo.app.edits import ListedNode, NodeGroup, NodePath, display_name
from wave_dojo.model import (
    BasicShape,
    CurvedMirror,
    MaterialKind,
    OpticalAxis,
    Polygon,
    Pose,
    Rectangle,
    Scene,
)

type Point = tuple[float, float]  # [m] in the Scene

MAXIMUM_REFLECTIONS = 10  # [-]
TOLERANCE = 1e-12  # [m] at the rims, where the light starts, and for a focal point on the surface


@dataclass(frozen=True, slots=True)
class FlatSide:
    """One flat reflective surface."""

    path: NodePath  # of the shape
    name: str  # of the shape, for the user
    start: Point  # [m] one end
    along: Point  # [-] from there to the other end
    normal: Point  # [-] out of the shape
    length: float  # [m]

    def image(self, point: Point) -> Point:
        """The mirror image of a point [m]."""
        (x, y), (normal_x, normal_y) = point, self.normal
        height = (x - self.start[0]) * normal_x + (y - self.start[1]) * normal_y  # [m]
        return x - 2 * height * normal_x, y - 2 * height * normal_y

    def turned(self, direction: Point) -> Point:
        """The direction after the reflection [-]."""
        (x, y), (normal_x, normal_y) = direction, self.normal
        against = x * normal_x + y * normal_y  # [-]
        return x - 2 * against * normal_x, y - 2 * against * normal_y

    def distance_from(self, start: Point, direction: Point) -> float:
        """How far light from a point [m] goes until it is reflected here [m]. ∞: it isn't."""
        against = direction[0] * self.normal[0] + direction[1] * self.normal[1]  # [-]
        if against > -1e-9:
            return math.inf  # it comes from inside, or passes along the surface
        away_x, away_y = self.start[0] - start[0], self.start[1] - start[1]  # [m]
        distance = (away_x * self.normal[0] + away_y * self.normal[1]) / against  # [m]
        if distance < -TOLERANCE:
            return math.inf
        place = (distance * direction[0] - away_x) * self.along[0] + (
            distance * direction[1] - away_y
        ) * self.along[1]  # [m] from one end of the side
        return distance if -TOLERANCE <= place <= self.length + TOLERANCE else math.inf


@dataclass(frozen=True, slots=True)
class LightPath:
    """Where light is focused that may be reflected on its way."""

    point: Point  # [m]
    direction: Point  # [-] in which it goes there
    sides: tuple[FlatSide, ...]  # that it was reflected at, in this order
    turned_at: Point | None  # [m] where it was reflected first


def _first_side(
    start: Point, direction: Point, sides: Iterable[FlatSide]
) -> tuple[float, FlatSide | None]:
    """The side that light meets first, and how far away it is [m]."""
    nearest, found = math.inf, None  # [m]
    for side in sides:
        distance = side.distance_from(start, direction)
        if distance < nearest:
            nearest, found = distance, side
    return nearest, found


def distance_to_mirror(start: Point, direction: Point, sides: Iterable[FlatSide]) -> float:
    """How far light from a point [m] goes until a flat mirror reflects it [m]. ∞: none does."""
    return _first_side(start, direction, sides)[0]


def light_path(
    point: Point,
    direction: Point,
    distance: float,
    sides: tuple[FlatSide, ...],
    until: float = math.inf,
) -> LightPath:
    """The way of light to its focal point.

    Args:
        point: where it would be focused without any mirror [m].
        direction: in which it goes there [-].
        distance: from where it sets out to that point [m]. 0 or less: the point is virtual, so the
            light never gets there and nothing is reflected.
        sides: all flat mirrors.
        until: how far it can go before something else is in its way [m]. A mirror behind that
            doesn't reflect it.
    """
    met = []
    turned_at = None  # [m]
    if distance > 0:
        start = point[0] - distance * direction[0], point[1] - distance * direction[1]  # [m]
        while len(met) < MAXIMUM_REFLECTIONS:
            way, side = _first_side(start, direction, sides)
            if side is None or way > min(distance, until) + TOLERANCE:
                break
            start = start[0] + way * direction[0], start[1] + way * direction[1]
            turned_at = turned_at or start
            distance, until = distance - way, math.inf  # [m] what is left
            point, direction = side.image(point), side.turned(direction)
            met.append(side)
    return LightPath(point, direction, tuple(met), turned_at)


def _corners(element: BasicShape | CurvedMirror) -> tuple[Point, ...]:
    """The corners of an element with flat reflective sides [m], in its local frame and
    counter-clockwise. Empty for every other one, also for a Diffraction grating, which sends only a
    part of the light where a mirror would."""
    if element.material.kind is not MaterialKind.REFLECTIVE:
        return ()
    if isinstance(element, CurvedMirror):
        if math.isfinite(element.radius):
            return ()
        width, height = element.thickness, element.clear_aperture  # [m]
    elif isinstance(element.geometry, Rectangle):
        width, height = element.geometry.width, element.geometry.height  # [m]
    elif isinstance(element.geometry, Polygon):
        vertices = element.geometry.vertices
        return vertices if element.geometry.signed_area() > 0 else vertices[::-1]
    else:
        return ()
    right, top = width / 2, height / 2  # [m]
    return (-right, -top), (right, -top), (right, top), (-right, top)


def flat_sides(node: ListedNode, path: NodePath) -> tuple[FlatSide, ...]:
    """The flat reflective surfaces of a node, or of all that is on an Optical Axis."""
    if isinstance(node, OpticalAxis):
        if not any(
            isinstance(entry.element, BasicShape | CurvedMirror) and _corners(entry.element)
            for entry in node.entries
        ):
            return ()
        return tuple(
            side
            for index, element in enumerate(node.placed_elements())
            for side in flat_sides(element, NodePath(path.group, path.index, index))
        )
    if not isinstance(node, BasicShape | CurvedMirror) or not node.enabled:
        return ()
    corners = _corners(node)  # [m] in the local frame
    turn = Pose(angle=node.pose.angle)
    sides = []
    for start, end in pairwise((*corners, *corners[:1])):
        length = math.dist(start, end)  # [m]
        along = turn.to_scene((end[0] - start[0]) / length, (end[1] - start[1]) / length)  # [-]
        normal = along[1], -along[0]  # [-]
        place = node.pose.to_scene(*start)  # [m]
        sides.append(FlatSide(path, display_name(node), place, along, normal, length))
    return tuple(sides)


def scene_flat_sides(scene: Scene) -> tuple[FlatSide, ...]:
    """Those of all Optical Elements of a Scene."""
    return tuple(
        side
        for index, node in enumerate(scene.optical_elements)
        for side in flat_sides(node, NodePath(NodeGroup.OPTICAL_ELEMENTS, index))
    )


def names_of(sides: Iterable[FlatSide]) -> str:
    """Whose they are, for the user, each once: "Rectangle 1 and Rectangle 2"."""
    names = list(dict.fromkeys(side.name for side in sides))
    return " and ".join(filter(None, (", ".join(names[:-1]), *names[-1:])))
