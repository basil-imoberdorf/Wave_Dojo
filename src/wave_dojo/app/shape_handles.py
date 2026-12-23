"""The shape handles of a node, without Qt (SPEC §6, *Mouse and keyboard*): where they are, and
which size follows from dragging one.

**One handle per size** (``ShapeHandle``): the radius of a Circle, width and height, both semi-axes,
every vertex of a Polygon, the clear aperture, thickness and radii of a Lens or Curved Mirror, the
length of a Line Source or Probe, the waist of a Gaussian Beam, the thickness of a Diffraction
grating. Its height adds or removes whole slits. The Pose never changes, so what is
centred on it grows evenly to both sides, twice as fast as the cursor moves.

**A radius is changed by bending its surface.** The handle sits on the surface at a height h off the
axis and moves along the node's x axis, while the vertex and the conic constant K stay. The surface
has the sag s there, and R = (h² + (1 + K) s²) / (2 s). At s = 0 it is flat (R = ∞), and beyond that
it curves the other way. A conic constant is only typed.

**On an Optical Axis** the front vertex stays instead of the middle (``front_stays``), as the Gap
does. So a thickness has its handle only at the rear, and grows as fast as the cursor moves. What is
changed there gets its Pose from the axis afterwards (``node_dragging.py``), and ``handle_on`` finds
the handle on it.

**Which ones are shown** (``visible_handles``). A handle must not get in the way of the others, nor
of moving the node, so it depends on the zoom:

- none on a node smaller than ``SMALLEST_NODE``,
- each stays ``CLEAR_CENTRE`` away from the node's middle, which is where one takes hold of it to
  move it. The handle of a thinner node floats beside it (``ShapeHandle.gap``), and the one that
  bends a surface waits until the user zooms in,
- each keeps ``HANDLE_DISTANCE`` to those before it in the list. Most sizes can be changed at either
  side of the node, so the second side is tried too, also if the first one is outside the view.

**Dragging** (``reshaped``). The result depends on where the drag began and on the present cursor
alone. The size changes by what the cursor has moved, so nothing jumps at the press.

- *Rounding:* sizes and vertices go to the tidy step. A radius goes to the roundest number that
  moves the surface by less than half a pixel (34 µm, 150 µm, and more digits after zooming in), as
  one tidy step would be nothing for a radius of 500 µm. ``exact`` (Alt) leaves out rounding, and
  the pull of a flat surface.
- *Limits:* the model decides what is valid. Beyond a limit, a size takes the last valid value on
  the way from its present one to where the cursor asks for.

Positions are in m in Scene coordinates unless they are called local, sizes on the screen in logical
pixels.
"""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

import numpy as np

from wave_dojo.app.conversions import round_number_below, round_to_step
from wave_dojo.app.edits import ListedNode
from wave_dojo.app.number_text import MICROMETRE, field_text
from wave_dojo.app.properties import FIELDS
from wave_dojo.model import (
    BasicShape,
    Circle,
    CurvedMirror,
    DiffractionGrating,
    Ellipse,
    GaussianBeam,
    Lens,
    LineSource,
    Polygon,
    Probe,
    ProjectError,
    Rectangle,
    Source,
)
from wave_dojo.model.elements import MAXIMUM_SLIT_COUNT
from wave_dojo.raster.geometry import local_bounds, surface_sag_array

SHAPE_HANDLE_REACH = 8.0  # [px] a shape handle is hit from this far away
HANDLE_DISTANCE = 20.0  # [px] between two handles at least
CLEAR_CENTRE = 16.0  # [px] a handle stays this far away from the middle of its node
SMALLEST_NODE = 40.0  # [px] a node whose longer side is shorter has no shape handles
BENDING_HEIGHT = 0.7  # [-] of half the aperture: how far off the axis a surface is bent
FLAT_REACH = 3.0  # [px] a surface this close to flat, at its handle, becomes flat

CONIC_OF = {"radius_1": "conic_1", "radius_2": "conic_2", "radius": "conic"}  # of a surface

_BISECTIONS = 50  # [-] halvings that find a limit, down to rounding errors
_STEPS_BACK = 20  # [-] tidy steps that a vertex goes back from a limit in search of a valid one

type Point = tuple[float, float]  # [m]
type Build = Callable[[object], ListedNode | None]  # the node with another value, None: invalid


@dataclass(frozen=True, kw_only=True)
class ShapeHandle:
    """A handle that changes one size of a node, at a certain zoom."""

    quantity: str  # the attribute it changes: "clear_aperture", or "vertices"
    place: int  # [-] which side of the node it is on, or the index of the vertex
    x: float  # [m]
    y: float  # [m]
    direction: Point | None  # [-] unit vector of the drag in the Scene. None: any direction
    # [-] how much a size grows per distance along the direction. [1/m] for a number of slits
    rate: float
    bends: bool = False  # it changes a radius, by bending its surface
    gap: float = 0.0  # [m] between the node and a handle that floats beside it

    @property
    def foot(self) -> Point:
        """The point [m] of the outline that the handle belongs to."""
        if self.direction is None:
            return self.x, self.y
        return self.x - self.gap * self.direction[0], self.y - self.gap * self.direction[1]


def _part(node: ListedNode) -> object:
    """The model object that has the sizes of a node: its geometry, its shape, or itself."""
    if isinstance(node, BasicShape):
        return node.geometry
    return node.shape if isinstance(node, Source) else node


def _with_size(node: ListedNode, quantity: str, value: object) -> ListedNode | None:
    """The node with another size, or None if that is impossible."""
    try:
        part = replace(_part(node), **{quantity: value})
        if isinstance(node, BasicShape):
            return replace(node, geometry=part)
        return replace(node, shape=part) if isinstance(node, Source) else part
    except ProjectError:
        return None


# ============================================
# WHERE THEY ARE
# ============================================


def _sag(node: Lens | CurvedMirror, quantity: str, height: float) -> float:
    """The sag [m] at a height [m] off the axis of the surface whose radius is that attribute,
    accurate also for a huge radius."""
    radius, conic = getattr(node, quantity), getattr(node, CONIC_OF[quantity])  # [m], [-]
    return float(surface_sag_array(radius, np.float64(height), conic))


def _places(
    node: ListedNode, pixel_size: float, front_stays: bool = False
) -> list[list[tuple[ShapeHandle, ...]]]:
    """All handles that a node can have at a zoom [m per pixel], the most important first.

    Groups of handles that are only shown together, and for each handle the places where it can
    be, the best first."""

    def at(quantity: str, place: int, rate: float, x, y, direction, bends=False) -> ShapeHandle:
        """A handle for a point [m] of the outline, given like the direction in the local frame."""
        gap = 0.0  # [m]
        if direction is not None and not bends:
            distance = x * direction[0] + y * direction[1]  # [m] from the middle
            gap = max(CLEAR_CENTRE * pixel_size - distance, 0.0)
            x, y = x + gap * direction[0], y + gap * direction[1]
        scene_x, scene_y = node.pose.to_scene(x, y)
        if direction is not None:
            direction = replace(node.pose, x=0.0, y=0.0).to_scene(*direction)
        return ShapeHandle(
            quantity=quantity,
            place=place,
            x=scene_x,
            y=scene_y,
            direction=direction,
            rate=rate,
            bends=bends,
            gap=gap,
        )

    def along_x(quantity: str, distance: float, rate: float) -> list[tuple[ShapeHandle, ...]]:
        """At both ends of an extent along the local x axis, this far [m] from the middle. If the
        front stays, the rear moves twice as far as if the middle did."""
        if front_stays:
            return [(at(quantity, 0, rate / 2, distance, 0.0, (1.0, 0.0)),)]
        ends = enumerate((1.0, -1.0))
        return [tuple(at(quantity, i, rate, sign * distance, 0.0, (sign, 0.0)) for i, sign in ends)]

    def along_y(
        quantity: str, distance: float, rate: float, x: float = 0.0
    ) -> list[tuple[ShapeHandle, ...]]:
        ends = enumerate((1.0, -1.0))
        return [tuple(at(quantity, i, rate, x, sign * distance, (0.0, sign)) for i, sign in ends)]

    def bending(quantity: str, vertex_x: float, aperture: float, upper_first: bool):
        """On a surface with its vertex at a local x [m]."""
        height = BENDING_HEIGHT * aperture / 2  # [m]
        x = vertex_x + _sag(node, quantity, height)  # [m]
        heights = (height, -height) if upper_first else (-height, height)
        return tuple(at(quantity, i, 1.0, x, y, (1.0, 0.0), True) for i, y in enumerate(heights))

    match _part(node):
        case Rectangle(width=width, height=height):
            return [along_x("width", width / 2, 2.0), along_y("height", height / 2, 2.0)]
        case Circle(radius=radius):
            return [along_x("radius", radius, 1.0)]
        case Ellipse(semi_axis_x=semi_axis_x, semi_axis_y=semi_axis_y):
            return [
                along_x("semi_axis_x", semi_axis_x, 1.0),
                along_y("semi_axis_y", semi_axis_y, 1.0),
            ]
        case Polygon(vertices=vertices):
            return [[(at("vertices", i, 1.0, x, y, None),)] for i, (x, y) in enumerate(vertices)]
        case DiffractionGrating(thickness=thickness, spacing=spacing, height=height):
            return [
                along_x("thickness", thickness / 2, 2.0),
                along_y("slit_count", height / 2, 2.0 / spacing),
            ]
        case LineSource(length=length) | Probe(length=length):
            return [along_y("length", length / 2, 2.0)]
        case GaussianBeam(waist=waist):  # where the amplitude is 1/e, not at the end of the line
            return [along_y("waist", waist, 1.0)]
        case Lens(clear_aperture=aperture, centre_thickness=thickness) as lens:
            half = thickness / 2  # [m]
            sags = (_sag(lens, name, aperture / 2) for name in ("radius_1", "radius_2"))  # [m]
            return [
                along_y("clear_aperture", aperture / 2, 2.0, x=sum(sags) / 2),
                along_x("centre_thickness", half, 2.0),
                # diagonally opposite, as the surfaces can be close to each other
                [
                    bending("radius_1", -half, aperture, True),
                    bending("radius_2", half, aperture, False),
                ],
            ]
        case CurvedMirror(clear_aperture=aperture, thickness=thickness) as mirror:
            rim_x = _sag(mirror, "radius", aperture / 2)  # [m] the middle of the rim
            return [
                along_y("clear_aperture", aperture / 2, 2.0, x=rim_x),
                along_x("thickness", thickness / 2, 2.0),
                [bending("radius", -thickness / 2, aperture, True)],
            ]
    return []


def _longer_side(node: ListedNode) -> float:
    """The longer side [m] of the box around a node."""
    if isinstance(node, Source):
        return node.shape.length
    if isinstance(node, Probe):
        return node.length
    x_min, x_max, y_min, y_max = local_bounds(node)
    return max(x_max - x_min, y_max - y_min)


def visible_handles(
    node: ListedNode,
    view: tuple[float, float, float, float],
    pixel_size: float,
    others: Iterable[Point] = (),
    front_stays: bool = False,
) -> tuple[ShapeHandle, ...]:
    """The shape handles of a node that a view shows. See the module docstring.

    Args:
        node: with its Pose.
        view: what the view shows [m], as (x_min, y_min, x_max, y_max).
        pixel_size: the zoom [m per logical pixel].
        others: where other handles are [m].
        front_stays: the node is on an Optical Axis.
    """
    groups = _places(node, pixel_size, front_stays)
    if not groups or _longer_side(node) < SMALLEST_NODE * pixel_size:
        return ()
    x_min, y_min, x_max, y_max = view
    margin = SHAPE_HANDLE_REACH * pixel_size  # [m]
    middle, clear = (node.pose.x, node.pose.y), CLEAR_CENTRE * pixel_size  # [m]
    taken, shown = list(others), []
    for group in groups:
        chosen = []
        for places in group:
            in_view = [
                place
                for place in places
                if x_min + margin <= place.x <= x_max - margin
                and y_min + margin <= place.y <= y_max - margin
            ]
            free = [
                place
                for place in in_view
                if not (place.bends and math.dist((place.x, place.y), middle) < clear)
                and all(
                    math.dist((place.x, place.y), other) >= HANDLE_DISTANCE * pixel_size
                    for other in (*taken, *((each.x, each.y) for each in chosen))
                )
            ]
            if free:
                chosen.append(free[0])
            elif in_view:  # too crowded: the whole group waits until the user zooms in
                chosen = []
                break
        shown += chosen
        taken += [(handle.x, handle.y) for handle in chosen]
    return tuple(shown)


def handle_on(node: ListedNode, handle: ShapeHandle) -> ShapeHandle:
    """Where a handle that is being dragged is on the reshaped node. A floating one keeps its gap,
    and so stays below the cursor."""
    same = next(
        place
        for group in _places(node, 0.0)
        for places in group
        for place in places
        if (place.quantity, place.place) == (handle.quantity, handle.place)
    )
    if same.direction is None:
        return same
    return replace(
        same,
        x=same.x + handle.gap * same.direction[0],
        y=same.y + handle.gap * same.direction[1],
        gap=handle.gap,
    )


# ============================================
# WHAT DRAGGING ONE DOES
# ============================================


@dataclass(frozen=True, kw_only=True)
class Reshaped:
    """What the drag of a shape handle gives."""

    node: ListedNode
    handle: ShapeHandle  # on this node
    text: str  # the new size for the user, "Clear aperture = 12.3 µm"


def handle_label(node: ListedNode, handle: ShapeHandle) -> str:
    """What a handle changes, as the Properties panel calls it."""
    fields = FIELDS[type(_part(node))]
    return next(field.label for field in fields if field.name == handle.quantity)


def _length_text(length: float) -> str:
    """A length [m] for the user."""
    return f"{field_text(round(length / MICROMETRE, 3))} µm"


def _last_valid(build: Build, start: float, target: float) -> float:
    """The target if it is valid, else the last valid value on the way there from a valid start."""
    if build(target) is not None:
        return target
    for _ in range(_BISECTIONS):
        middle = (start + target) / 2
        if build(middle) is None:
            target = middle
        else:
            start = middle
    return start


def _rounded(build: Build, value: float, step: float) -> float:
    """The valid multiple of a step nearest to a valid value, or the value itself if there is none
    beside it. Everything in m."""
    nearest = round_to_step(value, step)
    neighbours = sorted((nearest - step, nearest + step), key=lambda other: abs(other - value))
    for candidate in (nearest, *(round_to_step(other, step) for other in neighbours)):
        if build(candidate) is not None:
            return candidate
    return value


def reshaped(
    node: ListedNode,
    handle: ShapeHandle,
    shift: Point,
    pixel_size: float,
    step: float,
    straight: bool = False,
    exact: bool = False,
) -> Reshaped:
    """The node after its handle was dragged.

    Args:
        node: as it was when the drag began.
        handle: one of its handles then.
        shift: how far the cursor has moved since [m].
        pixel_size: the zoom [m per logical pixel], for the rounding of a radius, the pull of a
            flat surface, and the smallest size with ``exact``.
        step: the tidy step [m].
        straight: Shift is down: a vertex keeps its local x or y. Nothing for other handles.
        exact: Alt is down.
    """

    def build(value: object) -> ListedNode | None:
        return _with_size(node, handle.quantity, value)

    label = handle_label(node, handle)
    if handle.direction is None:
        value, stopped = _dragged_vertex(
            build, node, handle.place, shift, pixel_size, step, straight, exact
        )
        x, y = (_length_text(coordinate) for coordinate in value[handle.place])
        text = f"Vertex {handle.place + 1}: x = {x}, y = {y}"
    else:
        distance = shift[0] * handle.direction[0] + shift[1] * handle.direction[1]  # [m]
        if handle.quantity == "slit_count":
            wanted = getattr(_part(node), handle.quantity) + handle.rate * distance  # [-]
            value = min(max(round(wanted), 1), MAXIMUM_SLIT_COUNT)
            stopped = value != round(wanted)
        elif handle.bends:
            value, stopped = _bent_radius(build, node, handle, distance, pixel_size, step, exact)
        else:
            present = getattr(_part(node), handle.quantity)  # [m]
            wanted = present + handle.rate * distance  # [m]
            target = max(wanted, pixel_size if exact else step)  # [m] a size is never 0
            value = _last_valid(build, present, target)
            stopped = value != wanted
            if not exact:
                value = _rounded(build, value, step)
        if handle.quantity == "slit_count":
            text = f"{label} = {value}, {_length_text(_part(build(value)).height)} high"
        elif math.isinf(value):
            text = f"{label} = ∞ (flat)"
        else:
            text = f"{label} = {_length_text(value)}"
    changed = build(value)
    return Reshaped(
        node=changed, handle=handle_on(changed, handle), text=text + " (limit)" * stopped
    )


def _bent_radius(
    build: Build,
    node: Lens | CurvedMirror,
    handle: ShapeHandle,
    distance: float,
    pixel_size: float,
    step: float,
    exact: bool,
) -> tuple[float, bool]:
    """The radius [m] of a surface whose handle has moved by a distance [m] along the local x axis,
    and whether a limit stopped it."""
    height = BENDING_HEIGHT * node.clear_aperture / 2  # [m] h
    squash = 1.0 + getattr(node, CONIC_OF[handle.quantity])  # [-] 1 + K

    def radius_at(sag: float) -> float:
        if abs(sag) <= 1e-9 * height:  # R would be a billion times the aperture
            return math.inf
        if sag == present:  # as it is, because one that rounding makes smaller can be invalid
            return getattr(node, handle.quantity)
        return (squash * sag * sag + height * height) / (2 * sag)

    present = _sag(node, handle.quantity, height)  # [m]
    wanted = present + distance  # [m]
    if not exact and abs(wanted) <= FLAT_REACH * pixel_size:
        wanted = 0.0
    # Beyond half an ellipse the formula would give larger radii again, and beyond the straight
    # lines that a hyperbola approaches, radii of the other sign. A parabola has no such limit, but
    # like every size, |R| stays above 0.
    smallest = max(pixel_size if exact else step, math.sqrt(max(squash, 0.0)) * height)  # [m]
    furthest = height * height / smallest  # [m] the sag of that radius, times 1 + the root
    furthest /= 1.0 + math.sqrt(max(1.0 - squash * (height / smallest) ** 2, 0.0))
    target = min(max(wanted, -furthest), furthest)
    sag = _last_valid(lambda value: build(radius_at(value)), present, target)  # [m]
    radius, stopped = radius_at(sag), sag != wanted
    if exact or math.isinf(radius):
        return radius, stopped
    # |dR/ds| = |(1 + K) s² − h²| / (2 s²) [-]
    change = abs(squash * sag * sag - height * height) / (2 * sag * sag)  # [-]
    change_per_pixel = change * pixel_size  # [m]
    if change_per_pixel > step:
        step = round_number_below(change_per_pixel)
    return _rounded(build, radius, step), stopped


def _dragged_vertex(
    build: Build,
    node: BasicShape,
    index: int,
    shift: Point,
    pixel_size: float,
    step: float,
    straight: bool,
    exact: bool,
) -> tuple[tuple[Point, ...], bool]:
    """The local vertices [m] of a Polygon with one of them dragged, and whether a limit stopped
    it."""
    vertices = node.geometry.vertices
    x, y = vertices[index]  # [m]
    shift_x, shift_y = replace(node.pose, x=0.0, y=0.0).to_local(*shift)  # [m]
    if straight and abs(shift_x) >= abs(shift_y):
        shift_y = 0.0
    elif straight:
        shift_x = 0.0

    def vertices_at(fraction: float) -> tuple[Point, ...]:
        """With the vertex at a fraction of its way to the cursor, rounded."""
        moved = (x + fraction * shift_x, y + fraction * shift_y)  # [m]
        if not exact:  # with Shift, one coordinate stays as it was
            moved = tuple(
                old if change == 0.0 else round_to_step(new, step)
                for new, old, change in zip(moved, (x, y), (shift_x, shift_y), strict=True)
            )
        return (*vertices[:index], moved, *vertices[index + 1 :])

    if build(vertices_at(1.0)) is not None:
        return vertices_at(1.0), False
    step_back = (pixel_size if exact else step) / math.hypot(shift_x, shift_y)  # [-]
    borders = _critical_fractions(vertices, index, (shift_x, shift_y))
    for begin, end in reversed(list(zip(borders[:-1], borders[1:], strict=True))):
        middle = (begin + end) / 2
        # between two borders, either every point is valid or none is
        point = (x + middle * shift_x, y + middle * shift_y)
        exactly = (*vertices[:index], point, *vertices[index + 1 :])
        if build(exactly) is None:
            continue
        for count in range(1, _STEPS_BACK + 1):
            fraction = end - count * step_back
            if fraction <= begin:
                break
            if build(vertices_at(fraction)) is not None:
                return vertices_at(fraction), True
    return vertices, True


def _critical_fractions(vertices: tuple[Point, ...], index: int, shift: Point) -> list[float]:
    """The fractions [-] of a vertex's way at which a Polygon can become invalid or valid again,
    with 0 and 1, in order.

    That only happens where the vertex crosses the line through two others: one of its edges then
    meets a vertex, or it meets another edge, or its own two edges fall onto each other."""
    count = len(vertices)
    x, y = vertices[index]  # [m]
    before, after = (index - 1) % count, (index + 1) % count
    lines = {(end, other) for end in (before, after) for other in range(count)}
    lines |= {(other, (other + 1) % count) for other in range(count)}
    fractions = {0.0, 1.0}
    for first, second in lines:
        if index in (first, second) or first == second:
            continue
        (start_x, start_y), (end_x, end_y) = vertices[first], vertices[second]
        along_x, along_y = end_x - start_x, end_y - start_y  # [m]
        approach = along_x * shift[1] - along_y * shift[0]  # [m²]
        if approach != 0.0:
            offset = along_x * (y - start_y) - along_y * (x - start_x)  # [m²]
            fraction = -offset / approach
            if 0.0 < fraction < 1.0:
                fractions.add(fraction)
    return sorted(fractions)
