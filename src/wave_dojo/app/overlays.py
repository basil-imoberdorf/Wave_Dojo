"""Scene overlays without Qt (SPEC §6): the outline of every node, and which node is at a point.

**Outlines.** ``scene_outlines`` gives what is drawn over the waves, from below to above. Everything
is a ``Line`` in Scene coordinates [m], also what has a fixed size on the screen, such as the arrow
of a Source. That is why every function takes the ``pixel_size``, the zoom in m per logical pixel.
Curves become lines with as many points as this zoom needs (``CURVE_TOLERANCE``), so they show no
corners. The outlines of Optical Elements come from ``raster/geometry.py``, whose shapes the
rasterizer uses too: they are the true, smooth shapes, not the staircase of the cells. A Diffraction
grating has one line for every bar, or a single one around all of them where the bars would run into
each other on the screen (``FINEST_SPACING``).

``node_outlines`` works for any node, in the Scene or not. For the outline of a node somewhere else,
give it the node with another Pose.

**Order, from below to above:** Optical Elements in tree order, Optical Axes, Probes, Sources. So
a Source over a Lens stays visible, and can be clicked. What is Switched off lies below all that is
on, in the same order: one of two Lenses in the same place is on, and that is the one to see and to
click.

**Hit testing.** ``node_at_point`` goes through the same order from above. Sources, Probes and
Optical Axes are thin, so they are hit within ``HIT_DISTANCE`` of what is drawn. An Optical Element
is hit anywhere inside, a Diffraction grating also in its slits. Only where there is none, one whose
outline is within that distance counts, so that a thin one can be hit too.

Only NumPy, no caching: ``gui/overlays.py`` keeps the outlines until the Scene or the zoom changes.
"""

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from enum import Enum, auto

import numpy as np

from wave_dojo.app.edits import SCENE_PATH, NodeGroup, NodePath
from wave_dojo.app.project_tree import placed_element_paths
from wave_dojo.model import (
    BasicShape,
    Circle,
    CustomIndexMaterial,
    DiffractionGrating,
    EdgeKind,
    MaterialKind,
    OpticalAxis,
    PointSource,
    Pose,
    Probe,
    Project,
    Rectangle,
    Scene,
    Source,
)
from wave_dojo.raster.geometry import PlacedElement, covers, outlines

CURVE_TOLERANCE = 0.05  # [px] a drawn curve is nowhere further from the true one
FINEST_SPACING = 8.0  # [px] a finer Diffraction grating is drawn as one rectangle
HIT_DISTANCE = 6.0  # [px] a line is hit from this far away
POINT_SOURCE_RADIUS = 5.0  # [px] of its dot
ARROW_LENGTH = 34.0  # [px] from a Source's line to the tip
ARROW_HEAD_LENGTH = 11.0  # [px]
ARROW_HEAD_WIDTH = 10.0  # [px]
MINIMUM_AXIS_LENGTH = 40.0  # [px] an Optical Axis is drawn at least this long


class OverlayStyle(Enum):
    """What an outline shows, which decides its colour (``gui/overlays.py``)."""

    TRANSPARENT = auto()
    REFLECTIVE = auto()  # an Edge or an Optical Element
    ABSORBING = auto()  # an Edge or an Optical Element
    PERIODIC = auto()
    SOURCE = auto()
    PROBE = auto()
    OPTICAL_AXIS = auto()  # dashed


@dataclass(frozen=True, eq=False)
class Line:
    """A line through points, or the polygon they enclose."""

    points: np.ndarray  # [m] (count, 2), Scene coordinates
    closed: bool = False  # the last point is connected to the first
    filled: bool = False  # only for small, closed ones

    def distance_to(self, x: float, y: float) -> float:
        """The shortest distance [m] between a point [m] and the line."""
        starts = self.points
        ends = np.roll(starts, -1, axis=0)
        if not self.closed:
            starts, ends = starts[:-1], ends[:-1]
        along = ends - starts  # [m]
        to_point = np.array([x, y]) - starts  # [m]
        length_squared = np.maximum((along**2).sum(axis=1), np.finfo(float).tiny)  # [m²]
        fraction = np.clip((to_point * along).sum(axis=1) / length_squared, 0.0, 1.0)  # [-]
        nearest = to_point - fraction[:, None] * along  # [m]
        return math.sqrt((nearest**2).sum(axis=1).min())


@dataclass(frozen=True, eq=False, kw_only=True)
class Outline:
    """What is drawn for one node, or for one Edge."""

    path: NodePath  # of an Edge: the Scene's
    style: OverlayStyle
    lines: tuple[Line, ...]
    switched_off: bool = False  # drawn pale and dashed


# ============================================
# OUTLINES
# ============================================

_EDGE_STYLES = {
    EdgeKind.REFLECTIVE: OverlayStyle.REFLECTIVE,
    EdgeKind.ABSORBING: OverlayStyle.ABSORBING,
    None: OverlayStyle.PERIODIC,
}
_MATERIAL_STYLES = {
    MaterialKind.TRANSPARENT: OverlayStyle.TRANSPARENT,
    MaterialKind.REFLECTIVE: OverlayStyle.REFLECTIVE,
    MaterialKind.ABSORBING: OverlayStyle.ABSORBING,
}


def _line(pose: Pose, local_x, local_y, closed: bool = False, filled: bool = False) -> Line:
    """A Line through points [m] given in a Pose's local frame."""
    x, y = pose.to_scene(np.asarray(local_x, dtype=float), np.asarray(local_y, dtype=float))
    return Line(np.column_stack([x, y]), closed, filled)


def edge_outlines(scene: Scene) -> tuple[Outline, ...]:
    """The four Edges, along the border of the visible Scene."""
    width, height, edges = scene.width, scene.height, scene.edges
    return tuple(
        Outline(path=SCENE_PATH, style=_EDGE_STYLES[kind], lines=(Line(np.array(ends)),))
        for kind, ends in (
            (edges.left, [(0.0, 0.0), (0.0, height)]),
            (edges.right, [(width, 0.0), (width, height)]),
            (edges.bottom, [(0.0, 0.0), (width, 0.0)]),
            (edges.top, [(0.0, height), (width, height)]),
        )
    )


def _element_lines(element: PlacedElement, pixel_size: float) -> tuple[Line, ...]:
    geometry = getattr(element, "geometry", None)
    if isinstance(geometry, DiffractionGrating) and geometry.spacing < FINEST_SPACING * pixel_size:
        whole = Rectangle(width=geometry.thickness, height=geometry.height)
        element = replace(element, geometry=whole)
    lines = outlines(element, CURVE_TOLERANCE * pixel_size)  # [m]
    # all at once: a grating can have a hundred bars, and this runs at every step of a drag
    local_x, local_y = (np.concatenate(each) for each in zip(*lines, strict=True))  # [m]
    points = _line(element.pose, local_x, local_y).points  # [m]
    ends = np.cumsum([len(each) for each, _ in lines])  # [-]
    return tuple(Line(part, closed=True) for part in np.split(points, ends[:-1]))


def _source_lines(source: Source, pixel_size: float) -> tuple[Line, ...]:
    """A dot, or the emitting line with an arrow in every direction it emits to."""
    pose, shape = source.pose, source.shape
    if isinstance(shape, PointSource):
        dot = Circle(radius=POINT_SOURCE_RADIUS * pixel_size)
        element = BasicShape(geometry=dot, material=CustomIndexMaterial(refractive_index=1.0))
        ((local_x, local_y),) = outlines(element, CURVE_TOLERANCE * pixel_size)  # [m]
        return (_line(pose, local_x, local_y, closed=True, filled=True),)
    half_length = shape.length / 2  # [m]
    lines = [_line(pose, [0.0, 0.0], [-half_length, half_length])]
    tip = ARROW_LENGTH * pixel_size  # [m]
    neck = (ARROW_LENGTH - ARROW_HEAD_LENGTH) * pixel_size  # [m]
    half_width = ARROW_HEAD_WIDTH / 2 * pixel_size  # [m]
    for direction in (1.0,) if shape.one_sided else (1.0, -1.0):
        head_x = [direction * neck, direction * tip, direction * neck]  # [m]
        lines += [
            _line(pose, [0.0, direction * neck], [0.0, 0.0]),
            _line(pose, head_x, [-half_width, 0.0, half_width], closed=True, filled=True),
        ]
    return tuple(lines)


def axis_line(axis: OpticalAxis, pixel_size: float, scene: Scene) -> Line:
    """From the axis origin, where the first Gap begins, to the border of the Scene, or to the
    last attached element if that is further."""
    direction = (math.cos(axis.pose.angle), math.sin(axis.pose.angle))  # [-]
    end = MINIMUM_AXIS_LENGTH * pixel_size  # [m] along the axis
    exits = [  # [m] where the axis reaches the far border along x and along y
        ((size if component > 0 else 0.0) - start) / component
        for start, component, size in (
            (axis.pose.x, direction[0], scene.width),
            (axis.pose.y, direction[1], scene.height),
        )
        if abs(component) > 1e-9
    ]
    rear = axis.vertices()[-1][1] if axis.entries else 0.0  # [m] of the last element
    return _line(axis.pose, [0.0, max(end, min(exits), rear)], [0.0, 0.0])


def node_outlines(
    node: PlacedElement | OpticalAxis | Source | Probe,
    path: NodePath,
    pixel_size: float,
    scene: Scene,
) -> tuple[Outline, ...]:
    """What is drawn for a node: one Outline, and for an Optical Axis also those of its elements,
    which come first.

    Args:
        node: with the Pose to draw it at. It needn't be in the Scene.
        path: its path in the Project tree, or the one it would get.
        pixel_size: the zoom [m per logical pixel].
        scene: for its size, which decides how far an Optical Axis is drawn.
    """
    attached = ()
    if isinstance(node, OpticalAxis):
        attached = tuple(
            _element_outline(element, NodePath(path.group, path.index, index), pixel_size)
            for index, element in enumerate(node.placed_elements())
        )
        lines, style = (axis_line(node, pixel_size, scene),), OverlayStyle.OPTICAL_AXIS
    elif isinstance(node, Source):
        lines, style = _source_lines(node, pixel_size), OverlayStyle.SOURCE
    elif isinstance(node, Probe):
        lines, style = (Line(np.array(node.endpoints())),), OverlayStyle.PROBE
    else:
        return (_element_outline(node, path, pixel_size),)
    own = Outline(path=path, style=style, lines=lines, switched_off=not node.enabled)
    return (*attached, own)


def _element_outline(element: PlacedElement, path: NodePath, pixel_size: float) -> Outline:
    return Outline(
        path=path,
        style=_MATERIAL_STYLES[element.material.kind],
        lines=_element_lines(element, pixel_size),
        switched_off=not element.enabled,
    )


# hit near their line, and drawn above the Optical Elements in this order
_THIN_STYLES = (OverlayStyle.OPTICAL_AXIS, OverlayStyle.PROBE, OverlayStyle.SOURCE)


def _layer(outline: Outline) -> tuple[bool, int]:
    """Lower for what is drawn below: first whether it is on, then 0 for the Optical Elements and
    more for what is drawn above them."""
    kind = _THIN_STYLES.index(outline.style) + 1 if outline.style in _THIN_STYLES else 0
    return (not outline.switched_off, kind)


def scene_outlines(scene: Scene, pixel_size: float) -> tuple[Outline, ...]:
    """The outlines of all nodes, from below to above. The Edges are apart (``edge_outlines``)."""
    outlines = [
        outline
        for group in (NodeGroup.OPTICAL_ELEMENTS, NodeGroup.PROBES, NodeGroup.SOURCES)
        for index, node in enumerate(getattr(scene, group))
        for outline in node_outlines(node, NodePath(group, index), pixel_size, scene)
    ]
    # the tree has each Optical Axis among the elements; the order within each layer stays
    return tuple(sorted(outlines, key=_layer))


# ============================================
# HIT TESTING
# ============================================


def _nearest(outlines: Iterable[Outline], x: float, y: float, reach: float) -> NodePath | None:
    """The outline nearest to a point [m], within a reach [m]. Of equally near ones the upper."""
    path = None
    for outline in outlines:
        distance = min(line.distance_to(x, y) for line in outline.lines)  # [m]
        if distance <= reach:
            path, reach = outline.path, distance
    return path


def node_at_point(project: Project, x: float, y: float, pixel_size: float) -> NodePath | None:
    """The topmost node at a point of the Scene, or None. One that is Switched off only where
    nothing that is on can be hit.

    Args:
        project: its Scene is searched.
        x, y: the point [m], which may lie outside the visible Scene.
        pixel_size: the zoom [m per logical pixel], for the distance from which a line is hit.
    """
    scene = project.scene
    outlines = scene_outlines(scene, pixel_size)
    placed = tuple(zip(placed_element_paths(project), scene.placed_optical_elements(), strict=True))
    for enabled in (True, False):
        path = _topmost_at(
            [outline for outline in outlines if outline.switched_off is not enabled],
            [(path, element) for path, element in placed if element.enabled is enabled],
            x,
            y,
            HIT_DISTANCE * pixel_size,
        )
        if path is not None:
            return path
    return None


def _topmost_at(
    outlines: Sequence[Outline],
    placed: Sequence[tuple[NodePath, PlacedElement]],
    x: float,
    y: float,
    reach: float,
) -> NodePath | None:
    """The topmost of these nodes at a point [m]. Both lists go from below to above. ``reach`` [m]
    is the distance from which a line is hit."""
    for style in reversed(_THIN_STYLES):
        same_kind = [outline for outline in outlines if outline.style is style]
        if (path := _nearest(same_kind, x, y, reach)) is not None:
            return path
    for path, element in reversed(placed):
        if covers(element, *element.pose.to_local(x, y)):
            return path
    elements = [outline for outline in outlines if outline.style not in _THIN_STYLES]
    return _nearest(elements, x, y, reach)


# ============================================
# CLIPPING
# ============================================


@dataclass(frozen=True, eq=False)
class Piece:
    """A connected part of a Line that lies within a rectangle."""

    points: np.ndarray  # [m] (count, 2)
    closed: bool  # the whole of a closed Line
    start: float  # [m] along the Line to the first point, which keeps dashes in place


def pieces_within(line: Line, rectangle: tuple[float, float, float, float]) -> Iterator[Piece]:
    """The parts of a Line within (x_min, y_min, x_max, y_max) [m].

    At a deep zoom an outline is up to a million pixels long, which would be slow to draw and
    too much for the coordinates of a painter.
    """
    low, high = np.array(rectangle[:2]), np.array(rectangle[2:])  # [m]
    points = line.points
    if np.all(points >= low) and np.all(points <= high):
        yield Piece(points, line.closed, 0.0)
        return
    if line.closed:
        points = np.concatenate([points, points[:1]])
    starts, along = points[:-1], np.diff(points, axis=0)  # [m]
    # each segment is start + t · along, and lies between two borders for t in [first, last]
    with np.errstate(divide="ignore", invalid="ignore"):
        at_low, at_high = (low - starts) / along, (high - starts) / along  # [-]
    parallel = along == 0.0
    within = (starts >= low) & (starts <= high)
    enter = np.where(parallel, np.where(within, -np.inf, np.inf), np.minimum(at_low, at_high))
    leave = np.where(parallel, np.where(within, np.inf, -np.inf), np.maximum(at_low, at_high))
    first = np.maximum(enter.max(axis=1), 0.0)  # [-]
    last = np.minimum(leave.min(axis=1), 1.0)  # [-]
    visible = np.flatnonzero(first <= last)
    if not len(visible):
        return
    lengths = np.hypot(along[:, 0], along[:, 1])  # [m]
    distances = np.concatenate([[0.0], np.cumsum(lengths)])  # [m] along the Line to each point
    # a new piece begins where the line comes back in
    follows = (np.diff(visible) == 1) & (last[visible[:-1]] == 1.0) & (first[visible[1:]] == 0.0)
    for run in np.split(visible, np.flatnonzero(~follows) + 1):
        begin, end = run[0], run[-1]
        yield Piece(
            np.concatenate(
                [
                    starts[begin : begin + 1] + first[begin] * along[begin],
                    points[begin + 1 : end + 1],
                    starts[end : end + 1] + last[end] * along[end],
                ]
            ),
            closed=False,
            start=float(distances[begin] + first[begin] * lengths[begin]),
        )


def all_pieces_within(
    lines: Sequence[Line], rectangle: tuple[float, float, float, float]
) -> list[Piece]:
    """``pieces_within`` for many Lines, such as the bars of a Diffraction grating. Those that lie
    wholly inside or wholly beside the rectangle, which are most of them, are told apart at once."""
    if not lines:
        return []
    points = np.concatenate([line.points for line in lines])  # [m]
    counts = [len(line.points) for line in lines]  # [-]
    firsts = np.cumsum([0, *counts[:-1]])  # [-] index of each Line's first point
    lowest = np.minimum.reduceat(points, firsts)  # [m] the corners of each Line's box
    highest = np.maximum.reduceat(points, firsts)  # [m]
    low, high = np.array(rectangle[:2]), np.array(rectangle[2:])  # [m]
    inside = ((lowest >= low) & (highest <= high)).all(axis=1).tolist()
    beside = ((highest < low) | (lowest > high)).any(axis=1).tolist()
    pieces = []
    for line, is_inside, is_beside in zip(lines, inside, beside, strict=True):
        if is_inside:
            pieces.append(Piece(line.points, line.closed, 0.0))
        elif not is_beside:
            pieces.extend(pieces_within(line, rectangle))
    return pieces
