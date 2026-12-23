"""What attracts a dragged node, apart from the centre line and Optical Axes: the focal points and
the positions of the other nodes (SPEC §6, *Snapping to other nodes*). Without Qt.

**The order.** Several things may be near at once:

1. **Across:** an Optical Axis, else the Scene's centre line, decides how high the node is. With
   Shift it is the line that the node moves along. ``node_dragging.py`` does this first and asks
   here only for the way that is left.
2. **Along that line** the kinds come in the order of ``ORDER``: focal points, then positions.
   Among equals the nearest wins (``ranked``).
3. If nothing is within reach, ``node_dragging.py`` rounds to the tidy step. What snaps is never
   rounded.

Away from every line, a focal point decides x and y together. Positions attract in x and in y,
independently.

*To change it:* the order of focal points and positions is ``ORDER``, and the reach ``REACH``. For
focal points to win over the centre line, ``free_placement`` in ``node_dragging.py`` would have to
ask here before ``resting_point``.

**Focal points** (class ``Focus``). A dragged node brings its own along: a Lens or Curved Mirror its
marks, a Point Source or Probe its position, which is the middle of the Probe. It snaps to where one
of them meets one of another node (``_meet``):

- a Point Source and any mark, crosshair or dot, whichever of the two nodes is dragged,
- two crosshairs, if the light of both comes from opposite sides. Then one element makes parallel
  what the other has focused. Two foci with light from the same side have no use together,
- a dragged Probe and any mark, to measure across it. A dragged Lens is not attracted by a Probe.

*On an Optical Axis* the Lenses act together. The dragged element stands in a slot between the
others. All Lenses in front of the slot have a common focal point, and so have all behind it. The
marks of a single Lens in the middle of others say nothing about the light there, so they don't
attract. If only one element is on one side, it has its Expected focus too. If a Point Source is in
the same slot, it counts as well. With Shift, all dragged elements bring their common focal points.

**What doesn't attract:**

- what is Switched off. Its marks aren't drawn either,
- what is outside the view that the cursor is in, as nobody could see why the node jumps,
- the node itself, and all that moves along with it,
- on an Optical Axis, the positions of the elements on it. Two can't be in the same place, and a
  Source or Probe in the middle of a Lens has no use,
- an Optical Axis as such: its line does already, and its origin is no special place. A dragged one
  is attracted only across its line, and only if it is horizontal or vertical,
- a place where the node doesn't fit between its neighbours. The caller leaves it out and takes the
  next one of ``ranked``.

**No flicker.** The result depends on the cursor alone, not on the way there. So there is one point
between two targets where the node jumps from one to the other, and no place where it can't decide.

**Speed.** ``Surroundings`` is made once when a drag begins, and finds focal points when they are
first needed. After that, a move of the mouse only compares numbers.

Positions are in m, in the Scene, and directions are unit vectors.
"""

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import cached_property

from wave_dojo.app.conversions import tidy_step
from wave_dojo.app.edits import ListedNode, NodeGroup, NodePath, display_name
from wave_dojo.app.focal_points import FocalPoint, focal_points, system_focal_points
from wave_dojo.app.ray_matrices import lens_system
from wave_dojo.model import CurvedMirror, Lens, OpticalAxis, PointSource, Probe, Project, Source

type View = tuple[float, float, float, float]  # [m] (x_min, y_min, x_max, y_max) of what it shows
type Point = tuple[float, float]  # [m] in the Scene

REACH = 6.0  # [px] other nodes attract from this far away
SAME_PLACE = 1e-12  # [m] what moves by less than this has stayed where it was
SNAP_PRECISION = 1e-15  # [m] what snaps is only freed from float noise
OPPOSITE = -1e-9  # [-] cosine between two directions: below this they are opposed


class Attraction(Enum):
    """Why a node snaps."""

    FOCAL_POINT = auto()  # two focal points meet, or one and a Point Source
    POSITION = auto()  # the node has the x or y of another one, or is beside it on an axis


ORDER = (Attraction.FOCAL_POINT, Attraction.POSITION)  # the first one wins, however far away


# ============================================
# THE RULE
# ============================================


@dataclass(frozen=True, kw_only=True)
class Snap:
    """What a node has snapped to, for the user."""

    kind: Attraction
    point: Point  # [m] where the focal points meet, or the position of the other node
    text: str  # "at the focal point of Lens 1"


@dataclass(frozen=True, kw_only=True)
class Attractor:
    """A place that attracts a node."""

    distance: float  # [m] between it and where the cursor would put the node
    place: float | Point  # [m] where the node goes: along a line, or in the Scene
    snap: Snap
    aside: float = 0.0  # [m] how far away the other node is. Of two at the same place, for the text


def ranked(attractors: Iterable[Attractor], reach: float) -> list[Attractor]:
    """Those within reach [m], the winner first: by ``ORDER``, then the nearest."""
    return sorted(
        (each for each in attractors if each.distance <= reach),
        key=lambda each: (
            ORDER.index(each.snap.kind),
            round(each.distance / SAME_PLACE),  # without float noise
            each.aside,
        ),
    )


# ============================================
# FOCAL POINTS
# ============================================


class FocusKind(Enum):
    """What a Focus is."""

    POINT_SOURCE = auto()
    PROBE = auto()  # its middle
    FOCAL_POINT = auto()  # a crosshair
    EXPECTED_FOCUS = auto()  # a dot


@dataclass(frozen=True, kw_only=True)
class Focus:
    """A focal point, an Expected focus, a Point Source, or the middle of a Probe."""

    kind: FocusKind
    x: float  # [m] in the Scene. Of a dragged node: from its position
    y: float  # [m]
    direction: Point = (0.0, 0.0)  # [-] in which the light goes that is focused there
    is_virtual: bool = False
    owner: str  # "Lens 1", "the 3 Lenses in front"

    @property
    def label(self) -> str:
        if self.kind is FocusKind.EXPECTED_FOCUS:
            return "expected focus"
        return "virtual focal point" if self.is_virtual else "focal point"


def _meet(own: Focus, other: Focus) -> bool:
    """Whether it is of any use that these two are in the same place. ``own`` is dragged."""
    if FocusKind.PROBE in (own.kind, other.kind):
        return other.kind in (FocusKind.FOCAL_POINT, FocusKind.EXPECTED_FOCUS)
    if FocusKind.POINT_SOURCE in (own.kind, other.kind):
        return own.kind is not other.kind
    if FocusKind.EXPECTED_FOCUS in (own.kind, other.kind):
        return False  # it belongs to parallel light, which is not what the other one gets
    return math.sumprod(own.direction, other.direction) < OPPOSITE


def _meeting_text(own: Focus, other: Focus) -> str:
    if own.kind in (FocusKind.POINT_SOURCE, FocusKind.PROBE):
        return f"at the {other.label} of {other.owner}"
    if other.kind is FocusKind.POINT_SOURCE:
        return f"{own.label} on {other.owner}"
    return f"focal point meets that of {other.owner}"


def _foci(
    points: Iterable[FocalPoint], frame: OpticalAxis | Lens | CurvedMirror, owner: str
) -> tuple[Focus, ...]:
    """FocalPoints with their places in the Scene.

    Args:
        points: on the x axis of the frame.
        frame: has the Pose: an element, or the Optical Axis of a system.
        owner: for the user.
    """
    along = (math.cos(frame.pose.angle), math.sin(frame.pose.angle))  # [-]
    found = []
    for point in points:
        # a mirror sends the light back to where it came from
        sign = 1.0 if point.from_front and not isinstance(frame, CurvedMirror) else -1.0  # [-]
        for kind, local_x, is_virtual in (
            (FocusKind.FOCAL_POINT, point.local_x, point.is_virtual),
            (FocusKind.EXPECTED_FOCUS, point.expected_local_x, False),
        ):
            if local_x is not None and math.isfinite(local_x):
                x, y = frame.pose.to_scene(local_x, 0.0)  # [m]
                direction = (sign * along[0], sign * along[1])  # [-]
                found.append(
                    Focus(
                        kind=kind, x=x, y=y, direction=direction, is_virtual=is_virtual, owner=owner
                    )
                )
    return tuple(found)


def _foci_of(node: ListedNode, wavelength: float) -> tuple[Focus, ...]:
    """What a node on its own has: the marks of a Lens or Curved Mirror that is on, or the position
    of a Point Source or Probe. The Design Wavelength is in m."""
    if isinstance(node, Probe):
        name = display_name(node)
        return (Focus(kind=FocusKind.PROBE, x=node.pose.x, y=node.pose.y, owner=name),)
    if isinstance(node, Source) and isinstance(node.shape, PointSource):
        name = display_name(node)
        return (Focus(kind=FocusKind.POINT_SOURCE, x=node.pose.x, y=node.pose.y, owner=name),)
    if isinstance(node, Lens | CurvedMirror) and node.enabled:
        return _foci(focal_points(node, wavelength), node, display_name(node))
    return ()


def _foci_of_run(
    axis: OpticalAxis, wavelength: float, first: int, end: int | None, where: str
) -> tuple[Focus, ...]:
    """What all elements on an Optical Axis from ``first`` up to, but without, ``end`` have
    together. Empty if something else than Lenses is among several, or if they are afocal.

    ``where`` says for the user which Lenses these are: "in front"."""
    on = [element for element in axis.placed_elements()[first:end] if element.enabled]
    if len(on) == 1:
        return _foci_of(on[0], wavelength)
    system = lens_system(axis, wavelength, first, end)
    if system is None:
        return ()
    return _foci(system_focal_points(system), axis, f"the {system.lens_count} Lenses {where}")


def _from(position: Point, foci: Iterable[Focus]) -> tuple[Focus, ...]:
    """The same, counted from the position [m] of the node that brings them along."""
    return tuple(replace(each, x=each.x - position[0], y=each.y - position[1]) for each in foci)


def own_foci(node: ListedNode, wavelength: float) -> tuple[Focus, ...]:
    """What a dragged node brings along, counted from its position."""
    if isinstance(node, OpticalAxis):
        return ()
    return _from((node.pose.x, node.pose.y), _foci_of(node, wavelength))


def own_foci_with_those_behind(
    axis: OpticalAxis, index: int, wavelength: float
) -> tuple[Focus, ...]:
    """What an element on an Optical Axis and all behind it bring along together, counted from the
    position of that element."""
    pose = axis.placed_elements()[index].pose
    return _from((pose.x, pose.y), _foci_of_run(axis, wavelength, index, None, "behind"))


# ============================================
# WHAT IS AROUND THE DRAGGED NODE
# ============================================


@dataclass(frozen=True)
class _Position:
    """Where another node is."""

    point: Point  # [m]
    name: str
    axis_path: NodePath | None  # the Optical Axis that it is on


@dataclass(frozen=True)
class _Slot:
    """The room between two neighbours on an Optical Axis, counting only what is on."""

    front: float  # [m] along the axis, where it begins. −∞ if nothing is in front
    rear: float  # [m] ∞ if nothing is behind
    foci: tuple[Focus, ...]  # of all in front together, and of all behind together

    def contains(self, along: float) -> bool:
        return self.front - SAME_PLACE <= along <= self.rear + SAME_PLACE


def _slot(axis: OpticalAxis, index: int, wavelength: float) -> _Slot:
    """The slot in front of the element with this index, or behind the last one."""
    front, rear = -math.inf, math.inf  # [m]
    for number, (begin, end) in enumerate(axis.vertices()):
        if not (axis.enabled and axis.entries[number].element.enabled):
            continue
        if number < index:
            front = end
        elif rear == math.inf:
            rear = begin
    foci = []
    # of those in front only the light that goes on, of those behind only that which comes back
    for first, end, where, sign in ((0, index, "in front", 1.0), (index, None, "behind", -1.0)):
        along_axis = (sign * math.cos(axis.pose.angle), sign * math.sin(axis.pose.angle))  # [-]
        for focus in _foci_of_run(axis, wavelength, first, end, where):
            if math.sumprod(focus.direction, along_axis) > 0:
                foci.append(focus)
    return _Slot(front, rear, tuple(foci))


class Surroundings:
    """All that can attract a node, as long as it is being dragged.

    Args:
        project: with all nodes.
        axes: every Optical Axis with its path, without the dragged node (``edits.axes_without``).
        path: the dragged node, if it is in the Project. None: it is new.
    """

    def __init__(
        self,
        project: Project,
        axes: Iterable[tuple[NodePath, OpticalAxis]],
        path: NodePath | None = None,
    ) -> None:
        scene = project.scene
        self._wavelength = scene.design_wavelength  # [m]
        self._tolerance = tidy_step(scene.design_wavelength) / 2  # [m] no drag tells these apart
        dragged = None if path is None or path.is_attached else path
        # a dragged Optical Axis takes all that is on it along
        self._axes = tuple((each, axis) for each, axis in axes if each != dragged)
        self._free = tuple(  # what is on, on no axis, and stays where it is
            node
            for group, nodes in (
                (NodeGroup.OPTICAL_ELEMENTS, scene.optical_elements),
                (NodeGroup.SOURCES, scene.sources),
                (NodeGroup.PROBES, scene.probes),
            )
            for index, node in enumerate(nodes)
            if not isinstance(node, OpticalAxis)
            and node.enabled
            and NodePath(group, index) != dragged
        )
        self._positions = tuple(
            _Position((node.pose.x, node.pose.y), display_name(node), axis_path)
            for axis_path, nodes in (
                (None, self._free),
                *((each, axis.placed_elements()) for each, axis in self._axes),
            )
            for node in nodes
            if node.enabled
        )
        self._slots: dict[tuple[NodePath, int, int], _Slot] = {}

    @cached_property
    def _free_foci(self) -> tuple[Focus, ...]:
        """Of everything that is on no Optical Axis."""
        return tuple(focus for node in self._free for focus in _foci_of(node, self._wavelength))

    @cached_property
    def _axis_foci(self) -> tuple[Focus, ...]:
        """All places on the Optical Axes where a Point Source gives parallel light on one side, and
        where parallel light is focused: in every slot the focal points that lie in it. In front of
        all elements and behind all, it is their common focal point wherever it lies, as that is
        what the axis shows."""
        found = []
        for _, axis in self._axes:
            on = [index for index, each in enumerate(axis.placed_elements()) if each.enabled]
            for index in (*on, len(axis.entries)) if on else ():
                slot = _slot(axis, index, self._wavelength)
                at_an_end = math.isinf(slot.front) or math.isinf(slot.rear)
                found += [
                    focus
                    for focus in slot.foci
                    if at_an_end or slot.contains(axis.pose.to_local(focus.x, focus.y)[0])
                ]
        return tuple(found)

    def _meetings(
        self, own: tuple[Focus, ...], others: Iterable[Focus], view: View
    ) -> Iterator[tuple[Point, Snap]]:
        """Where the dragged node would be [m] with one of its focal points on another one that the
        view shows."""
        for other in others:
            if not _shows(view, (other.x, other.y)):
                continue
            for focus in own:
                if _meet(focus, other):
                    yield (
                        (other.x - focus.x, other.y - focus.y),
                        Snap(
                            kind=Attraction.FOCAL_POINT,
                            point=(other.x, other.y),
                            text=_meeting_text(focus, other),
                        ),
                    )

    def _others_for(self, own: tuple[Focus, ...]) -> tuple[Focus, ...]:
        """The focal points that a node on no Optical Axis can meet. An axis only offers them to a
        Point Source or Probe, as an element that is on its line becomes a part of it."""
        if not own:
            return ()
        is_a_point = own[0].kind in (FocusKind.POINT_SOURCE, FocusKind.PROBE)
        return self._free_foci + (self._axis_foci if is_a_point else ())

    def near_point(
        self,
        own: tuple[Focus, ...],
        point: Point,
        reach: float,
        view: View,
        in_x: bool = True,
        in_y: bool = True,
    ) -> tuple[float | None, float | None, tuple[Snap, ...]]:
        """Where a node on no Optical Axis snaps to.

        Args:
            own: what it brings along (``own_foci``).
            point: where it would be [m].
            reach: [m].
            view: what the view with the cursor shows. Nothing outside it attracts.
            in_x, in_y: whether the node can be moved that way. The other coordinate stays.

        Returns:
            x and y [m], each None if nothing attracts that way, and what it has snapped to.
        """
        x, y = point
        meetings = []
        for (goal_x, goal_y), snap in self._meetings(own, self._others_for(own), view):
            away_x, away_y = goal_x - x, goal_y - y  # [m]
            if not in_x and abs(away_x) > self._tolerance:
                continue
            if not in_y and abs(away_y) > self._tolerance:
                continue
            distance = math.hypot(away_x * in_x, away_y * in_y)  # [m]
            meetings.append(Attractor(distance=distance, place=(goal_x, goal_y), snap=snap))
        best_in = []  # the best position in x, and in y
        for axis, name, allowed in ((0, "x", in_x), (1, "y", in_y)):
            positions = [
                Attractor(
                    distance=abs(other.point[axis] - point[axis]),
                    place=other.point[axis],
                    snap=Snap(
                        kind=Attraction.POSITION,
                        point=other.point,
                        text=f"same {name} as {other.name}",
                    ),
                    aside=abs(other.point[1 - axis] - point[1 - axis]),
                )
                for other in self._positions
                if allowed and _shows(view, other.point)
            ]
            best_in.append(next(iter(ranked(positions, reach)), None))
        found = ranked((*meetings, *(each for each in best_in if each is not None)), reach)
        if not found:
            return None, None, ()
        if found[0].snap.kind is Attraction.FOCAL_POINT:
            goal_x, goal_y = found[0].place
            return goal_x if in_x else None, goal_y if in_y else None, (found[0].snap,)
        snapped_x, snapped_y = (None if each is None else each.place for each in best_in)
        return snapped_x, snapped_y, tuple(each.snap for each in best_in if each is not None)

    def _along(
        self,
        axis: OpticalAxis,
        meetings: Iterable[tuple[Point, Snap]],
        positions: Iterable[_Position],
        along: float,
        reach: float,
        view: View,
    ) -> list[Attractor]:
        """What attracts a node on the line of an Optical Axis that would be at ``along`` [m]."""
        attractors = []
        for goal, snap in meetings:
            place, across = axis.pose.to_local(*goal)  # [m]
            if abs(across) <= self._tolerance:
                attractors.append(Attractor(distance=abs(place - along), place=place, snap=snap))
        same = "beside"
        if abs(math.sin(axis.pose.angle)) < 1e-9:
            same = "same x as"
        elif abs(math.cos(axis.pose.angle)) < 1e-9:
            same = "same y as"
        for other in positions:
            if _shows(view, other.point):
                place, across = axis.pose.to_local(*other.point)  # [m]
                attractors.append(
                    Attractor(
                        distance=abs(place - along),
                        place=place,
                        snap=Snap(
                            kind=Attraction.POSITION,
                            point=other.point,
                            text=f"{same} {other.name}",
                        ),
                        aside=abs(across),
                    )
                )
        return ranked(attractors, reach)

    def on_line_of(
        self,
        axis_path: NodePath,
        axis: OpticalAxis,
        own: tuple[Focus, ...],
        along: float,
        reach: float,
        view: View,
    ) -> list[Attractor]:
        """What attracts a Source or Probe on the line of an Optical Axis, the winner first. The
        ``place`` counts along the axis from its origin. The other arguments are those of
        ``in_slot``."""
        meetings = self._meetings(own, self._others_for(own), view)
        positions = [each for each in self._positions if each.axis_path != axis_path]
        return self._along(axis, meetings, positions, along, reach, view)

    def in_slot(
        self,
        axis_path: NodePath,
        axis: OpticalAxis,
        index: int,
        own: tuple[Focus, ...],
        along: float,
        reach: float,
        view: View,
    ) -> list[Attractor]:
        """What attracts an element on an Optical Axis, the winner first. It isn't checked whether
        the element fits there.

        Args:
            axis_path: where the axis is in the Project.
            axis: with all that stays where it is: without the element, and with Shift also without
                all behind it.
            index: the place of the element among them.
            own: what is dragged brings along, counted from the element's position.
            along: where the element's position would be [m], along the axis from its origin.
            reach: [m].
            view: what the view with the cursor shows. Nothing outside it attracts.

        Returns:
            Attractors whose ``place`` is where the element's position goes along the axis [m].
        """
        key = (axis_path, len(axis.entries), index)
        if key not in self._slots:
            self._slots[key] = _slot(axis, index, self._wavelength)
        slot = self._slots[key]
        others = [
            focus
            for focus in self._free_foci
            if slot.contains(axis.pose.to_local(focus.x, focus.y)[0])
        ]
        meetings = self._meetings(own, (*slot.foci, *others), view)
        positions = [each for each in self._positions if each.axis_path != axis_path]
        return self._along(axis, meetings, positions, along, reach, view)


def _shows(view: View, point: Point) -> bool:
    """Whether a point [m] is in a view."""
    x_min, y_min, x_max, y_max = view
    return x_min <= point[0] <= x_max and y_min <= point[1] <= y_max
