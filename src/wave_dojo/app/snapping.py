"""What attracts a dragged node, apart from the centre line and Optical Axes: the focal points and
the positions of the other nodes (SPEC §6, *Snapping to other nodes*). Without Qt.

**The order.** Several things may be near at once:

1. **Across:** an Optical Axis, else the Scene's centre line, decides how high the node is. With
   Shift it is the line that the node moves along. ``node_dragging.py`` does this first and asks
   here only for the way that is left.
2. **Along that line** the kinds come in the order of ``RANKS``: contact and focal points first,
   then positions. Among equals the nearest wins (``ranked``).
3. If nothing is within reach, ``node_dragging.py`` rounds to the tidy step. What snaps is never
   rounded.

Away from every line, a focal point decides x and y together. Positions attract in x and in y,
independently.

*To change it:* the order of the kinds is ``RANKS``, and the reach ``REACH``. For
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

**Contact.** On an Optical Axis, an element snaps to where it touches its neighbour, in front or
behind, with a Gap of exactly 0. With Shift only the front one of the dragged elements can touch
anything. ``contacts.py`` says whether they are cemented then, touch only at the vertices, or
collide at the rims. Contact attracts in each case, and the user sees what is to be done. It ranks
like a focal point, so between the two the cursor decides, and each can always be reached from its
own side. If one came first, it would hide the other as long as both are within reach.

**Crossings.** Where another Optical Axis crosses the one that a node is on, there is mostly a flat
mirror that folds the light from one onto the other, as in a Newtonian telescope. An element on the
axis snaps there with one of its focal points (crosshairs), whatever way the light goes, because the
mirror turns it. With Shift it is a common one of all that is dragged. A Source or Probe on the line
snaps there itself. The flat mirror doesn't: near an axis it attaches and turns to its direction, so
it is put there with Alt. A crossing ranks like a focal point. The focus of the *other* axis
doesn't attract by itself: only a flat mirror brings its light onto this one.

**Flat mirrors** (WP3.20, ``flat_mirrors.py``) turn the light of a focal point, which then attracts
where it really is, and nowhere else:

- An element on an axis also meets the focal points on *other* axes if a flat mirror turns the light
  of one of the two. So the eyepiece of a Newtonian telescope snaps to the reflected focus of the
  main mirror, and the main mirror snaps to where its reflected focus meets that of the eyepiece. An
  element on no axis meets them too.
- *The rule for the dragged one* (``_meetings``): its mirrors are those that its light meets where
  the cursor holds it. The other focal point is reflected back at them, onto the straight way of the
  dragged one, and compared there. The place counts only if the light still meets the same mirrors
  once the node is there.
- *Elements on the same axis* meet as if there were no mirror, unless one stands between the two.
  Then no light goes from one to the other, and nothing attracts.

**A dragged Optical Axis** is attracted across its line by every focal point (crosshair), also on a
tilted axis, because an element on it can only be put into focus if the line goes through the point.

**What doesn't attract:**

- what is Switched off. Its marks aren't drawn either,
- what is outside the view that the cursor is in, as nobody could see why the node jumps,
- the node itself, and all that moves along with it,
- on an Optical Axis, the positions of the elements on it. Two can't be in the same place, and a
  Source or Probe in the middle of a Lens has no use,
- an Optical Axis as such: its line does already, and its origin is no special place. To the
  positions of others, a dragged one is attracted only if it is horizontal or vertical,
- for contact also what is Switched off itself, as it touches nothing. It still stops at its
  neighbours,
- a place where the node doesn't fit between its neighbours. The caller leaves it out and takes the
  next one of ``ranked``.

**No flicker.** The result depends on the cursor alone, not on the way there. So there is one point
between two targets where the node jumps from one to the other, and no place where it can't decide.

**Speed.** ``Surroundings`` is made once when a drag begins, and finds focal points when they are
first needed. After that, a move of the mouse only compares numbers.

Positions are in m, in the Scene, and directions are unit vectors.
"""

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import cached_property

from wave_dojo.app.conversions import tidy_step
from wave_dojo.app.edits import ListedNode, NodeGroup, NodePath, axes_without, display_name
from wave_dojo.app.flat_mirrors import (
    FlatSide,
    distance_to_mirror,
    flat_sides,
    light_path,
    names_of,
)
from wave_dojo.app.focal_points import (
    FocalMark,
    FocalPoint,
    MarkKind,
    focal_marks,
    focal_points,
    system_focal_points,
)
from wave_dojo.app.ray_matrices import lens_system
from wave_dojo.model import CurvedMirror, Lens, OpticalAxis, PointSource, Probe, Project, Source

type View = tuple[float, float, float, float]  # [m] (x_min, y_min, x_max, y_max) of what it shows
type Point = tuple[float, float]  # [m] in the Scene

REACH = 6.0  # [px] other nodes attract from this far away
SAME_PLACE = 1e-12  # [m] what moves by less than this has stayed where it was
SNAP_PRECISION = 1e-15  # [m] what snaps is only freed from float noise
PRESS = 1e-14  # [m] contact lies this far inside the neighbour: a drag stops there at exactly 0
OPPOSITE = -1e-9  # [-] cosine between two directions: below this they are opposed
STEEPEST_SLIDE = 4.0  # [-] with Shift, a node goes at most this many times its distance to an axis
PARALLEL = 0.02  # [-] sine between two Optical Axes: below this (about 1°) they don't cross


class Attraction(Enum):
    """Why a node snaps."""

    FOCAL_POINT = auto()  # two focal points meet, or one and a Point Source
    CONTACT = auto()  # it touches its neighbour on an Optical Axis
    CROSSING = auto()  # it, or its focal point, is where two Optical Axes cross
    POSITION = auto()  # the node has the x or y of another one, or is beside it on an axis


# [-] the lowest one wins, however far away. Of the same rank the nearest does
RANKS = {
    Attraction.FOCAL_POINT: 0,
    Attraction.CONTACT: 0,
    Attraction.CROSSING: 0,
    Attraction.POSITION: 1,
}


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
    distance: float = 0.0  # [m] that it goes, from the element on. Negative if it is virtual
    is_virtual: bool = False
    owner: str  # "Lens 1", "the 3 Lenses in front"
    side: int | None = None  # [-] on an Optical Axis: 0 of what is in front, 1 of what is behind
    mirrors: tuple[FlatSide, ...] = ()  # that turned the light, in this order
    turned_at: Point | None = None  # [m] where it was turned first

    @property
    def light_start(self) -> Point:
        """Where the light leaves the element [m]. Only before any reflection."""
        return (
            self.x - self.distance * self.direction[0],
            self.y - self.distance * self.direction[1],
        )

    def moved(self, by: Point) -> "Focus":
        """The same, this far away [m]. Only before any reflection."""
        return replace(self, x=self.x + by[0], y=self.y + by[1])

    def reflected(self, sides: tuple[FlatSide, ...], until: float = math.inf) -> "Focus":
        """Where the light is focused if flat mirrors turn it. The arguments are those of
        ``light_path``."""
        if not sides or self.distance <= 0:  # so also for a Source or Probe
            return self
        light = light_path((self.x, self.y), self.direction, self.distance, sides, until)
        if not light.sides:
            return self
        return replace(
            self,
            x=light.point[0],
            y=light.point[1],
            direction=light.direction,
            mirrors=light.sides,
            turned_at=light.turned_at,
        )

    def seen_through(self, mirrors: tuple[FlatSide, ...]) -> "Focus":
        """Where it seems to be for light that these mirrors turn on its way here."""
        point, direction = (self.x, self.y), self.direction
        for side in reversed(mirrors):
            point, direction = side.image(point), side.turned(direction)
        return replace(self, x=point[0], y=point[1], direction=direction)

    @property
    def label(self) -> str:
        if self.kind is FocusKind.EXPECTED_FOCUS:
            return "expected focus"
        return "virtual focal point" if self.is_virtual else "focal point"

    @property
    def full_owner(self) -> str:
        """With the flat mirrors that turn its light."""
        return self.owner + f", reflected by {names_of(self.mirrors)}" * bool(self.mirrors)

    def mark(self, path: NodePath) -> FocalMark | None:
        """How it is drawn during a drag, with the owner beside it. None for a Source or Probe.
        ``path`` is the node that it is a mark of."""
        if self.kind in (FocusKind.POINT_SOURCE, FocusKind.PROBE):
            return None
        kind = MarkKind.EXPECTED_FOCUS
        if self.kind is FocusKind.FOCAL_POINT:
            kind = MarkKind.VIRTUAL_FOCAL_POINT if self.is_virtual else MarkKind.FOCAL_POINT
        return FocalMark(
            path=path,
            kind=kind,
            x=self.x,
            y=self.y,
            angle=math.atan2(self.direction[1], self.direction[0]),
            owner=self.owner.removeprefix("the "),
            is_labelled=self.kind is FocusKind.FOCAL_POINT,
            group=self.side,
            reflected_by=names_of(self.mirrors),
        )


# ============================================
# THE RULE
# ============================================


@dataclass(frozen=True, kw_only=True)
class Snap:
    """What a node has snapped to, for the user."""

    kind: Attraction
    point: Point  # [m] where the focal points meet or the axes cross, or where the other node is
    text: str  # "at the focal point of Lens 1". "" for contact, of which ``contacts.py`` tells
    met: Focus | None = None  # the focal point of the other node


@dataclass(frozen=True, kw_only=True)
class Attractor:
    """A place that attracts a node."""

    distance: float  # [m] between it and where the cursor would put the node
    place: float | Point  # [m] where the node goes: along a line, or in the Scene
    snap: Snap
    aside: float = 0.0  # [m] how far away the other node is. Of two at the same place, for the text


def ranked(attractors: Iterable[Attractor], reach: float) -> list[Attractor]:
    """Those within reach [m], the winner first: by ``RANKS``, then the nearest."""
    return sorted(
        (each for each in attractors if each.distance <= reach),
        key=lambda each: (
            RANKS[each.snap.kind],
            round(each.distance / SAME_PLACE),  # without float noise
            each.aside,
        ),
    )


# ============================================
# WHAT CAN MEET
# ============================================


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
        return f"at the {other.label} of {other.full_owner}"
    if other.kind is FocusKind.POINT_SOURCE:
        return f"{own.label} on {other.owner}"
    if own.mirrors:
        return f"focal point, reflected by {names_of(own.mirrors)}, meets that of {other.owner}"
    return f"focal point meets that of {other.full_owner}"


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
        for kind, local_x, distance, is_virtual in (
            (FocusKind.FOCAL_POINT, point.local_x, point.distance, point.is_virtual),
            (FocusKind.EXPECTED_FOCUS, point.expected_local_x, point.expected_distance, False),
        ):
            if local_x is not None and math.isfinite(local_x):
                x, y = frame.pose.to_scene(local_x, 0.0)  # [m]
                found.append(
                    Focus(
                        kind=kind,
                        x=x,
                        y=y,
                        direction=(point.along * along[0], point.along * along[1]),
                        distance=distance,
                        is_virtual=is_virtual,
                        owner=owner,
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
    axis: OpticalAxis, wavelength: float, first: int, end: int | None, who: str
) -> tuple[Focus, ...]:
    """What all elements on an Optical Axis from ``first`` up to, but without, ``end`` have
    together. Empty if something else than Lenses is among several, or if they are afocal.

    ``who`` says for the user which Lenses these are: "the {} Lenses in front"."""
    on = [element for element in axis.placed_elements()[first:end] if element.enabled]
    if len(on) == 1:
        return _foci_of(on[0], wavelength)
    system = lens_system(axis, wavelength, first, end)
    if system is None:
        return ()
    return _foci(system_focal_points(system), axis, who.format(system.lens_count))


def _from(position: Point, foci: Iterable[Focus]) -> tuple[Focus, ...]:
    """The same, counted from the position [m] of the node that brings them along."""
    return tuple(each.moved((-position[0], -position[1])) for each in foci)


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
    return _from(
        (pose.x, pose.y), _foci_of_run(axis, wavelength, index, None, "the {} dragged Lenses")
    )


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
    foci: tuple[Focus, ...]  # of all in front together, and of all behind together, unreflected
    touches_front: float | None  # [m] where the neighbour in front ends, if it is on
    touches_rear: float | None  # [m] where the one behind begins

    def contains(self, along: float) -> bool:
        return self.front - SAME_PLACE <= along <= self.rear + SAME_PLACE

    @property
    def is_at_an_end(self) -> bool:
        """Whether nothing is on one side."""
        return math.isinf(self.front) or math.isinf(self.rear)


def _slot(axis: OpticalAxis, index: int, wavelength: float) -> _Slot:
    """The slot in front of the element with this index, or behind the last one."""
    front, rear = -math.inf, math.inf  # [m]
    touches_front = touches_rear = None  # [m]
    for number, (begin, end) in enumerate(axis.vertices()):
        if not (axis.enabled and axis.entries[number].element.enabled):
            continue
        if number < index:
            front = end
            touches_front = end if number == index - 1 else None
        elif rear == math.inf:
            rear = begin
            touches_rear = begin if number == index else None
    foci = []
    # of those in front only the light that goes on, of those behind only that which comes back
    for side, first, end, who, sign in (
        (0, 0, index, "the {} Lenses in front", 1.0),
        (1, index, None, "the {} Lenses behind", -1.0),
    ):
        along_axis = (sign * math.cos(axis.pose.angle), sign * math.sin(axis.pose.angle))  # [-]
        for focus in _foci_of_run(axis, wavelength, first, end, who):
            if math.sumprod(focus.direction, along_axis) > 0:
                foci.append(replace(focus, side=side))
    return _Slot(front, rear, tuple(foci), touches_front, touches_rear)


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
            (NodePath(group, index), node)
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
                (None, (node for _, node in self._free)),
                *((each, axis.placed_elements()) for each, axis in self._axes),
            )
            for node in nodes
            if node.enabled
        )
        self._slots: dict[tuple[NodePath, int, int], _Slot] = {}
        self._sides_of = {  # the flat mirrors, by the node that they are or are on
            each: sides
            for each, node in (*self._free, *self._axes)
            if (sides := flat_sides(node, each))
        }

    def sides(self, without: NodePath | None = None) -> tuple[FlatSide, ...]:
        """All flat mirrors, but for those on one Optical Axis."""
        return tuple(
            side for path, sides in self._sides_of.items() if path != without for side in sides
        )

    @cached_property
    def _all_sides(self) -> tuple[FlatSide, ...]:
        return self.sides()

    @cached_property
    def _free_foci(self) -> tuple[Focus, ...]:
        """Of everything that is on no Optical Axis."""
        return tuple(
            focus.reflected(self._all_sides)
            for _, node in self._free
            for focus in _foci_of(node, self._wavelength)
        )

    @cached_property
    def _axis_foci(self) -> tuple[tuple[NodePath, Focus], ...]:
        return tuple(self._foci_on_axes(self._all_sides))

    def _foci_on_axes(self, sides: tuple[FlatSide, ...]) -> Iterator[tuple[NodePath, Focus]]:
        """All places on the Optical Axes where a Point Source gives parallel light on one side, and
        where parallel light is focused: in every slot the focal points that lie in it. In front of
        all elements and behind all, it is their common focal point wherever it lies, as that is
        what the axis shows. Flat mirrors turn their light, also within a slot. Each comes with the
        path of its axis."""
        for path, axis, slots in self._slots_with_foci:
            for slot in slots:
                room = math.inf if slot.is_at_an_end else slot.rear - slot.front  # [m]
                for focus in slot.foci:
                    turned = focus.reflected(sides, room)
                    if (
                        slot.is_at_an_end
                        or turned.mirrors
                        or slot.contains(axis.pose.to_local(focus.x, focus.y)[0])
                    ):
                        yield path, turned

    @cached_property
    def _slots_with_foci(self) -> tuple[tuple[NodePath, OpticalAxis, tuple[_Slot, ...]], ...]:
        """All slots on every Optical Axis with something on it."""
        found = []
        for path, axis in self._axes:
            on = [index for index, each in enumerate(axis.placed_elements()) if each.enabled]
            indices = (*on, len(axis.entries)) if on else ()
            slots = tuple(_slot(axis, index, self._wavelength) for index in indices)
            found.append((path, axis, slots))
        return tuple(found)

    def _pairs(
        self,
        own: tuple[Focus, ...],
        at: Point,
        others: Iterable[Focus],
        others_on_axes: Iterable[Focus] = (),
        fits: Callable[[Point], bool] = lambda _: True,
    ) -> Iterator[tuple[Focus, Focus, Point]]:
        """The focal points of the dragged node and others that are of use in the same place: its
        own one as its light goes now, the other one, and where the node would be then [m].

        Args:
            own: counted from the node's position, unreflected.
            at: the node's position now [m], which decides what turns its light.
            others: reflected.
            others_on_axes: on other Optical Axes. They only count if a mirror turns the light of
                one of the two.
            fits: whether light can come from a place [m] on the way of the dragged one.
        """
        seen = [(focus, focus.moved(at).reflected(self._all_sides)) for focus in own]
        for group, needs_a_mirror in ((others, False), (others_on_axes, True)):
            for other in group:
                for focus, now in seen:
                    if needs_a_mirror and not (now.mirrors or other.mirrors):
                        continue
                    image = other.seen_through(now.mirrors) if now.mirrors else other
                    if _meet(focus, image) and fits(now.turned_at or (other.x, other.y)):
                        yield now, other, (image.x - focus.x, image.y - focus.y)

    def _still_meets(self, own: Focus, other: Focus, at: Point, goal: Point) -> bool:
        """Whether the dragged node's light still goes to the other focal point when the node is at
        its goal [m]. ``own`` is as its light goes with the node at a point [m]."""
        if not self._all_sides or own.kind in (FocusKind.POINT_SOURCE, FocusKind.PROBE):
            return True
        straight = own
        if own.mirrors:
            back = own.seen_through(own.mirrors)
            straight = replace(back, mirrors=(), turned_at=None)
        there = straight.moved((goal[0] - at[0], goal[1] - at[1])).reflected(self._all_sides)
        return math.dist((there.x, there.y), (other.x, other.y)) <= SAME_PLACE

    def _meetings(
        self,
        own: tuple[Focus, ...],
        at: Point,
        reach: float,
        view: View,
        others: Iterable[Focus],
        others_on_axes: Iterable[Focus] = (),
        fits: Callable[[Point], bool] = lambda _: True,
    ) -> Iterator[tuple[Point, Snap]]:
        """Where the dragged node would be [m] with one of its focal points on another one that the
        view shows and that is within reach [m]. The other arguments are those of ``_pairs``."""
        for focus, other, goal in self._pairs(own, at, others, others_on_axes, fits):
            if (
                _shows(view, (other.x, other.y))
                and math.dist(goal, at) <= reach + self._tolerance
                and self._still_meets(focus, other, at, goal)
            ):
                yield (
                    goal,
                    Snap(
                        kind=Attraction.FOCAL_POINT,
                        point=(other.x, other.y),
                        text=_meeting_text(focus, other),
                        met=other,
                    ),
                )

    def _foci_beside(self, axis_path: NodePath | None) -> tuple[Focus, ...]:
        """The focal points on all other Optical Axes, which an element can only meet through a flat
        mirror. Without any, it is of no use to look for them."""
        if not self._all_sides:
            return ()
        return tuple(focus for path, focus in self._axis_foci if path != axis_path)

    def _others_for(self, own: tuple[Focus, ...]) -> tuple[tuple[Focus, ...], tuple[Focus, ...]]:
        """The focal points that a node on no Optical Axis can meet, and those that it can only meet
        through a mirror. An axis only offers them to a Point Source or Probe, as an element that is
        on its line becomes a part of it. Beside its line, that is where a mirror has turned the
        light, there is no such reason."""
        if not own:
            return (), ()
        if own[0].kind in (FocusKind.POINT_SOURCE, FocusKind.PROBE):
            return self._free_foci + tuple(focus for _, focus in self._axis_foci), ()
        return self._free_foci, self._foci_beside(None)

    def _lines_through(
        self, angle: float, point: Point, view: View, in_x: bool, in_y: bool
    ) -> Iterator[Attractor]:
        """Where an Optical Axis at an angle [rad] would be with a focal point on its line. The
        other arguments are those of ``near_point``."""
        normal = (
            -math.sin(angle) * in_x,
            math.cos(angle) * in_y,
        )  # [-] across, as far as it can go
        share = math.hypot(*normal)  # [-] of a move that brings it further across
        if share * STEEPEST_SLIDE < 1.0:
            return
        for focus in (*self._free_foci, *(each for _, each in self._axis_foci)):
            if focus.kind is not FocusKind.FOCAL_POINT or not _shows(view, (focus.x, focus.y)):
                continue
            away = -math.sin(angle) * (focus.x - point[0]) + math.cos(angle) * (focus.y - point[1])
            step = away / share**2  # [m] so that the move is step · normal
            yield Attractor(
                distance=abs(away) / share,
                place=(point[0] + step * normal[0], point[1] + step * normal[1]),
                snap=Snap(
                    kind=Attraction.FOCAL_POINT,
                    point=(focus.x, focus.y),
                    text=f"through the {focus.label} of {focus.full_owner}",
                    met=focus,
                ),
                aside=math.dist((focus.x, focus.y), point),
            )

    def near_point(
        self,
        own: tuple[Focus, ...],
        point: Point,
        reach: float,
        view: View,
        in_x: bool = True,
        in_y: bool = True,
        line: float | None = None,
    ) -> tuple[float | None, float | None, tuple[Snap, ...]]:
        """Where a node on no Optical Axis snaps to.

        Args:
            own: what it brings along (``own_foci``).
            point: where it would be [m].
            reach: [m].
            view: what the view with the cursor shows. Nothing outside it attracts.
            in_x, in_y: whether the node can be moved that way. The other coordinate stays.
            line: the angle of an Optical Axis [rad], which snaps only across its line. None: the
                node is something else.

        Returns:
            x and y [m], each None if nothing attracts that way, and what it has snapped to.
        """
        x, y = point
        meetings = []
        positions_in_x, positions_in_y = in_x, in_y
        if line is not None:
            meetings += self._lines_through(line, point, view, in_x, in_y)
            positions_in_x = in_x and abs(math.cos(line)) < 1e-9
            positions_in_y = in_y and abs(math.sin(line)) < 1e-9
        for (goal_x, goal_y), snap in self._meetings(
            own, point, reach, view, *self._others_for(own)
        ):
            away_x, away_y = goal_x - x, goal_y - y  # [m]
            if not in_x and abs(away_x) > self._tolerance:
                continue
            if not in_y and abs(away_y) > self._tolerance:
                continue
            distance = math.hypot(away_x * in_x, away_y * in_y)  # [m]
            meetings.append(Attractor(distance=distance, place=(goal_x, goal_y), snap=snap))
        best_in = []  # the best position in x, and in y
        for axis, name, allowed in ((0, "x", positions_in_x), (1, "y", positions_in_y)):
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
            if line is not None:  # along an upright or level line, it is as if nothing attracted
                in_x = in_x and abs(math.sin(line)) > 1e-9
                in_y = in_y and abs(math.cos(line)) > 1e-9
            return goal_x if in_x else None, goal_y if in_y else None, (found[0].snap,)
        snapped_x, snapped_y = (None if each is None else each.place for each in best_in)
        return snapped_x, snapped_y, tuple(each.snap for each in best_in if each is not None)

    def _crossings(
        self, axis_path: NodePath, axis: OpticalAxis, view: View
    ) -> Iterator[tuple[float, Point, str]]:
        """Where other Optical Axes that are on cross this one, if the view shows it: how far along
        this one [m], the place in the Scene [m], and the name of the other one."""
        for path, other in self._axes:
            if path == axis_path or not (axis.enabled and other.enabled):
                continue
            turned = other.pose.angle - axis.pose.angle  # [rad]
            if abs(math.sin(turned)) < PARALLEL:
                continue
            along, across = axis.pose.to_local(other.pose.x, other.pose.y)  # [m]
            along_other = -across / math.sin(turned)  # [m] from the origin of the other one
            along += along_other * math.cos(turned)
            if min(along, along_other) < -SAME_PLACE:
                continue  # an axis begins at its origin
            point = axis.pose.to_scene(along, 0.0)  # [m]
            if _shows(view, point):
                yield along, point, display_name(other)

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
        at = axis.pose.to_scene(along, 0.0)  # [m]
        meetings = self._meetings(own, at, reach, view, *self._others_for(own))
        positions = [each for each in self._positions if each.axis_path != axis_path]
        crossings = [
            Attractor(
                distance=abs(place - along),
                place=place,
                snap=Snap(
                    kind=Attraction.CROSSING, point=point, text=f"at the crossing with {name}"
                ),
                aside=math.inf,  # a focal point at the same place tells more
            )
            for place, point, name in self._crossings(axis_path, axis, view)
        ]
        found = self._along(axis, meetings, positions, along, reach, view)
        return ranked((*found, *crossings), reach)

    def in_slot(
        self,
        axis_path: NodePath,
        axis: OpticalAxis,
        index: int,
        own: tuple[Focus, ...],
        along: float,
        reach: float,
        view: View,
        extent: tuple[float, float] | None = None,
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
            view: what the view with the cursor shows. Nothing outside it attracts, but for the
                neighbours: they are right beside what is dragged.
            extent: where the element begins and ends [m], from its position. None: it is Switched
                off, so it touches nothing.

        Returns:
            Attractors whose ``place`` is where the element's position goes along the axis [m].
        """
        slot = self._slot_at(axis_path, axis, index)
        at = axis.pose.to_scene(along, 0.0)  # [m]
        meetings = []
        for other in slot.foci:  # as if there were no mirror, if none is between the two
            if self._is_cut_off(other, axis, along) or not _shows(view, (other.x, other.y)):
                continue
            for focus in own:
                if _meet(focus, other):
                    snap = Snap(
                        kind=Attraction.FOCAL_POINT,
                        point=(other.x, other.y),
                        text=_meeting_text(focus, other),
                        met=other,
                    )
                    meetings.append(((other.x - focus.x, other.y - focus.y), snap))
        around = self._others_in_slot(axis_path, axis, slot)
        meetings += self._meetings(own, at, reach, view, *around)
        positions = [each for each in self._positions if each.axis_path != axis_path]
        crossings = []
        for crossing, point, name in self._crossings(axis_path, axis, view):
            if not slot.contains(crossing):
                continue  # another element is in between
            for focus in own:
                if focus.kind is FocusKind.FOCAL_POINT:
                    place = crossing - math.sumprod(
                        (focus.x, focus.y), (math.cos(axis.pose.angle), math.sin(axis.pose.angle))
                    )  # [m]
                    text = f"{focus.label} at the crossing with {name}"
                    crossings.append(
                        Attractor(
                            distance=abs(place - along),
                            place=place,
                            snap=Snap(kind=Attraction.CROSSING, point=point, text=text),
                            aside=math.inf,
                        )
                    )
        found = self._along(axis, meetings, positions, along, reach, view)
        found = ranked((*found, *crossings), reach)
        if extent is None:
            return found
        places = []  # [m] a little too far, as the drag is stopped where the Gap is exactly 0
        if slot.touches_front is not None:
            places.append((slot.touches_front, slot.touches_front - extent[0] - PRESS))
        if slot.touches_rear is not None:
            places.append((slot.touches_rear, slot.touches_rear - extent[1] + PRESS))
        contacts = [
            Attractor(
                distance=abs(place - along),
                place=place,
                snap=Snap(kind=Attraction.CONTACT, point=axis.pose.to_scene(vertex, 0.0), text=""),
                aside=math.inf,  # a focal point at the same place tells more
            )
            for vertex, place in places
        ]
        return ranked((*found, *contacts), reach)

    def _others_in_slot(
        self, axis_path: NodePath, axis: OpticalAxis, slot: _Slot
    ) -> tuple[tuple[Focus, ...], tuple[Focus, ...], Callable[[Point], bool]]:
        """The last three arguments of ``_pairs`` for an element in a slot."""
        return (
            self._free_foci,
            self._foci_beside(axis_path),
            lambda point: slot.contains(axis.pose.to_local(*point)[0]),
        )

    def _is_cut_off(
        self,
        focus: Focus,
        axis: OpticalAxis,
        along: float,
        sides: tuple[FlatSide, ...] | None = None,
    ) -> bool:
        """Whether a flat mirror stands between what has this focal point in a slot and another
        element at a place along the axis [m]. ``sides``: default: those that stay."""
        start, _ = axis.pose.to_local(*focus.light_start)  # [m]
        sides = self._all_sides if sides is None else sides
        way = distance_to_mirror(focus.light_start, focus.direction, sides)  # [m]
        return way < abs(along - start)

    def _slot_at(self, axis_path: NodePath, axis: OpticalAxis, index: int) -> _Slot:
        key = (axis_path, len(axis.entries), index)
        if key not in self._slots:
            self._slots[key] = _slot(axis, index, self._wavelength)
        return self._slots[key]

    def marks_in_slot(
        self,
        axis_path: NodePath,
        axis: OpticalAxis,
        index: int,
        own: tuple[Focus, ...],
        along: float,
        sides: tuple[FlatSide, ...],
    ) -> tuple[FocalMark, ...]:
        """The focal points that an element there can meet, to see them meet: those on both sides,
        and those on other axes that a mirror brings onto the way of the light. The arguments are
        those of ``in_slot``, and all flat mirrors as the drag leaves them."""
        slot = self._slot_at(axis_path, axis, index)
        shown = [
            focus.reflected(sides) if self._is_cut_off(focus, axis, along, sides) else focus
            for focus in slot.foci
        ]
        if self._all_sides:
            _, on_axes, fits = self._others_in_slot(axis_path, axis, slot)
            at = axis.pose.to_scene(along, 0.0)  # [m]
            for _, other, goal in self._pairs(own, at, (), on_axes, fits):
                if abs(axis.pose.to_local(*goal)[1]) <= self._tolerance and other not in shown:
                    shown.append(other)
        return tuple(focus.mark(axis_path) for focus in shown)

    def free_marks(self, sides: tuple[FlatSide, ...]) -> tuple[FocalMark, ...]:
        """The marks of everything on no Optical Axis, with these flat mirrors."""
        return tuple(
            mark
            for path, node in self._free
            for mark in focal_marks(node, path, self._wavelength, sides)
        )

    def reflected_marks(
        self, sides: tuple[FlatSide, ...], by: tuple[FlatSide, ...] | None = None
    ) -> tuple[FocalMark, ...]:
        """The focal points on Optical Axes whose light flat mirrors turn.

        Args:
            sides: all flat mirrors.
            by: only those that one of these turns. None: any.
        """
        return tuple(
            focus.mark(path)
            for path, focus in self._foci_on_axes(sides)
            if focus.mirrors and (by is None or any(side in by for side in focus.mirrors))
        )


def reflected_focal_marks(project: Project, path: NodePath | None) -> tuple[FocalMark, ...]:
    """What a selected flat mirror shows: the focal points on Optical Axes whose light it turns.
    Empty for everything else."""
    if path is None or path.group is not NodeGroup.OPTICAL_ELEMENTS:
        return ()
    node = project.scene.optical_elements[path.index]
    if path.is_attached:
        node = node.placed_elements()[path.attached_index]
    elif isinstance(node, OpticalAxis):
        return ()
    own_sides = flat_sides(node, path)
    if not own_sides:
        return ()
    around = Surroundings(project, axes_without(project))
    return around.reflected_marks(around.sides(), own_sides)


def _shows(view: View, point: Point) -> bool:
    """Whether a point [m] is in a view."""
    x_min, y_min, x_max, y_max = view
    return x_min <= point[0] <= x_max and y_min <= point[1] <= y_max
