"""Moving, rotating, reshaping and adding a node by hand, without Qt (SPEC §6, *Mouse and keyboard*,
*Editing*): what a press of the mouse takes hold of, and what becomes of the node with the cursor
and the modifier keys as they are.

**Taking hold.** ``grip_at`` says what a drag that begins at a point does with the *selected* node:
rotate it (on its rotation handle), change one of its sizes (on a shape handle), or move it
(anywhere else on it, also where another node lies on top). Anywhere else there is no grip, and the
drag pans.

**What follows.** A ``NodeDrag`` remembers where it began. ``placed_at`` is a function of the
present cursor, so it makes no difference how many mouse moves arrived on the way (with one
exception, see *Off the axis*). The *result* is rounded, not the distance: a node that was at an odd
position ends at a round one.

- *Move:* to the tidy step (``conversions.tidy_step``), and onto the Scene's horizontal centre line
  within ``CENTRE_LINE_REACH`` of it. The focal points and positions of other nodes attract too,
  before the tidy step: the rule is in ``snapping.py``. ``straight`` (Shift) keeps the node's x or
  y, whichever the cursor has moved less along, exactly as it was. ``exact`` (Alt) leaves out
  rounding and everything that attracts.
- *Rotate:* about the Pose's position, by the angle that the cursor has gone around it, to whole
  degrees, and to a right angle (0°, ±90°, 180°) within ``RIGHT_ANGLE_REACH`` of it. With
  ``straight`` to multiples of 15°, also together with ``exact``, which else leaves out both.
- *Reshape:* one size, by the rules of ``shape_handles.py``. The Pose stays.

``resting_point`` is the rule for positions alone, without other nodes.

**Optical Axes** attract a moved node within ``AXIS_REACH`` of its Pose's position, before the
centre line does. The nearest one wins. ``exact`` leaves this out too.

- *An Optical Element is attached* there (``edits.place_on_axis``), with the Gap in front of it
  rounded to the tidy step. The ``Placement`` says where it is on the axis (``axis_place``), and
  which others had to move.
- *A Source or Probe* only goes onto the line, at a multiple of the tidy step from the axis origin.
- With ``straight``, a node goes on moving horizontally or vertically until it is on the line. If it
  moves nearly along the axis, the axis doesn't attract it.

**An attached element** moves along its axis, by the same way as the cursor in that direction. The
others stay, and it stops at its neighbours. With ``straight`` the ones behind move along. The Gap
in front is rounded, as this is the number that the user sees. A size changes with the front vertex
in its place, so the ones behind move.

*Off the axis:* an attached element that the cursor has once taken further than ``DETACH_DISTANCE``
from the line is free for the rest of the drag, and can be attached anywhere like any other. This is
the only thing that a drag remembers. Without it, an element could never get past its neighbour.
With ``straight`` it stays on its axis, however far the cursor is.

**Docking.** While an element is on an Optical Axis, its ``Placement`` says at which of its ends it
would touch a neighbour, and how: cemented, with surfaces that don't match, or overlapping
(``contacts``, by the rules of ``contacts.py``). Contact attracts (``snapping.py``). With
``straight`` only the front end counts, as nothing changes between the elements that move together.

**Focal marks.** An element that moves along an axis brings the focal points that can meet others:
its own, or with ``straight`` those of all that moves, taken together. The ``Placement`` has them
and the ones on both sides that they can meet (``marks``). So a cemented Lens that is dragged out of
its group shows its own at once. While a size is changed, nothing moves apart, and the marks are
those that the selected element will have.

**Flat mirrors** turn the light of focal points (``flat_mirrors.py``), so the marks of a drag take
all of them into account (``_Snapping.with_marks``). If what is dragged is a flat mirror itself, or
has one along, the marks of all other nodes change too: the ``Placement`` has them (``all_marks``),
also those on an Optical Axis whose light the mirror turns. An Optical Axis that is dragged shows
the reflected focal points of the others, because one of them is what its line has to go through.

**A new node.** A ``NewNodeDrag`` brings a Builder item into the Scene, by the same rule and with
the same methods. The cursor holds it at its Pose's position. ``middle_of_view`` is where an item
goes that is added without dragging it. Other nodes don't attract it then, because nothing shows
that before it happens.

**The rotation handle** (``rotation_handle``) lies ``ROTATION_HANDLE_GAP`` beyond the outline, so
that it never covers its node, however small. Of the four local directions, +y comes first, and the
next one where that is outside the view. If all four are, the node is larger than the view or mostly
outside it, and the handle goes to the border of the view. It needn't be on a line with anything,
because only the change of the angle counts. ``handles`` gives all, with the shape handles.

Positions are in m, angles in rad and sizes on the screen in logical pixels, as in ``overlays.py``.
"""

import math
from dataclasses import dataclass, replace
from enum import Enum, auto

import numpy as np

from wave_dojo.app.contacts import Contact, axis_contacts, contact_texts
from wave_dojo.app.conversions import round_to_step, tidy_step
from wave_dojo.app.defaults import BuilderItem, builder_node
from wave_dojo.app.edits import (
    AxisPlace,
    Edit,
    ListedNode,
    NodePath,
    add_node,
    axes_without,
    detach_node,
    display_name,
    free_node,
    moved_along,
    node_at,
    place_on_axis,
    put_on_axis,
    replace_node,
    with_element,
)
from wave_dojo.app.flat_mirrors import FlatSide, flat_sides
from wave_dojo.app.focal_points import FocalMark, attached_focal_marks, focal_marks
from wave_dojo.app.number_text import MICROMETRE, field_text
from wave_dojo.app.overlays import HIT_DISTANCE, Outline, node_outlines, pieces_within
from wave_dojo.app.shape_handles import (
    SHAPE_HANDLE_REACH,
    ShapeHandle,
    handle_label,
    handle_on,
    reshaped,
    visible_handles,
)
from wave_dojo.app.snapping import (
    REACH,
    SAME_PLACE,
    SNAP_PRECISION,
    STEEPEST_SLIDE,
    Focus,
    Point,
    Snap,
    Surroundings,
    View,
    own_foci,
    own_foci_with_those_behind,
)
from wave_dojo.model import (
    BasicShape,
    Circle,
    OpticalAxis,
    PointSource,
    Pose,
    Project,
    Scene,
    Source,
)
from wave_dojo.model.elements import ATTACHABLE_ELEMENT_TYPES
from wave_dojo.raster.geometry import PlacedElement, covers

CENTRE_LINE_REACH = 6.0  # [px] the centre line attracts a dragged node from this far away
AXIS_REACH = 6.0  # [px] so does an Optical Axis
DETACH_DISTANCE = 40.0  # [px] an attached element follows the cursor off its axis from here on
ANGLE_STEP = 1.0  # [°] of a dragged rotation
STRAIGHT_ANGLE_STEP = 15.0  # [°] with Shift
RIGHT_ANGLE_REACH = 3.0  # [°] 0°, ±90° and 180° attract a rotation from this far away
ROTATION_HANDLE_GAP = 24.0  # [px] from the outline to the centre of the rotation handle
ROTATION_HANDLE_RADIUS = 11.0  # [px]
ROTATION_HANDLE_REACH = 12.0  # [px] it is hit from this far away, measured from its centre
ROTATION_HANDLE_MARGIN = 14.0  # [px] it keeps this distance from the border of the view

_HANDLE_DIRECTIONS = ((0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0))  # [-] local, best first

type Axes = tuple[tuple[NodePath, OpticalAxis], ...]  # as ``edits.axes_without`` gives them


class Grip(Enum):
    """What a drag does with the whole of the selected node. A drag that changes one of its sizes
    has the ``ShapeHandle`` for a grip instead."""

    MOVE = auto()
    ROTATE = auto()


# ============================================
# WHERE A NODE CAN BE TAKEN HOLD OF
# ============================================


def _placed_node(project: Project, path: NodePath) -> ListedNode:
    """The node at a path of a listed group, with its Pose also if it is attached."""
    if path.is_attached:
        axis = node_at(project, replace(path, attached_index=None))
        return axis.placed_elements()[path.attached_index]
    return node_at(project, path)


def _elements_of(node: ListedNode) -> tuple[PlacedElement, ...]:
    """The areas that belong to a node: itself, or what is on an Optical Axis."""
    if isinstance(node, OpticalAxis):
        return node.placed_elements()
    return () if not hasattr(node, "material") else (node,)


def _covers(node: ListedNode, x: float, y: float) -> bool:
    """Whether a point [m] is inside a node that has an inside."""
    for element in _elements_of(node):
        if covers(element, *element.pose.to_local(x, y)):
            return True
    return False


def can_be_rotated(project: Project, path: NodePath) -> bool:
    """Whether the node has a rotation handle. A Point Source and a Circle look the same at every
    angle, and an attached element has the angle of its Optical Axis."""
    if path.index is None or path.is_attached:
        return False
    node = node_at(project, path)
    round_shape = isinstance(node, BasicShape) and isinstance(node.geometry, Circle)
    return not round_shape and not (
        isinstance(node, Source) and isinstance(node.shape, PointSource)
    )


def _own_outline(node: ListedNode, path: NodePath, pixel_size: float, scene: Scene) -> Outline:
    """The outline of the node itself, which for an Optical Axis is its line."""
    outlines = node_outlines(node, path, pixel_size, scene)
    return next(outline for outline in outlines if outline.path == path)


def rotation_handle(
    project: Project, path: NodePath | None, view: View, pixel_size: float
) -> Point | None:
    """Where the rotation handle of a node is [m], or None if it has none or isn't in the view.

    Args:
        project: with the node.
        path: the selected node, if any.
        view: what the view shows [m]. Views of different sizes can have it at different places.
        pixel_size: the zoom [m per logical pixel].
    """
    if path is None or not can_be_rotated(project, path):
        return None
    node = node_at(project, path)
    outline = _own_outline(node, path, pixel_size, project.scene)
    x_min, y_min, x_max, y_max = view
    if not any(True for line in outline.lines for _ in pieces_within(line, view)) and not _covers(
        node, (x_min + x_max) / 2, (y_min + y_max) / 2
    ):
        return None

    margin = ROTATION_HANDLE_MARGIN * pixel_size  # [m]
    gap = ROTATION_HANDLE_GAP * pixel_size  # [m]
    points = np.concatenate([line.points for line in outline.lines])  # [m]
    local_x, local_y = node.pose.to_local(points[:, 0], points[:, 1])  # [m]
    at_the_border = []  # [m] (how far the view's border moves the handle, x, y)
    for direction_x, direction_y in _HANDLE_DIRECTIONS:
        extent = max(float((direction_x * local_x + direction_y * local_y).max()), 0.0)  # [m]
        x, y = node.pose.to_scene(direction_x * (extent + gap), direction_y * (extent + gap))
        inside_x = min(max(x, x_min + margin), x_max - margin)
        inside_y = min(max(y, y_min + margin), y_max - margin)
        if (inside_x, inside_y) == (x, y):
            return x, y
        # right at the centre of the rotation, a handle would be useless
        if math.hypot(inside_x - node.pose.x, inside_y - node.pose.y) >= gap:
            at_the_border.append((math.hypot(inside_x - x, inside_y - y), inside_x, inside_y))
    if not at_the_border:
        return None  # a view of a few pixels
    return min(at_the_border, key=lambda candidate: candidate[0])[1:]


def handles(
    project: Project, path: NodePath | None, view: View, pixel_size: float
) -> tuple[Point | None, tuple[ShapeHandle, ...]]:
    """All handles of a node that a view shows: its rotation handle [m], if any, and the shape
    handles. The arguments are those of ``rotation_handle``, which has priority where there isn't
    enough space."""
    rotation = rotation_handle(project, path, view, pixel_size)
    if path is None or path.index is None:
        return rotation, ()
    others = () if rotation is None else (rotation,)
    node = _placed_node(project, path)
    return rotation, visible_handles(node, view, pixel_size, others, front_stays=path.is_attached)


def grip_at(
    project: Project, path: NodePath | None, x: float, y: float, view: View, pixel_size: float
) -> Grip | ShapeHandle | None:
    """What a drag from a point [m] does with the selected node. None: the point isn't on it.

    The arguments are those of ``rotation_handle``. The nearest handle comes first. It makes no
    difference what lies above the node: it was selected, so it is what the user means, and a
    covered one can be moved too."""
    if path is None or path.index is None:
        return None
    rotation, shape_handles = handles(project, path, view, pixel_size)
    grips = [
        (math.dist((handle.x, handle.y), (x, y)), SHAPE_HANDLE_REACH, handle)
        for handle in shape_handles
    ]  # (how far away it is [m], from how far it can be hit [px], it)
    if rotation is not None:
        grips.append((math.dist(rotation, (x, y)), ROTATION_HANDLE_REACH, Grip.ROTATE))
    within_reach = [grip for grip in grips if grip[0] <= grip[1] * pixel_size]
    if within_reach:
        return min(within_reach, key=lambda grip: grip[0])[2]
    node = _placed_node(project, path)
    reach = HIT_DISTANCE * pixel_size  # [m]
    if _covers(node, x, y) or any(
        line.distance_to(x, y) <= reach
        for outline in node_outlines(node, path, pixel_size, project.scene)
        for line in outline.lines
    ):
        return Grip.MOVE
    return None


# ============================================
# WHERE IT GOES
# ============================================


def resting_point(
    scene: Scene, x: float, y: float, pixel_size: float, exact: bool = False
) -> Point:
    """The position [m] that a node dragged to a point [m] gets: on the centre line if that is
    near, else rounded to the tidy step. ``exact``: the point itself."""
    if exact:
        return x, y
    step = tidy_step(scene.design_wavelength)  # [m]
    centre = scene.height / 2  # [m]
    near_centre = abs(y - centre) <= CENTRE_LINE_REACH * pixel_size
    return round_to_step(x, step), centre if near_centre else round_to_step(y, step)


def _nearest_axis(
    axes: Axes, x: float, y: float, reach: float, way: Point | None = None
) -> tuple[NodePath, OpticalAxis, float] | None:
    """The Optical Axis that attracts a node at a point [m], and how far [m] along it the node goes.

    An axis begins at its origin and has no end. Of equally near ones, one that is on wins, then
    the upper one.

    Args:
        axes: with their paths, all in the Project.
        reach: from how far away one attracts [m].
        way: a unit vector [-]. The node only moves along this direction, onto the axis.
    """
    found = []
    for path, axis in axes:
        along, across = axis.pose.to_local(x, y)  # [m]
        distance = math.hypot(min(along, 0.0), across)  # [m]
        if way is not None:
            way_along, way_across = replace(axis.pose, x=0.0, y=0.0).to_local(*way)  # [-]
            if abs(way_across) * STEEPEST_SLIDE < 1.0:
                continue
            along -= across / way_across * way_along
        if distance <= reach:
            rank = (distance, not axis.enabled, -path.index)
            found.append((rank, (path, axis, max(along, 0.0))))
    return min(found, key=lambda candidate: candidate[0])[1] if found else None


def middle_of_view(scene: Scene, view: View) -> Point:
    """Where an item goes [m] that is added without dragging it: the middle of what a view shows
    [m]. If that is beside the Scene, the middle of the part of the Scene in view, if any."""
    x_min, y_min, x_max, y_max = view
    x, y = (x_min + x_max) / 2, (y_min + y_max) / 2
    if 0 <= x <= scene.width and 0 <= y <= scene.height:
        return x, y
    left, right = max(x_min, 0.0), min(x_max, scene.width)
    bottom, top = max(y_min, 0.0), min(y_max, scene.height)
    if left >= right or bottom >= top:
        return x, y
    return (left + right) / 2, (bottom + top) / 2


def _position_text(x: float, y: float) -> str:
    """A position [m] for the user, in µm."""
    return f"x = {_length_text(x)}, y = {_length_text(y)}"


def _length_text(length: float) -> str:
    return f"{field_text(round(length / MICROMETRE, 3))} µm"


def _gaps_text(place: AxisPlace) -> str:
    """The Gaps in front of an attached element and behind it, for the user."""
    entries = place.axis.entries[place.index : place.index + 2]
    text = f"On {display_name(place.axis)}: Gap in front = {_length_text(entries[0].gap)}"
    if len(entries) == 1:
        return text
    return f"{text}, behind = {_length_text(entries[1].gap)}"


def _rounded_angle(angle: float, step: float) -> float:
    """An angle [rad] at a multiple of a step [°], or at a right angle if one is near. With a step
    of 0 as it is. In (−180°, 180°]."""
    degrees = math.degrees(angle)
    if step:
        right_angle = round(degrees / 90.0) * 90.0  # [°]
        near = abs(degrees - right_angle) <= RIGHT_ANGLE_REACH + 1e-9  # 3° sharp counts
        degrees = right_angle if near else round(degrees / step) * step
    degrees = 180.0 - (180.0 - degrees) % 360.0
    return math.radians(degrees)


@dataclass(frozen=True, kw_only=True)
class Placement:
    """What a drag has made of its node."""

    node: ListedNode  # with its new Pose or size
    on_centre_line: bool = False  # show the guide line
    axis_place: AxisPlace | None = None  # where it is attached. None: it has a Pose of its own
    others: tuple[ListedNode, ...] = ()  # what else moves on that axis, with the new Poses
    guide_axis: OpticalAxis | None = None  # the axis that the node is on or snaps to, to show it
    snaps: tuple[Snap, ...] = ()  # the other nodes that it has snapped to, to show them
    contacts: tuple[Contact, ...] = ()  # the signs to show on Optical Axes
    marks: tuple[FocalMark, ...] | None = None  # the focal marks to show. None: the node's own
    # all flat mirrors, with the node where it is now: they turn the light to its focal points
    flat_sides: tuple[FlatSide, ...] = ()
    all_marks: bool = False  # they are those of the whole Scene, so no others are to be shown
    rotation_handle: Point | None = None  # [m] while it rotates
    shape_handle: ShapeHandle | None = None  # the one that is being dragged
    text: str  # the new values for the user, "x = 12.3 µm, y = 16.5 µm"


def _with_snaps(text: str, snaps: tuple[Snap, ...]) -> str:
    """The new values, and what the node has snapped to."""
    return ", ".join((text, *(snap.text for snap in snaps if snap.text)))


def _moved_others(place: AxisPlace, without: OpticalAxis) -> dict[int, ListedNode]:
    """What else is somewhere else on the axis than before, by the index along it, with the new
    Pose. The arguments are those of ``_placement_on``."""
    placed = place.axis.placed_elements()
    others = [index for index in range(len(placed)) if index != place.index]
    return {
        index: placed[index]
        for index, before in zip(others, without.placed_elements(), strict=True)
        if math.dist((placed[index].pose.x, placed[index].pose.y), (before.pose.x, before.pose.y))
        > SAME_PLACE
    }


def _placement_on(
    place: AxisPlace,
    without: OpticalAxis,
    scene: Scene,
    text: str = "",
    was_here: bool = False,
    with_those_behind: bool = False,
    **others,
) -> Placement:
    """What a drag shows of an element on an Optical Axis.

    Args:
        place: where it is.
        without: the axis without the element, with all others where they were.
        scene: for its grid and its Design Wavelength.
        text: default: the Gaps.
        was_here: the element was on this axis before, so the signs of all contacts on it are drawn
            anew. Otherwise only those at the element and at what makes room for it.
        with_those_behind: those behind move along, so only the front end can dock.
        others: more attributes of the Placement.
    """
    index = place.index
    moved = _moved_others(place, without)
    ends = (index,) if with_those_behind else (index, index + 1)
    contacts = axis_contacts(place.axis, place.axis_path, scene.design_wavelength, ends, scene)
    if not was_here:
        contacts = tuple(
            contact
            for contact in contacts
            if contact.is_new
            or not moved.keys().isdisjoint(
                (contact.path.attached_index, contact.path.attached_index + 1)
            )
        )
    return Placement(
        node=place.element,
        axis_place=place,
        others=tuple(moved.values()),
        guide_axis=place.axis,
        contacts=contacts,
        text=", ".join((text or _gaps_text(place), *contact_texts(contacts, place))),
        **others,
    )


class _Snapping:
    """What attracts one dragged node: Optical Axes, the centre line and other nodes.

    Args:
        project: with all nodes.
        node: with a Pose of its own.
        path: where the node is in the Project. None: it is new.
    """

    def __init__(self, project: Project, node: ListedNode, path: NodePath | None = None) -> None:
        self._scene = project.scene
        self._node = node
        self.shown_path = path  # of its focal marks
        self._step = tidy_step(project.scene.design_wavelength)  # [m]
        self.axes = axes_without(project, path)
        self.around = Surroundings(project, self.axes, path)
        self._own: dict[NodePath | None, tuple[Focus, ...]] = {}

    def _own_foci(self, axis_path: NodePath | None, node: ListedNode) -> tuple[Focus, ...]:
        """What the node brings along, on an axis or on none. On an axis it is turned."""
        if axis_path not in self._own:
            self._own[axis_path] = own_foci(node, self._scene.design_wavelength)
        return self._own[axis_path]

    def on_an_axis(
        self,
        point: Point,
        pixel_size: float,
        view: View | None,
        way: Point | None = None,
        turn: bool = False,
    ) -> Placement | None:
        """The node on the Optical Axis that attracts it, or None if there is none.

        Args:
            point: where its position would be [m].
            pixel_size: the zoom [m per logical pixel].
            view: what the view with the cursor shows [m]. None: no other node attracts.
            way: with Shift, the direction in which it moves. Then nothing decides where on the axis
                it goes, so that the other coordinate stays as it was.
            turn: a Source or Probe takes the direction of the axis.
        """
        node, step = self._node, self._step
        if isinstance(node, OpticalAxis):
            return None  # an axis doesn't snap to another
        near = _nearest_axis(self.axes, *point, AXIS_REACH * pixel_size, way)
        if near is None:
            return None
        path, axis, along = near
        reach = REACH * pixel_size  # [m]
        if isinstance(node, ATTACHABLE_ELEMENT_TYPES):
            place = place_on_axis(path, axis, node, along, None if way else step)
            own = self._own_foci(path, place.element)
            if way is None and view is not None:
                extent = place.element.axial_extent() if node.enabled else None  # [m]
                for found in self.around.in_slot(
                    path, axis, place.index, own, along, reach, view, extent
                ):
                    snapped = place_on_axis(path, axis, node, found.place, SNAP_PRECISION)
                    pose = snapped.element.pose
                    is_there = (
                        abs(axis.pose.to_local(pose.x, pose.y)[0] - found.place) <= SAME_PLACE
                    )
                    text = _with_snaps(_gaps_text(snapped), (found.snap,))
                    if (
                        is_there
                        and snapped.index == place.index
                        and not _moved_others(snapped, axis)
                    ):
                        return self._attached(snapped, axis, own, text=text, snaps=(found.snap,))
            return self._attached(place, axis, own)
        snaps = ()
        if way is None:
            found = []
            if view is not None:
                own = self._own_foci(None, node)
                found = self.around.on_line_of(path, axis, own, along, reach, view)
            if found and found[0].place >= 0:
                along, snaps = found[0].place, (found[0].snap,)
            else:
                along = round_to_step(along, step)
        x, y = axis.pose.to_scene(along, 0.0)  # [m]
        pose = Pose(x, y, axis.pose.angle if turn else node.pose.angle)
        return Placement(
            node=replace(node, pose=pose),
            guide_axis=axis,
            snaps=snaps,
            text=_with_snaps(f"{_position_text(x, y)}, on {display_name(axis)}", snaps),
        )

    def _attached(
        self, place: AxisPlace, axis: OpticalAxis, own: tuple[Focus, ...], **attributes
    ) -> Placement:
        """The node, which was somewhere else, on an axis with these focal points of its own."""
        marks = self.marks_on(place, axis, own, self.shown_path)
        return _placement_on(place, axis, self._scene, marks=marks, **attributes)

    def marks_on(
        self, place: AxisPlace, staying: OpticalAxis, own: tuple[Focus, ...], path: NodePath
    ) -> tuple[FocalMark, ...]:
        """The focal points of what is dragged along an axis, and those they can meet.

        Args:
            place: where the element is.
            staying: the axis with all that stays where it is.
            own: counted from the element's position.
            path: of the element, for its marks.
        """
        pose = place.element.pose
        along, _ = staying.pose.to_local(pose.x, pose.y)  # [m]
        sides = self.sides_with(place, place.element)
        return (
            *self.around.marks_in_slot(place.axis_path, staying, place.index, own, along, sides),
            *(focus.moved((pose.x, pose.y)).reflected(sides).mark(path) for focus in own),
        )

    def _moving_sides(self, place: AxisPlace | None, node: ListedNode) -> tuple[FlatSide, ...]:
        """The flat mirrors that a drag may move: the node, or all on the axis where it is now."""
        if place is not None:
            return flat_sides(place.axis, place.axis_path)
        return flat_sides(node, self.shown_path)

    def sides_with(self, place: AxisPlace | None, node: ListedNode) -> tuple[FlatSide, ...]:
        """All flat mirrors with the dragged node where it is now."""
        axis_path = None if place is None else place.axis_path
        return self.around.sides(without=axis_path) + self._moving_sides(place, node)

    def with_marks(self, placement: Placement) -> Placement:
        """With what it has snapped to, and what flat mirrors change about the focal marks. See the
        module docstring."""
        node, place = placement.node, placement.axis_place
        moving = self._moving_sides(place, node)
        sides = self.sides_with(place, node)
        met = self._met_marks(placement.snaps) if place is None else ()
        if not sides and not met:
            return placement
        marks = placement.marks
        if marks is None:
            own = focal_marks(node, self.shown_path, self._scene.design_wavelength, sides)
            marks = own + met
        if isinstance(node, OpticalAxis):
            marks += self.around.reflected_marks(sides)
        if moving:
            marks += self.around.free_marks(sides) + self.around.reflected_marks(sides, moving)
        unique = {(mark.kind, mark.x, mark.y, mark.owner): mark for mark in marks}
        return replace(
            placement, marks=tuple(unique.values()), flat_sides=sides, all_marks=bool(moving)
        )

    def _met_marks(self, snaps: tuple[Snap, ...]) -> tuple[FocalMark, ...]:
        """The marks of a node that has snapped to these. A focal point on an Optical Axis has none
        in the views while the axis isn't selected, so it shows here."""
        met = [snap.met for snap in snaps if snap.met is not None and snap.met.side is not None]
        if not met:
            return ()
        # it only must not be that of the node
        path = next(path for path, _ in self.axes if path != self.shown_path)
        return tuple(focus.mark(path) for focus in met)

    def free_placement(
        self,
        point: Point,
        pixel_size: float,
        view: View | None,
        exact: bool,
        in_x: bool = True,
        in_y: bool = True,
        prefix: str = "",
    ) -> Placement:
        """The node on no Optical Axis.

        Args:
            point: where its position would be [m].
            pixel_size: the zoom [m per logical pixel].
            view: what the view with the cursor shows [m]. None: no other node attracts.
            exact: nothing attracts, and nothing is rounded.
            in_x, in_y: whether it can be moved that way. The other coordinate stays as it is.
            prefix: for the text.
        """
        node, centre = self._node, self._scene.height / 2  # [m]
        rounded = resting_point(self._scene, *point, pixel_size, exact)  # [m]
        x, y = rounded[0] if in_x else point[0], rounded[1] if in_y else point[1]
        snaps = ()
        if not exact and view is not None:
            on_centre_line = y == centre
            attracted_in_x, attracted_in_y = in_x, in_y and not on_centre_line
            snapped_x, snapped_y, snaps = self.around.near_point(
                self._own_foci(None, node),
                (point[0], centre if on_centre_line else point[1]),
                REACH * pixel_size,
                view,
                attracted_in_x,
                attracted_in_y,
                line=node.pose.angle if isinstance(node, OpticalAxis) else None,
            )
            x = x if snapped_x is None else snapped_x
            y = y if snapped_y is None else snapped_y
        return Placement(
            node=replace(node, pose=replace(node.pose, x=x, y=y)),
            on_centre_line=not exact and y == centre,
            snaps=snaps,
            text=_with_snaps(prefix + _position_text(x, y), snaps),
        )


class NodeDrag:
    """A drag of a node from its beginning to its end. See the module docstring.

    Args:
        project: with the node as it is now.
        path: the node.
        grip: what ``grip_at`` gives: MOVE, ROTATE or one of the node's shape handles.
        x, y: where the mouse was pressed [m].
    """

    def __init__(
        self, project: Project, path: NodePath, grip: Grip | ShapeHandle, x: float, y: float
    ) -> None:
        if path.is_attached and grip is Grip.ROTATE:
            raise ValueError("a node on an Optical Axis has the direction of the axis")
        self.project, self.path, self.grip = project, path, grip
        self._node = free_node(project, path)
        self._start = (x, y)  # [m]
        self._snapping = _Snapping(project, self._node, path)
        self._own_foci: dict[bool, tuple[Focus, ...]] = {}  # on its axis, with Shift or without
        self._step = tidy_step(project.scene.design_wavelength)  # [m]
        self._has_left = False  # an attached node was taken off its axis on the way

    def placed_at(
        self,
        x: float,
        y: float,
        pixel_size: float,
        straight: bool = False,
        exact: bool = False,
        view: View | None = None,
    ) -> Placement:
        """Where the node is with the cursor at a point [m].

        Args:
            pixel_size: the zoom [m per logical pixel], for everything that attracts.
            straight: Shift is down.
            exact: Alt is down.
            view: what the view with the cursor shows [m]. Only the nodes in it attract, and without
                a view none does.
        """
        if isinstance(self.grip, ShapeHandle):
            placement = self._reshaped(x, y, pixel_size, straight, exact)
        elif self.grip is Grip.ROTATE:
            placement = self._rotated(x, y, pixel_size, straight, exact)
        else:
            placement = self._moved(x, y, pixel_size, straight, exact, view)
        return self._snapping.with_marks(placement)

    def _own_axis(self) -> tuple[NodePath, OpticalAxis, OpticalAxis]:
        """The path of the axis that the node was on, the axis, and the axis without the node."""
        path = replace(self.path, attached_index=None)
        return path, node_at(self.project, path), dict(self._snapping.axes)[path]

    def _moved(
        self,
        x: float,
        y: float,
        pixel_size: float,
        straight: bool,
        exact: bool,
        view: View | None,
    ) -> Placement:
        pose = self._node.pose
        shift_x, shift_y = x - self._start[0], y - self._start[1]  # [m]
        if self.path.is_attached:
            along, across = replace(pose, x=0.0, y=0.0).to_local(shift_x, shift_y)  # [m]
            near = abs(across) <= DETACH_DISTANCE * pixel_size
            if straight or (near and not self._has_left):
                return self._moved_along(along, pixel_size, straight, exact, view)
            self._has_left = True
        way = None  # [-]
        if straight:
            way = (1.0, 0.0) if abs(shift_x) >= abs(shift_y) else (0.0, 1.0)
            shift_x, shift_y = shift_x * way[0], shift_y * way[1]
        point = (pose.x + shift_x, pose.y + shift_y)  # [m]
        placement = None
        if not exact:
            placement = self._snapping.on_an_axis(point, pixel_size, view, way)
        if placement is None:
            in_x, in_y = way is None or way[0] == 1.0, way is None or way[1] == 1.0
            prefix = "Detached: " * self.path.is_attached
            placement = self._snapping.free_placement(
                point, pixel_size, view, exact, in_x, in_y, prefix
            )
        return self._with_those_left(placement) if self.path.is_attached else placement

    def _with_those_left(self, placement: Placement) -> Placement:
        """With the signs of all contacts on the axis that the node has left, which are drawn anew
        while something on it is dragged."""
        axis_path, _, axis = self._own_axis()
        place, wavelength = placement.axis_place, self.project.scene.design_wavelength  # [m]
        if place is not None and place.axis_path == axis_path:  # back again, somewhere else
            axis = place.axis
            new = {contact.path for contact in placement.contacts}
        else:
            new = set()
        left = axis_contacts(axis, axis_path, wavelength)
        kept = tuple(contact for contact in left if contact.path not in new)
        return replace(placement, contacts=(*placement.contacts, *kept))

    def _moved_along(
        self,
        distance: float,
        pixel_size: float,
        with_those_behind: bool,
        exact: bool,
        view: View | None,
    ) -> Placement:
        """On its axis, this far [m] from where it was, or as far as there is room."""
        axis_path, axis, _ = self._own_axis()
        index = self.path.attached_index
        gap = axis.entries[index].gap + distance  # [m]
        if not exact and view is not None:
            snapped = self._snapped_along(distance, REACH * pixel_size, with_those_behind, view)
            if snapped is not None:
                return snapped
        if not exact:
            gap = round_to_step(gap, self._step)
        moved = moved_along(axis, index, gap, with_those_behind)
        place = AxisPlace(axis_path=axis_path, axis=moved, index=index)
        stopped = moved.entries[index].gap != gap
        text = _gaps_text(place) + " (limit)" * stopped
        return self._placement_along(place, text, with_those_behind)

    def _placement_along(
        self, place: AxisPlace, text: str, with_those_behind: bool, snaps: tuple[Snap, ...] = ()
    ) -> Placement:
        """What the drag shows of the element on its own axis."""
        _, _, without = self._own_axis()
        return _placement_on(
            place,
            without,
            self.project.scene,
            text,
            was_here=True,
            with_those_behind=with_those_behind,
            snaps=snaps,
            marks=self._snapping.marks_on(
                place,
                self._staying(with_those_behind),
                self._foci_along(with_those_behind),
                self.path,
            ),
        )

    def _staying(self, with_those_behind: bool) -> OpticalAxis:
        """Its axis with all that a move along it leaves where it is."""
        _, axis, without = self._own_axis()
        if not with_those_behind:
            return without
        return replace(axis, entries=axis.entries[: self.path.attached_index])

    def _foci_along(self, with_those_behind: bool) -> tuple[Focus, ...]:
        """What brings its focal points along on its axis, counted from its position: the element,
        or with those behind all of them together."""
        if with_those_behind not in self._own_foci:
            _, axis, _ = self._own_axis()
            index, wavelength = self.path.attached_index, self.project.scene.design_wavelength
            self._own_foci[with_those_behind] = (
                own_foci_with_those_behind(axis, index, wavelength)
                if with_those_behind
                else own_foci(axis.placed_elements()[index], wavelength)
            )
        return self._own_foci[with_those_behind]

    def _snapped_along(
        self, distance: float, reach: float, with_those_behind: bool, view: View
    ) -> Placement | None:
        """The same where another node attracts it from within reach [m], if any does, and if there
        is room."""
        axis_path, axis, _ = self._own_axis()
        index = self.path.attached_index
        present, _ = axis.pose.to_local(self._node.pose.x, self._node.pose.y)  # [m]
        element = axis.entries[index].element
        for found in self._snapping.around.in_slot(
            axis_path,
            self._staying(with_those_behind),
            index,
            self._foci_along(with_those_behind),
            present + distance,
            reach,
            view,
            element.axial_extent() if element.enabled else None,
        ):
            gap = axis.entries[index].gap + found.place - present  # [m]
            gap = round_to_step(gap, SNAP_PRECISION)
            moved = moved_along(axis, index, gap, with_those_behind)
            if abs(moved.entries[index].gap - gap) <= SAME_PLACE:
                place = AxisPlace(axis_path=axis_path, axis=moved, index=index)
                text = _with_snaps(_gaps_text(place), (found.snap,))
                return self._placement_along(place, text, with_those_behind, (found.snap,))
        return None

    def _rotated(
        self, x: float, y: float, pixel_size: float, straight: bool, exact: bool
    ) -> Placement:
        pose = self._node.pose
        start_x, start_y = pose.to_local(*self._start)  # [m]
        local_x, local_y = pose.to_local(x, y)  # [m]
        turned = math.atan2(local_y, local_x) - math.atan2(start_y, start_x)  # [rad]
        if math.hypot(local_x, local_y) < pixel_size:  # in the very centre there is no direction
            turned = 0.0
        step = STRAIGHT_ANGLE_STEP if straight else 0.0 if exact else ANGLE_STEP  # [°]
        new_pose = replace(pose, angle=_rounded_angle(pose.angle + turned, step))
        return Placement(
            node=replace(self._node, pose=new_pose),
            rotation_handle=new_pose.to_scene(start_x, start_y),  # it goes around with the node
            text=f"Rotation {field_text(round(math.degrees(new_pose.angle), 2))}°",
        )

    def _reshaped(
        self, x: float, y: float, pixel_size: float, straight: bool, exact: bool
    ) -> Placement:
        shift = (x - self._start[0], y - self._start[1])  # [m]
        result = reshaped(self._node, self.grip, shift, pixel_size, self._step, straight, exact)
        if not self.path.is_attached:
            return Placement(node=result.node, shape_handle=result.handle, text=result.text)
        axis_path, axis, without = self._own_axis()
        index = self.path.attached_index
        changed = with_element(axis, index, result.node)
        place = AxisPlace(axis_path=axis_path, axis=changed, index=index)
        handle = handle_on(place.element, self.grip)
        scene = self.project.scene
        sides = self._snapping.sides_with(place, place.element)
        marks = attached_focal_marks(changed, self.path, scene.design_wavelength, sides)
        return _placement_on(
            place, without, scene, result.text, was_here=True, shape_handle=handle, marks=marks
        )

    def edit(self, placement: Placement) -> Edit:
        """The Edit that makes a placement of this drag part of the Project."""
        name, place = display_name(self._node), placement.axis_place
        if isinstance(self.grip, ShapeHandle):  # called like the same change in the panel
            label = f"Change {handle_label(self._node, self.grip)} of {name}"
        elif place is None or (self.path.is_attached and place.axis_path.index == self.path.index):
            label = f"{'Rotate' if self.grip is Grip.ROTATE else 'Move'} {name}"
        else:
            label = f"Attach {name} to {display_name(place.axis)}"
        if place is not None:
            return put_on_axis(self.project, self.path, place, label)
        if self.path.is_attached:
            return detach_node(self.project, self.path, placement.node.pose)
        return replace_node(self.project, self.path, placement.node, label)


class NewNodeDrag:
    """A Builder item on its way into the Scene. It has the methods of ``NodeDrag``.

    Args:
        project: to add it to.
        item: which one.
    """

    def __init__(self, project: Project, item: BuilderItem) -> None:
        self.project = project
        self._node = builder_node(item, project.scene, 0.0, 0.0)
        self._snapping = _Snapping(project, self._node)
        self.path = add_node(project, self._node).selection  # what it gets when it is dropped
        self._snapping.shown_path = self.path

    def placed_at(
        self,
        x: float,
        y: float,
        pixel_size: float,
        straight: bool = False,
        exact: bool = False,
        view: View | None = None,
    ) -> Placement:
        """Where the node is with the cursor at a point [m]. The arguments are those of
        ``NodeDrag.placed_at``. ``straight`` has no meaning, as the node comes from nowhere. An
        Optical Axis stays at the left Edge, and the cursor only sets its height."""
        if not exact and (
            snapped := self._snapping.on_an_axis((x, y), pixel_size, view, turn=True)
        ):
            return self._snapping.with_marks(snapped)
        is_axis = isinstance(self._node, OpticalAxis)
        if is_axis:
            x = self._node.pose.x
        return self._snapping.with_marks(
            self._snapping.free_placement((x, y), pixel_size, view, exact, in_x=not is_axis)
        )

    def placed_in(self, view: View, pixel_size: float) -> Placement:
        """Where the node goes without being dragged: to the ``middle_of_view``, by the same rules.
        An Optical Axis goes to the centre line, whatever the view shows [m]."""
        x, y = middle_of_view(self.project.scene, view)  # [m]
        if isinstance(self._node, OpticalAxis):
            y = self.project.scene.height / 2
        return self.placed_at(x, y, pixel_size)

    def edit(self, placement: Placement) -> Edit:
        """The Edit that adds the node there."""
        if placement.axis_place is not None:
            label = f"Add {display_name(self._node)}"
            return put_on_axis(self.project, None, placement.axis_place, label)
        return add_node(self.project, placement.node)
