"""Moving, rotating, reshaping and adding a node by hand, without Qt (SPEC §6, *Mouse and keyboard*,
*Editing*): what a press of the mouse takes hold of, and what becomes of the node with the cursor
and the modifier keys as they are.

**Taking hold.** ``grip_at`` says what a drag that begins at a point does with the *selected* node:
rotate it (on its rotation handle), change one of its sizes (on a shape handle), move it (anywhere
else on it, also where another node lies on top), or nothing, because it is on an Optical Axis.
Anywhere else there is no grip, and the drag pans.

**What follows.** A ``NodeDrag`` remembers where it began. ``placed_at`` is a function of the
present cursor alone, so it makes no difference how many mouse moves arrived on the way. The
*result* is rounded, not the distance: a node that was at an odd position ends at a round one.

- *Move:* to the tidy step (``conversions.tidy_step``), and onto the Scene's horizontal centre line
  within ``CENTRE_LINE_REACH`` of it. ``straight`` (Shift) keeps the node's x or y, whichever the
  cursor has moved less along, exactly as it was. ``exact`` (Alt) leaves out rounding and centre
  line.
- *Rotate:* about the Pose's position, by the angle that the cursor has gone around it, to whole
  degrees, and to a right angle (0°, ±90°, 180°) within ``RIGHT_ANGLE_REACH`` of it. With
  ``straight`` to multiples of 15°, also together with ``exact``, which else leaves out both.
- *Reshape:* one size, by the rules of ``shape_handles.py``. The Pose stays.

``resting_point`` is the rule for positions alone.

**A new node.** A ``NewNodeDrag`` brings a Builder item into the Scene, by the same rule and with
the same methods. The cursor holds it at its Pose's position. ``middle_of_view`` is where an item
goes that is added without dragging it.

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

from wave_dojo.app.conversions import round_to_step, tidy_step
from wave_dojo.app.defaults import BuilderItem, builder_node
from wave_dojo.app.edits import (
    Edit,
    ListedNode,
    NodePath,
    add_node,
    display_name,
    node_at,
    replace_node,
)
from wave_dojo.app.number_text import MICROMETRE, field_text
from wave_dojo.app.overlays import HIT_DISTANCE, Outline, node_outlines, pieces_within
from wave_dojo.app.shape_handles import (
    SHAPE_HANDLE_REACH,
    ShapeHandle,
    handle_label,
    reshaped,
    visible_handles,
)
from wave_dojo.model import (
    BasicShape,
    Circle,
    OpticalAxis,
    PointSource,
    Project,
    Scene,
    Source,
)
from wave_dojo.raster.geometry import PlacedElement, contains

CENTRE_LINE_REACH = 6.0  # [px] the centre line attracts a dragged node from this far away
ANGLE_STEP = 1.0  # [°] of a dragged rotation
STRAIGHT_ANGLE_STEP = 15.0  # [°] with Shift
RIGHT_ANGLE_REACH = 3.0  # [°] 0°, ±90° and 180° attract a rotation from this far away
ROTATION_HANDLE_GAP = 24.0  # [px] from the outline to the centre of the rotation handle
ROTATION_HANDLE_RADIUS = 11.0  # [px]
ROTATION_HANDLE_REACH = 12.0  # [px] it is hit from this far away, measured from its centre
ROTATION_HANDLE_MARGIN = 14.0  # [px] it keeps this distance from the border of the view

_HANDLE_DIRECTIONS = ((0.0, 1.0), (0.0, -1.0), (1.0, 0.0), (-1.0, 0.0))  # [-] local, best first

type View = tuple[float, float, float, float]  # [m] (x_min, y_min, x_max, y_max) of what it shows
type Point = tuple[float, float]  # [m] in the Scene


class Grip(Enum):
    """What a drag does with the whole of the selected node. A drag that changes one of its sizes
    has the ``ShapeHandle`` for a grip instead."""

    MOVE = auto()
    ROTATE = auto()
    LOCKED = auto()  # nothing: it is on an Optical Axis, whose Gaps place it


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
        local_x, local_y = element.pose.to_local(x, y)  # [m]
        if contains(element, np.float64(local_x), np.float64(local_y)):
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
    if path is None or path.index is None or path.is_attached:
        return rotation, ()
    others = () if rotation is None else (rotation,)
    return rotation, visible_handles(node_at(project, path), view, pixel_size, others)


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
        return Grip.LOCKED if path.is_attached else Grip.MOVE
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
    shown_x, shown_y = (field_text(round(value / MICROMETRE, 3)) for value in (x, y))
    return f"x = {shown_x} µm, y = {shown_y} µm"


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
    rotation_handle: Point | None = None  # [m] while it rotates
    shape_handle: ShapeHandle | None = None  # the one that is being dragged
    text: str  # the new values for the user, "x = 12.3 µm, y = 16.5 µm"


class NodeDrag:
    """A drag of a node from its beginning to its end. See the module docstring.

    Args:
        project: with the node as it is now.
        path: the node. It mustn't be attached to an Optical Axis.
        grip: what ``grip_at`` gives: MOVE, ROTATE or one of the node's shape handles.
        x, y: where the mouse was pressed [m].
    """

    def __init__(
        self, project: Project, path: NodePath, grip: Grip | ShapeHandle, x: float, y: float
    ) -> None:
        if path.is_attached or grip is Grip.LOCKED:
            raise ValueError("a node on an Optical Axis has no Pose of its own")
        self.project, self.path, self.grip = project, path, grip
        self._node = node_at(project, path)
        self._start = (x, y)  # [m]

    def placed_at(
        self, x: float, y: float, pixel_size: float, straight: bool = False, exact: bool = False
    ) -> Placement:
        """Where the node is with the cursor at a point [m].

        Args:
            pixel_size: the zoom [m per logical pixel], for everything that attracts.
            straight: Shift is down.
            exact: Alt is down.
        """
        if isinstance(self.grip, ShapeHandle):
            return self._reshaped(x, y, pixel_size, straight, exact)
        if self.grip is Grip.ROTATE:
            return self._rotated(x, y, pixel_size, straight, exact)
        return self._moved(x, y, pixel_size, straight, exact)

    def _moved(
        self, x: float, y: float, pixel_size: float, straight: bool, exact: bool
    ) -> Placement:
        scene, pose = self.project.scene, self._node.pose
        shift_x, shift_y = x - self._start[0], y - self._start[1]  # [m]
        new_x, new_y = resting_point(
            scene, pose.x + shift_x, pose.y + shift_y, pixel_size, exact
        )  # [m]
        if straight and abs(shift_x) >= abs(shift_y):
            new_y = pose.y
        elif straight:
            new_x = pose.x
        return Placement(
            node=replace(self._node, pose=replace(pose, x=new_x, y=new_y)),
            on_centre_line=not exact and new_y == scene.height / 2,
            text=_position_text(new_x, new_y),
        )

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
        step = tidy_step(self.project.scene.design_wavelength)  # [m]
        result = reshaped(self._node, self.grip, shift, pixel_size, step, straight, exact)
        return Placement(node=result.node, shape_handle=result.handle, text=result.text)

    def edit(self, placement: Placement) -> Edit:
        """The Edit that makes a placement of this drag part of the Project."""
        name = display_name(self._node)
        if isinstance(self.grip, ShapeHandle):  # called like the same change in the panel
            label = f"Change {handle_label(self._node, self.grip)} of {name}"
        else:
            label = f"{'Rotate' if self.grip is Grip.ROTATE else 'Move'} {name}"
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
        self.path = add_node(project, self._node).selection  # what it gets when it is dropped

    def placed_at(
        self, x: float, y: float, pixel_size: float, straight: bool = False, exact: bool = False
    ) -> Placement:
        """Where the node is with the cursor at a point [m]. The arguments are those of
        ``NodeDrag.placed_at``. ``straight`` has no meaning, as the node comes from nowhere."""
        scene = self.project.scene
        x, y = resting_point(scene, x, y, pixel_size, exact)  # [m]
        return Placement(
            node=replace(self._node, pose=replace(self._node.pose, x=x, y=y)),
            on_centre_line=not exact and y == scene.height / 2,
            text=_position_text(x, y),
        )

    def edit(self, placement: Placement) -> Edit:
        """The Edit that adds the node there."""
        return add_node(self.project, placement.node)
