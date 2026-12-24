"""Edit operations: functions from a Project to an Edit, which holds the changed Project (SPEC §6).

**Nodes and paths.** A node is an entry of the Project tree: the Scene, the Simulation settings,
the Display settings, a Source, an Optical Element, an element attached to an Optical Axis, or a
Probe. The model gives nodes no permanent identity, so a ``NodePath`` (group and index) addresses
one within a particular Project (ADR 0006). An operation that shifts indices returns the path to
select afterwards.

**Edits.** Every operation leaves its input alone and returns an ``Edit``: the new Project, the
path to select, and a label for the Undo menu. ``Document.apply`` makes it the open Project. An
operation that would give an impossible Project raises ProjectError with the model's own message.

**Elements on an Optical Axis** have a Gap instead of a Pose, and the operations keep the rest of
the axis in place where they can:

- deleting one adds its Gap and thickness to the Gap of the next, so the ones behind don't move,
- moving one up or down swaps two elements and keeps the Gaps where they are along the axis, so
  the ones behind don't move either,
- a duplicate comes right after its original with the same Gap, and pushes the ones behind back,
- moving one along the axis (``moved_along``) makes one Gap larger and the next one smaller. It
  stops where it touches a neighbour. The ones behind can also move along, with their Gaps,
- attaching one (``place_on_axis``) puts it between those in front of it and behind it. Only if the
  Gap there is too short, the ones behind move back, all by the same distance and just enough,
- detaching one, or all by removing the axis, leaves everything where it is.

An ``AxisPlace`` is an Optical Axis as it would become with an element on it. A drag makes one at
every mouse move, to show it, which is quick, as no Scene has to be made and checked. The last one
becomes an Edit with ``put_on_axis``.

Gaps are added up as decimal numbers, so that they stay as round as they were, and a move and its
reverse give the same bits. An element that touches its neighbour has a Gap of exactly 0.

**Switched off and Reverse.** ``switch_node`` changes only the node's own ``enabled``, also on a
Switched off axis. ``reversed_element`` turns an element front to back: whatever belongs to one of
its two surfaces has to change sides there.

**The size of the Scene** (``resize_scene``). The Scene begins at (0, 0), whichever Edge is moved.
So a dragged right or top Edge is nothing but another width or height, as if it were typed. For the
left or bottom Edge, all nodes get another x or y by the same length, so that they stay where they
are among each other and on the screen, and only their coordinates change. With *Scale positions*,
nodes keep their fraction of the size, and all four Edges give what a typed size does.

``dragged_size`` rounds and limits a dragged size. With the right or top Edge, the new size is a
multiple of the tidy step. With the left or bottom Edge the *way* is, so that the coordinates of the
nodes stay as round as they are. But a tidy step is no whole number of cells (100 nm and 55 nm in a
new Project), and nodes that lie differently on the cells give a slightly different picture: up to
5% of the largest Intensity behind a Lens, and 22% in front of a mirror, whose standing wave moves
with its staircase. So of the tidy steps within ``WHOLE_CELLS_REACH`` it takes the one nearest to a
whole number of cells. In a new Project that is every 1.1 µm (20 cells), and the waves are the same
to 10⁻⁵. At other wavelengths and resolutions the nodes are 0.03 cells off in the median, and up to
half a cell where cell size and tidy step hardly drift against each other.

**Sources and the grid.** The shortest wavelength in use sets the cell size (SPEC §3.3). So an
operation that adds, deletes or changes a Source may change the cell size too, as part of the same
Edit, and keeps the cells per wavelength. Those change only when the first Source gets the Spectrum
or the last one loses it (``conversions.with_resolution_of``).
"""

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import StrEnum

from wave_dojo.app.conversions import round_to_step, tidy_step, with_resolution_of
from wave_dojo.model import (
    AxisEntry,
    BasicShape,
    CurvedMirror,
    DiffractionGrating,
    DisplaySettings,
    GaussianBeam,
    Lens,
    LineSource,
    OpticalAxis,
    PointSource,
    Polygon,
    Pose,
    Probe,
    Project,
    Scene,
    SimulationSettings,
    Source,
)
from wave_dojo.model.elements import ATTACHABLE_ELEMENT_TYPES, AttachableElement

WHOLE_CELLS_REACH = 5  # [tidy steps] that a dragged left or bottom Edge is off, to suit the cells
_FLOAT_NOISE = 1e-15  # [m] lengths that differ by less are the same
_NOISE_DECIMALS = 16  # [-] of a length in m: 0.1 fm, far below everything that matters
DUPLICATE_OFFSET_PER_HEIGHT = 0.05  # [-] a duplicate's shift along x, in Scene heights

type ListedNode = Lens | CurvedMirror | BasicShape | OpticalAxis | Source | Probe
type Node = Scene | SimulationSettings | DisplaySettings | ListedNode


# ============================================
# PATHS
# ============================================


class NodeGroup(StrEnum):
    """The children of the Project tree's root. The values of the last three are the names of the
    Scene's fields."""

    SCENE = "scene"
    SIMULATION = "simulation"
    DISPLAY = "display"
    SOURCES = "sources"
    OPTICAL_ELEMENTS = "optical_elements"
    PROBES = "probes"


LISTED_GROUPS = (NodeGroup.SOURCES, NodeGroup.OPTICAL_ELEMENTS, NodeGroup.PROBES)


@dataclass(frozen=True)
class NodePath:
    """Where a node is in the Project tree. Valid only for the Project it was made for.

    ``NodePath(NodeGroup.SCENE)``: the Scene itself. ``NodePath(NodeGroup.SOURCES, 0)``: the first
    Source. ``NodePath(NodeGroup.OPTICAL_ELEMENTS, 2, 1)``: the second element attached to the
    Optical Axis that is the third Optical Element.
    """

    group: NodeGroup
    index: int | None = None  # [-] within a listed group
    attached_index: int | None = None  # [-] along an Optical Axis

    def __post_init__(self) -> None:
        if (self.index is not None) != (self.group in LISTED_GROUPS):
            raise ValueError(f"{self}: Sources, Optical Elements and Probes need an index")
        if self.attached_index is not None and self.group is not NodeGroup.OPTICAL_ELEMENTS:
            raise ValueError(f"{self}: only an Optical Axis has attached elements")
        if min(self.index or 0, self.attached_index or 0) < 0:
            raise ValueError(f"{self}: an index can't be negative")

    @property
    def is_attached(self) -> bool:
        """Whether this is an element attached to an Optical Axis."""
        return self.attached_index is not None


SCENE_PATH = NodePath(NodeGroup.SCENE)
SIMULATION_PATH = NodePath(NodeGroup.SIMULATION)
DISPLAY_PATH = NodePath(NodeGroup.DISPLAY)


@dataclass(frozen=True, kw_only=True)
class Edit:
    """The result of an edit operation."""

    project: Project
    selection: NodePath | None  # the node to select afterwards, a path in ``project``
    label: str  # what was done, for the Undo menu: "Delete Lens 1"
    # [m] along x and y: how much larger the coordinates of a place on the screen are now. Only the
    # left and the bottom Edge change them, as the Scene always begins at (0, 0)
    coordinate_shift: tuple[float, float] = (0.0, 0.0)


def _listed_nodes(project: Project, path: NodePath) -> tuple[ListedNode, ...]:
    """All nodes of a listed group, checking that the path's index exists."""
    if path.group not in LISTED_GROUPS:
        raise ValueError(f"the {path.group} is always there: it can only be replaced")
    nodes = getattr(project.scene, path.group)
    if path.index >= len(nodes):
        raise LookupError(f"the Project has no node at {path}")
    return nodes


def _axis_at(project: Project, path: NodePath) -> OpticalAxis:
    """The Optical Axis that an attached element's path runs through, checking both indices."""
    axis = _listed_nodes(project, path)[path.index]
    if not isinstance(axis, OpticalAxis) or path.attached_index >= len(axis.entries):
        raise LookupError(f"the Project has no node at {path}")
    return axis


def axis_entry_at(project: Project, path: NodePath) -> AxisEntry:
    """The entry, element and Gap, of an element attached to an Optical Axis."""
    return _axis_at(project, path).entries[path.attached_index]


def node_at(project: Project, path: NodePath) -> Node:
    """The node at a path. For an attached element, that is the element without its Gap
    (``axis_entry_at``). Raises LookupError if there is none."""
    if path.group not in LISTED_GROUPS:
        return getattr(project, path.group)
    if path.is_attached:
        return axis_entry_at(project, path).element
    return _listed_nodes(project, path)[path.index]


# ============================================
# NAMES
# ============================================

_TYPE_NAMES = {
    Scene: "Scene",
    SimulationSettings: "Simulation",
    DisplaySettings: "Display",
    Lens: "Lens",
    CurvedMirror: "Curved Mirror",
    OpticalAxis: "Optical Axis",
    Probe: "Probe",
    PointSource: "Point Source",
    LineSource: "Line Source",
    GaussianBeam: "Gaussian Beam",
    DiffractionGrating: "Diffraction Grating",
}
_NUMBERED_NAME = re.compile(r"(?P<base>.*\S)\s+\d+", re.DOTALL)


def type_name(node: Node) -> str:
    """What kind of node this is, as shown to the user. A Basic Shape is called after its
    geometry ("Rectangle"), a Source after its shape ("Gaussian Beam")."""
    if isinstance(node, BasicShape):
        kind = type(node.geometry)
        return _TYPE_NAMES.get(kind, kind.__name__)
    if isinstance(node, Source):
        return _TYPE_NAMES[type(node.shape)]
    return _TYPE_NAMES[type(node)]


def display_name(node: Node) -> str:
    """The node's name, or its type if it has none."""
    return getattr(node, "name", "") or type_name(node)


def names_in(scene: Scene) -> set[str]:
    """Every name in use in the Scene, those of attached elements included."""
    nodes = [*scene.optical_elements, *scene.sources, *scene.probes]
    for element in scene.optical_elements:
        if isinstance(element, OpticalAxis):
            nodes += [entry.element for entry in element.entries]
    return {node.name for node in nodes}


def numbered_name(base: str, taken: Iterable[str], first_number: int = 1) -> str:
    """The base with the lowest number that isn't taken yet: "Lens 1"."""
    taken = set(taken)
    number = first_number
    while f"{base} {number}" in taken:
        number += 1
    return f"{base} {number}"


def _duplicate_name(node: ListedNode, taken: set[str]) -> str:
    """The name of a duplicate: "Lens 1" → "Lens 2", "Collimator" → "Collimator 2", and a node
    without a name gets its type and a number."""
    if not node.name:
        return numbered_name(type_name(node), taken)
    if match := _NUMBERED_NAME.fullmatch(node.name):
        return numbered_name(match["base"], taken)
    return numbered_name(node.name, taken, first_number=2)


# ============================================
# OPERATIONS
# ============================================


def _with_listed_nodes(project: Project, group: NodeGroup, nodes: Iterable[ListedNode]) -> Project:
    scene = replace(project.scene, **{group.value: tuple(nodes)})
    if group is NodeGroup.SOURCES:
        scene = with_resolution_of(scene, project.scene)
    return replace(project, scene=scene)


def _with_axis_entries(project: Project, path: NodePath, entries: Iterable[AxisEntry]) -> Project:
    """The Project with other entries on the Optical Axis that the path runs through."""
    nodes = list(_listed_nodes(project, path))
    nodes[path.index] = replace(nodes[path.index], entries=tuple(entries))
    return _with_listed_nodes(project, path.group, nodes)


def replace_node(
    project: Project, path: NodePath, node: Node | AxisEntry, label: str | None = None
) -> Edit:
    """Put another node in the place of the one at the path.

    Args:
        project: the Project to edit.
        path: the node to replace, which stays selected.
        node: what to put there, usually ``dataclasses.replace`` of the present node. For an
            attached element, either the element, which keeps its Gap, or an AxisEntry with both.
        label: for the Undo menu, default "Change <name>".
    """
    present = node_at(project, path)  # checks the path
    if path.is_attached:
        entries = list(_axis_at(project, path).entries)
        if not isinstance(node, AxisEntry):
            node = replace(entries[path.attached_index], element=node)
        entries[path.attached_index] = node
        changed = _with_axis_entries(project, path, entries)
    elif path.group in LISTED_GROUPS:
        nodes = list(_listed_nodes(project, path))
        nodes[path.index] = node
        changed = _with_listed_nodes(project, path.group, nodes)
    else:
        changed = replace(project, **{path.group.value: node})
    return Edit(project=changed, selection=path, label=label or f"Change {display_name(present)}")


def with_scaled_positions(scene: Scene, old_width: float, old_height: float) -> Scene:
    """A Scene that was resized, with every node at the same fraction of its width and height as
    before. Sizes and rotations stay, and so do the Gaps on an Optical Axis.

    Args:
        scene: with its new size, and its nodes where they were.
        old_width, old_height: the size [m] before.
    """

    def scaled(position: float, old: float, new: float) -> float:
        # in decimal numbers, so that 0.2 of the width stays 0.2 and not 0.20000000000000004
        old, new = Decimal(repr(old)), Decimal(repr(new))
        return position if old == new else float(Decimal(repr(position)) / old * new)

    return _with_poses(
        scene,
        lambda pose: replace(
            pose,
            x=scaled(pose.x, old_width, scene.width),
            y=scaled(pose.y, old_height, scene.height),
        ),
    )


def _with_poses(scene: Scene, changed: Callable[[Pose], Pose]) -> Scene:
    """A Scene with another Pose for every node that has one. What is on an Optical Axis follows
    the axis."""

    def moved(nodes: Iterable[ListedNode]) -> tuple[ListedNode, ...]:
        return tuple(replace(node, pose=changed(node.pose)) for node in nodes)

    return replace(
        scene,
        sources=moved(scene.sources),
        optical_elements=moved(scene.optical_elements),
        probes=moved(scene.probes),
    )


def rename_node(project: Project, path: NodePath, name: str) -> Edit:
    """Give a Source, Optical Element or Probe another name, which may be empty."""
    node = node_at(project, path)
    if path.group not in LISTED_GROUPS:
        raise ValueError(f"the {path.group} has no name")
    return replace_node(
        project, path, replace(node, name=name), label=f"Rename {display_name(node)}"
    )


def switch_node(project: Project, path: NodePath) -> Edit:
    """Switch a Source, Optical Element, Optical Axis or Probe off, or on again. What is on an axis
    keeps its own setting, and an element on a Switched off axis stays off either way."""
    node = node_at(project, path)
    if path.group not in LISTED_GROUPS:
        raise ValueError(f"the {path.group} is always on")
    label = f"Switch {display_name(node)} {'off' if node.enabled else 'on'}"
    return replace_node(project, path, replace(node, enabled=not node.enabled), label=label)


def reversed_element(element: AttachableElement) -> AttachableElement:
    """The element turned front to back, as if rotated by 180° about its local origin, with the
    same Pose. A shape that looks the same from both sides comes back equal.

    A point (x, y) of the element goes to (−x, −y). So a Lens's rear surface becomes its front one,
    bent the other way. A conic constant goes with its surface."""
    match element:
        case Lens():
            return replace(
                element,
                radius_1=-element.radius_2,
                radius_2=-element.radius_1,
                conic_1=element.conic_2,
                conic_2=element.conic_1,
            )
        case CurvedMirror():
            return replace(element, radius=-element.radius)
        case BasicShape(geometry=Polygon(vertices=vertices)):
            # 0 − x instead of −x, because −0.0 would be a strange thing to read in a field
            turned = tuple((0.0 - x, 0.0 - y) for x, y in vertices)  # [m]
            return replace(element, geometry=Polygon(vertices=turned))
        case BasicShape():
            return element  # all others are symmetric about their origin
    raise TypeError(f"not an Optical Element with a front and a rear: {element!r}")


def can_be_reversed(node: Node) -> bool:
    """Whether Reverse would change a node: an Optical Element that isn't the same from both
    sides."""
    return isinstance(node, ATTACHABLE_ELEMENT_TYPES) and reversed_element(node) != node


def reverse_node(project: Project, path: NodePath) -> Edit:
    """Turn an Optical Element front to back. Its Pose or its Gap stays, and so do the elements
    behind it on an axis, because its thickness is the same."""
    element = node_at(project, path)
    label = f"Reverse {display_name(element)}"
    return replace_node(project, path, reversed_element(element), label=label)


def _node_with_a_pose(project: Project, path: NodePath) -> ListedNode:
    """The node at a path. Raises ValueError if it has no Pose of its own, as on an Optical Axis."""
    if path.is_attached or path.group not in LISTED_GROUPS:
        raise ValueError(f"{path}: this node has no Pose of its own")
    return node_at(project, path)


def place_node(project: Project, path: NodePath, pose: Pose) -> Edit:
    """Give a node another Pose. An Optical Axis takes everything on it along."""
    node = _node_with_a_pose(project, path)
    return replace_node(project, path, replace(node, pose=pose), label=f"Move {display_name(node)}")


def shift_node(project: Project, path: NodePath, steps_x: int, steps_y: int) -> Edit:
    """Move a node by a number of tidy steps along x and y, from wherever it is (arrow keys).

    An element on an Optical Axis moves along the axis instead, by as many steps forwards or
    backwards, until it touches a neighbour. The others stay. Only the direction nearer to that of
    the axis moves it: left and right on a horizontal one, both at 45°. If nothing moves, the Edit
    has the same Project."""
    if path.is_attached:
        return _shift_along_axis(project, path, steps_x, steps_y)
    pose = _node_with_a_pose(project, path).pose
    step = Decimal(repr(tidy_step(project.scene.design_wavelength)))  # [m]
    # in decimal numbers, so that three steps from 0 are 3e-07 and not 3.0000000000000004e-07
    x, y = (
        float(Decimal(repr(value)) + count * step)
        for value, count in ((pose.x, steps_x), (pose.y, steps_y))
    )  # [m]
    return place_node(project, path, replace(pose, x=x, y=y))


def _shift_along_axis(project: Project, path: NodePath, steps_x: int, steps_y: int) -> Edit:
    axis, index = _axis_at(project, path), path.attached_index
    label = f"Move {display_name(axis.entries[index].element)}"
    steps = 0  # [-] along the axis
    for count, component in (
        (steps_x, math.cos(axis.pose.angle)),
        (steps_y, math.sin(axis.pose.angle)),
    ):
        if abs(component) >= math.sqrt(0.5) - 1e-9:
            steps += count if component > 0 else -count
    step = tidy_step(project.scene.design_wavelength)  # [m]
    gap = exact_sum(axis.entries[index].gap, *[math.copysign(step, steps)] * abs(steps))  # [m]
    moved = moved_along(axis, index, gap)
    if moved == axis:
        return Edit(project=project, selection=path, label=label)
    axis_path = replace(path, attached_index=None)
    place = AxisPlace(axis_path=axis_path, axis=moved, index=index)
    return put_on_axis(project, path, place, label)


def add_node(project: Project, node: ListedNode) -> Edit:
    """Add a node at the end of its group, where an Optical Element wins every overlap."""
    if isinstance(node, Source):
        group = NodeGroup.SOURCES
    elif isinstance(node, Probe):
        group = NodeGroup.PROBES
    else:
        group = NodeGroup.OPTICAL_ELEMENTS
    nodes = getattr(project.scene, group)
    return Edit(
        project=_with_listed_nodes(project, group, (*nodes, node)),
        selection=NodePath(group, len(nodes)),
        label=f"Add {display_name(node)}",
    )


def delete_node(project: Project, path: NodePath) -> Edit:
    """Delete a node, an Optical Axis with everything attached to it. Nothing is selected
    afterwards, so pressing Delete twice doesn't delete a second node by accident."""
    if path.is_attached:
        axis = _axis_at(project, path)
        name = display_name(axis.entries[path.attached_index].element)
        remaining = _without_entry(axis, path.attached_index).entries
        changed = _with_axis_entries(project, path, remaining)
    else:
        nodes = list(_listed_nodes(project, path))
        name = display_name(nodes.pop(path.index))
        changed = _with_listed_nodes(project, path.group, nodes)
    return Edit(project=changed, selection=None, label=f"Delete {name}")


def duplicate_node(project: Project, path: NodePath) -> Edit:
    """Insert a copy right after the node and select it.

    The copy gets the lowest free number in its name. It is shifted a little along x, so that it
    doesn't hide behind the original, and keeps its y, so that it stays on the centre line. An
    attached element's copy has the same Gap instead.
    """
    scene = project.scene
    taken = names_in(scene)
    label = f"Duplicate {display_name(node_at(project, path))}"
    if path.is_attached:
        entries = list(_axis_at(project, path).entries)
        entry = entries[path.attached_index]
        element = replace(entry.element, name=_duplicate_name(entry.element, taken))
        copy_index = path.attached_index + 1
        entries.insert(copy_index, replace(entry, element=element))
        return Edit(
            project=_with_axis_entries(project, path, entries),
            selection=replace(path, attached_index=copy_index),
            label=label,
        )

    nodes = list(_listed_nodes(project, path))
    node = nodes[path.index]
    step = tidy_step(scene.design_wavelength)  # [m]
    offset = max(step, round_to_step(DUPLICATE_OFFSET_PER_HEIGHT * scene.height, step))  # [m]
    changes = {
        "name": _duplicate_name(node, taken),
        "pose": Pose(node.pose.x + offset, node.pose.y, node.pose.angle),
    }
    if isinstance(node, OpticalAxis):
        entries = []
        for entry in node.entries:
            name = _duplicate_name(entry.element, taken)
            taken.add(name)
            entries.append(replace(entry, element=replace(entry.element, name=name)))
        changes["entries"] = tuple(entries)
    nodes.insert(path.index + 1, replace(node, **changes))
    return Edit(
        project=_with_listed_nodes(project, path.group, nodes),
        selection=replace(path, index=path.index + 1),
        label=label,
    )


def _move_node(project: Project, path: NodePath, shift: int, direction: str) -> Edit:
    """Swap a node with a neighbour in its group, or along its Optical Axis."""
    label = f"Move {display_name(node_at(project, path))} {direction}"
    if path.is_attached:
        entries = list(_axis_at(project, path).entries)
        old, new = path.attached_index, path.attached_index + shift
        if not 0 <= new < len(entries):
            return Edit(project=project, selection=path, label=label)
        old_element, new_element = entries[old].element, entries[new].element
        entries[old] = replace(entries[old], element=new_element)
        entries[new] = replace(entries[new], element=old_element)
        changed = _with_axis_entries(project, path, entries)
        return Edit(project=changed, selection=replace(path, attached_index=new), label=label)

    nodes = list(_listed_nodes(project, path))
    old, new = path.index, path.index + shift
    if not 0 <= new < len(nodes):
        return Edit(project=project, selection=path, label=label)
    nodes[old], nodes[new] = nodes[new], nodes[old]
    changed = _with_listed_nodes(project, path.group, nodes)
    return Edit(project=changed, selection=replace(path, index=new), label=label)


def move_node_up(project: Project, path: NodePath) -> Edit:
    """Move a node one place up in its group. The first one stays, and the Project is unchanged."""
    return _move_node(project, path, -1, "up")


def move_node_down(project: Project, path: NodePath) -> Edit:
    """Move a node one place down in its group, where an Optical Element wins more overlaps.
    The last one stays, and the Project is unchanged."""
    return _move_node(project, path, +1, "down")


def move_node(project: Project, path: NodePath, places: int) -> Edit:
    """Move a node by some places in its group, or along its Optical Axis, as one Edit. The result
    is that of moving it up (negative) or down as many times."""
    shift, direction = (-1, "up") if places < 0 else (1, "down")
    edit = _move_node(project, path, shift, direction)
    for _ in range(abs(places) - 1):
        edit = _move_node(edit.project, edit.selection, shift, direction)
    return edit


# ============================================
# ON AN OPTICAL AXIS
# Distances along an axis are measured from its origin, in its direction.
# ============================================


@dataclass(frozen=True, kw_only=True)
class AxisPlace:
    """An element on an Optical Axis, as an Edit would leave it: attached, moved or changed."""

    axis_path: NodePath  # of the axis, in the Project before the Edit
    axis: OpticalAxis  # with the element on it
    index: int  # [-] of the element along the axis

    @property
    def element(self) -> AttachableElement:
        """The element with the Pose that it has there."""
        return self.axis.placed_elements()[self.index]


def exact_sum(*lengths: float) -> float:
    """A sum of lengths [m], rounded once: 5.1e-06 and not 5.1000000000000005e-06."""
    return float(sum(Decimal(repr(float(length))) for length in lengths))


def _thickness(element: AttachableElement) -> float:
    """How much of an Optical Axis an element takes up [m]."""
    front, rear = element.axial_extent()  # [m]
    return rear - front


def _without_entry(axis: OpticalAxis, index: int) -> OpticalAxis:
    """The axis without one of its elements. The ones behind stay where they are."""
    entries = list(axis.entries)
    removed = entries.pop(index)
    if index < len(entries):
        gap = exact_sum(removed.gap, _thickness(removed.element), entries[index].gap)  # [m]
        entries[index] = replace(entries[index], gap=gap)
    return replace(axis, entries=tuple(entries))


def _with_entry(
    axis: OpticalAxis, index: int, element: AttachableElement, gap: float
) -> OpticalAxis:
    """The axis with another element on it, at a Gap [m] behind the one before it. If that is too
    close to the next one, it goes as far forward as it can. If there is too little room even so,
    the ones behind move back just enough."""
    entries = list(axis.entries)
    gap = gap if gap > 0.0 else 0.0
    if index < len(entries):
        following = entries[index]
        room = max(exact_sum(following.gap, -_thickness(element)), 0.0)  # [m]
        gap = min(gap, room)
        entries[index] = replace(following, gap=exact_sum(room, -gap))
    entries.insert(index, AxisEntry(gap=gap, element=element))
    return replace(axis, entries=tuple(entries))


def with_element(axis: OpticalAxis, index: int, element: AttachableElement) -> OpticalAxis:
    """The axis with another element in the place of one. All Gaps stay, so the front vertex stays
    where it is, and the ones behind move by the difference of the thicknesses."""
    entries = list(axis.entries)
    entries[index] = replace(entries[index], element=replace(element, pose=None))
    return replace(axis, entries=tuple(entries))


def moved_along(
    axis: OpticalAxis, index: int, gap: float, with_those_behind: bool = False
) -> OpticalAxis:
    """The axis with one of its elements moved so that the Gap in front of it is this one [m], or
    the nearest one possible: it stops where it touches a neighbour.

    The others stay, or the ones behind move along and keep their Gaps."""
    entries = list(axis.entries)
    present = entries[index].gap  # [m]
    gap = gap if gap > 0.0 else 0.0
    if index + 1 < len(entries) and not with_those_behind:
        following = entries[index + 1]
        room = exact_sum(present, following.gap)  # [m] both Gaps together
        gap = min(gap, room)
        if gap != present:
            entries[index + 1] = replace(following, gap=exact_sum(room, -gap))
    entries[index] = replace(entries[index], gap=gap)
    return replace(axis, entries=tuple(entries))


def place_on_axis(
    axis_path: NodePath,
    axis: OpticalAxis,
    element: AttachableElement,
    along: float,
    step: float | None = None,
) -> AxisPlace:
    """Attach an element to an Optical Axis.

    It takes the direction of the axis, forwards or backwards, whichever is nearer to its own.
    Backwards, it is Reversed. It goes behind all those whose middle is in front of its own, and
    between them and the next one as near to where it should be as it can (``_with_entry``).

    Args:
        axis_path: where the axis is in the Project.
        axis: without the element.
        element: with a Pose, whose angle counts.
        along: how far [m] along the axis its local origin should be.
        step: round the Gap in front of it to a multiple of this [m]. None: don't.
    """
    if math.cos(element.pose.angle - axis.pose.angle) < -1e-9:  # at 90° forwards
        element = reversed_element(element)
    element = replace(element, pose=None)
    front, rear = (along + end for end in element.axial_extent())  # [m]
    index, rear_before = 0, 0.0  # [-], [m]
    for number, (other_front, other_rear) in enumerate(axis.vertices(), start=1):
        if (other_front + other_rear) / 2 <= (front + rear) / 2:
            index, rear_before = number, other_rear
    gap = front - rear_before  # [m]
    if step is not None:
        gap = round_to_step(gap, step)
    return AxisPlace(axis_path=axis_path, axis=_with_entry(axis, index, element, gap), index=index)


def axes_without(
    project: Project, path: NodePath | None = None
) -> tuple[tuple[NodePath, OpticalAxis], ...]:
    """Every Optical Axis with its path, as it is without the node at a path, if any."""
    axes = []
    for index, node in enumerate(project.scene.optical_elements):
        if isinstance(node, OpticalAxis):
            if path is not None and path.is_attached and path.index == index:
                node = _without_entry(node, path.attached_index)
            axes.append((NodePath(NodeGroup.OPTICAL_ELEMENTS, index), node))
    return tuple(axes)


def free_node(project: Project, path: NodePath) -> ListedNode:
    """The node at a path as it is off its Optical Axis, if it is on one: with a Pose of its own, in
    the same place. It has its own setting of ``enabled``, also if the axis is Switched off."""
    if not path.is_attached:
        return _node_with_a_pose(project, path)
    placed = _axis_at(project, path).placed_elements()[path.attached_index]
    return replace(placed, enabled=node_at(project, path).enabled)


def put_on_axis(project: Project, path: NodePath | None, place: AxisPlace, label: str) -> Edit:
    """Make an AxisPlace part of the Project.

    Args:
        project: the Project to edit.
        path: where the element is now: on this axis, on another one, or on none. None: it is new.
        place: made from an axis without the element (``axes_without``), or with it, if it stays.
        label: for the Undo menu.
    """
    nodes = list(project.scene.optical_elements)
    axis_index = place.axis_path.index
    nodes[axis_index] = place.axis
    if path is not None and path.index != axis_index:
        if path.is_attached:  # it comes from another axis
            nodes[path.index] = _without_entry(nodes[path.index], path.attached_index)
        else:
            del nodes[path.index]
            axis_index -= path.index < axis_index
    return Edit(
        project=_with_listed_nodes(project, NodeGroup.OPTICAL_ELEMENTS, nodes),
        selection=NodePath(NodeGroup.OPTICAL_ELEMENTS, axis_index, place.index),
        label=label,
    )


def attach_node(project: Project, path: NodePath, axis_path: NodePath) -> Edit:
    """Attach an Optical Element to an Optical Axis, at the point of the axis nearest to it. See
    ``place_on_axis``. It leaves its place in the tree, so it may win or lose other overlaps."""
    element, axis = free_node(project, path), node_at(project, axis_path)
    if not isinstance(element, ATTACHABLE_ELEMENT_TYPES) or not isinstance(axis, OpticalAxis):
        raise ValueError(f"{path} can't be attached to {axis_path}")
    along, _ = axis.pose.to_local(element.pose.x, element.pose.y)  # [m]
    place = place_on_axis(axis_path, dict(axes_without(project, path))[axis_path], element, along)
    label = f"Attach {display_name(element)} to {display_name(axis)}"
    return put_on_axis(project, path, place, label)


def detach_node(project: Project, path: NodePath, pose: Pose | None = None) -> Edit:
    """Take an element off its Optical Axis. The others stay.

    It comes right after the axis in the tree, and has its own setting of ``enabled`` again. So on a
    Switched off axis, it may be on afterwards.

    Args:
        project: the Project to edit.
        path: the element.
        pose: where it goes. None: it stays where it is.
    """
    if not path.is_attached:
        raise ValueError(f"{path} isn't on an Optical Axis")
    element = free_node(project, path)
    nodes = list(project.scene.optical_elements)
    nodes[path.index] = _without_entry(nodes[path.index], path.attached_index)
    nodes.insert(path.index + 1, element if pose is None else replace(element, pose=pose))
    return Edit(
        project=_with_listed_nodes(project, path.group, nodes),
        selection=NodePath(path.group, path.index + 1),
        label=f"Detach {display_name(element)}",
    )


def remove_axis(project: Project, path: NodePath) -> Edit:
    """Remove an Optical Axis and keep its elements, where they are and in the same order in the
    tree. As in ``detach_node``, each has its own setting of ``enabled`` again."""
    axis = node_at(project, path)
    if not isinstance(axis, OpticalAxis):
        raise ValueError(f"{path} is no Optical Axis")
    nodes = list(project.scene.optical_elements)
    nodes[path.index : path.index + 1] = [
        free_node(project, replace(path, attached_index=index))
        for index in range(len(axis.entries))
    ]
    return Edit(
        project=_with_listed_nodes(project, path.group, nodes),
        selection=None,
        label=f"Remove {display_name(axis)}, keep elements",
    )


# ============================================
# THE SIZE OF THE SCENE
# ============================================


@dataclass(frozen=True)
class MovedEdges:
    """The Edge of the Scene that is moved to change its size, or two that meet in a corner. The
    others stay where they are on the screen."""

    x: int = 0  # [-] -1: the left Edge, 1: the right one, 0: neither
    y: int = 0  # [-] -1: the bottom Edge, 1: the top one, 0: neither


RIGHT_AND_TOP = MovedEdges(1, 1)  # what a typed width and height move


def shifted_pose(pose: Pose, shift_x: float, shift_y: float) -> Pose:
    """A Pose moved by lengths [m]. There and back gives the same bits."""
    return replace(pose, x=exact_sum(pose.x, shift_x), y=exact_sum(pose.y, shift_y))


def _beside_the_cells(cells: float) -> float:
    """How far a number of cells is from a whole one [-], in hundredths, so that float noise doesn't
    decide."""
    return round(abs(cells - round(cells)), 2)


def dragged_size(
    scene: Scene,
    edges: MovedEdges,
    way_x: float,
    way_y: float,
    scale_positions: bool = False,
    exact: bool = False,
) -> tuple[float, float, bool]:
    """The width and height [m] that a Scene gets when Edges of it are dragged, and whether a limit
    has stopped them: like a typed size, it is at least one cell.

    Args:
        scene: as it was when the drag began.
        edges: those that are dragged.
        way_x, way_y: how far [m], positive to the right and upwards.
        scale_positions: as in ``resize_scene``. It decides what is rounded (module docstring).
        exact: don't round.
    """
    step, cell_size = tidy_step(scene.design_wavelength), scene.cell_size  # [m]

    def dragged(length: float, edge: int, way: float) -> tuple[float, bool]:
        if edge == 0:
            return length, False
        growth = edge * way  # [m]
        if exact:
            size, limited = exact_sum(length, growth), length + growth < cell_size
        elif edge < 0 and not scale_positions:
            fewest = math.ceil((cell_size - length) / step)  # [tidy steps] that leave one cell
            steps = round(growth / step)  # [-]
            limited, steps = steps < fewest, max(steps, fewest)
            steps = min(
                range(max(steps - WHOLE_CELLS_REACH, fewest), steps + WHOLE_CELLS_REACH + 1),
                key=lambda count: (_beside_the_cells(count * step / cell_size), abs(count - steps)),
            )
            size = exact_sum(length, round_to_step(steps * step, step))
        else:
            steps, fewest = round((length + growth) / step), math.ceil(cell_size / step)  # [-]
            size, limited = round_to_step(max(steps, fewest) * step, step), steps < fewest
        size = max(size, cell_size)
        return length if abs(size - length) < _FLOAT_NOISE else size, limited

    width, narrowest = dragged(scene.width, edges.x, way_x)
    height, lowest = dragged(scene.height, edges.y, way_y)
    return width, height, narrowest or lowest


def resize_scene(
    project: Project,
    width: float,
    height: float,
    edges: MovedEdges = RIGHT_AND_TOP,
    scale_positions: bool = False,
    selection: NodePath | None = SCENE_PATH,
) -> Edit:
    """Give the Scene another size. What is outside afterwards stays in the Project.

    Args:
        project: the Project to edit.
        width, height: the new size [m]. Raises ProjectError if it is less than one cell.
        edges: which Edges move on the screen. With the left or bottom one, all nodes keep their
            place on the screen and get other coordinates.
        scale_positions: every node keeps its fraction of the width and height instead
            (``with_scaled_positions``). Then ``edges`` makes no difference to the Project.
        selection: the node to select afterwards.
    """
    before = project.scene
    scene = replace(before, width=width, height=height)
    # without the float noise that a size may have, or it would get into every coordinate
    shift = (
        round(exact_sum(scene.width, -before.width), _NOISE_DECIMALS) if edges.x < 0 else 0.0,
        round(exact_sum(scene.height, -before.height), _NOISE_DECIMALS) if edges.y < 0 else 0.0,
    )  # [m]
    if scale_positions:
        scene = with_scaled_positions(scene, before.width, before.height)
    elif shift != (0.0, 0.0):
        scene = _with_poses(scene, lambda pose: shifted_pose(pose, *shift))
    return Edit(
        project=replace(project, scene=scene),
        selection=selection,
        label="Resize Scene",
        coordinate_shift=shift,
    )
