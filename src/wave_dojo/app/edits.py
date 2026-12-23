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
- a duplicate comes right after its original with the same Gap, and pushes the ones behind back.

**Switched off and Reverse.** ``switch_node`` changes only the node's own ``enabled``, also on a
Switched off axis. ``reversed_element`` turns an element front to back: whatever belongs to one of
its two surfaces has to change sides there.

**Sources and the grid.** The shortest wavelength in use sets the cell size (SPEC §3.3). So an
operation that adds, deletes or changes a Source may change the cell size too, as part of the same
Edit, and keeps the cells per wavelength.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal
from enum import StrEnum

from wave_dojo.app.conversions import round_to_step, tidy_step, with_resolution_of
from wave_dojo.model import (
    AxisEntry,
    BasicShape,
    CurvedMirror,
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
}
_NUMBERED_NAME = re.compile(r"(?P<base>.*\S)\s+\d+", re.DOTALL)


def type_name(node: Node) -> str:
    """What kind of node this is, as shown to the user. A Basic Shape is called after its
    geometry ("Rectangle"), a Source after its shape ("Gaussian Beam")."""
    if isinstance(node, BasicShape):
        return type(node.geometry).__name__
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

    def moved(nodes: Iterable[ListedNode]) -> tuple[ListedNode, ...]:
        return tuple(
            replace(
                node,
                pose=replace(
                    node.pose,
                    x=scaled(node.pose.x, old_width, scene.width),
                    y=scaled(node.pose.y, old_height, scene.height),
                ),
            )
            for node in nodes
        )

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
            return element  # a rectangle, circle or ellipse, centred on its origin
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
        raise ValueError(f"{path}: only a node with a Pose of its own can be moved")
    return node_at(project, path)


def place_node(project: Project, path: NodePath, pose: Pose) -> Edit:
    """Give a node another Pose. An Optical Axis takes everything on it along."""
    node = _node_with_a_pose(project, path)
    return replace_node(project, path, replace(node, pose=pose), label=f"Move {display_name(node)}")


def shift_node(project: Project, path: NodePath, steps_x: int, steps_y: int) -> Edit:
    """Move a node by a number of tidy steps along x and y, from wherever it is (arrow keys)."""
    pose = _node_with_a_pose(project, path).pose
    step = Decimal(repr(tidy_step(project.scene.design_wavelength)))  # [m]
    # in decimal numbers, so that three steps from 0 are 3e-07 and not 3.0000000000000004e-07
    x, y = (
        float(Decimal(repr(value)) + count * step)
        for value, count in ((pose.x, steps_x), (pose.y, steps_y))
    )  # [m]
    return place_node(project, path, replace(pose, x=x, y=y))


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
        entries = list(_axis_at(project, path).entries)
        deleted = entries.pop(path.attached_index)
        if path.attached_index < len(entries):  # keep the ones behind in place
            front, rear = deleted.element.axial_extent()  # [m]
            following = entries[path.attached_index]
            entries[path.attached_index] = replace(
                following, gap=deleted.gap + (rear - front) + following.gap
            )
        changed = _with_axis_entries(project, path, entries)
        name = display_name(deleted.element)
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
