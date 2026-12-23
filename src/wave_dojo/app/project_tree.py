"""The entries of the Project tree, without Qt (SPEC §6): what it lists, under which names, and
which node is which placed Optical Element.

The root is the Project. ``tree_entries`` gives what is below it: Scene, Simulation and Display,
and the groups Sources, Optical Elements and Probes once they have entries.

**Names** need not be unique and may be empty. Entries that would read the same get a number:
three nameless Rectangles are "Rectangle #1" to "Rectangle #3". Messages about overlaps use the
same names, so that the user finds the element in the tree.

**Switched off.** An entry says both what is set at its node (``enabled``, which its eye shows and
switches) and whether the waves ignore it (``is_off``). They differ on an Optical Axis that is off.
"""

from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from wave_dojo.app.edits import (
    DISPLAY_PATH,
    LISTED_GROUPS,
    SCENE_PATH,
    SIMULATION_PATH,
    NodeGroup,
    NodePath,
    display_name,
    node_at,
    type_name,
)
from wave_dojo.model import OpticalAxis, Project

GROUP_TITLES = {
    NodeGroup.SOURCES: "Sources",
    NodeGroup.OPTICAL_ELEMENTS: "Optical Elements",
    NodeGroup.PROBES: "Probes",
}

GROUP_TOOLTIPS = {
    NodeGroup.OPTICAL_ELEMENTS: "Where two elements overlap, the lower one in this list counts"
}


@dataclass(frozen=True, kw_only=True)
class TreeEntry:
    """One line of the tree with those below it."""

    text: str
    path: NodePath | None  # None: the title of a group, which isn't a node
    name: str = ""  # the node's own name, which may be empty
    kind: str = ""  # what kind of node it is: "Lens"
    tooltip: str = ""
    enabled: bool | None = None  # the node's own setting. None: it is always on
    is_off: bool = False  # Switched off itself, or with its Optical Axis
    children: tuple["TreeEntry", ...] = ()

    @property
    def can_be_renamed(self) -> bool:
        return self.path is not None and self.path.group in LISTED_GROUPS


def listed_paths(project: Project) -> Iterator[NodePath]:
    """Every node in the groups, attached elements right after their Optical Axis."""
    for group in LISTED_GROUPS:
        for index, node in enumerate(getattr(project.scene, group)):
            yield NodePath(group, index)
            if isinstance(node, OpticalAxis):
                for attached_index in range(len(node.entries)):
                    yield NodePath(group, index, attached_index)


def placed_element_paths(project: Project) -> tuple[NodePath, ...]:
    """The nodes of ``Scene.placed_optical_elements()``, in the same order. The rasterizer's
    ``Overlap`` refers to them by their index."""
    return tuple(
        path
        for path in listed_paths(project)
        if path.group is NodeGroup.OPTICAL_ELEMENTS
        and not isinstance(node_at(project, path), OpticalAxis)
    )


def tree_names(project: Project) -> dict[NodePath, str]:
    """The name of every node as the tree shows it, different for each."""
    names = {path: display_name(node_at(project, path)) for path in listed_paths(project)}
    counts, seen = Counter(names.values()), Counter()
    for path, name in names.items():
        if counts[name] > 1:
            seen[name] += 1
            names[path] = f"{name} #{seen[name]}"
    fixed = {path: display_name(node_at(project, path)) for path in _FIXED_PATHS}
    return fixed | names


_FIXED_PATHS = (SCENE_PATH, SIMULATION_PATH, DISPLAY_PATH)


def tree_entries(project: Project) -> tuple[TreeEntry, ...]:
    """Everything below the root, in order."""
    names = tree_names(project)

    def entry(
        path: NodePath, children: tuple[TreeEntry, ...] = (), axis_is_off: bool = False
    ) -> TreeEntry:
        node = node_at(project, path)
        name, kind = getattr(node, "name", ""), type_name(node)
        enabled = getattr(node, "enabled", None)
        tooltip = f"{name} ({kind})" if name else kind
        if enabled is False:
            tooltip += ", switched off"
        elif axis_is_off:
            tooltip += ", off with its Optical Axis"
        return TreeEntry(
            text=names[path],
            path=path,
            name=name,
            kind=kind,
            tooltip=tooltip,
            enabled=enabled,
            is_off=enabled is False or axis_is_off,
            children=children,
        )

    def with_attached(path: NodePath) -> TreeEntry:
        node = node_at(project, path)
        if not isinstance(node, OpticalAxis):
            return entry(path)
        attached = tuple(
            entry(NodePath(path.group, path.index, index), axis_is_off=not node.enabled)
            for index in range(len(node.entries))
        )
        return entry(path, attached)

    groups = []
    for group, title in GROUP_TITLES.items():
        nodes = getattr(project.scene, group)
        if nodes:
            children = tuple(with_attached(NodePath(group, index)) for index in range(len(nodes)))
            groups.append(
                TreeEntry(
                    text=title, path=None, tooltip=GROUP_TOOLTIPS.get(group, ""), children=children
                )
            )
    return (*(entry(path) for path in _FIXED_PATHS), *groups)
