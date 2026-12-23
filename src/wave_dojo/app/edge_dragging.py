"""Resizing the Scene by dragging its Edges, without Qt (SPEC §6, *Resizing with the mouse*): which
Edges a press of the mouse takes hold of, and what becomes of the Scene with the cursor where it is.

**Taking hold.** ``edges_at`` finds the Edge within ``EDGE_REACH`` of a point, or both that meet in
a corner within ``CORNER_REACH`` of it. Whatever belongs to the selected node comes first
(``gui/node_dragging.py`` asks ``grip_at`` before), so a node or an Optical Axis at an Edge can
still be taken. Of a node that isn't selected, only a click is of any use, and a click on an Edge
still selects it.

**What follows.** An ``EdgeDrag`` is to an Edge what a ``NodeDrag`` is to a node. The rule for the
size and for the nodes is that of ``edits.dragged_size`` and ``edits.resize_scene``. ``placed_at``
only calculates two numbers, as it is called at every mouse move. The new Project is made from them
when something is shown or dropped.

During the drag, everything is drawn in the coordinates of the Scene as it was
(``EdgeDrag.outlines``): the views don't move before the release.

Positions are in m, and sizes on the screen in logical pixels.
"""

from dataclasses import dataclass, replace

from wave_dojo.app.edits import Edit, MovedEdges, NodePath, dragged_size, resize_scene
from wave_dojo.app.number_text import MICROMETRE, field_text
from wave_dojo.app.overlays import Outline, edge_outlines, scene_outlines
from wave_dojo.model import Project, Scene

EDGE_REACH = 5.0  # [px] an Edge is taken from this far away, on both sides
CORNER_REACH = 12.0  # [px] along an Edge from its end: here the other Edge is taken, too


def _side(position: float, length: float, reach: float) -> int:
    """Which end of the way from 0 to ``length`` is within reach of a position, all in m: -1 for the
    beginning, 1 for the end, 0 for neither. If both are, the nearer one."""
    to_begin, to_end = abs(position), abs(length - position)  # [m]
    if min(to_begin, to_end) > reach:
        return 0
    return 1 if to_end <= to_begin else -1


def edges_at(scene: Scene, x: float, y: float, pixel_size: float) -> MovedEdges | None:
    """The Edges that a drag from a point [m] moves, or None if it isn't at one.

    Args:
        scene: with the Edges.
        x, y: the point [m].
        pixel_size: the zoom [m per logical pixel].
    """
    width, height = scene.width, scene.height  # [m]
    reach = EDGE_REACH * pixel_size  # [m]
    if not (-reach <= x <= width + reach and -reach <= y <= height + reach):
        return None
    if _side(x, width, reach) == _side(y, height, reach) == 0:
        return None
    # the corners of a Scene that is small on the screen leave the middle of its Edges free
    corner_x, corner_y = (
        max(reach, min(CORNER_REACH * pixel_size, length / 4)) for length in (width, height)
    )  # [m]
    return MovedEdges(_side(x, width, corner_x), _side(y, height, corner_y))


@dataclass(frozen=True)
class NewSize:
    """What a drag has made of the size of the Scene."""

    width: float  # [m]
    height: float  # [m]
    limited: bool  # it can't be smaller

    @property
    def text(self) -> str:
        """The new values for the user, in µm."""
        width, height = (
            field_text(round(length / MICROMETRE, 3)) for length in (self.width, self.height)
        )
        return f"Scene {width} × {height} µm" + " (limit)" * self.limited


class EdgeDrag:
    """A drag of one or two Edges from its beginning to its end. See the module docstring.

    Args:
        project: with the Scene as it is now.
        edges: what ``edges_at`` gives.
        x, y: where the mouse was pressed [m].
        scale_positions: whether nodes keep their fraction of the size (``edits.resize_scene``).
        selection: the node that is selected, and stays so.
    """

    def __init__(
        self,
        project: Project,
        edges: MovedEdges,
        x: float,
        y: float,
        scale_positions: bool = False,
        selection: NodePath | None = None,
    ) -> None:
        self.project, self.edges = project, edges
        self.scale_positions, self.selection = scale_positions, selection
        self._start = (x, y)  # [m]

    def placed_at(self, x: float, y: float, exact: bool = False) -> NewSize:
        """The size of the Scene with the cursor at a point [m]. ``exact``: not rounded."""
        way_x, way_y = x - self._start[0], y - self._start[1]  # [m]
        return NewSize(
            *dragged_size(self.project.scene, self.edges, way_x, way_y, self.scale_positions, exact)
        )

    def edit(self, size: NewSize) -> Edit:
        """The Edit that gives the Scene a size of this drag."""
        return resize_scene(
            self.project, size.width, size.height, self.edges, self.scale_positions, self.selection
        )

    def outlines(self, edit: Edit, pixel_size: float) -> tuple[Outline, ...]:
        """What to draw while an Edit of this drag is only a possibility: the new Edges, and the
        nodes if they move. The zoom is in m per logical pixel."""
        scene, shift = edit.project.scene, edit.coordinate_shift  # shift: [m]
        nodes = scene_outlines(scene, pixel_size) if self.scale_positions else ()
        return tuple(
            replace(
                outline,
                lines=tuple(replace(line, points=line.points - shift) for line in outline.lines),
            )
            for outline in (*nodes, *edge_outlines(scene))
        )
