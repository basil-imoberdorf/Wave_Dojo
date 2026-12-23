"""NodeDragging: the drag that is under way, if any, for both views (SPEC §6): of the selected node,
of a new one that comes from the Builder, or of the Scene's Edges.

``ScenePlot`` and the ``Builder`` turn mouse and key events into calls of this class,
``app/node_dragging.py`` knows what becomes of the node, and ``MovingOutline`` draws it. Only the
outline moves. The Project stays as it is until ``drop``, so nothing is computed or redrawn on the
way, and a cancelled drag leaves no trace. A dragged Probe is the exception: it changes no waves, so
the views ask for the waves along it at every place (``dragged``).

**Not at every mouse move.** A mouse reports up to 1000 moves per second, and painting the outline
for each made the Frames come unevenly (up to 60 ms apart). During playback the outline moves
together with each Frame (``follow_frame``), so that Qt paints both at once. Otherwise it moves at
once, and then again after ``REPAINT_INTERVAL_MS`` at the earliest. The drop takes the last position
in any case.

**Every way a drag can end** goes through ``drop`` or ``cancel``, and both emit ``ended``, after the
Edit. ``cancel`` is called for Esc, when the view loses the keyboard (another program, a dialog) or
is hidden, when a mouse move arrives without the button (its release got lost), and when the
document changes under the drag. Doing it twice does no harm.

**A new node** has an outline only while the cursor is over a view. ``leave`` takes it away, and a
``drop`` then adds nothing.

**An Edge of the Scene** (``app/edge_dragging.py``) is dragged by the same events and with the same
rules. It is taken where nothing of the selected node is, whether or not the Scene is selected. What
a Precompute of the new size costs is asked for (``cost_of``) and said whenever the outline moves,
not at every mouse move.
"""

from collections.abc import Callable

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from wave_dojo.app import (
    SCENE_PATH,
    BuilderItem,
    EdgeDrag,
    Grip,
    MovedEdges,
    NewNodeDrag,
    NewSize,
    NodeDrag,
    NodePath,
    Placement,
    ShapeHandle,
    edges_at,
    grip_at,
)
from wave_dojo.app.edits import ListedNode
from wave_dojo.gui.overlays import MovingEdges, MovingOutline, SceneOverlays, Viewport
from wave_dojo.model import Project

REPAINT_INTERVAL_MS = 16  # [ms] as often as a Frame
MISSED_FRAMES = 3  # [-] the outline waits this many Frames long for the next one


class NodeDragging(QObject):
    """See the module docstring.

    Args:
        project: the Project shown.
        overlays: which node is selected, and whether anything of it can be seen.

    Attributes:
        scale_positions: says whether nodes keep their fraction of the size when Edges are dragged.
        cost_of: says in a few words what a Precompute of a Project costs, or "".
    """

    began = Signal()
    moved = Signal(str)  # the new position, angle or size for the status bar; "" at the end
    dropped = Signal(object)  # the Edit that makes the node or the Scene what the outline shows
    added = Signal(object)  # instead of ``dropped`` for a new node: the Edit that adds it
    ended = Signal()  # dropped or cancelled

    def __init__(self, project: Project, overlays: SceneOverlays) -> None:
        super().__init__()
        self._project = project
        self._overlays = overlays
        self.scale_positions: Callable[[], bool] = lambda: False
        self.cost_of: Callable[[Project], str] = lambda _project: ""
        self._drag: NodeDrag | NewNodeDrag | EdgeDrag | None = None
        self._cursor: tuple[float, float, Viewport] | None = None  # x, y [m], what the view shows
        self._placement: Placement | NewSize | None = None  # at the last mouse move
        self._shown: Placement | NewSize | None = None  # what the outline shows
        self.outline: MovingOutline | MovingEdges = MovingOutline()  # over everything else
        self._timer = QTimer(self)  # runs while the outline mustn't move again yet
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._show_placement)

    @property
    def active(self) -> bool:
        """Whether a node or an Edge is being dragged."""
        return self._drag is not None

    @property
    def dragged(self) -> tuple[NodePath, ListedNode] | None:
        """The node as a drop would leave it now, with its place in the Project, which a new one
        doesn't have yet. None: no node is dragged, or a new one isn't over a view."""
        if self._placement is None or isinstance(self._drag, EdgeDrag):
            return None
        return self._drag.path, self._placement.node

    def show_project(self, project: Project) -> None:
        """Take over a changed Project."""
        if project.scene is not self._project.scene:
            self.cancel()  # its node may be another one now
        self._project = project

    def grip_at(
        self, x: float, y: float, viewport: Viewport
    ) -> Grip | ShapeHandle | MovedEdges | None:
        """What a drag from a point [m] in a view would do. None: pan."""
        if not self._overlays.visible:
            return None  # what can't be seen can't be meant
        path, view = self._overlays.selection, viewport.rectangle(0.0)
        grip = grip_at(self._project, path, x, y, view, viewport.pixel_size)
        return grip or edges_at(self._project.scene, x, y, viewport.pixel_size)

    def begin(self, grip: Grip | ShapeHandle | MovedEdges, x: float, y: float) -> None:
        """Drag the selected node, or Edges of the Scene, from a point [m] on."""
        path: NodePath | None = self._overlays.selection
        if isinstance(grip, MovedEdges):
            scaled = self.scale_positions()
            self._drag, self.outline = (
                EdgeDrag(self._project, grip, x, y, scaled, path),
                MovingEdges(),
            )
            self._overlays.show_dragging(path == SCENE_PATH)  # its thick Edges are those that move
            self.began.emit()
            return
        if path is None or path.index is None:
            return  # deselected since the button was pressed
        self._drag, self.outline = NodeDrag(self._project, path, grip, x, y), MovingOutline()
        self._overlays.show_dragging(True)
        self.began.emit()

    def begin_new(self, item: BuilderItem) -> None:
        """Drag a new node, which isn't over a view yet."""
        self.cancel()
        self._drag, self.outline = NewNodeDrag(self._project, item), MovingOutline()
        self.began.emit()

    def move_to(self, x: float, y: float, viewport: Viewport, straight: bool, exact: bool) -> None:
        """The cursor is at a point [m] in a view. The other arguments are those of ``NodeDrag``."""
        if self._drag is not None:
            self._cursor = (x, y, viewport)
            view, pixel_size = viewport.rectangle(0.0), viewport.pixel_size  # [m]
            if isinstance(self._drag, EdgeDrag):
                self._placement = self._drag.placed_at(x, y, exact)
            else:
                self._placement = self._drag.placed_at(x, y, pixel_size, straight, exact, view)
            if not self._timer.isActive():
                self._show_placement()

    def change_modifiers(self, straight: bool, exact: bool) -> None:
        """Shift or Alt was pressed or released, with the cursor where it was."""
        if self._cursor is not None:
            self.move_to(*self._cursor, straight, exact)

    def leave(self) -> None:
        """The cursor has left the views: a drop would do nothing now."""
        self._cursor = self._placement = None
        if self._shown is not None:
            self._shown = None
            self.outline.clear()
            self._overlays.show_marks_elsewhere(False)
            self.moved.emit("")

    def follow_frame(self) -> None:
        """A Frame is about to be painted: take the outline along, and wait for the next one."""
        if self._drag is not None:
            self._show_placement()
            self._timer.start(MISSED_FRAMES * REPAINT_INTERVAL_MS)

    def _show_placement(self) -> None:
        """Bring the outline to where the node or the Edge is now."""
        if self._placement is not None and self._placement != self._shown:
            self._shown = self._placement
            text = self._placement.text
            if isinstance(self._drag, EdgeDrag):
                edit = self._drag.edit(self._placement)
                self.outline.show(self._drag, edit)
                text = ": ".join(filter(None, (text, self.cost_of(edit.project))))
            else:
                self.outline.show(self._drag.path, self._placement, self._project.scene)
                self._overlays.show_marks_elsewhere(self._placement.all_marks)
            self.moved.emit(text)
            self._timer.start(REPAINT_INTERVAL_MS)

    def drop(self) -> None:
        """The button was released: the node or the Scene becomes what its outline shows."""
        drag, placement = self._drag, self._placement
        if drag is not None:
            self._clear()
            if placement is not None:
                signal = self.added if isinstance(drag, NewNodeDrag) else self.dropped
                signal.emit(drag.edit(placement))
            self.ended.emit()

    def cancel(self) -> None:
        """Stop, and leave everything as it was."""
        if self._drag is not None:
            self._clear()
            self.ended.emit()

    def _clear(self) -> None:
        self._timer.stop()
        self.outline.clear()
        self._drag = self._cursor = self._placement = self._shown = None
        self._overlays.show_dragging(False)
        self._overlays.show_marks_elsewhere(False)
        self.moved.emit("")
