"""NodeDragging: the drag of a node that is under way, if any, for both views (SPEC §6): of the
selected node, or of a new one that comes from the Builder.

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
"""

from PySide6.QtCore import QObject, Qt, QTimer, Signal

from wave_dojo.app import (
    BuilderItem,
    Grip,
    NewNodeDrag,
    NodeDrag,
    NodePath,
    Placement,
    ShapeHandle,
    grip_at,
)
from wave_dojo.app.edits import ListedNode
from wave_dojo.gui.overlays import MovingOutline, SceneOverlays, Viewport
from wave_dojo.model import Project

REPAINT_INTERVAL_MS = 16  # [ms] as often as a Frame
MISSED_FRAMES = 3  # [-] the outline waits this many Frames long for the next one


class NodeDragging(QObject):
    """See the module docstring.

    Args:
        project: the Project shown.
        overlays: which node is selected, and whether anything of it can be seen.
    """

    began = Signal()
    moved = Signal(str)  # the new position, angle or size for the status bar; "" at the end
    dropped = Signal(object)  # the Edit that makes the node what its outline shows
    added = Signal(object)  # instead of ``dropped`` for a new node: the Edit that adds it
    ended = Signal()  # dropped or cancelled
    refused = Signal(object)  # the NodePath of a node on an Optical Axis that was to be dragged

    def __init__(self, project: Project, overlays: SceneOverlays) -> None:
        super().__init__()
        self._project = project
        self._overlays = overlays
        self._drag: NodeDrag | NewNodeDrag | None = None
        self._cursor: tuple[float, float, float] | None = None  # x, y [m], zoom [m per pixel]
        self._placement: Placement | None = None  # at the last mouse move
        self._shown: Placement | None = None  # what the outline shows
        self.outline = MovingOutline()
        self._timer = QTimer(self)  # runs while the outline mustn't move again yet
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._show_placement)

    @property
    def active(self) -> bool:
        """Whether a node is being dragged."""
        return self._drag is not None

    @property
    def dragged(self) -> tuple[NodePath, ListedNode] | None:
        """The node as a drop would leave it now, with its place in the Project, which a new one
        doesn't have yet. None: nothing is dragged, or a new node isn't over a view."""
        if self._drag is None or self._placement is None:
            return None
        return self._drag.path, self._placement.node

    def show_project(self, project: Project) -> None:
        """Take over a changed Project."""
        if project.scene is not self._project.scene:
            self.cancel()  # its node may be another one now
        self._project = project

    def grip_at(self, x: float, y: float, viewport: Viewport) -> Grip | ShapeHandle | None:
        """What a drag from a point [m] in a view would do. None: pan."""
        if not self._overlays.visible:
            return None  # what can't be seen can't be meant
        path, view = self._overlays.selection, viewport.rectangle(0.0)
        return grip_at(self._project, path, x, y, view, viewport.pixel_size)

    def begin(self, grip: Grip | ShapeHandle, x: float, y: float) -> None:
        """Drag the selected node from a point [m] on."""
        path: NodePath | None = self._overlays.selection
        if path is None or path.index is None:
            return  # deselected since the button was pressed
        if path.is_attached:
            self.refused.emit(path)
            return
        self._drag = NodeDrag(self._project, path, grip, x, y)
        self._overlays.show_dragging(True)
        self.began.emit()

    def begin_new(self, item: BuilderItem) -> None:
        """Drag a new node, which isn't over a view yet."""
        self.cancel()
        self._drag = NewNodeDrag(self._project, item)
        self.began.emit()

    def move_to(self, x: float, y: float, pixel_size: float, straight: bool, exact: bool) -> None:
        """The cursor is at a point [m]. The other arguments are those of ``NodeDrag``."""
        if self._drag is not None:
            self._cursor = (x, y, pixel_size)
            self._placement = self._drag.placed_at(x, y, pixel_size, straight, exact)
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
            self.moved.emit("")

    def follow_frame(self) -> None:
        """A Frame is about to be painted: take the outline along, and wait for the next one."""
        if self._drag is not None:
            self._show_placement()
            self._timer.start(MISSED_FRAMES * REPAINT_INTERVAL_MS)

    def _show_placement(self) -> None:
        """Bring the outline to where the node is now."""
        if self._placement is not None and self._placement != self._shown:
            self._shown = self._placement
            self.outline.show(self._drag.path, self._placement, self._project.scene)
            self.moved.emit(self._placement.text)
            self._timer.start(REPAINT_INTERVAL_MS)

    def drop(self) -> None:
        """The button was released: the node becomes what its outline shows."""
        drag, placement = self._drag, self._placement
        if drag is not None:
            self._clear()
            if placement is not None:
                signal = self.added if isinstance(drag, NewNodeDrag) else self.dropped
                signal.emit(drag.edit(placement))
            self.ended.emit()

    def cancel(self) -> None:
        """Stop, and leave the node where it was."""
        if self._drag is not None:
            self._clear()
            self.ended.emit()

    def _clear(self) -> None:
        self._timer.stop()
        self._drag = self._cursor = self._placement = self._shown = None
        self.outline.clear()
        self._overlays.show_dragging(False)
        self.moved.emit("")
