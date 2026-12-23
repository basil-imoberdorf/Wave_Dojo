"""The open document: the current Project, its undo history, the selection and the saved state
(SPEC §6, ADR 0006).

**History.** A list of states and a position in it. Each state holds a whole Project, the label of
the Edit that led to it, and the node last selected in it. Undo and redo only move the position,
so there is no code that reverses an Edit. A new Edit drops the states after the position.

**Display settings** are part of the Project but not of the history. The document keeps the
current ones apart and puts them into whichever state it shows, so undo leaves them alone, and
changing them neither adds an Edit nor asks "Save changes?".

**Coordinates.** A Scene always begins at (0, 0). When its left or bottom Edge is dragged, what
stays in its place on the screen gets other coordinates. ``coordinate_shift`` adds this up from the
opening on, and it belongs to the state, so undo takes it back too. The views need it to keep the
picture where it is, together with waves from before.

**Saved state.** ``has_unsaved_changes`` compares the Scene and the Simulation settings with the
saved ones by value, so undoing back to them, or changing a value and typing the old one again,
clears it.

**Listeners** are called after every change with a ``Change`` that says what is different. They
read the new state from the document. The document belongs to one thread, the GUI's.
"""

from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import Flag, auto

from wave_dojo.app.edits import Edit, NodePath, exact_sum, node_at
from wave_dojo.model import DisplaySettings, Project


class Change(Flag):
    """What a change of the document touched. Usually several at once."""

    OPENED = auto()  # another Project was opened: everything may be different
    SCENE = auto()
    SIMULATION = auto()
    DISPLAY = auto()
    SELECTION = auto()
    HISTORY = auto()  # what Undo and Redo offer, or their labels
    SAVED_STATE = auto()  # has_unsaved_changes switched


_NOTHING = Change(0)

type Listener = Callable[[Change], None]


@dataclass(frozen=True, kw_only=True)
class _State:
    """One entry of the history."""

    project: Project  # its Display settings are ignored
    selection: NodePath | None = None  # the node last selected while this state was shown
    label: str = ""  # of the Edit that led here
    merge_key: Hashable | None = None  # an Edit with the same key replaces this state
    coordinate_shift: tuple[float, float] = (0.0, 0.0)  # [m] along x and y, since the opening


def _same_content(project: Project, other: Project | None) -> bool:
    """Whether two Projects are equal apart from their Display settings."""
    return (
        other is not None
        and project.scene == other.scene
        and project.simulation == other.simulation
    )


class Document:
    """The open Project and everything needed to edit it. See the module docstring.

    Args:
        project: the Project to open.
        saved: whether it is as the user saved it, or a new one with nothing to lose. False for
            a recovery copy, which asks "Save changes?" until it is saved.
    """

    def __init__(self, project: Project, saved: bool = True) -> None:
        self._listeners: list[Listener] = []
        self._set_opened(project, saved)

    def _set_opened(self, project: Project, saved: bool) -> None:
        self._project = project
        self._states = [_State(project=project)]
        self._position = 0  # [-] index of the state shown
        self._saved_project = project if saved else None

    # ============================================
    # Reading
    # ============================================

    @property
    def project(self) -> Project:
        """The current Project, with the current Display settings."""
        return self._project

    @property
    def selection(self) -> NodePath | None:
        """The selected node, or None. Always a node of the current Project."""
        return self._states[self._position].selection

    @property
    def coordinate_shift(self) -> tuple[float, float]:
        """How much larger [m] the x and y of a place on the screen are than when the Project was
        opened, because its left or bottom Edge was dragged."""
        return self._states[self._position].coordinate_shift

    @property
    def undo_label(self) -> str | None:
        """What Undo would take back ("Delete Lens 1"), or None if there is nothing to undo."""
        return self._states[self._position].label if self._position > 0 else None

    @property
    def redo_label(self) -> str | None:
        """What Redo would do again, or None if there is nothing to redo."""
        following = self._position + 1
        return self._states[following].label if following < len(self._states) else None

    @property
    def has_unsaved_changes(self) -> bool:
        """Whether the Scene or the Simulation settings differ from the saved ones."""
        return not _same_content(self._project, self._saved_project)

    # ============================================
    # Listeners
    # ============================================

    def add_listener(self, listener: Listener) -> None:
        """Call ``listener(change)`` after every change."""
        self._listeners.append(listener)

    def remove_listener(self, listener: Listener) -> None:
        """Stop calling a listener."""
        self._listeners.remove(listener)

    @contextmanager
    def _reporting(self, change: Change = _NOTHING) -> Iterator[None]:
        """Compare the document before and after the block and tell the listeners what changed,
        in addition to ``change``. They hear nothing if nothing did, or if the block raised."""
        project = self._project
        others_before = self._summary()
        yield
        if self._project.scene != project.scene:
            change |= Change.SCENE
        if self._project.simulation != project.simulation:
            change |= Change.SIMULATION
        if self._project.display != project.display:
            change |= Change.DISPLAY
        others_after = self._summary()
        for flag, before in others_before.items():
            if others_after[flag] != before:
                change |= flag
        if change:
            for listener in tuple(self._listeners):
                listener(change)

    def _summary(self) -> dict[Change, object]:
        return {
            Change.SELECTION: self.selection,
            Change.HISTORY: (self.undo_label, self.redo_label),
            Change.SAVED_STATE: self.has_unsaved_changes,
        }

    # ============================================
    # Changing
    # ============================================

    def open(self, project: Project, saved: bool = True) -> None:
        """Show another Project, with an empty history and nothing selected. The arguments are
        those of the class. Ask "Save changes?" before calling this."""
        with self._reporting(Change.OPENED):
            self._set_opened(project, saved)

    def apply(self, edit: Edit, merge_key: Hashable | None = None) -> None:
        """Make an Edit's Project the current one and select its node.

        An Edit that changes neither the Scene nor the Simulation settings doesn't enter the
        history: only its Display settings and its selection are taken over.

        Args:
            edit: from an edit operation on the current Project.
            merge_key: consecutive Edits with the same key count as one, for example the
                arrow-key moves of one node. Undo, saving or selecting another node in between
                starts a new one. None: never merge.
        """
        if edit.selection is not None:
            node_at(edit.project, edit.selection)  # raises LookupError for a wrong path
        with self._reporting():
            state = self._states[self._position]
            if _same_content(edit.project, state.project):
                self._select(edit.selection)
            else:
                shift = tuple(
                    exact_sum(before, more)
                    for before, more in zip(
                        state.coordinate_shift, edit.coordinate_shift, strict=True
                    )
                )  # [m]
                del self._states[self._position + 1 :]
                if merge_key is not None and merge_key == state.merge_key:
                    del self._states[self._position]
                self._append(edit, merge_key, shift)
            self._show(edit.project.display)

    def _append(
        self, edit: Edit, merge_key: Hashable | None, coordinate_shift: tuple[float, float]
    ) -> None:
        """Add an Edit's state at the end of the history. Merged Edits that together lead back to
        where they started leave no entry, as there would be nothing to undo."""
        if merge_key is not None and _same_content(edit.project, self._states[-1].project):
            self._position = len(self._states) - 1
            self._select(edit.selection)
            return
        self._states.append(
            _State(
                project=edit.project,
                selection=edit.selection,
                label=edit.label,
                merge_key=merge_key,
                coordinate_shift=coordinate_shift,
            )
        )
        self._position = len(self._states) - 1

    def _show(self, display: DisplaySettings) -> None:
        """Make the state at the current position the current Project, with these Display
        settings."""
        self._project = replace(self._states[self._position].project, display=display)

    def set_display(self, display: DisplaySettings) -> None:
        """Change the Display settings, outside the history."""
        with self._reporting():
            self._show(display)

    def select(self, path: NodePath | None) -> None:
        """Select a node, or nothing. Raises LookupError if the Project has no such node."""
        if path is not None:
            node_at(self._project, path)
        with self._reporting():
            if path != self.selection:
                self._select(path)
                self._end_merging()

    def _select(self, path: NodePath | None) -> None:
        state = self._states[self._position]
        self._states[self._position] = replace(state, selection=path)

    def _end_merging(self) -> None:
        """Let the next Edit start a new entry, whatever its merge key."""
        state = self._states[self._position]
        self._states[self._position] = replace(state, merge_key=None)

    def undo(self) -> None:
        """Go back to the state before the last Edit, with what was selected then. Does nothing
        if there is none."""
        self._go_to(self._position - 1)

    def redo(self) -> None:
        """Go forward to the state after the Edit that was undone last. Does nothing if there is
        none."""
        self._go_to(self._position + 1)

    def _go_to(self, position: int) -> None:
        if not 0 <= position < len(self._states):
            return
        with self._reporting():
            self._position = position
            self._end_merging()
            self._show(self._project.display)

    def mark_saved(self) -> None:
        """Remember the current Project as the saved one. Call it after writing the file."""
        with self._reporting():
            self._saved_project = self._project
            self._end_merging()  # the saved state must stay reachable by undo
