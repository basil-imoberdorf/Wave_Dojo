"""The Project tree (SPEC §6): every node of the Project, to select, rename, duplicate, delete and
move up or down.

``ProjectTree`` shows what ``tree_entries`` lists and reports what the user does. The window puts it
into the document, which comes back through ``show_project``. As long as the same nodes are there,
their lines are kept and only the texts change, so a rename never deletes the line it was typed in.
"""

from collections.abc import Callable, Iterator, Sequence

from PySide6.QtCore import QAbstractItemModel, QModelIndex, QSize, Qt, Signal
from PySide6.QtGui import QAction, QColor, QContextMenuEvent, QKeyEvent, QPalette
from PySide6.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QMenu,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from wave_dojo.app import NodePath, TreeEntry, tree_entries
from wave_dojo.gui.text_fields import GuardedLineEdit
from wave_dojo.model import Project

ENTRY_ROLE = Qt.ItemDataRole.UserRole
SELECTED = QColor(38, 79, 120)  # the selected line while the keyboard is elsewhere
MINIMUM_SIZE = QSize(120, 60)  # [px]
_EDITABLE = Qt.ItemFlag.ItemIsEditable


class _NameDelegate(QStyledItemDelegate):
    """Edits a node's name, which may be empty or differ from the text shown ("Lens #2")."""

    def __init__(self, parent: QWidget, on_renamed: Callable[[NodePath, str], None]) -> None:
        super().__init__(parent)
        self._on_renamed = on_renamed
        self._editor: GuardedLineEdit | None = None  # while a name is being typed

    def createEditor(  # noqa: N802 (Qt override)
        self, parent: QWidget, option: QStyleOptionViewItem, index: QModelIndex
    ) -> QWidget:
        self._editor = editor = GuardedLineEdit(parent)
        editor.setAutoFillBackground(True)
        editor.setPlaceholderText(index.data(ENTRY_ROLE).kind)
        return editor

    def setEditorData(self, editor: QWidget, index: QModelIndex) -> None:  # noqa: N802
        if not editor.isModified():
            editor.setText(index.data(ENTRY_ROLE).name)

    def setModelData(  # noqa: N802 (Qt override)
        self, editor: QWidget, model: QAbstractItemModel, index: QModelIndex
    ) -> None:
        self._on_renamed(index.data(ENTRY_ROLE).path, editor.text().strip())

    def destroyEditor(self, editor: QWidget, index: QModelIndex) -> None:  # noqa: N802
        self._editor = None
        super().destroyEditor(editor, index)

    def finish(self) -> None:
        """Take over a name that is still being typed."""
        if self._editor is not None:
            editor = self._editor
            self.commitData.emit(editor)
            self.closeEditor.emit(editor)


class ProjectTree(QTreeWidget):
    """See the module docstring.

    Args:
        actions: the entries of the context menu, which act on the selected node.
    """

    node_selected = Signal(object)  # a NodePath, or None for a line that isn't a node
    node_renamed = Signal(object, str)  # a NodePath and its new name

    def __init__(self, actions: Sequence[QAction] = ()) -> None:
        super().__init__()
        self._menu_actions = tuple(actions)
        self._entries: tuple[TreeEntry, ...] = ()
        palette = self.palette()  # Fusion's own hardly shows the line once the panel has the focus
        palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.Highlight, SELECTED)
        self.setPalette(palette)
        self.setHeaderHidden(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumSize(MINIMUM_SIZE)
        self.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked)  # F2 is in the menu
        self._name_delegate = _NameDelegate(self, self.node_renamed.emit)
        self.setItemDelegate(self._name_delegate)
        self.root = QTreeWidgetItem(["Project"])
        self.root.setData(0, ENTRY_ROLE, TreeEntry(text="Project", path=None))
        self.addTopLevelItem(self.root)
        self.root.setExpanded(True)
        self.currentItemChanged.connect(lambda item, _: self._on_current_item(item))

    # ============================================
    # Showing
    # ============================================

    def show_project(self, project: Project, selection: NodePath | None) -> None:
        """Show a Project and its selected node, without reporting it as a selection."""
        entries = tree_entries(project)
        blocked = self.blockSignals(True)
        if entries != self._entries:
            if _structure(entries) == _structure(self._entries):
                self._update(self.root, entries)
            else:
                self._rebuild(entries)
            self._entries = entries
        self._show_selection(selection)
        self.blockSignals(blocked)

    def _update(self, parent: QTreeWidgetItem, entries: tuple[TreeEntry, ...]) -> None:
        for index, entry in enumerate(entries):
            item = parent.child(index)
            if item.data(0, ENTRY_ROLE) != entry:
                self._fill(item, entry)
            self._update(item, entry.children)

    def _rebuild(self, entries: tuple[TreeEntry, ...]) -> None:
        """Make all lines anew. What the user has collapsed stays so."""
        collapsed = {
            _key(item) for item in self.items() if item.childCount() and not item.isExpanded()
        }
        self.root.takeChildren()

        def add(parent: QTreeWidgetItem, entries: tuple[TreeEntry, ...]) -> None:
            for entry in entries:
                item = QTreeWidgetItem(parent)
                self._fill(item, entry)
                add(item, entry.children)
                item.setExpanded(_key(item) not in collapsed)

        add(self.root, entries)

    def _fill(self, item: QTreeWidgetItem, entry: TreeEntry) -> None:
        item.setText(0, entry.text)
        item.setData(0, ENTRY_ROLE, entry)
        item.setToolTip(0, entry.tooltip)
        flags = item.flags()
        item.setFlags(flags | _EDITABLE if entry.can_be_renamed else flags & ~_EDITABLE)

    def _show_selection(self, selection: NodePath | None) -> None:
        current = self.currentItem()
        shown = None if current is None else current.data(0, ENTRY_ROLE).path
        if selection == shown:
            return  # with nothing selected, the title of a group may stay the current line
        item = None if selection is None else self.item_at(selection)
        self.setCurrentItem(item)
        if item is None:
            self.clearSelection()
        else:
            self.scrollToItem(item)

    def items(self) -> Iterator[QTreeWidgetItem]:
        """Every line, from the top."""

        def below(item: QTreeWidgetItem) -> Iterator[QTreeWidgetItem]:
            yield item
            for index in range(item.childCount()):
                yield from below(item.child(index))

        return below(self.root)

    def item_at(self, path: NodePath) -> QTreeWidgetItem:
        """The line of a node."""
        return next(item for item in self.items() if item.data(0, ENTRY_ROLE).path == path)

    # ============================================
    # What the user does
    # ============================================

    def _on_current_item(self, item: QTreeWidgetItem | None) -> None:
        self.node_selected.emit(None if item is None else item.data(0, ENTRY_ROLE).path)

    def rename_selected(self) -> None:
        """Type a new name for the selected node in place."""
        item = self.currentItem()
        if item is not None and item.data(0, ENTRY_ROLE).can_be_renamed:
            self.scrollToItem(item)
            self.editItem(item)

    def finish_typing(self) -> None:
        """Take over a name that is still being typed."""
        self._name_delegate.finish()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt override)
        """Ctrl+Up and Ctrl+Down move the node. At the end of its list they do nothing, where Qt
        would select its neighbour."""
        keys = (Qt.Key.Key_Up, Qt.Key.Key_Down)
        if event.key() in keys and event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEditor(  # noqa: N802 (Qt override)
        self, editor: QWidget, hint: QAbstractItemDelegate.EndEditHint
    ) -> None:
        """Tab ends a rename like Enter. By default it would go on to rename the next node."""
        super().closeEditor(editor, QAbstractItemDelegate.EndEditHint.NoHint)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:  # noqa: N802 (Qt override)
        if event.reason() == QContextMenuEvent.Reason.Mouse:
            item, position = self.itemAt(event.pos()), event.globalPos()
        else:
            item = self.currentItem()
            position = self.viewport().mapToGlobal(self.visualItemRect(item).bottomLeft())
        if item is None or not item.data(0, ENTRY_ROLE).can_be_renamed:
            return  # the Scene, the settings and the titles are always there
        self.setCurrentItem(item)
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.addActions(self._menu_actions)
        menu.popup(position)


def _structure(entries: tuple[TreeEntry, ...]) -> tuple:
    """Which nodes there are, whatever their names."""
    return tuple((entry.path or entry.text, _structure(entry.children)) for entry in entries)


def _key(item: QTreeWidgetItem) -> object:
    """What a line is known by when the tree is made anew."""
    entry = item.data(0, ENTRY_ROLE)
    return entry.path or entry.text
