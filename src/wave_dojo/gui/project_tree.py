"""The Project tree (SPEC §6): every node of the Project, to select, rename, duplicate, delete, move
up or down, and switch off and on.

``ProjectTree`` shows what ``tree_entries`` lists and reports what the user does. The window puts it
into the document, which comes back through ``show_project``. As long as the same nodes are there,
their lines are kept and only the texts change, so a rename never deletes the line it was typed in.

**The eye** at the end of a line shows whether the node is on. A click on it is reported by
``node_switched`` and never reaches the rest of the tree, so the selection stays. The name of a node
that the waves ignore is grey.

**Dragging an entry** up or down changes its place among the entries of the same list: its group, or
its Optical Axis. A line across the tree shows where it would go. Beyond the ends of the list it
goes to the end, so nothing is ever attached or detached here. ``node_dragged`` reports it when the
button is released, by how many places, and the window moves the node as Ctrl+Up or Ctrl+Down would.
A drag is no click. It can't begin on an eye, and Esc cancels it. The tree does this by itself and
not with Qt's drag and drop, which is made to carry things elsewhere and has an event loop of its
own.

**Letters** do nothing in the tree. Qt would jump to the entry that begins with them, but H switches
the selected node, so whoever looks for "Chopper" that way would switch something off.
"""

from collections.abc import Callable, Iterator, Sequence

from PySide6.QtCore import (
    QAbstractItemModel,
    QEvent,
    QModelIndex,
    QPoint,
    QPointF,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QContextMenuEvent,
    QCursor,
    QFocusEvent,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QApplication,
    QHeaderView,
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
NAME_COLUMN, EYE_COLUMN = 0, 1
EYE_COLUMN_WIDTH = 28  # [px]
EYE_WIDTH = 15.0  # [px]
OFF_TEXT = QColor(125, 125, 125)  # the name of what the waves ignore
OPEN_EYE = QColor(165, 165, 165)
CROSSED_EYE = QColor(225, 225, 225)  # has to be found among the open ones
PALE_EYE = QColor(95, 95, 95)  # open, but on an Optical Axis that is off
INSERTION_LINE = QColor(110, 190, 255)  # where a dragged line would go
INSERTION_WIDTH = 2  # [px]
SCROLL_INTERVAL = 60  # [ms] between two lines, while a line is dragged beyond the tree
_EDITABLE = Qt.ItemFlag.ItemIsEditable


def draw_eye(painter: QPainter, centre: QPointF, colour: QColor, crossed: bool) -> None:
    """An eye around a point [px], or one that is crossed out."""
    half = EYE_WIDTH / 2  # [px]
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(colour, 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    lids = QPainterPath(centre - QPointF(half, 0))
    for bend in (-half, half):  # [px] up, then down: a quadratic curve reaches half as far
        lids.quadTo(centre + QPointF(0, 1.3 * bend), centre + QPointF(-bend, 0))
    painter.drawPath(lids)
    painter.setBrush(colour)
    painter.drawEllipse(centre, 1.7, 1.7)
    if crossed:
        corner = QPointF(0.75 * half, -0.8 * half)  # [px]
        painter.drawLine(centre - corner, centre + corner)
    painter.restore()


class _EyeDelegate(QStyledItemDelegate):
    """Draws the eye of every node that can be Switched off."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        super().paint(painter, option, index)  # the background, also of the selected line
        entry = index.siblingAtColumn(NAME_COLUMN).data(ENTRY_ROLE)
        if entry.enabled is None:
            return
        colour = CROSSED_EYE if not entry.enabled else PALE_EYE if entry.is_off else OPEN_EYE
        draw_eye(painter, QRectF(option.rect).center(), colour, crossed=not entry.enabled)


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
    node_clicked = Signal(object)  # the NodePath of a line that was clicked, selected before or not
    node_renamed = Signal(object, str)  # a NodePath and its new name
    node_switched = Signal(object)  # the NodePath whose eye was clicked
    node_dragged = Signal(object, int)  # a NodePath and by how many places, negative: up

    def __init__(self, actions: Sequence[QAction] = ()) -> None:
        super().__init__()
        self._menu_actions = tuple(actions)
        self._entries: tuple[TreeEntry, ...] = ()
        self._eye_is_pressed = False
        self._pressed: tuple[QTreeWidgetItem, QPoint] | None = None  # and where [px]
        self._is_dragging = False  # the pressed line has been moved
        self._places = 0  # [-] by how many the dragged line would move
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setInterval(SCROLL_INTERVAL)
        self._scroll_timer.timeout.connect(self._scroll_along)
        palette = self.palette()  # Fusion's own hardly shows the line once the panel has the focus
        palette.setColor(QPalette.ColorGroup.Inactive, QPalette.ColorRole.Highlight, SELECTED)
        self.setPalette(palette)
        self.setHeaderHidden(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumSize(MINIMUM_SIZE)
        self.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked)  # F2 is in the menu
        self._name_delegate = _NameDelegate(self, self.node_renamed.emit)
        self.setItemDelegate(self._name_delegate)
        self._eye_delegate = _EyeDelegate(self)
        self.setItemDelegateForColumn(EYE_COLUMN, self._eye_delegate)
        self.setColumnCount(2)
        header = self.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(NAME_COLUMN, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(EYE_COLUMN, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(EYE_COLUMN, EYE_COLUMN_WIDTH)
        self.root = QTreeWidgetItem(["Project"])
        self.root.setData(0, ENTRY_ROLE, TreeEntry(text="Project", path=None))
        self.addTopLevelItem(self.root)
        self.root.setExpanded(True)
        self.currentItemChanged.connect(lambda item, _: self._on_current_item(item))
        self.itemClicked.connect(self._on_clicked_item)

    # ============================================
    # Showing
    # ============================================

    def show_project(self, project: Project, selection: NodePath | None) -> None:
        """Show a Project and its selected node, without reporting it as a selection."""
        entries = tree_entries(project)
        blocked = self.blockSignals(True)
        if entries != self._entries:
            self.cancel_drag()  # its line may not be there any more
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
        item.setToolTip(EYE_COLUMN, _eye_tooltip(entry))
        item.setForeground(0, OFF_TEXT if entry.is_off else QBrush())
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

    def _on_clicked_item(self, item: QTreeWidgetItem) -> None:
        path = item.data(0, ENTRY_ROLE).path
        if path is not None:
            self.node_clicked.emit(path)

    def rename_selected(self) -> None:
        """Type a new name for the selected node in place."""
        item = self.currentItem()
        if item is not None and item.data(0, ENTRY_ROLE).can_be_renamed:
            self.scrollToItem(item)
            self.editItem(item)

    def finish_typing(self) -> None:
        """Take over a name that is still being typed."""
        self._name_delegate.finish()

    def _eye_at(self, event: QMouseEvent) -> NodePath | None:
        """The node whose eye the left button was pressed on."""
        item = self.itemAt(event.position().toPoint())
        column = self.columnAt(event.position().toPoint().x())
        if event.button() != Qt.MouseButton.LeftButton or item is None or column != EYE_COLUMN:
            return None
        entry = item.data(0, ENTRY_ROLE)
        return None if entry.enabled is None else entry.path

    def _press(self, event: QMouseEvent, handle: Callable[[QMouseEvent], None]) -> None:
        """Switch the node if its eye was pressed. Everything else is Qt's."""
        path = self._eye_at(event)
        self._eye_is_pressed = path is not None
        if path is None:
            handle(event)
        else:
            event.accept()
            self.node_switched.emit(path)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        self.cancel_drag()
        self._press(event, super().mousePressEvent)
        position = event.position().toPoint()
        item = self.itemAt(position)  # after the press, which may have changed the tree
        if (
            event.buttons() == Qt.MouseButton.LeftButton
            and not self._eye_is_pressed
            and item is not None
            and item.data(0, ENTRY_ROLE).can_be_renamed  # those are the ones in lists
        ):
            self._pressed = (item, position)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        """Two quick clicks on an eye switch twice."""
        self._press(event, super().mouseDoubleClickEvent)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        if self._eye_is_pressed:
            return
        if self._pressed is None:
            super().mouseMoveEvent(event)
            return
        # never Qt's, which would select whatever line the mouse comes to
        event.accept()
        if not event.buttons() & Qt.MouseButton.LeftButton:
            self.cancel_drag()  # the release got lost
            return
        position = event.position().toPoint()
        distance = (position - self._pressed[1]).manhattanLength()  # [px]
        if not self._is_dragging and distance >= QApplication.startDragDistance():
            self._is_dragging = True
            self.setFocus(Qt.FocusReason.MouseFocusReason)  # for Esc
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
        if self._is_dragging:
            self._drag_to(position.y())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        if self._eye_is_pressed:
            self._eye_is_pressed = False
            return
        if not self._is_dragging or event.button() != Qt.MouseButton.LeftButton:
            if event.button() == Qt.MouseButton.LeftButton:
                self._pressed = None
            super().mouseReleaseEvent(event)
            return
        event.accept()  # Qt would report a click
        self._drag_to(event.position().toPoint().y())
        path, places = self._pressed[0].data(0, ENTRY_ROLE).path, self._places
        self.cancel_drag()
        if places:
            self.node_dragged.emit(path, places)

    # --------------------------------------------
    # Dragging a line
    # --------------------------------------------

    def cancel_drag(self) -> None:
        """Leave the pressed line where it is."""
        self._pressed = None
        self._scroll_timer.stop()
        if self._is_dragging:
            self._is_dragging, self._places = False, 0
            self.viewport().unsetCursor()
            self.viewport().update()

    def _drag_to(self, y: int) -> None:
        """The mouse is at a height [px] of the tree: see between which lines that is."""
        item, _ = self._pressed
        siblings = item.parent()
        middles = []  # [px] of each line in the list, with those below it
        for index in range(siblings.childCount()):
            top, bottom = self._extent(siblings.child(index))
            middles.append((top + bottom) / 2)
        own_index = siblings.indexOfChild(item)
        others = middles[:own_index] + middles[own_index + 1 :]
        places = sum(middle < y for middle in others) - own_index
        if places != self._places:
            self._places = places
            self.viewport().update()
        if 0 <= y < self.viewport().height():
            self._scroll_timer.stop()
        elif not self._scroll_timer.isActive():
            self._scroll_timer.start()

    def _scroll_along(self) -> None:
        """The mouse is above or below the tree during a drag."""
        y = self.viewport().mapFromGlobal(QCursor.pos()).y()  # [px]
        bar = self.verticalScrollBar()
        step = bar.singleStep()
        bar.setValue(
            bar.value() + (-step if y < 0 else step if y >= self.viewport().height() else 0)
        )
        self._drag_to(y)

    def _extent(self, item: QTreeWidgetItem) -> tuple[int, int]:
        """Top and bottom [px] of a line with all that is shown below it."""
        last = item
        while last.isExpanded() and last.childCount():
            last = last.child(last.childCount() - 1)
        return self.visualItemRect(item).top(), self.visualItemRect(last).bottom() + 1

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        super().paintEvent(event)
        if not self._places:
            return
        item, _ = self._pressed
        siblings = item.parent()
        target = siblings.child(siblings.indexOfChild(item) + self._places)
        top, bottom = self._extent(target)
        y = top if self._places < 0 else bottom  # [px]
        left = self.visualItemRect(item).left()  # [px]
        painter = QPainter(self.viewport())
        painter.fillRect(
            left,
            y - INSERTION_WIDTH // 2,
            self.viewport().width() - left,
            INSERTION_WIDTH,
            INSERTION_LINE,
        )

    def event(self, event: QEvent) -> bool:
        """During a drag, Esc belongs to it, and no shortcut may change the nodes."""
        if event.type() == QEvent.Type.ShortcutOverride and self._is_dragging:
            event.accept()
            return True
        return super().event(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802 (Qt override)
        self.cancel_drag()
        super().focusOutEvent(event)

    def keyboardSearch(self, search: str) -> None:  # noqa: N802 (Qt override)
        """See *Letters* in the module docstring."""

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt override)
        """Ctrl+Up and Ctrl+Down move the node. At the end of its list they do nothing, where Qt
        would select its neighbour."""
        if self._is_dragging:
            event.accept()
            if event.key() == Qt.Key.Key_Escape:
                self.cancel_drag()
            return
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


def _eye_tooltip(entry: TreeEntry) -> str:
    if entry.enabled is None:
        return ""
    if not entry.enabled:
        return "Switched off: the waves ignore it. Click to switch it on."
    if entry.is_off:
        return (
            "Its Optical Axis is switched off, so the waves ignore it too.\n"
            "Click to switch it off itself."
        )
    return "Click to switch it off: the waves will ignore it.\nH does so for the selected entry."


def _structure(entries: tuple[TreeEntry, ...]) -> tuple:
    """Which nodes there are, whatever their names."""
    return tuple((entry.path or entry.text, _structure(entry.children)) for entry in entries)


def _key(item: QTreeWidgetItem) -> object:
    """What a line is known by when the tree is made anew."""
    entry = item.data(0, ENTRY_ROLE)
    return entry.path or entry.text
