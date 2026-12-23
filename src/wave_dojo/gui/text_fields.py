"""Text fields that keep the keyboard for themselves while the user types (SPEC §6).

The window's shortcuts act on the selected node: Delete, Ctrl+D, the arrow keys, Esc (deselects). Qt
asks the widget with the focus first (a ``ShortcutOverride`` event), and a ``QLineEdit`` claims the
keys it uses, such as Delete, Space, Home and every letter, but not the others. ``GuardedLineEdit``
claims those too. Use it for every text field in the window. The one plain letter among the
shortcuts, H, works only in the views and the Project tree (``EditorWindow``), so no other widget
has to claim it.

``TypedField`` is a field of the Properties panel. A text applies as a whole, when the user presses
Enter or Tab or goes elsewhere, never at a keystroke.
"""

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QFocusEvent, QKeyEvent, QKeySequence
from PySide6.QtWidgets import QLineEdit

_ARROWS = (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down)
_CONTROL = Qt.KeyboardModifier.ControlModifier


def is_node_shortcut(event: QKeyEvent) -> bool:
    """Whether a key does something to the selected node when no text field has the focus."""
    key = event.key()
    return key in (*_ARROWS, Qt.Key.Key_F2, Qt.Key.Key_Delete, Qt.Key.Key_Escape) or (
        key == Qt.Key.Key_D and event.modifiers() == _CONTROL
    )


class GuardedLineEdit(QLineEdit):
    """A line of text in which no key reaches the selected node."""

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and is_node_shortcut(event):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt override)
        super().keyPressEvent(event)
        if is_node_shortcut(event):
            event.accept()  # also those a line of text has no use for, such as Up


class TypedField(GuardedLineEdit):
    """A field whose text is reported when the user has finished typing.

    - Enter, Tab or going elsewhere reports it, if it was changed. Going to another program and
      back doesn't.
    - Esc brings back the text that was shown before typing.
    - Ctrl+Z takes back typing, and once there is nothing typed, it is the window's Undo.
    """

    committed = Signal(str)
    entered = Signal()  # Enter was pressed; ``committed`` came first
    escaped = Signal()  # Esc was pressed while nothing was being typed

    def __init__(self) -> None:
        super().__init__()
        self._shown = ""

    def show_text(self, text: str) -> None:
        """Show a text, unless the user is typing another one."""
        if self.isModified():
            return
        self._shown = text
        if text != self.text():
            self.setText(text)
            self.setCursorPosition(0)  # a long text shows its beginning

    def commit(self) -> None:
        """Report the text if the user has changed it."""
        if self.isModified():
            self.setModified(False)
            self._shown = self.text()
            self.committed.emit(self._shown)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ShortcutOverride and not self.isModified():
            keys = QKeySequence.StandardKey
            if event.matches(keys.Undo) or event.matches(keys.Redo):
                event.ignore()
                return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt override)
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()
            self.commit()
            self.entered.emit()
        elif event.key() == Qt.Key.Key_Escape:
            event.accept()
            if self.isModified():
                self.setText(self._shown)  # which also forgets that something was typed
            else:
                self.escaped.emit()
        else:
            super().keyPressEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802 (Qt override)
        super().focusOutEvent(event)
        # its own context menu, and another window, leave the typing unfinished
        if event.reason() not in (
            Qt.FocusReason.PopupFocusReason,
            Qt.FocusReason.ActiveWindowFocusReason,
        ):
            self.commit()
