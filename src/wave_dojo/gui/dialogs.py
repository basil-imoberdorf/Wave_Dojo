"""The dialogs: file names, "Save changes?", the recovery copy, errors, and the colour of light.

``FileMenu`` and the Properties panel only talk to a ``Dialogs`` object, so the tests answer the
questions with a class of their own instead of clicking.
"""

from datetime import datetime
from enum import Enum, auto
from pathlib import Path

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QColorDialog, QFileDialog, QMessageBox, QWidget

FILE_FILTER = "Wave Dojo Projects (*.json);;All files (*)"


class SaveChoice(Enum):
    """The answers to "Save changes?"."""

    SAVE = auto()
    DISCARD = auto()
    CANCEL = auto()


class RecoveryChoice(Enum):
    """The answers to the offer of a recovery copy."""

    OPEN = auto()
    DISCARD = auto()
    LATER = auto()  # leave it for the next start


class Dialogs:
    """The real dialogs, in front of a window."""

    def __init__(self, parent: QWidget) -> None:
        self._parent = parent

    def open_path(self, folder: Path) -> Path | None:
        """Ask for a Project file to open. None: cancelled."""
        name, _ = QFileDialog.getOpenFileName(
            self._parent, "Open Project", str(folder), FILE_FILTER
        )
        return Path(name) if name else None

    def save_path(self, suggestion: Path) -> Path | None:
        """Ask where to save. It asks before replacing another file. None: cancelled."""
        dialog = QFileDialog(self._parent, "Save Project As", str(suggestion.parent), FILE_FILTER)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("json")
        dialog.selectFile(suggestion.name)
        accepted = dialog.exec()
        names = dialog.selectedFiles()
        dialog.deleteLater()
        return Path(names[0]) if accepted and names else None

    def save_changes(self, name: str) -> SaveChoice:
        """Ask "Save changes?" for the open Project."""
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self._parent,
            "Wave Dojo",
            f"Save changes to {name}?",
            buttons.Save | buttons.Discard | buttons.Cancel,
            buttons.Save,
        )
        if answer == buttons.Save:
            return SaveChoice.SAVE
        return SaveChoice.DISCARD if answer == buttons.Discard else SaveChoice.CANCEL

    def recovery(self, name: str, written_at: float) -> RecoveryChoice:
        """Offer a recovery copy of a Project, written at a time [s since the epoch]."""
        box = QMessageBox(self._parent)
        box.setWindowTitle("Wave Dojo")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText("Wave Dojo did not close normally the last time.")
        box.setInformativeText(
            f"There is a recovery copy of {name} with unsaved changes, from "
            f"{datetime.fromtimestamp(written_at):%Y-%m-%d %H:%M}."
        )
        open_button = box.addButton("Open it", QMessageBox.ButtonRole.AcceptRole)
        discard_button = box.addButton("Delete it", QMessageBox.ButtonRole.DestructiveRole)
        later_button = box.addButton("Ask me next time", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(open_button)
        box.setEscapeButton(later_button)
        box.exec()
        clicked = box.clickedButton()
        box.deleteLater()
        if clicked is open_button:
            return RecoveryChoice.OPEN
        return RecoveryChoice.DISCARD if clicked is discard_button else RecoveryChoice.LATER

    def colour(self, present: str) -> str | None:
        """Ask for a colour "#rrggbb", starting with the present one. None: cancelled."""
        colour = QColorDialog.getColor(QColor(present), self._parent, "Colour of the light")
        return colour.name() if colour.isValid() else None

    def error(self, message: str) -> None:
        """Say that something didn't work."""
        QMessageBox.warning(self._parent, "Wave Dojo", message)
