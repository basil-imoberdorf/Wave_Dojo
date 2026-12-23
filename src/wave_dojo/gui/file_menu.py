"""The File menu (SPEC §6): New, Open, Open Recent, Examples, Save, Save As and Quit, with "Save
changes?", and the offer of a recovery copy at the start.

It holds the order of the questions. What happens to the files is in ``ProjectFiles``, and the
window follows through the document's listeners.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QStandardPaths
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QMenu, QWidget

from wave_dojo.app import EXAMPLES, Document, ProjectFiles
from wave_dojo.app.project_files import UNTITLED
from wave_dojo.gui.dialogs import Dialogs, RecoveryChoice, SaveChoice
from wave_dojo.gui.help import as_tooltip, section_text
from wave_dojo.model import Project


def _reason(error: Exception) -> str:
    """The message of an error, without Python's error number."""
    return getattr(error, "strerror", None) or str(error)


class FileMenu(QMenu):
    """See the module docstring.

    Args:
        document: the open Project.
        files: its files.
        dialogs: asks the user.
        make_new_project: returns the Project that New opens.
        on_saved: called after the Project was saved, as its name may be another one.
        finish_typing: called first, so that a value still being typed is part of what is saved
            or asked about.
        parent: the window, which Quit closes.
    """

    def __init__(
        self,
        document: Document,
        files: ProjectFiles,
        dialogs: Dialogs,
        make_new_project: Callable[[], Project],
        on_saved: Callable[[], None],
        finish_typing: Callable[[], None],
        parent: QWidget,
    ) -> None:
        super().__init__("&File", parent)
        self._document = document
        self._files = files
        self._dialogs = dialogs
        self._make_new_project = make_new_project
        self._on_saved = on_saved
        self._finish_typing = finish_typing
        keys = QKeySequence.StandardKey
        self.addAction("&New", QKeySequence(keys.New), self.new)
        self.addAction("&Open…", QKeySequence(keys.Open), self.open)
        self.recent_menu = self.addMenu("Open &Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        self.examples_menu = self.addMenu("&Examples")
        self.examples_menu.setToolTipsVisible(True)
        for example in EXAMPLES:
            action = self.examples_menu.addAction(example.title)
            action.setToolTip(as_tooltip(section_text(example.title)))
            action.triggered.connect(
                lambda _checked=False, path=example.path: self.open_example(path)
            )
        self.addSeparator()
        self.addAction("&Save", QKeySequence(keys.Save), self.save)
        self.addAction("Save &As…", QKeySequence("Ctrl+Shift+S"), self.save_as)
        self.addSeparator()
        self.addAction("&Quit", QKeySequence("Ctrl+Q"), parent.close)

    # ============================================
    # Actions
    # ============================================

    def new(self) -> None:
        if self.may_discard():
            self._files.new(self._make_new_project())

    def open(self) -> None:
        """Ask for a file and open it."""
        if self.may_discard():
            path = self._dialogs.open_path(self._folder())
            if path is not None:
                self._open(path)

    def open_recent(self, path: Path) -> None:
        if self.may_discard():
            self._open(path)

    def open_example(self, path: Path) -> None:
        """Open a copy of an example, without a file: Save then asks for a name."""
        if self.may_discard():
            self._open(path, self._files.open_copy)

    def _open(self, path: Path, open_file: Callable[[Path], None] | None = None) -> None:
        """Open a file, by default as the Project's own. One that can't be read leaves the open
        Project as it is."""
        try:
            (open_file or self._files.open)(path)
        except (OSError, ValueError) as error:
            self._dialogs.error(f"Cannot open {path}:\n\n{_reason(error)}")

    def save(self) -> bool:
        """Save, asking for a name if there is none yet. Returns whether it was saved."""
        self._finish_typing()
        return self.save_as() if self._files.path is None else self._save(None)

    def save_as(self) -> bool:
        """Ask for a name and save. Returns whether it was saved."""
        self._finish_typing()
        suggestion = self._files.path or self._folder() / f"{UNTITLED}.json"
        path = self._dialogs.save_path(suggestion)
        return path is not None and self._save(path)

    def _save(self, path: Path | None) -> bool:
        try:
            self._files.save(path)
        except OSError as error:
            target = self._files.path if path is None else path
            self._dialogs.error(f"Cannot save {target}:\n\n{_reason(error)}")
            return False
        self._on_saved()
        return True

    def may_discard(self) -> bool:
        """Whether the open Project may be given up: it has no unsaved changes, or the user has
        saved them or doesn't want them."""
        self._finish_typing()
        if not self._document.has_unsaved_changes:
            return True
        choice = self._dialogs.save_changes(self._files.name)
        if choice is SaveChoice.SAVE:
            return self.save()
        return choice is SaveChoice.DISCARD

    def offer_recovery(self) -> None:
        """Offer the recovery copies that crashes have left, the newest first, until the user
        opens one. The others wait for the next start."""
        opened = False
        for leftover in self._files.leftovers():
            if opened:
                leftover.keep()
                continue
            try:
                _, path = leftover.load()
            except (OSError, ValueError) as error:
                kept_at = leftover.set_aside()
                self._dialogs.error(
                    f"A recovery copy cannot be read. It is kept as {kept_at}.\n\n{_reason(error)}"
                )
                continue
            name = "a new Project" if path is None else path.name
            choice = self._dialogs.recovery(name, leftover.written_at)
            if choice is RecoveryChoice.OPEN:
                self._files.recover(leftover)
                opened = True
            elif choice is RecoveryChoice.DISCARD:
                leftover.discard()
            else:
                leftover.keep()

    # ============================================
    # Helpers
    # ============================================

    def _folder(self) -> Path:
        """Where the file dialogs start: next to the open Project, or the last one."""
        for path in (self._files.path, *self._files.recent):
            if path is not None and path.parent.is_dir():
                return path.parent
        documents = QStandardPaths.StandardLocation.DocumentsLocation
        return Path(QStandardPaths.writableLocation(documents))

    def _fill_recent_menu(self) -> None:
        self.recent_menu.clear()
        for number, path in enumerate(self._files.recent, start=1):
            name, folder = (str(part).replace("&", "&&") for part in (path.name, path.parent))
            action = self.recent_menu.addAction(f"&{number}  {name}    ({folder})")
            action.triggered.connect(lambda _checked=False, path=path: self.open_recent(path))
        if self.recent_menu.isEmpty():
            self.recent_menu.addAction("No files yet").setEnabled(False)
