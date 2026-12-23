"""ProjectFiles: which file the open Project belongs to, the recent files and the recovery copy
(SPEC §6). It is what the File menu works on, without any dialogs.

It listens to the ``Document`` and keeps the recovery copy in step with it: written after every
Edit, removed once there are no unsaved changes, after which there is nothing to recover. Display
settings alone don't cause a write, as they are not Edits (ADR 0006), but each copy holds those
of its moment.

The caller asks "Save changes?" before ``new``, ``open``, ``open_copy``, ``recover`` and ``close``.
"""

from pathlib import Path

from wave_dojo.app.document import Change, Document
from wave_dojo.app.recovery import Leftover, RecoveryCopy
from wave_dojo.app.user_settings import UserSettings
from wave_dojo.model import Project
from wave_dojo.model.project_json import load_project, save_project

UNTITLED = "Untitled"


class ProjectFiles:
    """The files around one Document. See the module docstring.

    Args:
        document: the open Project.
        user_folder: where the settings and the recovery copies are kept.
        path: the file the open Project was read from. None: a new Project.
    """

    def __init__(self, document: Document, user_folder: Path, path: Path | None = None) -> None:
        self._document = document
        self._path: Path | None = None
        self._settings = UserSettings(user_folder)
        self._recovery = RecoveryCopy(user_folder)
        self.recovery_error: OSError | None = None  # why the last recovery copy wasn't written
        if path is not None:
            self._use(path)
        document.add_listener(self._on_change)

    @property
    def path(self) -> Path | None:
        """The file of the open Project, or None if it has none yet."""
        return self._path

    @property
    def name(self) -> str:
        """What to call the open Project: its file name, or "Untitled"."""
        return UNTITLED if self._path is None else self._path.name

    @property
    def recent(self) -> tuple[Path, ...]:
        """The last files opened or saved, the newest first."""
        return self._settings.recent_files

    @property
    def recovery_path(self) -> Path | None:
        """Where the recovery copy is, or None while there is none."""
        return self._recovery.path

    def _use(self, path: Path) -> None:
        self._path = Path(path).absolute()
        self._settings.add_recent_file(self._path)

    # ============================================
    # The File menu
    # ============================================

    def new(self, project: Project) -> None:
        """Open a new Project that has no file yet."""
        self._path = None
        self._document.open(project)

    def open(self, path: Path) -> None:
        """Open a Project file. If it can't be read, this raises OSError or ValueError and
        everything stays as it was, except that a file that is gone leaves the recent files."""
        try:
            project = load_project(path)
        except FileNotFoundError:
            self._settings.remove_recent_file(path)
            raise
        self._use(path)
        self._document.open(project)

    def open_copy(self, path: Path) -> None:
        """Open what is in a Project file as a new Project without a file, so that saving can't
        overwrite it. Raises like ``open``, and everything stays as it was."""
        self.new(load_project(path))

    def save(self, path: Path | None = None) -> None:
        """Save to a file, which becomes the Project's own; default: the one it has. Raises
        OSError if that fails, and nothing changes."""
        path = self._path if path is None else path
        if path is None:
            raise ValueError("a new Project needs a path to be saved to")
        save_project(self._document.project, path)
        self._use(path)
        self._document.mark_saved()

    def close(self) -> None:
        """A normal exit: remove the recovery copy."""
        self._document.remove_listener(self._on_change)
        self._remove_recovery_copy()

    # ============================================
    # The recovery copy
    # ============================================

    def _on_change(self, change: Change) -> None:
        if not change & (Change.OPENED | Change.SCENE | Change.SIMULATION | Change.SAVED_STATE):
            return
        if not self._document.has_unsaved_changes:
            self._remove_recovery_copy()
            return
        try:
            self._recovery.write(self._document.project, self._path)
            self.recovery_error = None
        except OSError as error:  # a full disk must not stop the editing
            self.recovery_error = error

    def _remove_recovery_copy(self) -> None:
        try:
            self._recovery.remove()
            self.recovery_error = None
        except OSError as error:
            self.recovery_error = error

    def leftovers(self) -> list[Leftover]:
        """The recovery copies that crashes have left, the newest first."""
        return self._recovery.leftovers()

    def recover(self, leftover: Leftover) -> None:
        """Open a crashed process's recovery copy, with unsaved changes. ``save`` goes to the file
        it was opened from. Raises OSError or ValueError if it can't be read."""
        project, path = leftover.load()
        self._path = path
        self._document.open(project, saved=False)
        if self.recovery_error is None:  # this process has written its own copy
            leftover.discard()
        else:
            leftover.keep()
