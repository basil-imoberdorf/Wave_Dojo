"""Recovery copies: the open Project as of the last Edit, for the next start after a crash
(SPEC §6).

Every running copy of the application has its own recovery copy in the folder ``recovery``, so
that two of them never overwrite each other's:

- ``<id>.json`` holds the Project and the path of the file it was opened from,
- ``<id>.lock`` is held locked for as long as the process lives.

**A crash is told apart from a running copy by the lock.** The operating system releases it when
the process ends, however it ends. A recovery copy whose lock is free therefore has no owner any
more. (Process ids would not do: Windows gives them out again.) ``leftovers`` takes the lock
itself, so two copies started together don't both offer the same one.

A copy is written in one go (to a temporary file that then replaces it), so a crash while writing
leaves the previous copy. Files are created at the first ``write``, and ``remove`` deletes them.
"""

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import BinaryIO

from wave_dojo.model import Project, ProjectError
from wave_dojo.model.project_json import project_from_dict, project_to_dict

_LOCK_ATTEMPTS = 5  # [-] another process may hold a fresh lock file for a moment, to look at it

if sys.platform == "win32":
    import msvcrt

    def _lock(file: BinaryIO) -> None:
        """Lock an open file until it is closed. Raises OSError if someone else holds it."""
        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)

else:
    import fcntl

    def _lock(file: BinaryIO) -> None:
        """Lock an open file until it is closed. Raises OSError if someone else holds it."""
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _open_locked(path: Path) -> BinaryIO:
    """Open (or create) a lock file and lock it. Raises OSError if someone else holds it."""
    file = path.open("a+b")
    try:
        _lock(file)
    except OSError:
        file.close()
        raise
    return file


class _Slot:
    """The files of one recovery copy, with the lock held."""

    def __init__(self, copy_path: Path) -> None:
        self.copy_path = copy_path
        self._lock_path = copy_path.with_suffix(".lock")
        self._lock_file = _open_locked(self._lock_path)

    @property
    def temporary_path(self) -> Path:
        return self.copy_path.with_suffix(".tmp")

    def delete(self) -> None:
        """Delete the copy and give up the slot."""
        self.temporary_path.unlink(missing_ok=True)
        self.copy_path.unlink(missing_ok=True)
        self.release(delete_lock=True)

    def release(self, delete_lock: bool = False) -> None:
        """Give up the lock. The copy stays for the next start, unless it was deleted."""
        self._lock_file.close()
        if delete_lock:
            try:
                self._lock_path.unlink(missing_ok=True)
            except OSError:  # another process is just looking whether it is free
                pass


class Leftover:
    """A recovery copy whose process is gone. It stays locked for this process until one of
    ``discard``, ``keep`` or ``set_aside`` is called."""

    def __init__(self, slot: _Slot) -> None:
        self._slot = slot

    @property
    def path(self) -> Path:
        return self._slot.copy_path

    @property
    def written_at(self) -> float:
        """When it was written: seconds [s] since the epoch."""
        return self.path.stat().st_mtime

    def load(self) -> tuple[Project, Path | None]:
        """The Project, and the file it was opened from or last saved to (None: never saved).
        Raises OSError or ValueError if it can't be read."""
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not {"file", "project"} <= data.keys():
            raise ProjectError("not a recovery copy")
        file = data["file"]
        return project_from_dict(data["project"]), None if file is None else Path(file)

    def discard(self) -> None:
        """Delete it."""
        self._slot.delete()

    def keep(self) -> None:
        """Leave it for the next start."""
        self._slot.release()

    def set_aside(self) -> Path:
        """Rename it so that it isn't offered again, for one that can't be read. Returns the new
        path."""
        new_path = self.path.with_suffix(".unreadable")
        os.replace(self.path, new_path)
        self._slot.delete()
        return new_path


class RecoveryCopy:
    """The recovery copy of this process. See the module docstring.

    Args:
        user_folder: the folder that holds the folder ``recovery``.
    """

    def __init__(self, user_folder: Path) -> None:
        self._folder = Path(user_folder) / "recovery"
        self._slot: _Slot | None = None

    @property
    def path(self) -> Path | None:
        """Where the copy is, or None while there is none."""
        return None if self._slot is None else self._slot.copy_path

    def _new_slot(self) -> _Slot:
        self._folder.mkdir(parents=True, exist_ok=True)
        for attempt in range(_LOCK_ATTEMPTS):
            try:
                return _Slot(self._folder / f"{uuid.uuid4().hex}.json")
            except OSError:
                if attempt == _LOCK_ATTEMPTS - 1:
                    raise
                time.sleep(0.01)  # [s]
        raise AssertionError("unreachable")

    def write(self, project: Project, file: Path | None) -> None:
        """Write the Project and the path of its file. Raises OSError if that fails."""
        if self._slot is None:
            self._slot = self._new_slot()
        data = {
            "file": None if file is None else str(file),
            "project": project_to_dict(project),
        }
        text = json.dumps(data, indent=2, allow_nan=False)
        self._slot.temporary_path.write_text(text, encoding="utf-8")
        os.replace(self._slot.temporary_path, self._slot.copy_path)

    def remove(self) -> None:
        """Delete the copy: there is nothing to recover. Does nothing if there is none."""
        if self._slot is not None:
            slot, self._slot = self._slot, None
            slot.delete()

    def leftovers(self) -> list[Leftover]:
        """The recovery copies of crashed processes, the newest first. Each one is locked for
        this process: see ``Leftover``."""
        found = []
        for lock_path in self._folder.glob("*.lock"):
            copy_path = lock_path.with_suffix(".json")
            try:
                slot = _Slot(copy_path)
            except OSError:  # its process is running, or another start is asking about it
                continue
            if copy_path.exists():
                found.append(Leftover(slot))
            else:
                slot.delete()  # crashed before the first copy was complete
        return sorted(found, key=lambda leftover: leftover.written_at, reverse=True)
