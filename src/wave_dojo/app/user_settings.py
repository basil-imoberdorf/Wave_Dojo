"""What the application remembers on this computer, apart from any Project (SPEC §6): the recent
files and the window layout.

Everything lives in one folder, by default ``default_user_folder()``. Tests and scripts pass a
temporary folder instead, so they never touch the user's own.

``UserSettings`` reads its file at every access and writes it at every change, because several
running copies of the application share it. Settings are never worth an error message: a missing
or damaged file counts as empty, and one that can't be written is left alone.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any

MAXIMUM_RECENT_FILES = 8  # [-] (SPEC §6)
_RECENT_FILES = "recent_files"


def default_user_folder() -> Path:
    """The user's local application folder, which holds the settings, the recovery copies and the
    machine calibration."""
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "WaveDojo"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "wave-dojo"


def _same_file(path: Path, other: Path) -> bool:
    return os.path.normcase(path) == os.path.normcase(other)


class UserSettings:
    """The settings file in a user folder. See the module docstring."""

    def __init__(self, folder: Path) -> None:
        self._path = Path(folder) / "settings.json"

    def _read_all(self) -> dict[str, Any]:
        try:
            settings = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return settings if isinstance(settings, dict) else {}

    def read(self, key: str) -> Any:
        """A stored value, or None."""
        return self._read_all().get(key)

    def write(self, key: str, value: Any) -> None:
        """Store a value that JSON can hold, leaving the other keys as they are in the file."""
        settings = self._read_all()
        settings[key] = value
        temporary_path = self._path.with_name(f"{self._path.name}.{os.getpid()}.tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
            os.replace(temporary_path, self._path)
        except OSError:
            temporary_path.unlink(missing_ok=True)

    @property
    def recent_files(self) -> tuple[Path, ...]:
        """The last Project files opened or saved, the newest first."""
        names = self.read(_RECENT_FILES)
        if not isinstance(names, list):
            return ()
        return tuple(Path(name) for name in names if isinstance(name, str))[:MAXIMUM_RECENT_FILES]

    def add_recent_file(self, path: Path) -> None:
        """Put a file at the top of the list."""
        path = Path(path).absolute()
        others = [recent for recent in self.recent_files if not _same_file(recent, path)]
        self._write_recent_files([path, *others])

    def remove_recent_file(self, path: Path) -> None:
        """Drop a file, for example one that no longer exists."""
        path = Path(path).absolute()
        self._write_recent_files(
            [recent for recent in self.recent_files if not _same_file(recent, path)]
        )

    def _write_recent_files(self, paths: list[Path]) -> None:
        self.write(_RECENT_FILES, [str(path) for path in paths[:MAXIMUM_RECENT_FILES]])
