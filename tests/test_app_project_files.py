"""ProjectFiles, UserSettings and recovery copies (SPEC §6, WP2.2): which file the open Project
belongs to, the recent files, and what a crash leaves behind.

Pure Python: no Qt and no GPU. Every test keeps its files in a temporary folder.
"""

import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from wave_dojo.app import (
    DISPLAY_PATH,
    BuilderItem,
    Document,
    ProjectFiles,
    RecoveryCopy,
    UserSettings,
    add_node,
    builder_node,
    new_project,
    replace_node,
)
from wave_dojo.app.project_files import UNTITLED
from wave_dojo.app.user_settings import MAXIMUM_RECENT_FILES
from wave_dojo.model import ProjectError
from wave_dojo.model.project_json import load_project

ROOT = Path(__file__).parents[1]
EXAMPLE = ROOT / "examples/prism.json"

CRASHING_PROCESS = """
import os, sys
from pathlib import Path
from wave_dojo.app import BuilderItem, Document, ProjectFiles, add_node, builder_node
from wave_dojo.model.project_json import load_project, save_project

folder, example, edited, ending = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
document = Document(load_project(example))
files = ProjectFiles(document, folder, example)
circle = builder_node(BuilderItem.CIRCLE, document.project.scene, 5e-6, 5e-6)
document.apply(add_node(document.project, circle))
save_project(document.project, edited)
print("edited", flush=True)
if ending == "exit":
    files.close()
else:
    sys.stdin.read()  # until it is killed
"""


@pytest.fixture
def folder(tmp_path):
    return tmp_path / "user"


@pytest.fixture
def document():
    return Document(new_project(1800))


@pytest.fixture
def files(document, folder):
    return ProjectFiles(document, folder)


def add_circle(document):
    circle = builder_node(BuilderItem.CIRCLE, document.project.scene, 5e-6, 5e-6)
    document.apply(add_node(document.project, circle))


def recovery_files(folder):
    return sorted(path.suffix for path in (folder / "recovery").glob("*"))


# ============================================
# The File menu
# ============================================


def test_new_save_as_and_open_give_an_equal_project(files, document, tmp_path):
    files.new(new_project(1500))
    add_circle(document)
    document.set_display(replace(document.project.display, gain=3.0))
    project = document.project
    assert files.name == UNTITLED and files.path is None
    path = tmp_path / "circle.json"
    files.save(path)
    assert files.path == path and files.name == "circle.json"
    assert not document.has_unsaved_changes

    files.new(new_project(1800))
    assert files.path is None
    files.open(path)
    assert document.project == project
    assert files.path == path and not document.has_unsaved_changes


def test_saving_again_goes_to_the_same_file(files, document, tmp_path):
    path = tmp_path / "circle.json"
    files.save(path)
    add_circle(document)
    files.save()
    assert load_project(path) == document.project


def test_a_new_project_cannot_be_saved_without_a_path(files):
    with pytest.raises(ValueError, match="path"):
        files.save()


@pytest.mark.parametrize("text", ["not JSON", '{"format_version": 1}', "[]"])
def test_a_file_that_cannot_be_read_changes_nothing(files, document, tmp_path, text):
    add_circle(document)
    project, path = document.project, tmp_path / "broken.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ProjectError):
        files.open(path)
    assert document.project is project and document.has_unsaved_changes
    assert document.undo_label is not None
    assert files.path is None and files.recent == ()


def test_a_failed_save_changes_nothing(files, document, tmp_path):
    add_circle(document)
    with pytest.raises(OSError):
        files.save(tmp_path / "no such folder" / "circle.json")
    assert files.path is None and document.has_unsaved_changes and files.recent == ()


# ============================================
# Recent files and settings
# ============================================


def test_recent_files_hold_the_last_eight_without_repeats(files, folder, tmp_path):
    paths = [tmp_path / f"{index}.json" for index in range(MAXIMUM_RECENT_FILES + 2)]
    for path in paths:
        files.save(path)
    assert files.recent == tuple(reversed(paths))[:MAXIMUM_RECENT_FILES]
    files.open(paths[5])
    assert files.recent[0] == paths[5]
    assert len(set(files.recent)) == MAXIMUM_RECENT_FILES
    assert UserSettings(folder).recent_files == files.recent  # the next start sees them


def test_a_recent_file_that_is_gone_leaves_the_list(files, tmp_path):
    path = tmp_path / "gone.json"
    files.save(path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        files.open(path)
    assert files.recent == ()


def test_the_file_given_at_the_start_is_a_recent_one(document, folder):
    assert ProjectFiles(document, folder, EXAMPLE).recent == (EXAMPLE,)


@pytest.mark.parametrize("text", ["", "[1, 2]", '{"recent_files": 3}', '{"recent_files": [3]}'])
def test_damaged_settings_count_as_empty(folder, text):
    folder.mkdir()
    (folder / "settings.json").write_text(text, encoding="utf-8")
    settings = UserSettings(folder)
    assert settings.recent_files == ()
    settings.add_recent_file(EXAMPLE)
    assert settings.recent_files == (EXAMPLE,)


def test_two_copies_keep_each_others_settings(folder):
    first, second = UserSettings(folder), UserSettings(folder)
    first.write("layout", "wide")
    second.add_recent_file(EXAMPLE)
    assert first.recent_files == (EXAMPLE,) and second.read("layout") == "wide"


# ============================================
# The recovery copy
# ============================================


def test_the_recovery_copy_follows_the_edits_and_goes_when_nothing_is_unsaved(
    files, document, folder, tmp_path
):
    assert files.recovery_path is None and not folder.exists()
    add_circle(document)
    first = files.recovery_path.read_text(encoding="utf-8")
    assert json.loads(first)["file"] is None
    add_circle(document)
    assert files.recovery_path.read_text(encoding="utf-8") != first
    document.undo()
    assert files.recovery_path.read_text(encoding="utf-8") == first
    document.undo()  # back to the state that was opened: nothing to recover
    assert files.recovery_path is None and recovery_files(folder) == []
    document.redo()
    assert recovery_files(folder) == [".json", ".lock"]
    files.save(tmp_path / "saved.json")
    assert recovery_files(folder) == []


def test_a_normal_exit_and_opening_another_project_leave_no_recovery_copy(files, document, folder):
    add_circle(document)
    files.new(new_project(1800))
    assert recovery_files(folder) == []
    add_circle(document)
    files.close()
    assert recovery_files(folder) == []


def test_a_display_change_alone_writes_no_recovery_copy(files, document):
    document.set_display(replace(document.project.display, gain=2.0))
    display = replace(document.project.display, gain=4.0)
    document.apply(replace_node(document.project, DISPLAY_PATH, display))
    assert files.recovery_path is None


def test_a_folder_that_cannot_be_written_does_not_stop_the_editing(document, tmp_path):
    blocked = tmp_path / "a file, not a folder"
    blocked.write_text("", encoding="utf-8")
    files = ProjectFiles(document, blocked, EXAMPLE)
    add_circle(document)
    assert isinstance(files.recovery_error, OSError)
    assert files.recent == () and files.leftovers() == []
    files.close()


def run_process(folder, edited, ending):
    return subprocess.Popen(
        [sys.executable, "-c", CRASHING_PROCESS, str(folder), str(EXAMPLE), str(edited), ending],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )


def test_a_killed_process_leaves_a_recovery_copy_equal_to_the_edited_project(
    files, document, folder, tmp_path
):
    process = run_process(folder, tmp_path / "edited.json", "kill")
    try:
        assert process.stdout.readline().strip() == "edited"
        assert files.leftovers() == []  # it still runs: not a crash
    finally:
        process.kill()
        process.communicate()

    (leftover,) = files.leftovers()
    assert files.leftovers() == []  # held by this start: another one doesn't offer it too
    project, path = leftover.load()
    assert project == load_project(tmp_path / "edited.json")
    assert project != load_project(EXAMPLE) and path == EXAMPLE

    files.recover(leftover)
    assert document.project == project and document.has_unsaved_changes
    assert files.path == EXAMPLE
    # this process now has its own copy, and the other one is gone
    assert recovery_files(folder) == [".json", ".lock"] and files.recovery_path != leftover.path
    files.close()
    assert recovery_files(folder) == []


def test_a_process_that_exits_normally_leaves_none(files, folder, tmp_path):
    process = run_process(folder, tmp_path / "edited.json", "exit")
    process.communicate(timeout=60)
    assert process.returncode == 0
    assert files.leftovers() == [] and recovery_files(folder) == []


def crash(folder, project):
    """A recovery copy whose owner is gone."""
    copy = RecoveryCopy(folder)
    copy.write(project, None)
    copy._slot.release()  # what the operating system does when the process ends
    return copy.path


def test_a_leftover_can_be_kept_or_discarded(files, folder, document):
    path = crash(folder, document.project)
    (leftover,) = files.leftovers()
    leftover.keep()
    (leftover,) = files.leftovers()
    assert leftover.path == path
    leftover.discard()
    assert files.leftovers() == [] and recovery_files(folder) == []


def test_an_unreadable_leftover_is_set_aside(files, folder, document):
    path = crash(folder, document.project)
    path.write_text('{"file": null, "project": {"format_version": 99}}', encoding="utf-8")
    (leftover,) = files.leftovers()
    project = document.project
    with pytest.raises(ValueError):
        files.recover(leftover)
    assert document.project is project
    assert leftover.set_aside().exists()
    assert files.leftovers() == []


def test_the_recovery_copy_of_a_large_scene_is_fast(files, document):
    """It is written on the GUI thread after every Edit."""
    for _ in range(50):
        add_circle(document)
    durations = []
    for _ in range(20):
        start = time.perf_counter()
        add_circle(document)
        durations.append(time.perf_counter() - start)
    print(f"Edit with recovery copy: {sorted(durations)[10] * 1e3:.1f} ms")
    assert sorted(durations)[10] < 0.05  # [s]
