"""File → Examples and the help window, without a GPU (SPEC §6, WP3.14)."""

import os
import re
import subprocess
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_fakes import FAKE_CALIBRATION, FakeDialogs  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    AUTOMATIC_TIME_LIMIT,
    EXAMPLES,
    BuilderItem,
    add_node,
    builder_node,
    estimate_precompute,
)
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.gui.help import HELP_FILE, help_text, section_text  # noqa: E402
from wave_dojo.model.project_json import load_project  # noqa: E402

ROOT = Path(__file__).parents[1]
# [byte] what a GPU of 8 GB leaves to the program if only the desktop uses it, too (SPEC §4.1). With
# less, the example with white light has a warning, because its seeks take longer than 0.5 s
IDLE_GPU_MEMORY_LIMIT = 6_400_000_000


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dialogs():
    return FakeDialogs()


@pytest.fixture
def window(application, tmp_path, dialogs):
    window = EditorWindow(None, tmp_path / "user", dialogs=dialogs)
    window.show()
    application.processEvents()
    yield window
    dialogs.save_choice = SaveChoice.DISCARD
    window.close()


def example_actions(window):
    return {action.text(): action for action in window.file_menu.examples_menu.actions()}


# ============================================
# File → Examples
# ============================================


def test_the_menu_lists_every_file_in_the_folder_once():
    assert sorted(example.path for example in EXAMPLES) == sorted(
        (ROOT / "examples").glob("*.json")
    )


def test_the_example_files_belong_to_the_repository():
    """Otherwise a fresh clone doesn't have them."""
    listed = subprocess.run(
        ["git", "ls-files", "examples"], cwd=ROOT, capture_output=True, text=True
    )
    if listed.returncode != 0:
        pytest.skip("not a git repository")
    assert {f"examples/{example.file_name}" for example in EXAMPLES} <= set(
        listed.stdout.splitlines()
    )


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda example: example.title)
def test_an_example_opens_without_a_file(window, dialogs, tmp_path, example):
    example_actions(window)[example.title].trigger()
    assert window.document.project == load_project(example.path)
    assert window.files.path is None and window.files.recent == ()
    assert window.windowTitle().startswith("Untitled")
    assert not window.document.has_unsaved_changes  # looking at an example asks nothing
    before = example.path.read_bytes()
    dialogs.path_to_save = tmp_path / "mine.json"
    assert window.file_menu.save()
    assert dialogs.asked == ["save as"]
    assert window.files.path == tmp_path / "mine.json" and example.path.read_bytes() == before


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda example: example.title)
def test_an_example_starts_by_itself(example):
    project = load_project(example.path)
    estimate = estimate_precompute(project, FAKE_CALIBRATION, IDLE_GPU_MEMORY_LIMIT)
    assert estimate.precompute_time < AUTOMATIC_TIME_LIMIT and estimate.warnings == ()


def test_unsaved_changes_are_asked_about_first(window, dialogs):
    document = window.document
    circle = builder_node(BuilderItem.CIRCLE, document.project.scene, 5e-6, 5e-6)
    document.apply(add_node(document.project, circle))
    project = document.project
    example_actions(window)["Prism"].trigger()
    assert dialogs.asked == ["save changes"] and document.project is project


def test_a_missing_example_shows_the_message(window, dialogs, tmp_path):
    project = window.document.project
    window.file_menu.open_example(tmp_path / "gone.json")
    assert len(dialogs.errors) == 1 and "gone.json" in dialogs.errors[0]
    assert window.document.project is project


# ============================================
# The help window
# ============================================


def test_f1_opens_the_help_and_escape_closes_it(window, application):
    assert window.help_window is None  # costs nothing until it is asked for
    QTest.keyClick(window, Qt.Key.Key_F1)
    application.processEvents()
    help_window = window.help_window
    assert help_window.isVisible()
    text = help_window.browser.toPlainText()
    for words in ("Shift while dragging", "anti-reflection coating", "flat image", "Grid cells"):
        assert words in text
    assert "**" not in text and "|" not in text  # Qt has understood the Markdown
    QTest.keyClick(help_window, Qt.Key.Key_Escape)
    assert not help_window.isVisible()
    window.activateWindow()
    application.processEvents()
    QTest.keyClick(window, Qt.Key.Key_F1)
    assert window.help_window is help_window and help_window.isVisible()
    window.close()
    assert not help_window.isVisible()


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda example: example.title)
def test_every_example_is_explained(window, example):
    assert len(section_text(example.title)) > 40
    tooltip = example_actions(window)[example.title].toolTip()
    assert "**" not in tooltip and tooltip != example.title


def test_the_shortcuts_in_the_help_exist(window):
    """Those of the menus. The others are tested where they belong."""
    menus = [action.menu() for action in window.menuBar().actions()]
    existing = {
        shortcut.toString()
        for menu in menus
        for action in menu.actions()
        for shortcut in action.shortcuts()
    }
    named = set(re.findall(r"\b(?:Ctrl\+\w+|F\d+)\b", help_text()))
    assert named and named <= existing


def test_the_readme_links_to_the_help_and_does_not_repeat_it():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert HELP_FILE.relative_to(ROOT).as_posix() in readme
    rows = {
        line for line in help_text().splitlines() if line.startswith("| ") and "---" not in line
    }
    assert not rows & set(readme.splitlines())
