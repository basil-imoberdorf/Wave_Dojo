"""The editor window without a GPU (SPEC §6, WP2.2): panels and views, the remembered layout, the
File, Edit and View menus, the recovery copy, the Space key and the dark theme.

Offscreen, with a fake worker and fake dialogs (``gui_fakes.py``). Every window keeps its settings
in a temporary folder.
"""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_fakes import FakeDialogs, FakeWorker  # noqa: E402
from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QComboBox,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QVBoxLayout,
)

from wave_dojo.app import (  # noqa: E402
    BuilderItem,
    RecoveryCopy,
    add_node,
    builder_node,
    new_project,
)
from wave_dojo.gui.dialogs import Dialogs, RecoveryChoice, SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.gui.theme import apply_dark_theme  # noqa: E402
from wave_dojo.model.project_json import load_project, save_project  # noqa: E402
from wave_dojo.solver import Quantity  # noqa: E402

EXAMPLES = Path(__file__).parents[1] / "examples"
EXAMPLE = EXAMPLES / "prism.json"
OTHER_EXAMPLE = EXAMPLES / "double_slit.json"

SCREEN_SCENARIO = """
import json, sys
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from wave_dojo.gui.editor_window import EditorWindow
from wave_dojo.gui.theme import apply_dark_theme

application = QApplication([])
apply_dark_theme(application)
window = EditorWindow(None, Path(sys.argv[1]))
window.setWindowState(Qt.WindowState.WindowMaximized)  # as main does at the first start
window.show()
for _ in range(5):
    application.processEvents()
window.toggle_fullscreen()
for _ in range(5):
    application.processEvents()
scene = window.document.project.scene
ratio = window.devicePixelRatioF()
print(json.dumps({
    "window": window.size().toTuple(),
    "plot_widths": [view.view_box.width() * ratio for view in window.views.views],
    "scene_cells": round(scene.width / scene.cell_size),
}))
window.close()
"""

LAYOUT_SCENARIO = """
import json, sys
from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from wave_dojo.gui.editor_window import EditorWindow

def settle():
    for _ in range(5):
        application.processEvents()

def report(window):
    area = window.dockWidgetArea(window.properties_panel)
    return {
        "window": window.size().toTuple(),
        "fullscreen": window.isFullScreen(),
        "builder_visible": window.builder_panel.isVisible(),
        "properties_on_the_right": area == Qt.DockWidgetArea.RightDockWidgetArea,
        "tree_width": window.tree_panel.width(),
        "views": window.views.sizes(),
    }

application = QApplication([])
folder, state = Path(sys.argv[1]), sys.argv[2]
first = EditorWindow(None, folder)
first.show()
first.resize(1900, 1000)
settle()
first.builder_panel.close()
first.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, first.properties_panel)
first.resizeDocks([first.tree_panel], [300], Qt.Orientation.Horizontal)
settle()
first.views.setSizes([500, 300])
if state == "maximized":
    first.showMaximized()
elif state == "fullscreen":
    first.toggle_fullscreen()
settle()
before = report(first)
first.close()
second = EditorWindow(None, folder)
restored = second.restore_layout()
second.show()
settle()
after = report(second)
second.builder_panel.toggleViewAction().trigger()
brought_back = second.builder_panel.isVisible()
second.close()
print(json.dumps(
    {"before": before, "after": after, "restored": restored, "brought_back": brought_back}
))
"""

EDITING_PROCESS = """
import sys
from pathlib import Path
from PySide6.QtWidgets import QApplication
from wave_dojo.app import BuilderItem, add_node, builder_node
from wave_dojo.gui.editor_window import EditorWindow
from wave_dojo.model.project_json import load_project, save_project

folder, example, edited, ending = sys.argv[1:]
application = QApplication([])
window = EditorWindow(None, Path(folder), load_project(example), Path(example))
window.show()
application.processEvents()
document = window.document
circle = builder_node(BuilderItem.CIRCLE, document.project.scene, 5e-6, 5e-6)
document.apply(add_node(document.project, circle))
save_project(document.project, edited)
if ending == "exit":
    document.undo()  # nothing is unsaved, so closing asks nothing
    window.close()
print("edited", flush=True)
if ending == "kill":
    application.exec()
"""


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dialogs():
    return FakeDialogs()


@pytest.fixture
def make_window(application, tmp_path, dialogs):
    windows = []

    def make(path=EXAMPLE, worker=None):
        project = None if path is None else load_project(path)
        window = EditorWindow(worker, tmp_path / "user", project, path, dialogs)
        window.resize(1600, 1000)
        windows.append(window)
        return window

    yield make
    dialogs.save_choice = SaveChoice.DISCARD
    for window in windows:
        window.close()


@pytest.fixture
def window(make_window, application):
    window = make_window()
    window.show()
    settle(application)
    return window


def settle(application):
    for _ in range(5):
        application.processEvents()


def add_circle(window):
    document = window.document
    circle = builder_node(BuilderItem.CIRCLE, document.project.scene, 5e-6, 5e-6)
    document.apply(add_node(document.project, circle))


def middle_width(window):
    return window.centralWidget().width()  # [px]


# ============================================
# Panels, views and layout
# ============================================


def test_closing_a_panel_gives_its_width_to_the_views_and_the_menu_brings_it_back(
    window, application
):
    assert all(panel.isVisible() for panel in window.panels)
    before = middle_width(window)
    builder_width = window.builder_panel.width()
    window.builder_panel.close()
    settle(application)
    assert middle_width(window) >= before + builder_width
    window.tree_panel.close()  # the Properties panel takes over the left section
    height = window.properties_panel.height()
    settle(application)
    assert window.properties_panel.height() > height
    window.properties_panel.close()
    settle(application)
    assert middle_width(window) == window.width()  # the middle section fills the window
    for panel in window.panels:
        panel.toggleViewAction().trigger()
    settle(application)
    assert all(panel.isVisible() for panel in window.panels)
    assert middle_width(window) == before


def test_panels_move_between_left_and_right_but_do_not_float(window, application):
    for panel in window.panels:
        assert not panel.features() & panel.DockWidgetFeature.DockWidgetFloatable
        assert panel.isAreaAllowed(Qt.DockWidgetArea.LeftDockWidgetArea)
        assert panel.isAreaAllowed(Qt.DockWidgetArea.RightDockWidgetArea)
        assert not panel.isAreaAllowed(Qt.DockWidgetArea.TopDockWidgetArea)


@pytest.mark.parametrize("closed", [Quantity.FIELD, Quantity.INTENSITY])
def test_closing_a_view_gives_its_height_to_the_other_and_the_last_one_stays(
    window, application, closed
):
    remaining = Quantity.INTENSITY if closed is Quantity.FIELD else Quantity.FIELD
    view_of = {view.quantity: view for view in window.views.views}
    height, scale = view_of[remaining].height(), view_of[remaining].scale()
    window.view_actions[closed].trigger()
    settle(application)
    assert view_of[closed].isHidden()
    assert view_of[remaining].height() == window.views.height() > 1.9 * height
    display = window.document.project.display
    assert (display.field_view_visible, display.intensity_view_visible) == (
        remaining is Quantity.FIELD,
        remaining is Quantity.INTENSITY,
    )

    assert not window.view_actions[remaining].isEnabled()
    window.set_view_visible(remaining, False)  # refused
    settle(application)
    assert not view_of[remaining].isHidden() and window.view_actions[remaining].isChecked()
    assert window.document.project.display == display

    window.view_actions[closed].trigger()
    settle(application)
    assert view_of[remaining].height() == pytest.approx(height, abs=2)
    for view in window.views.views:
        assert view.scale() == pytest.approx(scale, rel=0.01)  # both fitted, as before
    assert not window.document.has_unsaved_changes  # a Display setting


def test_a_file_that_hides_both_views_still_shows_one(make_window, tmp_path, application):
    project = load_project(EXAMPLE)
    display = replace(project.display, field_view_visible=False, intensity_view_visible=False)
    path = tmp_path / "hidden.json"
    save_project(replace(project, display=display), path)
    window = make_window(path)
    window.show()
    settle(application)
    assert [view.quantity for view in window.views.visible_views] == [Quantity.FIELD]
    window.view_actions[Quantity.INTENSITY].trigger()
    assert len(window.views.visible_views) == 2


def test_the_zoom_stays_when_a_panel_is_closed_and_the_fitted_scene_stays_fitted(
    window, application
):
    window.views.show_area((10.0, 20.0), 0.02)  # [µm], [µm per pixel]
    window.builder_panel.close()
    settle(application)
    for view in window.views.views:
        assert view.centre() == pytest.approx((10.0, 20.0), abs=1e-6)
        assert view.scale() == pytest.approx(0.02, rel=1e-6)
    window.views.fit_scene()
    window.resize(1200, 700)
    settle(application)
    for view in window.views.views:
        assert view.scale() == pytest.approx(
            max(view.fitting_scale() for view in window.views.views), rel=1e-6
        )


def run_on_screen(folder, width, height, script, *arguments, scale=1):
    """Run a script on an offscreen screen of this size [device px] with this scaling [-], and
    return the JSON it prints last."""
    screen = {
        "name": "test",
        "x": 0,
        "y": 0,
        "width": width,
        "height": height,
        "logicalDpi": 96,
        "logicalBaseDpi": 96,
        "dpr": 1,
    }
    configuration = {
        "synchronousWindowSystemEvents": False,
        "windowFrameMargins": False,
        "screens": [screen],
    }
    (folder / "screen.json").write_text(json.dumps(configuration), encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-c", script, str(folder / "user"), *arguments],
        # a path relative to the working directory, as Qt splits the value at colons
        env=os.environ
        | {"QT_QPA_PLATFORM": "offscreen:configfile=screen.json", "QT_SCALE_FACTOR": str(scale)},
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Traceback" not in completed.stderr, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_fullscreen_on_2560_by_1440_gives_plots_1800_pixels_wide(tmp_path):
    report = run_on_screen(tmp_path, 2560, 1440, SCREEN_SCENARIO)
    assert report["window"] == [2560, 1440]
    assert report["plot_widths"] == pytest.approx([1800, 1800], abs=20)
    assert report["scene_cells"] == 1800  # the new Project: one cell per pixel
    print(report)


def test_a_new_project_counts_device_pixels_on_a_scaled_screen(tmp_path):
    report = run_on_screen(tmp_path, 3840, 2160, SCREEN_SCENARIO, scale=1.5)
    assert report["window"] == [2560, 1440]  # [logical px]
    assert report["plot_widths"] == pytest.approx([2700, 2700], abs=30)  # [device px]
    assert report["scene_cells"] == 2700
    print(report)


@pytest.mark.parametrize("state", ["normal", "maximized", "fullscreen"])
def test_the_layout_is_remembered(tmp_path, state):
    report = run_on_screen(tmp_path, 2560, 1440, LAYOUT_SCENARIO, state)
    before = report["before"]
    assert report["restored"] and report["after"] == before
    assert before["properties_on_the_right"] and not before["builder_visible"]
    assert before["tree_width"] == 300 and before["fullscreen"] is (state == "fullscreen")
    assert report["brought_back"]


def test_without_a_remembered_layout_or_with_a_damaged_one_the_default_is_used(
    make_window, application, tmp_path
):
    window = make_window()
    assert not window.restore_layout()
    settings = tmp_path / "user" / "settings.json"
    for layout in (3, {}, {"panels": "?", "window": 3}):
        settings.write_text(json.dumps({"layout": layout}), encoding="utf-8")
        assert not window.restore_layout()
    window.show()
    settle(application)
    assert all(panel.isVisible() for panel in window.panels)


def test_f11_returns_to_a_maximized_window(window, application):
    window.showMaximized()
    settle(application)
    window.toggle_fullscreen()
    settle(application)
    assert window.isFullScreen()
    window.toggle_fullscreen()
    settle(application)
    assert window.isMaximized() and not window.isFullScreen()


# ============================================
# The File menu
# ============================================


def test_new_save_as_and_open_give_an_equal_project(window, dialogs, tmp_path):
    window.file_menu.new()
    assert window.document.project == window.make_new_project()
    assert window.windowTitle().startswith("Untitled")
    add_circle(window)
    assert window.isWindowModified()
    project = window.document.project
    dialogs.path_to_save = tmp_path / "circle.json"
    assert window.file_menu.save()  # no name yet: asks for one
    assert dialogs.asked == ["save as"]
    assert window.windowTitle().startswith("circle.json") and not window.isWindowModified()

    window.file_menu.new()
    dialogs.path_to_open = tmp_path / "circle.json"
    window.file_menu.open()
    assert window.document.project == project
    assert window.windowTitle().startswith("circle.json")
    assert dialogs.errors == []


def test_cancel_in_save_changes_loses_nothing(window, dialogs, tmp_path):
    add_circle(window)
    project = window.document.project
    dialogs.path_to_open = OTHER_EXAMPLE
    for action in (
        window.file_menu.new,
        window.file_menu.open,
        lambda: window.file_menu.open_recent(OTHER_EXAMPLE),
        window.close,
    ):
        dialogs.asked.clear()
        action()
        assert dialogs.asked == ["save changes"]
        assert window.document.project is project and window.isVisible()
        assert window.files.path == EXAMPLE and window.files.recovery_path.exists()
        assert window.document.undo_label is not None


def test_cancelling_the_file_dialog_after_save_changes_loses_nothing(window, dialogs):
    window.file_menu.new()
    add_circle(window)
    project = window.document.project
    dialogs.save_choice = SaveChoice.SAVE  # then Save As is cancelled
    window.file_menu.new()
    assert window.document.project is project and window.document.has_unsaved_changes
    dialogs.save_choice = SaveChoice.DISCARD  # then Open is cancelled
    window.file_menu.open()
    assert window.document.project is project and window.document.has_unsaved_changes


def test_save_in_save_changes_saves_before_opening(window, dialogs, tmp_path):
    path = tmp_path / "copy.json"
    dialogs.path_to_save = path
    window.file_menu.save_as()
    add_circle(window)
    project = window.document.project
    dialogs.save_choice = SaveChoice.SAVE
    window.file_menu.open_recent(EXAMPLE)
    assert load_project(path) == project
    assert window.document.project == load_project(EXAMPLE)


def test_a_file_that_cannot_be_read_shows_the_message_and_keeps_the_open_project(
    window, dialogs, tmp_path
):
    project = window.document.project
    broken = tmp_path / "broken.json"
    broken.write_text('{"format_version": 1}', encoding="utf-8")
    for path, message in ((broken, "scene"), (tmp_path / "gone.json", "No such file")):
        dialogs.errors.clear()
        dialogs.path_to_open = path
        window.file_menu.open()
        assert len(dialogs.errors) == 1
        assert path.name in dialogs.errors[0] and message in dialogs.errors[0]
        assert window.document.project is project and window.files.path == EXAMPLE


def test_a_failed_save_shows_the_message(window, dialogs, tmp_path):
    dialogs.path_to_save = tmp_path / "no such folder" / "copy.json"
    assert not window.file_menu.save_as()
    assert len(dialogs.errors) == 1 and window.files.path == EXAMPLE


def test_open_recent_lists_the_files_and_opens_them(window, dialogs):
    window.file_menu.open_recent(OTHER_EXAMPLE)
    window.file_menu.recent_menu.aboutToShow.emit()
    actions = window.file_menu.recent_menu.actions()
    assert [OTHER_EXAMPLE.name in actions[0].text(), EXAMPLE.name in actions[1].text()] == [
        True,
        True,
    ]
    actions[1].trigger()
    assert window.document.project == load_project(EXAMPLE)


def test_undo_and_redo_in_the_menu(window):
    assert not window.undo_action.isEnabled() and not window.redo_action.isEnabled()
    project = window.document.project
    add_circle(window)
    assert window.undo_action.text() == "&Undo Add Circle 1"
    window.undo_action.trigger()
    assert window.document.project == project and not window.isWindowModified()
    assert not window.undo_action.isEnabled() and window.redo_action.isEnabled()
    window.redo_action.trigger()
    assert window.document.project != project


# ============================================
# The recovery copy
# ============================================


def run_editing_process(folder, edited, ending):
    return subprocess.Popen(
        [sys.executable, "-c", EDITING_PROCESS, str(folder), str(EXAMPLE), str(edited), ending],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_a_killed_window_leaves_a_recovery_copy_that_the_next_start_offers(
    make_window, dialogs, tmp_path
):
    process = run_editing_process(tmp_path / "user", tmp_path / "edited.json", "kill")
    try:
        assert process.stdout.readline().strip() == "edited", process.stderr.read()
        running = make_window(None, FakeWorker())
        running.start()  # another copy, while the first one still runs
        assert dialogs.asked == []
    finally:
        process.kill()
        process.communicate()

    dialogs.recovery_choice = RecoveryChoice.OPEN
    window = make_window(None, FakeWorker())
    window.start()
    assert dialogs.asked == [f"recovery of {EXAMPLE.name}"]
    assert window.document.project == load_project(tmp_path / "edited.json")
    assert window.isWindowModified() and window.windowTitle().startswith(EXAMPLE.name)
    assert len(window.worker.jobs) == 1  # one Precompute, of the recovered Project
    assert window.worker.jobs[0].project == window.document.project
    dialogs.save_choice = SaveChoice.DISCARD
    window.close()
    assert list((tmp_path / "user" / "recovery").iterdir()) == []


def test_a_window_closed_normally_leaves_none(tmp_path):
    process = run_editing_process(tmp_path / "user", tmp_path / "edited.json", "exit")
    output, errors = process.communicate(timeout=60)
    assert output.strip() == "edited" and "Traceback" not in errors, errors
    assert list((tmp_path / "user" / "recovery").iterdir()) == []


@pytest.mark.parametrize("choice", [RecoveryChoice.LATER, RecoveryChoice.DISCARD])
def test_declined_recovery_copies(make_window, dialogs, tmp_path, choice):
    for _ in range(2):
        copy = RecoveryCopy(tmp_path / "user")
        copy.write(new_project(1800), None)
        copy._slot.release()  # its process is gone
    dialogs.recovery_choice = choice
    window = make_window(None, FakeWorker())
    window.start()
    assert dialogs.asked == ["recovery of a new Project"] * 2
    remaining = window.files.leftovers()
    assert len(remaining) == (2 if choice is RecoveryChoice.LATER else 0)
    for leftover in remaining:
        leftover.discard()


def test_an_unreadable_recovery_copy_is_reported_once(make_window, dialogs, tmp_path):
    copy = RecoveryCopy(tmp_path / "user")
    copy.write(new_project(1800), None)
    copy.path.write_text("{}", encoding="utf-8")
    copy._slot.release()
    for _ in range(2):
        make_window(None, FakeWorker()).start()
    assert len(dialogs.errors) == 1 and dialogs.asked == []


# ============================================
# The real dialogs
# ============================================


def answer(window, ask, press):
    """Ask with a real message box and press a button in it, found by its text, or a key."""
    texts = []

    def respond():
        box = QApplication.activeModalWidget()
        assert isinstance(box, QMessageBox)
        texts.append(box.text() + box.informativeText())
        if isinstance(press, Qt.Key):
            QTest.keyClick(box, press)
        else:
            (button,) = [b for b in box.buttons() if b.text().replace("&", "") == press]
            button.click()

    QTimer.singleShot(50, respond)
    return ask(Dialogs(window)), texts[0]


@pytest.mark.parametrize(
    ("press", "expected"),
    [
        ("Save", SaveChoice.SAVE),
        ("Discard", SaveChoice.DISCARD),
        ("Cancel", SaveChoice.CANCEL),
        (Qt.Key.Key_Escape, SaveChoice.CANCEL),
        (Qt.Key.Key_Return, SaveChoice.SAVE),
    ],
)
def test_the_save_changes_dialog(window, press, expected):
    choice, text = answer(window, lambda dialogs: dialogs.save_changes("lens.json"), press)
    assert choice is expected and text == "Save changes to lens.json?"


@pytest.mark.parametrize(
    ("press", "expected"),
    [
        ("Open it", RecoveryChoice.OPEN),
        ("Delete it", RecoveryChoice.DISCARD),
        ("Ask me next time", RecoveryChoice.LATER),
        (Qt.Key.Key_Escape, RecoveryChoice.LATER),
    ],
)
def test_the_recovery_dialog(window, press, expected):
    choice, text = answer(window, lambda dialogs: dialogs.recovery("lens.json", 0.0), press)
    assert choice is expected and "lens.json" in text


# ============================================
# Precomputes
# ============================================


def test_an_old_precompute_never_shows_up_in_the_next_project(make_window, application):
    worker = FakeWorker()
    window = make_window(EXAMPLE, worker)
    window.show()
    window.start()
    window.file_menu.open_recent(OTHER_EXAMPLE)
    assert [job.project for job in worker.jobs] == [
        load_project(EXAMPLE),
        load_project(OTHER_EXAMPLE),
    ]
    worker.jobs[0].progress(5, 10)
    worker.finish(0)  # the cancelled one reports after the next has started
    settle(application)
    assert window.result is None and window.player.clock is None
    assert window.progress_bar.value() == 0
    result = worker.finish(1)
    settle(application)
    assert window.result is result and window.player.playing
    assert window.player.last_frame is not None


def test_a_frame_of_the_old_project_is_dropped(make_window, application):
    worker = FakeWorker()
    window = make_window(EXAMPLE, worker)
    window.show()
    window.start()
    worker.finish()
    settle(application)
    window.player.seek(7)  # the Frame is ready, but its signal still waits in the event loop
    window.file_menu.open_recent(OTHER_EXAMPLE)
    settle(application)
    assert window.player.last_frame is None
    assert all(view.frame_item._image is None for view in window.views.views)


def test_a_project_without_sources_is_not_precomputed(make_window, application):
    worker = FakeWorker()
    window = make_window(EXAMPLE, worker)
    window.show()
    window.start()
    cancelled = worker.cancel_count
    window.file_menu.new()
    settle(application)
    assert len(worker.jobs) == 1 and worker.cancel_count > cancelled
    assert "no Source" in window.status_label.text()
    assert not window.progress_bar.isVisible()


def test_a_failed_precompute_is_reported(make_window, application):
    worker = FakeWorker()
    window = make_window(EXAMPLE, worker)
    window.show()
    window.start()
    settle(application)
    assert window.status_label.text().startswith("Precompute:")
    worker.jobs[0].future.set_exception(MemoryError("out of GPU memory"))
    settle(application)
    assert "out of GPU memory" in window.status_label.text()
    window.close()
    assert worker.closed


def test_speed_and_gain_go_to_the_display_settings_unrounded(make_window, application):
    worker = FakeWorker()
    window = make_window(OTHER_EXAMPLE, worker)
    display = replace(window.document.project.display, playback_speed=3.3333, gain=1.05)
    window.document.set_display(display)
    assert window.document.project.display == display  # showing it has not rounded it
    window.start()
    worker.finish()
    settle(application)
    assert window.player.clock.speed == 3.3333
    window.transport.speed_box.setValue(8.0)
    window.transport.gain_slider.setValue(20)
    changed = window.document.project.display
    assert (changed.playback_speed, changed.gain) == (8.0, pytest.approx(10.0))
    assert window.player.clock.speed == 8.0
    assert not window.document.has_unsaved_changes


# ============================================
# Keyboard and theme
# ============================================


def test_space_plays_and_pauses_except_in_a_text_field(make_window, application):
    worker = FakeWorker()
    window = make_window(EXAMPLE, worker)
    combo_box = QComboBox()
    combo_box.setEditable(True)
    fields = [QLineEdit(), QPlainTextEdit(), combo_box, window.transport.speed_box]
    layout = QVBoxLayout(window.properties_panel.widget())
    for field in fields[:3]:
        layout.addWidget(field)
    window.show()
    window.activateWindow()
    window.start()
    worker.finish()
    settle(application)
    window.player.pause()

    window.views.field_view.setFocus()
    QTest.keyClick(window.views.field_view, Qt.Key.Key_Space)
    assert window.player.playing
    QTest.keyClick(window.views.field_view, Qt.Key.Key_Space)
    assert not window.player.playing

    for field in fields:
        field.setFocus()
        settle(application)
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Space)
        assert not window.player.playing, field
    assert fields[0].text() == " " and fields[1].toPlainText() == " "
    assert combo_box.currentText() == " "

    # Enter leaves the speed box, and Space plays again
    QTest.keyClick(window.transport.speed_box, Qt.Key.Key_Return)
    QTest.keyClick(QApplication.focusWidget() or window, Qt.Key.Key_Space)
    assert window.player.playing


def test_the_theme_is_dark_whatever_the_system_uses():
    """On the real platform, as the offscreen one has no colour schemes. No window appears."""
    script = (
        "import sys\n"
        "from PySide6.QtCore import Qt\n"
        "from PySide6.QtWidgets import QApplication, QMessageBox\n"
        "from wave_dojo.gui.theme import apply_dark_theme\n"
        "application = QApplication([])\n"
        "application.styleHints().setColorScheme(Qt.ColorScheme.Light)\n"
        "apply_dark_theme(application)\n"
        "palette = QMessageBox().palette()\n"
        "print(palette.window().color().lightness(), palette.base().color().lightness(),"
        " palette.windowText().color().lightness())\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        env={name: value for name, value in os.environ.items() if name != "QT_QPA_PLATFORM"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    window, base, text = map(int, completed.stdout.split())
    assert window < 64 and base < 64 and text > 192


def test_apply_dark_theme_accepts_the_running_application(application):
    apply_dark_theme(application)
    assert application.style().objectName().lower() == "fusion"
