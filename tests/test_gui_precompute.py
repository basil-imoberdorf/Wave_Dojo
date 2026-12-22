"""The automatic Precompute in the window (SPEC §4.1, WP2.4, WP3.5): Previews of the new waves,
Outdated Frames that are greyed out, the moment that is kept, and the controls and the status bar
that say what is going on.

Offscreen, without a GPU. The fake workers and the fake wall clock let nothing happen until a test
says so. What needs the real worker is in ``gui_scenarios.py --edits`` (test_gui_viewer.py).
"""

import os
import random
import sys
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_fakes import FakeClock, FakeDialogs, FakeWorker  # noqa: E402
from precompute_fakes import GIB, SerialWorker  # noqa: E402
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    BuilderItem,
    NodeGroup,
    NodePath,
    PrecomputePhase,
    add_node,
    builder_node,
    delete_node,
    new_project,
    precompute_controller,
    previews,
    rename_node,
    replace_node,
    simulation_inputs,
    steps_per_period,
)
from wave_dojo.gui import views as views_module  # noqa: E402
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.gui.precompute_bar import format_duration, status_texts  # noqa: E402
from wave_dojo.gui.views import OUTDATED_DELAY, OUTDATED_GREYS, greyed_out  # noqa: E402
from wave_dojo.model import FieldColormap, IntensityColormap, ScaleMode  # noqa: E402
from wave_dojo.model.project_json import load_project  # noqa: E402
from wave_dojo.model.sources import period  # noqa: E402
from wave_dojo.solver import stable_time_step  # noqa: E402

EXAMPLES = Path(__file__).parents[1] / "examples"
EXAMPLE = EXAMPLES / "prism.json"
OTHER_EXAMPLE = EXAMPLES / "double_slit.json"
SOURCE_PATH = NodePath(NodeGroup.SOURCES, 0)
SCENE_PATH = NodePath(NodeGroup.SCENE)


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_exception_in_a_slot(monkeypatch):
    """Qt prints an exception raised in a slot and carries on, so the test would pass."""
    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda *arguments: errors.append(arguments))
    yield
    assert errors == []


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def make_window(application, clock, tmp_path, monkeypatch):
    """A window whose edits settle at once and whose Outdated Frames get no time in colour, so
    that no test has to wait. The tests about that time set it themselves (``time_in_colour``).
    The waves on their way show from the start, whenever the worker draws them."""
    monkeypatch.setattr(precompute_controller, "EDIT_DELAY", 0.001)
    monkeypatch.setattr(precompute_controller, "PREVIEW_DELAY", 0.0)
    monkeypatch.setattr(previews, "PREVIEW_INTERVAL", 0.0)
    monkeypatch.setattr(views_module, "OUTDATED_DELAY", 0.0)
    windows = []

    def make(worker, project=None):
        dialogs = FakeDialogs()
        dialogs.save_choice = SaveChoice.DISCARD
        window = EditorWindow(
            worker, tmp_path / "user", project or load_project(EXAMPLE), None, dialogs
        )
        window.player._wall_clock = clock
        window.resize(1300, 800)
        window.show()
        window.start()
        settle(application)
        windows.append(window)
        return window

    yield make
    for window in windows:
        window.close()


def settle(application):
    for _ in range(5):
        application.processEvents()


def let_edits_settle(application):
    QTest.qWait(10)  # [ms]
    settle(application)


@pytest.fixture
def window(make_window, application):
    """A window that plays a finished Precompute from step 0."""
    window = make_window(FakeWorker())
    finish(window, application)
    assert window.player.playing
    return window


def finish(window, application):
    window.worker.finish()
    settle(application)


def move_source(window, distance=1e-6):  # [m]
    project = window.document.project
    source = project.scene.sources[0]
    pose = replace(source.pose, x=source.pose.x + distance)
    window.document.apply(replace_node(project, SOURCE_PATH, replace(source, pose=pose)))


def set_cells_per_wavelength(window, cells):
    project = window.document.project
    scene = replace(project.scene, cell_size=project.scene.design_wavelength / cells)
    window.document.apply(replace_node(project, SCENE_PATH, scene))


def greyed(window):
    return [view.frame_item.is_outdated for view in window.views.views]


def shown_time(window):
    """The simulated time [s] of the Frame on screen."""
    scene = window.player.run.project.scene
    return window.player.last_frame.request.step_number * stable_time_step(scene.cell_size)


# ============================================
# GREYED OUT
# ============================================


def test_an_edit_greys_out_the_frames_and_disables_playback_at_once(window, application):
    controls = (window.transport.play_button, window.transport.time_slider)
    assert greyed(window) == [False, False] and all(control.isEnabled() for control in controls)
    move_source(window)  # no event is processed in between: nothing can have been painted
    assert greyed(window) == [True, True]
    assert not any(control.isEnabled() for control in controls) and not window.player.playing
    step_number = window.player.clock.step_number
    window.views.field_view.setFocus()
    QTest.keyClick(window.views.field_view, Qt.Key.Key_Space)
    window.player.restart()
    window.player.seek(77)
    assert not window.player.playing and window.player.clock.step_number == step_number


def test_the_frames_stay_grey_until_the_first_one_of_the_new_scene_arrives(window, application):
    move_source(window)
    let_edits_settle(application)
    assert len(window.worker.jobs) == 2 and greyed(window) == [True, True]
    submit, frames = window.worker.submit, []
    window.worker.submit = lambda *arguments: frames.append(submit(*arguments)) or type(frames[0])()
    finish(window, application)
    assert window.result is not None and window.transport.play_button.isEnabled()
    assert greyed(window) == [True, True]  # still the old image
    window.worker.submit = submit
    window.player._on_frame(window.player.run, frames[0])
    assert greyed(window) == [False, False]


class TimeInColour:
    """The views' own clock, which only moves when told to, with the real OUTDATED_DELAY."""

    def __init__(self, window) -> None:
        self.window = window
        self.now = 1000.0  # [s]

    def perf_counter(self) -> float:
        return self.now

    def advance(self, duration) -> None:
        """Let time [s] pass, as the views' timer would notice it."""
        self.now += duration
        self.window.views._grey_out()


@pytest.fixture
def time_in_colour(window, monkeypatch):
    clock = TimeInColour(window)
    monkeypatch.setattr(views_module, "OUTDATED_DELAY", OUTDATED_DELAY)
    monkeypatch.setattr(views_module, "time", clock)
    return clock


@pytest.fixture
def grey_seen(window, monkeypatch):
    """A list that gets an entry whenever an image is greyed out."""
    seen = []
    for view in window.views.views:
        item = view.frame_item
        set_outdated = item.set_outdated

        def watched(outdated, set_outdated=set_outdated):
            if outdated:
                seen.append(outdated)
            set_outdated(outdated)

        monkeypatch.setattr(item, "set_outdated", watched)
    return seen


@pytest.mark.parametrize("with_preview", [True, False])
def test_there_is_no_grey_when_the_new_waves_arrive_in_time(
    window, application, time_in_colour, grey_seen, with_preview
):
    window.player.pause()
    window.player.seek(700)
    settle(application)
    move_source(window)
    assert not window.transport.play_button.isEnabled()  # as ever, from the edit on
    let_edits_settle(application)
    time_in_colour.advance(0.99 * OUTDATED_DELAY)
    assert greyed(window) == [False, False]
    if with_preview:
        window.worker.preview()
        settle(application)
        time_in_colour.advance(10.0)  # the rest of the Precompute may take as long as it likes
        assert not window.transport.play_button.isEnabled()
    finish(window, application)
    time_in_colour.advance(10.0)
    assert window.player.last_frame.request.step_number == 700
    assert grey_seen == [] and window.transport.play_button.isEnabled()


def test_waves_that_take_longer_leave_grey_frames_until_they_come(
    window, application, time_in_colour
):
    window.player.seek(700)
    settle(application)
    move_source(window)
    let_edits_settle(application)
    assert greyed(window) == [False, False]
    time_in_colour.advance(1.01 * OUTDATED_DELAY)
    assert greyed(window) == [True, True]
    window.worker.preview(300)  # on the way
    settle(application)
    assert greyed(window) == [False, False]


def test_the_views_grey_out_by_themselves_when_the_time_is_over(window, application, monkeypatch):
    """With the real timer, and a shorter time."""
    monkeypatch.setattr(views_module, "OUTDATED_DELAY", 0.05)
    move_source(window)
    assert greyed(window) == [False, False]
    for _ in range(100):
        QTest.qWait(10)  # [ms]
        if greyed(window) == [True, True]:
            break
    assert greyed(window) == [True, True]


def test_more_edits_do_not_prolong_the_time_in_colour(window, application, time_in_colour):
    """An arrow key that is held down: the waves would stay beside a Source that moves away."""
    for _ in range(4):
        move_source(window)
        time_in_colour.advance(0.24 * OUTDATED_DELAY)
        assert greyed(window) == [False, False]
    move_source(window)
    time_in_colour.advance(0.06 * OUTDATED_DELAY)
    assert greyed(window) == [True, True]
    move_source(window)  # grey stays grey, although new waves are expected once more
    assert greyed(window) == [True, True]


def test_waves_shown_in_between_start_the_time_again(window, application, time_in_colour):
    move_source(window)
    let_edits_settle(application)
    time_in_colour.advance(0.9 * OUTDATED_DELAY)
    window.worker.preview()
    settle(application)
    move_source(window)
    time_in_colour.advance(0.9 * OUTDATED_DELAY)
    assert greyed(window) == [False, False]
    time_in_colour.advance(0.2 * OUTDATED_DELAY)
    assert greyed(window) == [True, True]


def test_where_no_new_waves_will_come_it_is_grey_at_once(window, time_in_colour):
    window.set_automatic_precompute(False)
    assert greyed(window) == [False, False]
    move_source(window)
    assert greyed(window) == [True, True]
    window.document.undo()
    assert greyed(window) == [False, False]


@pytest.mark.parametrize("cells", [60, 200])  # above 10 s, more than the GPU has
def test_a_scene_beyond_the_limits_is_grey_at_once(make_window, application, monkeypatch, cells):
    window = make_window(FakeWorker(), with_source(new_project(1800)))
    finish(window, application)
    monkeypatch.setattr(views_module, "OUTDATED_DELAY", OUTDATED_DELAY)
    set_cells_per_wavelength(window, cells)
    assert greyed(window) == [True, True]


def test_after_a_failure_or_a_cancel_nothing_old_stays_in_colour(
    window, application, time_in_colour
):
    """Nor a Preview, which can't be played or zoomed without its Precompute."""
    window.player.seek(700)
    settle(application)
    move_source(window)
    let_edits_settle(application)
    window.precomputes.cancel()
    assert greyed(window) == [True, True]
    move_source(window)
    let_edits_settle(application)
    window.worker.preview()
    settle(application)
    assert greyed(window) == [False, False]
    window.worker.jobs[-1].future.set_exception(MemoryError())
    settle(application)
    assert greyed(window) == [True, True]


def test_a_hidden_view_does_not_bring_back_an_old_image_in_colour(window, application):
    view = window.views.intensity_view
    window.set_view_visible(view.quantity, False)
    move_source(window)
    let_edits_settle(application)
    finish(window, application)
    assert greyed(window) == [False, True]  # no Frame was asked for the hidden one
    window.set_view_visible(view.quantity, True)
    assert view.frame_item.is_outdated
    window.player.tick()
    settle(application)
    assert greyed(window) == [False, False]


def test_undo_brings_the_colours_and_playback_back(window, application, clock):
    clock.now += 2.0  # [s]
    window.player.tick()
    step_number = window.player.clock.step_number
    move_source(window)
    clock.now += 5.0  # [s] the moment is held
    window.document.undo()
    assert greyed(window) == [False, False]
    assert window.player.playing and window.player.clock.step_number == step_number > 0
    let_edits_settle(application)
    assert len(window.worker.jobs) == 1


def test_names_probes_and_the_gain_grey_out_nothing(window, application):
    window.document.apply(rename_node(window.document.project, SOURCE_PATH, "Lamp"))
    window.change_display(gain=2.0)
    let_edits_settle(application)
    assert greyed(window) == [False, False] and window.player.playing
    assert len(window.worker.jobs) == 1 and window.worker.cancel_count == 1  # by the start


def test_outdated_frames_follow_the_zoom_and_the_gain_in_manual_mode(window, application):
    """They are rendered from their own Scene: its A_max, not the edited one's."""
    window.set_automatic_precompute(False)
    window.player.pause()
    project = window.document.project
    source = replace(project.scene.sources[0], amplitude=5.0)
    window.document.apply(replace_node(project, SOURCE_PATH, source))
    let_edits_settle(application)
    assert len(window.worker.jobs) == 1
    window.change_display(gain=2.0)
    window.views.show_area((10.0, 20.0), 0.02)  # [µm], [µm per pixel]
    window.player.tick()
    settle(application)
    field = window.player.last_frame.request.views[0]
    assert field.value_range == (-0.5, 0.5) and field.scale_unit == 1.0
    assert (field.view[0] + field.view[2]) / 2 == pytest.approx(10e-6)
    assert greyed(window) == [True, True]


def test_the_last_source_deleted_leaves_no_waves_and_undo_brings_them_back(window, application):
    window.document.apply(delete_node(window.document.project, SOURCE_PATH))
    assert all(view.frame_item.is_empty for view in window.views.views)
    assert "no Source" in window.status_label.text()
    settle(application)
    assert all(view.frame_item.is_empty for view in window.views.views)
    window.document.undo()
    settle(application)
    assert not any(view.frame_item.is_empty for view in window.views.views)
    assert greyed(window) == [False, False] and window.player.playing


@pytest.mark.parametrize("colormap", [*FieldColormap, *IntensityColormap])
def test_a_greyed_out_image_has_no_colour_and_little_contrast(colormap):
    from wave_dojo.app import colormap_table

    image = np.asarray(colormap_table(colormap))[np.newaxis].copy()
    image[0, 0] = 0  # a transparent pixel, outside the Scene
    greyed_image = greyed_out(image)
    assert np.all(greyed_image[0, 0] == 0) and np.all(greyed_image[0, 1:, 3] == 255)
    colours = greyed_image[0, 1:, :3].astype(int)
    assert np.all(colours == colours[:, :1])
    assert OUTDATED_GREYS[0] <= colours.min() and colours.max() <= OUTDATED_GREYS[1]


def test_the_view_paints_the_grey_image_with_stripes_over_the_scene_only(window, application):
    view = window.views.field_view

    def colours_at(points):
        picture = view.plot_widget.grab().toImage()
        ratio = picture.devicePixelRatio()
        positions = [view.view_box.mapViewToScene(QPointF(*point)) for point in points]
        return [
            picture.pixelColor(round(p.x() * ratio), round(p.y() * ratio)).getRgb()[:3]
            for p in positions
        ]

    size = view.scene_rectangle.width()  # [µm]
    inside = [(size * (0.4 + 0.001 * index), size * 0.5) for index in range(100)]
    outside = [(-0.2 * size, size * 0.5)]  # the fake Frames are white there too
    window.views.show_area((size / 2, size / 2), 1.6 * view.fitting_scale())
    window.player.tick()
    settle(application)
    assert set(colours_at(inside)) == {(255, 255, 255)}
    move_source(window)
    settle(application)
    colours = colours_at(inside)
    assert all(red == green == blue for red, green, blue in colours)
    shades = {red for red, _, _ in colours}
    # between the stripes and on them
    assert max(shades) == OUTDATED_GREYS[1] and min(shades) <= OUTDATED_GREYS[1] - 40
    assert colours_at(outside) == [(OUTDATED_GREYS[1],) * 3]


# ============================================
# PREVIEWS
# ============================================


@pytest.fixture
def shown(window, monkeypatch):
    """The Frames that the views were given: (step [-], their value ranges)."""
    frames = []
    show_frame = window.views.show_frame

    def watched(frame, origin=None):
        show_frame(frame, origin)
        frames.append((frame.request.step_number, [image.value_range for image in frame.images]))

    monkeypatch.setattr(window.views, "show_frame", watched)
    return frames


def begin_again(window, application, step_number):
    """Pause at a step, edit, and let the new Precompute begin."""
    window.player.pause()
    window.player.seek(step_number)
    settle(application)
    move_source(window)
    let_edits_settle(application)
    return window.worker.jobs[-1]


def colour_bars(window):
    return [view.header.colour_bar.texts for view in window.views.views]


def test_a_zoom_the_gain_and_a_hidden_view_reach_the_running_precompute(window, application):
    job = begin_again(window, application, 700)
    before = job.previews.views
    assert len(before.at_the_moment) == 2
    window.views.show_area((10.0, 20.0), 0.02)  # [µm], [µm per pixel]
    window.change_display(gain=2.0)
    window.set_view_visible(window.views.intensity_view.quantity, False)
    QTest.qWait(40)  # [ms] the Player's own timer
    (field,) = job.previews.views.at_the_moment
    assert (field.view[0] + field.view[2]) / 2 == pytest.approx(10e-6)
    assert field.value_range == pytest.approx((-0.5, 0.5))
    assert job.previews.views.on_the_way == (field,)  # the fixed scale is the same
    window.worker.preview()
    settle(application)
    rectangle = window.views.field_view.frame_item.boundingRect()  # [µm]
    assert rectangle.center().x() == pytest.approx(10.0)


def test_the_views_are_no_longer_followed_after_the_precompute(window, application):
    job = begin_again(window, application, 700)
    window.precomputes.cancel()
    views = job.previews.views
    window.change_display(gain=2.0)
    QTest.qWait(40)  # [ms]
    assert job.previews.views is views
    assert not window.player._timer.isActive()  # there is nothing to ask for


def test_the_auto_scale_stands_still_while_the_waves_are_on_their_way(window, application, shown):
    """The fake worker's waves grow with every step, and so would the range."""
    window.change_display(scale_mode=ScaleMode.AUTO)
    begin_again(window, application, 700)
    before, bars = shown[-1][1], colour_bars(window)
    assert before == [(-7.0, 7.0), (0.0, 7.0)]
    for step_number in (12, 200, 650):
        window.worker.preview(step_number)
        settle(application)
        assert shown[-1] == (step_number, [pytest.approx(ranges) for ranges in before])
        assert colour_bars(window) == bars
    window.change_display(gain=2.0)  # it still obeys the Gain
    window.player.tick()
    window.worker.preview(660)
    settle(application)
    assert shown[-1] == (660, [pytest.approx((-3.5, 3.5)), pytest.approx((0.0, 1.75))])
    window.worker.preview()
    settle(application)
    assert shown[-1] == (700, [pytest.approx((-3.5, 3.5)), pytest.approx((0.0, 1.75))])


def test_the_scale_that_stands_still_follows_the_amplitude_of_the_sources(
    window, application, shown
):
    window.change_display(scale_mode=ScaleMode.AUTO)
    window.player.pause()
    window.player.seek(700)
    settle(application)
    project = window.document.project
    source = replace(project.scene.sources[0], amplitude=3.0)
    window.document.apply(replace_node(project, SOURCE_PATH, source))
    let_edits_settle(application)
    window.worker.preview(100)
    settle(application)
    # three times as high as before, and u² nine times
    assert shown[-1] == (100, [pytest.approx((-21.0, 21.0)), pytest.approx((0.0, 63.0))])


@pytest.mark.parametrize("playing", [True, False])
def test_playback_goes_on_from_the_moment_of_the_preview(
    window, application, clock, shown, playing
):
    window.player.seek(700)
    if not playing:
        window.player.pause()
    settle(application)
    move_source(window)
    let_edits_settle(application)
    clock.now += 3.0  # [s] the Precompute takes its time
    window.worker.preview()
    settle(application)
    assert shown[-1][0] == 700 and not window.player.playing
    finish(window, application)
    assert shown[-1][0] == 700 and window.player.playing is playing
    clock.now += 1.0  # [s]
    window.player.tick()
    settle(application)
    assert (shown[-1][0] > 700) == playing


def test_a_moment_beyond_the_new_end_shows_the_end(window, application, shown):
    """As the finished run does (SPEC §4.1)."""
    window.player.seek(window.result.last_step - 5)
    settle(application)
    project = window.document.project
    shorter = replace(project.simulation, duration=project.simulation.duration / 2)
    window.document.apply(replace_node(project, NodePath(NodeGroup.SIMULATION), shorter))
    let_edits_settle(application)
    window.worker.preview()
    settle(application)
    preview_step = shown[-1][0]
    finish(window, application)
    assert preview_step == window.result.last_step == window.player.clock.step_number


def test_on_another_grid_the_preview_shows_the_same_time(window, application, shown):
    window.player.pause()
    window.player.seek(700)
    settle(application)
    before = shown_time(window)  # [s]
    set_cells_per_wavelength(window, 17)
    let_edits_settle(application)
    window.worker.preview()
    settle(application)
    time_step = stable_time_step(window.document.project.scene.cell_size)  # [s] of the new grid
    assert shown[-1][0] * time_step == pytest.approx(before, abs=time_step)
    finish(window, application)
    assert shown[-1][0] == shown[-2][0]


def test_the_button_on_a_part_that_plays_previews_the_moment_it_was_at(
    make_window, application, clock
):
    """There was no edit that would have held the playback."""
    window = make_window(SerialWorker(pieces=4))
    worker = window.worker
    for _ in range(3):
        worker.work()
    window.precomputes.cancel()
    while worker.work():
        settle(application)
    assert window.player.playing and not window.result.completed
    clock.now += 3.0  # [s] of playback
    step_number = window.player.clock.step_number
    assert step_number > 0
    window.precomputes.precompute_now()
    moment = worker.jobs[-1].previews.moment  # [s]
    assert moment == window.player._held.time and window.player._held.playing
    time_step = stable_time_step(window.document.project.scene.cell_size)  # [s]
    assert round(moment / time_step) == step_number
    while worker.work():
        settle(application)
    assert window.player.playing and window.player.clock.step_number == step_number


# ============================================
# THE MOMENT
# ============================================


@pytest.mark.parametrize("playing", [True, False])
@pytest.mark.parametrize("cells_per_wavelength", [10, 13, 7.3])
def test_after_an_edit_the_views_show_the_same_moment_again(
    make_window, application, clock, playing, cells_per_wavelength
):
    window = make_window(FakeWorker(), with_source(new_project(1800)))
    finish(window, application)
    wave_period = period(window.document.project.scene.design_wavelength)  # [s]
    window.player.seek(round(100 * steps_per_period(window.document.project)))
    if not playing:
        window.player.pause()
    settle(application)
    before = shown_time(window)  # [s]
    assert before == pytest.approx(100 * wave_period, rel=1e-3, abs=0)

    if cells_per_wavelength == 10:
        move_source(window)
    else:
        set_cells_per_wavelength(window, cells_per_wavelength)
    clock.now += 3.0  # [s] the Precompute takes its time
    let_edits_settle(application)
    assert window.transport.time_slider.value() > 0 and window.player.last_frame is None
    finish(window, application)
    time_step = stable_time_step(window.document.project.scene.cell_size)  # [s] of the new grid
    assert shown_time(window) == pytest.approx(before, abs=time_step)
    assert window.transport.time_slider.value() == window.player.last_frame.request.step_number
    assert window.player.playing is playing


def test_a_shorter_run_shows_its_end_and_stays_there(window, application, clock):
    window.player.seek(window.result.last_step - 5)
    project = window.document.project
    shorter = replace(project.simulation, duration=project.simulation.duration / 2)
    window.document.apply(replace_node(project, NodePath(NodeGroup.SIMULATION), shorter))
    let_edits_settle(application)
    finish(window, application)
    clock.now += 1.0  # [s]
    window.player.tick()
    assert window.player.clock.step_number == window.result.last_step and not window.player.playing


def test_an_edit_while_the_time_slider_is_dragged_goes_on_playing_from_there(window, application):
    slider = window.transport.time_slider
    slider.setSliderDown(True)
    slider.setSliderPosition(500)
    assert not window.player.playing
    move_source(window)
    assert not slider.isSliderDown()
    let_edits_settle(application)
    finish(window, application)
    assert window.player.playing and window.player.clock.step_number == 500


def test_open_starts_at_the_beginning_and_plays(window, application):
    window.player.seek(900)
    window.player.pause()
    window.file_menu.open_recent(OTHER_EXAMPLE)
    assert all(view.frame_item.is_empty for view in window.views.views)
    finish(window, application)
    assert window.player.playing and window.player.clock.step_number == 0


def test_the_first_source_in_a_new_project_starts_to_play(make_window, application):
    window = make_window(FakeWorker(), new_project(1800))
    assert window.worker.jobs == []
    project = with_source(window.document.project)
    window.document.apply(replace_node(project, SCENE_PATH, project.scene))
    let_edits_settle(application)
    finish(window, application)
    assert window.player.playing and greyed(window) == [False, False]


def with_source(project):
    scene = project.scene
    source = builder_node(BuilderItem.LINE_SOURCE, scene, 5e-6, scene.height / 2)
    return add_node(project, source).project


# ============================================
# CONTROLS AND STATUS BAR
# ============================================


def test_cancel_halfway_plays_the_first_half(make_window, application):
    window = make_window(SerialWorker(pieces=4))
    bar, worker = window.precompute_bar, window.worker
    assert bar.progress_bar.isVisible() and bar.cancel_button.isVisible()
    for _ in range(3):
        worker.work()
    settle(application)
    assert bar.progress_bar.value() == pytest.approx(bar.progress_bar.maximum() / 2, abs=1)
    QTest.mouseClick(bar.cancel_button, Qt.MouseButton.LeftButton)
    assert not bar.cancel_button.isEnabled() and "Cancelling" in window.status_label.text()
    while worker.work():
        settle(application)
    total_steps = worker.jobs[0].future.result().total_steps
    assert window.transport.time_slider.maximum() == pytest.approx(total_steps / 2, abs=1)
    assert window.player.playing and window.player.clock.last_step == window.result.last_step
    assert "cancelled at 50%" in window.status_label.text()
    assert not bar.cancel_button.isVisible() and bar.precompute_button.isEnabled()
    QTest.mouseClick(bar.precompute_button, Qt.MouseButton.LeftButton)
    while worker.work():
        settle(application)
    assert window.result.completed and not bar.precompute_button.isEnabled()


def test_the_automatic_toggle_is_an_edit_that_leaves_the_selection_alone(window, application):
    bar = window.precompute_bar
    window.document.select(SOURCE_PATH)
    assert bar.automatic_button.isChecked()
    bar.automatic_button.click()
    assert not window.document.project.simulation.auto_precompute
    assert window.document.selection == SOURCE_PATH and window.isWindowModified()
    assert window.undo_action.text().endswith("Switch automatic Precompute off")
    move_source(window)
    let_edits_settle(application)
    assert len(window.worker.jobs) == 1 and "Press Precompute" in window.status_label.text()
    window.document.undo()
    window.document.undo()
    assert bar.automatic_button.isChecked()
    settle(application)
    assert window.player.playing


def test_a_click_on_the_controls_leaves_the_keyboard_with_the_view(window, application):
    window.activateWindow()
    window.views.field_view.setFocus()
    focused = QApplication.focusWidget()
    QTest.mouseClick(window.precompute_bar.automatic_button, Qt.MouseButton.LeftButton)
    assert QApplication.focusWidget() is focused


def test_a_refused_scene_is_told_with_both_numbers(window, application):
    window.document.apply(
        replace_node(
            window.document.project, SCENE_PATH, with_source(new_project(1800)).scene, "Change"
        )
    )
    set_cells_per_wavelength(window, 200)
    let_edits_settle(application)
    text = window.status_label.text()
    assert "needs 10.5 GiB of GPU memory" in text and "can have 4.0 GiB" in text
    assert greyed(window) == [True, True] and len(window.worker.jobs) == 1
    set_cells_per_wavelength(window, 10)
    let_edits_settle(application)
    finish(window, application)
    assert window.player.playing and greyed(window) == [False, False]


def test_a_long_precompute_is_announced_with_its_time(window, application):
    scene = with_source(new_project(1800)).scene
    window.document.apply(replace_node(window.document.project, SCENE_PATH, scene))
    set_cells_per_wavelength(window, 60)
    let_edits_settle(application)
    seconds = round(window.precomputes.estimate().precompute_time)  # [s]
    assert f"takes about {seconds} s. Above 10 s" in window.status_label.text() and seconds > 10
    assert window.precompute_bar.precompute_button.isEnabled() and len(window.worker.jobs) == 1


def test_a_source_with_a_short_wavelength_says_why_it_isnt_precomputed(window, application):
    """It makes the cells smaller: half the wavelength takes 4 times the memory (SPEC §4.1)."""
    project = with_source(new_project(1800))
    window.document.apply(replace_node(window.document.project, SCENE_PATH, project.scene))
    source = project.scene.sources[0]

    def status_at(wavelength):
        changed = replace(source, wavelength=wavelength)
        window.document.apply(replace_node(window.document.project, SOURCE_PATH, changed))
        let_edits_settle(application)
        return window.status_label.text()

    assert "Above 10 s it doesn't start by itself" in status_at(90e-9)
    text = status_at(27.5e-9)
    assert "needs 10.5 GiB of GPU memory" in text and "longer wavelengths" in text
    window.document.undo()
    window.document.undo()
    assert window.document.project.scene.cell_size == project.scene.cell_size


def test_after_a_failure_the_status_bar_says_why_and_editing_goes_on(window, application):
    move_source(window)
    let_edits_settle(application)
    window.worker.jobs[-1].future.set_exception(MemoryError())
    settle(application)
    assert window.status_label.text() == "Precompute failed: MemoryError"
    assert greyed(window) == [True, True]
    window.document.undo()
    let_edits_settle(application)
    finish(window, application)
    assert window.player.playing and greyed(window) == [False, False]


def test_every_phase_has_a_sentence(window):
    for phase in PrecomputePhase:
        window.precomputes.phase = phase
        window.precomputes.gpu_memory_shortage = precompute_controller.NotEnoughGpuMemoryError(
            2 * GIB, GIB
        )
        texts = status_texts(window.precomputes)
        assert (phase is PrecomputePhase.IDLE) == (texts == []), phase


@pytest.mark.parametrize(
    ("duration", "text"),
    [(0.584, "0.6 s"), (9.96, "10 s"), (42.4, "42 s"), (292, "5 min"), (9000, "2.5 h")],
)
def test_durations_are_short(duration, text):
    assert format_duration(duration) == text


# ============================================
# LATE FRAMES AND CLOSING
# ============================================


def test_a_late_frame_of_the_run_before_is_dropped_and_asked_for_again(window, application):
    """Both runs ask for the same step and the same area, so only the run tells them apart."""
    player, worker = window.player, window.worker
    player.pause()
    settle(application)
    old_run, submit = player.run, player._submit
    futures = []
    player._submit = lambda request: futures.append((request, Future())) or futures[-1][1]
    player.seek(500)  # its Frame is on the way
    assert len(futures) == 1
    move_source(window)
    let_edits_settle(application)
    worker.finish()  # the new Precompute, whose moment is step 500 as well
    settle(application)
    assert player.run is not old_run and player.enabled and all(greyed(window))
    request, late = futures[0]
    late.set_result(submit(request).result())
    settle(application)
    assert all(greyed(window)) and player.last_frame is None
    player.tick()
    assert len(futures) == 2 and futures[1][0] == request
    futures[1][1].set_result(submit(request).result())
    settle(application)
    assert not any(greyed(window)) and player.last_frame is not None


@pytest.mark.parametrize("moment", ["settling", "running", "cancelling", "waiting", "calibrating"])
def test_closing_at_any_moment_starts_nothing_and_raises_nothing(make_window, application, moment):
    worker = SerialWorker(pieces=2)
    window = make_window(worker)
    controller = window.precomputes
    if moment != "calibrating":
        while controller.current_run is None:
            assert worker.work()
            settle(application)
        move_source(window)
        assert controller.phase is PrecomputePhase.SETTLING
    if moment in ("running", "cancelling"):
        let_edits_settle(application)
        assert controller.phase is PrecomputePhase.RUNNING
        worker.work()
    if moment == "cancelling":
        controller.cancel()
    if moment == "waiting":  # an edit during a Precompute that hasn't stopped yet
        let_edits_settle(application)
        move_source(window)
        let_edits_settle(application)
    count = len(worker.jobs)
    assert window.close()
    let_edits_settle(application)
    while worker.work():
        settle(application)
    let_edits_settle(application)
    assert len(worker.jobs) == count


# ============================================
# ANY ORDER OF EVENTS
# ============================================


@pytest.mark.parametrize("time_in_colour", [0.0, 1e5])  # [s] none, or as long as it takes
def test_no_frame_of_another_scene_is_ever_shown_in_colour(
    make_window, application, clock, monkeypatch, time_in_colour
):
    """The fake worker writes into every Frame and Preview which Precompute it rendered it from, at
    the moment it renders. Whatever the views then hold is compared with the document.

    With time in colour, an image of another Scene may keep its colours while new waves are
    expected, but it must have been in colour before the edit, and none may arrive like that."""
    base = with_source(new_project(1800))
    scene = base.scene
    scenes = [
        scene,
        replace(scene, cell_size=scene.design_wavelength / 12),
        replace(scene, width=scene.width / 2),
        replace(scene, sources=()),
        replace(scene, cell_size=scene.design_wavelength / 50),  # above 10 s
    ]
    worker = SerialWorker(pieces=2)
    window = make_window(worker, base)
    monkeypatch.setattr(views_module, "OUTDATED_DELAY", time_in_colour)
    window.resize(900, 500)
    document, controller, player = window.document, window.precomputes, window.player
    random_source = random.Random(4)
    coloured = grey = left_in_colour = previews_shown = 0
    show_preview = player.show_preview

    def count_previews(frame, origin):
        nonlocal previews_shown
        previews_shown += 1
        show_preview(frame, origin)

    player.show_preview = count_previews
    # per view the Precompute of its image, if it is in colour and was the present Scene's once
    known = {}

    def set_scene():
        document.apply(replace_node(document.project, SCENE_PATH, random_source.choice(scenes)))

    def rename():
        if document.project.scene.sources:
            document.apply(
                rename_node(document.project, SOURCE_PATH, random_source.choice(["Lamp", ""]))
            )

    def open_project():
        document.open(replace(base, scene=random_source.choice(scenes)))

    def pass_time():
        clock.now += 0.1  # [s] of playback
        QTest.qWait(3)  # [ms] the Frame timer and the delay after an edit

    def hide_or_show():
        view = random_source.choice(window.views.views)
        window.set_view_visible(view.quantity, view.isHidden())

    events = {
        set_scene: 5,
        document.undo: 5,
        document.redo: 3,
        rename: 1,
        open_project: 1,
        hide_or_show: 1,
        lambda: window.change_display(gain=random_source.choice([1.0, 2.0])): 2,
        lambda: window.set_automatic_precompute(not document.project.simulation.auto_precompute): 1,
        controller.precompute_now: 3,
        controller.cancel: 2,
        player.toggle_play: 1,
        lambda: player.seek(random_source.randrange(5000)): 3,
        player.tick: 8,
        worker.work: 14,
        application.processEvents: 14,
        pass_time: 3,
    }
    for number in range(6000):
        event = random_source.choices(list(events), list(events.values()))[0]
        event()
        inputs = simulation_inputs(document.project)
        for view in window.views.views:
            if view.frame_item.is_empty:
                continue
            job = worker.job_of(view.frame_item._buffer)
            is_present = simulation_inputs(job.project) == inputs
            if view.frame_item.is_outdated:
                grey += 1
                known.pop(view, None)
            elif is_present:
                coloured += 1
                known[view] = job
            else:
                left_in_colour += 1
                assert time_in_colour > 0, (number, event)
                assert known.get(view) is job, (number, event)
                assert controller.waves_expected, (number, event)
        assert player.enabled == (controller.current_run is not None)
        assert window.transport.play_button.isEnabled() == player.enabled
    print(
        f"{len(worker.jobs)} Precomputes, {previews_shown} Previews, images in colour {coloured}, "
        f"left in colour {left_in_colour}, greyed out {grey}"
    )
    assert coloured > 300 and grey > 300 and previews_shown > 50
    assert (left_in_colour > 100) == (time_in_colour > 0)
