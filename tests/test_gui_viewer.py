"""The Field view and Intensity view: drawing, view geometry and linked zoom, the command line,
and the acceptance criteria of playback and of the waves that follow an edit, measured on the real
window (WP1.10, WP2.2, WP3.5).

Qt runs on its offscreen platform, so no window appears. The views need no GPU. What needs the
worker thread runs in a fresh process (``gui_scenarios.py``).
"""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, QRectF  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import value_range_of  # noqa: E402
from wave_dojo.app.number_text import MICROMETRE  # noqa: E402
from wave_dojo.gui.main import main  # noqa: E402
from wave_dojo.gui.node_dragging import NodeDragging  # noqa: E402
from wave_dojo.gui.overlays import SceneOverlays  # noqa: E402
from wave_dojo.gui.scene_plot import BACKGROUND  # noqa: E402
from wave_dojo.gui.views import LinkedViews, WaveView  # noqa: E402
from wave_dojo.model import (  # noqa: E402
    SPECTRUM,
    BasicShape,
    DiffractionGrating,
    FieldColormap,
    Pose,
    Project,
    ReflectiveMaterial,
    ScaleMode,
    Scene,
    SimulationSettings,
)
from wave_dojo.model.project_json import load_project, save_project  # noqa: E402
from wave_dojo.solver import Quantity  # noqa: E402

ROOT = Path(__file__).parents[1]
SCENARIOS = Path(__file__).with_name("gui_scenarios.py")
SCENE_SIZE = (40e-6, 20e-6)  # [m]


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def view(application):
    scene = Scene(
        width=SCENE_SIZE[0], height=SCENE_SIZE[1], cell_size=50e-9, design_wavelength=1e-6
    )
    project = Project(scene=scene, simulation=SimulationSettings(duration=1e-13))
    overlays = SceneOverlays(project)
    dragging = NodeDragging(project, overlays)
    view = WaveView(Quantity.FIELD, SCENE_SIZE, scene.cell_size, overlays, dragging)
    view.resize(600, 400)
    view.show()
    application.processEvents()
    view.fit_scene()
    application.processEvents()
    yield view
    view.close()


def test_a_frame_is_drawn_with_row_zero_at_the_bottom(view, application):
    image = np.zeros((20, 40, 4), dtype=np.uint8)
    image[:10] = (255, 0, 0, 255)  # rows 0–9: the lower half of the Scene, red
    image[10:] = (0, 0, 255, 255)  # upper half, blue
    view.frame_item.set_frame(image, QRectF(0.0, 0.0, 40.0, 20.0))  # [µm] the whole Scene
    application.processEvents()
    picture = view.plot_widget.grab().toImage()
    lower = view.view_box.mapViewToScene(QPointF(20.0, 5.0))
    upper = view.view_box.mapViewToScene(QPointF(20.0, 15.0))
    ratio = picture.devicePixelRatio()

    def colour(point):
        pixel = picture.pixelColor(round(point.x() * ratio), round(point.y() * ratio))
        return (pixel.red(), pixel.green(), pixel.blue())

    assert colour(lower) == (255, 0, 0)
    assert colour(upper) == (0, 0, 255)


def test_the_ground_around_the_scene_stays_even_when_the_view_changes(view, application):
    """The view doesn't paint the ground where the waves cover it. If Qt kept that ground, as
    pyqtgraph asks it to, a hole would stay there after a resize followed by a zoom (WP4.8)."""
    pixels = np.full((20, 40, 4), 255, dtype=np.uint8)
    whole_scene = QRectF(0.0, 0.0, 40.0, 20.0)  # [µm]
    view.frame_item.scene_rectangle = whole_scene
    view.frame_item.set_frame(pixels, whole_scene)
    application.processEvents()
    view.resize(640, 420)
    application.processEvents()
    view.show_area((20.0, 10.0), 4 * view.scale())  # the Scene is a quarter as large now
    application.processEvents()
    picture = view.plot_widget.grab().toImage()
    ratio = picture.devicePixelRatio()
    for x, y in ((-10.0, 10.0), (50.0, 10.0), (20.0, 25.0), (20.0, -5.0)):  # [µm] beside the Scene
        point = view.view_box.mapViewToScene(QPointF(x, y))
        colour = picture.pixelColor(round(point.x() * ratio), round(point.y() * ratio))
        assert colour.name() == BACKGROUND, (x, y)


def test_the_view_request_covers_the_view_on_screen_in_device_pixels(view):
    project = load_project(ROOT / "examples/prism.json")
    request = view.view_request(project)
    (x_min, x_max), (y_min, y_max) = view.view_box.viewRange()  # [µm]
    assert request.view == pytest.approx(
        (x_min * MICROMETRE, y_min * MICROMETRE, x_max * MICROMETRE, y_max * MICROMETRE)
    )
    ratio = view.devicePixelRatioF()
    assert request.output_size == (
        round(view.view_box.width() * ratio),
        round(view.view_box.height() * ratio),
    )
    # the whole Scene fits after fit_scene, and the aspect ratio is 1
    assert x_min <= 0.0 and x_max >= 40.0 and y_min <= 0.0 and y_max >= 20.0
    width, height = request.output_size
    assert (x_max - x_min) / width == pytest.approx((y_max - y_min) / height, rel=0.01)
    assert request.quantity is Quantity.FIELD and request.value_range == (-1.0, 1.0)


@pytest.fixture
def linked_views(application):
    """Shows an example Project at a fixed size. Call it with the example's file name."""
    shown = []

    def show(name):
        views = LinkedViews(load_project(ROOT / "examples" / name))
        views.resize(900, 1000)
        views.show()
        application.processEvents()
        shown.append(views)
        return views

    yield show
    for views in shown:
        views.close()


def test_the_views_honour_the_display_settings_of_the_project_file(linked_views):
    project = load_project(ROOT / "examples/double_slit.json")
    assert project.display.gain == 3.0
    linked = linked_views("double_slit.json")
    field, intensity = linked.frame_request(0).views
    assert field.value_range == pytest.approx((-1 / 3, 1 / 3))
    assert intensity.value_range == pytest.approx((0.0, 1 / 9))

    display = replace(
        project.display,
        field_colormap=FieldColormap.RED_WHITE_BLUE,
        intensity_gain=2.0,
        intensity_scale_mode=ScaleMode.AUTO,
    )
    project = replace(project, display=display)
    linked.show_project(project)
    field, intensity = linked.frame_request(0).views
    assert field.value_range == pytest.approx((-1 / 3, 1 / 3))
    assert field.colormap is FieldColormap.RED_WHITE_BLUE
    assert intensity.value_range == value_range_of(project, Quantity.INTENSITY)
    assert intensity.value_range.divisor == 4.0


def test_zooming_one_view_gives_the_other_the_same_centre_and_scale(linked_views, application):
    linked = linked_views("prism.json")
    linked.field_view.show_area((10.0, 20.0), 0.02)  # [µm], [µm per pixel]
    application.processEvents()
    for view in linked.views:
        assert view.centre() == pytest.approx((10.0, 20.0), abs=1e-6)
        assert view.scale() == pytest.approx(0.02, rel=1e-6)
    linked.intensity_view.view_box.scaleBy((0.5, 0.5))  # zoom in on the other view
    application.processEvents()
    zoomed = linked.intensity_view.scale()  # [µm per pixel]
    assert zoomed < 0.015
    assert linked.field_view.scale() == pytest.approx(zoomed, rel=1e-6)
    assert linked.field_view.centre() == pytest.approx(linked.intensity_view.centre())


def test_the_command_line_reports_a_missing_file(capsys):
    assert main([str(ROOT / "no_such_project.json")]) == 2
    assert "cannot open" in capsys.readouterr().err


def run_scenario(*arguments):
    """Run gui_scenarios.py offscreen and return its report."""
    completed = subprocess.run(
        [sys.executable, str(SCENARIOS), "--offscreen", *arguments],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr
    # Qt prints exceptions raised in slots and carries on: none may occur
    assert "Traceback" not in completed.stderr, completed.stderr
    assert "CUDA_ERROR" not in completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["status"] == "ok", report
    print(json.dumps(report, indent=1))
    return report


def test_the_application_starts_without_a_file_and_opens_and_plays_every_example():
    """The command line as the user runs it, up to the normal exit."""
    report = run_scenario("--application")
    assert report["starts_with"] == ["Untitled", 0]  # its name and number of Sources
    names = {path.name for path in (ROOT / "examples").glob("*.json")}
    assert set(report["examples"]) == names and len(names) == 9
    for name, example in report["examples"].items():
        assert example["steps_played"] > 0, name
        for click in example["clicks"]:
            assert abs(click["clock_step"] - click["expected_step"]) <= 1, (name, click)
            assert click["state_kept"], (name, click)
            if not click["playing"]:
                assert click["frame_step"] == click["clock_step"], (name, click)
            else:  # the first new Frame shows the clicked moment, or just after it
                assert 0 <= click["frame_step"] - click["clock_step"] <= click["steps_since"] + 1
    assert report["exit_code"] == 0
    assert report["recovery_files"] == [] and len(report["recent_files"]) == 8  # the last ones


def test_a_new_machine_is_measured_first_and_the_status_bar_says_so():
    report = run_scenario("--new-machine")
    assert report["first_status"].startswith("Measuring this machine's speed first")
    assert report["precomputes"] == 1 and report["calibration_saved"]


def test_previews_show_what_the_finished_precompute_shows():
    """With the real worker: on the same grid, on another one, and after a zoom."""
    report = run_scenario("--previews")
    comparisons = report["comparisons"]
    assert len(comparisons) == 3 and all(comparison["identical"] for comparison in comparisons)
    # whether the zoom is still drawn during the Precompute depends on when it came
    assert all(comparison["previews"] == 1 for comparison in comparisons if not comparison["zoom"])
    assert all(comparison["moment"] == pytest.approx(0.4, abs=1e-3) for comparison in comparisons)


@pytest.mark.performance
@pytest.mark.parametrize(
    ("example", "limits"),
    [
        ("plano_convex_lens.json", {"0.05": 0.12, "0.9": 0.2}),
        ("plano_convex_lens_2048.json", {"0.05": 0.17, "0.9": 0.65}),
    ],
)
def test_the_waves_follow_an_edit_at_once(example, limits):
    """WP3.5's acceptance at 1024² and 2048², offscreen: edits in quick succession, with the moment
    on screen early and late in the run. limits: playhead [-] → time [s] until both views have
    painted the new waves at that moment."""
    report = run_scenario("--follow", "--project", str(ROOT / "examples" / example))
    assert report["false_pictures"] == []
    for playhead, limit in limits.items():
        series = report["series"][playhead]
        assert series["moment_painted_median"] < limit
        assert series["longest_stall_max"] < 0.05  # [s]
        for edit in series["edits"]:
            assert edit["started"] == 1
            assert not edit["grey"] or edit["first_new_waves"] > 0.2  # [s]


def in_three_colours(tmp_path) -> str:
    """The path of the Lens example at 2048² in red, green and blue light."""
    from test_app_simulation import in_colours

    path = tmp_path / "three_colours.json"
    save_project(
        in_colours(load_project(ROOT / "examples" / "plano_convex_lens_2048.json"), 3), path
    )
    return str(path)


@pytest.mark.performance
def test_three_wavelengths_play_at_60_frames_per_second_also_under_a_drag(tmp_path):
    """WP4.4b's acceptance at 2048², offscreen: both views show the sum of three waves, while the
    Lens is dragged by a mouse that reports 125 times per second."""
    report = run_scenario(
        "--project", in_three_colours(tmp_path), "--play-seconds", "3", "--drag", "8"
    )
    assert report["drag_left_the_project"] and report["drag_move_rate"] > 100
    assert report["frame_rate"] >= 57.0
    assert report["frame_interval_95th_percentile"] < 0.025  # [s] evenly, not in bursts
    assert report["playback_speed"] == pytest.approx(report["set_speed"], rel=0.03)


@pytest.mark.performance
def test_three_waves_follow_an_edit(tmp_path):
    """The first new waves show after 0.2 s as with one wavelength, and the moment itself after the
    time that three runs take to reach it."""
    report = run_scenario("--follow", "--project", in_three_colours(tmp_path), "--repeats", "5")
    assert report["false_pictures"] == []
    for series in report["series"].values():
        assert series["longest_stall_max"] < 0.05  # [s]
        for edit in series["edits"]:
            assert edit["started"] == 1 and edit["first_new_waves"] < 0.4  # [s]
    assert report["series"]["0.9"]["moment_painted_median"] < 3 * 0.65  # [s]


@pytest.mark.performance
def test_the_window_does_not_stall_when_an_edit_changes_the_grid():
    project = str(ROOT / "examples" / "plano_convex_lens_2048.json")
    report = run_scenario("--follow", "--resize", "--project", project, "--repeats", "6")
    for series in report["series"].values():
        assert series["longest_stall_max"] < 0.05  # [s]


@pytest.mark.performance
def test_edits_in_quick_succession_leave_the_last_waves_and_nothing_else():
    """WP3.5's acceptance at 2048²: nothing piles up on the worker or in the GPU's memory."""
    project = str(ROOT / "examples" / "plano_convex_lens_2048.json")
    report = run_scenario("--quick-edits", "--project", project)
    assert report["false_pictures"] == []
    for name, edits in (("ten_edits_100_ms_apart", 10), ("many_edits_that_cancel", 61)):
        series = report[name]
        assert series["started"] >= edits / 2 and series["last_shown_is_the_last_edit"]
        assert series["longest_queue"] <= 3  # [-] cancelled ones that wait, and the newest
        assert abs(series["memory_change"]) < 16 * 2**20  # [byte]
        assert series["longest_stall"] < 0.05  # [s]


@pytest.mark.performance
@pytest.mark.parametrize(("spacing", "slit_count"), [(1.6e-6, 100), (6e-6, 6)])
def test_dragging_a_grating_with_its_rays_keeps_60_frames_per_second(tmp_path, spacing, slit_count):
    """The same with a tilted Diffraction grating instead of the Lens (WP4.2): one with many bars,
    and one with 10 orders on each side, whose 42 rays go to the border of the Scene."""
    project = load_project(ROOT / "examples" / "plano_convex_lens_2048.json")
    scene = project.scene
    grating = BasicShape(
        pose=Pose(0.45 * scene.width, 0.5 * scene.height, 1.2),  # most bars are in the view
        geometry=DiffractionGrating(
            spacing=spacing, slit_width=spacing / 2, slit_count=slit_count, thickness=0.55e-6
        ),
        material=ReflectiveMaterial(),
    )
    path = tmp_path / "grating.json"
    save_project(replace(project, scene=replace(scene, optical_elements=(grating,))), path)
    report = run_scenario("--project", str(path), "--play-seconds", "3", "--drag", "8")
    assert report["drag_left_the_project"] and report["drag_move_rate"] > 50
    assert report["frame_rate"] >= 57.0
    assert report["frame_interval_95th_percentile"] < 0.025  # [s] evenly, not in bursts
    assert report["playback_speed"] == pytest.approx(report["set_speed"], rel=0.03)


@pytest.mark.performance
@pytest.mark.parametrize("element", ["grating", "lens"])
def test_dragging_with_the_marks_of_three_wavelengths_keeps_60_frames_per_second(tmp_path, element):
    """WP4.7's acceptance at 2048² with white light: a tilted grating with 100 slits and the rays of
    every wavelength, or a Lens with a crosshair for each. Both views are in colour."""
    project = load_project(ROOT / "examples" / "plano_convex_lens_2048.json")
    scene = project.scene
    (source,) = scene.sources
    scene = replace(scene, sources=(replace(source, wavelength=SPECTRUM),))
    if element == "grating":
        grating = BasicShape(
            pose=Pose(0.45 * scene.width, 0.5 * scene.height, 1.2),
            geometry=DiffractionGrating(
                spacing=1.6e-6, slit_width=0.8e-6, slit_count=100, thickness=0.55e-6
            ),
            material=ReflectiveMaterial(),
        )
        scene = replace(scene, optical_elements=(grating,))
    path = tmp_path / "white.json"
    save_project(replace(project, scene=scene), path)
    report = run_scenario("--project", str(path), "--play-seconds", "3", "--drag", "8")
    assert report["drag_left_the_project"] and report["drag_move_rate"] > 50
    assert report["frame_rate"] >= 57.0
    assert report["frame_interval_95th_percentile"] < 0.025  # [s]


@pytest.mark.performance
@pytest.mark.parametrize("reshape", [(), ("--reshape", "radius_1")])
def test_dragging_a_node_over_a_playing_scene_keeps_60_frames_per_second(reshape):
    """WP2.7's and WP2.10's acceptance at 2048², offscreen, with a mouse that reports 125 times per
    second: a Lens is moved, or its front surface bent through flat and up to its limits."""
    project = str(ROOT / "examples" / "plano_convex_lens_2048.json")
    report = run_scenario("--project", project, "--play-seconds", "3", "--drag", "8", *reshape)
    assert report["drag_left_the_project"] and report["drag_move_rate"] > 100
    assert report["frame_rate"] >= 57.0
    assert report["frame_interval_95th_percentile"] < 0.025  # [s] evenly, not in bursts
    assert report["playback_speed"] == pytest.approx(report["set_speed"], rel=0.03)


@pytest.mark.performance
def test_edits_during_and_after_precomputes():
    """The acceptance criteria of WP2.4 with the real worker, offscreen."""
    report = run_scenario("--edits")
    # at no paint did a view show another Scene's waves in colour, after the time allowed for it
    assert report["false_pictures"] == []
    # enough paints were looked at. Until WP3.5 every Outdated image was grey, now most are not yet
    paints = report["paints"]
    assert paints["in colour"] > 100 and paints["greyed out"] > 0
    assert paints["greyed out"] + paints["left in colour"] > 20
    assert report["plays_after_open"]
    assert max(report["edit_to_frame_times"]) < 2.0  # [s] until the Precompute has ended
    assert report["ten_edits_started"] == 1 and 0.045 < report["ten_edits_delay"] < 0.1  # [s]
    assert report["edit_cancels"] and report["edit_during_a_precompute_started"] == 1
    assert report["undo_brings_the_run_back"] and report["undo_started"] == 0
    assert max(report["moment_errors"]) <= 1.0  # [steps]
    assert report["play_or_pause_kept"]
    assert 0.5 <= report["cancelled_at"] < 0.7
    assert report["slider_ends_there"] and report["cancelled_plays_to_its_end"]
    assert report["refused"][0] == "REFUSED" and "needs 10.5 GiB" in report["refused"][1]
    assert report["too_long"][0] == "TOO_LONG"
    assert report["limits_started"] == 0 and report["button_started"] == 1
    assert "no GPU memory left" in report["failure"] and report["works_after_the_failure"]
    assert report["opened_plays"] and report["close_time"] < 5.0


@pytest.mark.performance
@pytest.mark.parametrize(
    ("example", "scale_mode"),
    [
        ("plano_convex_lens.json", "fixed"),
        ("plano_convex_lens_2048.json", "fixed"),
        ("plano_convex_lens_2048.json", "auto"),
    ],
)
def test_playback_at_60_frames_per_second_scrubs_within_half_a_second_and_no_freezes(
    example, scale_mode
):
    """WP1.10 acceptance on the plano-convex Lens, 1024² and 2048² visible cells, offscreen, and
    WP2.3's with the auto scale in both views."""
    project = str(ROOT / "examples" / example)
    report = run_scenario("--project", project, "--play-seconds", "3", "--scale-mode", scale_mode)
    assert report["colour_bars_match_their_frames"]
    # 60 Frames per second; the timer ticks at 62.5 Hz
    assert report["frame_rate"] >= 57.0
    assert report["playback_speed"] == pytest.approx(report["set_speed"], rel=0.03)
    # scrubbing: the right Frame, bit for bit, within 0.5 s
    assert all(report["scrub_identical"])
    assert max(report["scrub_latencies"]) < 0.5
    # never freezes: nothing compiles and no call of the solver holds the GIL (8 ms in WP3.3)
    assert report["precompute_longest_stall"] < 0.05
