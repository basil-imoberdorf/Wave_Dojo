"""The minimal viewer (WP1.10): drawing, view geometry, the command line, and the acceptance
criteria measured on the real window.

Qt runs on its offscreen platform, so no window appears. The views need no GPU. The acceptance
scenario needs the worker thread to own Taichi, so it runs in a fresh process
(``gui_scenarios.py``).
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, QRectF  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import fixed_value_range  # noqa: E402
from wave_dojo.gui.main import main  # noqa: E402
from wave_dojo.gui.views import MICROMETRE, WaveView  # noqa: E402
from wave_dojo.model import FieldColormap  # noqa: E402
from wave_dojo.model.project_json import load_project  # noqa: E402
from wave_dojo.solver import Quantity  # noqa: E402

ROOT = Path(__file__).parents[1]
SCENARIOS = Path(__file__).with_name("gui_scenarios.py")
SCENE_SIZE = (40e-6, 20e-6)  # [m]


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def view(application):
    view = WaveView("Field view", Quantity.FIELD, FieldColormap.WILDFIRE, SCENE_SIZE, 50e-9)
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
    picture = view.grab().toImage()
    lower = view.view_box.mapViewToScene(QPointF(20.0, 5.0))
    upper = view.view_box.mapViewToScene(QPointF(20.0, 15.0))
    ratio = picture.devicePixelRatio()

    def colour(point):
        pixel = picture.pixelColor(round(point.x() * ratio), round(point.y() * ratio))
        return (pixel.red(), pixel.green(), pixel.blue())

    assert colour(lower) == (255, 0, 0)
    assert colour(upper) == (0, 0, 255)


def test_the_view_request_covers_the_view_on_screen_in_device_pixels(view):
    request = view.view_request((-1.0, 1.0))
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


def test_the_viewer_honours_the_gain_of_the_project_file(application):
    from wave_dojo.gui.viewer import ViewerWindow

    project = load_project(ROOT / "examples/double_slit.json")
    window = ViewerWindow(project, worker=None, title="double_slit.json")  # no worker: no start
    try:
        assert window.gain == 4.0
        window.show()
        application.processEvents()
        request = window.frame_request(0)
        field, intensity = request.views
        assert field.value_range == fixed_value_range(project, Quantity.FIELD, 4.0)
        assert intensity.value_range == fixed_value_range(project, Quantity.INTENSITY, 4.0)
    finally:
        window.close()


def test_zooming_one_view_gives_the_other_the_same_centre_and_scale(application):
    from wave_dojo.gui.viewer import ViewerWindow

    project = load_project(ROOT / "examples/prism.json")
    window = ViewerWindow(project, worker=None, title="prism.json")
    try:
        window.resize(900, 1000)
        window.show()
        application.processEvents()
        window.field_view.show_area((10.0, 20.0), 0.02)  # [µm], [µm per pixel]
        application.processEvents()
        for view in window.views:
            assert view.centre() == pytest.approx((10.0, 20.0), abs=1e-6)
            assert view.scale() == pytest.approx(0.02, rel=1e-6)
        window.intensity_view.view_box.scaleBy((0.5, 0.5))  # zoom in on the other view
        application.processEvents()
        zoomed = window.intensity_view.scale()  # [µm per pixel]
        assert zoomed < 0.015
        assert window.field_view.scale() == pytest.approx(zoomed, rel=1e-6)
        assert window.field_view.centre() == pytest.approx(window.intensity_view.centre())
    finally:
        window.close()


def test_the_command_line_reports_a_missing_file(capsys):
    assert main([str(ROOT / "no_such_project.json")]) == 2
    assert "cannot open" in capsys.readouterr().err


@pytest.mark.performance
def test_the_viewer_plays_at_60_frames_per_second_scrubs_within_half_a_second_and_never_freezes():
    """WP1.10 acceptance on the plano-convex Lens example (1024² visible), offscreen."""
    completed = subprocess.run(
        [sys.executable, str(SCENARIOS), "--offscreen", "--play-seconds", "3"],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["status"] == "ok", report
    print(json.dumps(report, indent=1))
    # 60 Frames per second; the timer ticks at 62.5 Hz
    assert report["frame_rate"] >= 57.0
    assert report["playback_speed"] == pytest.approx(report["set_speed"], rel=0.03)
    # scrubbing: the right Frame, bit for bit, within 0.5 s
    assert all(report["scrub_identical"])
    assert max(report["scrub_latencies"]) < 0.5
    # never freezes: the event loop's longest stall stays a hiccup (kernel compilation, about
    # 0.12 s, holds the GIL once per grid shape; WP1.10 notes)
    assert report["precompute_longest_stall"] < 0.25
    assert "CUDA_ERROR" not in completed.stderr
    # Qt prints exceptions raised in slots and carries on: none may occur
    assert "Traceback" not in completed.stderr, completed.stderr
