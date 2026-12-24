"""Raw values and the two buttons in the headers (SPEC §6, WP3.16): that every pixel on the screen
has the colour of the one cell it lies in, exactly between the lines of the grid cells and also at
the Edge of the Scene, and that buttons and menu are one switch.

Offscreen. The fake worker colours random values, one per cell, with the NumPy reference of the
solver's ``render``. That the CudaSolver does the same is tested in test_solver_rendering.py.
"""

import os
import sys
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_fakes import FakeDialogs, FakeWorker  # noqa: E402
from gui_mouse import pixels, project_with_nodes, settle  # noqa: E402
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import colormap_table  # noqa: E402
from wave_dojo.app.number_text import MICROMETRE  # noqa: E402
from wave_dojo.app.playback import draw_frame  # noqa: E402
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.model import FieldColormap  # noqa: E402
from wave_dojo.raster import rasterize  # noqa: E402
from wave_dojo.solver import Medium, Quantity  # noqa: E402
from wave_dojo.solver.rendering import render_geometry, render_reference  # noqa: E402

CELLS = (1800, 600)  # [-] of the visible Scene, 99 × 33 µm


class NoisyWorker(FakeWorker):
    """Its waves have a random value in every cell."""

    def finish(self, index: int = -1):
        scene = self.jobs[index].project.scene
        self.medium = Medium.from_rasterized(rasterize(scene), scene.design_wavelength)
        noise = np.random.default_rng(5).uniform(-0.99, 0.99, self.medium.shape)
        self.field = noise.astype(np.float32)
        return super().finish(index)

    def submit(self, function, request) -> Future:
        medium = self.medium

        def render(view, size, quantity, colormap, value_range, interpolated):
            geometry = render_geometry(
                view, size, medium.shape, medium.cell_size, medium.origin, medium.visible_size
            )
            values = self.field if quantity is Quantity.FIELD else self.field**2
            return render_reference(values, geometry, colormap, value_range, interpolated)

        future: Future = Future()
        solver = SimpleNamespace(medium=medium, render=render)
        future.set_result(draw_frame(solver, request))
        return future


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
def window(application, tmp_path):
    dialogs = FakeDialogs()
    dialogs.save_choice = SaveChoice.DISCARD
    window = EditorWindow(NoisyWorker(), tmp_path, project_with_nodes(), None, dialogs)
    window.resize(1500, 900)
    window.show()
    window.start()
    window.worker.finish()
    settle()
    window.overlays_action.setChecked(False)
    window.player.pause()
    show_frames(window)
    yield window
    window.close()


def show_frames(window):
    for _ in range(4):  # the request, the Frame, and what its signals lead to
        window.player.tick()
        settle()


TICK_LENGTH = 7  # [px] of the axes' ticks into the plot, with a pixel to spare on either side


def zoom(window, pixels_per_cell, centre):
    cell_size = window.document.project.scene.cell_size / MICROMETRE  # [µm]
    window.views.show_area(centre, cell_size / pixels_per_cell)
    show_frames(window)


@pytest.mark.parametrize("pixels_per_cell", [8.7, 16, 33.3])
@pytest.mark.parametrize(
    "centre", [(80.013, 24.02), (99.0, 33.0), (0.0, 0.0)], ids=["inside", "top right", "origin"]
)
def test_the_squares_fill_the_grid_cells_exactly(window, pixels_per_cell, centre):
    """Between two lines there is one colour, that of the cell's own value. The last cells before
    the Edge are whole, and nothing is drawn beyond them."""
    window.grid_cells_action.trigger()
    window.raw_values_action.trigger()
    zoom(window, pixels_per_cell, centre)
    view, worker = window.views.field_view, window.worker
    dx = worker.medium.cell_size / MICROMETRE  # [µm]
    sponge = round(-worker.medium.origin[0] / worker.medium.cell_size)  # [cells]
    picture = pixels(view).astype(int)
    table = colormap_table(FieldColormap.RED_BLACK_BLUE).astype(int)
    (x_min, x_max), (y_min, y_max) = view.view_box.viewRange()  # [µm]
    area = view.view_box.sceneBoundingRect()  # [px]
    looked_at = beyond = 0
    for iy in range(int(np.ceil(y_min / dx)), int(y_max / dx)):
        for ix in range(int(np.ceil(x_min / dx)), int(x_max / dx)):
            corners = [
                view.view_box.mapViewToScene(QPointF((ix + one) * dx, (iy + one) * dx))
                for one in (0, 1)
            ]
            # all pixels but those that a line may touch
            columns = slice(int(corners[0].x()) + 2, int(corners[1].x()) - 1)
            rows = slice(int(corners[1].y()) + 2, int(corners[0].y()) - 1)
            seen = picture[rows, columns]
            assert seen.size > 0
            if columns.start < area.left() + TICK_LENGTH or rows.stop > area.bottom() - TICK_LENGTH:
                continue  # the ticks of the axes reach into it
            if 0 <= ix < CELLS[0] and 0 <= iy < CELLS[1]:
                value = worker.field[sponge + ix, sponge + iy]
                expected = table[int((value + 1) / 2 * 256 + 0.5), :3]
                assert np.abs(seen - expected).max() <= 1, (ix, iy)
                looked_at += 1
            else:
                assert np.ptp(seen, axis=(0, 1)).max() == 0  # the background alone
                beyond += 1
    assert looked_at > 50
    assert (beyond > 50) is (centre != (80.013, 24.02))


def test_interpolated_is_the_default_and_comes_back(window):
    zoom(window, 16, (80.0, 24.0))
    step = window.player.clock.step_number
    before = window.views.frame_request(step)
    assert all(request.interpolated for request in before.views)
    smooth = [pixels(view) for view in window.views.views]
    window.raw_values_action.trigger()
    show_frames(window)  # it comes by itself, though paused
    assert not any(request.interpolated for request in window.player.last_frame.request.views)
    for view, picture in zip(window.views.views, smooth, strict=True):
        assert len(np.unique(pixels(view).reshape(-1, 3), axis=0)) < len(
            np.unique(picture.reshape(-1, 3), axis=0)
        )
    window.raw_values_action.trigger()
    show_frames(window)
    assert window.views.frame_request(step) == before
    for view, picture in zip(window.views.views, smooth, strict=True):
        np.testing.assert_array_equal(pixels(view), picture)


def test_previews_are_raw_as_well(window):
    window.raw_values_action.trigger()
    wishes = window.views.preview_views(window.document.project)
    for requests in (wishes.at_the_moment, wishes.on_the_way):
        assert len(requests) == 2 and not any(request.interpolated for request in requests)


@pytest.mark.parametrize("name", ["grid_cells", "raw_values"])
def test_the_buttons_in_both_headers_and_the_menu_are_one_switch(window, name):
    action = getattr(window, f"{name}_action")
    buttons = [getattr(view.header, f"{name}_button") for view in window.views.views]
    project = window.document.project
    assert not action.isChecked() and not any(button.isChecked() for button in buttons)
    window.views.field_view.plot_widget.setFocus()
    for press in (
        lambda: QTest.mouseClick(buttons[0], Qt.MouseButton.LeftButton),
        lambda: QTest.mouseClick(buttons[1], Qt.MouseButton.LeftButton),
        action.trigger,
        buttons[1].click,
    ):
        before = action.isChecked()
        press()
        settle()
        assert action.isChecked() is not before
        assert [button.isChecked() for button in buttons] == [action.isChecked()] * 2
    assert window.document.project is project and not window.document.has_unsaved_changes
    assert window.views.field_view.plot_widget.hasFocus()  # the keyboard stayed there


def test_the_tooltip_warns_of_patterns(window):
    text = window.views.field_view.header.raw_values_button.toolTip()
    assert "Zoomed out" in text and "aren't in the waves" in text
