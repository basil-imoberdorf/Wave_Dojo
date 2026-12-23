"""The grid cells in the editor window (SPEC §6, *Grid cells*, WP3.15): that what is on the screen
is what the solver has loaded, cell by cell, and that nothing of it exists while the switch is off.

Offscreen. The fake worker rasterizes the Scene and holds the Medium as the real one does, but its
waves are white, so every colour on the screen comes from the cells.
"""

import os
import sys
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_fakes import FakeDialogs, FakeWorker  # noqa: E402
from gui_mouse import settle  # noqa: E402
from PySide6.QtCore import QPointF  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    NodeGroup,
    NodePath,
    add_node,
    delete_node,
    new_project,
    node_at,
    replace_node,
    shaded_image,
)
from wave_dojo.app.number_text import MICROMETRE  # noqa: E402
from wave_dojo.app.playback import draw_frame  # noqa: E402
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.gui.grid_cells import CellsItem  # noqa: E402
from wave_dojo.model import (  # noqa: E402
    AbsorbingMaterial,
    BasicShape,
    Circle,
    CustomIndexMaterial,
    PointSource,
    Pose,
    Rectangle,
    ReflectiveMaterial,
    Source,
)
from wave_dojo.model.sources import ContinuousWave  # noqa: E402
from wave_dojo.raster import rasterize  # noqa: E402
from wave_dojo.solver import Medium  # noqa: E402

CIRCLE = (30.03, 12.02)  # [µm] its middle: off the centre, off the grid
CIRCLE_PATH = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
DEEP = 12  # [px] per cell


class RasterizingWorker(FakeWorker):
    """Its Precomputes load the Medium of their Scene, and its Frames come from there."""

    medium: Medium | None = None

    def finish(self, index: int = -1):
        scene = self.jobs[index].project.scene
        self.medium = Medium.from_rasterized(rasterize(scene), scene.design_wavelength)
        return super().finish(index)

    def submit(self, function, request) -> Future:
        solver = SimpleNamespace(
            medium=self.medium,
            render=lambda view, size, quantity, colormap, value_range, interpolated: self.render(
                request.step_number, size, value_range
            ),
        )
        self.frame_steps.append(request.step_number)
        future: Future = Future()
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
    """99 × 33 µm: a small glass circle with a thin mirror and an absorber beside it, without
    overlays, paused."""
    project = new_project(1800)
    x, y = (value * MICROMETRE for value in CIRCLE)  # [m]
    for geometry, material, pose in (
        (Circle(radius=0.5e-6), CustomIndexMaterial(refractive_index=1.5), Pose(x, y)),
        (Rectangle(width=0.12e-6, height=2e-6), ReflectiveMaterial(), Pose(x + 1e-6, y, 0.3)),
        (Rectangle(width=0.7e-6, height=1e-6), AbsorbingMaterial(damping=1e15), Pose(x, y - 1e-6)),
    ):
        project = add_node(
            project, BasicShape(pose=pose, geometry=geometry, material=material)
        ).project
    source = Source(
        pose=Pose(10e-6, 10e-6),
        amplitude=1.0,
        shape=PointSource(),
        time_signal=ContinuousWave.with_default_ramp(project.scene.design_wavelength),
    )
    project = add_node(project, source).project
    dialogs = FakeDialogs()
    dialogs.save_choice = SaveChoice.DISCARD
    worker = RasterizingWorker()
    window = EditorWindow(worker, tmp_path / "user", project, None, dialogs)
    window.resize(1500, 900)
    window.show()
    window.start()
    settle()
    window.overlays_action.setChecked(False)
    window.document.select(None)
    worker.finish()
    settle()
    window.player.pause()
    yield window
    window.close()


def zoom(window, pixels_per_cell, centre=CIRCLE):
    cell_size = window.document.project.scene.cell_size / MICROMETRE  # [µm]
    window.views.show_area(centre, cell_size / pixels_per_cell)
    show_frames(window)


def show_frames(window):
    for _ in range(4):  # the request, the Frame, and what its signals lead to
        window.player.tick()
        settle()


def screen(view):
    """The colours of a view's plot, (height, width, 3), row 0 at the top."""
    image = view.plot_widget.grab().toImage()
    assert image.devicePixelRatio() == 1.0
    image = image.convertToFormat(image.Format.Format_RGB888)
    rows = np.frombuffer(image.constBits(), np.uint8)
    rows = rows.reshape(image.height(), image.bytesPerLine())[:, : 3 * image.width()]
    return rows.reshape(image.height(), image.width(), 3).astype(int)


def notes(window):
    """What the corner of each view says."""
    return [view.plot_widget.note() for view in window.views.views]


def test_what_is_drawn_is_what_the_solver_holds_cell_by_cell(window):
    """Every cell in both views, looked at on the screen. Its place follows from the Medium's own
    arrays: cell (ix, iy) of the visible Scene spans [ix, ix + 1] · dx, and y points up. A point
    in each quarter of the cell has its colour, so the picture isn't shifted by half a cell."""
    window.grid_cells_action.trigger()
    zoom(window, DEEP)
    medium = window.worker.medium
    dx = medium.cell_size / MICROMETRE  # [µm]
    sponge = round(-medium.origin[0] / medium.cell_size)  # [cells]
    assert sponge > 10
    for view in window.views.views:
        picture = screen(view)
        (x_min, x_max), (y_min, y_max) = view.view_box.viewRange()  # [µm]
        columns = range(int(np.ceil(x_min / dx)), int(x_max / dx))
        rows = range(int(np.ceil(y_min / dx)), int(y_max / dx))
        coefficient, damping = (
            array[
                sponge + columns.start : sponge + columns.stop,
                sponge + rows.start : sponge + rows.stop,
            ]
            for array in (medium.coefficient, medium.damping)
        )
        # the elements are there, and the mixtures at the rim
        assert (damping > 0).sum() > 50 and (coefficient == 0).sum() > 30
        assert np.unique(coefficient).size > 10
        cells = SimpleNamespace(coefficient=coefficient, damping=damping)
        shading = shaded_image(cells).astype(int)
        expected = shading[..., :3] + 255 - shading[..., 3:]  # over white
        for part_x, part_y in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
            chequers = expected[int(2 * part_y) :: 2, int(2 * part_x) :: 2]  # one of each cell
            for iy, row in enumerate(rows):
                for ix, column in enumerate(columns):
                    point = view.view_box.mapViewToScene(
                        QPointF((column + part_x) * dx, (row + part_y) * dx)
                    )
                    seen = picture[int(point.y()), int(point.x())]
                    assert np.abs(seen - chequers[iy, ix]).max() <= 2, (column, row)


def test_there_is_a_line_between_two_cells(window):
    window.grid_cells_action.trigger()
    zoom(window, 16, (60.0, 25.0))  # [µm] nothing but vacuum
    picture = screen(window.views.field_view)
    row = picture[picture.shape[0] // 2 + 3, 300:700, 0]
    if (row < 250).all():  # exactly on a line
        row = picture[picture.shape[0] // 2 + 6, 300:700, 0]
    lines = np.flatnonzero(row < 250)
    assert np.diff(lines).min() >= 15 and np.diff(lines).max() <= 17


def test_switched_off_nothing_of_it_exists(window, monkeypatch):
    """By construction: no request asks for cells, so no Frame has any, and the plot has no item
    and no note. Switching on and off leaves no trace."""

    def items(view):
        return [item for item in view.plot_widget.scene().items() if isinstance(item, CellsItem)]

    assert not window.grid_cells_action.isChecked()
    zoom(window, DEEP)
    views, step = window.views, window.player.clock.step_number
    before = views.frame_request(step)
    pictures = [screen(view) for view in views.views]
    assert not any(request.with_cells for request in before.views)
    assert window.player.last_frame.cells == {}
    for view in views.views:
        assert view.cells_item is None and view.plot_widget.note is None and items(view) == []

    window.grid_cells_action.trigger()
    show_frames(window)
    assert all(request.with_cells for request in views.frame_request(step).views)
    assert all(len(items(view)) == 1 for view in views.views)
    assert (screen(views.field_view) != pictures[0]).any()

    window.grid_cells_action.trigger()
    settle()
    assert views.frame_request(step) == before
    for view, picture in zip(views.views, pictures, strict=True):
        assert view.cells_item is None and view.plot_widget.note is None and items(view) == []
        np.testing.assert_array_equal(screen(view), picture)


def test_the_same_cells_are_drawn_once_while_it_plays(window, monkeypatch):
    window.grid_cells_action.trigger()
    zoom(window, DEEP)
    made = []
    monkeypatch.setattr("wave_dojo.gui.grid_cells.shaded_image", lambda cells: made.append(cells))
    window.player.seek(20)
    show_frames(window)
    assert window.player.last_frame.request.step_number == 20 and made == []


def test_a_note_says_how_far_to_zoom_in(window):
    window.views.fit_scene()
    window.grid_cells_action.trigger()
    show_frames(window)
    assert notes(window)[0].startswith("Grid cells: zoom in ")
    zoom(window, 4)
    assert notes(window) == ["Grid cells: zoom in 2.0×"] * 2
    requests = window.views.frame_request(0).views
    assert not any(request.with_cells for request in requests)
    picture = screen(window.views.field_view)
    zoom(window, 8.01)
    assert notes(window) == ["", ""]
    # it is really there, in the lower left corner
    area = window.views.field_view.view_box.sceneBoundingRect().toAlignedRect()  # [px]
    corner = np.s_[area.bottom() - 20 : area.bottom() - 8, area.left() + 8 : area.left() + 100]
    assert (picture[corner] < 100).sum() > 1000
    assert (screen(window.views.field_view)[corner] < 100).sum() == 0


def test_the_cells_go_with_the_waves_they_belong_to(window):
    """They go when the waves are greyed out, and the new ones come with the new waves."""
    window.grid_cells_action.trigger()
    zoom(window, DEEP)
    view, document = window.views.field_view, window.document
    old = view.cells_item.cells
    document.apply(delete_node(document.project, CIRCLE_PATH))
    QTest.qWait(400)  # [ms] the time in colour is over, and the new Precompute runs
    assert view.frame_item.is_outdated and len(window.worker.jobs) == 2
    assert notes(window) == ["Grid cells: they come with the new waves"] * 2
    grey = screen(view)[100:-60, 100:-10]
    assert np.ptp(grey, axis=2).max() == 0  # no violet
    window.worker.finish()
    show_frames(window)
    assert not view.frame_item.is_outdated and notes(window) == ["", ""]
    new = view.cells_item.cells
    circle = (new.coefficient != old.coefficient) & (new.damping == 0) & (old.damping == 0)
    assert circle.sum() > 100 and (new.coefficient[circle] == 1.0).all()


def test_cells_of_another_size_are_asked_for_by_the_grid_of_the_waves(window):
    """A finer grid needs a deeper zoom. The note speaks of the present Scene."""
    window.grid_cells_action.trigger()
    zoom(window, 10)
    scene = window.document.project.scene
    finer = replace(scene, cell_size=scene.cell_size / 2)
    path = NodePath(NodeGroup.SCENE)
    assert node_at(window.document.project, path) is scene
    window.document.apply(replace_node(window.document.project, path, finer, "Finer"))
    assert notes(window) == ["Grid cells: zoom in 1.6×"] * 2


def test_the_switch_is_off_at_every_start_and_changes_no_project(window, tmp_path):
    project = window.document.project
    window.grid_cells_action.trigger()
    assert window.document.project is project and not window.document.has_unsaved_changes
    window.close()
    again = EditorWindow(RasterizingWorker(), tmp_path / "user", project, None, FakeDialogs())
    again.restore_layout()
    assert not again.grid_cells_action.isChecked()
    assert again.views.field_view.cells_item is None
    again.close()


def test_without_waves_the_note_says_what_is_missing(window):
    window.grid_cells_action.trigger()
    zoom(window, DEEP)
    document = window.document
    document.apply(delete_node(document.project, NodePath(NodeGroup.SOURCES, 0)))
    settle()
    assert window.views.field_view.frame_item.is_empty
    assert window.views.field_view.cells_item.cells is None
    assert notes(window) == ["Grid cells: they come with the new waves"] * 2
