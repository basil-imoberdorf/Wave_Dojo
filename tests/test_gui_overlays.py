"""The Scene overlays in the editor window (SPEC §6, WP2.6): that they are drawn where the nodes
are, sharp at every zoom and never made again for a Frame, and selecting with the mouse and Esc.

Offscreen, with a fake worker whose Frames are white. The outlines themselves and the hit testing
are tested without Qt in ``test_app_overlays.py``.
"""

import math
import os
import sys
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_fakes import FakeDialogs, FakeWorker  # noqa: E402
from gui_mouse import (  # noqa: E402
    CIRCLE_PATH,
    LEFT,
    LENS_PATH,
    NO_BUTTON,
    SOURCE_PATH,
    SOURCE_X,
    click,
    drag,
    pixels,
    position,
    project_with_nodes,
    send,
    settle,
)
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLineEdit  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    SCENE_PATH,
    BuilderItem,
    MarkKind,
    add_node,
    builder_node,
    node_at,
    replace_node,
    scene_focal_marks,
    simulation_inputs,
)
from wave_dojo.app.number_text import MICROMETRE  # noqa: E402
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.gui.overlays import MARK_COLOUR, SINGLE_LINE_WIDTH  # noqa: E402
from wave_dojo.gui.scene_plot import BACKGROUND  # noqa: E402
from wave_dojo.model import Pose  # noqa: E402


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
def window(application, tmp_path, monkeypatch):
    """Shows a finished Precompute, paused. pyqtgraph drops mouse moves that come too fast."""
    monkeypatch.setitem(pg.CONFIG_OPTIONS, "mouseRateLimit", 0)
    dialogs = FakeDialogs()
    dialogs.save_choice = SaveChoice.DISCARD
    window = EditorWindow(FakeWorker(), tmp_path, project_with_nodes(), None, dialogs)
    window.resize(1500, 900)
    window.show()
    window.start()
    window.worker.finish()
    settle()
    window.player.pause()
    settle()
    yield window
    window.close()


# ============================================
# DRAWING
# ============================================


def test_a_line_with_a_dark_halo_is_drawn_where_the_node_is(window):
    middle = window.document.project.scene.height / 2
    for view in window.views.views:
        picture = pixels(view)
        point = position(view, SOURCE_X, middle * 1.4)
        row, column = int(point.y()), int(point.x())
        line = picture[row, column - 8 : column + 9].astype(int)
        cyan = (line[:, 0] < 120) & (line[:, 1] > 150) & (line[:, 2] > 150)
        assert 1 <= np.count_nonzero(cyan) <= SINGLE_LINE_WIDTH + 1.5
        assert abs(np.flatnonzero(cyan).mean() - 8) <= 1.0  # [px]
        dark = line.max(axis=1) < 130
        assert dark[: np.flatnonzero(cyan)[0]].any() and dark[np.flatnonzero(cyan)[-1] :].any()
        assert np.all(line[[0, -1]] == 255)  # the white Frame beside it


def test_lines_are_as_thin_at_the_deepest_zoom(window):
    middle = window.document.project.scene.height / 2  # [m]
    view = window.views.field_view
    window.views.show_area((SOURCE_X / MICROMETRE, middle * 1.4 / MICROMETRE), 1e-6)
    settle()
    assert view.plot_widget.pixel_size() * view.view_box.height() == pytest.approx(
        8 * window.document.project.scene.cell_size, rel=1e-3
    )
    picture = pixels(view)
    row = int(position(view, SOURCE_X, middle * 1.4).y())
    changed = np.any(picture[row, 60:-10] != 255, axis=1)
    assert 3 <= np.count_nonzero(changed) <= 8  # [px] the line and its halo


def test_the_selected_node_has_a_thicker_line(window):
    view = window.views.field_view
    point = position(view, SOURCE_X, window.document.project.scene.height * 0.7)

    def width():
        row = pixels(view)[int(point.y()), int(point.x()) - 8 : int(point.x()) + 9]
        return np.count_nonzero(np.any(row != 255, axis=1))

    before = width()
    window.document.select(SOURCE_PATH)
    settle()
    assert width() == pytest.approx(before + 2, abs=1)


def test_the_view_menu_hides_the_overlays(window):
    view = window.views.field_view
    point = position(view, SOURCE_X, window.document.project.scene.height * 0.7)
    window.overlays_action.trigger()
    settle()
    row = pixels(view)[int(point.y()), int(point.x()) - 8 : int(point.x()) + 9]
    assert np.all(row == 255)
    click(view, 60e-6, 16.5e-6)
    assert window.document.selection is None  # nothing that can't be seen is selected
    window.overlays_action.trigger()
    click(view, 60e-6, 16.5e-6)
    assert window.document.selection == CIRCLE_PATH


def coloured(picture, colour, near=40):
    """Which pixels of a picture have nearly a colour."""
    difference = picture[..., :3].astype(int) - np.array(colour.getRgb()[:3])
    return np.all(np.abs(difference) < near, axis=2)


def around(view, x, y, reach=16):
    """The pixels of a view around a point [m] of the Scene."""
    point = position(view, x, y)
    row, column = int(point.y()), int(point.x())
    return pixels(view)[row - reach : row + reach + 1, column - reach : column + reach + 1]


def test_the_focal_marks_are_drawn_at_their_points_in_both_views(window):
    scene = window.document.project.scene
    marks = scene_focal_marks(scene)
    assert [mark.kind for mark in marks] == [MarkKind.FOCAL_POINT, MarkKind.EXPECTED_FOCUS] * 2
    behind = [mark for mark in marks if mark.x > 30e-6]
    crosshair, dot = behind
    for view in window.views.views:
        mark = coloured(around(view, dot.x, dot.y, reach=6), MARK_COLOUR)
        rows, columns = np.nonzero(mark)
        assert 9 <= len(rows) <= 45  # [px] a dot of about 5 px
        assert abs(rows.mean() - 6) <= 1 and abs(columns.mean() - 6) <= 1
        mark = coloured(around(view, crosshair.x, crosshair.y), MARK_COLOUR)
        assert not mark[13:20, 13:20].any()  # open in the middle
        for arm in (mark[16:18, 3:11], mark[16:18, 22:30], mark[3:11, 16:18], mark[22:30, 16:18]):
            assert np.count_nonzero(arm.any(axis=0)) + np.count_nonzero(arm.any(axis=1)) >= 6
    window.overlays_action.trigger()
    settle()
    for view in window.views.views:
        assert np.all(around(view, dot.x, dot.y) == 255)  # the white Frame


def test_a_virtual_focal_point_looks_different(window):
    project = window.document.project
    element = builder_node(BuilderItem.BICONCAVE_LENS, project.scene, 50e-6, 25e-6)
    window.document.apply(add_node(project, element))
    settle()
    virtual = [
        mark
        for mark in scene_focal_marks(window.document.project.scene)
        if mark.kind is MarkKind.VIRTUAL_FOCAL_POINT
    ]
    assert len(virtual) == 2
    picture = around(window.views.field_view, virtual[1].x, virtual[1].y)
    assert not coloured(picture, MARK_COLOUR).any()
    assert np.any(picture != 255)


def test_a_click_goes_through_a_mark(window):
    """The Expected focus of the Lens lies on the circle."""
    dot = next(
        mark
        for mark in scene_focal_marks(window.document.project.scene)
        if mark.kind is MarkKind.EXPECTED_FOCUS and mark.x > 30e-6
    )
    assert abs(dot.x - 60e-6) < 5e-6
    click(window.views.field_view, dot.x, dot.y)
    assert window.document.selection == CIRCLE_PATH


def test_marks_outside_the_view_or_very_far_away_do_no_harm(window):
    """A Lens that is nearly flat has its focal points kilometres away."""
    project = window.document.project
    element = node_at(project, LENS_PATH)
    for radius in (1e-2, 1e2, 1e12, math.inf):  # [m]
        flat = replace(element, radius_1=radius, radius_2=math.inf)
        window.document.apply(replace_node(window.document.project, LENS_PATH, flat))
        settle()
        window.views.show_area((30.0, 16.5), 1e-3)  # [µm], [µm per px]
        settle()
        window.views.fit_scene()
        settle()


def test_the_space_around_the_scene_is_painted(window):
    """The plot leaves out the background only where the image covers it."""
    view = window.views.field_view
    background = [int(BACKGROUND[index : index + 2], 16) for index in (1, 3, 5)]
    window.views.show_area((0.0, 0.0), 0.05)  # the Scene's corner in the middle of the view
    settle()
    corner = position(view, 0.0, 0.0)
    area = view.view_box.sceneBoundingRect()  # [px]
    frame = np.full((round(area.height()), round(area.width()), 4), 255, dtype=np.uint8)
    origin = corner - area.topLeft()  # [px]
    # as the solver renders it: row 0 at the bottom, transparent beyond the Scene
    frame[: len(frame) - round(origin.y())] = 0
    frame[:, : round(origin.x())] = 0
    view.frame_item.set_frame(frame, view.view_box.viewRect())
    picture = pixels(view)
    assert np.all(picture[int(corner.y()) + 20, int(corner.x()) + 100] == background)
    assert np.all(picture[int(corner.y()) - 100, int(corner.x()) - 20] == background)
    assert np.all(picture[int(corner.y()) - 20, int(corner.x()) + 20] == 255)
    assert np.all(picture[0, 0] == background) and np.all(picture[-1, -1] == background)


# ============================================
# CACHING
# ============================================


def counts(window):
    images = [view.plot_widget.overlay_image.draw_count for view in window.views.views]
    return [window.views.overlays.build_count, *images]


def test_frames_and_display_settings_never_draw_the_outlines_again(window):
    before = counts(window)
    painted = window.views.field_view.frame_item.paint_count
    for step in range(1, 11):
        window.player.seek(step)
        settle()
    window.change_display(gain=2.0)
    settle()
    assert window.views.field_view.frame_item.paint_count >= painted + 10
    assert counts(window) == before


def test_the_scene_the_zoom_and_the_selection_do(window):
    built, *drawn = counts(window)
    window.document.select(LENS_PATH)
    settle()
    assert counts(window) == [built, *(count + 1 for count in drawn)]
    window.views.show_area((40.0, 16.0), 0.02)
    settle()
    assert counts(window)[0] == built + 1  # one for both views
    built = counts(window)[0]
    window.views.show_area((41.0, 16.0), window.views.field_view.scale())  # panning
    settle()
    for step in range(10):
        window.views.show_area((41.0 + step / 7, 16.0), window.views.field_view.scale())
        settle()
    assert counts(window)[0] == built
    lens = node_at(window.document.project, LENS_PATH)
    moved = replace(lens, pose=Pose(35e-6, 16.5e-6))
    window.document.apply(replace_node(window.document.project, LENS_PATH, moved))
    settle()
    assert counts(window)[0] == built + 1
    # the outlines are the present Scene's already, above waves of the one before
    inputs = simulation_inputs(window.document.project)
    assert not window.views.field_view.computed_from(inputs)


def test_a_draft_never_appears_in_the_overlays(window):
    window.document.select(LENS_PATH)
    settle()
    before = counts(window)
    field = window.properties._lines
    aperture = next(line for line in field if line.widget_for(("clear_aperture",)) is not None)
    widget = aperture.widget_for(("clear_aperture",))
    widget.setFocus()
    widget.selectAll()
    QTest.keyClicks(widget, "1000")
    QTest.keyClick(widget, Qt.Key.Key_Return)
    settle()
    assert window.properties.has_draft
    assert counts(window) == before


# ============================================
# SELECTING
# ============================================


def test_a_click_selects_in_the_views_the_tree_and_the_panel(window):
    middle = window.document.project.scene.height / 2  # [m]
    for view, x, path in (
        (window.views.field_view, SOURCE_X, SOURCE_PATH),
        (window.views.intensity_view, 30e-6, LENS_PATH),
        (window.views.field_view, 60e-6, CIRCLE_PATH),
    ):
        click(view, x, middle * 1.2)
        assert window.document.selection == path
        assert window.tree.currentItem() is window.tree.item_at(path)
        assert window.views.overlays.selection == path
        assert window.properties._lines
    click(window.views.intensity_view, 80e-6, middle)
    assert window.document.selection is None


def test_a_click_beside_the_plot_changes_nothing(window):
    window.document.select(LENS_PATH)
    view = window.views.field_view
    QTest.mouseClick(view.plot_widget.viewport(), LEFT, pos=QPointF(5, 50).toPoint())
    settle()
    assert window.document.selection == LENS_PATH


def test_a_drag_pans_and_selects_nothing(window):
    window.document.select(CIRCLE_PATH)
    view = window.views.field_view
    centre = view.centre()  # [µm]
    start = position(view, 30e-6, 16.5e-6)  # on the Lens
    drag(view, start, start + QPointF(3, 0), start + QPointF(20, 0), start + QPointF(60, 0))
    assert view.centre()[0] < centre[0] - 1.0
    assert window.document.selection == CIRCLE_PATH


def test_a_slow_click_with_a_shaky_hand_still_selects(window, monkeypatch):
    view = window.views.field_view
    centre = view.centre()
    start = position(view, 30e-6, 18e-6)
    QTest.mousePress(view.plot_widget.viewport(), LEFT, pos=start.toPoint())
    # as if the button had been down for ten seconds
    (press,) = view.plot_widget.scene().clickEvents
    press._time -= 10.0  # [s]
    send(view, QEvent.Type.MouseMove, start + QPointF(2, 1), NO_BUTTON, LEFT)
    send(view, QEvent.Type.MouseButtonRelease, start + QPointF(2, 1), LEFT, NO_BUTTON)
    settle()
    assert view.centre() == centre
    assert window.document.selection == LENS_PATH


def test_a_click_applies_what_is_being_typed_before_it_selects(window):
    window.document.select(LENS_PATH)
    settle()
    line = next(
        line for line in window.properties._lines if line.widget_for(("pose", "x")) is not None
    )
    field = line.widget_for(("pose", "x"))
    QTest.mouseClick(field, LEFT)
    field.selectAll()
    QTest.keyClicks(field, "40")
    click(window.views.field_view, 60e-6, 16.5e-6)
    assert node_at(window.document.project, LENS_PATH).pose.x == pytest.approx(40e-6)
    assert window.document.selection == CIRCLE_PATH
    assert window.document.undo_label is not None


def test_esc_deselects_but_not_while_a_text_field_has_the_keyboard(window):
    window.document.select(LENS_PATH)
    settle()
    field = window.properties.findChildren(QLineEdit)[0]
    speed = window.transport.speed_box
    for widget in (field, speed):
        widget.setFocus()
        settle()
        QTest.keyClick(widget, Qt.Key.Key_Escape)
        settle()
        assert window.document.selection == LENS_PATH
    for widget in (window.views.field_view.plot_widget, window.tree):
        window.document.select(LENS_PATH)
        widget.setFocus()
        QTest.keyClick(widget, Qt.Key.Key_Escape)
        settle()
        assert window.document.selection is None


def test_the_selected_scene_marks_its_edges(window):
    before = counts(window)
    window.document.select(SCENE_PATH)
    settle()
    assert counts(window)[1] == before[1] + 1
