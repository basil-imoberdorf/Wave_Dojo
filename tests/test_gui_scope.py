"""The Scope in the editor window (SPEC §6, WP3.10): when it opens and closes, what its plots and
its table show, that its curves follow a dragged Probe, and where it is.

Offscreen, with a fake worker whose waves along a Probe are a made-up Gaussian (``FakeWorker``).
What is sampled, and the numbers, are tested without Qt in ``test_app_probes.py``. That the Scope
never takes the keyboard and stays in front is up to the window system: ``gui_scenarios.py --scope``
tries it on a real screen.
"""

import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
import pyqtgraph as pg
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_fakes import FakeDialogs, FakeWorker  # noqa: E402
from gui_mouse import (  # noqa: E402
    LENS_PATH,
    Hands,
    add_item,
    carry_item,
    click,
    drag,
    drop_item,
    move,
    pixels,
    position,
    press,
    project_with_nodes,
    release,
    settle,
    show_views_on_screen,
)
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent, QPainter  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    SCENE_PATH,
    BuilderItem,
    MarkKind,
    NodeGroup,
    NodePath,
    OverlayStyle,
    UserSettings,
    add_node,
    duplicate_node,
    handles,
    line_colour,
    move_node_down,
    node_at,
    replace_node,
    scene_focal_marks,
    switch_node,
)
from wave_dojo.gui import scope_plot  # noqa: E402
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.gui.overlays import (  # noqa: E402
    GROUP_COLOURS,
    GUIDE_COLOUR,
    LINE_COLOURS,
    MARK_COLOUR,
    PROBE_COLOURS,
    VIRTUAL_MARK_COLOUR,
    probe_colour,
)
from wave_dojo.gui.scope import ALL_OFF  # noqa: E402
from wave_dojo.gui.scope_plot import Curve, CurvePlot, ProbeRow, ProbeTable  # noqa: E402
from wave_dojo.model import SPECTRUM, Pose, Probe  # noqa: E402
from wave_dojo.solver import Quantity  # noqa: E402

FIELD, INTENSITY = Quantity.FIELD, Quantity.INTENSITY
FIRST, SECOND, THIRD = (NodePath(NodeGroup.PROBES, index) for index in range(3))
STEP = 500  # [-] of the Frame on screen
AMPLITUDE = 2.0  # [u] A_max, so that a value in A_max differs from one in u
MIDDLE = 16.5e-6  # [m] where the made-up waves are strongest
LEFT, NO_BUTTON = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton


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


def project_with(*probes):
    """The Scene of ``project_with_nodes`` with a stronger Source, and Probes."""
    project = project_with_nodes()
    source = replace(project.scene.sources[0], amplitude=AMPLITUDE)
    project = replace_node(project, NodePath(NodeGroup.SOURCES, 0), source).project
    for probe in probes:
        project = add_node(project, probe).project
    return project


UPPER = Probe(name="Upper", pose=Pose(80e-6, 20e-6), length=20e-6)
MIDST = Probe(name="Midst", pose=Pose(90e-6, MIDDLE), length=16e-6)


@pytest.fixture
def open_window(application, tmp_path, monkeypatch):
    """Opens windows with a finished Precompute, paused at STEP."""
    monkeypatch.setitem(pg.CONFIG_OPTIONS, "mouseRateLimit", 0)
    windows = []

    def open_it(*probes, folder=tmp_path):
        dialogs = FakeDialogs()
        dialogs.save_choice = SaveChoice.DISCARD
        window = EditorWindow(FakeWorker(), folder, project_with(*probes), None, dialogs)
        windows.append(window)
        window.resize(1500, 900)
        window.show()
        window.start()
        window.worker.finish()
        settle()
        window.player.pause()
        show_step(window, STEP)
        window.activateWindow()  # offscreen, a window that opens is always the active one
        settle()
        return window

    yield open_it
    for window in windows:
        window.close()


@pytest.fixture
def window(open_window):
    return open_window(UPPER, MIDST)


def show_step(window, step_number):
    window.player.seek(step_number)
    settle()


def wait_for_frame(window, timeout=5.0):
    """Until the Frame that is shown is the one that the views want now. The Player asks for it at
    its next tick, up to 16 ms later, and a busy PC takes longer. While it plays, only the step may
    differ."""
    player = window.player
    end = time.monotonic() + timeout  # [s]
    while time.monotonic() < end:
        QTest.qWait(5)
        shown = player.last_frame.request
        step = shown.step_number if player.playing else player.clock.step_number
        if shown == window.views.frame_request(step, player.run):
            return
    pytest.fail(f"the Frame did not follow within {timeout} s")


def curves_of(window, quantity=FIELD):
    """By name."""
    return {curve.name: curve for curve in window.scope.plots[quantity].curves}


def expected_field(probe, step_number=STEP):
    """What the fake worker's waves are along an upright Probe [A_max], and where [m]."""
    positions = np.linspace(-0.5, 0.5, 400) * probe.length
    heights = probe.pose.y + positions  # [m]
    field = 0.001 * step_number * np.exp(-(((heights - MIDDLE) / 3e-6) ** 2))  # [u]
    return positions, field / AMPLITUDE


def assert_shows(curve, probe, step_number=STEP):
    positions, field = expected_field(probe, step_number)
    assert (curve.positions[0], curve.positions[-1]) == pytest.approx(
        (positions[0], positions[-1]), rel=1e-6, abs=0
    )
    found = np.interp(positions, curve.positions, curve.values)
    np.testing.assert_allclose(found, field, atol=2e-4)


def row_texts(window):
    table = window.scope.table
    return {row.name: table.texts(row) for row in table.rows}


# ============================================
# OPENING AND CLOSING
# ============================================


def test_it_opens_with_the_first_probe_and_closes_without_one(open_window):
    window = open_window()
    scope = window.scope
    assert not scope.isVisible()
    show_views_on_screen(window)
    add_item(window, BuilderItem.PROBE, window.views.field_view, 40e-6, MIDDLE)
    assert scope.isVisible() and list(curves_of(window)) == ["Probe 1"]
    probe = window.document.project.scene.probes[0]
    assert probe.pose.angle == 0.0 and probe.length == pytest.approx(0.6 * 33e-6, abs=1e-12)
    assert window.document.selection == FIRST
    window.undo()
    settle()
    assert not scope.isVisible()
    window.redo()
    settle()
    assert scope.isVisible()
    QTest.keyClick(window.tree, Qt.Key.Key_Delete)
    settle()
    assert window.document.project.scene.probes == () and not scope.isVisible()


def test_a_closed_scope_stays_closed_until_there_is_one_probe_more(window):
    scope, document = window.scope, window.document
    assert scope.isVisible()
    QTest.mouseClick(scope.title_bar.close_button, LEFT)
    assert not scope.isVisible() and window.isVisible()
    document.apply(switch_node(document.project, FIRST))
    document.apply(replace_node(document.project, SECOND, replace(MIDST, length=5e-6)))
    window.set_view_visible(FIELD, False)
    show_step(window, 100)
    assert not scope.isVisible()
    document.apply(duplicate_node(document.project, SECOND))
    settle()
    assert scope.isVisible() and len(curves_of(window, INTENSITY)) == 2  # the first is off


def test_another_project_with_probes_opens_it(window):
    window.scope.close()
    window.document.open(project_with(UPPER))
    settle()
    assert window.scope.isVisible() and curves_of(window) == {}
    window.document.open(project_with())
    settle()
    assert not window.scope.isVisible()


@pytest.mark.parametrize("how", ["closed", "rolled up"])
def test_a_click_on_a_probe_brings_it_back_also_when_it_is_selected(window, how):
    scope, hands = window.scope, Hands(window, None)

    def put_away():
        scope.close() if how == "closed" else scope.set_rolled_up(True)
        settle()

    def is_back():
        return scope.isVisible() and not scope.rolled_up

    for _ in range(2):  # the second time, it is selected already
        put_away()
        click(window.views.intensity_view, 80e-6, 24e-6)
        assert window.document.selection == FIRST and is_back()
    for _ in range(2):
        put_away()
        hands.click_node(SECOND)
        assert window.document.selection == SECOND and is_back()
    put_away()
    hands.click_eye(SECOND)
    hands.click_eye(SECOND)
    hands.click_node(LENS_PATH)
    click(window.views.field_view, 45e-6, 5e-6)
    assert not is_back()


def test_it_is_built_never_to_take_the_keyboard(window):
    flags = window.scope.windowFlags()
    assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
    assert flags & Qt.WindowType.WindowType_Mask == Qt.WindowType.Tool
    assert window.scope.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert window.scope.parentWidget() is window


# ============================================
# WHAT IT SHOWS
# ============================================


def test_every_probe_is_a_curve_in_both_plots_in_the_colour_of_its_line(window):
    for quantity in (FIELD, INTENSITY):
        curves = curves_of(window, quantity)
        assert {name: curve.colour for name, curve in curves.items()} == {
            "Upper": probe_colour(0),
            "Midst": probe_colour(1),
        }
    for probe in (UPPER, MIDST):
        assert_shows(curves_of(window)[probe.name], probe)
        intensity = curves_of(window, INTENSITY)[probe.name]
        np.testing.assert_allclose(
            intensity.values, curves_of(window)[probe.name].values ** 2, atol=1e-6
        )
    for index, probe in enumerate((UPPER, MIDST)):
        view = window.views.field_view
        point = position(view, probe.pose.x, probe.pose.y + 5e-6).toPoint()
        shown = pixels(view)[point.y(), point.x() - 3 : point.x() + 4].astype(int)
        colour = np.array(PROBE_COLOURS[index].toTuple()[:3])
        assert np.abs(shown - colour).max(axis=1).min() < 40


def test_the_colours_of_the_probes_differ_from_everything_else_that_is_drawn():
    assert probe_colour(5) == probe_colour(0) == LINE_COLOURS[OverlayStyle.PROBE]
    others = [colour for style, colour in LINE_COLOURS.items() if style is not OverlayStyle.PROBE]
    others += [GUIDE_COLOUR, MARK_COLOUR, VIRTUAL_MARK_COLOUR, *GROUP_COLOURS]
    for index, colour in enumerate(PROBE_COLOURS):
        for other in (*others, *PROBE_COLOURS[:index]):
            assert math.dist(colour.toTuple()[:3], other.toTuple()[:3]) > 65  # [-] of 442


def test_the_table_has_the_numbers_of_the_intensity(window):
    """I = (0.5 u exp(−(y/3 µm)²))², whose width at half its peak is 3 µm · √(2 ln 2)."""
    peak = f"{(0.5 / AMPLITUDE) ** 2:.3g}"
    width = f"{3 * math.sqrt(2 * math.log(2)):.2f} µm"
    # the peak is at −3.5 µm, and a sample every 27 nm
    assert row_texts(window) in (
        {"Upper": (peak, upper, width), "Midst": (peak, "0.00 µm", width)}
        for upper in ("−3.49 µm", "−3.50 µm", "−3.51 µm")
    )
    show_step(window, 0)
    assert row_texts(window)["Midst"] == ("–", "–", "–")


def test_it_shows_what_the_views_show(window):
    plots, table = window.scope.plots, window.scope.table
    window.set_view_visible(INTENSITY, False)
    settle()
    assert plots[FIELD].isVisible() and not plots[INTENSITY].isVisible()
    assert not table.with_numbers and len(table.rows) == 2
    show_step(window, 300)
    window.set_view_visible(INTENSITY, True)
    window.set_view_visible(FIELD, False)
    wait_for_frame(window)
    assert plots[INTENSITY].isVisible() and not plots[FIELD].isVisible() and table.with_numbers
    assert curves_of(window, INTENSITY)["Midst"].values.max() == pytest.approx(0.15**2, rel=1e-3)
    window.set_view_visible(FIELD, True)
    wait_for_frame(window)
    assert plots[FIELD].isVisible()
    assert_shows(curves_of(window)["Midst"], MIDST, 300)


def test_a_probe_that_is_off_or_outside_has_no_curve(window):
    document = window.document
    document.apply(switch_node(document.project, FIRST))
    settle()
    assert list(curves_of(window)) == ["Midst"]
    assert curves_of(window)["Midst"].colour == probe_colour(1)  # it keeps its colour
    outside = replace(MIDST, pose=Pose(200e-6, MIDDLE))
    document.apply(replace_node(document.project, SECOND, outside))
    settle()
    assert curves_of(window) == {} and [row.outside for row in window.scope.table.rows] == [True]
    document.apply(switch_node(document.project, SECOND))
    settle()
    assert window.scope.plots[FIELD].message == ALL_OFF and window.scope.isVisible()


def test_a_probe_beyond_the_scene_ends_there_and_keeps_its_axis(open_window):
    window = open_window(replace(MIDST, length=60e-6))  # the Scene is 33 µm high
    curve = curves_of(window)["Midst"]
    assert (curve.positions[0], curve.positions[-1]) == pytest.approx((-16.5e-6, 16.5e-6), rel=1e-6)
    assert window.scope.plots[FIELD].half_length == pytest.approx(30e-6)


def test_colours_and_names_follow_the_tree(window):
    window.document.apply(move_node_down(window.document.project, FIRST))
    # already before the next Frame: the curves went with their Probes
    curves = curves_of(window)
    assert curves["Midst"].colour == probe_colour(0) and curves["Upper"].colour == probe_colour(1)
    assert_shows(curves["Upper"], UPPER)
    settle()
    assert_shows(curves_of(window)["Upper"], UPPER)
    window.document.apply(replace_node(window.document.project, FIRST, replace(MIDST, name="")))
    settle()
    assert set(curves_of(window)) == {"Probe", "Upper"}


# ============================================
# LIVE
# ============================================


@pytest.mark.parametrize("playing", [False, True])
def test_the_curve_follows_a_dragged_probe_and_the_edit_comes_at_the_release(window, playing):
    document, jobs = window.document, len(window.worker.jobs)
    project = document.project
    if playing:
        window.player.play()
    document.select(FIRST)
    view = window.views.field_view
    start = position(view, 80e-6, 25e-6)
    press(view, start)
    seen = []
    for shift in (20, 40, 60):  # [px] downwards
        move(view, start + QPointF(0, shift))
        wait_for_frame(window)
        dragged = window.views.dragging.dragged[1]
        assert dragged.pose.y < 20e-6 and dragged != project.scene.probes[0]
        assert_shows(
            curves_of(window)["Upper"], dragged, window.player.last_frame.request.step_number
        )
        seen.append(curves_of(window)["Upper"].values)
        assert document.project is project
    assert not np.array_equal(seen[0], seen[1]) and not np.array_equal(seen[1], seen[2])
    release(view, start + QPointF(0, 60))
    settle()
    assert document.project.scene.probes[0] == dragged and window.views.dragging.dragged is None
    assert len(window.worker.jobs) == jobs and window.result is not None
    assert not window.views.field_view.frame_item.is_outdated


def test_the_curve_follows_a_probe_that_is_stretched_and_goes_back_when_that_is_cancelled(window):
    window.document.select(SECOND)
    settle()
    view = window.views.field_view
    viewport = view.plot_widget._viewport()[0]
    _, (handle,) = handles(
        window.document.project, SECOND, viewport.rectangle(0.0), viewport.pixel_size
    )
    start = position(view, handle.x, handle.y)
    press(view, start)
    move(view, start + QPointF(0, 45))
    wait_for_frame(window)
    dragged = window.views.dragging.dragged[1]
    assert dragged.length < 14e-6 and dragged.pose == MIDST.pose
    assert_shows(curves_of(window)["Midst"], dragged)
    QTest.keyClick(view.plot_widget, Qt.Key.Key_Escape)
    wait_for_frame(window)
    release(view, start)
    assert_shows(curves_of(window)["Midst"], MIDST)


def test_a_probe_snaps_into_the_focus_and_its_curve_with_it(window):
    """The curve is the one along the place in the focus, not the one under the cursor."""
    document, view = window.document, window.views.field_view
    marks = [
        mark
        for mark in scene_focal_marks(document.project.scene)
        if mark.kind is MarkKind.EXPECTED_FOCUS and mark.x > 30e-6
    ]
    (dot,) = marks  # [m] of the Lens at 30 µm, behind it
    turned = replace(UPPER, pose=replace(UPPER.pose, angle=0.4))
    document.apply(replace_node(document.project, FIRST, turned))
    document.select(FIRST)
    settle()
    start, goal = (position(view, *point) for point in ((80e-6, 20e-6), (dot.x, dot.y)))
    press(view, start)
    move(view, goal + QPointF(3, 0))
    QTest.qWait(60)
    path, dragged = window.views.dragging.dragged
    assert path == FIRST and (dragged.pose.x, dragged.pose.y) == pytest.approx(
        (dot.x, dot.y), rel=0, abs=1e-12
    )
    assert (dragged.pose.angle, dragged.length) == (0.4, UPPER.length)
    (line,) = [line for line in window.player.last_frame.request.probes if line.index == 0]
    assert line in window.views.probe_lines()
    ends = [
        (one + other) / 2 for one, other in zip(line.start, line.end, strict=True)
    ]  # [m] the middle of what the Scope shows
    assert ends == pytest.approx([dot.x, dot.y], rel=0, abs=1e-12)
    assert "at the expected focus of" in window.statusBar().currentMessage()
    move(view, goal + QPointF(3, 0), modifiers=Qt.KeyboardModifier.AltModifier)
    assert abs(window.views.dragging.dragged[1].pose.x - dot.x) > 1e-8
    release(view, goal + QPointF(3, 0))
    settle()
    probe = document.project.scene.probes[0]
    assert (probe.pose.x, probe.pose.y) == pytest.approx((dot.x, dot.y), rel=0, abs=1e-12)


def test_a_new_probe_has_a_curve_as_soon_as_it_is_over_a_view(window):
    show_views_on_screen(window)
    window.scope.move(3000, 3000)  # not in the way
    view = window.views.field_view
    item, point = BuilderItem.PROBE, position(view, 40e-6, 12e-6)
    carry_item(window, item, view, point + QPointF(9, 9), point)
    QTest.qWait(60)
    curve = curves_of(window)["Probe 1"]
    assert curve.colour == probe_colour(2) and len(window.document.project.scene.probes) == 2
    assert_shows(curve, window.views.dragging.dragged[1])
    drop_item(window, item, view, point)
    assert_shows(
        curves_of(window)["Probe 1"],
        node_at(window.document.project, THIRD),
    )


# ============================================
# WHOSE WAVES
# ============================================


def test_curves_are_greyed_out_with_the_images_and_get_their_colours_back(window):
    plots, document = window.scope.plots, window.document
    lens = node_at(document.project, LENS_PATH)
    moved = replace(lens, pose=replace(lens.pose, x=lens.pose.x + 1e-6))
    images = [view.frame_item for view in window.views.views]

    def outdated():
        shown = [plots[FIELD].outdated, plots[INTENSITY].outdated, window.scope.table.outdated]
        assert shown[:2] == [image.is_outdated for image in images] and shown[1] == shown[2]
        return shown[0]

    document.apply(replace_node(document.project, LENS_PATH, moved))
    assert not outdated()  # a quick Precompute replaces them without a flash of grey
    QTest.qWait(260)
    assert outdated()
    window.precomputes.precompute_now()
    settle()
    assert outdated()
    window.worker.preview()
    settle()
    assert not outdated() and set(curves_of(window)) == {"Upper", "Midst"}
    window.worker.finish()
    settle()
    assert not outdated()


def test_a_preview_brings_the_curves_of_its_own_step(window):
    document = window.document
    lens = node_at(document.project, LENS_PATH)
    document.apply(replace_node(document.project, LENS_PATH, replace(lens, radius_1=40e-6)))
    window.precomputes.precompute_now()
    settle()
    assert window.worker.jobs[-1].previews.views.probes != ()
    window.worker.preview()
    settle()
    assert_shows(curves_of(window)["Midst"], MIDST, STEP)


def test_without_a_source_there_are_no_curves(window):
    window.document.apply(switch_node(window.document.project, NodePath(NodeGroup.SOURCES, 0)))
    settle()
    assert curves_of(window) == {} and window.scope.isVisible()
    assert window.scope.plots[FIELD].end == 1.0


# ============================================
# THE SCALE
# ============================================


def test_the_scale_grows_and_only_new_waves_or_a_double_click_reset_it(window):
    plots = window.scope.plots

    def ends():
        return plots[FIELD].end, plots[INTENSITY].end

    assert ends() == (0.25, 0.08)  # 0.25 and 0.0625
    show_step(window, 1000)
    assert ends() == (0.5, 0.25)
    show_step(window, 100)
    assert ends() == (0.5, 0.25)
    window.change_display(gain=7.0)
    settle()
    assert ends() == (0.5, 0.25)
    QTest.mouseDClick(plots[FIELD], LEFT)
    settle()
    assert ends() == (0.05, 0.0025)
    show_step(window, 1000)
    lens = node_at(window.document.project, LENS_PATH)
    moved = replace(lens, pose=replace(lens.pose, x=lens.pose.x + 1e-6))
    window.document.apply(replace_node(window.document.project, LENS_PATH, moved))
    window.precomputes.precompute_now()
    assert ends() == (0.5, 0.25)
    window.worker.preview(200)  # on the way
    window.worker.jobs[-1].previews._on_the_way_from = -math.inf
    window.worker.preview(200)
    settle()
    assert ends() == (0.1, 0.01)
    window.worker.finish()  # of the same waves
    settle()
    assert ends() == (0.5, 0.25)


# ============================================
# POINTING
# ============================================


def point_at(plot, x, y):
    """The mouse moves to a pixel of a plot without a button."""
    where = QPointF(x, y)
    event = QMouseEvent(
        QEvent.Type.MouseMove,
        where,
        QPointF(plot.mapToGlobal(where)),
        NO_BUTTON,
        NO_BUTTON,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(plot, event)


def test_pointing_at_a_curve_shows_its_value_there(window):
    plot = window.scope.plots[FIELD]
    for name, at in (("Midst", 1e-6), ("Upper", -4e-6)):
        curve = curves_of(window)[name]
        value = float(np.interp(at, curve.positions, curve.values))
        x, y = plot.to_pixels(at, value)
        point_at(plot, float(x), float(y) + 3)
        found, position_there, value_there = plot.pointed_at()
        assert found.name == name and position_there == pytest.approx(at, abs=1e-12)
        assert value_there == pytest.approx(value)
        assert plot.value_text().startswith(f"{name}: ")
        plot.grab()  # draws it
    show_step(window, 520)  # under a cursor at rest
    assert plot.pointed_at()[2] == pytest.approx(value * 520 / STEP, rel=1e-3)
    point_at(plot, float(x), plot.plot_area().bottom() - 2)
    assert plot.pointed_at() is None and plot.value_text() == ""
    point_at(plot, float(x), float(y))
    QApplication.sendEvent(plot, QEvent(QEvent.Type.Leave))
    assert plot.pointed_at() is None


def test_a_dense_curve_is_pointed_at_anywhere_between_its_extremes(window):
    plot = window.scope.plots[FIELD]
    positions = np.linspace(-8e-6, 8e-6, 20_001)  # [m]
    wave = 0.2 * np.sin(positions * 2 * np.pi / 10e-9)
    plot.show_curves((Curve("Beam", probe_colour(0), positions, wave),), outdated=False)
    x, y = plot.to_pixels(np.array([2e-6]), np.array([0.15]))
    point_at(plot, float(x[0]), float(y[0]))
    assert plot.value_text().startswith("Beam: ")
    image = plot.grab().toImage()  # and it reaches its full height in every column
    colours = [image.pixelColor(int(x[0]) + 40, int(y[0]) + shift) for shift in (0, 5, 10)]
    assert all(colour.red() > 150 for colour in colours)


# ============================================
# SIZE AND PLACE
# ============================================


def drag_window(widget, start, shift):
    """Press at a pixel of a widget of the Scope, move by a shift [px], and release."""
    where, by = QPointF(widget.mapToGlobal(start)), QPointF(*shift)
    for kind, point, buttons in (
        (QEvent.Type.MouseButtonPress, where, LEFT),
        (QEvent.Type.MouseMove, where + by / 2, LEFT),
        (QEvent.Type.MouseMove, where + by, LEFT),
        (QEvent.Type.MouseButtonRelease, where + by, NO_BUTTON),
    ):
        button = NO_BUTTON if kind == QEvent.Type.MouseMove else LEFT
        local = QPointF(widget.mapFromGlobal(point))
        no_key = Qt.KeyboardModifier.NoModifier
        QApplication.sendEvent(widget, QMouseEvent(kind, local, point, button, buttons, no_key))
    settle()


def test_it_is_moved_by_its_title_and_resized_at_its_borders(window):
    scope = window.scope
    scope.setGeometry(100, 100, 500, 400)
    drag_window(scope.title_bar, QPointF(50, 10), (30, 45))
    assert scope.geometry() == QRect(130, 145, 500, 400)
    drag_window(scope, QPointF(498, 398), (40, 60))
    assert scope.geometry() == QRect(130, 145, 540, 460)
    drag_window(scope, QPointF(2, 200), (-20, 10))
    assert scope.geometry() == QRect(110, 145, 560, 460)
    drag_window(scope, QPointF(200, 1), (0, 20))
    assert scope.geometry() == QRect(110, 165, 560, 440)
    drag_window(scope, QPointF(2, 2), (900, 900))  # not smaller than its contents
    assert scope.geometry().bottomRight() == QRect(110, 165, 560, 440).bottomRight()
    assert scope.width() >= 380 and scope.height() >= 240


def test_it_rolls_up_to_its_title_bar_and_back(window):
    scope = window.scope
    scope.setGeometry(100, 100, 500, 420)
    QTest.mouseClick(scope.title_bar.roll_button, LEFT)
    settle()
    assert scope.rolled_up and scope.pos() == QPoint(100, 100) and scope.height() < 50
    assert scope.width() == 500 and scope.full_geometry() == QRect(100, 100, 500, 420)
    drag_window(scope, QPointF(200, scope.height() - 2), (0, 50))
    assert scope.height() < 50  # there is nothing to make higher
    show_step(window, 250)
    QTest.mouseClick(scope.title_bar.roll_button, LEFT)
    settle()
    assert scope.geometry() == QRect(100, 100, 500, 420)
    assert_shows(curves_of(window)["Midst"], MIDST, 250)
    QTest.mouseDClick(scope.title_bar, LEFT, pos=QPoint(50, 10))
    settle()
    assert scope.rolled_up


@pytest.mark.parametrize("rolled_up", [False, True])
def test_its_size_and_place_are_remembered(open_window, tmp_path, rolled_up):
    window = open_window(MIDST)
    window.scope.setGeometry(60, 70, 480, 410)
    window.scope.set_rolled_up(rolled_up)
    window.close()
    assert not window.scope.isVisible()
    again = open_window(MIDST)
    assert again.scope.geometry() == QRect(60, 70, 480, 410) and not again.scope.rolled_up


@pytest.mark.parametrize(
    "stored",
    [
        [5000, 100, 480, 410],  # on a screen that isn't there any more
        [-440, 100, 480, 410],  # hardly anything of it to take hold of
        [100, -30, 480, 410],  # its title bar above the screen
        [100, 790, 480, 410],
        [10**12, 0, 480, 410],
        [100, 100, 480],
        "left",
        [1.5, 2, 3, 4],
        None,
    ],
)
def test_a_place_where_its_title_cannot_be_reached_is_not_used(open_window, tmp_path, stored):
    UserSettings(tmp_path).write("scope", stored)
    window = open_window(MIDST)
    screen = window.screen().availableGeometry()
    assert screen.contains(window.scope.geometry())


def test_a_window_that_never_opened_leaves_the_place_as_it_is(open_window, tmp_path):
    UserSettings(tmp_path).write("scope", [60, 70, 480, 410])
    open_window().close()
    assert UserSettings(tmp_path).read("scope") == [60, 70, 480, 410]


def test_there_is_room_for_every_plot_and_row(open_window):
    window = open_window(MIDST)
    window.set_view_visible(FIELD, False)
    scope = window.scope
    scope.resize(400, scope.minimumSizeHint().height())
    settle()
    window.set_view_visible(FIELD, True)
    for _ in range(8):  # more than the table shows at once
        window.document.apply(duplicate_node(window.document.project, FIRST))
    settle()
    assert scope.height() >= scope.minimumSizeHint().height()
    for plot in scope.plots.values():
        assert plot.height() >= plot.minimumHeight()
    assert scope.table.height() >= 10 * scope.table.row_height
    drag(window.views.field_view, position(window.views.field_view, 5e-6, 5e-6))


@pytest.mark.parametrize("height", [90, 110, 150, 400])
@pytest.mark.parametrize("end", [0.001, 0.25, 1.0, 1.2, 80.0])
@pytest.mark.parametrize("quantity", [FIELD, INTENSITY])
def test_the_vertical_axis_always_has_a_number_above_zero(
    application, monkeypatch, quantity, end, height
):
    plot = CurvePlot(quantity)
    plot.resize(300, height)
    plot.show_axes(5e-6, end, with_positions=True)
    texts = []
    write = scope_plot._tick_text
    monkeypatch.setattr(
        scope_plot, "_tick_text", lambda *number: texts.append((number[0], write(*number))) or ""
    )
    plot.grab()
    vertical = texts[1 + max(i for i, (value, _) in enumerate(texts) if value == 5.0) :]
    assert any(0 < value <= 1.05 * end for value, _ in vertical)
    for value, text in vertical:
        assert float(text.replace("\N{MINUS SIGN}", "-")) == pytest.approx(value, rel=1e-9)


# ============================================
# BY WAVELENGTH
# ============================================

RED, GREEN, BLUE = 630e-9, 532e-9, 467e-9  # [m]
IN_COLOUR = ["Midst, 0.63 µm", "Midst, 0.532 µm", "Midst, 0.467 µm"]


def emit(window, wavelength):
    """Give the Source other light: a wavelength [m], None or the Spectrum. The Precompute of it is
    done at once."""
    path = NodePath(NodeGroup.SOURCES, 0)
    source = replace(node_at(window.document.project, path), wavelength=wavelength)
    selection = window.document.selection
    window.document.apply(replace_node(window.document.project, path, source))
    window.document.select(selection)
    window.precomputes.precompute_now()
    window.worker.finish()
    settle()
    show_step(window, STEP)
    wait_for_frame(window)


def press_by_wavelength(window):
    QTest.mouseClick(window.scope.title_bar.wavelength_button, LEFT)
    settle()
    wait_for_frame(window)


def test_the_selected_probe_has_a_curve_for_every_wavelength(window):
    """In the colours of the light and with numbers for each. The other Probe stays as it was, and
    so does everything once the button is up again."""
    emit(window, SPECTRUM)
    window.document.select(SECOND)
    before, rows_before = curves_of(window), window.scope.table.rows
    assert set(before) == {"Upper", "Midst"}
    press_by_wavelength(window)
    for quantity in (FIELD, INTENSITY):
        curves = curves_of(window, quantity)
        assert set(curves) == {"Upper", *IN_COLOUR}
        colours = [curves[name].colour.name() for name in IN_COLOUR]
        assert colours == ["#ff0000", "#00ff00", line_colour("#0000ff")]
        assert curves["Upper"].colour == probe_colour(0)
    together = sum(curves_of(window)[name].values for name in IN_COLOUR)
    np.testing.assert_allclose(together, before["Midst"].values, atol=1e-7)
    texts = row_texts_by_light(window)
    assert list(texts) == [("Upper", ""), *(("Midst", name[7:]) for name in IN_COLOUR)]
    peak = 0.0625  # [-] of all together
    for share, name in zip(window.worker.shares(3), IN_COLOUR, strict=True):
        assert float(texts["Midst", name[7:]][0]) == pytest.approx(share * peak, rel=0.01)
        middle = float(
            texts["Midst", name[7:]][1].removesuffix(" µm").replace("\N{MINUS SIGN}", "-")
        )
        assert abs(middle) <= 0.03  # [µm] a sample
    window.scope.grab()  # draws it
    press_by_wavelength(window)
    assert set(curves_of(window)) == {"Upper", "Midst"} and window.scope.table.rows == rows_before


def row_texts_by_light(window):
    table = window.scope.table
    return {(row.name, row.light): table.texts(row) for row in table.rows}


def test_the_split_follows_the_selection(window):
    emit(window, SPECTRUM)
    window.document.select(LENS_PATH)
    press_by_wavelength(window)
    assert set(curves_of(window)) == {"Upper", "Midst"}  # no Probe is selected
    window.document.select(FIRST)
    wait_for_frame(window)
    assert "Midst" in curves_of(window) and len(curves_of(window)) == 4
    window.document.select(SECOND)
    wait_for_frame(window)
    assert set(curves_of(window)) == {"Upper", *IN_COLOUR}
    window.document.select(None)
    settle()
    assert set(curves_of(window)) == {"Upper", "Midst"}


def test_the_button_is_greyed_out_with_a_single_wavelength(window):
    button = window.scope.title_bar.wavelength_button
    assert not button.isEnabled() and "only one wavelength" in button.toolTip()
    window.document.select(SECOND)
    emit(window, SPECTRUM)
    assert button.isEnabled()
    press_by_wavelength(window)
    assert len(curves_of(window)) == 4
    emit(window, None)
    assert not button.isEnabled() and set(curves_of(window)) == {"Upper", "Midst"}
    emit(window, SPECTRUM)
    assert button.isChecked() and len(curves_of(window)) == 4  # as it was


def test_the_button_never_takes_the_keyboard_and_rolls_up_with_the_scope(window):
    scope = window.scope
    assert scope.title_bar.wavelength_button.focusPolicy() is Qt.FocusPolicy.NoFocus
    scope.set_rolled_up(True)
    assert scope.title_bar.wavelength_button.isHidden()
    scope.set_rolled_up(False)
    assert not scope.title_bar.wavelength_button.isHidden()


def test_a_new_colour_shows_at_once(window):
    emit(window, SPECTRUM)
    window.document.select(SECOND)
    press_by_wavelength(window)
    scene = window.document.project.scene
    entries = (replace(scene.spectrum[0], colour="#ffaa00"), *scene.spectrum[1:])
    window.document.apply(
        replace_node(window.document.project, SCENE_PATH, replace(scene, spectrum=entries))
    )
    window.document.select(SECOND)
    settle()
    assert curves_of(window)[IN_COLOUR[0]].colour.name() == "#ffaa00"


def test_a_dragged_probe_stays_split(window):
    emit(window, SPECTRUM)
    window.document.select(SECOND)
    press_by_wavelength(window)
    view = window.views.field_view
    start = position(view, 90e-6, MIDDLE)
    press(view, start)
    move(view, start + QPointF(0, 8))
    move(view, start + QPointF(0, 30))
    settle()
    wait_for_frame(window)
    curve = curves_of(window)[IN_COLOUR[2]]
    assert abs(curve.positions[np.argmax(curve.values)]) > 0.5e-6  # [m] no longer in its middle
    release(view, start + QPointF(0, 30))


def test_a_long_name_leaves_room_for_the_wavelength(application, monkeypatch):
    """In the table, the name is cut and not the wavelength."""
    drawn = []
    row = ProbeRow(
        "A Probe with a name that is far too long for this window",
        "0.63 µm",
        colour=probe_colour(0),
        numbers=None,
    )
    table = ProbeTable()
    needed = table.fontMetrics().horizontalAdvance(row.name)  # [px]
    table.resize(400 + needed, 60)  # the numbers take more than 400 px
    table.show_rows((row,), with_numbers=True, outdated=False)

    class Painter(QPainter):
        def drawText(self, *arguments):  # noqa: N802 (Qt override)
            drawn.append(arguments[-1])
            super().drawText(*arguments)

    monkeypatch.setattr(scope_plot, "QPainter", Painter)
    table.grab()
    (name,) = (text for text in drawn if "0.63" in text)
    assert name.startswith("A") and name.endswith("…, 0.63 µm")
    drawn.clear()
    table.resize(200, 60)
    table.grab()
    assert "0.63 µm" in drawn  # no room for the name at all
