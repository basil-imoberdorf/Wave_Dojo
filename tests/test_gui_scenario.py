"""The acceptance scenario of milestone M2 (WP2.9): from an empty Project to a plano-convex Lens in
front of a plane wave through the interface alone, by dropping, dragging, typing and undoing, then
saved and opened again. The result must be the Scene that code builds, on the grid too.

Offscreen, with a fake worker. The numbers on the code side are typed here in SI units.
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
    LENS_PATH,
    SOURCE_PATH,
    Hands,
    add_item,
    drag,
    position,
    settle,
    show_views_on_screen,
)
from PySide6.QtCore import QPointF, Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import SCENE_PATH, SIMULATION_PATH, BuilderItem  # noqa: E402
from wave_dojo.gui import node_dragging  # noqa: E402
from wave_dojo.gui.dialogs import SaveChoice  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.model import (  # noqa: E402
    ContinuousWave,
    EdgeKind,
    Edges,
    Lens,
    LibraryMaterial,
    LineSource,
    Pose,
    Scene,
    Source,
)
from wave_dojo.raster import rasterize  # noqa: E402

CONTROL = Qt.KeyboardModifier.ControlModifier
LIGHT_SPEED = 299_792_458.0  # [m/s]
DESIGN_WAVELENGTH = 550e-9  # [m]
WAVE_PERIOD = DESIGN_WAVELENGTH / LIGHT_SPEED  # [s]
CELL_SIZE = 55e-9  # [m] 10 cells per wavelength


def scene_built_in_code() -> Scene:
    """Close to ``examples/plano_convex_lens.json``, with round numbers."""
    return Scene(
        width=56.32e-6,
        height=56.32e-6,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=(
            Lens(
                name="Lens 1",
                pose=Pose(9e-6, 28.16e-6),
                radius_1=17.1e-6,
                radius_2=math.inf,
                centre_thickness=4.8e-6,
                clear_aperture=22e-6,
                material=LibraryMaterial(name="N-BK7"),
            ),
        ),
        sources=(
            Source(
                name="Line Source 1",
                pose=Pose(3.3e-6, 28.16e-6),
                amplitude=1.0,
                shape=LineSource(length=20.9e-6, one_sided=False),
                time_signal=ContinuousWave(ramp_time=3 * WAVE_PERIOD),
            ),
        ),
    )


@pytest.fixture
def hands(tmp_path, monkeypatch):
    """A user in front of the window as it starts without a file."""
    errors = []  # Qt prints an exception raised in a slot and carries on
    monkeypatch.setattr(sys, "excepthook", lambda *arguments: errors.append(arguments))
    monkeypatch.setitem(pg.CONFIG_OPTIONS, "mouseRateLimit", 0)
    monkeypatch.setattr(node_dragging, "REPAINT_INTERVAL_MS", 0)
    application = QApplication.instance() or QApplication([])
    assert application is not None
    dialogs = FakeDialogs()
    window = EditorWindow(FakeWorker(), tmp_path / "user", dialogs=dialogs)
    window.show()
    window.activateWindow()
    window.start()
    show_views_on_screen(window)
    yield Hands(window, dialogs)
    dialogs.save_choice = SaveChoice.DISCARD
    window.close()
    assert errors == []


def test_from_an_empty_project_to_a_lens_with_a_plane_wave(hands, tmp_path):
    window, view = hands.window, hands.window.views.field_view
    assert hands.project.scene.sources == hands.project.scene.optical_elements == ()

    hands.click_node(SCENE_PATH)
    hands.type("56.32", "width")
    hands.type("56320 nm", "height")
    window.views.fit_scene()
    settle()

    add_item(window, BuilderItem.LINE_SOURCE, view, 5e-6, 20e-6)
    assert hands.document.selection == SOURCE_PATH
    hands.type("20.9", "shape", "length")
    hands.type("3.3", "pose", "x")
    hands.click(hands.line("pose", "y").centre_button)
    hands.click(hands.widget("shape", "one_sided"))

    add_item(window, BuilderItem.PLANO_CONVEX_LENS, view, 20e-6, 40e-6)
    assert hands.document.selection == LENS_PATH
    hands.type("17.1", "radius_1")
    hands.type("4.8", "centre_thickness")
    hands.type("0,022 mm", "clear_aperture")

    # with the mouse to about where it belongs, then exactly
    pose = hands.node.pose
    grabbed = position(view, pose.x, pose.y)
    target = position(view, 9e-6, 28.16e-6)
    drag(view, grabbed, (grabbed + target) / 2, target)
    assert (hands.node.pose.x, hands.node.pose.y) == pytest.approx((9e-6, 28.16e-6), abs=0.2e-6)
    hands.type("9", "pose", "x")
    hands.click(hands.line("pose", "y").centre_button)

    # dragged away by mistake
    before = hands.project
    drag(view, target, target + QPointF(20, 10), target + QPointF(60, 30))
    assert hands.node.pose.x > 10e-6
    hands.press(Qt.Key.Key_Z, CONTROL)
    assert hands.project == before

    hands.click_node(SIMULATION_PATH)
    hands.type("130", "duration")
    built = hands.project

    hands.dialogs.path_to_save = hands.dialogs.path_to_open = tmp_path / "lens.json"
    hands.press(Qt.Key.Key_S, CONTROL)
    hands.press(Qt.Key.Key_N, CONTROL)
    assert hands.project.scene.optical_elements == ()
    hands.press(Qt.Key.Key_O, CONTROL)
    assert hands.dialogs.asked == ["save as", "open"] and hands.dialogs.errors == []
    assert hands.project == built

    expected = scene_built_in_code()
    simulation = hands.project.simulation
    assert simulation.duration == pytest.approx(130 * WAVE_PERIOD, rel=1e-12, abs=0)
    scene = hands.project.scene
    # typed times go through the number of Periods, so they may differ in the last digit
    ramp_time = scene.sources[0].time_signal.ramp_time  # [s]
    assert ramp_time == pytest.approx(3 * WAVE_PERIOD, rel=1e-12, abs=0)
    source = replace(expected.sources[0], time_signal=ContinuousWave(ramp_time=ramp_time))
    assert scene == replace(expected, sources=(source,), cell_size=scene.cell_size)
    assert scene.cell_size == pytest.approx(CELL_SIZE, rel=1e-12, abs=0)

    on_grid, expected_on_grid = rasterize(scene), rasterize(expected)
    assert on_grid.layout.padded_shape == expected_on_grid.layout.padded_shape
    for name in ("coefficient", "reflective_mask", "damping"):
        np.testing.assert_array_equal(getattr(on_grid, name), getattr(expected_on_grid, name))
    # and what is on the grid is the Lens by its formulas: glass of the right area
    coefficient = on_grid.coefficient[~on_grid.reflective_mask]  # [-] 1/n²
    assert coefficient.min() == pytest.approx(1 / 1.5185**2, rel=1e-4)  # N-BK7 at 550 nm
    radius, half_aperture = 17.1e-6, 11e-6  # [m]
    flank = math.sqrt(radius**2 - half_aperture**2)  # [m] from the centre of curvature to the rim
    cap = radius**2 * math.asin(half_aperture / radius) - half_aperture * flank  # [m²]
    edge_thickness = 4.8e-6 - (radius - flank)  # [m]
    area = cap + 2 * half_aperture * edge_thickness  # [m²] 77.7 µm²
    cells = np.count_nonzero(coefficient < 1)  # [-] a cell at the surface counts whole
    assert cells * CELL_SIZE**2 == pytest.approx(area, rel=0.03, abs=0)

    # the Precompute of what was opened, and the moment shown for one of its steps
    window.worker.finish()
    settle()
    window.player.pause()
    window.player.seek(1000)
    settle()
    time = 1000 * 0.95 * math.sqrt(3 / 8) * CELL_SIZE / LIGHT_SPEED  # [s] SPEC §3.3
    text = window.transport.time_label.text()
    assert f"{time / WAVE_PERIOD:.2f} Periods ({time / 1e-15:.1f} fs)" in text
