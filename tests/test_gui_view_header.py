"""The header strips of the two views (SPEC §6, WP2.3): the controls change the Display settings
and follow them, linked and unlinked, and the colour bar belongs to the Frame on screen.

Offscreen, with a fake worker, so no GPU is needed. Only the layout at 600 px is measured with the
real platform's fonts, as the offscreen ones are wider.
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
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from wave_dojo.app import (  # noqa: E402
    Edit,
    automatic_colour,
    colormap_table,
    linear_light,
)
from wave_dojo.app.precompute_controller import EDIT_DELAY  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.gui.view_header import (  # noqa: E402
    COLOUR_BAR_HEIGHT,
    ColourBar,
    format_number,
)
from wave_dojo.model import (  # noqa: E402
    SPECTRUM,
    DisplaySettings,
    FieldColormap,
    IntensityColormap,
    ScaleMode,
)
from wave_dojo.model.project_json import load_project  # noqa: E402
from wave_dojo.solver import Quantity  # noqa: E402

EXAMPLE = Path(__file__).parents[1] / "examples/plano_convex_lens.json"

NARROW_SCENARIO = """
import json
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QWidget
from wave_dojo.gui.theme import apply_dark_theme
from wave_dojo.gui.view_header import ViewHeader
from wave_dojo.model import DisplaySettings, FieldColormap
from wave_dojo.solver import Quantity

application = QApplication([])
apply_dark_theme(application)
report = {}
for quantity in Quantity:
    header = ViewHeader(quantity)
    header.show_display(DisplaySettings(field_colormap=FieldColormap.RED_WHITE_BLUE, gain=0.0112))
    header.resize(600, header.sizeHint().height())
    header.layout().activate()
    parts = header.findChildren(QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly)
    children = [widget for widget in parts if not widget.isHidden()]
    report[quantity] = {
        "minimum_width": header.minimumSizeHint().width(),
        "height": header.sizeHint().height(),
        "children": [
            [type(child).__name__, *child.geometry().getRect(), child.minimumSizeHint().width()]
            for child in children
        ],
    }
print(json.dumps(report))
"""


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


def settle(application):
    for _ in range(5):
        application.processEvents()


@pytest.fixture
def window(application, tmp_path):
    """A window with a finished Precompute, paused at step 0."""
    worker = FakeWorker()
    window = EditorWindow(worker, tmp_path, load_project(EXAMPLE), EXAMPLE, FakeDialogs())
    window.resize(1600, 1000)
    window.show()
    window.start()
    worker.finish()
    settle(application)
    window.player.pause()
    window.player.seek(0)
    settle(application)
    yield window
    window.close()


def headers(window):
    return window.views.field_view.header, window.views.intensity_view.header


def display_of(window) -> DisplaySettings:
    return window.document.project.display


def choose_colormap(box, index: int) -> None:
    """Pick an entry of the dropdown with the keyboard, as a user would."""
    box.showPopup()
    box.view().setCurrentIndex(box.model().index(index, 0))
    QTest.keyClick(box.view(), Qt.Key.Key_Return)


# ============================================
# The controls
# ============================================


def test_the_colormap_dropdowns(window, application):
    field, intensity = headers(window)
    names = [
        [header.colormap_box.itemText(index) for index in range(header.colormap_box.count())]
        for header in (field, intensity)
    ]
    assert names == [
        ["Red-Black-Blue", "Red-White-Blue", "Icefire", "Managua", "Vanimo", "Colours of light"],
        ["Magma", "Jet", "Viridis", "Inferno", "Plasma", "Colours of light"],
    ]
    tooltip = field.colormap_box.toolTip()
    choose_colormap(field.colormap_box, 1)
    choose_colormap(intensity.colormap_box, 1)
    window.player.tick()  # as the timer does
    settle(application)
    assert display_of(window).field_colormap is FieldColormap.RED_WHITE_BLUE
    assert display_of(window).intensity_colormap is IntensityColormap.JET
    requests = window.player.last_frame.request.views
    assert [request.colormap for request in requests] == [
        FieldColormap.RED_WHITE_BLUE,
        IntensityColormap.JET,
    ]
    assert not window.document.has_unsaved_changes  # Display settings don't ask to be saved
    # what each one is good for: in the list, and of the present one on the box
    assert "black" in tooltip and "white" in field.colormap_box.toolTip()
    role = Qt.ItemDataRole.ToolTipRole
    assert all(field.colormap_box.itemData(index, role) for index in range(len(FieldColormap)))


def with_spectrum(window, *colours) -> None:
    """Let the Source emit the Spectrum, whose entries have these colours or automatic ones."""
    project = window.document.project
    scene = project.scene
    (source,) = scene.sources
    entries = tuple(
        replace(entry, colour=colour)
        for entry, colour in zip(scene.spectrum, colours or (None,) * 3, strict=True)
    )
    scene = replace(scene, sources=(replace(source, wavelength=SPECTRUM),), spectrum=entries)
    project = replace(project, scene=scene)
    window.document.apply(Edit(project=project, selection=None, label="Change the light"))


def shown_requests(window, application):
    """What the views ask for once the waves of the present Scene are there."""
    if window.precomputes.current_run is None:
        window.precomputes.precompute_now()  # without the delay after an edit
        window.worker.finish()
    settle(application)
    window.player.tick()
    settle(application)
    return window.player.last_frame.request.views


RED, GREEN, BLUE = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)  # [-] light


def test_several_wavelengths_have_their_own_choice_of_colormap(window, application):
    field, intensity = headers(window)
    assert all(request.light_colours is None for request in shown_requests(window, application))
    with_spectrum(window)
    assert field.colormap_box.currentText() == "Colours of light"
    requests = shown_requests(window, application)
    assert [request.colormap for request in requests] == [
        FieldColormap.COLOURS_OF_LIGHT,
        IntensityColormap.COLOURS_OF_LIGHT,
    ]
    # the longest wavelength first, as in the solver
    assert all(request.light_colours.of_waves == (RED, GREEN, BLUE) for request in requests)
    assert [request.value_range for request in requests] == [(0.0, 1.0), (0.0, 1.0)]
    assert field.colour_bar.texts == ("0", "1")
    choose_colormap(intensity.colormap_box, 1)
    requests = shown_requests(window, application)
    assert requests[1].colormap is IntensityColormap.JET and requests[1].light_colours is None
    window.document.undo()  # back to one wavelength, and to what was chosen for it
    assert field.colormap_box.currentText() == "Red-Black-Blue"
    assert intensity.colormap_box.currentText() == "Magma"
    window.document.redo()
    assert intensity.colormap_box.currentText() == "Jet"


def test_a_single_wavelength_can_be_shown_in_its_colour(window, application):
    field, _ = headers(window)
    choose_colormap(field.colormap_box, field.colormap_box.count() - 1)
    display = display_of(window)
    assert display.field_colormap is FieldColormap.COLOURS_OF_LIGHT
    request, other = shown_requests(window, application)
    wavelength = window.document.project.scene.design_wavelength  # [m]
    assert request.light_colours.of_waves == (linear_light(automatic_colour(wavelength)),)
    assert other.light_colours is None


def test_a_new_colour_shows_without_a_precompute(window, application):
    with_spectrum(window)
    shown_requests(window, application)
    run, jobs = window.player.run, len(window.worker.jobs)
    with_spectrum(window, "#ffffff", None, None)
    QTest.qWait(round(3000 * EDIT_DELAY))  # [ms]
    field, _ = shown_requests(window, application)
    assert len(window.worker.jobs) == jobs and window.player.run is run
    assert field.light_colours.of_waves == ((1.0, 1.0, 1.0), GREEN, BLUE)
    assert not window.views.field_view.frame_item.is_outdated


def test_linked_controls_move_together_and_unlinked_ones_do_not(window):
    field, intensity = headers(window)
    assert field.link_button.isChecked() and intensity.link_button.isChecked()
    intensity.gain_slider.setValue(20)  # one decade up
    assert display_of(window).gain == pytest.approx(10.0)
    assert field.gain_slider.value() == 20 and field.gain_label.text() == "10"
    field.auto_button.click()
    assert display_of(window).scale_mode is ScaleMode.AUTO
    assert field.auto_button.isChecked() and intensity.auto_button.isChecked()

    intensity.link_button.click()
    assert not field.link_button.isChecked() and not intensity.link_button.isChecked()
    display = display_of(window)
    assert display.intensity_gain == display.gain == pytest.approx(10.0)
    assert display.intensity_scale_mode is display.scale_mode is ScaleMode.AUTO

    field.gain_slider.setValue(0)
    intensity.auto_button.click()
    display = display_of(window)
    assert (display.gain, display.scale_mode) == (1.0, ScaleMode.AUTO)
    assert display.intensity_gain == pytest.approx(10.0)
    assert display.intensity_scale_mode is ScaleMode.FIXED
    assert (field.gain_label.text(), intensity.gain_label.text()) == ("1", "10")
    assert field.auto_button.isChecked() and not intensity.auto_button.isChecked()

    field.link_button.click()  # linking again takes the Field view's
    display = display_of(window)
    assert display.intensity_gain is None and display.intensity_scale_mode is None
    assert (display.gain, display.scale_mode) == (1.0, ScaleMode.AUTO)
    assert intensity.gain_slider.value() == 0 and intensity.auto_button.isChecked()


def test_showing_the_settings_does_not_round_them(window):
    display = replace(
        display_of(window), gain=1.05, intensity_gain=333.3, intensity_scale_mode=ScaleMode.FIXED
    )
    window.document.set_display(display)
    assert display_of(window) == display
    field, intensity = headers(window)
    assert (field.gain_label.text(), intensity.gain_label.text()) == ("1.05", "333")
    assert intensity.gain_slider.value() == intensity.gain_slider.maximum()  # beyond its end


def test_the_last_view_has_a_button_that_brings_the_other_back_instead_of_closing(
    window, application
):
    views, all_headers = window.views.views, headers(window)
    for closed, last in ((0, 1), (1, 0)):
        for header in all_headers:
            assert header.close_button.isVisible() and not header.reopen_button.isVisible()
        all_headers[closed].close_button.click()
        settle(application)
        assert window.views.visible_views == (views[last],)
        shown = display_of(window)
        assert [shown.field_view_visible, shown.intensity_view_visible] == [last == 0, last == 1]
        header = all_headers[last]
        assert header.reopen_button.isVisible() and not header.close_button.isVisible()
        assert header.reopen_button.geometry().right() == header.width() - 1  # where the × was
        title = ("Field view", "Intensity view")[closed]
        assert header.reopen_button.toolTip() == f"Bring the {title} back"
        header.reopen_button.click()
        settle(application)
        assert window.views.visible_views == views
        assert display_of(window).field_view_visible and display_of(window).intensity_view_visible


def test_the_view_menu_brings_a_view_back_too(window, application):
    field, intensity = headers(window)
    field.close_button.click()
    window.view_actions[Quantity.FIELD].trigger()
    settle(application)
    assert len(window.views.visible_views) == 2 and intensity.close_button.isVisible()


def test_a_click_on_a_control_leaves_the_keyboard_with_the_view(window, application):
    window.activateWindow()
    window.views.field_view.setFocus()
    settle(application)
    focused = QApplication.focusWidget()
    assert focused is window.views.field_view.plot_widget
    field, _ = headers(window)
    for control in (field.auto_button, field.link_button, field.gain_slider):
        QTest.mouseClick(control, Qt.MouseButton.LeftButton)
        assert QApplication.focusWidget() is focused
    QTest.keyClick(focused, Qt.Key.Key_Space)
    assert window.player.playing


# ============================================
# The colour bar
# ============================================


def test_the_colour_bar_shows_the_range_of_the_frame_on_screen_not_of_the_next(window, application):
    bars = [header.colour_bar for header in headers(window)]
    assert [bar.texts for bar in bars] == [("−1", "1"), ("0", "1")]
    shown = window.player.last_frame
    window.change_display(gain=4.0, field_colormap=FieldColormap.ICEFIRE)
    window.player.tick()  # the next Frame is computed, but has not arrived yet
    assert window.player.last_frame is shown
    assert [bar.texts for bar in bars] == [("−1", "1"), ("0", "1")]
    assert bars[0].colormap is FieldColormap.RED_BLACK_BLUE
    settle(application)
    assert window.player.last_frame is not shown
    assert [bar.texts for bar in bars] == [("−0.25", "0.25"), ("0", "0.0625")]
    assert bars[0].colormap is FieldColormap.ICEFIRE


def test_with_the_auto_scale_the_colour_bar_follows_every_frame(window, application):
    bars = [header.colour_bar for header in headers(window)]
    window.change_display(scale_mode=ScaleMode.AUTO, gain=2.0)
    for step, expected in (
        (50, [("−0.25", "0.25"), ("0", "0.125")]),  # largest value 0.5, over 2 and over 4
        (200, [("−1", "1"), ("0", "0.5")]),
        (0, [("−0.5", "0.5"), ("0", "0.25")]),  # nothing there: the fixed scale at Gain 2
    ):
        window.player.seek(step)
        settle(application)
        assert window.player.last_frame.request.step_number == step
        assert [bar.texts for bar in bars] == expected


def test_the_colour_bar_counts_in_the_largest_source_amplitude(application, tmp_path):
    project = load_project(EXAMPLE)
    (source,) = project.scene.sources
    scene = replace(project.scene, sources=(replace(source, amplitude=-2.0),))
    worker = FakeWorker()
    window = EditorWindow(worker, tmp_path, replace(project, scene=scene), None, FakeDialogs())
    try:
        window.show()
        window.start()
        worker.finish()
        settle(application)
        requests = window.player.last_frame.request.views
        assert [request.value_range for request in requests] == [(-2.0, 2.0), (0.0, 4.0)]
        assert [header.colour_bar.texts for header in headers(window)] == [("−1", "1"), ("0", "1")]
    finally:
        window.close()


def test_without_a_frame_the_colour_bar_shows_the_colormap_without_numbers(window, application):
    window.file_menu.new()
    settle(application)
    bar = headers(window)[0].colour_bar
    assert bar.texts is None and bar.colormap is FieldColormap.RED_BLACK_BLUE
    window.change_display(field_colormap=FieldColormap.RED_WHITE_BLUE)
    assert bar.texts is None and bar.colormap is FieldColormap.RED_WHITE_BLUE


def test_the_colour_bar_is_painted_from_low_to_high(application):
    bar = ColourBar(Quantity.FIELD)
    bar.resize(bar.sizeHint())
    bar.show_range(FieldColormap.RED_WHITE_BLUE, (-1.0, 1.0))
    picture = bar.grab().toImage()
    table = colormap_table(FieldColormap.RED_WHITE_BLUE)
    assert bar.shows_unit
    gradient_width = bar.width() - bar._width_beside_gradient - bar._unit_width  # [px]
    start = bar._low_width + 5
    middle_y = bar.height() // 2
    for fraction, entry in ((0.03, 8), (0.5, 128), (0.97, 248)):
        pixel = picture.pixelColor(QPoint(round(start + fraction * gradient_width), middle_y))
        assert (pixel.red(), pixel.green(), pixel.blue()) == pytest.approx(
            tuple(int(value) for value in table[entry, :3]), abs=12
        )
    assert bar.height() >= COLOUR_BAR_HEIGHT


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.0, "0"),
        (1.0, "1"),
        (-1.0, "−1"),
        (1 / 16, "0.0625"),
        (1 / 3, "0.333"),
        (12.589, "12.6"),
        (999.7, "1e3"),
        (1e4, "1e4"),
        (1 / 900, "1.1e-3"),
        (-3.21e-10, "−3.2e-10"),
        (float("inf"), "inf"),
    ],
)
def test_numbers_are_short(value, text):
    assert format_number(value) == text


# ============================================
# Layout
# ============================================


def test_the_headers_fit_into_a_view_600_pixels_wide():
    """On the real platform, for its fonts. No window appears."""
    completed = subprocess.run(
        [sys.executable, "-c", NARROW_SCENARIO],
        env={name: value for name, value in os.environ.items() if name != "QT_QPA_PLATFORM"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    print(report)
    for header in report.values():
        assert header["minimum_width"] <= 600
        assert header["height"] <= 30  # the row that pyqtgraph's title took
        children = sorted(header["children"], key=lambda child: child[1])
        assert len(children) == 11
        for (_, x, _, width, *_), (_, next_x, *_) in zip(children, children[1:], strict=False):
            assert x + width <= next_x  # no two overlap
        for name, x, y, width, height, minimum_width in children:
            assert x >= 0 and x + width <= 600 and y >= 0 and y + height <= header["height"], name
            assert width >= minimum_width, name  # nothing is cut off


def test_a_narrow_colour_bar_leaves_out_the_unit_and_nothing_else(application):
    bar = ColourBar(Quantity.FIELD)
    bar.show_range(FieldColormap.RED_WHITE_BLUE, (-8.8e-10, 8.8e-10))  # the widest numbers
    pictures = []
    for width in (bar.minimumWidth(), bar.minimumWidth() + bar._unit_width):
        bar.resize(width, 24)
        pictures.append(bar.grab().toImage())
    assert "A<sub>max</sub>" in bar.toolTip()
    narrow, wide = pictures
    assert bar.shows_unit
    same = narrow.rect().adjusted(0, 0, -1, 0)
    assert narrow.copy(same) == wide.copy(same)  # numbers and gradient are where they were


def test_both_headers_line_up(window):
    field, intensity = headers(window)
    for name in ("colormap_box", "gain_slider", "auto_button", "raw_values_button", "close_button"):
        ours, theirs = getattr(field, name).geometry(), getattr(intensity, name).geometry()
        assert (ours.x(), ours.width()) == (theirs.x(), theirs.width()), name
