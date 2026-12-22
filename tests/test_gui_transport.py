"""The time slider and playback (SPEC §6, WP2.2): a click jumps to the moment under the cursor,
playing or paused, and dragging scrubs.

Offscreen, with a fake worker and a fake wall clock, so nothing depends on the machine's speed.
"""

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from gui_fakes import FakeClock, FakeDialogs, FakeWorker  # noqa: E402
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionSlider  # noqa: E402

from wave_dojo.app import steps_per_period  # noqa: E402
from wave_dojo.gui.editor_window import EditorWindow  # noqa: E402
from wave_dojo.model.project_json import load_project  # noqa: E402

EXAMPLE = Path(__file__).parents[1] / "examples/plano_convex_lens.json"


@pytest.fixture(scope="module")
def application():
    return QApplication.instance() or QApplication([])


def settle(application):
    """Let queued signals through, also those that each cause the next one."""
    for _ in range(5):
        application.processEvents()


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def window(application, clock, tmp_path):
    """A window that has just finished its Precompute and plays from step 0."""
    worker = FakeWorker()
    window = EditorWindow(worker, tmp_path, load_project(EXAMPLE), EXAMPLE, FakeDialogs())
    window.player._wall_clock = clock
    window.resize(2000, 900)
    window.show()
    window.start()
    worker.finish()
    application.processEvents()
    assert window.player.playing
    yield window
    window.close()


def mouse(slider, kind, x, buttons=Qt.MouseButton.LeftButton):
    """Send a left-button mouse event at x [px] in the slider, which may be a fraction."""
    position = QPointF(x, slider.height() / 2)
    button = Qt.MouseButton.NoButton if kind == QEvent.Type.MouseMove else Qt.MouseButton.LeftButton
    event = QMouseEvent(
        kind,
        position,
        slider.mapToGlobal(position),
        button,
        buttons,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(slider, event)


def press(slider, x):
    mouse(slider, QEvent.Type.MouseButtonPress, x)


def release(slider, x):
    mouse(slider, QEvent.Type.MouseButtonRelease, x, Qt.MouseButton.NoButton)


def position_of(slider, fraction):
    """x [px] of a fraction of the way the middle of the handle can travel."""
    start, end = slider.travel()
    return start + fraction * (end - start)


@pytest.mark.parametrize("playing", [True, False])
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
def test_a_click_on_the_time_slider_shows_that_moment_and_keeps_play_or_pause(
    window, application, clock, fraction, playing
):
    slider, player = window.transport.time_slider, window.player
    if not playing:
        player.pause()
    clock.now += 1.0  # [s]
    settle(application)
    x = position_of(slider, fraction)
    press(slider, x)
    release(slider, x)
    settle(application)

    last_step = window.result.last_step
    assert player.clock.step_number == pytest.approx(fraction * last_step, abs=1)
    assert player.last_frame.request.step_number == player.clock.step_number
    assert slider.value() == player.clock.step_number
    assert player.playing is playing

    # and from there it plays on, or stays
    clicked = player.clock.step_number
    clock.now += 2.0  # [s]
    speed = window.document.project.display.playback_speed  # [Periods/s]
    advance = 2.0 * speed * steps_per_period(window.document.project) if playing else 0.0
    assert player.clock.step_number == pytest.approx(clicked + advance, abs=1)


def test_a_real_click_puts_the_handle_under_the_cursor(window, application):
    slider = window.transport.time_slider
    window.player.pause()
    for x in (slider.width() // 4, slider.width() // 2, 3 * slider.width() // 4):
        QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(x, slider.height() // 2))
        option = QStyleOptionSlider()
        slider.initStyleOption(option)
        handle = slider.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, slider
        )
        assert handle.center().x() == pytest.approx(x, abs=1)  # [px]


def test_the_ends_of_the_slider_are_the_first_and_the_last_step(window):
    slider = window.transport.time_slider
    start, end = slider.travel()
    assert slider.value_at(start) == slider.value_at(0.0) == 0
    assert slider.value_at(end) == slider.value_at(slider.width()) == window.result.last_step


def test_a_click_on_the_moment_shown_a_tick_ago_is_not_lost(window, clock):
    """The clock runs on between two ticks, while the slider still shows the last one."""
    slider, player = window.transport.time_slider, window.player
    x = position_of(slider, 0.5)
    press(slider, x)
    release(slider, x)
    shown = slider.value()
    clock.now += 0.5  # [s] no tick in between
    press(slider, x)
    assert player.clock.step_number == shown
    release(slider, x)


def test_dragging_scrubs_and_playback_goes_on_from_where_it_ends(window, application, clock):
    slider, player = window.transport.time_slider, window.player
    last_step = window.result.last_step
    press(slider, position_of(slider, 0.2))
    assert not player.playing
    for fraction in (0.3, 0.6, 0.4):
        mouse(slider, QEvent.Type.MouseMove, position_of(slider, fraction))
        clock.now += 1.0  # [s] time passes, but the moment is held
        settle(application)
        player.tick()
        assert player.clock.step_number == pytest.approx(fraction * last_step, abs=1)
        assert slider.value() == player.clock.step_number
    release(slider, position_of(slider, 0.4))
    assert player.playing
    assert player.clock.step_number == pytest.approx(0.4 * last_step, abs=1)


def test_a_click_at_the_far_end_while_playing_stays_there(window):
    slider, player = window.transport.time_slider, window.player
    press(slider, slider.width())
    release(slider, slider.width())
    assert player.clock.step_number == window.result.last_step
    assert not player.playing
    player.toggle_play()  # pressing play there starts again, as before
    assert player.playing and player.clock.step_number == 0


def test_controls_do_nothing_without_a_precompute(application, tmp_path):
    window = EditorWindow(None, tmp_path, dialogs=FakeDialogs())
    try:
        window.show()
        settle(application)
        slider = window.transport.time_slider
        assert not slider.isEnabled() and not window.transport.play_button.isEnabled()
        press(slider, 100.0)
        release(slider, 100.0)
        window.player.toggle_play()
        window.player.restart()
        window.player.tick()
        assert not window.player.playing and slider.value() == 0
    finally:
        window.close()
