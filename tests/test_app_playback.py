"""Playback clock, fixed colour scale, colormaps and Frame coalescing (SPEC §4.1, §6, WP1.10).

Pure Python: no GPU and no Qt.
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wave_dojo.app import (
    TABLE_SIZE,
    FramePipeline,
    FrameRequest,
    PlaybackClock,
    ViewRequest,
    available_colormaps,
    colormap_table,
    fixed_value_range,
    steps_per_period,
)
from wave_dojo.app.colormaps import MAGMA_ANCHORS, expand_anchors
from wave_dojo.model import FieldColormap, IntensityColormap
from wave_dojo.model.project_json import load_project
from wave_dojo.solver import Quantity
from wave_dojo.solver.scheme import COURANT_NUMBER

EXAMPLES = Path(__file__).parents[1] / "examples"


class FakeTime:
    """A wall clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 100.0  # [s]

    def __call__(self) -> float:
        return self.now


# ============================================
# CLOCK
# ============================================


def test_the_clock_advances_with_wall_clock_time_at_the_set_speed():
    time = FakeTime()
    clock = PlaybackClock(steps_per_period=29.8, last_step=10_000, speed=5.0, clock=time)
    assert clock.step_number == 0 and not clock.playing
    time.now += 1.0
    assert clock.step_number == 0  # paused: no motion
    clock.play()
    time.now += 1.0
    assert clock.step_number == 149  # 5 Periods × 29.8 steps
    time.now += 1 / 60
    assert clock.step_number == math.floor(149 + 149 / 60)


def test_slow_speeds_still_move_where_whole_steps_per_frame_would_stand_still():
    time = FakeTime()
    clock = PlaybackClock(steps_per_period=29.8, last_step=1000, speed=0.25, clock=time)
    clock.play()
    shown = []
    for _ in range(60):  # one second at 60 Frames per second
        time.now += 1 / 60
        shown.append(clock.step_number)
    assert shown[-1] == math.floor(0.25 * 29.8)  # 7 steps, although 0.12 rounds to 0 per Frame
    assert all(later >= earlier for earlier, later in zip(shown, shown[1:], strict=False))


def test_the_clock_stops_at_the_last_step_and_play_starts_over():
    time = FakeTime()
    clock = PlaybackClock(steps_per_period=30.0, last_step=300, speed=5.0, clock=time)
    clock.play()
    time.now += 10.0
    assert clock.step_number == 300
    assert not clock.playing
    time.now += 1.0
    assert clock.step_number == 300
    clock.play()
    assert clock.step_number == 0 and clock.playing


def test_seek_restart_and_speed_changes_keep_the_position_continuous():
    time = FakeTime()
    clock = PlaybackClock(steps_per_period=30.0, last_step=10_000, speed=2.0, clock=time)
    clock.play()
    time.now += 1.0
    assert clock.step_number == 60
    clock.speed = 4.0  # no jump at the change, faster afterwards
    assert clock.step_number == 60
    time.now += 1.0
    assert clock.step_number == 180
    clock.seek(5000)
    assert clock.step_number == 5000 and clock.playing
    clock.seek(-3)
    assert clock.step_number == 0
    clock.seek(99_999)
    assert clock.step_number == 10_000
    clock.pause()
    clock.restart()
    time.now += 1.0
    assert clock.step_number == 0 and not clock.playing


def test_the_clock_rejects_invalid_settings():
    with pytest.raises(ValueError):
        PlaybackClock(steps_per_period=0.0, last_step=10, speed=1.0)
    with pytest.raises(ValueError):
        PlaybackClock(steps_per_period=30.0, last_step=-1, speed=1.0)
    with pytest.raises(ValueError):
        PlaybackClock(steps_per_period=30.0, last_step=10, speed=0.0)


def test_steps_per_period_follows_from_the_cells_per_wavelength():
    project = load_project(EXAMPLES / "plano_convex_lens.json")  # 10 cells per wavelength
    # one Period is λ / c₀ = 10 dx / c₀, one step COURANT_NUMBER · dx / c₀
    assert steps_per_period(project) == pytest.approx(10 / COURANT_NUMBER)


# ============================================
# FIXED SCALE
# ============================================


def test_the_fixed_scale_spans_the_largest_source_amplitude_divided_by_the_gain():
    project = load_project(EXAMPLES / "double_slit.json")
    amplitude = max(abs(source.amplitude) for source in project.scene.sources)
    gain = project.display.gain
    assert gain == 4.0  # the example sets it, and the viewer must honour it
    assert fixed_value_range(project, Quantity.FIELD, gain) == (-amplitude / 4, amplitude / 4)
    assert fixed_value_range(project, Quantity.INTENSITY, gain) == (0.0, amplitude**2 / 4)
    without_sources = replace(project, scene=replace(project.scene, sources=()))
    assert fixed_value_range(without_sources, Quantity.FIELD, 1.0) == (-1.0, 1.0)
    with pytest.raises(ValueError):
        fixed_value_range(project, Quantity.FIELD, 0.0)


# ============================================
# COLORMAPS
# ============================================


def test_wildfire_shows_zero_as_black_at_the_centre_entry():
    table = colormap_table(FieldColormap.WILDFIRE)
    assert table.shape == (TABLE_SIZE, 4) and table.dtype == np.uint8
    assert np.array_equal(table[TABLE_SIZE // 2], [0, 0, 0, 255])
    assert np.all(table[:, 3] == 255)
    assert not table.flags.writeable


def test_magma_reproduces_the_matplotlib_table():
    table = colormap_table(IntensityColormap.MAGMA)
    # first and last entries of matplotlib's 256-entry magma
    assert np.array_equal(table[0, :3], [0, 0, 4])
    assert np.array_equal(table[-1, :3], [252, 253, 191])
    brightness = table[:, :3].astype(float) @ [0.2126, 0.7152, 0.0722]
    assert np.all(np.diff(brightness) >= -0.5)  # rises evenly, never visibly falls
    assert np.array_equal(expand_anchors(MAGMA_ANCHORS, TABLE_SIZE), table)


def test_colormaps_of_later_milestones_say_so():
    assert set(available_colormaps()) == {FieldColormap.WILDFIRE, IntensityColormap.MAGMA}
    with pytest.raises(NotImplementedError, match="M2"):
        colormap_table(IntensityColormap.JET)


# ============================================
# FRAME PIPELINE
# ============================================


def frame_request(step: int, gain: float = 1.0) -> FrameRequest:
    view = ViewRequest(
        quantity=Quantity.FIELD,
        view=(0.0, 0.0, 1e-5, 1e-5),
        output_size=(100, 100),
        colormap=FieldColormap.WILDFIRE,
        value_range=(-1 / gain, 1 / gain),
    )
    return FrameRequest(step_number=step, views=(view,))


def test_at_most_one_frame_is_in_flight_and_the_newest_waiting_request_wins():
    sent = []
    pipeline = FramePipeline(sent.append)
    pipeline.request(frame_request(1))
    pipeline.request(frame_request(2))
    pipeline.request(frame_request(3))
    assert [request.step_number for request in sent] == [1]
    assert pipeline.busy
    pipeline.completed()
    assert [request.step_number for request in sent] == [1, 3]  # 2 was overtaken
    pipeline.completed()
    assert not pipeline.busy
    pipeline.completed()  # nothing waiting: nothing sent
    assert len(sent) == 2


def test_repeated_requests_are_skipped_unless_something_changed():
    sent = []
    pipeline = FramePipeline(sent.append)
    pipeline.request(frame_request(5))
    pipeline.completed()
    pipeline.request(frame_request(5))  # the Frame on screen already
    assert len(sent) == 1
    pipeline.request(frame_request(5, gain=2.0))  # same step, new scale
    assert len(sent) == 2
    pipeline.request(frame_request(6))
    pipeline.request(frame_request(5, gain=2.0))  # back to the one in flight: drop the 6
    pipeline.completed()
    assert len(sent) == 2
    pipeline.reset()  # a new Precompute: the same request means new content
    pipeline.request(frame_request(5, gain=2.0))
    assert len(sent) == 3
    pipeline.completed()
    pipeline.request(frame_request(5, gain=2.0), force=True)
    assert len(sent) == 4


def test_a_failed_submit_leaves_the_pipeline_free():
    def refuse(request):
        raise RuntimeError("the SimulationWorker is closed")

    pipeline = FramePipeline(refuse)
    with pytest.raises(RuntimeError):
        pipeline.request(frame_request(1))
    assert not pipeline.busy
