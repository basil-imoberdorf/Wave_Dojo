"""Playback clock and Frame coalescing (SPEC §4.1, WP1.10).

Pure Python: no GPU and no Qt.
"""

import math
from pathlib import Path

import pytest

from wave_dojo.app import (
    FramePipeline,
    FrameRequest,
    Moment,
    PlaybackClock,
    ViewRequest,
    steps_per_period,
)
from wave_dojo.app.playback import step_at
from wave_dojo.model import FieldColormap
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


@pytest.mark.parametrize(
    ("moment", "step_number"),
    [(0.0, 0), (2.4e-16, 2), (2.6e-16, 3), (9.99e-14, 999), (1e-13, 1000), (5e-13, 1000)],
)
def test_a_moment_is_shown_by_the_nearest_step_or_by_the_end(moment, step_number):
    assert step_at(moment, time_step=1e-16, last_step=1000) == step_number  # [s], [s], [-]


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


def test_seek_and_speed_changes_keep_the_position_continuous():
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
    clock.seek(0)
    time.now += 1.0
    assert clock.step_number == 0 and not clock.playing


@pytest.mark.parametrize("playing", [True, False])
def test_a_moment_is_the_same_time_on_another_grid(playing):
    wall_clock = FakeTime()
    clock = PlaybackClock(steps_per_period=20, last_step=1000, speed=1, clock=wall_clock)
    clock.go_to(Moment(time=5e-15, playing=playing), time_step=1.1e-17)  # [s]
    assert clock.step_number == 455  # 5e-15 / 1.1e-17 = 454.5…, the nearest step
    assert clock.playing is playing
    wall_clock.now += 1.0  # [s]
    assert clock.step_number == (475 if playing else 455)


def test_a_moment_beyond_the_end_shows_the_last_step_and_stays():
    clock = PlaybackClock(steps_per_period=20, last_step=100, speed=1, clock=FakeTime())
    clock.go_to(Moment(time=1e-14, playing=True), time_step=1e-17)  # [s] step 1000
    assert clock.step_number == 100 and not clock.playing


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
# FRAME PIPELINE
# ============================================


def frame_request(step: int, gain: float = 1.0) -> FrameRequest:
    view = ViewRequest(
        quantity=Quantity.FIELD,
        view=(0.0, 0.0, 1e-5, 1e-5),
        output_size=(100, 100),
        colormap=FieldColormap.RED_BLACK_BLUE,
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


def test_a_failed_submit_leaves_the_pipeline_free():
    def refuse(request):
        raise RuntimeError("the SimulationWorker is closed")

    pipeline = FramePipeline(refuse)
    with pytest.raises(RuntimeError):
        pipeline.request(frame_request(1))
    assert not pipeline.busy
