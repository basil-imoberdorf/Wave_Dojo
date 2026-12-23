"""Previews of a running Precompute (SPEC §4.1, WP3.5): which steps they show, that they change
nothing in the Precompute, and what they cost.

The Simulation runs on the test's main thread, on every solver (``solver_class``). Which Preview
reaches the screen is decided by the controller and the views: test_app_precompute_controller.py
and test_gui_precompute.py.
"""

import math
import statistics
import threading
from dataclasses import replace

import numpy as np
import pytest
from test_app_simulation import (
    colourful_project,
    example_project,
    room_for_five,
    room_for_five_of_three,
    small_project,
)

from wave_dojo.app import (
    FrameRequest,
    Previews,
    PreviewViews,
    Simulation,
    ViewRequest,
    measure_machine,
    render_frame,
    simulation,
)
from wave_dojo.model import FieldColormap, IntensityColormap
from wave_dojo.solver import Quantity, stable_time_step
from wave_dojo.solver.rendering import AutomaticRange

NEVER, ALWAYS = math.inf, -math.inf  # [s] from when on the waves on their way show


def views_of(project, zoom=1.0):
    """Both views on the whole Scene or a part of it, the Intensity view with the auto scale."""
    width, height = project.scene.width / zoom, project.scene.height / zoom  # [m]
    area = (0.0, 0.0, width, height)
    field = ViewRequest(Quantity.FIELD, area, (90, 75), FieldColormap.RED_BLACK_BLUE, (-1.0, 1.0))
    intensity = ViewRequest(
        Quantity.INTENSITY,
        area,
        (60, 50),
        IntensityColormap.INFERNO,
        AutomaticRange(fallback=(0.0, 1.0)),
    )
    return PreviewViews(at_the_moment=(field, intensity), on_the_way=(field,))


def time_of(project, step_number):
    """The simulated time [s] of a step."""
    return step_number * stable_time_step(project.scene.cell_size)


def make_previews(project, step_number, on_the_way_from=NEVER, clock=lambda: 0.0):
    """Previews of a step, and the list of the Frames they deliver."""
    frames = []
    previews = Previews(time_of(project, step_number), on_the_way_from, frames.append, clock)
    previews.views = views_of(project)
    return previews, frames


def steps_of(frames):
    return [frame.request.step_number for frame in frames]


def assert_same_images(frame, expected):
    for image, expected_image in zip(frame.images, expected.images, strict=True):
        np.testing.assert_array_equal(image.pixels, expected_image.pixels)
        assert image.value_range == expected_image.value_range


@pytest.fixture(scope="module")
def small_simulation(solver_class):
    # no calibration: the interval follows from the memory
    simulation = Simulation(solver_factory=solver_class, memory_limit=room_for_five)
    yield simulation
    simulation.close()


# ============================================
# WHICH STEPS
# ============================================


@pytest.mark.parametrize("step_number", [0, 1, 100, 102, 305, 599, 600])
def test_the_moment_is_shown_once_and_looks_like_the_frame_of_the_finished_run(
    small_simulation, step_number
):
    """Before, at and after Checkpoints, in the middle of a launch, at rest and at the end."""
    project = small_project()
    previews, frames = make_previews(project, step_number)
    assert small_simulation.precompute(project, previews=previews).completed
    assert steps_of(frames) == [step_number]
    request = FrameRequest(step_number, previews.views.at_the_moment)
    assert_same_images(frames[0], render_frame(small_simulation, request))


def test_a_moment_beyond_the_end_shows_the_end(small_simulation):
    project = small_project()
    previews, frames = make_previews(project, 5000)
    assert small_simulation.precompute(project, previews=previews).last_step == 600
    assert steps_of(frames) == [600]


def test_the_moment_is_a_time_and_not_a_step(solver_class):
    """The new run may have another Δt: 2.9 times the cells per wavelength, 2.9 times the steps."""
    project = small_project()
    previews, frames = make_previews(project, 200)
    finer = replace(project.scene, cell_size=project.scene.cell_size / 2.9)
    finer = replace(project, scene=finer)
    simulation = Simulation(solver_factory=solver_class, memory_limit=lambda held: 10**9)  # [byte]
    try:
        simulation.precompute(finer, previews=previews)
    finally:
        simulation.close()
    assert steps_of(frames) == [580]
    assert time_of(finer, 580) == pytest.approx(time_of(project, 200), rel=1e-12, abs=0)


def test_without_a_visible_view_nothing_is_drawn(small_simulation):
    previews, frames = make_previews(small_project(), 200, on_the_way_from=ALWAYS)
    previews.views = PreviewViews()
    assert small_simulation.precompute(small_project(), previews=previews).completed
    assert frames == []


class SlowSolver:
    """A solver's step number and render, for ``Previews`` alone."""

    def __init__(self) -> None:
        self.step_number = 0  # [-]

    def render(self, view, output_size, quantity, colormap, value_range, interpolated):
        return quantity


def test_the_waves_on_their_way_show_from_a_time_on_and_about_every_33_ms():
    """Chunks of 25 ms and drawing in 4 ms, the moment not reached before 0.7 s."""
    now = 0.0  # [s]
    project = small_project()
    previews, frames = make_previews(project, 240, on_the_way_from=0.3, clock=lambda: now)
    previews.begin(stable_time_step(project.scene.cell_size), 600)
    solver, times = SlowSolver(), []
    while solver.step_number < 600:
        solver.step_number += 10
        now += 0.025
        count = len(frames)
        previews.draw_if_due(solver, margin=0.0125)
        if len(frames) > count:
            times.append(now)
            now += 0.004
    assert times[0] == pytest.approx(0.3, abs=0.013) and steps_of(frames)[-1] == 240
    assert steps_of(frames) == sorted(steps_of(frames))  # nothing after the moment
    intervals = np.diff(times)
    assert len(times) > 10 and 0.02 < min(intervals) and max(intervals) < 0.04
    on_the_way = [frame.images for frame in frames[:-1]]
    assert set(on_the_way) == {(Quantity.FIELD,)}  # the ranges that are held
    assert frames[-1].images == (Quantity.FIELD, Quantity.INTENSITY)


# ============================================
# THE PRECOMPUTE STAYS THE SAME
# ============================================


@pytest.mark.parametrize("step_number", [1, 100, 305, 409, 600])
def test_previews_change_neither_the_checkpoints_nor_the_bits(
    solver_class, small_simulation, step_number
):
    """With a Preview after every chunk on the way, and another zoom after every one of them, so
    that the waves go back to the moment at every Checkpoint after it."""
    check_that_previews_change_nothing(
        small_simulation,
        Simulation(solver_factory=solver_class, memory_limit=room_for_five),
        small_project(),
        step_number,
    )


def test_previews_change_nothing_in_the_runs_of_several_wavelengths(solver_class):
    """All of them go back together, and on together."""
    with_previews, plain = (
        Simulation(solver_factory=solver_class, memory_limit=room_for_five_of_three)
        for _ in range(2)
    )
    try:
        check_that_previews_change_nothing(with_previews, plain, colourful_project(), 305)
        assert len(with_previews.waves.solvers) == 3
    finally:
        with_previews.close()


def check_that_previews_change_nothing(small_simulation, plain, project, step_number):
    """Against ``plain``, another Simulation, which gets no Previews and is closed at the end."""
    try:
        expected = plain.precompute(project)
        previews, frames = make_previews(project, step_number, on_the_way_from=ALWAYS)
        zooms = iter(range(2, 1000))

        def zoom_in(done, total):
            previews.views = views_of(project, zoom=next(zooms))

        result = small_simulation.precompute(project, None, zoom_in, previews)
        steps = steps_of(frames)
        assert (len(steps) > 1) or step_number == 1
        checkpoints_after = sum(step > step_number for step in (102, 204, 306, 408, 510))
        assert steps.count(step_number) == 1 + checkpoints_after
        assert result.completed and result.checkpoint_count == expected.checkpoint_count == 5
        assert result.estimate.checkpoint_plan == expected.estimate.checkpoint_plan
        assert small_simulation.gpu_memory == plain.gpu_memory
        # the end first: the solver is still there, so it hasn't been sought
        for target in (600, *expected.estimate.checkpoint_plan.checkpoint_steps):
            assert small_simulation.waves.step_number == 600 or target != 600
            for run in (small_simulation, plain):
                run.seek(target)
            for solver, reference in zip(
                small_simulation.waves.solvers, plain.waves.solvers, strict=True
            ):
                assert solver.get_state().is_identical_to(reference.get_state()), f"step {target}"
    finally:
        plain.close()


def test_a_zoom_after_the_moment_has_passed_is_drawn_at_the_next_checkpoint(small_simulation):
    project = small_project()
    previews, frames = make_previews(project, 40)
    zoomed = views_of(project, zoom=3.0)

    def zoom_in(done, total):
        if done > 102:
            previews.views = zoomed

    assert small_simulation.precompute(project, None, zoom_in, previews).completed
    assert steps_of(frames) == [40, 40]
    request = FrameRequest(40, zoomed.at_the_moment)
    assert_same_images(frames[1], render_frame(small_simulation, request))


def test_a_cancelled_precompute_draws_nothing_more(small_simulation):
    project = small_project()
    previews, frames = make_previews(project, 599, on_the_way_from=ALWAYS)
    cancel = threading.Event()
    deliver = previews._deliver

    def deliver_and_cancel(frame):
        deliver(frame)
        cancel.set()

    previews._deliver = deliver_and_cancel
    result = small_simulation.precompute(project, cancel, None, previews)
    assert not result.completed and len(frames) == 1


def test_a_precompute_cancelled_at_a_checkpoint_does_not_go_back_first(
    small_simulation, monkeypatch
):
    """The next Precompute would have to wait for as long as a seek takes."""
    project = small_project()
    small_simulation.precompute(project)
    solver = small_simulation.waves
    previews, frames = make_previews(project, 40)
    cancel = threading.Event()
    save_state = solver.save_state

    def zoom_cancel_and_save():
        previews.views = views_of(project, zoom=3.0)
        cancel.set()
        return save_state()

    monkeypatch.setattr(solver, "save_state", zoom_cancel_and_save)
    result = small_simulation.precompute(project, cancel, None, previews)
    assert not result.completed and result.checkpoint_count == 1
    assert steps_of(frames) == [40]


def test_a_precompute_cancelled_before_it_began_does_no_work(small_simulation, monkeypatch):
    """Quick edits may cancel several Precomputes before the worker gets to them."""
    calls = []
    monkeypatch.setattr(simulation, "rasterize_runs", lambda scene: calls.append(scene))
    cancel = threading.Event()
    cancel.set()
    previews, frames = make_previews(small_project(), 0, on_the_way_from=ALWAYS)
    result = small_simulation.precompute(small_project(), cancel, None, previews)
    assert calls == frames == []
    assert not result.completed and result.last_step == result.checkpoint_count == 0
    monkeypatch.undo()
    assert small_simulation.precompute(small_project()).completed


# ============================================
# TIME
# ============================================


@pytest.mark.performance
@pytest.mark.parametrize("visible_cells", [1024, 2048])
def test_stopping_at_the_moment_costs_next_to_nothing(cuda_gpu, visible_cells):
    """A Precompute with the Preview of a moment in the middle of a launch, against one without."""
    project = example_project("plano_convex_lens", visible_cells)
    simulation = Simulation(calibration=measure_machine("test"))
    try:
        steps = simulation.precompute(project).last_step
        moment = 6 * (steps // 12) + 1  # [-] cuts a launch into 1 and 5 steps
        times = {False: [], True: []}  # [s]
        for _ in range(9):
            for with_preview in times:
                previews, frames = make_previews(project, moment)
                result = simulation.precompute(project, previews=previews if with_preview else None)
                times[with_preview].append(result.elapsed_time)
        assert steps_of(frames) == [moment]
    finally:
        simulation.close()
    without, with_one = (statistics.median(times[key]) for key in (False, True))  # [s]
    print(f"{visible_cells}²: {without * 1e3:.1f} ms, with a Preview {with_one * 1e3:.1f} ms")
    assert with_one - without < 0.01  # [s]
