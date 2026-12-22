"""When a Precompute starts, is cancelled, waits or is refused (SPEC §4.1, WP2.4).

With a fake clock and a fake worker (``precompute_fakes.py``), and a real ``Document`` for the
edits. The random test at the end sends every kind of event in random order and compares, after
each one, what the controller says with what the worker really holds.
"""

import random
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from gui_fakes import FAKE_CALIBRATION
from precompute_fakes import GIB, FakeEventLoop, SerialWorker

from wave_dojo.app import (
    AUTOMATIC_TIME_LIMIT,
    SCENE_PATH,
    SIMULATION_PATH,
    BuilderItem,
    Change,
    Document,
    NodeGroup,
    NodePath,
    NotEnoughGpuMemoryError,
    PrecomputeController,
    PrecomputePhase,
    add_node,
    builder_node,
    delete_node,
    estimate_precompute,
    gpu_memory_estimate,
    new_project,
    rename_node,
    replace_node,
    simulation_inputs,
    with_gain,
)
from wave_dojo.model import Pose, Probe
from wave_dojo.model.project_json import load_project
from wave_dojo.solver import Quantity

EXAMPLES = Path(__file__).parents[1] / "examples"
SOURCE_PATH = NodePath(NodeGroup.SOURCES, 0)
Phase = PrecomputePhase


def empty_project():
    """New: 99 × 33 µm, 10 cells per wavelength, no Source."""
    return new_project(1800)


def with_source(project):
    scene = project.scene
    source = builder_node(BuilderItem.LINE_SOURCE, scene, 5e-6, scene.height / 2)
    return add_node(project, source).project


def with_resolution(project, cells_per_wavelength):
    scene = project.scene
    cell_size = scene.design_wavelength / cells_per_wavelength  # [m]
    return replace(project, scene=replace(scene, cell_size=cell_size))


def with_automatic(project, automatic):
    return replace(project, simulation=replace(project.simulation, auto_precompute=automatic))


class Desk:
    """A controller with its document, worker and event loop."""

    def __init__(self, project=None, calibrated=True) -> None:
        self.loop = FakeEventLoop()
        self.worker = SerialWorker()
        if not calibrated:
            self.worker.calibration = None
        self.document = Document(project or load_project(EXAMPLES / "prism.json"))
        self.told = None  # what the listener saw last
        self.controller = PrecomputeController(self.worker, self.loop, self.listen)
        self.document.add_listener(self.on_document_change)
        self.controller.open(self.document.project)

    def on_document_change(self, change):
        if change & Change.OPENED:
            self.controller.open(self.document.project)
        elif change & (Change.SCENE | Change.SIMULATION):
            self.controller.update(self.document.project)

    def state(self):
        controller = self.controller
        return (
            controller.phase,
            controller.run,
            controller.current_run,
            controller.cancelling,
            controller.measuring,
            controller.can_cancel,
            controller.can_precompute,
            controller.waits_for_the_button,
            controller.progress if controller.phase is Phase.RUNNING else None,
        )

    def listen(self):
        self.told = self.state()

    @property
    def phase(self):
        return self.controller.phase

    def work(self, pieces):
        for _ in range(pieces):
            self.worker.work()
            self.loop.run_all()

    def finish(self):
        """Let the worker finish everything it was asked for."""
        while self.worker.work():
            self.loop.run_all()
        self.loop.run_all()

    def move_source(self, distance=1e-6):  # [m]
        project = self.document.project
        source = project.scene.sources[0]
        pose = replace(source.pose, x=source.pose.x + distance)
        self.document.apply(replace_node(project, SOURCE_PATH, replace(source, pose=pose)))


@pytest.fixture
def ready():
    desk = Desk()
    desk.finish()
    assert desk.phase is Phase.READY
    return desk


# ============================================
# AUTOMATIC
# ============================================


def test_opening_starts_at_once_and_reports_progress():
    desk = Desk()
    assert desk.phase is Phase.RUNNING and len(desk.worker.jobs) == 1
    assert desk.controller.progress == (0, estimate_precompute(desk.document.project).total_steps)
    desk.work(3)
    steps_done, total_steps = desk.controller.progress
    assert 0 < steps_done < total_steps
    desk.finish()
    run = desk.controller.current_run
    assert desk.phase is Phase.READY and run.result.completed
    assert run.project is desk.document.project
    assert not desk.controller.can_precompute and not desk.controller.can_cancel


def test_ten_edits_a_tenth_of_a_second_apart_start_one_precompute_half_a_second_after_the_last(
    ready,
):
    for _ in range(10):
        ready.loop.advance(0.1)
        ready.move_source()
        assert ready.phase is Phase.SETTLING and ready.controller.current_run is None
    ready.loop.advance(0.49)
    assert len(ready.worker.jobs) == 1
    ready.loop.advance(0.02)
    assert len(ready.worker.jobs) == 2 and ready.phase is Phase.RUNNING
    assert ready.worker.jobs[1].project is ready.document.project
    ready.loop.advance(5.0)
    assert len(ready.worker.jobs) == 2


def test_an_edit_during_a_precompute_cancels_it_and_the_next_one_starts():
    desk = Desk()
    desk.work(2)
    desk.move_source()
    assert desk.worker.jobs[0].cancelled and desk.phase is Phase.SETTLING
    desk.finish()  # the cancelled one reports a part, which nobody asked for
    assert desk.controller.run is None and desk.phase is Phase.SETTLING
    desk.loop.advance(0.5)
    assert desk.phase is Phase.RUNNING and not desk.worker.jobs[1].cancelled
    desk.finish()
    assert desk.controller.current_run.project is desk.document.project


def test_the_result_of_a_cancelled_precompute_that_arrives_after_the_next_start_is_ignored():
    desk = Desk()
    desk.move_source()
    desk.loop.advance(0.5)  # the worker hasn't even noticed the cancelling yet
    first, second = desk.worker.jobs
    first.progress(5, 10)  # the chunk of steps that ran when it was cancelled
    while not first.future.done():
        desk.worker.work()
    desk.loop.run_all()
    assert desk.phase is Phase.RUNNING and desk.controller.run is None
    assert desk.controller.progress[0] == 0
    desk.finish()
    assert desk.controller.current_run.project is second.project


def edits_without_effect():
    """(name, function from Project to changed Project) of what a Precompute doesn't depend on."""
    probe = Probe(pose=Pose(x=5e-6, y=5e-6), length=3e-6)
    return {
        "rename": lambda project: rename_node(project, SOURCE_PATH, "Lamp").project,
        "add a Probe": lambda project: add_node(project, probe).project,
        "Gain": lambda project: replace(
            project, display=with_gain(project.display, Quantity.FIELD, 3.0)
        ),
        "no longer automatic": lambda project: with_automatic(project, False),
    }


@pytest.mark.parametrize("name", list(edits_without_effect()))
@pytest.mark.parametrize("pieces", [0, 2, 99])  # just started, halfway, finished
def test_what_a_precompute_does_not_depend_on_starts_and_cancels_nothing(name, pieces):
    desk = Desk()
    desk.work(pieces)
    before = desk.phase, desk.controller.run
    changed = edits_without_effect()[name](desk.document.project)
    desk.document.apply(replace_node(changed, SCENE_PATH, changed.scene))
    assert (desk.phase, desk.controller.run) == before
    desk.loop.advance(2.0)
    desk.finish()
    assert len(desk.worker.jobs) == 1 and not desk.worker.jobs[0].cancelled
    assert desk.phase is Phase.READY


# ============================================
# UNDO
# ============================================


def test_undo_before_the_next_start_brings_the_kept_checkpoints_back(ready):
    run = ready.controller.current_run
    ready.move_source()
    assert ready.controller.run is run and ready.controller.current_run is None
    ready.loop.advance(0.4)
    ready.document.undo()
    assert ready.controller.current_run is run and ready.phase is Phase.READY
    ready.loop.advance(2.0)
    assert len(ready.worker.jobs) == 1


def test_undo_after_the_next_start_needs_a_new_precompute(ready):
    ready.move_source()
    ready.loop.advance(0.5)
    assert ready.phase is Phase.RUNNING and ready.controller.run is None
    ready.document.undo()
    assert ready.worker.jobs[1].cancelled and ready.controller.current_run is None
    ready.loop.advance(0.5)
    ready.finish()
    assert len(ready.worker.jobs) == 3
    assert ready.controller.current_run.project is ready.document.project


def test_undo_in_manual_mode_brings_them_back_even_much_later():
    desk = Desk(with_automatic(load_project(EXAMPLES / "prism.json"), False))
    desk.controller.precompute_now()
    desk.finish()
    run = desk.controller.current_run
    desk.move_source()
    desk.loop.advance(3600.0)
    assert desk.phase is Phase.MANUAL and desk.controller.run is run
    desk.document.undo()
    assert desk.controller.current_run is run and desk.phase is Phase.READY


def test_a_precompute_that_had_finished_when_the_edit_cancelled_it_is_kept_for_undo():
    desk = Desk()
    while desk.worker.work():
        pass  # finished, but the report still waits in the event loop
    desk.move_source()
    desk.loop.run_all()
    assert desk.controller.current_run is None and desk.phase is Phase.SETTLING
    assert desk.controller.run.result.completed
    desk.document.undo()
    assert desk.phase is Phase.READY
    desk.loop.advance(1.0)
    assert len(desk.worker.jobs) == 1


def test_undo_to_a_scene_whose_precompute_was_cancelled_by_the_edit_starts_it_again():
    desk = Desk()
    desk.work(3)
    desk.move_source()
    desk.document.undo()
    desk.finish()
    assert desk.controller.run is None and desk.phase is Phase.SETTLING
    desk.loop.advance(0.5)
    desk.finish()
    assert desk.controller.current_run.result.completed and len(desk.worker.jobs) == 2


# ============================================
# THE BUTTONS
# ============================================


def test_cancelled_by_hand_halfway_keeps_the_first_half():
    desk = Desk()
    desk.work(3)  # begun, and 2 of 4 pieces
    assert desk.controller.can_cancel
    desk.controller.cancel()
    assert desk.controller.cancelling and not desk.controller.can_cancel
    desk.finish()
    result = desk.controller.current_run.result
    assert desk.phase is Phase.READY and not result.completed
    assert result.last_step == pytest.approx(result.total_steps / 2, abs=1)
    desk.loop.advance(5.0)
    assert len(desk.worker.jobs) == 1  # it doesn't start again by itself
    assert desk.controller.can_precompute
    desk.controller.precompute_now()
    desk.finish()
    assert desk.controller.current_run.result.completed


def test_cancelled_by_hand_before_anything_was_computed():
    desk = Desk()
    desk.controller.cancel()
    desk.finish()
    assert desk.phase is Phase.CANCELLED and desk.controller.run is None
    desk.loop.advance(5.0)
    assert len(desk.worker.jobs) == 1 and desk.controller.waits_for_the_button
    desk.controller.precompute_now()
    desk.finish()
    assert desk.phase is Phase.READY


def test_cancel_that_comes_too_late_changes_nothing():
    desk = Desk()
    while desk.worker.work():
        pass
    desk.controller.cancel()
    desk.loop.run_all()
    assert desk.controller.current_run.result.completed and desk.phase is Phase.READY


def test_an_edit_right_after_cancelling_by_hand_wins():
    desk = Desk()
    desk.work(3)
    desk.controller.cancel()
    desk.move_source()
    assert desk.phase is Phase.SETTLING and not desk.controller.cancelling
    desk.finish()
    partial = desk.controller.run  # kept for undo, but it isn't the present Scene's
    assert not partial.result.completed and desk.controller.current_run is None
    desk.document.undo()
    assert desk.controller.current_run is partial
    desk.document.redo()
    desk.loop.advance(0.5)
    desk.finish()
    assert desk.controller.current_run.project is desk.document.project


def test_the_button_starts_at_once(ready):
    ready.move_source()
    ready.controller.precompute_now()
    assert ready.phase is Phase.RUNNING and len(ready.worker.jobs) == 2
    ready.loop.advance(5.0)  # the delay of the edit starts no second one
    assert len(ready.worker.jobs) == 2


def test_manual_mode_waits_for_the_button_and_switching_it_on_starts(ready):
    project = ready.document.project
    ready.document.apply(
        replace_node(
            project, SIMULATION_PATH, replace(project.simulation, auto_precompute=False), "Switch"
        )
    )
    assert ready.phase is Phase.READY
    ready.move_source()
    ready.loop.advance(5.0)
    assert ready.phase is Phase.MANUAL and len(ready.worker.jobs) == 1
    assert ready.controller.waits_for_the_button and ready.controller.can_precompute
    project = ready.document.project
    ready.document.apply(
        replace_node(
            project, SIMULATION_PATH, replace(project.simulation, auto_precompute=True), "Switch"
        )
    )
    assert ready.phase is Phase.RUNNING and len(ready.worker.jobs) == 2


# ============================================
# LIMITS AND FAILURES
# ============================================


def test_without_a_source_nothing_is_precomputed_and_the_first_one_starts_it():
    desk = Desk(empty_project())
    desk.loop.advance(5.0)
    assert desk.phase is Phase.NO_SOURCE and desk.worker.jobs == []
    assert not desk.controller.can_precompute
    project = with_source(desk.document.project)
    desk.document.apply(replace_node(project, SCENE_PATH, project.scene))
    desk.loop.advance(0.5)
    assert desk.phase is Phase.RUNNING
    desk.finish()
    run = desk.controller.current_run
    desk.document.apply(delete_node(desk.document.project, SOURCE_PATH))
    assert desk.phase is Phase.NO_SOURCE and desk.controller.current_run is None
    desk.document.undo()
    assert desk.controller.current_run is run


def test_above_ten_seconds_it_waits_for_the_button():
    desk = Desk(with_resolution(with_source(empty_project()), 50))
    precompute_time = desk.controller.estimate().precompute_time  # [s]
    assert precompute_time > AUTOMATIC_TIME_LIMIT
    desk.loop.advance(5.0)
    assert desk.phase is Phase.TOO_LONG and desk.worker.jobs == []
    assert desk.controller.waits_for_the_button
    desk.controller.precompute_now()
    assert desk.phase is Phase.RUNNING
    desk.move_source()  # the next edit has to be asked for again
    desk.finish()
    desk.loop.advance(5.0)
    assert desk.phase is Phase.TOO_LONG and len(desk.worker.jobs) == 1


def test_around_ten_seconds_the_estimate_decides_whether_it_starts_by_itself():
    """Durations just below and just above the limit, 1% apart (WP3.4 acceptance)."""
    project = with_resolution(with_source(empty_project()), 30)
    long_run = replace(project.simulation, duration=20 * project.simulation.duration)
    estimate = estimate_precompute(replace(project, simulation=long_run), FAKE_CALIBRATION, 4 * GIB)
    # once the whole grid is active, the time grows in proportion to the duration
    limit = long_run.duration * AUTOMATIC_TIME_LIMIT / estimate.precompute_time  # [s]
    phases = []
    for duration in np.arange(0.9, 1.1, 0.01) * limit:
        simulation = replace(project.simulation, duration=float(duration))
        desk = Desk(replace(project, simulation=simulation))
        precompute_time = desk.controller.estimate().precompute_time  # [s]
        assert precompute_time == pytest.approx(AUTOMATIC_TIME_LIMIT, rel=0.15)
        expected = Phase.RUNNING if precompute_time <= AUTOMATIC_TIME_LIMIT else Phase.TOO_LONG
        assert desk.phase is expected
        assert len(desk.worker.jobs) == (1 if expected is Phase.RUNNING else 0)
        phases.append(desk.phase)
    assert {Phase.RUNNING, Phase.TOO_LONG} == set(phases)
    assert phases == sorted(phases, key=lambda phase: phase is Phase.TOO_LONG)  # one change


def test_a_scene_too_large_for_the_gpu_is_refused_with_both_numbers_and_editing_goes_on():
    """99 × 33 µm at 200 cells per wavelength (WP2.4 acceptance)."""
    desk = Desk(with_source(empty_project()))
    desk.finish()
    scene = with_resolution(desk.document.project, 200).scene
    assert scene.width == pytest.approx(99e-6) and scene.height == pytest.approx(33e-6)
    desk.document.apply(replace_node(desk.document.project, SCENE_PATH, scene))
    desk.loop.advance(0.5)
    assert desk.phase is Phase.REFUSED and len(desk.worker.jobs) == 1
    shortage = desk.controller.gpu_memory_shortage
    assert shortage.needed == gpu_memory_estimate(scene) > 9.5 * GIB
    assert shortage.available == 4 * GIB
    desk.controller.precompute_now()  # the button doesn't override this limit
    assert desk.phase is Phase.REFUSED and len(desk.worker.jobs) == 1
    desk.worker.available_memory = 12 * GIB  # another program has ended
    desk.controller.precompute_now()
    assert desk.phase is Phase.RUNNING
    desk.document.undo()
    desk.loop.advance(0.5)
    desk.finish()
    assert desk.phase is Phase.READY


def test_the_estimate_counts_the_checkpoints_that_the_memory_allows():
    desk = Desk(with_source(empty_project()))
    project = desk.document.project
    solver_memory = gpu_memory_estimate(project.scene)  # [byte]
    desk.worker.available_memory = solver_memory + 5 * 10**7
    desk.move_source()
    estimate = desk.controller.estimate()
    assert 0 < estimate.checkpoint_memory <= 5 * 10**7
    desk.worker.available_memory = 4 * GIB
    desk.move_source()
    assert desk.controller.estimate().checkpoint_memory > 5 * 10**7


def test_while_the_worker_is_busy_its_own_check_decides():
    """The controller doesn't trust a reading taken while the solver may be replacing its grid."""
    desk = Desk()
    desk.worker.available_memory = 0
    desk.move_source()
    desk.loop.advance(0.5)
    assert desk.phase is Phase.RUNNING  # the first job hasn't reported yet
    desk.worker.error = None
    first, second = desk.worker.jobs
    while not first.future.done():
        desk.worker.work()
    desk.worker.error = NotEnoughGpuMemoryError(needed=2 * GIB, available=GIB)
    desk.finish()
    assert desk.phase is Phase.REFUSED
    assert desk.controller.gpu_memory_shortage.needed == 2 * GIB


def test_a_failed_precompute_says_why_and_the_next_one_works():
    desk = Desk()
    desk.worker.error = MemoryError("out of GPU memory")
    desk.finish()
    assert desk.phase is Phase.FAILED and desk.controller.failure == "out of GPU memory"
    assert desk.controller.current_run is None and desk.controller.can_precompute
    desk.move_source()
    desk.loop.advance(0.5)
    desk.finish()
    assert desk.phase is Phase.READY


def test_an_estimate_that_fails_is_a_failed_precompute():
    """1e18 Periods: more steps than an array can hold."""
    desk = Desk()
    desk.finish()
    project = desk.document.project
    simulation = replace(project.simulation, duration=project.simulation.duration * 1e16)
    desk.document.apply(replace_node(project, SIMULATION_PATH, simulation))
    desk.loop.advance(0.5)
    assert desk.phase is Phase.FAILED and desk.controller.failure
    desk.document.undo()
    assert desk.phase is Phase.READY


def test_a_new_machine_is_measured_first():
    desk = Desk(calibrated=False)
    assert desk.phase is Phase.MEASURING and desk.worker.jobs == []
    desk.move_source()  # editing goes on
    desk.loop.advance(0.5)
    assert desk.phase is Phase.MEASURING
    desk.work(1)
    assert desk.phase is Phase.RUNNING and desk.worker.calibration_count == 1
    assert desk.worker.jobs[0].project is desk.document.project
    desk.finish()
    assert desk.phase is Phase.READY


def test_a_new_machine_is_measured_before_the_first_source_is_there():
    desk = Desk(empty_project(), calibrated=False)
    assert desk.phase is Phase.NO_SOURCE and desk.controller.measuring
    desk.finish()
    assert desk.phase is Phase.NO_SOURCE and not desk.controller.measuring
    assert desk.controller.estimate().precompute_time is not None


# ============================================
# OPEN AND CLOSE
# ============================================


@pytest.mark.parametrize("pieces", [0, 2, 99])
def test_opening_another_project_begins_from_scratch(pieces):
    desk = Desk()
    desk.work(pieces)
    other = load_project(EXAMPLES / "double_slit.json")
    desk.document.open(other)
    assert desk.controller.run is None and desk.phase is Phase.RUNNING
    desk.finish()
    assert desk.controller.current_run.project is other and len(desk.worker.jobs) == 2


def test_a_run_that_finished_while_another_project_was_opened_is_not_kept():
    desk = Desk()
    while desk.worker.work():
        pass
    desk.document.open(empty_project())
    desk.loop.run_all()
    assert desk.controller.run is None and desk.phase is Phase.NO_SOURCE


@pytest.mark.parametrize("pieces", [0, 2, 99])
def test_after_closing_nothing_starts_or_reports(pieces):
    desk = Desk()
    desk.work(pieces)
    desk.move_source()
    desk.controller.close()
    desk.told = None
    desk.loop.advance(5.0)
    desk.finish()
    assert desk.phase is Phase.IDLE and desk.controller.run is None and desk.told is None
    assert len(desk.worker.jobs) == 1 and desk.worker.jobs[0].cancelled


# ============================================
# ANY ORDER OF EVENTS
# ============================================


def random_event(desk, random_source, scenes):
    """Do one thing that can happen at this moment. Returns its name."""
    document, controller = desk.document, desk.controller
    project = document.project

    def set_scene():
        document.apply(replace_node(project, SCENE_PATH, random_source.choice(scenes)))

    def switch_automatic():
        changed = with_automatic(project, not project.simulation.auto_precompute)
        document.apply(replace_node(project, SIMULATION_PATH, changed.simulation))

    def rename():
        if project.scene.sources:
            name = random_source.choice(["Lamp", "Laser", ""])
            document.apply(rename_node(project, SOURCE_PATH, name))

    def set_gain():
        gain = random_source.choice([1.0, 2.0])
        document.set_display(with_gain(project.display, Quantity.FIELD, gain))

    def open_project():
        automatic = random_source.random() < 0.8
        document.open(
            with_automatic(replace(project, scene=random_source.choice(scenes)), automatic)
        )

    def fail_next():
        desk.worker.error = MemoryError("no memory left")

    def change_memory():
        desk.worker.free_memory = random_source.choice([7 * GIB, 7 * GIB, None, 0])

    def lose_calibration():
        if not any(isinstance(item, tuple) for item in desk.worker.queue):
            desk.worker.calibration = None

    events = {
        set_scene: 6,
        document.undo: 6,
        document.redo: 3,
        switch_automatic: 1,
        rename: 2,
        set_gain: 1,
        open_project: 1,
        controller.precompute_now: 3,
        controller.cancel: 3,
        desk.worker.work: 14,
        desk.loop.run_one: 14,
        lambda: desk.loop.advance(0.1): 3,
        lambda: desk.loop.advance(0.5): 3,
        fail_next: 1,
        change_memory: 1,
        lose_calibration: 1,
        desk.controller.hold: 1,  # a drag begins
        desk.controller.release: 2,
    }
    event = random_source.choices(list(events), list(events.values()))[0]
    event()
    return getattr(event, "__name__", str(event))


def check(desk):
    """What must hold after every single event."""
    controller, worker = desk.controller, desk.worker
    inputs = simulation_inputs(desk.document.project)
    waiting_jobs = [item for item in worker.queue if not isinstance(item, tuple)]
    if controller.run is not None:
        # whatever is asked of the worker now will be answered from exactly this run
        assert waiting_jobs == []
        assert worker.held.project is controller.run.project
        assert worker.held.last_step == controller.run.result.last_step
        assert controller.run.inputs == simulation_inputs(controller.run.project)
        assert controller.run.result.last_step > 0
    current = controller.current_run is not None
    assert current == (controller.run is not None and controller.run.inputs == inputs)
    phase = controller.phase
    assert phase is not Phase.IDLE
    assert not (phase is Phase.READY and not current)
    if current:  # playable, whatever else is said
        assert phase is Phase.READY or not controller.current_run.result.completed
    assert (phase is Phase.NO_SOURCE) == (not desk.document.project.scene.sources and not current)
    if phase is Phase.RUNNING:
        newest = worker.jobs[-1]
        assert simulation_inputs(newest.project) == inputs
        assert newest.cancelled == controller.cancelling
    else:
        assert not worker.jobs or worker.jobs[-1].cancelled or worker.jobs[-1].future.done()
    assert desk.told == desk.state()  # the interface was told about everything


def test_after_any_sequence_of_events_only_the_present_scene_counts_as_current():
    base = with_source(empty_project())
    scenes = [
        base.scene,
        with_resolution(base, 12).scene,
        replace(base.scene, sources=()),
        with_resolution(base, 50).scene,  # above 10 s
        with_resolution(base, 200).scene,  # more than the GPU has
    ]
    phases_seen, runs_seen = set(), 0
    for seed in range(60):
        random_source = random.Random(seed)
        desk = Desk(base)
        desk.worker.pieces = 2
        trail = []
        for _ in range(150):
            trail.append(random_event(desk, random_source, scenes))
            try:
                check(desk)
            except AssertionError as error:
                raise AssertionError(f"seed {seed}, after {trail[-12:]}") from error
            phases_seen.add(desk.phase)
        runs_seen += len(desk.worker.jobs)

        # left alone, with nothing going wrong any more, it comes to the end that SPEC §4.1 names
        desk.worker.error, desk.worker.free_memory = None, 7 * GIB
        desk.controller.release()
        desk.finish()
        was_asked = desk.phase in (Phase.CANCELLED, Phase.FAILED, Phase.REFUSED, Phase.READY)
        desk.loop.advance(1.0)
        desk.finish()
        check(desk)
        project = desk.document.project
        if was_asked:
            continue
        time = desk.controller.estimate().precompute_time if project.scene.sources else 0.0  # [s]
        if not project.scene.sources:
            expected = Phase.NO_SOURCE
        elif project.scene.cell_size == scenes[4].cell_size:
            # evaluated while the free memory was unknown, it waits for the button instead
            assert desk.phase in (Phase.REFUSED, Phase.TOO_LONG, Phase.MANUAL)
            continue
        elif not project.simulation.auto_precompute:
            expected = Phase.MANUAL
        else:
            expected = Phase.TOO_LONG if time > AUTOMATIC_TIME_LIMIT else Phase.READY
        assert desk.phase is expected, (seed, trail[-12:])
    assert phases_seen == set(Phase) - {Phase.IDLE}  # the sequences do reach every phase
    print(f"{runs_seen} Precomputes in 60 sequences of 150 events")


# ============================================
# DRAGS (WP2.7)
# ============================================


def test_a_drag_holds_the_precompute_that_an_earlier_edit_waits_for(ready):
    ready.move_source()
    ready.loop.advance(0.3)
    ready.controller.hold()
    ready.loop.advance(5.0)
    assert len(ready.worker.jobs) == 1 and ready.phase is Phase.SETTLING
    ready.controller.release()  # the drag was cancelled, and the 0.5 s are long over
    assert len(ready.worker.jobs) == 2 and ready.phase is Phase.RUNNING
    assert ready.told == ready.state()


def test_the_edit_of_a_drag_starts_one_precompute_half_a_second_later(ready):
    ready.move_source()
    ready.controller.hold()
    ready.loop.advance(3.0)
    ready.move_source()
    ready.controller.release()
    assert len(ready.worker.jobs) == 1 and ready.phase is Phase.SETTLING
    ready.loop.advance(0.49)
    assert len(ready.worker.jobs) == 1
    ready.loop.advance(0.02)
    assert len(ready.worker.jobs) == 2
    assert ready.worker.jobs[1].project is ready.document.project


def test_a_drag_that_is_shorter_than_the_delay_changes_nothing(ready):
    ready.move_source()
    ready.controller.hold()
    ready.loop.advance(0.2)
    ready.controller.release()
    ready.controller.release()
    ready.loop.advance(0.2)
    assert len(ready.worker.jobs) == 1
    ready.loop.advance(0.11)
    assert len(ready.worker.jobs) == 2


def test_an_undo_back_to_the_kept_checkpoints_during_a_drag_starts_nothing_at_its_end(ready):
    ready.move_source()
    ready.controller.hold()
    ready.loop.advance(1.0)
    ready.document.undo()
    ready.controller.release()
    ready.loop.advance(1.0)
    assert ready.phase is Phase.READY and len(ready.worker.jobs) == 1


def test_a_running_precompute_goes_on_during_a_drag_and_a_measured_machine_waits():
    desk = Desk()
    desk.controller.hold()
    desk.finish()
    assert desk.phase is Phase.READY
    new_machine = Desk(calibrated=False)
    new_machine.controller.hold()
    new_machine.finish()
    assert new_machine.phase is Phase.MEASURING and new_machine.worker.jobs == []
    new_machine.controller.release()
    assert new_machine.phase is Phase.RUNNING


def test_opening_a_project_during_a_drag_waits_too(ready):
    ready.controller.hold()
    ready.document.open(with_source(empty_project()))
    assert ready.phase is Phase.SETTLING and len(ready.worker.jobs) == 1
    ready.controller.release()
    assert ready.phase is Phase.RUNNING
