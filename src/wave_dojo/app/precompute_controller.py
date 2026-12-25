"""PrecomputeController: when to start, cancel, wait for or refuse a Precompute (SPEC §4.1).

No Qt and no GPU. The controller hears about the open Project, the user's buttons, the time and
the worker's results, and tells its listener after every change. The interface follows from what
it says: ``current_run`` is what may be shown as the present Scene's waves, and ``phase`` is what
happens next.

**What counts as current is compared, not remembered.** Every run keeps the ``SimulationInputs`` it
was computed from. ``current_run`` is the kept run only while they equal those of the open Project.
So names, Probes and Display settings change nothing, and an undo that leads back to the kept
Checkpoints makes them count again, whatever happened in between.

``valid_inputs`` says the same of the waves on screen: an image counts as the present Scene's only
if it was computed from these inputs. It is None when nothing stands behind such an image, neither a
run that can be played nor a Precompute under way.

**Previews.** A running Precompute already delivers Frames (``previews.py``). Each comes with the
``_Job`` it was drawn for, and is passed on to the ``PreviewScreen`` only while that is the running
Precompute, and not cancelled. An edit, a failure, Cancel or another Project end that at once, on
the same thread on which the Preview would be shown. So whatever is still on its way from the
worker by then is dropped, however late it arrives.

**The kept run** is the one whose Checkpoints the worker holds. The worker drops them when the next
Precompute starts, and so does the controller. Until then an Outdated run can still be shown (greyed
out) and be brought back by undo.

**Phases** and what leads out of them. From every phase, an edit that changes the inputs leads to
READY if the kept run fits again, else to NO_SOURCE or SETTLING, and cancels a running Precompute.
New and Open do the same without keeping a run and without the delay::

    IDLE        nothing is open yet, or the window is closed
    NO_SOURCE   there is nothing to simulate: no Source, or all are Switched off
    SETTLING    EDIT_DELAY passed                         → evaluate
    MEASURING   this machine's speeds have arrived        → evaluate
    RUNNING     the result has arrived                    → READY, or CANCELLED, FAILED, REFUSED
    READY       current_run is the present Scene's; after a cancel by hand, up to its last step
    MANUAL      the automatic Precompute is off
    TOO_LONG    the estimate is above AUTOMATIC_TIME_LIMIT
    REFUSED     the Scene needs more GPU memory than it may have
    CANCELLED   cancelled by hand before anything was computed
    FAILED      ``failure`` says why

    evaluate:   too little GPU memory → REFUSED; speeds unknown → MEASURING; asked for with the
                button → RUNNING; else MANUAL, TOO_LONG or RUNNING

The button (``precompute_now``) evaluates at once, in every phase in which there is something to
compute, and overrides MANUAL and TOO_LONG but not REFUSED. Switching the automatic Precompute
on or off evaluates again in MANUAL and TOO_LONG, and leaves the rest alone.

**While the user drags a node** (``hold`` until ``release``) nothing is evaluated, so no Precompute
starts and stalls the drag, also not one that an earlier edit is waiting for. What falls due in the
meantime is made up for at the release, unless an edit has changed the inputs first. A Precompute
that already runs goes on.

**Threads and late reports.** Everything here runs on one thread, the GUI's. The worker's reports
arrive on its own thread and are brought over by ``EventLoop.call_soon``, so they can arrive after
the next edit or even the next start. Each belongs to a ``_Job``, and only the newest job's reports
count. If a job was cancelled by an edit but had already finished, its run is kept like any other:
the worker holds its complete Checkpoints. A part of a run is kept only when it was cancelled by
hand, because only then did the user ask for a part.
"""

import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol

from wave_dojo.app.calibration import MachineCalibration
from wave_dojo.app.estimates import PrecomputeEstimate, estimate_precompute, gpu_memory_estimate
from wave_dojo.app.gpu_memory import NotEnoughGpuMemoryError
from wave_dojo.app.playback import Frame
from wave_dojo.app.previews import PREVIEW_DELAY, Previews
from wave_dojo.app.simulation import PrecomputeResult, SimulationInputs, simulation_inputs
from wave_dojo.app.worker import SimulationWorker
from wave_dojo.model import Project

EDIT_DELAY = 0.05  # [s] from the last edit to the automatic Precompute (SPEC §4.1)
AUTOMATIC_TIME_LIMIT = 10.0  # [s] a longer Precompute waits for the button (SPEC §4.1)


class EventLoop(Protocol):
    """What the controller needs from the GUI's event loop."""

    def call_soon(self, function: Callable[[], None]) -> None:
        """Run a function on the controller's thread, later. Callable from any thread."""

    def call_later(self, delay: float, function: Callable[[], None]) -> None:
        """Run a function on the controller's thread after a delay [s]."""


@dataclass(frozen=True, kw_only=True, eq=False)
class WaveOrigin:
    """What waves on screen or in Checkpoints were computed from."""

    project: Project  # its Display settings are those of that moment
    inputs: SimulationInputs
    # [m] ``Document.coordinate_shift`` at that moment. Where it is another one now, the waves lie
    # elsewhere in the coordinates of the present Scene
    coordinate_shift: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True, kw_only=True, eq=False)
class PrecomputeRun(WaveOrigin):
    """A Precompute whose Checkpoints the worker holds."""

    result: PrecomputeResult


class PreviewScreen(Protocol):
    """Where Previews are shown: the Player."""

    def begin_previews(
        self, project: Project, on_the_way_from: float, deliver: Callable[[Frame], None]
    ) -> Previews:
        """A Precompute of the Project begins. Returns its Previews, which show what is on screen
        now, and keeps them up to date with the views until ``end_previews``. The other arguments
        are those of ``Previews``."""

    def end_previews(self) -> None:
        """No more Previews are wanted. Does nothing if none are."""

    def show_preview(self, frame: Frame, origin: WaveOrigin) -> None:
        """Show a Preview."""


class PrecomputePhase(Enum):
    """What the controller does or waits for. See the module docstring."""

    IDLE = auto()
    NO_SOURCE = auto()
    SETTLING = auto()
    MEASURING = auto()
    RUNNING = auto()
    READY = auto()
    MANUAL = auto()
    TOO_LONG = auto()
    REFUSED = auto()
    CANCELLED = auto()
    FAILED = auto()


@dataclass(frozen=True, kw_only=True)
class PrecomputeForecast:
    """What an Edit that led to a Project would lead to."""

    phase: PrecomputePhase  # NO_SOURCE, MEASURING, RUNNING, MANUAL, TOO_LONG or REFUSED
    estimate: PrecomputeEstimate | None = None  # None: REFUSED
    gpu_memory_shortage: NotEnoughGpuMemoryError | None = None  # if REFUSED


def _automatic_phase(project: Project, precompute_time: float) -> PrecomputePhase:
    """Whether a Precompute that takes this long [s] starts by itself, or why it doesn't."""
    if not project.simulation.auto_precompute:
        return PrecomputePhase.MANUAL
    if precompute_time > AUTOMATIC_TIME_LIMIT:
        return PrecomputePhase.TOO_LONG
    return PrecomputePhase.RUNNING


@dataclass(eq=False)
class _Job:
    """A Precompute the worker was asked for and hasn't reported on yet."""

    origin: WaveOrigin
    cancelled_by_hand: bool = False
    of_another_document: bool = False  # New or Open came after it


class PrecomputeController:
    """See the module docstring.

    Args:
        worker: runs the Precomputes. None only in tests that never call ``open``.
        event_loop: the GUI's.
        on_change: called after everything that changed a public attribute, progress included.
        preview_screen: shows the Previews. None: there are none.
        clock: returns wall-clock time [s], the same as the Previews' own; replaceable for tests.
    """

    def __init__(
        self,
        worker: SimulationWorker | None,
        event_loop: EventLoop,
        on_change: Callable[[], None],
        preview_screen: PreviewScreen | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._worker = worker
        self._event_loop = event_loop
        self._on_change = on_change
        self._preview_screen = preview_screen
        self._clock = clock
        self._project: Project | None = None
        self._inputs: SimulationInputs | None = None
        self._coordinate_shift = (0.0, 0.0)  # [m] that of the document
        self._run: PrecomputeRun | None = None
        self._job: _Job | None = None  # not reported yet, whether it is still wanted or not
        self._measuring = False
        self._requested = False  # with the button, for the present inputs
        self._asked_at = 0.0  # [s] by the clock: when the user last did what leads to a Precompute
        self._starts_by_itself = False  # after the delay, as far as is known at the edit
        self._settling_number = 0  # [-] only the newest delay counts
        self._held = False  # a drag is under way
        self._overdue = False  # there was something to evaluate since then
        self._estimate: tuple[object, PrecomputeEstimate] | None = None  # (what it is for, it)
        self.phase = PrecomputePhase.IDLE
        self.progress = (0, 0)  # [-] (steps done, total steps) while RUNNING
        self.failure = ""  # why the last Precompute failed, while FAILED
        self.gpu_memory_shortage: NotEnoughGpuMemoryError | None = None  # both numbers, if REFUSED

    # ============================================
    # Reading
    # ============================================

    @property
    def run(self) -> PrecomputeRun | None:
        """The kept run, Outdated or not. None: the worker holds no Checkpoints of any use."""
        return self._run

    @property
    def current_run(self) -> PrecomputeRun | None:
        """The kept run if it is the present Scene's, else None: whatever is on screen then is
        Outdated."""
        if self._run is None or self._run.inputs != self._inputs:
            return None
        return self._run

    @property
    def valid_inputs(self) -> SimulationInputs | None:
        """What an image must have been computed from to count as the present Scene's waves. None:
        every image is Outdated."""
        if self.current_run is not None:
            return self._run.inputs  # equal to the present ones, and quicker to compare
        return self._inputs if self.phase is PrecomputePhase.RUNNING else None

    @property
    def all_sources_are_off(self) -> bool:
        """Whether the Scene has Sources, but all of them are Switched off."""
        if self._project is None:
            return False
        scene = self._project.scene
        return bool(scene.sources) and not scene.enabled_sources

    @property
    def waves_expected(self) -> bool:
        """Whether Frames of the present Scene will follow without the user doing anything."""
        if self.phase is PrecomputePhase.SETTLING:
            return self._starts_by_itself
        if self.phase is PrecomputePhase.RUNNING:
            return not self.cancelling
        return self.phase in (PrecomputePhase.MEASURING, PrecomputePhase.READY)

    @property
    def measuring(self) -> bool:
        """Whether this machine's speeds are being measured, in whatever phase."""
        return self._measuring

    @property
    def cancelling(self) -> bool:
        """Whether the running Precompute was cancelled by hand and hasn't stopped yet."""
        return (
            self.phase is PrecomputePhase.RUNNING
            and self._job is not None
            and self._job.cancelled_by_hand
        )

    @property
    def can_cancel(self) -> bool:
        return self.phase is PrecomputePhase.RUNNING and not self.cancelling

    @property
    def can_precompute(self) -> bool:
        """Whether the Precompute button has something to do."""
        if self.phase is PrecomputePhase.READY:
            return not self._run.result.completed
        return self.phase not in (
            PrecomputePhase.IDLE,
            PrecomputePhase.NO_SOURCE,
            PrecomputePhase.RUNNING,
        ) and not (self.phase is PrecomputePhase.MEASURING and self._requested)

    @property
    def waits_for_the_button(self) -> bool:
        """Whether nothing more happens until the user presses Precompute or edits the Scene."""
        return self.phase in (
            PrecomputePhase.MANUAL,
            PrecomputePhase.TOO_LONG,
            PrecomputePhase.CANCELLED,
        )

    def estimate(self) -> PrecomputeEstimate:
        """The estimate for the open Project. Computed once per Scene: under 1 ms for usual Scenes,
        50 ms for 37,600 × 13,600 cells. The Precompute makes its own, which differs if there is
        more or less memory for Checkpoints by then. Its times are None until this machine's speeds
        are measured. Raises MemoryError for absurdly many steps."""
        calibration: MachineCalibration | None = self._worker.calibration
        subject = (self._inputs, calibration)
        if self._estimate is None or self._estimate[0] != subject:
            memory_limit = self._worker.available_gpu_memory()  # [byte]
            estimate = estimate_precompute(self._project, calibration, memory_limit)
            self._estimate = (subject, estimate)
        return self._estimate[1]

    def forecast(self, project: Project) -> PrecomputeForecast:
        """What would happen if an Edit led to this Project, to show it during a drag. Nothing
        changes. About 0.5 ms for usual Scenes, and quicker for one that is REFUSED. Raises
        MemoryError or ArithmeticError for one that is absurdly large."""
        needed = gpu_memory_estimate(project.scene)  # [byte]
        available = self._worker.available_gpu_memory()  # [byte]
        if needed > available:  # first, as the time of a huge grid would take long to estimate
            shortage = NotEnoughGpuMemoryError(needed, available)
            return PrecomputeForecast(phase=PrecomputePhase.REFUSED, gpu_memory_shortage=shortage)
        estimate = estimate_precompute(project, self._worker.calibration, available)
        if not project.scene.enabled_sources:
            phase = PrecomputePhase.NO_SOURCE
        elif estimate.precompute_time is None:
            phase = PrecomputePhase.MEASURING
        else:
            phase = _automatic_phase(project, estimate.precompute_time)
        return PrecomputeForecast(phase=phase, estimate=estimate)

    # ============================================
    # The document
    # ============================================

    def open(self, project: Project, coordinate_shift: tuple[float, float] = (0.0, 0.0)) -> None:
        """Another Project was opened (New, Open, or the start): begin from scratch, at once. The
        shift [m] is that of the document (``Document.coordinate_shift``)."""
        if self._job is not None:
            self._job.of_another_document = True
        self._run = None
        self._coordinate_shift = coordinate_shift
        self._take_over(project)
        if self._worker.calibration is None:
            self._measure()  # also for an empty Scene, so that it is done before it is needed
        self._reconsider(delay=0.0)
        self._on_change()

    def update(self, project: Project, coordinate_shift: tuple[float, float] = (0.0, 0.0)) -> None:
        """The open Project was edited, or an edit was undone or redone. The arguments are those
        of ``open``."""
        self._coordinate_shift = coordinate_shift
        if self.phase is PrecomputePhase.IDLE:
            return
        previous, self._project = self._project, project
        if simulation_inputs(project) != self._inputs:
            self._take_over(project)
            self._reconsider(delay=EDIT_DELAY)
        elif project.simulation.auto_precompute != previous.simulation.auto_precompute:
            if self.phase in (PrecomputePhase.MANUAL, PrecomputePhase.TOO_LONG):
                self._asked_at = self._clock()
                self._evaluate()
        else:
            return
        self._on_change()

    def close(self) -> None:
        """The window closes: cancel, and ignore whatever still arrives."""
        self._stop_job()
        self._stop_waiting()
        self._run = self._job = None
        self.phase = PrecomputePhase.IDLE

    def _take_over(self, project: Project) -> None:
        """Make this the Project to Precompute. What is running no longer fits."""
        self._stop_job()
        self._project = project
        self._inputs = simulation_inputs(project)
        self._requested = False
        self._asked_at = self._clock()

    def _stop_job(self) -> None:
        if self._worker is not None:
            self._worker.cancel_precompute()  # does nothing if none is running
        self._end_previews()

    def _end_previews(self) -> None:
        if self._preview_screen is not None:
            self._preview_screen.end_previews()

    def _stop_waiting(self) -> None:
        """Forget every evaluation that is still to come."""
        self._settling_number += 1
        self._overdue = False

    # ============================================
    # Drags
    # ============================================

    def hold(self) -> None:
        """A drag begins: start nothing until ``release``."""
        self._held = True

    def release(self) -> None:
        """The drag is over. Call it after its Edit, so that what the Edit makes pointless isn't
        started first. Does nothing if nothing is held."""
        self._held = False
        if self._overdue:
            self._overdue = False
            self._asked_at = self._clock()
            self._evaluate()
            self._on_change()

    # ============================================
    # The buttons
    # ============================================

    def precompute_now(self) -> None:
        """The Precompute button: start without waiting, however long it takes."""
        if self.can_precompute:
            self._requested = True
            self._asked_at = self._clock()
            self._evaluate()
            self._on_change()

    def cancel(self) -> None:
        """The Cancel button: stop, and keep the part that is computed."""
        if self.can_cancel:
            self._job.cancelled_by_hand = True
            self._stop_job()
            self._on_change()

    # ============================================
    # Deciding
    # ============================================

    def _reconsider(self, delay: float) -> None:
        """The inputs have changed: find the phase that follows, and evaluate after a delay [s]."""
        self._stop_waiting()  # an older delay no longer counts
        if self.current_run is not None:
            self.phase = PrecomputePhase.READY
        elif not self._project.scene.enabled_sources:
            self.phase = PrecomputePhase.NO_SOURCE
        elif delay > 0:
            self.phase = PrecomputePhase.SETTLING
            self._starts_by_itself = self._would_start()
            number = self._settling_number
            self._event_loop.call_later(delay, lambda: self._on_settled(number))
        else:
            self.phase = PrecomputePhase.SETTLING  # only seen while a drag holds everything
            self._starts_by_itself = True
            self._evaluate()

    def _on_settled(self, number: int) -> None:
        if number == self._settling_number and self.phase is PrecomputePhase.SETTLING:
            self._evaluate()
            self._on_change()

    def _evaluate(self) -> None:
        """Start the Precompute, or find out what it has to wait for."""
        if self._held:
            self._overdue = True
            return
        try:
            self.phase = self._next_phase()
            if self.phase is PrecomputePhase.MEASURING:
                self._measure()
            elif self.phase is PrecomputePhase.RUNNING:
                self._start()
        except Exception as error:  # for example a duration with more steps than fit the RAM
            self._fail(error)

    def _would_start(self) -> bool:
        """Whether an evaluation now would lead to a Precompute. The one after the delay may still
        find otherwise. Most of its time is the estimate, which that one then uses again."""
        try:
            return self._next_phase() in (PrecomputePhase.RUNNING, PrecomputePhase.MEASURING)
        except Exception:  # reported by the evaluation itself
            return False

    def _next_phase(self) -> PrecomputePhase:
        if self._job is None and not self._measuring:
            needed = gpu_memory_estimate(self._project.scene)  # [byte]
            available = self._worker.available_gpu_memory()  # [byte]
            if needed > available:
                self.gpu_memory_shortage = NotEnoughGpuMemoryError(needed, available)
                return PrecomputePhase.REFUSED
        # Otherwise the worker is still busy with its grids, and checks again when it gets there.
        if self._worker.calibration is None:
            return PrecomputePhase.MEASURING
        precompute_time = self.estimate().precompute_time  # [s]
        if precompute_time is None:  # the worker has dropped the calibration in between
            return PrecomputePhase.MEASURING
        if self._requested:
            return PrecomputePhase.RUNNING
        return _automatic_phase(self._project, precompute_time)

    def _start(self) -> None:
        job = _Job(
            WaveOrigin(
                project=self._project,
                inputs=self._inputs,
                coordinate_shift=self._coordinate_shift,
            )
        )
        call_soon = self._event_loop.call_soon
        previews = None
        if self._preview_screen is not None:
            previews = self._preview_screen.begin_previews(
                self._project,
                self._asked_at + PREVIEW_DELAY,
                lambda frame: call_soon(lambda: self._on_preview(job, frame)),
            )
        handle = self._worker.start_precompute(
            self._project,
            lambda done, total: call_soon(lambda: self._on_progress(job, done, total)),
            previews,
        )
        self._job = job
        self._run = None  # the worker drops its Checkpoints
        self.progress = (0, self.estimate().total_steps)
        handle.future.add_done_callback(
            lambda future: call_soon(lambda: self._on_result(job, future))
        )

    def _fail(self, error: BaseException) -> None:
        self.failure = str(error) or type(error).__name__
        self.phase = PrecomputePhase.FAILED
        self._end_previews()

    def _measure(self) -> None:
        """Measure this machine's speeds, unless that is already under way."""
        if self._measuring:
            return
        call_soon = self._event_loop.call_soon
        self._worker.calibrate(force=False).add_done_callback(
            lambda future: call_soon(lambda: self._on_measured(future))
        )
        self._measuring = True

    # ============================================
    # The worker's reports
    # ============================================

    def _on_measured(self, future: Future) -> None:
        self._measuring = False
        if self.phase is PrecomputePhase.IDLE:
            return
        if self.phase is PrecomputePhase.MEASURING:
            error = future.exception()
            if error is None:
                self._evaluate()
            else:
                self._fail(error)
        self._on_change()

    def _on_progress(self, job: _Job, steps_done: int, total_steps: int) -> None:
        if job is self._job and self.phase is PrecomputePhase.RUNNING:
            self.progress = (steps_done, total_steps)
            self._on_change()

    def _on_preview(self, job: _Job, frame: Frame) -> None:
        if job is self._job and self.can_cancel:  # it runs, and nobody has cancelled it
            self._preview_screen.show_preview(frame, job.origin)

    def _on_result(self, job: _Job, future: Future) -> None:
        if job is not self._job:
            return  # a newer one was started, or the window is closed
        self._job = None
        self._end_previews()
        wanted = self.phase is PrecomputePhase.RUNNING
        error = future.exception()
        result: PrecomputeResult | None = None if error is not None else future.result()
        usable = result is not None and (
            result.completed or (job.cancelled_by_hand and result.last_step > 0)
        )
        if usable and not job.of_another_document:
            origin = job.origin
            self._run = PrecomputeRun(
                project=origin.project,
                inputs=origin.inputs,
                coordinate_shift=origin.coordinate_shift,
                result=result,
            )
        if self.current_run is not None:
            self._stop_waiting()
            self.phase = PrecomputePhase.READY
        elif wanted and isinstance(error, NotEnoughGpuMemoryError):
            self.gpu_memory_shortage = error
            self.phase = PrecomputePhase.REFUSED
        elif wanted and error is not None:
            self._fail(error)
        elif wanted:
            self.phase = PrecomputePhase.CANCELLED
        self._on_change()
