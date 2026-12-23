"""Stand-ins for the worker thread and the GUI's event loop, to drive the Precompute controller
through every order of events (test_app_precompute_controller.py, test_gui_precompute.py). No Qt,
no GPU and no real time: nothing happens until the test lets it.

``SerialWorker`` keeps the one property that decides the races: jobs run one after another in the
order they were submitted, and there is one set of Checkpoints, which the next Precompute drops
when it *begins* on the worker, not when it is asked for. Its Previews are the real ones, drawn from
a solver that only knows its step, and every image says which Precompute it was drawn for.
"""

import heapq
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from gui_fakes import FAKE_CALIBRATION

from wave_dojo.app import Frame, PrecomputeResult, Previews, estimate_precompute
from wave_dojo.model import Project
from wave_dojo.solver import stable_time_step
from wave_dojo.solver.rendering import AutomaticRange, RenderedImage

GIB = 2**30  # [byte]


class FakeEventLoop:
    """An event loop whose clock [s] only moves in ``advance``."""

    def __init__(self) -> None:
        self.now = 0.0  # [s]
        self._soon: deque = deque()
        self._timers: list = []
        self._count = 0  # [-] keeps timers of the same moment in order

    def call_soon(self, function) -> None:
        self._soon.append(function)

    def call_later(self, delay, function) -> None:
        self._count += 1
        heapq.heappush(self._timers, (self.now + delay, self._count, function))

    def run_one(self) -> bool:
        """Run the oldest function handed over. Returns whether there was one."""
        if not self._soon:
            return False
        self._soon.popleft()()
        return True

    def run_all(self) -> None:
        while self.run_one():
            pass

    def advance(self, duration: float) -> None:
        """Let time [s] pass, running what falls due."""
        self.run_all()
        end = self.now + duration
        while self._timers and self._timers[0][0] <= end + 1e-9:
            self.now, _, function = heapq.heappop(self._timers)
            function()
            self.run_all()
        self.now = end


def control_delays(window) -> FakeEventLoop:
    """Give the Precompute controller of an EditorWindow an event loop that the test moves on. The
    delay after an edit is then over when the test says so, however slow the computer is."""
    window.precomputes._event_loop = FakeEventLoop()
    return window.precomputes._event_loop


@dataclass(eq=False)
class FakeJob:
    """A Precompute the SerialWorker was asked for."""

    project: Project
    progress: object
    previews: Previews | None = None
    future: Future = field(default_factory=Future)
    cancelled: bool = False
    began: bool = False
    steps_done: int = 0  # [-]


class SerialWorker:
    """Runs its queue one piece at a time, whenever the test calls ``work``. See the module
    docstring. A Precompute takes ``pieces`` pieces to compute, and one to begin. A moment to show
    in a Preview cuts one of them into two."""

    def __init__(self, pieces: int = 4) -> None:
        self.pieces = pieces
        self.calibration = FAKE_CALIBRATION
        self.available_memory = 4 * GIB  # [byte] for the solver and its Checkpoints
        self.error: Exception | None = None  # what the next Precompute fails with
        self.queue: deque = deque()
        self.jobs: list[FakeJob] = []  # every Precompute ever asked for
        self.calibration_count = 0  # [-]
        self.held: SimpleNamespace | None = None  # the Checkpoints: project and last_step
        self.closed = False

    # ---- what the controller and the window call ----

    def available_gpu_memory(self):
        return self.available_memory

    def start_precompute(self, project, progress=None, previews=None) -> FakeJob:
        self.cancel_precompute()
        job = FakeJob(project, progress, previews)
        self.jobs.append(job)
        self.queue.append(job)
        return job

    def cancel_precompute(self) -> None:
        if self.jobs:
            self.jobs[-1].cancelled = True

    def calibrate(self, force=True) -> Future:
        future: Future = Future()
        self.queue.append((self._calibrate, (), future))
        return future

    def submit(self, function, request) -> Future:
        """Render a Frame, whatever the function is."""
        future: Future = Future()
        self.queue.append((self._render, (request,), future))
        return future

    def close(self) -> None:
        self.closed = True
        while self.work():
            pass

    # ---- on the "worker thread" ----

    def _calibrate(self):
        self.calibration_count += 1
        self.calibration = FAKE_CALIBRATION
        return self.calibration

    def _render(self, request) -> Frame:
        """A Frame whose colour is the number of the job it was computed from (``job_of``)."""
        if self.held is None or request.step_number > self.held.last_step:
            raise ValueError("nothing to seek in")
        images = tuple(
            self._image(self.held.job_index, view.output_size, view.value_range)
            for view in request.views
        )
        return Frame(request=request, images=images, compute_time=0.0)

    @staticmethod
    def _image(job_index: int, output_size, value_range) -> RenderedImage:
        width, height = output_size
        pixels = np.full((height, width, 4), 255, dtype=np.uint8)
        pixels[..., 0] = job_index % 256
        pixels[..., 1] = job_index // 256
        if isinstance(value_range, AutomaticRange):
            value_range = value_range.fallback
        return RenderedImage(pixels, value_range)

    def _preview(self, job: FakeJob) -> None:
        """What the Simulation does after every chunk of steps."""
        if job.previews is None:
            return
        index = self.jobs.index(job)

        def render(
            view, output_size, quantity, colormap, value_range, interpolated
        ) -> RenderedImage:
            return self._image(index, output_size, value_range)

        job.previews.draw_if_due(SimpleNamespace(step_number=job.steps_done, render=render))

    def job_of(self, pixels) -> FakeJob:
        """The Precompute an image was rendered from."""
        return self.jobs[int(pixels[0, 0, 0]) + 256 * int(pixels[0, 0, 1])]

    def work(self) -> bool:
        """Do the next piece of work. Returns whether there was any."""
        if not self.queue:
            return False
        head = self.queue[0]
        if isinstance(head, FakeJob):
            if self._work_on(head):
                self.queue.popleft()
            return True
        self.queue.popleft()
        function, arguments, future = head
        try:
            future.set_result(function(*arguments))
        except Exception as error:
            future.set_exception(error)
        return True

    def _work_on(self, job: FakeJob) -> bool:
        """One piece of a Precompute. Returns whether it is finished."""
        total_steps = estimate_precompute(job.project).total_steps
        if not job.began:
            job.began = True
            self.held = None
            if self.error is not None:
                error, self.error = self.error, None
                job.future.set_exception(error)
                return True
            if job.previews is not None and not job.cancelled:
                job.previews.begin(stable_time_step(job.project.scene.cell_size), total_steps)
                self._preview(job)
            return False
        if not job.cancelled:
            stop = min(job.steps_done + -(-total_steps // self.pieces), total_steps)
            if job.previews is not None and job.steps_done < job.previews.step_number:
                stop = min(stop, job.previews.step_number)
            job.steps_done = stop
            self._preview(job)
            if job.progress is not None:
                job.progress(job.steps_done, total_steps)
            if job.steps_done < total_steps:
                return False
        self.held = SimpleNamespace(
            project=job.project, last_step=job.steps_done, job_index=self.jobs.index(job)
        )
        job.future.set_result(
            PrecomputeResult(
                estimate=estimate_precompute(job.project),
                completed=job.steps_done == total_steps,
                last_step=job.steps_done,
                checkpoint_count=1,
                checkpoint_memory=2**20,
                overlaps=(),
                elapsed_time=1.0,
            )
        )
        return True
