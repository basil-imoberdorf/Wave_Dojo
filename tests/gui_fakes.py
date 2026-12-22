"""Stand-ins for the parts of the application that the widget tests leave out: the worker with its
GPU, the user who answers the dialogs, and the wall clock.
"""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np

from wave_dojo.app import Frame, PrecomputeResult, estimate_precompute
from wave_dojo.gui.dialogs import RecoveryChoice, SaveChoice


class FakeClock:
    """Wall-clock time [s] that only moves when told to."""

    def __init__(self) -> None:
        self.now = 0.0  # [s]

    def __call__(self) -> float:
        return self.now


class FakeWorker:
    """Has the methods of SimulationWorker that the window uses. Frames are black and ready at
    once. A Precompute finishes when the test calls ``finish``."""

    def __init__(self) -> None:
        self.jobs: list[SimpleNamespace] = []  # one per started Precompute
        self.frame_steps: list[int] = []  # [-] the steps of the Frames asked for
        self.cancel_count = 0  # [-]
        self.closed = False

    def estimate(self, project) -> Future:
        future: Future = Future()
        future.set_result(estimate_precompute(project))
        return future

    def start_precompute(self, project, progress=None) -> SimpleNamespace:
        job = SimpleNamespace(project=project, progress=progress, future=Future())
        self.jobs.append(job)
        return job

    def cancel_precompute(self) -> None:
        self.cancel_count += 1

    def finish(self, index: int = -1) -> PrecomputeResult:
        """Complete a started Precompute."""
        job = self.jobs[index]
        estimate = estimate_precompute(job.project)
        result = PrecomputeResult(
            estimate=estimate,
            completed=True,
            last_step=estimate.total_steps,
            checkpoint_count=1,
            checkpoint_memory=2**20,
            overlaps=(),
            elapsed_time=1.0,
        )
        job.future.set_result(result)
        return result

    def submit(self, function, request) -> Future:
        self.frame_steps.append(request.step_number)
        images = tuple(
            np.full((view.output_size[1], view.output_size[0], 4), 255, dtype=np.uint8)
            for view in request.views
        )
        future: Future = Future()
        future.set_result(Frame(request=request, images=images, compute_time=0.0))
        return future

    def close(self) -> None:
        self.closed = True


class FakeDialogs:
    """Answers with what the test has set, and remembers what was asked."""

    def __init__(self) -> None:
        self.asked: list[str] = []
        self.errors: list[str] = []
        self.path_to_open = None
        self.path_to_save = None
        self.save_choice = SaveChoice.CANCEL
        self.recovery_choice = RecoveryChoice.LATER

    def open_path(self, folder):
        self.asked.append("open")
        return self.path_to_open

    def save_path(self, suggestion):
        self.asked.append("save as")
        return self.path_to_save

    def save_changes(self, name):
        self.asked.append("save changes")
        return self.save_choice

    def recovery(self, name, written_at):
        self.asked.append(f"recovery of {name}")
        return self.recovery_choice

    def error(self, message):
        self.errors.append(message)
