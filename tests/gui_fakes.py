"""Stand-ins for the parts of the application that the widget tests leave out: the worker with its
GPU, the user who answers the dialogs, and the wall clock.
"""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np

from wave_dojo.app import (
    Frame,
    MachineCalibration,
    PrecomputeResult,
    ProbeSamples,
    estimate_precompute,
)
from wave_dojo.gui.dialogs import RecoveryChoice, SaveChoice
from wave_dojo.solver import Quantity, stable_time_step
from wave_dojo.solver.rendering import AutomaticRange, RenderedImage

# the speeds of the machine that Wave Dojo is developed on, rounded
FAKE_CALIBRATION = MachineCalibration(
    tile_time=0.36e-6,
    launch_overhead=8e-6,
    minimum_launch_time=17e-6,
    scene_setup_overhead=3e-3,
    scene_setup_rate=80e6,
    further_run_setup_overhead=1e-3,
    further_run_setup_rate=160e6,
    checkpoint_save_overhead=0.2e-3,
    checkpoint_save_rate=28e9,
    checkpoint_load_rate=110e9,
    backend="fake",
    machine="fake",
)


class FakeClock:
    """Wall-clock time [s] that only moves when told to."""

    def __init__(self) -> None:
        self.now = 0.0  # [s]

    def __call__(self) -> float:
        return self.now


class FakeWorker:
    """Has the methods of SimulationWorker that the window uses. Frames are white and ready at
    once. With the auto scale, their largest value is that of ``largest_value``. A Precompute
    finishes when the test calls ``finish``, and delivers a Preview when it calls ``preview``."""

    def __init__(self) -> None:
        self.jobs: list[SimpleNamespace] = []  # one per started Precompute
        self.frame_steps: list[int] = []  # [-] the steps of the Frames asked for
        self.cancel_count = 0  # [-]
        self.closed = False
        self.calibration = FAKE_CALIBRATION

    def available_gpu_memory(self) -> int:
        return 4 * 2**30  # [byte]

    def start_precompute(self, project, progress=None, previews=None) -> SimpleNamespace:
        job = SimpleNamespace(
            project=project, progress=progress, previews=previews, future=Future()
        )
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

    def preview(self, step_number: int | None = None, index: int = -1) -> None:
        """A started Precompute has reached a step on the way to the moment, or (None) the moment
        itself, and draws what the views want to see by now."""
        job = self.jobs[index]
        last_step = estimate_precompute(job.project).total_steps
        job.previews.begin(stable_time_step(job.project.scene.cell_size), last_step)
        solver = SimpleNamespace(render=None, sample_line=None)
        solver.step_number = job.previews.step_number if step_number is None else step_number

        def render(
            view, output_size, quantity, colormap, value_range, interpolated
        ) -> RenderedImage:
            return self.render(solver.step_number, output_size, value_range)

        def sample_line(start, end, sample_count, quantity) -> np.ndarray:
            return self.samples(solver.step_number, start, end, sample_count, quantity)

        solver.render, solver.sample_line = render, sample_line
        job.previews.draw_if_due(solver)

    @staticmethod
    def largest_value(step_number: int) -> float:
        """The largest |u| [u] or I [u²] in a Frame of this step."""
        return 0.01 * step_number

    def submit(self, function, request) -> Future:
        self.frame_steps.append(request.step_number)

        images = tuple(
            self.render(request.step_number, view.output_size, view.value_range)
            for view in request.views
        )
        samples = tuple(
            ProbeSamples(
                line,
                {
                    view.quantity: self.samples(
                        request.step_number, line.start, line.end, line.sample_count, view.quantity
                    )
                    for view in request.views
                },
                {
                    view.quantity: tuple(
                        share
                        * self.samples(
                            request.step_number,
                            line.start,
                            line.end,
                            line.sample_count,
                            view.quantity,
                        )
                        for share in self.shares(len(line.wavelengths))
                    )
                    for view in request.views
                    if line.wavelengths
                },
            )
            for line in request.probes
        )
        future: Future = Future()
        future.set_result(Frame(request, images, compute_time=0.0, samples=samples))
        return future

    @staticmethod
    def shares(wavelength_count: int) -> list[float]:
        """What each wavelength has of the made-up wave [-]: the first the least, 1 in all."""
        total = wavelength_count * (wavelength_count + 1) / 2
        return [(index + 1) / total for index in range(wavelength_count)]

    @staticmethod
    def samples(step_number: int, start, end, sample_count: int, quantity) -> np.ndarray:
        """A made-up wave along a line of the Scene, which grows with the step: u = 0.001 · step ·
        exp(−((y − 16.5 µm)/3 µm)²) at the height y, and I = u²."""
        y = np.linspace(start[1], end[1], sample_count)  # [m]
        field = 0.001 * step_number * np.exp(-(((y - 16.5e-6) / 3e-6) ** 2))  # [u]
        return (field if quantity is Quantity.FIELD else field**2).astype(np.float32)

    def render(self, step_number: int, output_size, value_range) -> RenderedImage:
        """A white image of a step."""
        if isinstance(value_range, AutomaticRange):
            largest = self.largest_value(step_number)
            value_range = value_range.range_up_to(largest / value_range.divisor)
        pixels = np.full((output_size[1], output_size[0], 4), 255, dtype=np.uint8)
        return RenderedImage(pixels, value_range)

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
        self.colour_choice = None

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

    def colour(self, present):
        self.asked.append(f"colour instead of {present}")
        return self.colour_choice

    def error(self, message):
        self.errors.append(message)
