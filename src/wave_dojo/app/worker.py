"""SimulationWorker: all GPU work on one dedicated thread (SPEC §4).

The worker thread runs every job that needs the solver: Precomputes, seeks, Probe samples and
rendering. Callers on other threads (the GUI) submit jobs and get a
``concurrent.futures.Future`` back, so they never block. Jobs run one at a time, in the order
they were submitted.

- ``start_precompute`` returns a ``PrecomputeJob``. ``cancel()`` stops it after the current
  chunk of steps (``simulation.py``). Starting a new Precompute cancels the running one. One that
  is cancelled while it still waits in the queue does no work at all.
- ``submit(function, *args)`` runs ``function(simulation, *args)`` on the worker thread, for
  anything else that needs the solver.
- The machine calibration is loaded from its cache when the worker starts. If there is none, the
  first Precompute measures it (about 2 s) and caches it. ``calibrate()`` measures it again.
- **A calibration from a busy GPU corrects itself.** All its times are too long, so sooner or later
  a Precompute is clearly faster than estimated (``estimates.calibration_is_disproved``). Then the
  calibration and its cache are dropped, as if there had never been one: the next Precompute, or
  the next start, measures again. This happens only once per worker. If the GPU is busy now and
  then, it would otherwise go on and on.
- A Scene whose solver alone needs more GPU memory than it may have fails with
  ``NotEnoughGpuMemoryError`` before anything is touched: the old Checkpoints stay.
- ``close()`` cancels, and frees the solver and the Checkpoints on the worker thread. It is also
  registered to run at interpreter exit.

**The GIL.** No call of the solver holds the GIL while it waits for the GPU, so the other threads
go on. Importing Numba and loading the compiled functions of the rasterizer and the solver does hold
it (about 0.7 s, or several seconds when they must be compiled), so the worker does that when it
starts, and ``ready`` waits for it.
"""

import atexit
import contextlib
import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from wave_dojo.app.calibration import (
    MachineCalibration,
    default_calibration_path,
    load_calibration,
    measure_machine,
    save_calibration,
)
from wave_dojo.app.estimates import calibration_is_disproved, gpu_memory_estimate
from wave_dojo.app.gpu_memory import NotEnoughGpuMemoryError, gpu_memory_limit
from wave_dojo.app.previews import Previews
from wave_dojo.app.simulation import (
    MemoryLimit,
    PrecomputeResult,
    ProgressCallback,
    Simulation,
    SolverFactory,
)
from wave_dojo.model import Project
from wave_dojo.raster import prepare_rasterizer

_THREAD_NAME = "wave-dojo-solver"


class PrecomputeJob:
    """A Precompute running on the worker. Its future gives the ``PrecomputeResult``, also when
    cancelled (then ``completed`` is False)."""

    def __init__(self, future: "Future[PrecomputeResult]", cancel_event: threading.Event) -> None:
        self.future = future
        self._cancel_event = cancel_event

    def cancel(self) -> None:
        """Ask the Precompute to stop. It stops after the current chunk of steps."""
        self._cancel_event.set()

    def done(self) -> bool:
        return self.future.done()

    def result(self, timeout: float | None = None) -> PrecomputeResult:
        """Wait for the result (or the job's exception) for at most timeout [s]."""
        return self.future.result(timeout)


class SimulationWorker:
    """The solver's dedicated thread with its Simulation. See the module docstring.

    Args:
        calibration_path: where the machine calibration is cached. None: don't cache it.
        solver_factory: makes a Solver from a Medium; default ``CudaSolver``.
        memory_limit: how much GPU memory a Precompute may take, see ``Simulation``.
    """

    def __init__(
        self,
        calibration_path: Path | None = default_calibration_path(),  # noqa: B008
        solver_factory: SolverFactory | None = None,
        memory_limit: MemoryLimit = gpu_memory_limit,
    ) -> None:
        self._calibration_path = calibration_path
        self._solver_factory = solver_factory
        self._memory_limit = memory_limit
        self._backend = ""  # the GPU's name, which the calibration belongs to
        self._has_dropped_calibration = False
        self._simulation: Simulation | None = None
        self._current_job: PrecomputeJob | None = None
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()  # guards _closed and _current_job
        self._closed = False
        self._thread = threading.Thread(target=self._serve, name=_THREAD_NAME, daemon=True)
        self._thread.start()
        self.ready: Future[None] = self._enqueue(self._start)  # GPU ready, calibration loaded
        atexit.register(self.close)

    # --------------------------------------------
    # On the worker thread
    # --------------------------------------------

    def _serve(self) -> None:
        while True:
            item = self._jobs.get()
            if item is None:
                return
            future, function, arguments = item
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(function(*arguments))
            except BaseException as error:  # handed to the caller through the future
                future.set_exception(error)

    def _start(self) -> None:
        from wave_dojo.solver.cuda_driver import device_name
        from wave_dojo.solver.cuda_solver import prepare_cuda_solver

        prepare_cuda_solver()
        self._backend = device_name()
        prepare_rasterizer()
        self._memory_limit(0)  # loads NVML here, so that the GUI doesn't wait for it
        calibration = None
        if self._calibration_path is not None:
            calibration = load_calibration(self._calibration_path, self._backend)
        self._simulation = Simulation(calibration, self._solver_factory, self._memory_limit)

    def _require_simulation(self) -> Simulation:
        if self._simulation is None:
            raise RuntimeError(
                "the SimulationWorker failed to start the GPU; see the exception of its `ready`"
            )
        return self._simulation

    def _calibrate(self, force: bool) -> MachineCalibration:
        simulation = self._require_simulation()
        if simulation.calibration is None or force:
            simulation.calibration = measure_machine(self._backend, self._solver_factory)
            if self._calibration_path is not None:
                save_calibration(simulation.calibration, self._calibration_path)
        return simulation.calibration

    def _precompute(
        self,
        project: Project,
        cancel_event: threading.Event,
        progress: ProgressCallback | None,
        previews: Previews | None,
    ) -> PrecomputeResult:
        self._calibrate(force=False)
        needed = gpu_memory_estimate(project.scene)  # [byte]
        available = self.available_gpu_memory()  # [byte]
        if needed > available:
            raise NotEnoughGpuMemoryError(needed, available)
        simulation = self._require_simulation()
        result = simulation.precompute(project, cancel_event, progress, previews)
        if (
            result.completed
            and not self._has_dropped_calibration
            and calibration_is_disproved(
                simulation.calibration, result.estimate, result.elapsed_time
            )
        ):
            self._drop_calibration()
        return result

    def _drop_calibration(self) -> None:
        self._has_dropped_calibration = True
        self._require_simulation().calibration = None
        if self._calibration_path is not None:
            with contextlib.suppress(OSError):  # then the next start finds it out again
                self._calibration_path.unlink(missing_ok=True)

    def _shut_down(self) -> None:
        if self._simulation is not None:
            self._simulation.close()

    # --------------------------------------------
    # From any thread
    # --------------------------------------------

    @property
    def calibration(self) -> MachineCalibration | None:
        """This machine's speeds, or None while they aren't measured yet (``calibrate``). It can
        become None again at the end of a Precompute, see the module docstring."""
        return None if self._simulation is None else self._simulation.calibration

    def available_gpu_memory(self) -> int:
        """GPU memory [byte] that the next Precompute may take, Checkpoints included
        (``gpu_memory.gpu_memory_limit``). What the present one holds counts as available.

        It takes a few µs on any thread, but while a Precompute runs it can be wrong by the size
        of a grid or a Checkpoint, because these are being replaced. The Precompute itself checks
        again on the worker thread, where the number is right."""
        if self._simulation is None:
            return self._memory_limit(0)
        return self._simulation.memory_limit

    def _enqueue(self, function: Callable, *arguments: Any) -> Future:
        future: Future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("the SimulationWorker is closed")
            self._jobs.put((future, function, arguments))
        return future

    def submit(self, function: Callable[..., Any], *arguments: Any) -> Future:
        """Run function(simulation, *arguments) on the worker thread, after the jobs before it."""
        return self._enqueue(lambda: function(self._require_simulation(), *arguments))

    def start_precompute(
        self,
        project: Project,
        progress: ProgressCallback | None = None,
        previews: Previews | None = None,
    ) -> PrecomputeJob:
        """Start a Precompute of the Project, cancelling the one running.

        progress(steps done, total steps) is called on the worker thread after each chunk, and the
        Previews are drawn and delivered there.
        """
        cancel_event = threading.Event()
        with self._lock:
            if self._current_job is not None:
                self._current_job.cancel()
        future = self._enqueue(self._precompute, project, cancel_event, progress, previews)
        job = PrecomputeJob(future, cancel_event)
        with self._lock:
            self._current_job = job
        return job

    def cancel_precompute(self) -> None:
        """Cancel the running Precompute, if any."""
        with self._lock:
            if self._current_job is not None:
                self._current_job.cancel()

    def seek(self, step_number: int) -> "Future[None]":
        """Bring the solver to a step of the current Precompute (``Simulation.seek``)."""
        return self.submit(Simulation.seek, step_number)

    def calibrate(self, force: bool = True) -> "Future[MachineCalibration]":
        """Measure this machine's speeds (about 2 s) and cache them. force=False only measures
        if no calibration is loaded."""
        return self._enqueue(self._calibrate, force)

    def close(self, timeout: float = 30.0) -> None:
        """Cancel, free the solver and its Checkpoints on the worker thread, and stop the thread.
        Waits at most timeout [s]. Calling it again does nothing."""
        with self._lock:
            if self._closed:
                return
            if self._current_job is not None:
                self._current_job.cancel()
            self._closed = True
            shut_down: Future = Future()
            self._jobs.put((shut_down, self._shut_down, ()))
            self._jobs.put(None)
        atexit.unregister(self.close)
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout)

    def __enter__(self) -> "SimulationWorker":
        return self

    def __exit__(self, *exception_info: object) -> None:
        self.close()
