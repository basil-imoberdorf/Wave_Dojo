"""SimulationWorker: all Taichi work on one dedicated thread (SPEC §4).

Taichi is bound to the thread that initialized it (``taichi_solver`` docstring). The worker
thread therefore initializes Taichi itself and then runs every job: Precomputes, seeks, Probe
samples and, from WP1.10, rendering. Callers on other threads (the GUI) submit jobs and get a
``concurrent.futures.Future`` back, so they never block. Jobs run one at a time, in the order
they were submitted.

- ``start_precompute`` returns a ``PrecomputeJob``. ``cancel()`` stops it after the current
  chunk of steps (``simulation.py``). Starting a new Precompute cancels the running one.
- ``submit(function, *args)`` runs ``function(simulation, *args)`` on the worker thread, for
  anything else that needs the solver.
- The machine calibration is loaded from its cache when the worker starts. If there is none, the
  first Precompute measures it (about 7 s) and caches it. ``calibrate()`` measures it again.
- A Precompute that needs more GPU memory than is available fails with
  ``NotEnoughGpuMemoryError`` before it touches anything: the old Checkpoints stay.
- ``close()`` cancels, frees the solver and shuts Taichi down on the worker thread. It is also
  registered to run at interpreter exit.

**The GIL.** Taichi holds the GIL during its calls: about 0.4 s for ``ti.init``, 25–60 ms per
compilation, about 35 ms per Checkpoint saved or loaded at 2048², and the wait in each
synchronize. Other threads stall for that long (WP1.8 notes). Importing Numba and loading the
rasterizer's kernel holds it too (about 0.5 s, or about 4 s when the kernel must be compiled),
so the worker does that when it starts, together with ``ti.init`` (WP1.11).
"""

import atexit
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
from wave_dojo.app.estimates import TAICHI_START_MEMORY, gpu_memory_estimate
from wave_dojo.app.gpu_memory import NotEnoughGpuMemoryError, free_gpu_memory
from wave_dojo.app.simulation import (
    PrecomputeResult,
    ProgressCallback,
    Simulation,
    SolverFactory,
)
from wave_dojo.model import Project
from wave_dojo.raster import grid_layout, prepare_rasterizer

_THREAD_NAME = "wave-dojo-taichi"


class PrecomputeJob:
    """A Precompute running on the worker. Its future gives the ``PrecomputeResult``, also when
    cancelled (then ``completed`` is False)."""

    def __init__(self, future: "Future[PrecomputeResult]", cancel_event: threading.Event) -> None:
        self.future = future
        self._cancel_event = cancel_event

    def cancel(self) -> None:
        """Ask the Precompute to stop. It stops after the current chunk of steps."""
        self._cancel_event.set()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_event.is_set()

    def done(self) -> bool:
        return self.future.done()

    def result(self, timeout: float | None = None) -> PrecomputeResult:
        """Wait for the result (or the job's exception) for at most timeout [s]."""
        return self.future.result(timeout)


class SimulationWorker:
    """The dedicated Taichi thread with its Simulation. See the module docstring.

    Args:
        calibration_path: where the machine calibration is cached. None: don't cache it.
        solver_factory: makes a Solver from a Medium; default ``TaichiSolver``.
        total_memory: system RAM [byte] for the default Checkpoint budget; default: measured.
    """

    def __init__(
        self,
        calibration_path: Path | None = default_calibration_path(),  # noqa: B008
        solver_factory: SolverFactory | None = None,
        total_memory: int | None = None,
    ) -> None:
        self._calibration_path = calibration_path
        self._solver_factory = solver_factory
        self._total_memory = total_memory
        self._backend = ""
        self._simulation: Simulation | None = None
        self._current_job: PrecomputeJob | None = None
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()  # guards _closed and _current_job
        self._closed = False
        self._thread = threading.Thread(target=self._serve, name=_THREAD_NAME, daemon=True)
        self._thread.start()
        self.ready: Future[None] = self._enqueue(self._start)  # Taichi up, calibration loaded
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
        from wave_dojo.solver.taichi_solver import initialize_taichi

        self._backend = initialize_taichi().name
        prepare_rasterizer()
        free_gpu_memory()  # loads NVML here, so that the GUI doesn't wait for it
        calibration = None
        if self._calibration_path is not None:
            calibration = load_calibration(self._calibration_path, self._backend)
        self._simulation = Simulation(calibration, self._solver_factory, self._total_memory)

    def _require_simulation(self) -> Simulation:
        if self._simulation is None:
            raise RuntimeError(
                "the SimulationWorker failed to start Taichi; see the exception of its `ready`"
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
        self, project: Project, cancel_event: threading.Event, progress: ProgressCallback | None
    ) -> PrecomputeResult:
        self._calibrate(force=False)
        needed = gpu_memory_estimate(grid_layout(project.scene))  # [byte]
        available = self.available_gpu_memory()  # [byte]
        if available is not None and needed > available:
            raise NotEnoughGpuMemoryError(needed, available)
        return self._require_simulation().precompute(project, cancel_event, progress)

    def _shut_down(self) -> None:
        from wave_dojo.solver.taichi_solver import shutdown_taichi

        if self._simulation is not None:
            self._simulation.close()
        shutdown_taichi()

    # --------------------------------------------
    # From any thread
    # --------------------------------------------

    @property
    def calibration(self) -> MachineCalibration | None:
        """This machine's speeds, or None while they aren't measured yet (``calibrate``)."""
        return None if self._simulation is None else self._simulation.calibration

    def available_gpu_memory(self) -> int | None:
        """GPU memory [byte] that the next Precompute can have: what no program has taken, and
        what the solver holds now, because a new grid replaces the old one. What Taichi takes at
        its start is already taken by then, or subtracted here. None: unknown.

        It takes a few µs on any thread, but while a Precompute runs it can be wrong by the size
        of a grid, because the solver may be replacing its fields. The Precompute itself checks
        again on the worker thread, where the number is right."""
        free = free_gpu_memory()  # [byte]
        if free is None:
            return None
        if self._simulation is None:
            return max(free - TAICHI_START_MEMORY, 0)
        return free + self._simulation.gpu_memory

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
        self, project: Project, progress: ProgressCallback | None = None
    ) -> PrecomputeJob:
        """Start a Precompute of the Project, cancelling the one running.

        progress(steps done, total steps) is called on the worker thread after each chunk.
        """
        cancel_event = threading.Event()
        with self._lock:
            if self._current_job is not None:
                self._current_job.cancel()
        future = self._enqueue(self._precompute, project, cancel_event, progress)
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

    def estimate(self, project: Project) -> Future:
        """The ``PrecomputeEstimate`` of a Project with this machine's calibration (it waits for
        the jobs before it, so the calibration is the one the next Precompute uses)."""
        return self.submit(Simulation.estimate, project)

    def calibrate(self, force: bool = True) -> "Future[MachineCalibration]":
        """Measure this machine's speeds (about 7 s) and cache them. force=False only measures
        if no calibration is loaded."""
        return self._enqueue(self._calibrate, force)

    def close(self, timeout: float = 30.0) -> None:
        """Cancel, free the solver, shut Taichi down on the worker thread and stop the thread.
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
