"""Simulation: runs a Precompute and seeks within it, on one long-lived Solver (SPEC §4.1).

``Simulation`` is synchronous and not thread-safe. Every call must come from the thread that
initialized Taichi, because Taichi compiles only on that thread. In the app, that is the
``SimulationWorker`` thread (``worker.py``). Tests call it directly on the main thread.

**Precompute.** Rasterize the Scene, load the Medium and Sources into the solver, and step from
rest to the end of the simulated duration. A Checkpoint is saved at every step of the
``CheckpointPlan`` that ``estimate_precompute`` returns, so the estimate and the run agree.
Stepping goes in chunks of about 25 ms, each followed by ``synchronize``:

- cancelling takes effect after the current chunk. Rasterizing and compiling can't be
  interrupted: under 0.2 s at 2048² for the first, and 1 to 3 s for the second after a change
  of grid shape (``taichi_solver``),
- progress is reported after each chunk,
- Taichi holds the GIL while it waits for the GPU, so short chunks keep other Python threads (the
  GUI) running.

A cancelled Precompute keeps what it computed: seeks work up to its last step. One that fails
(no memory left, a grid the solver refuses) leaves nothing behind, not even the solver, which may
have lost its fields. The next Precompute then starts with a new one.

**Seek to step m.** Load the latest Checkpoint at or before m (or the state at rest), then step
to m. If the solver is already between that Checkpoint and m (as in playback), it just steps
on from where it is. Both give the same bits, because a step depends only on the state
(SPEC §3.3, V6).

**One solver for the whole session.** A new solver compiles its kernels (1 to 3 s at 2048²).
``load_medium`` reuses the fields when the grid shape is unchanged (WP1.5 notes). The old
Checkpoints are dropped as soon as a new Precompute starts, so two runs never share the RAM.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from wave_dojo.app.calibration import MachineCalibration
from wave_dojo.app.checkpoints import CheckpointStore
from wave_dojo.app.estimates import (
    PrecomputeEstimate,
    estimate_precompute,
    solver_gpu_memory,
    system_memory,
)
from wave_dojo.model import Project, Scene
from wave_dojo.raster import Overlap, rasterize
from wave_dojo.solver import Medium, Solver

CHUNK_TARGET_TIME = 0.025  # [s] wall-clock time of one stepping chunk between cancel checks
FIRST_CHUNK_STEPS = 4  # [-] the first chunk may include compiling, so it starts small
CHUNK_GROWTH_LIMIT = 2.0  # [-] a chunk grows at most this factor over the previous one

type ProgressCallback = Callable[[int, int], None]  # (steps done, total steps) [-]
type SolverFactory = Callable[[Medium], Solver]


@dataclass(frozen=True, kw_only=True)
class SimulationInputs:
    """Everything a Precompute depends on. Equal inputs give the same Checkpoints (SPEC §4.1)."""

    scene: Scene  # without Probes and names, and with every Optical Axis taken apart
    duration: float  # [s]
    checkpoint_budget: int | None  # [byte] None: the machine's default


def simulation_inputs(project: Project) -> SimulationInputs:
    """What a Precompute of the Project depends on, to compare with another Project's.

    An Optical Axis counts only through the elements it places, as in the rasterizer, so an empty
    one makes no difference."""
    scene = project.scene
    return SimulationInputs(
        scene=replace(
            scene,
            optical_elements=tuple(
                replace(element, name="") for element in scene.placed_optical_elements()
            ),
            sources=tuple(replace(source, name="") for source in scene.sources),
            probes=(),
        ),
        duration=project.simulation.duration,
        checkpoint_budget=project.simulation.checkpoint_budget,
    )


@dataclass(frozen=True, kw_only=True)
class PrecomputeResult:
    """What a Precompute produced. The Checkpoints themselves stay inside the Simulation."""

    estimate: PrecomputeEstimate  # its plan was followed
    completed: bool  # False: cancelled
    last_step: int  # [-] the last step computed; seeks reach up to here
    checkpoint_count: int  # [-] Checkpoints saved
    checkpoint_memory: int  # [byte] host RAM they take
    overlaps: tuple[Overlap, ...]  # overlapping Optical Elements, from the rasterization
    elapsed_time: float  # [s] wall-clock duration of the Precompute

    @property
    def total_steps(self) -> int:
        """Steps [-] the full Precompute covers."""
        return self.estimate.total_steps


def _default_solver_factory(medium: Medium) -> Solver:
    from wave_dojo.solver.taichi_solver import TaichiSolver

    return TaichiSolver(medium)


class Simulation:
    """Precompute and seek on one Solver. See the module docstring.

    Args:
        calibration: this machine's speeds, which set the shortest Checkpoint interval and the
            time estimates. None: the interval follows the budget alone. Can be set later.
        solver_factory: makes a Solver from a Medium; default ``TaichiSolver``.
        total_memory: system RAM [byte] for the default Checkpoint budget; default: measured.
    """

    def __init__(
        self,
        calibration: MachineCalibration | None = None,
        solver_factory: SolverFactory | None = None,
        total_memory: int | None = None,
    ) -> None:
        self.calibration = calibration
        self._solver_factory = solver_factory or _default_solver_factory
        self._total_memory = system_memory() if total_memory is None else total_memory
        self._solver: Solver | None = None
        self._store: CheckpointStore | None = None
        self._result: PrecomputeResult | None = None

    @property
    def solver(self) -> Solver | None:
        """The solver, for reading (``sample_line``, rendering). Don't step it or change its
        state: seeks rely on the solver holding a state of the current run."""
        return self._solver

    @property
    def result(self) -> PrecomputeResult | None:
        """The current Precompute, or None (none yet, or the last one failed)."""
        return self._result

    @property
    def step_number(self) -> int:
        """The step [-] the solver is at."""
        return 0 if self._solver is None else self._solver.step_number

    @property
    def gpu_memory(self) -> int:
        """GPU memory [byte] the solver holds now. A Precompute on another grid frees it first."""
        solver = self._solver
        if solver is None:
            return 0
        cells_x, cells_y = solver.shape
        return solver_gpu_memory(cells_x * cells_y)

    def estimate(self, project: Project) -> PrecomputeEstimate:
        """The estimate (and Checkpoint plan) a Precompute of the Project would follow."""
        return estimate_precompute(project, self.calibration, self._total_memory)

    def precompute(
        self,
        project: Project,
        cancel: threading.Event | None = None,
        progress: ProgressCallback | None = None,
    ) -> PrecomputeResult:
        """Run the Project's simulation from rest and save its Checkpoints.

        Args:
            project: what to simulate.
            cancel: set it (from any thread) to stop after the current chunk of steps.
            progress: called with (steps done, total steps) after each chunk, on this thread.
        """
        try:
            return self._precompute(project, cancel, progress)
        except BaseException:
            self._abandon_solver()
            raise

    def _precompute(
        self,
        project: Project,
        cancel: threading.Event | None,
        progress: ProgressCallback | None,
    ) -> PrecomputeResult:
        start_time = time.perf_counter()  # [s]
        self._store = None  # free the previous run's Checkpoints first
        self._result = None
        estimate = self.estimate(project)
        plan = estimate.checkpoint_plan
        scene = project.scene

        def cancelled() -> bool:
            return cancel is not None and cancel.is_set()

        def finish(completed: bool, overlaps: tuple[Overlap, ...]) -> PrecomputeResult:
            self._result = PrecomputeResult(
                estimate=estimate,
                completed=completed,
                last_step=self.step_number if self._store is not None else 0,
                checkpoint_count=0 if self._store is None else self._store.count,
                checkpoint_memory=0 if self._store is None else self._store.nbytes,
                overlaps=overlaps,
                elapsed_time=time.perf_counter() - start_time,
            )
            return self._result

        rasterized = rasterize(scene)
        if cancelled():
            return finish(False, rasterized.overlaps)
        medium = Medium.from_rasterized(rasterized, scene.design_wavelength, scene.sources)
        new_fields = self._solver is None or self._solver.shape != medium.shape
        if self._solver is None:
            self._solver = self._solver_factory(medium)
        else:
            self._solver.load_medium(medium)  # resets to rest at step 0
        solver = self._solver
        if new_fields:
            # Taichi compiles the copy kernels of get_state and set_state on first use, per
            # field (about 0.3 s at 2048²). Do it now, so the first seek is as quick as the rest.
            # The same for the render kernel, or the first Frames would stall the GUI.
            solver.set_state(solver.get_state())
            solver.prepare_rendering()
        solver.load_sources(scene.sources, scene.design_wavelength)
        store = CheckpointStore(plan)
        self._store = store
        checkpoint_steps = iter(plan.checkpoint_steps)
        next_checkpoint = next(checkpoint_steps, None)
        chunk_steps = FIRST_CHUNK_STEPS  # [-]
        while solver.step_number < plan.total_steps:
            if cancelled():
                return finish(False, rasterized.overlaps)
            stop = plan.total_steps if next_checkpoint is None else next_checkpoint
            count = min(chunk_steps, stop - solver.step_number)  # [-]
            chunk_start = time.perf_counter()  # [s]
            solver.step(count)
            solver.synchronize()
            chunk_time = time.perf_counter() - chunk_start  # [s]
            if count == chunk_steps:  # a full chunk: aim the next one at the target time
                scale = CHUNK_TARGET_TIME / max(chunk_time, 1e-6)
                chunk_steps = max(1, int(chunk_steps * min(scale, CHUNK_GROWTH_LIMIT)))
            if solver.step_number == next_checkpoint:
                store.add(solver.get_state())
                next_checkpoint = next(checkpoint_steps, None)
            if progress is not None:
                progress(solver.step_number, plan.total_steps)
        return finish(True, rasterized.overlaps)

    def seek(self, step_number: int) -> None:
        """Bring the solver to a step [-] of the current Precompute, 0 ≤ step ≤ its last step.

        The state is the same, bit for bit, as running straight from rest to that step."""
        if self._result is None or self._store is None or self._solver is None:
            raise RuntimeError("nothing to seek in: run a Precompute first")
        last_step = self._result.last_step
        if not isinstance(step_number, int) or not 0 <= step_number <= last_step:
            raise ValueError(f"step must be an integer in [0, {last_step}], got {step_number!r}")
        solver = self._solver
        checkpoint = self._store.at_or_before(step_number)
        checkpoint_step = 0 if checkpoint is None else checkpoint.step_number  # [-]
        if not checkpoint_step <= solver.step_number <= step_number:
            if checkpoint is None:
                solver.reset()
            else:
                solver.set_state(checkpoint)
        solver.step(step_number - solver.step_number)

    def _abandon_solver(self) -> None:
        """After a failure: free what can be freed, and let the next Precompute start afresh."""
        try:
            self.close()
        except Exception:  # the failure that led here is the one to report
            self._solver = None

    def close(self) -> None:
        """Free the solver and the Checkpoints."""
        self._store = None
        self._result = None
        if self._solver is not None:
            self._solver.close()
            self._solver = None
