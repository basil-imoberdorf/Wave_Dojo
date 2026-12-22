"""Simulation: runs a Precompute and seeks within it, on one long-lived Solver (SPEC §4.1).

``Simulation`` is synchronous and not thread-safe: every call must come from one thread. In the
app, that is the ``SimulationWorker`` thread (``worker.py``). Tests call it directly on the main
thread.

**Precompute.** Rasterize the Scene, load the Medium and Sources into the solver, and step from
rest to the end of the simulated duration. A Checkpoint is saved at every step of the
``CheckpointPlan`` that ``estimate_precompute`` returns. Stepping goes in chunks of about 25 ms,
each followed by ``synchronize``:

- cancelling takes effect after the current chunk. Rasterizing can't be interrupted (under 0.2 s
  at 2048²),
- progress is reported after each chunk,
- chunks consist of whole launches (``STEPS_PER_LAUNCH``), because a launch of fewer steps takes
  about as long as a full one.

A cancelled Precompute keeps what it computed: seeks work up to its last step. One that fails
(no memory left, a grid the solver refuses) leaves nothing behind, not even the solver, which may
have lost its fields. The next Precompute then starts with a new one.

**Seek to step m.** Load the latest Checkpoint at or before m (or the state at rest), then step
to m. If the solver is already between that Checkpoint and m (as in playback), it just steps
on from where it is. Both give the same bits, because a step depends only on the state
(SPEC §3.3, V6).

**One solver for the whole session.** ``load_medium`` reuses the GPU memory when the grid shape is
unchanged.

**GPU memory.** The Checkpoints are in GPU memory, beside the solver (ADR 0007). A Precompute first
frees those of the previous run, and then asks once how much memory it may take
(``gpu_memory.gpu_memory_limit``), because that changes with what other programs do. The plan made
with this number is the one it follows, and the one in its result. An estimate made earlier may
differ. The memory is freed here, on the solver's thread, not when Python deletes an object.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

from wave_dojo.app.calibration import MachineCalibration
from wave_dojo.app.checkpoints import CheckpointStore
from wave_dojo.app.estimates import PrecomputeEstimate, estimate_precompute, solver_gpu_memory
from wave_dojo.app.gpu_memory import gpu_memory_limit
from wave_dojo.model import Project, Scene
from wave_dojo.raster import Overlap, rasterize
from wave_dojo.solver import Medium, Solver
from wave_dojo.solver.cuda_kernels import STEPS_PER_LAUNCH

CHUNK_TARGET_TIME = 0.025  # [s] wall-clock time of one stepping chunk between cancel checks
CHUNK_GROWTH_LIMIT = 2.0  # [-] a chunk grows at most this factor over the previous one

type ProgressCallback = Callable[[int, int], None]  # (steps done, total steps) [-]
type SolverFactory = Callable[[Medium], Solver]
type MemoryLimit = Callable[[int], int]  # what is held now [byte] → what may be held [byte]


@dataclass(frozen=True, kw_only=True)
class SimulationInputs:
    """Everything a Precompute depends on. Equal inputs give the same Checkpoints (SPEC §4.1)."""

    scene: Scene  # without Probes and names, and with every Optical Axis taken apart
    duration: float  # [s]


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
    )


@dataclass(frozen=True, kw_only=True)
class PrecomputeResult:
    """What a Precompute produced. The Checkpoints themselves stay inside the Simulation."""

    estimate: PrecomputeEstimate  # its plan was followed
    completed: bool  # False: cancelled
    last_step: int  # [-] the last step computed; seeks reach up to here
    checkpoint_count: int  # [-] Checkpoints saved
    checkpoint_memory: int  # [byte] GPU memory they take
    overlaps: tuple[Overlap, ...]  # overlapping Optical Elements, from the rasterization
    elapsed_time: float  # [s] wall-clock duration of the Precompute

    @property
    def total_steps(self) -> int:
        """Steps [-] the full Precompute covers."""
        return self.estimate.total_steps


def _default_solver_factory(medium: Medium) -> Solver:
    from wave_dojo.solver.cuda_solver import CudaSolver

    return CudaSolver(medium)


class Simulation:
    """Precompute and seek on one Solver. See the module docstring.

    Args:
        calibration: this machine's speeds, which set the shortest Checkpoint interval and the
            time estimates. None: the interval follows the memory alone. Can be set later.
        solver_factory: makes a Solver from a Medium; default ``CudaSolver``.
        memory_limit: says how much GPU memory [byte] the next solver and its Checkpoints may
            take, given what the present ones hold [byte]. Tests pass a fixed number.
    """

    def __init__(
        self,
        calibration: MachineCalibration | None = None,
        solver_factory: SolverFactory | None = None,
        memory_limit: MemoryLimit = gpu_memory_limit,
    ) -> None:
        self.calibration = calibration
        self._solver_factory = solver_factory or _default_solver_factory
        self._memory_limit = memory_limit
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
        """GPU memory [byte] the solver and the Checkpoints hold now. The next Precompute frees or
        reuses it."""
        solver, store = self._solver, self._store
        held = 0 if store is None else store.nbytes  # [byte]
        if solver is not None:
            held += solver_gpu_memory(
                solver.shape, sum(source.cell_count for source in solver.sources)
            )
        return held

    @property
    def memory_limit(self) -> int:
        """GPU memory [byte] the next Precompute may take, Checkpoints included, as of now."""
        return self._memory_limit(self.gpu_memory)

    def estimate(self, project: Project) -> PrecomputeEstimate:
        """The estimate (and Checkpoint plan) a Precompute of the Project would follow now."""
        return estimate_precompute(project, self.calibration, self.memory_limit)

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
        self._result = None
        self._free_checkpoints()
        estimate = self.estimate(project)  # with the memory there is now (module docstring)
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
        if self._solver is None:
            self._solver = self._solver_factory(medium)
        else:
            self._solver.load_medium(medium)  # resets to rest at step 0
        solver = self._solver
        solver.load_sources(scene.sources, scene.design_wavelength)
        store = CheckpointStore(plan)
        self._store = store
        checkpoint_steps = iter(plan.checkpoint_steps)
        next_checkpoint = next(checkpoint_steps, None)
        chunk_steps = STEPS_PER_LAUNCH  # [-] the speed isn't known yet, so it starts small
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
                launches = int(chunk_steps * min(scale, CHUNK_GROWTH_LIMIT)) // STEPS_PER_LAUNCH
                chunk_steps = max(1, launches) * STEPS_PER_LAUNCH
            if solver.step_number == next_checkpoint:
                store.add(solver.save_state())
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

    def _free_checkpoints(self) -> None:
        """Give the memory of all Checkpoints back. There is nothing to seek in afterwards."""
        store, self._store = self._store, None
        if store is not None:
            store.free()

    def close(self) -> None:
        """Free the solver and the Checkpoints."""
        self._result = None
        self._free_checkpoints()
        if self._solver is not None:
            self._solver.close()
            self._solver = None
