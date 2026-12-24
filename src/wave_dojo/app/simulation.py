"""Simulation: runs a Precompute and seeks within it, on long-lived solvers (SPEC §4.1).

``Simulation`` is synchronous and not thread-safe: every call must come from one thread. In the
app, that is the ``SimulationWorker`` thread (``worker.py``). Tests call it directly on the main
thread.

**Precompute.** Rasterize the Scene, load a Medium and the Sources for every run, and step from rest
to the end of the simulated duration. A Checkpoint is saved at every step of the ``CheckpointPlan``
that ``estimate_precompute`` returns. Stepping goes in chunks of about 25 ms, each followed by
``synchronize``:

- cancelling takes effect after the current chunk. Rasterizing can't be interrupted (under 0.2 s
  at 2048²), but a Precompute that was cancelled before it began doesn't rasterize at all, so a
  row of quick edits doesn't pile up work,
- progress is reported after each chunk, and a Preview is drawn if one is due,
- chunks consist of whole launches (``STEPS_PER_LAUNCH``), because a launch of fewer steps takes
  about as long as a full one.

**One run per wavelength** (ADR 0008, ``wavelength_runs.py``). The solvers of all runs are a
``SolverGroup``, which acts like one solver, so nothing below distinguishes one run from several. A
chunk advances every run by the same steps and takes 25 ms for all of them together. A Checkpoint
holds the states of all of them at one step, and a Preview or a Frame shows the sum of their waves.

**Previews** (``previews.py``) are drawn between two chunks, from the state the solver is in. One
chunk ends exactly at the moment on screen, which costs at most one launch more. The Checkpoints
stay at the same steps with the same bits, because the bits don't depend on how the steps are
grouped, and rendering only reads. If the views change after the moment has passed (a zoom, say),
the solver goes back to it as in a seek, right after the next Checkpoint was saved, and then takes
up that Checkpoint again. So this needs no memory, and takes at most as long as the longest seek.
If the views change all the time, it happens after every Checkpoint. Each time costs the steps from
the moment's own Checkpoint to the moment, fewer than one interval, so all of them together stay
below the number of steps of the whole run: such a Precompute takes at most about twice as long. The
worst case is a moment just before the first Checkpoint. Late in the run hardly any are left.

A cancelled Precompute keeps what it computed: seeks work up to its last step. One that fails
(no memory left, a grid the solver refuses) leaves nothing behind, not even the solvers, which may
have lost their fields. The next Precompute then starts with new ones.

**Seek to step m.** Load the latest Checkpoint at or before m (or the state at rest), then step
to m. If the solver is already between that Checkpoint and m (as in playback), it just steps
on from where it is. Both give the same bits, because a step depends only on the state
(SPEC §3.3, V6).

**The same solvers for the whole session.** They reuse their GPU memory when the grid shape is
unchanged. Those that a Scene with fewer wavelengths doesn't need give theirs back.

**GPU memory.** The Checkpoints are in GPU memory, beside the solvers (ADR 0007). A Precompute first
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
from wave_dojo.app.previews import Previews
from wave_dojo.app.wavelength_runs import load_runs, rasterize_runs
from wave_dojo.model import DEFAULT_SPECTRUM, Project, Scene
from wave_dojo.raster import Overlap
from wave_dojo.solver import Medium, Solver, SolverGroup, stable_time_step
from wave_dojo.solver.cuda_kernels import STEPS_PER_LAUNCH

CHUNK_TARGET_TIME = 0.025  # [s] wall-clock time of one stepping chunk between cancel checks
CHUNK_GROWTH_LIMIT = 2.0  # [-] a chunk grows at most this factor over the previous one

type ProgressCallback = Callable[[int, int], None]  # (steps done, total steps) [-]
type SolverFactory = Callable[[Medium], Solver]
type MemoryLimit = Callable[[int], int]  # what is held now [byte] → what may be held [byte]


@dataclass(frozen=True, kw_only=True)
class SimulationInputs:
    """Everything a Precompute depends on. Equal inputs give the same Checkpoints (SPEC §4.1)."""

    scene: Scene  # of what emits, refracts or reflects only (``simulation_inputs``)
    duration: float  # [s]


def simulation_inputs(project: Project) -> SimulationInputs:
    """What a Precompute of the Project depends on, to compare with another Project's.

    An Optical Axis counts only through the elements it places, as in the rasterizer, so an empty
    one makes no difference. Neither does a node that is Switched off, except by the cell size: it
    counts for the shortest wavelength (``Scene.shortest_wavelength``).

    A Source with the Spectrum counts as one for each wavelength that is on. So the Spectrum itself
    makes no difference, and neither does any colour."""
    scene = project.scene
    return SimulationInputs(
        scene=replace(
            scene,
            optical_elements=tuple(
                replace(element, name="")
                for element in scene.placed_optical_elements()
                if element.enabled
            ),
            sources=tuple(
                replace(source, name="", colour=None) for source in scene.single_wavelength_sources
            ),
            spectrum=DEFAULT_SPECTRUM,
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
    """Precompute and seek on one solver per wavelength. See the module docstring.

    Args:
        calibration: this machine's speeds, which set the shortest Checkpoint interval and the
            time estimates. None: the interval follows the memory alone. Can be set later.
        solver_factory: makes a Solver from a Medium; default ``CudaSolver``.
        memory_limit: says how much GPU memory [byte] the next solvers and their Checkpoints may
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
        self._waves: SolverGroup | None = None
        self._store: CheckpointStore | None = None
        self._result: PrecomputeResult | None = None

    @property
    def waves(self) -> SolverGroup | None:
        """The waves of all runs, for reading (``sample_line``, ``render``). Don't step them or
        change their state: seeks rely on them being in a state of the current Precompute."""
        return self._waves

    @property
    def result(self) -> PrecomputeResult | None:
        """The current Precompute, or None (none yet, or the last one failed)."""
        return self._result

    @property
    def step_number(self) -> int:
        """The step [-] the waves are at."""
        return 0 if self._waves is None else self._waves.step_number

    @property
    def gpu_memory(self) -> int:
        """GPU memory [byte] the solvers and the Checkpoints hold now. The next Precompute frees or
        reuses it."""
        waves, store = self._waves, self._store
        held = 0 if store is None else store.nbytes  # [byte]
        source_cells: dict[tuple[int, int], list[int]] = {}  # [-] of each solver, by its shape
        for solver in () if waves is None else waves.solvers:
            try:
                source_cells.setdefault(solver.shape, []).append(
                    sum(source.cell_count for source in solver.sources)
                )
            except RuntimeError:
                # Asked from another thread while this solver is replacing its grid by one of
                # another size: it has freed the old one, and is closed for some ms.
                pass
        return held + sum(
            solver_gpu_memory(shape, sum(counts), len(counts))
            for shape, counts in source_cells.items()
        )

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
        previews: Previews | None = None,
    ) -> PrecomputeResult:
        """Run the Project's simulation from rest and save its Checkpoints.

        Args:
            project: what to simulate.
            cancel: set it (from any thread) to stop after the current chunk of steps.
            progress: called with (steps done, total steps) after each chunk, on this thread.
            previews: draws Frames on the way, on this thread. They change nothing in the result.
        """
        try:
            return self._precompute(project, cancel, progress, previews)
        except BaseException:
            self._abandon_solvers()
            raise

    def _precompute(
        self,
        project: Project,
        cancel: threading.Event | None,
        progress: ProgressCallback | None,
        previews: Previews | None,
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

        if cancelled():  # before it began
            return finish(False, ())
        rasterized = rasterize_runs(scene)
        overlaps = rasterized[0].overlaps  # the same in every run
        if cancelled():
            return finish(False, overlaps)
        if self._waves is None:
            self._waves = SolverGroup(self._solver_factory)
        waves = self._waves
        load_runs(waves, scene, rasterized)  # at rest at step 0
        store = CheckpointStore(plan)
        self._store = store
        checkpoint_steps = iter(plan.checkpoint_steps)
        next_checkpoint = next(checkpoint_steps, None)
        chunk_steps = STEPS_PER_LAUNCH  # [-] the speed isn't known yet, so it starts small
        if previews is not None:
            previews.begin(stable_time_step(scene.cell_size), plan.total_steps)
            previews.draw_if_due(waves)  # the moment may be t = 0
        while waves.step_number < plan.total_steps:
            if cancelled():
                return finish(False, overlaps)
            stop = plan.total_steps if next_checkpoint is None else next_checkpoint
            if previews is not None and waves.step_number < previews.step_number:
                stop = min(stop, previews.step_number)
            count = min(chunk_steps, stop - waves.step_number)  # [-]
            chunk_start = time.perf_counter()  # [s]
            waves.step(count)
            waves.synchronize()
            chunk_time = time.perf_counter() - chunk_start  # [s]
            if count == chunk_steps:  # a full chunk: aim the next one at the target time
                scale = CHUNK_TARGET_TIME / max(chunk_time, 1e-6)
                launches = int(chunk_steps * min(scale, CHUNK_GROWTH_LIMIT)) // STEPS_PER_LAUNCH
                chunk_steps = max(1, launches) * STEPS_PER_LAUNCH
            if waves.step_number == next_checkpoint:
                checkpoint = waves.save_state()
                store.add(checkpoint)
                next_checkpoint = next(checkpoint_steps, None)
                redraw = previews is not None and previews.redraw_wanted(waves.step_number)
                if redraw and not cancelled():
                    self._go_to(previews.step_number)
                    previews.draw_the_moment(waves)
                    waves.set_state(checkpoint)
            if previews is not None and not cancelled():
                previews.draw_if_due(waves, margin=CHUNK_TARGET_TIME / 2)
            if progress is not None:
                progress(waves.step_number, plan.total_steps)
        return finish(True, overlaps)

    def seek(self, step_number: int) -> None:
        """Bring the waves to a step [-] of the current Precompute, 0 ≤ step ≤ its last step.

        The state is the same, bit for bit, as running straight from rest to that step."""
        if self._result is None or self._store is None or self._waves is None:
            raise RuntimeError("nothing to seek in: run a Precompute first")
        last_step = self._result.last_step
        if not isinstance(step_number, int) or not 0 <= step_number <= last_step:
            raise ValueError(f"step must be an integer in [0, {last_step}], got {step_number!r}")
        self._go_to(step_number)

    def _go_to(self, step_number: int) -> None:
        """Bring the waves to a step [-] that the Precompute has reached already."""
        waves = self._waves
        checkpoint = self._store.at_or_before(step_number)
        checkpoint_step = 0 if checkpoint is None else checkpoint.step_number  # [-]
        if not checkpoint_step <= waves.step_number <= step_number:
            if checkpoint is None:
                waves.reset()
            else:
                waves.set_state(checkpoint)
        waves.step(step_number - waves.step_number)

    def _abandon_solvers(self) -> None:
        """After a failure: free what can be freed, and let the next Precompute start afresh."""
        try:
            self.close()
        except Exception:  # the failure that led here is the one to report
            self._waves = None

    def _free_checkpoints(self) -> None:
        """Give the memory of all Checkpoints back. There is nothing to seek in afterwards."""
        store, self._store = self._store, None
        if store is not None:
            store.free()

    def close(self) -> None:
        """Free the solvers and the Checkpoints."""
        self._result = None
        self._free_checkpoints()
        if self._waves is not None:
            self._waves.close()
            self._waves = None
