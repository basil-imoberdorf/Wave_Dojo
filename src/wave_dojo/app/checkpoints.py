"""Checkpoints: when a Precompute saves the solver state, and the store that keeps them
(SPEC §4.1).

Pure Python: the solver makes the Checkpoints (``Solver.save_state``) and knows where they are. With
the ``CudaSolver`` they stay in GPU memory, and only there (ADR 0007).

A Precompute of N steps saves a Checkpoint every ``interval`` steps, at steps interval,
2·interval, … ≤ N. The state at step 0 is the state at rest (u = 0, I = 0) and is never stored:
a seek before the first Checkpoint starts from rest.

The interval is the larger of two numbers, rounded up to whole launches of the solver
(``STEPS_PER_LAUNCH``), because a launch of fewer steps takes about as long as a full one:

- **memory:** the shortest interval of which at most as many multiples fit into the run as
  Checkpoints fit into the memory left for them (SPEC §4.1). That is floor(N / (fitting + 1)) + 1.
  So K Checkpoints cut the run into K + 1 parts, and room for one puts it in the middle.
- **minimum interval:** set by the caller from the machine's measured speed
  (``estimates.minimum_checkpoint_interval``). Saving a Checkpoint takes as long as about 20 steps
  (2.4 ms at 2048², most of it for getting the memory). Without a minimum, a short run would fill
  the memory with a Checkpoint every few steps and spend most of its time on them.
"""

import math
from dataclasses import dataclass

from wave_dojo.app.gpu_memory import allocated_memory
from wave_dojo.solver import SavedState
from wave_dojo.solver.cuda_kernels import STEPS_PER_LAUNCH

CHECKPOINT_BYTES_PER_CELL = 12  # [byte] u^n, u^(n−1) and I^n as float32 (SPEC §4.2)


def checkpoint_memory(cell_count: int) -> int:
    """GPU memory [byte] that one Checkpoint of cell_count cells [-] takes: one array of 12 bytes
    per cell, in blocks (``gpu_memory``)."""
    return allocated_memory(CHECKPOINT_BYTES_PER_CELL * cell_count)


@dataclass(frozen=True, kw_only=True)
class CheckpointPlan:
    """When a Precompute saves Checkpoints, and how much memory they take."""

    total_steps: int  # [-] N, the length of the Precompute
    interval: int | None  # [-] steps between Checkpoints. None: there is no memory for even one
    cell_count: int  # [-] cells per state, Sponge Layer included

    @property
    def bytes_per_checkpoint(self) -> int:
        """GPU memory [byte] of one Checkpoint."""
        return checkpoint_memory(self.cell_count)

    @property
    def checkpoint_steps(self) -> range:
        """The steps [-] at which Checkpoints are saved (step 0 not included)."""
        if self.interval is None:
            return range(0)
        return range(self.interval, self.total_steps + 1, self.interval)

    @property
    def checkpoint_count(self) -> int:
        """Number of Checkpoints [-] the Precompute saves."""
        return len(self.checkpoint_steps)

    @property
    def memory(self) -> int:
        """GPU memory [byte] of all Checkpoints together (SPEC §4.2)."""
        return self.checkpoint_count * self.bytes_per_checkpoint

    @property
    def longest_recompute(self) -> int:
        """The most steps [-] a seek has to run from the Checkpoint before it (or from rest)."""
        if self.interval is None:
            return self.total_steps
        return min(self.interval - 1, self.total_steps)


def plan_checkpoints(
    total_steps: int, cell_count: int, budget: int, minimum_interval: int = 1
) -> CheckpointPlan:
    """The Checkpoint plan for a Precompute.

    Args:
        total_steps: N [-], steps in the Precompute (≥ 0).
        cell_count: cells per state [-], Sponge Layer included (≥ 1).
        budget: GPU memory [byte] the Checkpoints may use.
        minimum_interval: the shortest interval [-] worth saving at (≥ 1).
    """
    if total_steps < 0 or cell_count < 1 or minimum_interval < 1 or budget < 0:
        raise ValueError(
            f"invalid Checkpoint plan: total_steps {total_steps}, cell_count {cell_count}, "
            f"budget {budget} byte, minimum_interval {minimum_interval}"
        )
    fitting = budget // checkpoint_memory(cell_count)  # [-] Checkpoints in the budget
    if fitting == 0:
        return CheckpointPlan(total_steps=total_steps, interval=None, cell_count=cell_count)
    interval = max(minimum_interval, total_steps // (fitting + 1) + 1)  # [-]
    interval = math.ceil(interval / STEPS_PER_LAUNCH) * STEPS_PER_LAUNCH  # [-] whole launches
    return CheckpointPlan(total_steps=total_steps, interval=interval, cell_count=cell_count)


class CheckpointStore:
    """The Checkpoints of one Precompute, filled in step order. ``free`` gives their memory back:
    Python deleting the store does not."""

    def __init__(self, plan: CheckpointPlan) -> None:
        self.plan = plan
        self._states: list[SavedState] = []

    def add(self, state: SavedState) -> None:
        """Keep a state, and free it one day. It must be the next step of the plan."""
        expected = self.plan.checkpoint_steps
        if len(self._states) >= len(expected) or state.step_number != expected[len(self._states)]:
            raise ValueError(
                f"Checkpoint at step {state.step_number} does not follow the plan "
                f"(interval {self.plan.interval}, {len(self._states)} stored)"
            )
        self._states.append(state)

    def free(self) -> None:
        """Forget all Checkpoints and give their memory back. Call it on the solver's thread."""
        while self._states:
            self._states.pop().free()

    def at_or_before(self, step_number: int) -> SavedState | None:
        """The latest stored Checkpoint at or before a step [-], or None for the state at rest."""
        if step_number < 0:
            raise ValueError(f"step number must be ≥ 0, got {step_number}")
        if self.plan.interval is None:
            return None
        index = min(step_number // self.plan.interval, len(self._states))  # Checkpoints ≤ step
        return self._states[index - 1] if index > 0 else None

    @property
    def count(self) -> int:
        """Number of stored Checkpoints [-]."""
        return len(self._states)

    @property
    def nbytes(self) -> int:
        """GPU memory [byte] the stored Checkpoints take. Callable from any thread."""
        return sum(allocated_memory(state.nbytes) for state in tuple(self._states))
