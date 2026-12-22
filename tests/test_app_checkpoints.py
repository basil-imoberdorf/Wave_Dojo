"""Checkpoint plan and store (SPEC §4.1, WP1.8, WP3.3): interval from the memory and the minimum
interval, in whole launches, the steps saved, finding the Checkpoint at or before a step, and
freeing them."""

from dataclasses import dataclass

import pytest

from wave_dojo.app import (
    CHECKPOINT_BYTES_PER_CELL,
    CheckpointStore,
    checkpoint_memory,
    plan_checkpoints,
)
from wave_dojo.solver.cuda_kernels import STEPS_PER_LAUNCH

CELLS = 1000  # [-]
CHECKPOINT_BYTES = checkpoint_memory(CELLS)  # [byte]


def test_the_checkpoints_that_fit_cut_the_run_into_one_part_more():
    """Up to WP3.4 the last one was planned for the very end of the run, where it is of no use."""
    plan = plan_checkpoints(total_steps=1000, cell_count=CELLS, budget=8 * CHECKPOINT_BYTES)
    assert plan.interval == 114  # 1000 / 9 = 111.1, in whole launches
    assert list(plan.checkpoint_steps) == [114 * k for k in range(1, 9)]
    assert plan.memory == 8 * CHECKPOINT_BYTES
    assert plan.longest_recompute == 113


def test_the_interval_is_rounded_up_to_whole_launches():
    assert STEPS_PER_LAUNCH == 6
    for total_steps, minimum_interval, interval in ((1000, 1, 114), (960, 121, 126), (3, 1, 6)):
        plan = plan_checkpoints(
            total_steps, CELLS, budget=8 * CHECKPOINT_BYTES, minimum_interval=minimum_interval
        )
        assert plan.interval == interval
    assert plan.checkpoint_count == 0  # 3 steps end before the first launch does


def test_the_checkpoints_never_exceed_the_budget_and_none_is_left_out():
    """For every length of a run up to 1000 steps, and some longer ones. The interval is the
    shortest one of whole launches that keeps to the budget."""
    for total_steps in (*range(1001), 4470, 4800, 12_345, 1_000_000):
        for fitting in (1, 2, 3, 8, 50):
            budget = fitting * CHECKPOINT_BYTES + CHECKPOINT_BYTES // 2
            plan = plan_checkpoints(total_steps=total_steps, cell_count=CELLS, budget=budget)
            assert plan.checkpoint_count <= fitting
            assert plan.memory <= budget
            assert all(step <= total_steps for step in plan.checkpoint_steps)
            shorter = plan.interval - STEPS_PER_LAUNCH  # [-]
            assert shorter == 0 or total_steps // shorter > fitting


def test_room_for_one_checkpoint_gives_one():
    """Near the middle of the run, unless that is over within a launch."""
    for total_steps in (6, 12, 13, 100, 4470):
        plan = plan_checkpoints(total_steps, CELLS, budget=CHECKPOINT_BYTES)
        assert plan.checkpoint_count == 1
        assert 0 <= plan.interval - total_steps / 2 <= STEPS_PER_LAUNCH
    assert plan_checkpoints(5, CELLS, budget=CHECKPOINT_BYTES).checkpoint_count == 0


def test_a_checkpoint_counts_in_the_blocks_that_the_gpu_hands_out():
    """At 1104² cells 13.95 MiB take 14, which decides here whether the fourth one fits."""
    cells = 1104**2  # [-]
    assert CHECKPOINT_BYTES_PER_CELL * cells < checkpoint_memory(cells) == 14 * 2**20
    for budget, count in ((4 * 14 * 2**20, 4), (4 * 14 * 2**20 - 1, 3)):
        plan = plan_checkpoints(total_steps=2235, cell_count=cells, budget=budget)
        assert plan.checkpoint_count == count and plan.memory <= budget


def test_the_minimum_interval_wins_over_a_large_budget():
    plan = plan_checkpoints(
        total_steps=1000, cell_count=CELLS, budget=10_000 * CHECKPOINT_BYTES, minimum_interval=300
    )
    assert plan.interval == 300
    assert list(plan.checkpoint_steps) == [300, 600, 900]


def test_a_budget_below_one_checkpoint_means_seeking_from_rest():
    plan = plan_checkpoints(total_steps=500, cell_count=CELLS, budget=CHECKPOINT_BYTES - 1)
    assert plan.interval is None
    assert plan.checkpoint_count == 0
    assert plan.longest_recompute == 500


def test_invalid_plans_are_rejected():
    with pytest.raises(ValueError):
        plan_checkpoints(total_steps=-1, cell_count=CELLS, budget=CHECKPOINT_BYTES)
    with pytest.raises(ValueError):
        plan_checkpoints(
            total_steps=10, cell_count=CELLS, budget=CHECKPOINT_BYTES, minimum_interval=0
        )


@dataclass
class StateStub:
    """A ``SavedState`` without a solver."""

    step_number: int  # [-]
    nbytes: int = CHECKPOINT_BYTES_PER_CELL * CELLS
    freed: bool = False

    def free(self) -> None:
        self.freed = True


def test_the_store_finds_the_checkpoint_at_or_before_a_step():
    plan = plan_checkpoints(
        total_steps=96, cell_count=CELLS, budget=4 * CHECKPOINT_BYTES, minimum_interval=24
    )
    store = CheckpointStore(plan)
    for step_number in plan.checkpoint_steps:
        store.add(StateStub(step_number))
    assert plan.interval == 24
    assert store.at_or_before(0) is None
    assert store.at_or_before(23) is None
    assert store.at_or_before(24).step_number == 24
    assert store.at_or_before(71).step_number == 48
    assert store.at_or_before(96).step_number == 96
    assert store.count == 4 and store.nbytes == 4 * CHECKPOINT_BYTES


def test_a_partly_filled_store_returns_its_last_checkpoint():
    """After a cancelled Precompute only the first Checkpoints exist."""
    plan = plan_checkpoints(total_steps=100, cell_count=CELLS, budget=4 * CHECKPOINT_BYTES)
    store = CheckpointStore(plan)
    store.add(StateStub(24))
    assert store.at_or_before(95).step_number == 24


def test_the_store_rejects_checkpoints_out_of_plan_and_frees_all_it_has():
    plan = plan_checkpoints(total_steps=100, cell_count=CELLS, budget=4 * CHECKPOINT_BYTES)
    store = CheckpointStore(plan)
    with pytest.raises(ValueError):
        store.add(StateStub(48))  # 24 comes first
    states = [StateStub(24), StateStub(48)]
    for state in states:
        store.add(state)
    store.free()
    assert all(state.freed for state in states)
    assert store.count == store.nbytes == 0 and store.at_or_before(95) is None
    store.free()
