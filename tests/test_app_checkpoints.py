"""Checkpoint plan and store (SPEC §4.1, WP1.8): interval from the RAM budget and the minimum
interval, the steps saved, and finding the Checkpoint at or before a step."""

import numpy as np
import pytest

from wave_dojo.app import CHECKPOINT_BYTES_PER_CELL, CheckpointStore, plan_checkpoints
from wave_dojo.solver import SolverState

CELLS = 1000  # [-]
CHECKPOINT_BYTES = CHECKPOINT_BYTES_PER_CELL * CELLS  # [byte]


def test_the_interval_is_the_total_divided_by_the_checkpoints_that_fit():
    plan = plan_checkpoints(total_steps=1000, cell_count=CELLS, budget=8 * CHECKPOINT_BYTES)
    assert plan.interval == 125
    assert list(plan.checkpoint_steps) == [125 * k for k in range(1, 9)]
    assert plan.memory == 8 * CHECKPOINT_BYTES
    assert plan.longest_recompute == 124


def test_the_checkpoints_never_exceed_the_budget():
    for total_steps in (1, 7, 999, 1001, 12_345):
        for fitting in (1, 3, 8, 50):
            budget = fitting * CHECKPOINT_BYTES + CHECKPOINT_BYTES // 2
            plan = plan_checkpoints(total_steps=total_steps, cell_count=CELLS, budget=budget)
            assert plan.checkpoint_count <= fitting
            assert plan.memory <= budget
            assert plan.checkpoint_steps[-1] <= total_steps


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


def state_at(step_number: int) -> SolverState:
    state = SolverState.zeros((10, 100))
    return SolverState(
        step_number=step_number,
        field=state.field + step_number,
        previous_field=state.previous_field,
        intensity=state.intensity,
    )


def test_the_store_finds_the_checkpoint_at_or_before_a_step():
    plan = plan_checkpoints(total_steps=100, cell_count=CELLS, budget=4 * CHECKPOINT_BYTES)
    store = CheckpointStore(plan)
    for step_number in plan.checkpoint_steps:
        store.add(state_at(step_number))
    assert plan.interval == 25
    assert store.at_or_before(0) is None
    assert store.at_or_before(24) is None
    assert store.at_or_before(25).step_number == 25
    assert store.at_or_before(74).step_number == 50
    assert store.at_or_before(100).step_number == 100
    assert store.nbytes == 4 * state_at(0).nbytes


def test_a_partly_filled_store_returns_its_last_checkpoint():
    """After a cancelled Precompute only the first Checkpoints exist."""
    plan = plan_checkpoints(total_steps=100, cell_count=CELLS, budget=4 * CHECKPOINT_BYTES)
    store = CheckpointStore(plan)
    store.add(state_at(25))
    assert store.at_or_before(99).step_number == 25


def test_the_store_rejects_checkpoints_out_of_plan_and_protects_its_arrays():
    plan = plan_checkpoints(total_steps=100, cell_count=CELLS, budget=4 * CHECKPOINT_BYTES)
    store = CheckpointStore(plan)
    with pytest.raises(ValueError):
        store.add(state_at(50))  # 25 comes first
    state = state_at(25)
    store.add(state)
    with pytest.raises(ValueError):
        state.field[0, 0] = 1.0  # read-only now
    assert np.all(store.at_or_before(30).field == 25.0)
