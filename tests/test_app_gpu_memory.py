"""Reading the free GPU memory (WP2.4), and the limit for the solvers and their Checkpoints (SPEC
§4.1, WP3.3). No test here allocates anything on the GPU."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_app_checkpoints import StateStub

from wave_dojo.app import (
    CheckpointStore,
    NotEnoughGpuMemoryError,
    Simulation,
    checkpoint_memory,
    free_gpu_memory,
    gpu_memory,
    gpu_memory_limit,
    plan_checkpoints,
    solver_gpu_memory,
)
from wave_dojo.app import worker as worker_module
from wave_dojo.app.gpu_memory import allocated_memory

NVIDIA_SMI = shutil.which("nvidia-smi") or "C:/Windows/System32/nvidia-smi.exe"
MIB = 2**20  # [byte]


@pytest.mark.skipif(not Path(NVIDIA_SMI).exists(), reason="there is no NVIDIA driver")
def test_the_free_memory_is_what_nvidia_smi_reports():
    output = subprocess.run(
        [NVIDIA_SMI, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    # other programs take and free memory between the two readings
    assert free_gpu_memory() / MIB == pytest.approx(int(output.splitlines()[0]), abs=300)


def test_without_an_nvidia_driver_it_is_unknown(monkeypatch):
    gpu_memory._open_nvml.cache_clear()

    def no_library(name):
        raise OSError(f"{name} not found")

    monkeypatch.setattr(gpu_memory.ctypes, "CDLL", no_library)
    try:
        assert free_gpu_memory() is None
    finally:
        gpu_memory._open_nvml.cache_clear()


GB = 10**9  # [byte]


@pytest.mark.parametrize(
    ("free", "held", "limit"),
    [
        (7.5, 0.0, 6.5),  # all but 1 GB, which stays free
        (23.0, 0.0, 22.0),  # a larger card
        (4.0, 0.0, 3.0),
        (4.0, 2.5, 5.5),  # what the present solver and Checkpoints hold counts as free
        (0.5, 2.0, 1.5),
        (0.7, 0.0, 0.0),
        (None, 0.0, 5.0),  # unknown
    ],
)
def test_the_limit_is_what_is_free_except_1_gb(monkeypatch, free, held, limit):
    monkeypatch.setattr(
        gpu_memory, "free_gpu_memory", lambda: None if free is None else round(free * GB)
    )
    assert gpu_memory_limit(round(held * GB)) == round(limit * GB)


@pytest.mark.parametrize(
    ("size", "taken"),
    [  # [MiB], as NVML showed them (WP3.4)
        (4.65, 6),
        (13.95, 14),
        (2.1, 4),
        (2.0, 2),
        (1.1, 2),
        (1.0, 1),  # from here on they share blocks: two in one
        (0.9, 1),
        (0.4, 0.4),  # five in one
    ],
)
def test_an_array_takes_whole_blocks_or_a_share_of_one(size, taken):
    assert allocated_memory(round(size * MIB)) == pytest.approx(taken * MIB, abs=1)


class SolverStub:
    shape = (2208, 2208)  # [-] cells
    sources = ()


@pytest.mark.parametrize("run_count", [1, 3])
def test_the_worker_counts_what_its_solvers_and_checkpoints_hold(monkeypatch, run_count):
    """A worker that never starts its thread, with an injected reading. Every wavelength has a
    solver of its own, and a state in every Checkpoint."""
    monkeypatch.setattr(gpu_memory, "free_gpu_memory", lambda: 3 * GB)
    worker = object.__new__(worker_module.SimulationWorker)
    worker._memory_limit = gpu_memory_limit
    worker._simulation = None  # not started yet
    assert worker.available_gpu_memory() == 2 * GB
    worker._simulation = Simulation()
    assert worker.available_gpu_memory() == 2 * GB
    worker._simulation._waves = SimpleNamespace(solvers=run_count * (SolverStub(),))
    cells = 2208 * 2208  # [-]
    solver_memory = solver_gpu_memory(SolverStub.shape, 0, run_count)  # [byte]
    # five arrays of 18.6 and one of 9.3 MiB for each, and a block for everything small
    assert solver_memory == (run_count * 110 + 2) * MIB
    assert worker.available_gpu_memory() == 2 * GB + solver_memory
    plan = plan_checkpoints(60, cells, budget=GB, minimum_interval=30, run_count=run_count)
    worker._simulation._store = CheckpointStore(plan)
    for step_number in plan.checkpoint_steps:
        worker._simulation._store.add(StateStub(step_number, nbytes=run_count * 12 * cells))
    held = solver_memory + 2 * run_count * checkpoint_memory(cells)  # [byte]
    assert worker.available_gpu_memory() == 2 * GB + held


def test_the_error_carries_both_numbers():
    error = NotEnoughGpuMemoryError(needed=3 * MIB, available=2 * MIB)
    assert (error.needed, error.available) == (3 * MIB, 2 * MIB)
    assert str(3 * MIB) in str(error) and str(2 * MIB) in str(error)
