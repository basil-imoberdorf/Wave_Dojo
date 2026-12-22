"""Reading the free GPU memory (SPEC §4.1, WP2.4), and what a solver adds to it. Only reads: no
test here allocates anything on the GPU."""

import shutil
import subprocess
from pathlib import Path

import pytest

from wave_dojo.app import (
    NotEnoughGpuMemoryError,
    Simulation,
    free_gpu_memory,
    gpu_memory,
    solver_gpu_memory,
)
from wave_dojo.app import worker as worker_module
from wave_dojo.app.estimates import TAICHI_START_MEMORY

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


class SolverStub:
    shape = (2208, 2208)  # [-] cells


def test_what_the_solver_holds_counts_as_available(monkeypatch):
    """A worker that never starts its thread, with an injected reading."""
    monkeypatch.setattr(worker_module, "free_gpu_memory", lambda: 5000 * MIB)
    worker = object.__new__(worker_module.SimulationWorker)
    worker._simulation = None  # Taichi hasn't started, so its own share is still to come
    assert worker.available_gpu_memory() == 5000 * MIB - TAICHI_START_MEMORY
    worker._simulation = Simulation(total_memory=16 * 2**30)
    assert worker.available_gpu_memory() == 5000 * MIB
    worker._simulation._solver = SolverStub()
    assert worker.available_gpu_memory() == 5128 * MIB  # 128 MiB at 2208² (SPEC §4.2)
    assert solver_gpu_memory(2208 * 2208) == 128 * MIB
    monkeypatch.setattr(worker_module, "free_gpu_memory", lambda: None)
    assert worker.available_gpu_memory() is None


def test_the_error_carries_both_numbers():
    error = NotEnoughGpuMemoryError(needed=3 * MIB, available=2 * MIB)
    assert (error.needed, error.available) == (3 * MIB, 2 * MIB)
    assert str(3 * MIB) in str(error) and str(2 * MIB) in str(error)
