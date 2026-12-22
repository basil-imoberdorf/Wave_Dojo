"""Scenarios that need a fresh Python process, run by test_app_worker.py and test_app_simulation.py.

The test session has already initialized Taichi on its main thread, and Taichi is bound to that
thread. Each scenario here therefore runs in a process of its own and prints its result on the
last line of stdout.

Usage:
    python tests/app_scenarios.py worker
    python tests/app_scenarios.py gpu-memory NVIDIA_SMI

Arguments:
    worker      SimulationWorker: Precompute, seek, cancel and close from the main thread
                (prints "ok" and timings as JSON)
    gpu-memory  GPU memory [byte] a Precompute of the 2048² test Scene adds, measured with
                nvidia-smi (path NVIDIA_SMI, str)
"""

import json
import subprocess
import sys
import threading
import time

import numpy as np


def used_gpu_memory(nvidia_smi: str) -> int:
    """GPU memory in use on device 0 [byte], after a pause for the reading to settle."""
    time.sleep(0.7)
    output = subprocess.run(
        [nvidia_smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return int(output.splitlines()[0]) * 2**20


def gpu_memory(nvidia_smi: str) -> None:
    from test_app_simulation import project_2048

    from wave_dojo.app import Simulation
    from wave_dojo.solver.taichi_solver import initialize_taichi, shutdown_taichi

    initialize_taichi()
    before = used_gpu_memory(nvidia_smi)
    simulation = Simulation(total_memory=16 * 2**30)
    simulation.precompute(project_2048(periods=1))
    after = used_gpu_memory(nvidia_smi)
    simulation.close()
    shutdown_taichi()
    print(after - before)


def worker() -> None:
    from test_app_simulation import project_2048, small_project

    from wave_dojo.app import SimulationWorker
    from wave_dojo.app.calibration import MachineCalibration, current_machine

    calibration = MachineCalibration(
        cell_update_rate=12e9,
        absorbing_cell_update_rate=10e9,
        minimum_step_time=150e-6,
        checkpoint_save_rate=2e9,
        checkpoint_load_rate=3e9,
        scene_setup_rate=8e6,
        backend="cuda",
        machine=current_machine(),
    )
    report = {}
    worker = SimulationWorker(calibration_path=None, total_memory=16 * 2**30)
    worker.ready.result(60)
    # a calibration, so the first Precompute doesn't measure one (that is tested elsewhere)
    worker.submit(lambda simulation: setattr(simulation, "calibration", calibration)).result()
    threads = set()
    project = small_project(duration_steps=600, checkpoints_in_budget=5)
    job = worker.start_precompute(
        project, lambda done, total: threads.add(threading.current_thread().name)
    )
    result = job.result(60)
    assert result.completed and result.last_step == 600, result
    assert threads == {"wave-dojo-taichi"}, threads

    # seek on the worker, compared with a straight run on the worker
    def straight_state(simulation, step_number):
        from wave_dojo.raster import rasterize
        from wave_dojo.solver import Medium
        from wave_dojo.solver.taichi_solver import TaichiSolver

        scene = project.scene
        medium = Medium.from_rasterized(rasterize(scene), scene.design_wavelength)
        with TaichiSolver(medium) as solver:
            solver.load_sources(scene.sources, scene.design_wavelength)
            solver.step(step_number)
            return solver.get_state()

    for step_number in (433, 120, 599):
        worker.seek(step_number).result(30)
        state = worker.submit(lambda simulation: simulation.solver.get_state()).result(30)
        assert state.is_identical_to(worker.submit(straight_state, step_number).result(30))
    probe = worker.submit(
        lambda simulation: simulation.solver.sample_line((1e-6, 1e-6), (4e-6, 4e-6), 16)
    ).result(30)
    assert probe.shape == (16,) and np.all(np.isfinite(probe))

    # a Scene that needs more GPU memory than there is fails before it touches anything
    from wave_dojo.app import NotEnoughGpuMemoryError
    from wave_dojo.app import worker as worker_module

    assert worker.calibration == calibration
    assert worker.available_gpu_memory() > 0
    read_memory = worker_module.free_gpu_memory
    worker_module.free_gpu_memory = lambda: 0
    try:
        worker.start_precompute(project_2048(periods=1)).result(60)
        raise AssertionError("it should be refused")
    except NotEnoughGpuMemoryError as error:
        assert error.needed > error.available == 64 * 2**20  # what the present solver holds
    finally:
        worker_module.free_gpu_memory = read_memory
    worker.seek(433).result(30)  # the Checkpoints from before are still there

    # a new Precompute cancels the running one; cancel() stops the second
    long_project = small_project(duration_steps=2_000_000, checkpoints_in_budget=5)
    first = worker.start_precompute(long_project)
    time.sleep(0.5)
    second = worker.start_precompute(long_project)
    first_result = first.result(5)
    assert not first_result.completed and first_result.last_step > 0
    time.sleep(0.5)
    cancel_start = time.perf_counter()
    second.cancel()
    second_result = second.result(5)
    report["cancel_latency"] = time.perf_counter() - cancel_start
    assert not second_result.completed

    # main-thread stalls while the worker steps (Taichi holds the GIL in its calls)
    third = worker.start_precompute(long_project)
    time.sleep(0.3)
    gaps = []
    last = time.perf_counter()
    end = last + 1.0
    while (now := time.perf_counter()) < end:
        gaps.append(now - last)
        last = now
        time.sleep(0.001)
    third.cancel()
    third.result(5)
    report["longest_main_thread_stall"] = max(gaps)

    # an exception in a job reaches the caller, and the worker carries on
    try:
        worker.seek(10**9).result(5)
        raise AssertionError("seek beyond the run should fail")
    except ValueError:
        pass
    worker.close()
    try:
        worker.seek(1)
        raise AssertionError("a closed worker should refuse jobs")
    except RuntimeError:
        pass
    report["status"] = "ok"
    print(json.dumps(report))


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker()
    elif sys.argv[1] == "gpu-memory":
        gpu_memory(sys.argv[2])
    else:
        raise SystemExit(f"unknown scenario {sys.argv[1]!r}")
