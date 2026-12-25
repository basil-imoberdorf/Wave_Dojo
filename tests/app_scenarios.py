"""Scenarios that need a fresh Python process, run by test_app_worker.py and test_app_simulation.py.

The first shows that the worker starts everything it needs by itself, and the others measure what
a process takes on the GPU. Each prints its result as JSON on the last line of stdout.

Usage:
    python tests/app_scenarios.py worker
    python tests/app_scenarios.py gpu-memory VISIBLE_CELLS WAVELENGTHS
    python tests/app_scenarios.py memory-limit
    python tests/app_scenarios.py take-memory BYTES

Arguments:
    worker        SimulationWorker: Precompute, seek, cancel and close from the main thread
    gpu-memory    the Lens example at VISIBLE_CELLS² (int) in light of so many WAVELENGTHS (int, 1
                  to 3): the GPU memory [byte] that this process takes in all, by NVML and as
                  estimated, and that of its Checkpoints
    memory-limit  the Lens example at 4096² visible cells, alone and beside a process that has taken
                  4 GB: GPU memory by NVML [byte], Checkpoints, times [s], whether the waves agree
    take-memory   take so much GPU memory [byte] (int), say so, and keep it until stdin is closed
"""

import json
import subprocess
import sys
import threading
import time

import numpy as np


def gpu_memory(visible_cells: int, wavelength_count: int) -> None:
    from test_app_simulation import example_project, in_colours

    from wave_dojo.app import Simulation, free_gpu_memory
    from wave_dojo.solver.cuda_solver import prepare_cuda_solver

    free_before = free_gpu_memory()  # [byte] NVML needs no CUDA context
    prepare_cuda_solver()
    simulation = Simulation(calibration=None, memory_limit=lambda held: 2 * 10**9)  # [byte]
    project = in_colours(example_project("plano_convex_lens", visible_cells), wavelength_count)
    result = simulation.precompute(project)
    time.sleep(0.7)  # [s] for the reading to settle
    measured = free_before - free_gpu_memory()  # [byte]
    simulation.close()
    print(
        json.dumps(
            {
                "measured": measured,
                "estimate": result.estimate.total_gpu_memory,
                "checkpoint_memory": result.checkpoint_memory,
                "checkpoint_count": result.checkpoint_count,
            }
        )
    )


def take_memory(byte_count: int) -> None:
    from wave_dojo.solver.cuda_driver import GpuArray, cuda_context, synchronize

    with cuda_context():
        arrays = [GpuArray(byte_count // 16) for _ in range(16)]
        for array in arrays:
            array.clear()  # so that it really is on the GPU
        synchronize()
        print("taken", flush=True)
        sys.stdin.read()
        for array in arrays:
            array.free()


def memory_limit() -> None:
    from dataclasses import replace
    from pathlib import Path

    from wave_dojo.app import Simulation, free_gpu_memory
    from wave_dojo.model.project_json import load_project
    from wave_dojo.solver.cuda_solver import prepare_cuda_solver

    project = load_project(Path(__file__).parents[1] / "examples/plano_convex_lens.json")
    scene = replace(project.scene, cell_size=project.scene.width / 4096)  # [m]
    project = replace(project, scene=scene)
    prepare_cuda_solver()
    simulation = Simulation()  # no calibration: as many Checkpoints as the memory allows
    states = []

    def run() -> dict:
        simulation.close()
        time.sleep(0.5)
        free_before = free_gpu_memory()  # [byte]
        times = [simulation.precompute(project).elapsed_time for _ in range(3)]  # [s]
        result = simulation.result
        time.sleep(0.5)
        free = free_gpu_memory()  # [byte]
        seek_times = []  # [s]
        for checkpoint_step in reversed(result.estimate.checkpoint_plan.checkpoint_steps):
            start = time.perf_counter()
            simulation.seek(checkpoint_step - 1)
            simulation.waves.synchronize()
            seek_times.append(time.perf_counter() - start)
        simulation.seek(result.last_step // 2 + 5)
        states.append(simulation.waves.solvers[0].get_state())
        return {
            "used_memory": free_before - free,
            "free_memory": free,
            "checkpoint_count": result.checkpoint_count,
            "bytes_per_checkpoint": result.estimate.checkpoint_plan.bytes_per_checkpoint,
            "interval": result.estimate.checkpoint_plan.interval,
            "steps": result.last_step,
            "precompute_time": sorted(times)[1],
            "longest_seek": max(seek_times),
        }

    report = {"alone": run()}
    simulation.close()
    other = subprocess.Popen(
        [sys.executable, __file__, "take-memory", str(4 * 10**9)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert other.stdout.readline().strip() == "taken"
        report["beside_another_program"] = run()
    finally:
        other.communicate(timeout=30)  # closes its stdin, so it ends
        simulation.close()
    report["same_waves"] = states[0].is_identical_to(states[1])
    print(json.dumps(report))


def worker() -> None:
    from test_app_simulation import memory_for, project_2048, small_project

    from wave_dojo.app import SimulationWorker
    from wave_dojo.app.calibration import MachineCalibration, current_machine

    calibration = MachineCalibration(
        tile_time=0.36e-6,
        launch_overhead=8e-6,
        minimum_launch_time=900e-6,  # slow, so that Checkpoints are worth it on a tiny grid
        scene_setup_overhead=3e-3,
        scene_setup_rate=80e6,
        further_run_setup_overhead=1e-3,
        further_run_setup_rate=160e6,
        checkpoint_save_overhead=0.2e-3,
        checkpoint_save_rate=28e9,
        checkpoint_load_rate=110e9,
        backend="cuda",
        machine=current_machine(),
    )
    report = {}
    limit = memory_for(checkpoints=5)  # [byte]
    worker = SimulationWorker(calibration_path=None, memory_limit=lambda held: limit)
    worker.ready.result(60)
    # a calibration, so the first Precompute doesn't measure one (that is tested elsewhere)
    worker.submit(lambda simulation: setattr(simulation, "calibration", calibration)).result()
    threads = set()
    project = small_project(duration_steps=600)
    job = worker.start_precompute(
        project, lambda done, total: threads.add(threading.current_thread().name)
    )
    result = job.result(60)
    assert result.completed and result.last_step == 600, result
    assert result.checkpoint_count == 5, result
    assert threads == {"wave-dojo-solver"}, threads
    # The solver is much faster than that calibration says, so it is dropped, but only once
    assert worker.calibration is None
    worker.submit(lambda simulation: setattr(simulation, "calibration", calibration)).result()

    # seek on the worker, compared with a straight run on the worker
    def straight_state(simulation, step_number):
        from wave_dojo.app import indices_on_grid
        from wave_dojo.raster import rasterize
        from wave_dojo.solver import Medium

        scene = project.scene
        rasterized = rasterize(scene, refractive_indices=indices_on_grid(scene))
        medium = Medium.from_rasterized(rasterized, scene.design_wavelength)
        with type(simulation.waves.solvers[0])(medium) as solver:
            solver.load_sources(scene.sources, scene.design_wavelength)
            solver.step(step_number)
            return solver.get_state()

    for step_number in (433, 120, 599):
        worker.seek(step_number).result(30)
        state = worker.submit(lambda simulation: simulation.waves.solvers[0].get_state()).result(30)
        assert state.is_identical_to(worker.submit(straight_state, step_number).result(30))
    probe = worker.submit(
        lambda simulation: simulation.waves.sample_line((1e-6, 1e-6), (4e-6, 4e-6), 16)
    ).result(30)
    assert probe.shape == (16,) and np.all(np.isfinite(probe))

    # a Scene that needs more GPU memory than it may have fails before it touches anything
    from wave_dojo.app import NotEnoughGpuMemoryError

    assert worker.calibration == calibration
    assert worker.available_gpu_memory() == limit
    try:
        worker.start_precompute(project_2048(periods=1)).result(60)
        raise AssertionError("it should be refused")
    except NotEnoughGpuMemoryError as error:
        assert error.needed > error.available == limit
    worker.seek(433).result(30)  # the Checkpoints from before are still there

    # a new Precompute cancels the running one; cancel() stops the second
    long_project = small_project(duration_steps=2_000_000)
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

    # main-thread stalls while the worker steps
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
        gpu_memory(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "memory-limit":
        memory_limit()
    elif sys.argv[1] == "take-memory":
        take_memory(int(sys.argv[2]))
    else:
        raise SystemExit(f"unknown scenario {sys.argv[1]!r}")
