"""Precompute and seek with the Simulation on the GPU (SPEC §4.1, WP1.8, WP3.3).

The Simulation runs on the test's main thread, on every solver (``solver_class``). Only the tests
at 2048² run on the application's own one, because the estimates are made for that. The worker
thread is tested in test_app_worker.py, in a fresh process.

Acceptance criteria tested here:
- seeking to step m gives the same state, bit for bit, as running straight to m,
- cancelling stops within 0.2 s (2048², marker ``performance``),
- the Checkpoints fit the memory there is, and the plan followed is the one reported,
- the estimated time of a Precompute is within 10% of the measured one for every example at 1024²
  and 2048², and the estimated GPU memory within 5% (``performance``, WP3.4),
- the estimated longest seek is within 20% at 2048² (``performance``),
- seeking takes under 0.1 s at 2048² (``performance``),
- the Lens at 4096² keeps to the memory limit, also beside a program that has taken 4 GB
  (``performance``).
"""

import json
import math
import random
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_examples import EXAMPLE_NAMES, EXAMPLES_FOLDER

from wave_dojo.app import (
    Simulation,
    checkpoint_memory,
    estimate_precompute,
    gpu_memory_estimate,
    indices_on_grid,
    measure_machine,
)
from wave_dojo.model import (
    AbsorbingMaterial,
    BasicShape,
    Circle,
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    GaussianBeam,
    Lens,
    LibraryMaterial,
    PointSource,
    Pose,
    Project,
    Pulse,
    Rectangle,
    ReflectiveMaterial,
    Scene,
    SimulationSettings,
    Source,
)
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import grid_layout, rasterize
from wave_dojo.solver import Medium, Solver, index_on_grid, stable_time_step

WAVELENGTH = 1e-6  # [m]
PERIOD = WAVELENGTH / 299_792_458.0  # [s]
LONGEST_SEEK = 0.1  # [s] at 2048², acceptance of WP3.3


# ============================================
# SMALL SCENE: SEEK, CANCEL, PROGRESS
# ============================================


def small_project(duration_steps: int = 600) -> Project:
    """A 60 × 50 cell Scene with glass, a mirror, absorbing and reflective Edges, and two Sources
    (one Pulse that ends early)."""
    cell_size = WAVELENGTH / 10  # [m]
    scene = Scene(
        width=60 * cell_size,
        height=50 * cell_size,
        cell_size=cell_size,
        design_wavelength=WAVELENGTH,
        edges=Edges(
            left=EdgeKind.ABSORBING,
            right=EdgeKind.REFLECTIVE,
            bottom=EdgeKind.ABSORBING,
            top=EdgeKind.ABSORBING,
        ),
        optical_elements=[
            BasicShape(
                pose=Pose(x=30 * cell_size, y=25 * cell_size),
                geometry=Circle(radius=8 * cell_size),
                material=CustomIndexMaterial(refractive_index=1.5),
            ),
            BasicShape(
                pose=Pose(x=50 * cell_size, y=12 * cell_size, angle=0.4),
                geometry=Rectangle(width=2 * cell_size, height=12 * cell_size),
                material=ReflectiveMaterial(),
            ),
        ],
        sources=[
            Source(
                pose=Pose(x=10.3 * cell_size, y=25 * cell_size),
                amplitude=1.0,
                shape=PointSource(),
                time_signal=ContinuousWave.with_default_ramp(WAVELENGTH),
            ),
            Source(
                pose=Pose(x=15 * cell_size, y=35 * cell_size, angle=-0.3),
                amplitude=0.6,
                shape=GaussianBeam(waist=4 * cell_size, focus_distance=20 * cell_size),
                time_signal=Pulse(envelope_width=0.5 * PERIOD),
                start_time=1.3e-15,
            ),
        ],
    )
    time_step = stable_time_step(cell_size)  # [s]
    return Project(scene=scene, simulation=SimulationSettings(duration=duration_steps * time_step))


def memory_for(checkpoints: int) -> int:
    """GPU memory [byte] for the solver of ``small_project`` and so many Checkpoints."""
    scene = small_project().scene
    return gpu_memory_estimate(scene) + checkpoints * one_checkpoint()


def one_checkpoint() -> int:
    """GPU memory [byte] of a Checkpoint of ``small_project``."""
    return checkpoint_memory(grid_layout(small_project().scene).cell_count)


def room_for_five(held: int) -> int:
    """A memory limit [byte] that doesn't depend on what else is on the GPU."""
    return memory_for(checkpoints=5)


def straight_run_states(solver_class: type[Solver], project: Project, steps: list[int]):
    """States at the given steps from a fresh solver run straight from rest."""
    scene = project.scene
    states = {}
    rasterized = rasterize(scene, refractive_indices=indices_on_grid(scene))
    medium = Medium.from_rasterized(rasterized, WAVELENGTH, scene.sources)
    with solver_class(medium) as solver:
        solver.load_sources(scene.sources, WAVELENGTH)
        for step_number in sorted(set(steps)):
            solver.step(step_number - solver.step_number)
            states[step_number] = solver.get_state()
    return states


@pytest.fixture(scope="module")
def small_simulation(solver_class):
    # no calibration: the interval follows from the memory
    simulation = Simulation(solver_factory=solver_class, memory_limit=room_for_five)
    yield simulation
    simulation.close()


def test_seeking_gives_the_same_bits_as_running_straight(solver_class, small_simulation):
    project = small_project()
    result = small_simulation.precompute(project)
    plan = result.estimate.checkpoint_plan
    assert result.completed
    assert result.last_step == result.total_steps == 600
    assert plan.interval == 102 and result.checkpoint_count == 5
    # forward and backward, on, before and after Checkpoints, from rest, to the end
    targets = [600, 0, 305, 306, 307, 1, 101, 102, 599, 250, 251, 408, 408, 510, 17]
    reference = straight_run_states(solver_class, project, targets)
    assert np.abs(reference[600].field).max() > 0.1
    for step_number in targets:
        small_simulation.seek(step_number)
        state = small_simulation.solver.get_state()
        assert state.is_identical_to(reference[step_number]), f"seek to {step_number}"


def test_a_precompute_corrects_the_glass_for_the_grid_and_nothing_else(small_simulation):
    """The solver gets n′ = 1.497 instead of 1.5 (WP4.3). Without glass the grid is the same, bit
    for bit, as with the true n, so the waves are, too."""
    scene = small_project().scene
    glass, mirror = scene.optical_elements
    assert indices_on_grid(scene) == (index_on_grid(1.5, WAVELENGTH, scene.cell_size), 1.0)
    small_simulation.precompute(small_project(12))
    lowest = small_simulation.solver.medium.coefficient[
        ~small_simulation.solver.medium.reflective_mask
    ]
    assert lowest.min() == np.float32(1 / indices_on_grid(scene)[0] ** 2) > np.float32(1 / 1.5**2)

    air = replace(glass, material=CustomIndexMaterial(refractive_index=1.0))
    absorber = replace(glass, material=AbsorbingMaterial(damping=1e14))
    for elements in ([mirror], [air, mirror], [absorber, mirror]):
        without = replace(scene, optical_elements=elements)
        small_simulation.precompute(replace(small_project(12), scene=without))
        medium, true = small_simulation.solver.medium, rasterize(without)
        assert np.array_equal(medium.coefficient, true.coefficient)
        assert np.array_equal(medium.damping, true.damping)


def test_sources_with_wavelengths_of_their_own_are_precomputed_and_sought(
    solver_class, small_simulation
):
    """Continuous Waves of 1 and 1.3 µm beat, so the Intensity is averaged over a longer time."""
    project = small_project()
    first, second = project.scene.sources
    beating = replace(
        second, time_signal=ContinuousWave.with_default_ramp(1.3e-6), wavelength=1.3e-6
    )
    different = replace(project, scene=replace(project.scene, sources=(first, beating)))
    assert small_simulation.precompute(different).completed
    # T_b = 1 / (1 − 1 / 1.3) = 4.33 Periods, and 4 of them are above the limit of 10 Periods
    medium = small_simulation.solver.medium
    assert medium.intensity_time_constant == pytest.approx(10 * PERIOD, rel=1e-12, abs=0)
    reference = straight_run_states(solver_class, different, [600, 250])
    for step_number in (600, 250):
        small_simulation.seek(step_number)
        assert small_simulation.solver.get_state().is_identical_to(reference[step_number])


def test_the_precompute_follows_the_plan_made_with_the_memory_there_is(solver_class):
    """The memory is asked for once per Precompute, after the old Checkpoints are freed. Another
    program takes some between the two runs."""
    project = small_project(duration_steps=612)
    solver_memory = memory_for(checkpoints=0)  # [byte]
    rooms, asked = [5, 3, 0], []

    def limit(held: int) -> int:
        asked.append(held)
        return memory_for(rooms[len(asked) - 1])

    simulation = Simulation(solver_factory=solver_class, memory_limit=limit)
    try:
        for run, (room, interval) in enumerate(((5, 108), (3, 156), (0, None))):
            progress = []
            result = simulation.precompute(
                project, progress=lambda done, total, progress=progress: progress.append(done)
            )
            assert asked == [0, solver_memory, solver_memory][: run + 1]
            plan = result.estimate.checkpoint_plan
            assert plan == estimate_precompute(project, None, memory_for(room)).checkpoint_plan
            assert plan.interval == interval
            assert result.checkpoint_count == plan.checkpoint_count == room
            assert result.checkpoint_memory == plan.memory <= room * one_checkpoint()
            assert simulation.gpu_memory == solver_memory + result.checkpoint_memory
            assert progress == sorted(progress) and progress[-1] == 612
            assert result.overlaps == ()
        simulation.seek(400)  # without any Checkpoint, from rest
        reference = straight_run_states(solver_class, project, [400])
        assert simulation.solver.get_state().is_identical_to(reference[400])
    finally:
        simulation.close()


def test_the_gpu_memory_can_be_asked_for_while_the_grid_is_replaced(solver_class):
    """By another thread, as a drag of an Edge of the Scene does (WP3.17). A solver frees its grid
    before it takes one of another size, and is closed in between."""
    simulation = Simulation(solver_factory=solver_class, memory_limit=room_for_five)
    try:
        result = simulation.precompute(small_project())
        simulation.solver.close()
        assert simulation.gpu_memory >= result.checkpoint_memory > 0
        assert simulation.memory_limit > 0
    finally:
        simulation.close()


def test_a_cancelled_precompute_keeps_what_it_computed(solver_class, small_simulation):
    project = small_project()
    cancel = threading.Event()

    def progress(done: int, total: int) -> None:
        if done >= 250:
            cancel.set()

    result = small_simulation.precompute(project, cancel, progress)
    assert not result.completed
    assert 250 <= result.last_step < 600
    assert result.checkpoint_count == result.last_step // 102
    reference = straight_run_states(solver_class, project, [result.last_step, 130])
    small_simulation.seek(130)
    assert small_simulation.solver.get_state().is_identical_to(reference[130])
    small_simulation.seek(result.last_step)
    assert small_simulation.solver.get_state().is_identical_to(reference[result.last_step])
    with pytest.raises(ValueError):
        small_simulation.seek(result.last_step + 1)


def test_a_new_precompute_reuses_the_solver(small_simulation):
    small_simulation.precompute(small_project(duration_steps=50))
    solver = small_simulation.solver
    small_simulation.precompute(small_project(duration_steps=60))
    assert small_simulation.solver is solver
    assert small_simulation.result.last_step == 60


def check_a_failed_precompute(solver_class: type[Solver], monkeypatch, method: str) -> None:
    """A Precompute on a new grid during which a method of the solver fails, then the next one."""
    simulation = Simulation(solver_factory=solver_class, memory_limit=room_for_five)
    try:
        simulation.precompute(small_project(duration_steps=50))
        project = small_project()
        larger = replace(project.scene, width=70 * project.scene.cell_size)  # another grid
        project = replace(project, scene=larger)
        with monkeypatch.context() as patch:

            def fail(solver, *arguments):
                if method == "load_medium":  # the old fields are freed before the new ones fail
                    solver.close()
                raise RuntimeError("no GPU memory left")

            patch.setattr(solver_class, method, fail)
            with pytest.raises(RuntimeError, match="no GPU memory left"):
                simulation.precompute(project)
        assert simulation.result is None and simulation.gpu_memory == 0
        with pytest.raises(RuntimeError, match="run a Precompute first"):
            simulation.seek(0)
        assert simulation.precompute(project).completed
        simulation.seek(130)
        reference = straight_run_states(solver_class, project, [130])
        assert simulation.solver.get_state().is_identical_to(reference[130])
    finally:
        simulation.close()


@pytest.mark.parametrize("method", ["load_medium", "load_sources", "save_state"])
def test_after_a_failed_precompute_the_next_one_works(solver_class, monkeypatch, method):
    """The solver may have lost its arrays, so the Simulation starts again with a new one."""
    check_a_failed_precompute(solver_class, monkeypatch, method)


def test_seeking_needs_a_precompute(solver_class):
    with pytest.raises(RuntimeError):
        Simulation(solver_factory=solver_class, memory_limit=room_for_five).seek(0)


# ============================================
# 2048²: CANCEL, ESTIMATES, SEEK (ACCEPTANCE)
# ============================================


def scene_2048(cell_size: float = 25e-9) -> Scene:
    """A 2048² visible Scene (2208² padded with the Sponge Layers), at 20 cells per vacuum
    wavelength, different from the calibration Scene: two Lenses on a line, a mirror, a block,
    a Continuous Wave Gaussian Beam and a Pulse Point Source."""
    wavelength = 20 * cell_size  # [m]
    size = 2048 * cell_size  # [m]
    return Scene(
        width=size,
        height=size,
        cell_size=cell_size,
        design_wavelength=wavelength,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=[
            Lens(
                pose=Pose(x=0.25 * size, y=0.5 * size),
                radius_1=0.6 * size,
                radius_2=math.inf,
                centre_thickness=0.06 * size,
                clear_aperture=0.5 * size,
                material=LibraryMaterial(name="N-BK7"),
            ),
            Lens(
                pose=Pose(x=0.55 * size, y=0.5 * size),
                radius_1=-0.4 * size,
                radius_2=0.4 * size,
                centre_thickness=0.03 * size,
                clear_aperture=0.3 * size,
                material=LibraryMaterial(name="Fused silica"),
            ),
            CurvedMirror(
                pose=Pose(x=0.92 * size, y=0.5 * size, angle=0.2),
                radius=-0.7 * size,
                clear_aperture=0.4 * size,
                thickness=0.01 * size,
            ),
            BasicShape(
                pose=Pose(x=0.7 * size, y=0.15 * size),
                geometry=Rectangle(width=0.2 * size, height=0.1 * size),
                material=CustomIndexMaterial(refractive_index=1.4),
            ),
        ],
        sources=[
            Source(
                pose=Pose(x=0.03 * size, y=0.5 * size),
                amplitude=1.0,
                shape=GaussianBeam(waist=0.12 * size),
                time_signal=ContinuousWave.with_default_ramp(wavelength),
            ),
            Source(
                pose=Pose(x=0.4 * size, y=0.85 * size),
                amplitude=0.5,
                shape=PointSource(),
                time_signal=Pulse.with_default_width(wavelength),
            ),
        ],
    )


def project_2048(periods: float) -> Project:
    scene = scene_2048()
    period = scene.design_wavelength / 299_792_458.0  # [s]
    return Project(
        scene=scene,
        simulation=SimulationSettings(duration=periods * period),
    )


@pytest.fixture(scope="module")
def simulation_2048(cuda_gpu):
    """A calibrated Simulation (a few seconds to measure) with one 2048² Precompute done."""
    simulation = Simulation(calibration=measure_machine("test"))
    simulation.precompute(project_2048(periods=5))
    yield simulation
    simulation.close()


@pytest.mark.performance
def test_cancelling_stops_within_0_2_s(simulation_2048):
    """Cancel from another thread at a random moment while stepping (also during Checkpoint
    saves), and time until the Precompute returns."""
    latencies = []
    for seed in range(5):
        stepping = threading.Event()
        cancel = threading.Event()
        cancel_time = []

        def canceller(seed=seed, stepping=stepping, cancel=cancel, cancel_time=cancel_time):
            stepping.wait()
            time.sleep(random.Random(seed).uniform(0.1, 0.6))
            cancel_time.append(time.perf_counter())
            cancel.set()

        thread = threading.Thread(target=canceller)
        thread.start()
        result = simulation_2048.precompute(
            project_2048(periods=2000),
            cancel,
            lambda done, total, stepping=stepping: stepping.set(),
        )
        stop_time = time.perf_counter()
        thread.join()
        assert not result.completed
        latencies.append(stop_time - cancel_time[0])
    print(f"cancel latencies [ms]: {', '.join(f'{latency * 1e3:.0f}' for latency in latencies)}")
    assert max(latencies) < 0.2


@pytest.mark.performance
def test_the_precompute_time_and_checkpoint_memory_estimates_hold_at_2048(simulation_2048):
    project = project_2048(periods=200)
    estimate = simulation_2048.estimate(project)
    measured = []
    for _ in range(2):
        result = simulation_2048.precompute(project)
        measured.append(result.elapsed_time)
    print(
        f"2048² visible ({estimate.layout.padded_shape} padded), {estimate.total_steps} steps, "
        f"interval {estimate.checkpoint_plan.interval}, {result.checkpoint_count} Checkpoints: "
        f"Precompute estimated {estimate.precompute_time:.2f} s, measured "
        f"{', '.join(f'{time_:.2f}' for time_ in measured)} s"
    )
    assert result.completed
    assert result.checkpoint_memory == estimate.checkpoint_memory
    assert estimate.precompute_time == pytest.approx(statistics.median(measured), rel=0.1)


@pytest.mark.performance
def test_seeking_takes_under_0_1_s_at_2048(simulation_2048):
    """Worst cases: each seek lands one step before a Checkpoint, coming from a later step, so
    it loads the Checkpoint before and recomputes interval − 1 steps."""
    project = project_2048(periods=200)
    result = simulation_2048.precompute(project)
    plan = result.estimate.checkpoint_plan
    seek_times = []
    for checkpoint_step in reversed(plan.checkpoint_steps[1:]):
        start = time.perf_counter()
        simulation_2048.seek(checkpoint_step - 1)
        simulation_2048.solver.synchronize()
        seek_times.append(time.perf_counter() - start)
    print(
        f"interval {plan.interval}: longest seek estimated {result.estimate.longest_seek_time:.3f}"
        f" s, measured median {statistics.median(seek_times):.3f} s, max {max(seek_times):.3f} s"
    )
    assert max(seek_times) < LONGEST_SEEK
    assert result.estimate.longest_seek_time == pytest.approx(
        statistics.median(seek_times), rel=0.2
    )


SHOWCASES = ("cooke_triplet", "telescope")


def example_project(name: str, visible_cells: int | None) -> Project:
    """An example Project with its cell size changed to give visible_cells across its width. None:
    as it is in the file."""
    project = load_project(EXAMPLES_FOLDER / f"{name}.json")
    if visible_cells is None:
        return project
    scene = replace(project.scene, cell_size=project.scene.width / visible_cells)
    return replace(project, scene=scene)


@pytest.mark.performance
@pytest.mark.parametrize(
    ("name", "visible_cells"),
    [(name, size) for size in (1024, 2048) for name in EXAMPLE_NAMES if name not in SHOWCASES]
    # wide and flat: 1024 cells across are too few for the wavelength
    + [(name, None) for name in SHOWCASES]
    + [("plano_convex_lens", 4096)]
    # sizes for which the calibration has no grid
    + [("plano_convex_lens", 1500), ("concave_mirror", 3000)],
)
def test_the_precompute_time_estimate_holds_for_the_examples(simulation_2048, name, visible_cells):
    """Within 10% (WP3.4). The first run raises the GPU's clocks and isn't counted: after a pause
    of a few seconds it takes longer (studies/precompute_timing.py)."""
    project = example_project(name, visible_cells)
    estimate = simulation_2048.estimate(project)
    simulation_2048.precompute(project)
    times = [simulation_2048.precompute(project).elapsed_time for _ in range(5)]  # [s]
    measured = statistics.median(times)  # [s]
    size = f"{visible_cells}²" if visible_cells else "its own size"
    print(
        f"{name} at {size}, {estimate.total_steps} steps, "
        f"{estimate.checkpoint_plan.checkpoint_count} Checkpoints: estimated "
        f"{estimate.precompute_time * 1e3:.0f} ms, measured {measured * 1e3:.0f} ms "
        f"({min(times) * 1e3:.0f} to {max(times) * 1e3:.0f}): "
        f"{estimate.precompute_time / measured - 1:+.1%}"
    )
    assert estimate.precompute_time == pytest.approx(measured, rel=0.1)


@pytest.mark.performance
@pytest.mark.parametrize("visible_cells", [1024, 2048, 4096])
def test_the_gpu_memory_estimate_holds(simulation_2048, visible_cells):
    """All that the program takes, by NVML: the CUDA context, the solver and its Checkpoints."""
    simulation_2048.close()  # up to 5 GB. On a full GPU Windows moves memory out, unseen by NVML
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("app_scenarios.py")),
            "gpu-memory",
            str(visible_cells),
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    estimate, measured = report["estimate"], report["measured"]  # [byte]
    print(
        f"GPU memory at {visible_cells}²: estimated {estimate / 2**20:.0f} MiB, "
        f"{report['checkpoint_memory'] / 2**20:.0f} of them for {report['checkpoint_count']} "
        f"Checkpoints, measured {measured / 2**20:.0f} MiB: {estimate / measured - 1:+.1%}"
    )
    assert report["checkpoint_count"] > 0
    assert estimate == pytest.approx(measured, rel=0.05)


@pytest.mark.performance
def test_the_lens_at_4096_keeps_to_the_memory_limit_beside_another_program(simulation_2048):
    """Alone, and with 4 GB taken by another process: 1 GB stays free, fewer Checkpoints, the same
    waves, and no lower speed. Slower stepping would mean that Windows has moved memory to host
    RAM. The Checkpoints take what they may, with room left for three at most."""
    simulation_2048.close()  # its Checkpoints (1 GB) would leave too little beside the 4 GB
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("app_scenarios.py")), "memory-limit"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    alone, beside = report["alone"], report["beside_another_program"]
    print(json.dumps(report, indent=1))
    for run in (alone, beside):
        # [byte] by NVML, which others change too. Memory comes in pieces of 2 MiB, and the lists of
        # the Sources aren't counted, which takes a little of the 1 GB
        assert 0.95e9 <= run["free_memory"] <= 1e9 + 3 * run["bytes_per_checkpoint"]
    assert 0 < beside["checkpoint_count"] < alone["checkpoint_count"]
    assert report["same_waves"]
    assert beside["precompute_time"] < 1.1 * alone["precompute_time"]
    assert alone["longest_seek"] < 0.35  # [s] acceptance of WP3.3
