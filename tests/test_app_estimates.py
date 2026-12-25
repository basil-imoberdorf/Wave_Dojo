"""Estimates before a Precompute (SPEC §3.3, §4.1, §4.2, WP1.8), with a synthetic calibration, and
the calibration cache. No GPU: the 2048² comparison with measured values is in
test_app_simulation.py."""

import dataclasses
import json
import math

import numpy as np
import pytest

from wave_dojo.app import (
    MachineCalibration,
    checkpoint_memory,
    estimate_precompute,
    estimates,
    gpu_memory_estimate,
    load_calibration,
    minimum_checkpoint_interval,
    save_calibration,
    solver_gpu_memory,
    total_steps,
)
from wave_dojo.app.calibration import CALIBRATION_VERSION, current_machine, fixed_and_growing
from wave_dojo.app.estimates import calibration_is_disproved
from wave_dojo.app.gpu_memory import CUDA_CONTEXT_MEMORY
from wave_dojo.model import (
    MATERIAL_LIBRARY_NAMES,
    BasicShape,
    Circle,
    ContinuousWave,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    LibraryMaterial,
    LineSource,
    PointSource,
    Pose,
    Project,
    Rectangle,
    Scene,
    SimulationSettings,
    Source,
)
from wave_dojo.raster import grid_layout, rasterize
from wave_dojo.solver import Medium, grid_source, stable_time_step
from wave_dojo.solver.tile_sources import tile_count

WAVELENGTH = 1e-6  # [m]
MIB = 2**20  # [byte]

# a slow machine with round numbers
CALIBRATION = MachineCalibration(
    tile_time=1.5e-6,
    launch_overhead=20e-6,
    minimum_launch_time=100e-6,
    scene_setup_overhead=3e-3,
    scene_setup_rate=8e6,
    further_run_setup_overhead=1e-3,
    further_run_setup_rate=16e6,
    checkpoint_save_overhead=0.5e-3,
    checkpoint_save_rate=2e9,
    checkpoint_load_rate=3e9,
    backend="cuda",
    machine=current_machine(),
)


def project(
    cells_per_wavelength=20, visible_cells=200, duration_periods=50.0, elements=(), sources=()
):
    cell_size = WAVELENGTH / cells_per_wavelength  # [m]
    scene = Scene(
        width=visible_cells * cell_size,
        height=visible_cells * cell_size,
        cell_size=cell_size,
        design_wavelength=WAVELENGTH,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=tuple(elements),
        sources=tuple(sources),
    )
    period = WAVELENGTH / 299_792_458.0  # [s]
    return Project(
        scene=scene,
        simulation=SimulationSettings(duration=duration_periods * period),
    )


def test_total_steps_cover_the_duration():
    time_step = stable_time_step(25e-9)  # [s]
    assert total_steps(1000 * time_step, time_step) == 1000  # no extra step from rounding
    assert total_steps(1000.2 * time_step, time_step) == 1001


def test_solver_and_checkpoints_share_the_memory_limit():
    """A Scene of 4096² cells, with the default of 5·10⁹ byte for both together (WP3.3)."""
    long_run = project(visible_cells=4096, duration_periods=400)
    estimate = estimate_precompute(long_run)
    cells = estimate.cell_count  # [-]
    assert estimate.gpu_memory == gpu_memory_estimate(long_run.scene)
    assert estimate.gpu_memory == pytest.approx(22 * cells, rel=0.03)
    # 21 fit, so the run has 22 parts of 625 steps, rounded up to whole launches
    assert estimate.checkpoint_plan.interval == 630
    assert estimate.checkpoint_plan.checkpoint_count == 21
    assert estimate.gpu_memory + estimate.checkpoint_memory <= 5e9
    less = estimate_precompute(long_run, memory_limit=2 * 10**9)
    assert 0 < less.gpu_memory + less.checkpoint_memory <= 2e9
    none = estimate_precompute(long_run, memory_limit=estimate.gpu_memory - 1)
    assert none.checkpoint_memory == 0 and none.checkpoint_plan.interval is None


def test_the_cuda_context_is_shown_but_not_counted_against_the_limit():
    """NVML has already subtracted it from the free memory (WP3.4)."""
    long_run = project(visible_cells=1024, duration_periods=4000)
    solver_memory = gpu_memory_estimate(long_run.scene)  # [byte]
    one = checkpoint_memory(grid_layout(long_run.scene).cell_count)  # [byte]
    estimate = estimate_precompute(long_run, memory_limit=solver_memory + 3 * one)
    assert estimate.checkpoint_plan.checkpoint_count == 3
    assert estimate.total_gpu_memory == CUDA_CONTEXT_MEMORY + solver_memory + 3 * one


def test_the_memory_is_what_nvml_showed():
    """On the grids of the examples at 1024² and 2048², with 40 cells of Sponge Layer (WP3.4)."""
    assert solver_gpu_memory((1104, 1104), source_cell_count=3000) == 36 * MIB
    assert solver_gpu_memory((2208, 2208), source_cell_count=6000) == 112 * MIB
    assert checkpoint_memory(1104**2) == 14 * MIB and checkpoint_memory(2208**2) == 56 * MIB
    # with three runs, everything small is still in one block (WP4.4b)
    assert solver_gpu_memory((1104, 1104), 3 * 3000, run_count=3) == (3 * 34 + 2) * MIB
    assert solver_gpu_memory((2208, 2208), 3 * 6000, run_count=3) == (3 * 110 + 2) * MIB


@pytest.mark.parametrize("one_sided", [False, True], ids=["two-sided", "one-sided"])
@pytest.mark.parametrize("angle", [0.0, 0.4, math.pi / 4, math.pi / 2])
def test_the_cells_of_a_source_are_estimated_from_its_length(one_sided, angle):
    """Never too few, and at most twice as many, against the Source as the solver rasterizes it."""
    sources = [
        Source(
            pose=Pose(x=5e-6, y=5e-6, angle=angle),
            amplitude=1.0,
            shape=LineSource(length=length, one_sided=one_sided),
            time_signal=ContinuousWave.with_default_ramp(WAVELENGTH),
        )
        for length in (3e-6, 7e-6)
    ]
    scene = project(sources=sources).scene
    medium = Medium.from_rasterized(rasterize(scene), WAVELENGTH)
    for source in sources:
        cell_count = grid_source(source, medium, WAVELENGTH).cell_count  # [-]
        assert cell_count <= estimates._source_cell_count(source, grid_layout(scene))
        assert estimates._source_cell_count(source, grid_layout(scene)) <= 2 * cell_count


def test_cells_per_wavelength_use_the_densest_material_and_warn_below_6():
    """At the default 10 cells per vacuum wavelength (SPEC §3.3), n = 1.8 has 5.6 cells per
    wavelength and warns, N-BK7 (n = 1.52) has 6.6 and doesn't."""
    glass = BasicShape(
        pose=Pose(x=2e-6, y=2e-6),
        geometry=Circle(radius=1e-6),
        material=CustomIndexMaterial(refractive_index=1.8),
    )
    bk7 = BasicShape(
        pose=Pose(x=6e-6, y=6e-6),
        geometry=Rectangle(width=1e-6, height=1e-6),
        material=LibraryMaterial(name="N-BK7"),
    )
    estimate = estimate_precompute(project(cells_per_wavelength=10, elements=[bk7, glass]))
    assert estimate.cells_per_wavelength == pytest.approx(10 / 1.8)
    assert any("cells per wavelength" in warning for warning in estimate.warnings)
    estimate = estimate_precompute(project(cells_per_wavelength=10, elements=[bk7]))
    assert 6 < estimate.cells_per_wavelength < 10 / 1.5
    assert estimate.warnings == ()


def test_the_minimum_interval_keeps_saving_at_a_twentieth_of_the_steps_and_seeks_quick():
    # 400 × 720 cells are 10 × 10 tiles: 170 µs per launch. Saving takes 0.5 + 1.728 ms, so 44.56 ms
    # of recompute between Checkpoints, which are 262.1 launches
    assert minimum_checkpoint_interval(CALIBRATION, (400, 720)) == 263 * 6
    # 2000 × 2160 cells are 50 × 30 tiles: 2.27 ms per launch. Saving takes 26 ms, so the cap of
    # 0.25 s of recompute counts, which are 110.1 launches
    assert minimum_checkpoint_interval(CALIBRATION, (2000, 2160)) == 111 * 6
    assert minimum_checkpoint_interval(None, (2000, 2160)) == 1


def test_the_time_estimates_add_up_scene_setup_launches_and_checkpoints():
    """200 visible and 2 × 80 hidden cells per axis: 9 × 5 tiles, too few to keep the GPU busy."""
    estimate = estimate_precompute(project(), CALIBRATION)
    cells = estimate.cell_count
    plan = estimate.checkpoint_plan
    assert tile_count(estimate.layout.padded_shape) == 45
    launch_time = 100e-6  # [s] the minimum: 20 + 45 · 1.5 µs are less
    launches = math.ceil(plan.total_steps / 6)  # [-]
    assert plan.total_steps % 6 != 0  # so the last launch has fewer steps, and counts in full
    assert plan.checkpoint_count > 0
    assert estimate.precompute_time == pytest.approx(
        3e-3
        + cells / 8e6
        + launches * launch_time
        + plan.checkpoint_count * (0.5e-3 + 12 * cells / 2e9)
    )
    assert estimate.longest_seek_time == pytest.approx(
        12 * cells / 3e9 + plan.interval / 6 * launch_time
    )
    assert estimate.checkpoint_memory == plan.checkpoint_count * checkpoint_memory(cells)
    without = estimate_precompute(project(), None)
    assert without.precompute_time is None and without.longest_seek_time is None


def point_source(wavelength=None, start_time=0.0) -> Source:
    return Source(
        pose=Pose(x=5e-6, y=5e-6),
        amplitude=1.0,
        shape=PointSource(),
        time_signal=ContinuousWave.with_default_ramp(WAVELENGTH),
        wavelength=wavelength,
        start_time=start_time,
    )


def test_the_estimates_add_up_the_runs_of_all_wavelengths():
    """Three wavelengths on the same grid take three times the memory and the time of one, but for
    the set-up of the Scene, where a further run has a time of its own. Two Sources of the same
    wavelength share a run, and one that is off has none."""
    lamps = [point_source(), point_source(1.2e-6), point_source(1.5e-6)]
    off = dataclasses.replace(point_source(1.8e-6), enabled=False)
    one = estimate_precompute(project(sources=[lamps[0], lamps[0], off]), CALIBRATION)
    three = estimate_precompute(project(sources=[*lamps, lamps[1], off]), CALIBRATION)
    assert (one.run_count, three.run_count) == (1, 3)
    assert three.layout == one.layout and three.total_steps == one.total_steps
    # but for what is small, which shares one block of 2 MiB
    shape = one.layout.padded_shape
    assert one.gpu_memory == solver_gpu_memory(shape, 2)
    assert three.gpu_memory == solver_gpu_memory(shape, 4, run_count=3)
    assert 0 <= 3 * one.gpu_memory - three.gpu_memory <= 2 * 2 * MIB
    plan, single = three.checkpoint_plan, one.checkpoint_plan
    assert plan.interval == single.interval and plan.checkpoint_count > 0  # saving is 3 × too
    assert three.checkpoint_memory == 3 * one.checkpoint_memory
    further = 1e-3 + one.cell_count / 16e6  # [s]
    first = 3e-3 + one.cell_count / 8e6  # [s]
    assert three.precompute_time - (first + 2 * further) == pytest.approx(
        3 * (one.precompute_time - first)
    )
    assert three.longest_seek_time == pytest.approx(3 * one.longest_seek_time)


def test_a_wavelength_that_starts_late_costs_little_until_then():
    """Every run has its own active region (SPEC §3.3)."""
    late = 40 * WAVELENGTH / 299_792_458.0  # [s] of 50 Periods
    fast = dataclasses.replace(CALIBRATION, launch_overhead=0.0, minimum_launch_time=0.0)
    arguments = {"visible_cells": 1000, "cells_per_wavelength": 20}
    lamp = point_source()

    def stepping(*sources) -> float:  # [s]
        estimate = estimate_precompute(project(sources=sources, **arguments), fast)
        saving = estimate.checkpoint_plan.checkpoint_count * fast.checkpoint_save_time(
            estimate.cell_count
        )  # [s]
        return (
            estimate.precompute_time
            - fast.scene_setup_time(estimate.cell_count, estimate.run_count)
            - estimate.run_count * saving
        )

    alone, second = stepping(lamp), stepping(point_source(1.2e-6, late))
    assert second < 0.2 * alone
    assert stepping(lamp, point_source(1.2e-6, late)) == pytest.approx(alone + second)
    # in the same run it adds nothing, because the first Source's waves are there already
    assert stepping(lamp, point_source(None, late)) == pytest.approx(alone)


def test_checkpoints_of_several_runs_share_the_memory_limit():
    lamps = [point_source(), point_source(1.2e-6), point_source(1.5e-6)]
    long_run = project(visible_cells=1024, duration_periods=4000, sources=lamps)
    solver_memory = gpu_memory_estimate(long_run.scene)  # [byte]
    cells = grid_layout(long_run.scene).cell_count  # [-]
    of_all_runs = checkpoint_memory(cells, run_count=3)  # [byte]
    assert of_all_runs == 3 * checkpoint_memory(cells)
    for room, count in ((of_all_runs - 1, 0), (of_all_runs, 1), (5 * of_all_runs, 5)):
        estimate = estimate_precompute(long_run, memory_limit=solver_memory + room)
        assert estimate.checkpoint_plan.checkpoint_count == count
        assert estimate.checkpoint_memory == count * of_all_runs


def test_cells_per_wavelength_take_the_shortest_wavelength_with_its_own_n():
    """Where waves are shortest: λ/n(λ) grows with the wavelength in every glass of the Library."""
    glass = [
        BasicShape(
            pose=Pose(x=2e-6, y=2e-6),
            geometry=Circle(radius=1e-6),
            material=LibraryMaterial(name=name),
        )
        for name in MATERIAL_LIBRARY_NAMES
    ]
    colours = (0.7e-6, 0.5e-6)  # [m]
    for sources in ((), [point_source(colour) for colour in colours]):
        scene = project(cells_per_wavelength=20, elements=glass, sources=sources).scene
        in_use = {WAVELENGTH, *scene.source_wavelengths}  # [m]
        fewest = min(
            wavelength
            / element.material.refractive_index_at(WAVELENGTH, wavelength)
            / scene.cell_size
            for wavelength in in_use
            for element in glass
        )  # [-]
        assert estimates.cells_per_wavelength(scene) == pytest.approx(fewest, rel=1e-12)


def test_the_time_of_a_launch_follows_its_tiles():
    counts = np.array([0, 1, 53, 54, 1000])  # [-] tiles
    expected = [100e-6, 100e-6, 100e-6, 101e-6, 1520e-6]  # [s]
    assert CALIBRATION.launch_times(counts) == pytest.approx(expected, abs=0)
    assert CALIBRATION.launch_time((41, 72 * 500)) == pytest.approx(1520e-6, abs=0)  # 2 × 500


def test_a_time_measured_at_two_sizes_is_split_into_a_fixed_and_a_growing_part():
    assert fixed_and_growing((100, 7.0), (400, 13.0)) == pytest.approx((5.0, 0.02))
    # two inaccurate times: neither part may come out negative
    assert fixed_and_growing((100, 3.0), (400, 13.0)) == pytest.approx((0.0, 13.0 / 400))
    assert fixed_and_growing((100, 14.0), (400, 13.0)) == pytest.approx((0.0, 13.0 / 400))


def test_little_memory_on_a_long_run_warns_about_slow_seeking():
    scene = project().scene
    limit = gpu_memory_estimate(scene) + 2 * checkpoint_memory(grid_layout(scene).cell_count)
    estimate = estimate_precompute(
        project(duration_periods=50_000), CALIBRATION, memory_limit=limit
    )
    assert estimate.checkpoint_plan.checkpoint_count == 2
    assert estimate.longest_seek_time > 0.5
    assert any("Seeking" in warning for warning in estimate.warnings)


def test_only_a_run_that_is_clearly_too_fast_disproves_the_calibration():
    """A busy GPU, low clocks and Previews only make a Precompute longer, so a longer one says
    nothing about the calibration. Nor does a quick set-up, as that of an empty Scene."""
    estimate = estimate_precompute(project(duration_periods=200.0), CALIBRATION)
    setup = CALIBRATION.scene_setup_time(estimate.cell_count)  # [s]
    waves = estimate.precompute_time - setup  # [s] launches and Checkpoints
    assert waves > 5 * setup > 0.0

    def disproved(elapsed_time, tested=estimate):
        return calibration_is_disproved(CALIBRATION, tested, elapsed_time)

    assert disproved(0.5 * waves) and disproved(0.84 * waves)
    assert not disproved(0.86 * waves)  # the set-up may have taken no time at all
    assert not disproved(estimate.precompute_time) and not disproved(10 * estimate.precompute_time)
    short = estimate_precompute(project(duration_periods=1.0), CALIBRATION)
    assert short.precompute_time < 0.07
    assert not disproved(0.001, short)  # estimates of such short ones were never compared


def test_the_calibration_cache_round_trips_and_ignores_other_machines(tmp_path):
    path = tmp_path / "sub" / "calibration.json"
    assert load_calibration(path, "cuda") is None
    save_calibration(CALIBRATION, path)
    assert load_calibration(path, "cuda") == CALIBRATION
    assert load_calibration(path, "vulkan") is None
    for change in ({"machine": "elsewhere"}, {"calibration_version": CALIBRATION_VERSION + 1}):
        data = {**dataclasses.asdict(CALIBRATION), **change}
        path.write_text(json.dumps(data), encoding="utf-8")
        assert load_calibration(path, "cuda") is None
    path.write_text("{not json", encoding="utf-8")
    assert load_calibration(path, "cuda") is None
