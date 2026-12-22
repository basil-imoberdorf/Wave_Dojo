"""Estimates before a Precompute (SPEC §3.3, §4.1, §4.2, WP1.8), with a synthetic calibration, and
the calibration cache. No GPU: the 2048² comparison with measured values is in
test_app_simulation.py."""

import dataclasses
import json

import pytest

from wave_dojo.app import (
    MachineCalibration,
    estimate_precompute,
    gpu_memory_estimate,
    load_calibration,
    minimum_checkpoint_interval,
    save_calibration,
    total_steps,
)
from wave_dojo.app.calibration import CALIBRATION_VERSION, current_machine
from wave_dojo.model import (
    BasicShape,
    Circle,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    LibraryMaterial,
    Pose,
    Project,
    Rectangle,
    Scene,
    SimulationSettings,
)
from wave_dojo.raster import grid_layout
from wave_dojo.solver import stable_time_step

WAVELENGTH = 1e-6  # [m]

CALIBRATION = MachineCalibration(
    cell_update_rate=12e9,
    absorbing_cell_update_rate=10e9,
    minimum_step_time=150e-6,
    checkpoint_save_rate=2e9,
    checkpoint_load_rate=3e9,
    scene_setup_rate=8e6,
    backend="cuda",
    machine=current_machine(),
)


def project(cells_per_wavelength=20, visible_cells=200, duration_periods=50.0, elements=()):
    cell_size = WAVELENGTH / cells_per_wavelength  # [m]
    scene = Scene(
        width=visible_cells * cell_size,
        height=visible_cells * cell_size,
        cell_size=cell_size,
        design_wavelength=WAVELENGTH,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=tuple(elements),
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
    assert estimate.gpu_memory == gpu_memory_estimate(estimate.layout) == 22 * cells
    # 21 fit. The interval of 655 steps is rounded up to whole launches, which leaves 20
    assert estimate.checkpoint_plan.interval == 660
    assert estimate.checkpoint_plan.checkpoint_count == 20
    assert estimate.gpu_memory + estimate.checkpoint_memory <= 5e9
    less = estimate_precompute(long_run, memory_limit=2 * 10**9)
    assert 0 < less.gpu_memory + less.checkpoint_memory <= 2e9
    none = estimate_precompute(long_run, memory_limit=estimate.gpu_memory - 1)
    assert none.checkpoint_memory == 0 and none.checkpoint_plan.interval is None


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
    small = 500**2  # [-] cells: save 1.5 ms → 30 ms of recompute between Checkpoints
    assert minimum_checkpoint_interval(CALIBRATION, small) == pytest.approx(0.030 / 150e-6, abs=1)
    large = 2048**2  # [-] save 25 ms → capped at 0.25 s of recompute
    step_time = large / 12e9  # [s]
    assert minimum_checkpoint_interval(CALIBRATION, large) == pytest.approx(0.25 / step_time, abs=1)
    assert minimum_checkpoint_interval(None, large) == 1


def test_the_time_estimates_add_up_scene_setup_stepping_and_checkpoints():
    estimate = estimate_precompute(project(), CALIBRATION)
    cells = estimate.cell_count
    plan = estimate.checkpoint_plan
    step_time = CALIBRATION.step_time(cells)  # [s]
    assert step_time == 150e-6  # a small grid is limited by the launch time
    assert estimate.precompute_time == pytest.approx(
        cells / 8e6 + plan.total_steps * step_time + plan.checkpoint_count * 12 * cells / 2e9
    )
    assert estimate.longest_seek_time == pytest.approx(
        12 * cells / 3e9 + plan.longest_recompute * step_time
    )
    assert estimate.checkpoint_memory == plan.checkpoint_count * 12 * cells
    without = estimate_precompute(project(), None)
    assert without.precompute_time is None and without.longest_seek_time is None


def test_little_memory_on_a_long_run_warns_about_slow_seeking():
    cells = grid_layout(project().scene).cell_count
    estimate = estimate_precompute(
        project(duration_periods=50_000), CALIBRATION, memory_limit=(22 + 2 * 12) * cells
    )
    # 2 fit, but the second multiple of the interval may lie past the end
    assert estimate.checkpoint_plan.checkpoint_count in (1, 2)
    assert estimate.longest_seek_time > 0.5
    assert any("Seeking" in warning for warning in estimate.warnings)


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
