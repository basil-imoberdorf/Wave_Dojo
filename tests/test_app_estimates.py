"""Estimates before a Precompute (SPEC §3.3, §4.1, §4.2, WP1.8), with a synthetic calibration, and
the calibration cache. No GPU: the 2048² comparison with measured values is in
test_app_simulation.py."""

import dataclasses
import json

import pytest

from wave_dojo.app import (
    MachineCalibration,
    checkpoint_budget,
    estimate_precompute,
    gpu_memory_estimate,
    load_calibration,
    minimum_checkpoint_interval,
    save_calibration,
    system_memory,
    total_steps,
)
from wave_dojo.app.calibration import CALIBRATION_VERSION, current_machine
from wave_dojo.app.estimates import TAICHI_ALLOCATION_BLOCK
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
GIB = 2**30  # [byte]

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


def project(
    cells_per_wavelength=20, visible_cells=200, duration_periods=50.0, budget=None, elements=()
):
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
        simulation=SimulationSettings(duration=duration_periods * period, checkpoint_budget=budget),
    )


def test_total_steps_cover_the_duration():
    time_step = stable_time_step(25e-9)  # [s]
    assert total_steps(1000 * time_step, time_step) == 1000  # no extra step from rounding
    assert total_steps(1000.2 * time_step, time_step) == 1001


def test_the_default_budget_is_a_quarter_of_the_system_memory():
    settings = SimulationSettings(duration=1e-12)
    assert checkpoint_budget(settings, total_memory=16 * GIB) == 4 * GIB
    assert checkpoint_budget(dataclasses.replace(settings, checkpoint_budget=123), 16 * GIB) == 123
    assert system_memory() > GIB


def test_gpu_memory_is_five_fields_in_taichi_blocks_plus_one_block():
    """Measured with nvidia-smi in fresh processes (WP1.8 notes): 2048² padded and 2208² padded
    (a 2048² Scene with Sponge Layers) both take 128 MiB."""
    for visible_cells, expected_mib in ((2048 - 160, 128), (2048, 128), (4096 - 160, 352)):
        layout = grid_layout(project(visible_cells=visible_cells).scene)
        assert gpu_memory_estimate(layout) == expected_mib * 2**20
    assert TAICHI_ALLOCATION_BLOCK == 32 * 2**20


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


def test_the_minimum_interval_keeps_saving_at_a_tenth_of_the_steps_and_seeks_quick():
    small = 500**2  # [-] cells: save 1.5 ms → 15 ms of recompute between Checkpoints
    assert minimum_checkpoint_interval(CALIBRATION, small) == pytest.approx(0.015 / 150e-6, abs=1)
    large = 2048**2  # [-] save 25 ms → capped at 0.25 s of recompute
    step_time = large / 12e9  # [s]
    assert minimum_checkpoint_interval(CALIBRATION, large) == pytest.approx(0.25 / step_time, abs=1)
    assert minimum_checkpoint_interval(None, large) == 1


def test_the_time_estimates_add_up_scene_setup_stepping_and_checkpoints():
    estimate = estimate_precompute(project(), CALIBRATION, total_memory=16 * GIB)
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
    without = estimate_precompute(project(), None, total_memory=16 * GIB)
    assert without.precompute_time is None and without.longest_seek_time is None


def test_a_small_budget_on_a_long_run_warns_about_slow_seeking():
    cells = grid_layout(project().scene).cell_count
    estimate = estimate_precompute(
        project(duration_periods=50_000, budget=2 * 12 * cells), CALIBRATION, 16 * GIB
    )
    # the budget fits 2; an odd step count puts the second multiple of the interval past the end
    assert estimate.checkpoint_plan.checkpoint_count in (1, 2)
    assert estimate.longest_seek_time > 0.5
    assert any("Seeking" in warning for warning in estimate.warnings)


def test_checkpoints_larger_than_most_of_the_ram_warn():
    estimate = estimate_precompute(
        project(duration_periods=50_000, budget=15 * GIB), None, total_memory=16 * GIB
    )
    assert estimate.checkpoint_memory > 0.8 * 16 * GIB
    assert any("system RAM" in warning for warning in estimate.warnings)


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
