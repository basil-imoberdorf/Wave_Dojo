"""Precompute, Checkpoints and seeking against their estimates (WP1.8, SPEC §4.1, §4.2, §8).

Measures this machine's calibration, then for each visible grid size runs a Precompute of a
Scene twice: cold (compiling) and warm. The Scenes are the calibration Scene's layout, scaled at
the same cell size, and the example Projects, with the cell size changed at the same extent. It
reports:

- the estimates (GPU memory, Checkpoint plan and memory, Precompute time, longest seek),
- the measured warm Precompute time and the worst-case seek time (one step before a Checkpoint,
  coming from later),
- the longest simulation for which seeking stays under 0.5 s with the default budget.

Usage:
    uv run python benchmarks/bench_precompute.py [--sizes 1024 2048 4096]
        [--periods 200] [--scenes calibration plano_convex_lens double_slit]

Arguments:
    --sizes    visible grid edge lengths in cells (int), default 1024 2048 4096
    --periods  simulated duration of the calibration Scene in Periods (float), default 200
    --scenes   "calibration" or names of example Projects (str), default as shown
"""

import argparse
import dataclasses
import statistics
import time
from pathlib import Path

from wave_dojo.app import Simulation, measure_machine, system_memory
from wave_dojo.app.calibration import calibration_project
from wave_dojo.app.estimates import SEEK_TIME_LIMIT
from wave_dojo.model import SPEED_OF_LIGHT, Project, Scene, SimulationSettings
from wave_dojo.model.project_json import load_project
from wave_dojo.solver.taichi_solver import initialize_taichi

MIB = 2**20  # [byte]
EXAMPLES_FOLDER = Path(__file__).resolve().parents[1] / "examples"


def example_project(name: str, visible_cells: int) -> Project:
    """An example Project with its cell size changed to give visible_cells across its width."""
    project = load_project(EXAMPLES_FOLDER / f"{name}.json")
    scene = dataclasses.replace(project.scene, cell_size=project.scene.width / visible_cells)
    return dataclasses.replace(project, scene=scene)


def scaled_project(visible_cells: int, periods: float) -> Project:
    """The calibration Scene, scaled to visible_cells × visible_cells at the same cell size."""
    base = calibration_project().scene
    scale = visible_cells * base.cell_size / base.width  # [-]

    def scale_pose(pose):
        return dataclasses.replace(pose, x=pose.x * scale, y=pose.y * scale)

    def scale_element(element):
        changes = {"pose": scale_pose(element.pose)}
        for name in ("radius_1", "radius_2", "radius", "centre_thickness", "clear_aperture"):
            if hasattr(element, name):
                changes[name] = getattr(element, name) * scale
        if hasattr(element, "thickness"):
            changes["thickness"] = element.thickness * scale
        if hasattr(element, "geometry"):
            geometry = element.geometry
            geometry_changes = {
                name: getattr(geometry, name) * scale
                for name in ("width", "height", "radius")
                if hasattr(geometry, name)
            }
            if hasattr(geometry, "vertices"):
                geometry_changes["vertices"] = [
                    (x * scale, y * scale) for x, y in geometry.vertices
                ]
            changes["geometry"] = dataclasses.replace(geometry, **geometry_changes)
        return dataclasses.replace(element, **changes)

    sources = [
        dataclasses.replace(
            source,
            pose=scale_pose(source.pose),
            shape=dataclasses.replace(
                source.shape,
                waist=source.shape.waist * scale,
                focus_distance=source.shape.focus_distance * scale,
            ),
        )
        for source in base.sources
    ]
    scene = Scene(
        width=base.width * scale,
        height=base.height * scale,
        cell_size=base.cell_size,
        design_wavelength=base.design_wavelength,
        edges=base.edges,
        optical_elements=[scale_element(element) for element in base.optical_elements],
        sources=sources,
    )
    period = base.design_wavelength / SPEED_OF_LIGHT  # [s]
    return Project(scene=scene, simulation=SimulationSettings(duration=periods * period))


def longest_quick_seek_periods(project: Project, simulation: Simulation) -> float:
    """The longest duration [Periods] whose longest seek stays under the limit (bisection)."""
    period = project.scene.design_wavelength / SPEED_OF_LIGHT  # [s]

    def quick(periods: float) -> bool:
        trial = dataclasses.replace(
            project, simulation=dataclasses.replace(project.simulation, duration=periods * period)
        )
        return simulation.estimate(trial).longest_seek_time <= SEEK_TIME_LIMIT

    low, high = 1.0, 1e6  # [Periods]
    for _ in range(60):
        middle = (low * high) ** 0.5
        low, high = (middle, high) if quick(middle) else (low, middle)
    return low


def benchmark_project(
    simulation: Simulation, name: str, visible_cells: int, project: Project
) -> None:
    estimate = simulation.estimate(project)
    plan = estimate.checkpoint_plan
    cold = simulation.precompute(project)
    warm = simulation.precompute(project)
    seek_times = []
    for checkpoint_step in reversed(plan.checkpoint_steps[1:]):
        start = time.perf_counter()
        simulation.seek(checkpoint_step - 1)
        simulation.solver.synchronize()
        seek_times.append(time.perf_counter() - start)
    cells_x, cells_y = estimate.layout.padded_shape
    print(
        f"{name}, {visible_cells}² visible ({cells_x}×{cells_y} padded), "
        f"{estimate.total_steps} steps:"
    )
    print(
        f"    GPU memory estimate {estimate.gpu_memory / MIB:.0f} MiB; Checkpoints: interval "
        f"{plan.interval}, {plan.checkpoint_count} × {plan.bytes_per_checkpoint / MIB:.0f} MiB = "
        f"{plan.memory / MIB:.0f} MiB (budget {estimate.checkpoint_budget / MIB:.0f} MiB)"
    )
    print(
        f"    Precompute: estimated {estimate.precompute_time:.2f} s, measured warm "
        f"{warm.elapsed_time:.2f} s ({warm.elapsed_time / estimate.precompute_time - 1:+.1%}), "
        f"cold {cold.elapsed_time:.2f} s"
    )
    if seek_times:
        print(
            f"    longest seek: estimated {estimate.longest_seek_time:.3f} s, measured median "
            f"{statistics.median(seek_times):.3f} s, max {max(seek_times):.3f} s"
        )
    print(
        "    seeking stays under 0.5 s with the default budget up to "
        f"{longest_quick_seek_periods(project, simulation):.0f} Periods"
    )
    for warning in estimate.warnings:
        print(f"    warning: {warning}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--periods", type=float, default=200.0)
    parser.add_argument(
        "--scenes", nargs="+", default=["calibration", "plano_convex_lens", "double_slit"]
    )
    arguments = parser.parse_args()

    arch = initialize_taichi()
    start = time.perf_counter()
    calibration = measure_machine(arch.name)
    print(f"calibration ({time.perf_counter() - start:.1f} s):")
    print(
        f"    {calibration.cell_update_rate / 1e9:.2f} G cell-updates/s "
        f"({calibration.absorbing_cell_update_rate / 1e9:.2f} with an absorbing Material), "
        f"minimum step time "
        f"{calibration.minimum_step_time * 1e6:.0f} µs, Checkpoint save "
        f"{calibration.checkpoint_save_rate / 1e9:.2f} GB/s, load "
        f"{calibration.checkpoint_load_rate / 1e9:.2f} GB/s, Scene set-up "
        f"{calibration.scene_setup_rate / 1e6:.1f} M cells/s"
    )
    print(f"system RAM {system_memory() / 2**30:.1f} GiB")
    simulation = Simulation(calibration=calibration)
    for visible_cells in arguments.sizes:
        for name in arguments.scenes:
            if name == "calibration":
                project = scaled_project(visible_cells, arguments.periods)
            else:
                project = example_project(name, visible_cells)
            benchmark_project(simulation, name, visible_cells, project)
    simulation.close()


if __name__ == "__main__":
    main()
