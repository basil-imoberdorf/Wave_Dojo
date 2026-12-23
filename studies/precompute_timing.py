"""Study: where the time of a Precompute goes, and why the first one after a pause is slower
(WP3.4).

Both parts run the example Projects through a ``Simulation`` whose steps are timed one by one. To
tell the GPU's work of one step from the next, it waits for the GPU after each, which a normal
Precompute does only after a chunk of steps. ``parts`` also measures without that, to show that it
makes little difference.

Parts:
    parts   the median time of every part of a Precompute: freeing the old Checkpoints, estimate,
            rasterizing, making the Medium, encoding its Materials, loading it, preparing the
            Sources, stepping, saving Checkpoints, and the rest
    pauses  the same Precompute after pauses of different lengths, in random order, with the GPU's
            clocks and performance state before and during each run (from NVML). Kinds of pause:
            "sleep"     nothing happens
            "cpu-busy"  the CPU computes and the GPU does nothing. If this is as fast as no pause,
                        the CPU is the cause (its clocks, sleeping threads, cold caches)
            "gpu-busy"  the GPU steps a tiny grid now and then, and the CPU sleeps in between. If
                        this is as fast as no pause, the GPU is the cause
            "playback"  the run is played as in the application, which is a light load for the GPU

Run nothing else on the GPU meanwhile.

**What it showed** (WP3.4, RTX 2070 SUPER, driver 616.92, the plano-convex Lens):

- **parts:** 75 to 93% of a Precompute is stepping, and setting up the Scene is most of the rest.
  Freeing the old Checkpoints isn't in the estimate. It takes 0.5 ms at 1024², 5 ms at 2048² and
  40 ms at 4096², about 1%.
- **pauses:** the slow first run comes from the GPU's clocks. Up to 1.5 s after its last work they
  stay at 1950/6801 MHz (graphics/memory, P2). From 2 s on they are at about 390/5000 MHz (P3), and
  after 10 s at 300/405 MHz (P8). They rise again only after 0.2 to 0.5 s of load, so a short
  Precompute can be over before that. The extra time is all in the stepping. Medians [ms] of 3 or 4:

      pause             1024²               2048²
      0 to 1.5 s        77                  507
      2 to 3 s          244 to 281          687
      10 s              310 to 335          756
      30 s              338                 not measured

  The CPU is not the cause: after 10 s of computing on it the Precompute takes 472 ms. After 10 s in
  which the GPU had work about half of the time it takes 77 ms.
- **Playing the run isn't enough work:** after 10 s of playback at 1024² the clocks are at about 650
  to 780 MHz with the memory at 405 to 810 MHz, and the Precompute takes 238 ms. A real window,
  which Windows draws with the same GPU, was not tried.

Usage:
    uv run python studies/precompute_timing.py parts [--sizes 1024 2048] [--runs 9]
        [--scenes plano_convex_lens double_slit prism concave_mirror]
    uv run python studies/precompute_timing.py pauses [--sizes 1024] [--runs 4]
        [--pauses 0 0.3 1 3 10 30] [--kinds sleep] [--scenes plano_convex_lens]

Arguments:
    --sizes   visible grid edge lengths [cells] (int)
    --runs    Precomputes per Scene and size, or per length and kind of pause (int)
    --scenes  names of example Projects (str)
    --pauses  lengths of the pauses [s] (float)
    --kinds   kinds of pause (str): sleep, cpu-busy, gpu-busy, playback
"""

import argparse
import contextlib
import ctypes
import dataclasses
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from wave_dojo.app import Simulation, gpu_memory, steps_per_period
from wave_dojo.app.calibration import measure_machine
from wave_dojo.app.estimates import active_tiles_per_launch
from wave_dojo.model import ContinuousWave, PointSource, Pose, Project, Source
from wave_dojo.model.project_json import load_project
from wave_dojo.solver import Medium, Quantity, cuda_solver
from wave_dojo.solver.cuda_driver import device_name
from wave_dojo.solver.cuda_solver import CudaSolver, prepare_cuda_solver

EXAMPLES_FOLDER = Path(__file__).resolve().parents[1] / "examples"
MS = 1e3  # [ms/s]
PARTS = (
    "free",
    "estimate",
    "rasterize",
    "medium",
    "encode",
    "load medium",
    "load sources",
    "step",
    "save",
    "rest",
)


def example_project(name: str, visible_cells: int) -> Project:
    """An example Project with its cell size changed to give visible_cells across its width."""
    project = load_project(EXAMPLES_FOLDER / f"{name}.json")
    scene = dataclasses.replace(project.scene, cell_size=project.scene.width / visible_cells)
    return dataclasses.replace(project, scene=scene)


# ============================================
# THE GPU'S CLOCKS
# ============================================


@dataclasses.dataclass(frozen=True)
class GpuCondition:
    """What NVML says about the GPU at one moment."""

    graphics_clock: int  # [MHz]
    memory_clock: int  # [MHz]
    performance_state: int  # [-] 0 is the fastest, 8 is idle

    def __str__(self) -> str:
        return f"P{self.performance_state} {self.graphics_clock}/{self.memory_clock} MHz"


def gpu_condition() -> GpuCondition:
    library, device = gpu_memory._open_nvml()
    values = []
    for clock_kind in (0, 2):  # NVML_CLOCK_GRAPHICS, NVML_CLOCK_MEM
        clock = ctypes.c_uint()
        assert library.nvmlDeviceGetClockInfo(device, clock_kind, ctypes.byref(clock)) == 0
        values.append(clock.value)
    state = ctypes.c_int()
    assert library.nvmlDeviceGetPerformanceState(device, ctypes.byref(state)) == 0
    return GpuCondition(*values, state.value)


# ============================================
# A PRECOMPUTE, PART BY PART
# ============================================


class Stopwatch:
    """Adds up the time [s] of each part of a Precompute."""

    def __init__(self) -> None:
        self.wait_after_each_part = True
        self.watch_clocks = False
        self.restart()

    def restart(self) -> None:
        self.times: dict[str, float] = defaultdict(float)  # [s] per part
        self.chunks: list[tuple[int, float, GpuCondition | None]] = []  # steps, [s], clocks after
        self.save_times: list[float] = []  # [s]
        self.reading_time = 0.0  # [s] spent on NVML, which belongs to no part

    @contextlib.contextmanager
    def part(self, name: str):
        start = time.perf_counter()  # [s]
        yield
        self.times[name] += time.perf_counter() - start

    def timed(self, name: str, function):
        def run(*arguments, **named_arguments):
            with self.part(name):
                return function(*arguments, **named_arguments)

        return run


class TimedSolver(CudaSolver):
    """The CudaSolver with a stopwatch at every call of ``Simulation``."""

    watch: Stopwatch

    def _wait(self) -> None:
        if self.watch.wait_after_each_part:
            super().synchronize()

    def load_medium(self, medium: Medium) -> None:
        with self.watch.part("load medium"):
            encoding = self.watch.times["encode"]  # [s]
            super().load_medium(medium)
            self._wait()
        self.watch.times["load medium"] -= self.watch.times["encode"] - encoding

    def load_sources(self, sources, design_wavelength: float) -> None:
        with self.watch.part("load sources"):
            super().load_sources(sources, design_wavelength)
            self._wait()

    def step(self, count: int = 1) -> None:
        self._chunk_start = time.perf_counter()  # [s]
        self._chunk_steps = count  # [-]
        super().step(count)

    def synchronize(self) -> None:
        super().synchronize()
        duration = time.perf_counter() - self._chunk_start  # [s]
        self.watch.times["step"] += duration
        condition = None
        if self.watch.watch_clocks:
            start = time.perf_counter()  # [s]
            condition = gpu_condition()
            self.watch.reading_time += time.perf_counter() - start
        self.watch.chunks.append((self._chunk_steps, duration, condition))

    def save_state(self):
        start = time.perf_counter()  # [s]
        state = super().save_state()
        self._wait()
        self.watch.save_times.append(time.perf_counter() - start)
        self.watch.times["save"] += self.watch.save_times[-1]
        return state


class TimedSimulation(Simulation):
    def __init__(self, watch: Stopwatch, calibration) -> None:
        super().__init__(calibration, TimedSolver)
        TimedSolver.watch = self.watch = watch

    def estimate(self, project: Project):
        with self.watch.part("estimate"):
            return super().estimate(project)

    def _free_checkpoints(self) -> None:
        with self.watch.part("free"):
            super()._free_checkpoints()

    def timed_precompute(self, project: Project) -> float:
        """Run it, with the times of its parts in ``watch``. Returns the whole time [s]."""
        watch = self.watch
        watch.restart()
        # the module, whose name in the package is that of its main function
        runs = sys.modules["wave_dojo.app.wavelength_runs"]
        timed_medium = SimpleNamespace(
            from_rasterized=watch.timed("medium", Medium.from_rasterized)
        )
        with (
            mock.patch.object(
                runs, "rasterize_several", watch.timed("rasterize", runs.rasterize_several)
            ),
            mock.patch.object(runs, "Medium", timed_medium),
            mock.patch.object(
                cuda_solver, "encode_materials", watch.timed("encode", cuda_solver.encode_materials)
            ),
        ):
            total = self.precompute(project).elapsed_time - watch.reading_time  # [s]
        watch.times["rest"] = total - sum(watch.times.values())
        return total


def print_table(rows: list[tuple[str, dict[str, float]]]) -> None:
    print(" " * 34 + "".join(f"{part:>13}" for part in (*PARTS, "all")))
    for label, times in rows:
        values = [times[part] for part in PARTS]
        print(f"{label:<34}" + "".join(f"{MS * value:13.2f}" for value in (*values, sum(values))))


def study_parts(sizes: list[int], scenes: list[str], runs: int) -> None:
    simulation_ = TimedSimulation(Stopwatch(), calibration())
    print(simulation_.calibration)
    watch = simulation_.watch
    rows = []
    for visible_cells in sizes:
        for name in scenes:
            project = example_project(name, visible_cells)
            waiting, normal, parts = [], [], defaultdict(list)
            simulation_.timed_precompute(project)  # the first on this grid
            for _ in range(runs):
                watch.wait_after_each_part = False
                normal.append(simulation_.timed_precompute(project))
                watch.wait_after_each_part = True
                waiting.append(simulation_.timed_precompute(project))
                for part in PARTS:
                    parts[part].append(watch.times[part])
            estimate = simulation_.result.estimate
            print(
                f"{name}, {visible_cells}², {estimate.total_steps} steps, "
                f"{estimate.checkpoint_plan.checkpoint_count} Checkpoints: estimated "
                f"{MS * estimate.precompute_time:.1f} ms, "
                f"measured {MS * statistics.median(normal):.1f} ({MS * min(normal):.1f} to "
                f"{MS * max(normal):.1f}), waiting after each part "
                f"{MS * statistics.median(waiting):.1f}"
            )
            print(
                "    last run, chunks [steps: µs per launch]: "
                + ", ".join(
                    f"{steps}: {1e6 * t / -(-steps // 6):.0f}" for steps, t, _ in watch.chunks
                )
            )
            rows.append(
                (f"{name} {visible_cells}²", {k: statistics.median(v) for k, v in parts.items()})
            )
            model = simulation_.calibration
            cells = estimate.cell_count  # [-]
            launch_times = model.launch_times(
                active_tiles_per_launch(
                    project.scene.enabled_sources, estimate.layout, estimate.total_steps
                )
            )  # [s]
            groups = {
                "Scene set-up": ("rasterize", "medium", "encode", "load medium", "load sources"),
                "stepping": ("step",),
                "saving": ("save",),
                "not estimated": ("free", "estimate", "rest"),
            }
            modelled = {
                "Scene set-up": model.scene_setup_time(cells),
                "stepping": launch_times.sum(),
                "saving": estimate.checkpoint_plan.checkpoint_count
                * model.checkpoint_save_time(cells),
                "not estimated": 0.0,
            }
            print(
                "    estimated → measured [ms]: "
                + ", ".join(
                    f"{group} {MS * modelled[group]:.1f} → "
                    f"{MS * sum(rows[-1][1][part] for part in group_parts):.1f}"
                    for group, group_parts in groups.items()
                )
            )
            ends = np.cumsum([steps for steps, _, _ in watch.chunks]) / 6
            starts = np.floor(np.concatenate([[0], ends[:-1]])).astype(int)
            chunk_model = [
                launch_times[a : math.ceil(b)].sum() for a, b in zip(starts, ends, strict=True)
            ]
            print(
                "    each chunk, measured − estimated [µs]: "
                + " ".join(
                    f"{1e6 * (measured - expected):.0f}"
                    for (_, measured, _), expected in zip(watch.chunks, chunk_model, strict=True)
                )
            )
    print("\nMedian of each part [ms]:")
    print_table(rows)
    simulation_.close()


# ============================================
# AFTER A PAUSE
# ============================================


def pause(simulation_: Simulation, project: Project, kind: str, duration: float) -> None:
    """Let some time [s] pass."""
    end = time.perf_counter() + duration  # [s]
    if kind == "sleep":
        time.sleep(duration)
    elif kind == "cpu-busy":
        values = np.ones(200_000)
        while time.perf_counter() < end:
            np.sin(values)
    elif kind == "gpu-busy":
        shape = (512, 512)
        medium = Medium(
            coefficient=np.pad(np.ones((510, 510)), 1),
            damping=np.zeros(shape),
            cell_size=1e-7,  # [m]
            intensity_time_constant=1e-14,  # [s]
        )
        source = Source(
            pose=Pose(x=25e-6, y=25e-6),
            amplitude=1.0,
            shape=PointSource(),
            time_signal=ContinuousWave.with_default_ramp(1e-6),
        )
        with CudaSolver(medium) as solver:
            solver.load_sources([source], 1e-6)
            while time.perf_counter() < end:
                solver.step(600)
                solver.synchronize()
                time.sleep(0.005)
    else:
        play(simulation_, project, end)


def play(simulation_: Simulation, project: Project, end: float) -> None:
    """Play the Precomputed run until a time [s]: 60 Frames per second at the default 5 Periods per
    second, each with a Field and an Intensity view of 800 × 800 pixels."""
    whole_scene = (0.0, 0.0, project.scene.width, project.scene.height)  # [m]
    colours = np.zeros((256, 4), dtype=np.uint8)
    steps_per_second = 5 * steps_per_period(project)  # [1/s]
    start = time.perf_counter()  # [s]
    frames, busy_time = 0, 0.0  # [-], [s]
    while (now := time.perf_counter()) < end:
        simulation_.seek(int((now - start) * steps_per_second) % simulation_.result.last_step)
        for quantity in (Quantity.FIELD, Quantity.INTENSITY):
            simulation_.waves.render(whole_scene, (800, 800), quantity, colours, (0.0, 1.0))
        busy_time += time.perf_counter() - now
        frames += 1
        time.sleep(max(0.0, start + frames / 60 - time.perf_counter()))
    print(
        f"        played {frames / (end - start):.0f} Frames per second, each computed in "
        f"{MS * busy_time / frames:.1f} ms"
    )


def study_pauses(
    sizes: list[int], scenes: list[str], runs: int, pauses: list[float], kinds: list[str]
) -> None:
    simulation_ = TimedSimulation(Stopwatch(), calibration())
    watch = simulation_.watch
    watch.watch_clocks = True
    generator = random.Random(0)
    for visible_cells in sizes:
        for name in scenes:
            project = example_project(name, visible_cells)
            conditions = [
                (kind, duration)
                for duration in pauses
                for kind in (kinds if duration > 0 else kinds[:1])
            ] * runs
            generator.shuffle(conditions)
            collected = defaultdict(list)
            print(f"\n{name}, {visible_cells}²")
            for kind, duration in conditions:
                # the same state before every pause: warm
                start = time.perf_counter()  # [s]
                while time.perf_counter() - start < 0.6:
                    simulation_.timed_precompute(project)
                pause(simulation_, project, kind, duration)
                before = gpu_condition()
                total = simulation_.timed_precompute(project)  # [s]
                collected[kind, duration].append((total, dict(watch.times)))
                clocks = [f"{MS * t / steps * 6:.3f} {after}" for steps, t, after in watch.chunks]
                print(
                    f"  {duration:5.1f} s {kind:<8} {MS * total:7.1f} ms, before {before}; ms per "
                    f"launch and clocks after each chunk: {'; '.join(clocks[:12])}"
                )
            print("\nMedian of each part [ms]:")
            rows = []
            for (kind, duration), results in sorted(collected.items(), key=lambda item: item[0]):
                medians = {
                    part: statistics.median(times[part] for _, times in results) for part in PARTS
                }
                totals = " ".join(f"{MS * total:.0f}" for total, _ in results)
                rows.append((f"{kind} {duration:g} s ({totals})", medians))
            print_table(rows)
    simulation_.close()


def calibration():
    """The speeds that decide how often a Checkpoint is saved. Measured here, not cached."""
    prepare_cuda_solver()
    start = time.perf_counter()  # [s]
    speeds = measure_machine(device_name())
    print(f"calibration: {time.perf_counter() - start:.2f} s")
    return speeds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", choices=["parts", "pauses"])
    parser.add_argument("--sizes", type=int, nargs="+", default=None)
    parser.add_argument("--runs", type=int, default=None)
    parser.add_argument("--scenes", nargs="+", default=None)
    parser.add_argument("--pauses", type=float, nargs="+", default=[0, 0.3, 1, 3, 10, 30])
    parser.add_argument(
        "--kinds",
        nargs="+",
        choices=["sleep", "cpu-busy", "gpu-busy", "playback"],
        default=["sleep"],
    )
    arguments = parser.parse_args()
    if arguments.study == "parts":
        study_parts(
            arguments.sizes or [1024, 2048],
            arguments.scenes or ["plano_convex_lens", "double_slit", "prism", "concave_mirror"],
            arguments.runs or 9,
        )
    else:
        study_pauses(
            arguments.sizes or [1024],
            arguments.scenes or ["plano_convex_lens"],
            arguments.runs or 4,
            arguments.pauses,
            arguments.kinds,
        )


if __name__ == "__main__":
    main()
