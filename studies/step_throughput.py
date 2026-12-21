"""Study: why the step kernel slowed down above about 3000², and what fixes it (WP1.16).

**How Taichi maps a loop onto the GPU.** ``for ix, iy in field`` over a dense field becomes a loop
over the linear cell index (iy runs fastest, so a row of cells shares one ix). Taichi cuts it into
blocks of 128 threads, but launches at most ``saturating_grid_dim`` blocks, 1280 by default on
this GPU (2 × 16 per streaming multiprocessor). On a larger grid every thread therefore jumps
ahead by 1280 × 128 = 163,840 cells, again and again, until it has crossed the whole grid. The
GPU runs only some of the blocks at a time (at most 1024 threads on each of 40 multiprocessors:
320 blocks), and starts the others when these have finished.

**The hypothesis.** The 320 running blocks cover 40,960 neighbouring cells: 40 rows at 1024², 20
at 2048², 10 at 4096². The stencil reaches two rows beyond that strip, and blocks drift apart as
they jump, so on large grids neighbour rows are no longer in the L2 cache (4 MiB) when they are
needed, and are read from DRAM again. With enough blocks no thread jumps: the running blocks
sweep once over the grid, and rows just read are still in the cache.

**The alternative** is TLB reach: a jumping thread touches memory pages all over the grid. The part
``access`` tells the two apart: a kernel that jumps just as far through the same five fields, but
reads no neighbour rows, slows down only if the TLB is the cause.

**Result** (RTX 2070 SUPER, 2026-12-22): row reuse is the cause. With Taichi's cap, 4096² reaches
this share of the speed at 2048²: 0.97 without neighbour reads, 0.98 with neighbours in the same
row, 0.87 with one row on each side, 0.80 with two, 0.69 with the full stencil. With a cap of
32,768 all of them reach 0.99–1.00, and the step kernel runs at 19.5 G cell-updates/s from 2048²
to 4416² (before: 17.3 and 10.2). Larger blocks and tiled fields recover only part of that, and
add nothing once the cap is raised; padded rows never matter.

**The catch.** Taichi reserves the state of a random number generator, 20 bytes, for each of
cap × ``max_block_dim`` threads, used or not. ``max_block_dim`` is 1024 by default, so a cap of
32,768 takes 640 MiB of GPU memory, and one of 400,000 takes 7.6 GiB: the fields are then paged to
the host and the step kernel runs 20 times slower. With ``max_block_dim`` = 128, the block size of
every loop of the solver, 32,768 blocks cost 80 MiB. ``ti.reset`` doesn't free this memory, so every
combination of a part and its settings runs in a process of its own.

Parts (each about a minute or less). **Run nothing else on the GPU meanwhile.** A rate marked * had
runs that differ by more than 10%: something disturbed it, so repeat it.
    sweep     throughput against grid size: bare 5-point stencil and the real step kernel with
              and without absorbing Material, with Taichi's cap and with the solver's
    profile   GPU time per launch of the real kernel, from Taichi's kernel profiler
    access    which neighbour reads cause the drop (row reuse against TLB reach)
    schedule  throughput of the real kernel against the cap
    blocks    threads per block (``ti.loop_config(block_dim=...)``)
    layout    the alternatives: tiled fields and padded rows
    costs     what a higher cap costs: tiny active regions, Frames, Probe lines
    memory    GPU memory that ``ti.init`` takes, from nvidia-smi (all processes, so ±50 MiB)

Usage:
    uv run python studies/step_throughput.py [sweep profile access schedule blocks layout costs
        memory] [--size-step 512]

Arguments:
    parts        which parts to run (str), default all
    --size-step  step between grid edge lengths in the sweep [cells] (int), default 512
"""

import argparse
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
import taichi as ti

from wave_dojo.solver import COURANT_SQUARED, Medium, Quantity, SolverState
from wave_dojo.solver.taichi_solver import (
    MAXIMUM_BLOCKS_PER_LAUNCH,
    THREADS_PER_BLOCK,
    TaichiSolver,
)

TAICHI_DEFAULT_CAP = 1280  # [-] blocks per launch on an RTX 2070 SUPER (40 multiprocessors)
TAICHI_DEFAULT_BLOCK = 1024  # [-] max_block_dim, threads
CELL_SIZE = 100e-9  # [m]
INTENSITY_TIME_CONSTANT = 6.7e-15  # [s]
TIMED_RUN_DURATION = 0.12  # [s] wall-clock time of one timed run
TIMED_RUNS = 3  # [-] the median counts
FAR_WEIGHT = -1.0 / 12.0  # [-] fourth-order Laplacian
NEAR_WEIGHT = 16.0 / 12.0  # [-]


class Rate(float):
    """Cell-updates per second [1/s]: the median of several runs, printed in G/s, with a * if
    the runs differ by more than 10%."""

    disturbed = False

    def __str__(self) -> str:
        return f"{self / 1e9:6.2f}{'*' if self.disturbed else ' '}"


def median_rate(run_steps, cell_count: int, warm_up: float = 0.1) -> Rate:
    """Median cell-updates per second [1/s] of run_steps(count), which must not return before
    the GPU has finished. warm_up [s] compiles the kernels and raises the GPU clocks."""
    run_steps(2)
    start = time.perf_counter()
    steps = 0
    while time.perf_counter() - start < warm_up:
        run_steps(20)
        steps += 20
    step_time = (time.perf_counter() - start) / steps  # [s]
    count = max(10, round(TIMED_RUN_DURATION / step_time / 2) * 2)  # [-] even
    rates = []
    for _ in range(TIMED_RUNS):
        start = time.perf_counter()
        run_steps(count)
        rates.append(count * cell_count / (time.perf_counter() - start))
    rate = Rate(statistics.median(rates))
    rate.disturbed = max(rates) > 1.1 * min(rates)
    return rate


# ============================================
# THE REAL SOLVER
# ============================================


def uniform_solver(cells: int, absorbing: bool = False) -> TaichiSolver:
    """The solver on cells × cells of vacuum with reflective outer rows, every cell active."""
    coefficient = np.ones((cells, cells), dtype=np.float32)
    coefficient[[0, -1], :] = 0.0
    coefficient[:, [0, -1]] = 0.0
    damping = np.zeros_like(coefficient)  # [1/s]
    if absorbing:
        damping[1:-1, -200:-1] = 1e14  # the kernel has no branch, so the values don't matter
    solver = TaichiSolver(
        Medium(
            coefficient=coefficient,
            damping=damping,
            cell_size=CELL_SIZE,
            intensity_time_constant=INTENSITY_TIME_CONSTANT,
        )
    )
    solver.set_state(every_cell_active(cells))
    return solver


def every_cell_active(cells: int) -> SolverState:
    """A state whose active region (WP1.12) is the whole grid: a tiny Intensity everywhere."""
    zeros = np.zeros((cells, cells), dtype=np.float32)
    return SolverState(
        step_number=0, field=zeros, previous_field=zeros, intensity=np.full_like(zeros, 1e-20)
    )


def solver_rate(cells: int, absorbing: bool = False) -> Rate:
    """Cell-updates per second [1/s] of the real step kernel, without Sources."""
    with uniform_solver(cells, absorbing) as solver:

        def run_steps(count: int) -> None:
            solver.step(count)
            solver.synchronize()

        return median_rate(run_steps, cells**2)


# ============================================
# PROTOTYPE KERNELS
# ============================================


def bare_stencil_rate(cells: int) -> Rate:
    """Cell-updates per second [1/s] of the 5-point leapfrog of ``bench_stencil.py`` (12 bytes)."""
    builder = ti.FieldsBuilder()
    first, second = ti.field(ti.f32), ti.field(ti.f32)
    for grid_field in (first, second):
        builder.dense(ti.ij, (cells, cells)).place(grid_field)
    tree = builder.finalize()

    @ti.kernel
    def step(field: ti.template(), previous: ti.template()):
        for ix, iy in ti.ndrange((1, cells - 1), (1, cells - 1)):
            centre = field[ix, iy]
            previous[ix, iy] = (
                2.0 * centre
                - previous[ix, iy]
                + 0.25
                * (
                    field[ix + 1, iy]
                    + field[ix - 1, iy]
                    + field[ix, iy + 1]
                    + field[ix, iy - 1]
                    - 4.0 * centre
                )
            )

    def run_steps(count: int) -> None:
        for _ in range(count // 2):
            step(first, second)
            step(second, first)
        ti.sync()

    rate = median_rate(run_steps, (cells - 2) ** 2)
    tree.destroy()
    return rate


def prototype_rate(
    cells: int,
    *,
    reach_x: int = 2,
    reach_y: int = 2,
    block_dim: int = 128,
    tile: int = 1,
    row_padding: int = 0,
) -> Rate:
    """Cell-updates per second [1/s] of a step that reads and writes the same five fields as the
    real kernel with damping and Intensity at every step (28 bytes per cell-update), with
    choices the real kernel doesn't have.

    Args:
        cells: grid edge length [cells].
        reach_x: neighbour rows read on each side, 0–2 [cells]. Neighbours along x are a whole
            row of memory apart.
        reach_y: neighbours read on each side within the row, 0–2 [cells].
        block_dim: threads per block [-].
        tile: edge of the square tiles the fields are stored in [cells]; 1 = plain rows.
        row_padding: extra cells at the end of every row [cells]. They are computed and counted.
    """
    shape = (cells, cells + row_padding)
    builder = ti.FieldsBuilder()
    fields = [ti.field(ti.f32) for _ in range(5)]
    for grid_field in fields:
        if tile == 1:
            builder.dense(ti.ij, shape).place(grid_field)
        else:
            tiles = (shape[0] // tile, shape[1] // tile)
            builder.dense(ti.ij, tiles).dense(ti.ij, (tile, tile)).place(grid_field)
    tree = builder.finalize()
    first, second, intensity, coefficient, damping = fields
    coefficient.fill(COURANT_SQUARED)

    @ti.kernel
    def step(field: ti.template(), previous: ti.template()):
        ti.loop_config(block_dim=block_dim)
        for ix, iy in field:
            cells_x, cells_y = field.shape
            centre = field[ix, iy]
            laplacian = -5.0 * centre
            for offset in ti.static(range(1, reach_x + 1)):
                weight = NEAR_WEIGHT if offset == 1 else FAR_WEIGHT
                east = (ix + offset) % cells_x
                west = (ix + cells_x - offset) % cells_x
                laplacian += weight * (field[east, iy] + field[west, iy])
            for offset in ti.static(range(1, reach_y + 1)):
                weight = NEAR_WEIGHT if offset == 1 else FAR_WEIGHT
                north = (iy + offset) % cells_y
                south = (iy + cells_y - offset) % cells_y
                laplacian += weight * (field[ix, north] + field[ix, south])
            half_damping = damping[ix, iy]
            value = (
                2.0 * centre
                - (1.0 - half_damping) * previous[ix, iy]
                + coefficient[ix, iy] * laplacian
            ) / (1.0 + half_damping)
            previous[ix, iy] = value
            intensity[ix, iy] += 0.06 * (value * value - intensity[ix, iy])

    def run_steps(count: int) -> None:
        for _ in range(count // 2):
            step(first, second)
            step(second, first)
        ti.sync()

    rate = median_rate(run_steps, shape[0] * shape[1])
    tree.destroy()
    return rate


# ============================================
# PARTS: each runs with one cap, in its own process, and prints its rows
# ============================================


def part_sweep(cap: int, size_step: int) -> None:
    print(f"  cap {cap}: bare 5-point stencil, step kernel, step kernel with absorbing Material")
    for cells in [*range(1024, 4097, size_step), 4416]:
        rates = (bare_stencil_rate(cells), solver_rate(cells), solver_rate(cells, absorbing=True))
        print(f"    {cells:>4}²: " + " ".join(map(str, rates)), flush=True)


def part_profile(cap: int) -> None:
    """The single records are used: the averages of ``ti.profiler.query_kernel_profiler_info``
    came out up to 20 times too long, while the records agree with the wall clock."""
    for cells in (1024, 2048, 4096):
        with uniform_solver(cells) as solver:
            solver.step(100)
            solver.synchronize()
            ti.profiler.clear_kernel_profiler_info()
            solver.step(200)
            solver.synchronize()
            profiler = ti.profiler.kernel_profiler._ti_kernel_profiler
            profiler._update_records()
            times = [
                record.kernel_time * 1e-3  # [s] ms → s
                for record in profiler._traced_records
                if "leapfrog" in record.name
            ]
        assert len(times) == 200
        gpu_time = statistics.mean(times)  # [s]
        print(
            f"  cap {cap:>6}, {cells}²: {statistics.mean(times[0::2]) * 1e6:5.0f}, "
            f"{statistics.mean(times[1::2]) * 1e6:5.0f}, {gpu_time * 1e6:5.0f} µs = "
            f"{cells**2 / gpu_time / 1e9:5.2f} G cell-updates/s",
            flush=True,
        )


def part_access(cap: int) -> None:
    for name, reach_x, reach_y in (
        ("no neighbours", 0, 0),
        ("±2 within the row", 0, 2),
        ("±1 row", 1, 0),
        ("±2 rows", 2, 0),
        ("full stencil", 2, 2),
    ):
        rates = [
            prototype_rate(cells, reach_x=reach_x, reach_y=reach_y)
            for cells in (1024, 2048, 3072, 4096)
        ]
        print(
            f"  cap {cap:>6}, {name:<18}: "
            + " ".join(map(str, rates))
            + f"  4096²/2048² = {rates[-1] / rates[1]:.2f}",
            flush=True,
        )


def part_schedule(cap: int) -> None:
    rates = [solver_rate(cells) for cells in (1024, 2048, 3072, 4096, 6144)]
    print(f"  cap {cap:>6}: " + " ".join(map(str, rates)), flush=True)


def part_blocks(cap: int) -> None:
    for block_dim in (64, 128, 256, 512, 1024):
        rates = [prototype_rate(cells, block_dim=block_dim) for cells in (1024, 2048, 4096)]
        print(
            f"  cap {cap:>6}, {block_dim:>4} threads per block: " + " ".join(map(str, rates)),
            flush=True,
        )


def part_layout(cap: int) -> None:
    for name, options in (
        ("plain rows", {}),
        ("rows padded by 64", {"row_padding": 64}),
        ("rows padded by 128", {"row_padding": 128}),
        ("8 × 8 tiles", {"tile": 8}),
        ("16 × 16 tiles", {"tile": 16}),
        ("16 × 16 tiles, 256 threads", {"tile": 16, "block_dim": 256}),
        ("32 × 32 tiles", {"tile": 32}),
    ):
        rates = [prototype_rate(cells, **options) for cells in (1024, 2048, 4096)]
        print(f"  cap {cap:>6}, {name:<26}: " + " ".join(map(str, rates)), flush=True)


def median_time(action, repeats: int = 30) -> float:
    """Median wall-clock time [s] of an action, after one untimed call."""
    action()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def tiny_region_step_time(solver: TaichiSolver) -> float:
    """Time per step [s] while the active region is at most 82 × 82 cells, from one bump."""
    cells = solver.shape[0]
    zeros = np.zeros((cells, cells), dtype=np.float32)
    bump = zeros.copy()
    bump[cells // 2, cells // 2] = 1.0
    state = SolverState(step_number=0, field=bump, previous_field=bump, intensity=zeros)
    times = []
    for _ in range(12):
        solver.set_state(state)
        solver.synchronize()
        start = time.perf_counter()
        solver.step(20)
        solver.synchronize()
        times.append((time.perf_counter() - start) / 20)
    return statistics.median(times[2:])


def part_costs(cap: int) -> None:
    step_times = []
    for cells in (64, 1024, 2048, 4096):
        with uniform_solver(cells) as solver:
            step_times.append(tiny_region_step_time(solver))
    table = np.zeros((256, 4), dtype=np.uint8)
    with uniform_solver(2048) as solver:
        width = 2048 * CELL_SIZE  # [m]
        view = (0.0, 0.0, width, width)
        square, screen = (
            median_time(
                lambda size=size: solver.render(view, size, Quantity.FIELD, table, (-1.0, 1.0))
            )
            for size in ((1024, 1024), (1920, 1080))
        )
        ends = (0.1 * width, 0.1 * width), (0.9 * width, 0.9 * width)
        line = median_time(lambda: solver.sample_line(*ends, 1000))
    print(
        f"  cap {cap:>6}: "
        + " ".join(f"{step_time * 1e6:4.0f}" for step_time in step_times)
        + f" µs; {square * 1e3:.2f}, {screen * 1e3:.2f} ms; {line * 1e3:.2f} ms",
        flush=True,
    )


def used_gpu_memory() -> int:
    """GPU memory in use by all processes [MiB], after a pause for the reading to settle."""
    time.sleep(0.6)
    program = shutil.which("nvidia-smi") or r"C:\Windows\System32\nvidia-smi.exe"
    query = [program, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()[0])


def part_memory(cap: int, max_block_dim: int) -> None:
    before = used_gpu_memory()
    start_taichi(cap, max_block_dim)
    ti.field(ti.f32, shape=()).fill(0.0)
    ti.sync()
    print(
        f"  cap {cap:>6}, max_block_dim {max_block_dim:>4}: {used_gpu_memory() - before:4} MiB, "
        f"random state {20 * cap * max_block_dim / 2**20:4.0f} MiB",
        flush=True,
    )


def start_taichi(cap: int, max_block_dim: int, kernel_profiler: bool = False) -> None:
    """Start Taichi with at most cap blocks per launch, of at most max_block_dim threads."""
    ti.init(
        arch=ti.cuda,
        default_fp=ti.f32,
        log_level=ti.ERROR,
        saturating_grid_dim=cap,
        max_block_dim=max_block_dim,
        kernel_profiler=kernel_profiler,
    )


BEFORE = (TAICHI_DEFAULT_CAP, THREADS_PER_BLOCK)  # (cap, max_block_dim)
AFTER = (MAXIMUM_BLOCKS_PER_LAUNCH, THREADS_PER_BLOCK)
LARGE_BLOCKS = tuple(
    (cap, TAICHI_DEFAULT_BLOCK) for cap in (TAICHI_DEFAULT_CAP, MAXIMUM_BLOCKS_PER_LAUNCH)
)
PARTS = {  # name: (function, settings (cap, max_block_dim) to run with, what its rows show)
    "sweep": (part_sweep, (BEFORE, AFTER), "G cell-updates/s against grid size"),
    "profile": (
        part_profile,
        (BEFORE, AFTER),
        "mean GPU time per launch: steps that leave the Intensity, steps that update it, both",
    ),
    "access": (
        part_access,
        (BEFORE, AFTER),
        "prototype (28 bytes per cell-update), G cell-updates/s at 1024², 2048², 3072², 4096²",
    ),
    "schedule": (
        part_schedule,
        tuple(
            (cap, THREADS_PER_BLOCK)  # 6144² has 294,912 blocks
            for cap in (TAICHI_DEFAULT_CAP, 5120, 16_384, 32_768, 65_536, 400_000)
        ),
        "step kernel, G cell-updates/s at 1024², 2048², 3072², 4096², 6144²",
    ),
    "blocks": (part_blocks, LARGE_BLOCKS, "prototype, G cell-updates/s at 1024², 2048², 4096²"),
    "layout": (part_layout, LARGE_BLOCKS, "prototype, G cell-updates/s at 1024², 2048², 4096²"),
    "costs": (
        part_costs,
        tuple((cap, THREADS_PER_BLOCK) for cap in (1280, 16_384, 32_768, 65_536, 200_000)),
        "time per step with a tiny active region at 64², 1024², 2048², 4096²; Frame of 1024² and "
        "1920 × 1080 pixels; Probe line",
    ),
    "memory": (
        part_memory,
        (*LARGE_BLOCKS, BEFORE, AFTER),
        "GPU memory ti.init takes, CUDA context included",
    ),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parts", nargs="*", help=f"parts to run, default all: {', '.join(PARTS)}")
    parser.add_argument("--size-step", type=int, default=512)
    parser.add_argument("--child", type=int, nargs=2, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if unknown := set(arguments.parts) - set(PARTS):
        parser.error(f"unknown parts: {', '.join(sorted(unknown))}")

    if arguments.child:  # one part with one cap and max_block_dim
        (name,) = arguments.parts
        cap, max_block_dim = arguments.child
        if name == "memory":
            part_memory(cap, max_block_dim)
            return
        start_taichi(cap, max_block_dim, kernel_profiler=name == "profile")
        options = {"size_step": arguments.size_step} if name == "sweep" else {}
        PARTS[name][0](cap, **options)
        return
    for name in arguments.parts or PARTS:
        _, settings, header = PARTS[name]
        start = time.perf_counter()
        print(f"=== {name} === {header}", flush=True)
        for cap, max_block_dim in settings:
            command = [sys.executable, "-W", "ignore", __file__, name]
            command += ["--child", str(cap), str(max_block_dim)]
            command += ["--size-step", str(arguments.size_step)]
            subprocess.run(command, check=True)
        print(f"    ({time.perf_counter() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
