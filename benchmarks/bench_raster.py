"""Rasterization time: the Numba kernel against the NumPy reference (WP1.4, WP1.11, SPEC §3.2).

For each padded grid size (visible Scene plus a Sponge Layer of 40 cells at all four absorbing
Edges, 10 cells per wavelength) it rasterizes three Scenes:

- typical: the calibration Scene's layout (Lens, Curved Mirror, prism, absorbing stop),
- block: one glass rectangle over the whole visible Scene, the worst case of WP1.4,
- lens: one Lens whose bounding box covers the whole visible Scene, rotated by 30°. Its inside
  test is the most expensive, so this is the worst case for the kernel.

and reports, for the Numba kernel:
- first call in a fresh process without Numba's disk cache (compiling, Numba import included),
- first call in a fresh process with the cache (the normal case after the first run),
- warm time, median of several calls in one process, split into the visible Scene (kernel) and
  the Edges and Sponge Layer (NumPy), and the same for three wavelengths at once ("3 n"),
and the NumPy reference's warm time, with a check that both give identical arrays.

WP1.11 targets (warm, worst case): under 0.2 s at 2048² and under 1 s at 4096²; the first call
with the cache under 1 s more than the warm time.

Usage:
    uv run python benchmarks/bench_raster.py [--sizes 2048 4096] [--repeats 5] [--no-reference]

Arguments:
    --sizes         padded grid edge lengths in cells (int), default 2048 4096
    --repeats       warm calls per Scene (int), default 5
    --no-reference  skip the NumPy reference (it takes up to about 10 s per Scene at 4096²)
"""

import argparse
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np

from wave_dojo.model import (
    AbsorbingMaterial,
    BasicShape,
    CurvedMirror,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    Lens,
    LibraryMaterial,
    Polygon,
    Pose,
    Rectangle,
    Scene,
)
from wave_dojo.raster import grid_layout, rasterize, rasterize_reference, rasterize_several

CELL_SIZE = 50e-9  # [m]
DESIGN_WAVELENGTH = 10 * CELL_SIZE  # [m] 10 cells per wavelength, Sponge Layer 40 cells
SPONGE_CELLS = 40  # [-]
SCENE_NAMES = ("typical", "block", "lens")


def benchmark_scene(name: str, padded_cells: int) -> Scene:
    """One of the SCENE_NAMES on a padded grid of padded_cells × padded_cells."""
    size = (padded_cells - 2 * SPONGE_CELLS) * CELL_SIZE  # [m] visible width and height
    centre = size / 2  # [m]
    glass = LibraryMaterial(name="N-BK7")
    if name == "typical":
        elements = [
            Lens(
                pose=Pose(x=0.3 * size, y=centre),
                radius_1=0.5 * size,
                radius_2=-0.5 * size,
                centre_thickness=0.1 * size,
                clear_aperture=0.4 * size,
                material=glass,
            ),
            CurvedMirror(
                pose=Pose(x=0.9 * size, y=centre),
                radius=-0.8 * size,
                clear_aperture=0.5 * size,
                thickness=0.01 * size,
            ),
            BasicShape(
                pose=Pose(x=0.6 * size, y=0.2 * size, angle=0.3),
                geometry=Polygon(
                    vertices=[
                        (-0.08 * size, -0.06 * size),
                        (0.08 * size, -0.06 * size),
                        (0.0, 0.08 * size),
                    ]
                ),
                material=CustomIndexMaterial(refractive_index=1.6),
            ),
            BasicShape(
                pose=Pose(x=0.6 * size, y=0.8 * size),
                geometry=Rectangle(width=0.02 * size, height=0.2 * size),
                material=AbsorbingMaterial(damping=1e14),
            ),
        ]
    elif name == "block":
        elements = [
            BasicShape(
                pose=Pose(x=centre, y=centre),
                geometry=Rectangle(width=size, height=size),
                material=glass,
            )
        ]
    elif name == "lens":
        # a thick biconvex Lens larger than the Scene: its box covers every sample
        elements = [
            Lens(
                pose=Pose(x=centre, y=centre, angle=math.radians(30)),
                radius_1=1.0 * size,
                radius_2=-1.0 * size,
                centre_thickness=1.2 * size,
                clear_aperture=1.6 * size,
                material=glass,
            )
        ]
    else:
        raise ValueError(f"unknown Scene {name!r}")
    scene = Scene(
        width=size,
        height=size,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=elements,
    )
    assert grid_layout(scene).padded_shape == (padded_cells, padded_cells)
    return scene


def median_time(action, repeats: int) -> float:
    """Median wall-clock time [s] of an action."""
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        action()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def first_call_time(name: str, padded_cells: int, cache_dir: str | None) -> float:
    """Time [s] of the first rasterize call in a fresh Python process, Numba import included.

    cache_dir: Numba's cache folder for that process, or None for the default (the cache next
    to the sources, written by earlier runs)."""
    environment = dict(os.environ)
    if cache_dir is not None:
        environment["NUMBA_CACHE_DIR"] = cache_dir
    script = (
        "import sys, time\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from bench_raster import benchmark_scene\n"
        "from wave_dojo.raster import rasterize\n"
        "scene = benchmark_scene(sys.argv[2], int(sys.argv[3]))\n"
        "start = time.perf_counter()\n"
        "rasterize(scene)\n"
        "print(time.perf_counter() - start)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, os.path.dirname(__file__), name, str(padded_cells)],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    )
    return float(result.stdout.strip().splitlines()[-1])


def split_times(scene: Scene, repeats: int) -> tuple[float, float]:
    """Median times [s] of the visible Scene (kernel) and of the Edges (NumPy)."""
    module = sys.modules["wave_dojo.raster.rasterize"]
    layout = grid_layout(scene)
    tables = module._material_tables(scene, (None,))
    visible_times = []
    edge_times = []
    for _ in range(repeats):
        start = time.perf_counter()
        coefficients, reflective_mask, damping, _ = module._rasterize_visible(scene, layout, tables)
        middle = time.perf_counter()
        module._apply_edges(layout, coefficients, reflective_mask, damping, 1e15)
        visible_times.append(middle - start)
        edge_times.append(time.perf_counter() - middle)
    return statistics.median(visible_times), statistics.median(edge_times)


def identical(first, second) -> bool:
    return (
        np.array_equal(first.coefficient, second.coefficient)
        and np.array_equal(first.reflective_mask, second.reflective_mask)
        and np.array_equal(first.damping, second.damping)
        and first.overlaps == second.overlaps
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[2048, 4096])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--no-reference", action="store_true")
    arguments = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # the table prints ² and ×

    print("Rasterization, padded grid, all Edges absorbing. Times in s.")
    print(
        f"{'size':>6} {'Scene':>8} {'no cache':>9} {'cached':>7} {'warm':>6} {'3 n':>6} "
        f"{'kernel':>7} {'edges':>6} {'NumPy':>6} {'speed-up':>8} identical"
    )
    for padded_cells in arguments.sizes:
        for name in SCENE_NAMES:
            scene = benchmark_scene(name, padded_cells)
            rasterize(scene)  # compiles or loads the kernel in this process
            with tempfile.TemporaryDirectory() as empty_cache:
                no_cache = first_call_time(name, padded_cells, empty_cache)  # [s]
            cached = first_call_time(name, padded_cells, None)  # [s]
            warm = median_time(lambda scene=scene: rasterize(scene), arguments.repeats)  # [s]
            three = median_time(
                lambda scene=scene: rasterize_several(scene, (None, None, None)), arguments.repeats
            )  # [s] with three lists of n, one per wavelength
            kernel, edges = split_times(scene, arguments.repeats)  # [s]
            if arguments.no_reference:
                reference_text = f"{'-':>6} {'-':>8} {'-':>9}"
            else:
                reference = median_time(lambda scene=scene: rasterize_reference(scene), 1)
                same = identical(rasterize(scene), rasterize_reference(scene))
                reference_text = f"{reference:6.2f} {reference / warm:7.1f}× {same!s:>9}"
            print(
                f"{padded_cells:>5}² {name:>8} {no_cache:9.2f} {cached:7.2f} {warm:6.3f} "
                f"{three:6.3f} {kernel:7.3f} {edges:6.3f} {reference_text}",
                flush=True,
            )


if __name__ == "__main__":
    main()
