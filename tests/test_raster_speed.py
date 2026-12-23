"""Rasterization speed (WP1.11 acceptance): warm time in the worst case, the first call in a
fresh process, and the GIL left free for other threads.

Worst cases: a glass block over the whole visible Scene (WP1.4's worst case), and a rotated Lens and
a rotated Diffraction grating of 100 slits whose bounding boxes cover it (the most expensive inside
test, and the longest boundary). Padded grids of 2048² and 4096²,
all Edges absorbing. ``benchmarks/bench_raster.py`` reports the same Scenes in more detail.
"""

import math
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from wave_dojo.model import (
    BasicShape,
    DiffractionGrating,
    EdgeKind,
    Edges,
    Lens,
    LibraryMaterial,
    Pose,
    Rectangle,
    Scene,
)
from wave_dojo.raster import grid_layout, prepare_rasterizer, rasterize, rasterize_several

pytestmark = pytest.mark.performance

CELL_SIZE = 50e-9  # [m]
SPONGE_CELLS = 40  # [-] 4 wavelengths at 10 cells per wavelength
WARM_LIMITS = {2048: 0.2, 4096: 1.0}  # [s] WP1.11 acceptance
FIRST_CALL_EXTRA_LIMIT = 1.0  # [s] first call in a fresh process, Numba's cache present
GIL_STALL_LIMIT = 0.1  # [s] longest pause of another thread during a rasterize


def worst_case_scene(name: str, padded_cells: int) -> Scene:
    size = (padded_cells - 2 * SPONGE_CELLS) * CELL_SIZE  # [m] visible width and height
    centre = size / 2  # [m]
    glass = LibraryMaterial(name="N-BK7")
    if name == "block":
        element = BasicShape(
            pose=Pose(x=centre, y=centre),
            geometry=Rectangle(width=size, height=size),
            material=glass,
        )
    elif name == "grating":
        element = BasicShape(
            pose=Pose(x=centre, y=centre, angle=math.radians(30)),
            geometry=DiffractionGrating(
                spacing=0.016 * size, slit_width=0.008 * size, slit_count=100, thickness=1.2 * size
            ),
            material=glass,
        )
    else:
        element = Lens(
            pose=Pose(x=centre, y=centre, angle=math.radians(30)),
            radius_1=1.0 * size,
            radius_2=-1.0 * size,
            centre_thickness=1.2 * size,
            clear_aperture=1.6 * size,
            material=glass,
        )
    scene = Scene(
        width=size,
        height=size,
        cell_size=CELL_SIZE,
        design_wavelength=10 * CELL_SIZE,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=[element],
    )
    assert grid_layout(scene).padded_shape == (padded_cells, padded_cells)
    return scene


def warm_time(scene: Scene, repeats: int = 3, wavelengths: int = 1) -> float:
    """Median time [s] of rasterizing for this many lists of n [-] at once, after one call that
    loads the kernel."""
    index_lists = [None] * wavelengths
    rasterize_several(scene, index_lists)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        rasterize_several(scene, index_lists)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


@pytest.mark.parametrize("padded_cells", WARM_LIMITS)
@pytest.mark.parametrize("name", ["block", "lens", "grating"])
def test_worst_case_warm_time(name, padded_cells):
    assert warm_time(worst_case_scene(name, padded_cells)) < WARM_LIMITS[padded_cells]


@pytest.mark.parametrize("padded_cells", WARM_LIMITS)
@pytest.mark.parametrize("name", ["block", "lens", "grating"])
def test_three_wavelengths_keep_the_same_limit(name, padded_cells):
    """WP4.4a: one pass for all of them."""
    scene = worst_case_scene(name, padded_cells)
    one, three = (warm_time(scene, 5, wavelengths) for wavelengths in (1, 3))  # [s]
    print(f"{name} at {padded_cells}²: {1e3 * one:.0f} ms, for three {1e3 * three:.0f} ms")
    assert three < WARM_LIMITS[padded_cells]


FIRST_CALL_SCRIPT = """
import sys, time
sys.path.insert(0, sys.argv[1])
from test_raster_speed import worst_case_scene
scene = worst_case_scene("lens", 2048)
start = time.perf_counter()
from wave_dojo.raster import rasterize
rasterize(scene)
print(time.perf_counter() - start)
"""


def test_first_call_in_a_fresh_process_with_the_cache():
    """Importing Numba and loading the cached kernel costs under 1 s more than a warm call."""
    prepare_rasterizer()  # makes sure the cache holds the current kernel
    first_call = float(
        subprocess.run(
            [sys.executable, "-c", FIRST_CALL_SCRIPT, str(Path(__file__).parent)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()[-1]
    )  # [s]
    warm = warm_time(worst_case_scene("lens", 2048))  # [s]
    assert first_call - warm < FIRST_CALL_EXTRA_LIMIT


def test_other_threads_keep_running_during_a_rasterize():
    """The kernel releases the GIL, and the NumPy parts hold it only briefly."""
    scene = worst_case_scene("lens", 4096)
    rasterize(scene)
    stop = threading.Event()
    gaps = []  # [s]

    def tick():
        last = time.perf_counter()
        while not stop.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now

    ticker = threading.Thread(target=tick)
    ticker.start()
    time.sleep(0.05)
    rasterize(scene)
    stop.set()
    ticker.join()
    assert max(gaps) < GIL_STALL_LIMIT
