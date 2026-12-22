"""What concerns the CudaSolver alone (WP3.2): its compiled kernels, the driver's messages, its
memory, the tiles it skips, its CUDA context and its speed.

Everything that any solver has to do is tested through ``solver_class`` in the other files.
"""

import ctypes
import statistics
import time
from dataclasses import replace

import numpy as np
import pytest
from solver_checks import CELL_SIZE, random_medium, random_state, with_every_cell_active
from test_app_simulation import check_a_failed_precompute
from test_examples import EXAMPLES_FOLDER
from test_solver_throughput import full_medium, measured_rate

from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium, SolverState, cuda_driver, cuda_kernels
from wave_dojo.solver.active_region import CellBox
from wave_dojo.solver.cuda_driver import (
    CudaError,
    CudaUnavailableError,
    GpuArray,
    cuda_context,
    load_module,
)
from wave_dojo.solver.cuda_solver import CudaSolver

REQUIRED_CELL_UPDATES_PER_SECOND = 40e9  # [1/s] acceptance of WP3.2
LONGEST_MEDIUM_LOADING = 0.020  # [s] at 2048², acceptance of WP3.2


# ============================================
# THE COMPILED KERNELS
# ============================================


def test_the_compiled_kernels_belong_to_their_source():
    """The application runs wave_kernels.ptx, which is committed. Needs no compiler."""
    assert cuda_kernels.compiled_hash() == cuda_kernels.input_hash(), (
        "wave_kernels.cu, or a constant it uses, has changed since the kernels were compiled. "
        "Run: uv run python -m wave_dojo.solver.compile_kernels"
    )


def test_the_hash_covers_the_constants(monkeypatch):
    before = cuda_kernels.input_hash()
    monkeypatch.setattr(cuda_kernels, "LAPLACIAN_FAR_WEIGHT", -1.0 / 11.0)
    assert cuda_kernels.input_hash() != before


def test_another_grid_shape_loads_no_other_kernels(cuda_gpu):
    """The shape is an argument, so nothing is compiled for it."""
    with CudaSolver(random_medium()) as solver:
        kernels = solver._kernels
        solver.load_medium(random_medium((61, 107)))
        assert solver._kernels is kernels
        with CudaSolver(random_medium((30, 200))) as other:
            assert other._kernels is kernels


# ============================================
# FAILURES
# ============================================


def test_a_failed_call_is_named(cuda_gpu):
    with cuda_context(), pytest.raises(CudaError, match="cuMemAlloc.*out of memory") as failure:
        GpuArray(10**14)  # [byte]
    assert failure.value.name == "CUDA_ERROR_OUT_OF_MEMORY"
    with cuda_context(), pytest.raises(CudaError, match="cuModuleLoadData"):
        load_module("this is no PTX")


def test_without_a_driver_the_message_says_so(monkeypatch):
    def missing(name):
        raise OSError(f"could not find {name}")

    monkeypatch.setattr(ctypes, "CDLL", missing)
    with pytest.raises(CudaUnavailableError, match="NVIDIA graphics card.*no such driver"):
        cuda_driver._driver.__wrapped__()


def test_a_card_older_than_turing_is_refused():
    cuda_driver._check_compute_capability("GeForce RTX 2070 SUPER", (7, 5))
    cuda_driver._check_compute_capability("GeForce RTX 5090", (12, 0))
    with pytest.raises(
        CudaUnavailableError, match="The GeForce GTX 1080 in this computer is older"
    ):
        cuda_driver._check_compute_capability("GeForce GTX 1080", (6, 1))


def test_a_driver_too_old_for_the_kernels_is_named(monkeypatch):
    def refuse(name, *arguments):
        raise CudaError(name, "CUDA_ERROR_UNSUPPORTED_PTX_VERSION", "unsupported PTX version")

    monkeypatch.setattr(cuda_driver, "_call", refuse)
    with pytest.raises(CudaUnavailableError, match="driver on this computer is too old"):
        load_module("")


def test_after_running_out_of_memory_the_next_precompute_works(cuda_gpu, monkeypatch):
    """``_allocate`` runs after the old arrays are freed, so the solver has none left."""
    check_a_failed_precompute(CudaSolver, monkeypatch, "_allocate")


def test_a_solver_that_ran_out_of_memory_is_closed_and_holds_nothing(cuda_gpu, monkeypatch):
    solver = CudaSolver(random_medium())
    allocate, allocated = GpuArray.__init__, []

    def allocate_three(array, byte_count):
        if len(allocated) == 3:
            raise CudaError("cuMemAlloc_v2", "CUDA_ERROR_OUT_OF_MEMORY", "out of memory")
        allocate(array, byte_count)
        allocated.append(array)

    monkeypatch.setattr(GpuArray, "__init__", allocate_three)
    with pytest.raises(CudaError, match="out of memory"):
        solver.load_medium(random_medium((70, 70)))
    assert len(allocated) == 3 and all(array.address == 0 for array in allocated)
    with pytest.raises(RuntimeError, match="closed"):
        solver.step()


# ============================================
# THE ACTIVE REGION
# ============================================


def vacuum(shape: tuple[int, int]) -> Medium:
    """A box with reflective walls and nothing in it."""
    return Medium(
        coefficient=np.pad(np.ones((shape[0] - 2, shape[1] - 2)), 1),
        damping=np.zeros(shape),
        cell_size=CELL_SIZE,
        intensity_time_constant=4e-15,
    )


def test_tiles_outside_the_box_are_skipped(cuda_gpu):
    """Garbage there survives, while it would decay in a tile that is computed."""
    shape = (200, 300)
    intensity = np.zeros(shape)  # [u²]
    # tiles have an inner part of 40 × 72 cells. After 12 steps the box is 76 ≤ ix, iy < 126
    beside, inside = (130, 100), (125, 100)
    intensity[beside] = intensity[inside] = 1.0
    with CudaSolver(vacuum(shape)) as solver:
        solver.set_state(replace(SolverState.zeros(shape), intensity=intensity))
        solver._active_box = CellBox(100, 102, 100, 102)
        solver.step(9)  # one launch of 6 steps and one of 3: up to ix = 119, so tiles 2 (80 to 119)
        result = solver.get_state().intensity
        assert result[beside] == 1.0 and result[inside] == 1.0
        solver.step(3)  # now up to ix = 125, so tile 3 (120 to 159) too
        result = solver.get_state().intensity
        assert result[beside] < 1.0 and result[inside] < 1.0


def test_stepping_the_whole_grid_really_does(cuda_gpu):
    """The tests with ``step_whole_grid`` compare nothing if this solver doesn't take the −0.0 for
    a value."""
    medium = random_medium()
    field = np.zeros(medium.shape)  # [u]
    field[15:18, 5:8] = 1.0
    state = replace(SolverState.zeros(medium.shape), field=field)
    with CudaSolver(medium) as solver:
        solver.set_state(state)
        assert solver._active_box == CellBox(15, 18, 5, 8)
        solver.set_state(with_every_cell_active(state))
        assert solver._active_box == CellBox.whole(medium.shape)


# ============================================
# CONTEXTS AND THREADS
# ============================================


def current_context() -> int | None:
    context = ctypes.c_void_p()
    assert cuda_driver._driver().cuCtxGetCurrent(ctypes.byref(context)) == 0
    return context.value


def test_every_call_leaves_the_threads_own_context_as_it_was(cuda_gpu):
    """Also a call that fails."""
    before = current_context()
    with CudaSolver(random_medium()) as solver:
        assert current_context() == before
        solver.set_state(random_state(solver.medium))
        solver.step(7)
        with pytest.raises(ValueError, match="count"):
            solver.step(-1)
        assert current_context() == before
        with cuda_context():
            own = current_context()
            solver.get_state()
            assert own is not None and own != before and current_context() == own
    assert current_context() == before


# ============================================
# SPEED
# ============================================


@pytest.mark.performance
@pytest.mark.parametrize("name", ["plano_convex_lens", "plano_convex_lens_2048"])
def test_the_lens_examples_reach_40_g_cell_updates_per_second(cuda_gpu, name):
    """A visible Scene of 1024² and of 2048² cells, with its Source and the whole grid active: the
    Media that the prototype ran at 43 and 46 G cell-updates/s."""
    scene = load_project(EXAMPLES_FOLDER / f"{name}.json").scene
    medium = Medium.from_rasterized(rasterize(scene), scene.design_wavelength, scene.sources)
    rate = measured_rate(CudaSolver, medium, scene.sources, scene.design_wavelength)  # [1/s]
    assert rate >= REQUIRED_CELL_UPDATES_PER_SECOND


@pytest.mark.performance
def test_loading_a_medium_takes_under_20_ms_at_2048(cuda_gpu):
    medium = full_medium(2048, absorbing=True)
    with CudaSolver(medium) as solver:
        times = []  # [s]
        for _ in range(5):
            start = time.perf_counter()
            solver.load_medium(medium)
            solver.synchronize()
            times.append(time.perf_counter() - start)
    print(f"load_medium at 2048²: {[f'{1e3 * duration:.1f}' for duration in times]} ms")
    assert statistics.median(times) < LONGEST_MEDIUM_LOADING
