"""What concerns the CudaSolver alone (WP3.2, WP3.3): its compiled kernels, the driver's messages,
its memory and Checkpoints, the tiles it skips, its CUDA context and its speed.

Everything that any solver has to do is tested through ``solver_class`` in the other files.
"""

import ctypes
import statistics
import threading
import time
from dataclasses import replace

import numpy as np
import pytest
from solver_checks import CELL_SIZE, random_medium, random_state, with_every_cell_active
from test_app_simulation import check_a_failed_precompute, small_project
from test_examples import EXAMPLES_FOLDER
from test_solver_throughput import full_medium, measured_rate

from wave_dojo.app import Simulation, gpu_memory_estimate, solver_gpu_memory
from wave_dojo.app.estimates import active_tiles_per_launch
from wave_dojo.app.gpu_memory import MEMORY_BLOCK, whole_blocks
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import grid_layout, rasterize
from wave_dojo.solver import (
    Medium,
    Quantity,
    SolverGroup,
    SolverState,
    cuda_driver,
    cuda_kernels,
    cuda_solver,
)
from wave_dojo.solver.active_region import CellBox
from wave_dojo.solver.cuda_driver import (
    CudaError,
    CudaUnavailableError,
    GpuArray,
    cuda_context,
    load_module,
)
from wave_dojo.solver.cuda_solver import CudaSolver
from wave_dojo.solver.tile_sources import touched_tiles

REQUIRED_CELL_UPDATES_PER_SECOND = 40e9  # [1/s] acceptance of WP3.2
LONGEST_MEDIUM_LOADING = 0.020  # [s] at 2048², acceptance of WP3.2
DESIGN_WAVELENGTH = 550e-9  # [m]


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
# SAVED STATES AND GPU MEMORY (WP3.3)
# ============================================


def test_a_saved_state_keeps_its_active_region(cuda_gpu):
    """So nothing outside it is computed after loading, and nothing is left there from before."""
    medium = random_medium((200, 300))
    field = np.zeros(medium.shape)  # [u]
    field[100:103, 150:152] = 1.0
    small = replace(SolverState.zeros(medium.shape), field=field)
    with CudaSolver(medium) as solver:
        solver.set_state(small)
        solver.step(6)
        box = solver._active_box
        assert box == CellBox(88, 115, 138, 164)
        saved = solver.save_state()
        solver.step(12)
        expected = solver.get_state()
        solver.set_state(random_state(medium))  # fills both pairs of arrays
        solver.step(6)
        solver.set_state(saved)
        assert solver._active_box == box
        solver.step(12)
        assert solver.get_state().is_identical_to(expected)
        saved.free()


def test_a_state_saved_with_another_medium_is_refused(cuda_gpu):
    with CudaSolver(random_medium()) as solver:
        saved = solver.save_state()
        solver.load_medium(random_medium(seed=1))
        with pytest.raises(ValueError, match="another Medium"):
            solver.set_state(saved)
        saved.free()


def test_a_copy_beyond_the_end_is_refused(cuda_gpu):
    with cuda_context():
        small, large = GpuArray(8), GpuArray(16)
        try:
            for arguments in ((small, 16), (large, 8, 12), (small, 8, 0, 4)):
                with pytest.raises(ValueError, match="beyond the end"):
                    large.copy_from(*arguments)
        finally:
            small.free()
            large.free()


@pytest.fixture
def allocated(cuda_gpu, monkeypatch) -> dict[int, int]:
    """The GPU memory that is allocated during the test and not freed yet: address → [byte]."""
    sizes: dict[int, int] = {}
    allocate, free = GpuArray.__init__, GpuArray.free

    def counting_allocate(array, byte_count):
        allocate(array, byte_count)
        sizes[array.address] = byte_count

    def counting_free(array):
        sizes.pop(array.address, None)
        free(array)

    monkeypatch.setattr(GpuArray, "__init__", counting_allocate)
    monkeypatch.setattr(GpuArray, "free", counting_free)
    return sizes


def test_the_solver_takes_as_much_as_the_estimate_says(allocated):
    """The arrays of the grid exactly, and everything small in the block that is counted for it.
    That the GPU hands out blocks is measured in ``test_app_simulation.py`` (WP3.4)."""
    project = load_project(EXAMPLES_FOLDER / "double_slit.json")
    scene = project.scene
    medium = Medium.from_rasterized(rasterize(scene), scene.design_wavelength, scene.sources)
    with CudaSolver(medium) as solver:
        solver.load_sources(scene.sources, scene.design_wavelength)
        cells = medium.shape[0] * medium.shape[1]  # [-]
        sizes = sorted(allocated.values(), reverse=True)  # [byte]
        assert sizes[:6] == [4 * cells] * 5 + [2 * cells]
        small = sum(sizes[6:])  # [byte]
        assert small < MEMORY_BLOCK
        blocks = sum(whole_blocks(size) for size in sizes[:6]) + MEMORY_BLOCK  # [byte]
        source_cells = sum(source.cell_count for source in solver.sources)  # [-]
        assert solver_gpu_memory(medium.shape, source_cells) == blocks
        assert gpu_memory_estimate(scene) == blocks
        before = sum(sizes)
        saved = solver.save_state()
        assert sum(allocated.values()) - before == saved.nbytes == 12 * cells
        saved.free()
    assert allocated == {}


@pytest.mark.parametrize("name", ["double_slit", "concave_mirror"])
def test_the_estimate_counts_the_tiles_that_the_solver_launches(cuda_gpu, monkeypatch, name):
    """Launch by launch, from the Scene alone. The time estimate rests on it (WP3.4)."""
    launched = []

    def recording(box):
        tiles = touched_tiles(box)
        launched.append(tiles[2] * tiles[3])
        return tiles

    monkeypatch.setattr(cuda_solver, "touched_tiles", recording)
    scene = load_project(EXAMPLES_FOLDER / f"{name}.json").scene
    medium = Medium.from_rasterized(rasterize(scene), scene.design_wavelength, scene.sources)
    with CudaSolver(medium) as solver:
        solver.load_sources(scene.sources, scene.design_wavelength)
        solver.step(3000)
    counts = active_tiles_per_launch(scene, grid_layout(scene), 3000)
    assert len(launched) == counts.size == 500
    assert np.all(counts >= launched)
    assert counts.sum() <= 1.01 * sum(launched)


def test_a_saved_state_that_fails_leaves_no_memory_behind(allocated, monkeypatch):
    with CudaSolver(random_medium()) as solver:
        before = dict(allocated)
        with monkeypatch.context() as patch:

            def fail(*arguments, **named_arguments):
                raise CudaError("cuMemcpyDtoD_v2", "CUDA_ERROR_UNKNOWN", "unknown error")

            patch.setattr(GpuArray, "copy_from", fail)
            with pytest.raises(CudaError):
                solver.save_state()
        assert allocated == before


def draw_something(waves) -> None:
    """A small image and a short line."""
    medium = waves.medium
    left, bottom = medium.origin  # [m]
    right, top = (  # [m]
        low + cells * medium.cell_size
        for low, cells in zip(medium.origin, medium.shape, strict=True)
    )
    colormap = np.zeros((256, 4), dtype=np.uint8)
    waves.render((left, bottom, right, top), (50, 40), Quantity.FIELD, colormap, (-1.0, 1.0))
    waves.sample_line((left, bottom), (right, top), 30)


def test_a_group_with_fewer_waves_gives_the_memory_of_the_others_back(allocated):
    """From one to three waves and back (WP4.4a)."""
    media = [random_medium(seed=seed) for seed in range(3)]
    with SolverGroup(CudaSolver) as group:
        group.load(media[:1], [()], DESIGN_WAVELENGTH)
        draw_something(group)
        alone = sum(allocated.values())  # [byte]
        group.load(media, [()] * 3, DESIGN_WAVELENGTH)
        draw_something(group)
        group.save_state().free()
        assert sum(allocated.values()) > 2.5 * alone  # the image is there only once
        group.load(media[:1], [()], DESIGN_WAVELENGTH)
        draw_something(group)
        addresses = 2 * 8  # [byte] of the two other waves, kept for the next image
        assert sum(allocated.values()) == alone + addresses
    assert allocated == {}


def test_a_group_that_cant_be_loaded_or_saved_leaves_no_memory_behind(allocated, monkeypatch):
    """The memory runs out at the third solver, and at the second state."""
    media = [random_medium(seed=seed) for seed in range(3)]
    made = []

    def make_two(medium):
        if len(made) == 2:
            raise CudaError("cuMemAlloc_v2", "CUDA_ERROR_OUT_OF_MEMORY", "out of memory")
        made.append(CudaSolver(medium))
        return made[-1]

    group = SolverGroup(make_two)
    with pytest.raises(CudaError, match="out of memory"):
        group.load(media, [()] * 3, DESIGN_WAVELENGTH)
    assert len(made) == 2 and group.solvers == () and allocated == {}

    made.clear()
    group.load(media[:2], [()] * 2, DESIGN_WAVELENGTH)  # it can be used again
    before = dict(allocated)

    def fail():
        raise CudaError("cuMemAlloc_v2", "CUDA_ERROR_OUT_OF_MEMORY", "out of memory")

    monkeypatch.setattr(group.solvers[1], "save_state", fail)
    with pytest.raises(CudaError, match="out of memory"):
        group.save_state()
    assert allocated == before
    group.close()
    assert allocated == {}


def test_new_grids_and_cancelled_precomputes_leave_no_memory_behind(allocated):
    """20 of each. What is held afterwards is what the first one held, apart from the number of
    Checkpoints that a cancelled Precompute got to."""
    simulation = Simulation(memory_limit=lambda held: 10**7)  # [byte]
    projects = []
    for extra_cells in (0, 13):
        project = small_project(duration_steps=600)
        scene = project.scene
        larger = replace(scene, width=scene.width + extra_cells * scene.cell_size)
        projects.append(replace(project, scene=larger))

    def held() -> int:
        """GPU memory [byte] beside the Checkpoints, which take 12 bytes per cell."""
        cells_x, cells_y = simulation.solver.shape
        return sum(allocated.values()) - simulation.result.checkpoint_count * 12 * cells_x * cells_y

    after = []  # [byte]
    for index in range(20):
        assert simulation.precompute(projects[index % 2]).completed
        after.append((held(), len(allocated) - simulation.result.checkpoint_count))
    assert after == after[:2] * 10

    after.clear()
    for index in range(20):
        cancel = threading.Event()
        last_step = 60 * (index % 7)  # [-] also before the first step

        def progress(done, total, cancel=cancel, last_step=last_step):
            if done >= last_step:
                cancel.set()

        result = simulation.precompute(projects[0], cancel, progress)
        assert not result.completed
        after.append((held(), len(allocated) - result.checkpoint_count))
    assert after == after[:1] * 20
    simulation.close()
    assert allocated == {}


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
