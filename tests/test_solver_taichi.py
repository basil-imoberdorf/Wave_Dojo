"""What concerns the TaichiSolver alone: its settings, and what can only be seen from inside it.

Everything that any solver has to do is tested through ``solver_class`` in the other files. This
one goes together with the TaichiSolver (WP3.6).
"""

from dataclasses import replace

import numpy as np
import pytest
from solver_checks import CELL_SIZE, random_medium, with_every_cell_active
from test_app_simulation import check_a_failed_precompute
from test_solver_active_region import WAVELENGTH, active_boxes, edge_scene

from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium, Quantity, SolverState
from wave_dojo.solver.active_region import CellBox
from wave_dojo.solver.taichi_solver import TaichiSolver, _render


def test_the_kernel_cache_on_disk_is_large_enough_for_many_grid_shapes(taichi_gpu):
    """At Taichi's own limit of 100 MiB it deletes kernels that are needed again (WP2.9)."""
    from taichi.lang import impl

    assert impl.current_cfg().offline_cache_max_size_of_files == 2**30  # [byte]


# ============================================
# THE ACTIVE REGION (WP1.12)
# ============================================


def test_a_state_far_from_full_leaves_the_rest_untouched(taichi_gpu):
    """The kernel really skips cells: garbage outside the box survives a step."""
    medium = Medium(
        coefficient=np.pad(np.ones((62, 62)), 1),
        damping=np.zeros((64, 64)),
        cell_size=CELL_SIZE,
        intensity_time_constant=4e-15,
    )
    with TaichiSolver(medium) as solver:
        solver._active_box = CellBox(30, 32, 30, 32)
        solver._intensity[10, 10] = 1.0
        solver.step(3)
        assert solver.get_state().intensity[10, 10] == 1.0


@pytest.mark.parametrize("periodic_x", [False, True])
@pytest.mark.parametrize("periodic_y", [False, True])
@pytest.mark.parametrize("one_sided", [False, True], ids=["two-sided", "one-sided"])
def test_the_box_is_the_one_the_estimate_is_compared_with(
    taichi_gpu, periodic_x, periodic_y, one_sided
):
    """At every step of the run in ``test_late_sources_and_periodic_axes_match_the_whole_grid``."""
    scene = edge_scene(periodic_x, periodic_y, one_sided)
    with TaichiSolver(Medium.from_rasterized(rasterize(scene), WAVELENGTH)) as solver:
        solver.load_sources(scene.sources, WAVELENGTH)
        for box in active_boxes(solver.medium, solver.sources, 200):
            solver.step(1)
            assert solver._active_box == box


def test_stepping_the_whole_grid_really_does(taichi_gpu):
    """The tests with ``step_whole_grid`` compare nothing if this solver doesn't take the −0.0 for
    a value."""
    medium = random_medium()
    field = np.zeros(medium.shape)  # [u]
    field[15:18, 5:8] = 1.0
    state = replace(SolverState.zeros(medium.shape), field=field)
    with TaichiSolver(medium) as solver:
        solver.set_state(state)
        assert solver._active_box == CellBox(15, 18, 5, 8)
        solver.set_state(with_every_cell_active(state))
        assert solver._active_box == CellBox.whole(medium.shape)


# ============================================
# COMPILING AND FAILING
# ============================================


def test_preparing_leaves_nothing_to_compile_for_the_first_frames(taichi_gpu):
    """Compiling holds the GIL, which stalls the GUI right after a Precompute (WP2.6)."""
    medium = Medium(
        coefficient=np.ones((37, 23)),  # a shape no other test uses
        damping=np.zeros((37, 23)),
        cell_size=CELL_SIZE,
        intensity_time_constant=1e-14,
    )
    view = (0.0, 0.0, 37 * CELL_SIZE, 23 * CELL_SIZE)  # [m]
    colormap = np.zeros((256, 4), dtype=np.uint8)
    with TaichiSolver(medium) as solver:
        solver.prepare_rendering()
        compiled = len(_render._primal.compiled_kernels)
        for _ in range(2):  # u^n is in the other buffer after a step
            for quantity in Quantity:
                solver.render(view, (20, 10), quantity, colormap, (-1.0, 1.0))
            solver.step(1)
        assert len(_render._primal.compiled_kernels) == compiled


def test_after_running_out_of_memory_the_next_precompute_works(taichi_gpu, monkeypatch):
    """``_allocate`` runs after the old fields are freed, so the solver has none left."""
    check_a_failed_precompute(TaichiSolver, monkeypatch, "_allocate")
