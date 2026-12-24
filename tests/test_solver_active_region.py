"""The active region (WP1.12): stepping only the cells the wave can have reached gives the same
bits as stepping the whole grid, and the estimates count the tiles that hold them (WP3.4)."""

import hashlib
import math
from collections.abc import Sequence

import numpy as np
import pytest
from solver_checks import CELL_SIZE, random_medium, random_state, step_whole_grid
from test_examples import EXAMPLE_NAMES, EXAMPLES_FOLDER

from wave_dojo.app import Simulation, estimate_precompute
from wave_dojo.app.estimates import active_tiles_per_launch
from wave_dojo.model import (
    ContinuousWave,
    EdgeKind,
    Edges,
    GaussianBeam,
    LineSource,
    PointSource,
    Pose,
    Pulse,
    Scene,
    Source,
)
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import grid_layout, rasterize
from wave_dojo.solver import (
    GridSource,
    Medium,
    SolverState,
    reference_step,
    stable_time_step,
)
from wave_dojo.solver.active_region import (
    CellBox,
    SourceCells,
    advanced_box,
    closed_axes,
    grown_box,
    nonzero_box,
)
from wave_dojo.solver.cuda_kernels import STEPS_PER_LAUNCH
from wave_dojo.solver.tile_sources import tile_count, touched_tiles

WAVELENGTH = 1e-6  # [m] 10 cells
PERIOD = WAVELENGTH / 299_792_458.0  # [s]


# ============================================
# The box (pure Python)
# ============================================


def test_the_box_grows_two_cells_per_step_and_stops_at_a_closed_edge():
    box = CellBox(10, 11, 3, 5)
    assert grown_box(box, 1, (40, 30), (True, True)) == CellBox(8, 13, 1, 7)
    assert grown_box(box, 4, (40, 30), (True, True)) == CellBox(2, 19, 0, 13)


def test_a_box_that_passes_a_periodic_edge_covers_the_whole_axis():
    box = CellBox(10, 11, 3, 5)
    assert grown_box(box, 1, (40, 30), (True, False)) == CellBox(8, 13, 1, 7)
    assert grown_box(box, 2, (40, 30), (True, False)) == CellBox(6, 15, 0, 30)


def test_sources_join_the_box_at_their_first_step():
    shape, closed = (100, 100), (True, True)
    sources = [SourceCells(CellBox(50, 51, 50, 51), 3), SourceCells(CellBox(20, 22, 50, 51), 5)]
    assert advanced_box(None, 2, 1, sources, shape, closed) is None
    first = advanced_box(None, 3, 1, sources, shape, closed)
    assert first == CellBox(50, 51, 50, 51)
    second = advanced_box(first, 4, 1, sources, shape, closed)
    assert second == CellBox(48, 53, 48, 53)
    assert advanced_box(second, 5, 1, sources, shape, closed) == CellBox(20, 55, 46, 55)


def test_nonzero_box_finds_the_outermost_values_and_counts_negative_zero():
    arrays = [np.zeros((200, 150), dtype=np.float32) for _ in range(3)]
    assert nonzero_box(arrays) is None
    arrays[0][70, 20] = 1.0
    # the smallest number above 0 (a denormal), by its bits
    arrays[1].view(np.uint32)[199, 60] = 1
    arrays[2][90, 149] = -0.0
    assert nonzero_box(arrays) == CellBox(70, 200, 20, 150)


def test_the_box_holds_the_reference_step_s_values_on_every_kind_of_axis():
    """Growth against the NumPy scheme itself: from one cell, x closed and y periodic."""
    medium = random_medium()  # reflective outer rows along x only
    closed = closed_axes(medium.reflective_mask)
    assert closed == (True, False)
    field = np.zeros(medium.shape)
    field[5, 3] = 1.0
    state = (field, field, np.zeros(medium.shape))
    box = CellBox(5, 6, 3, 4)
    for step in range(12):
        state = reference_step(
            *state,
            medium.step_coefficient(),
            medium.half_damping(),
            medium.intensity_rate(),
            step_number=step,
        )
        box = advanced_box(box, step, 1, [], medium.shape, closed)
        occupied = np.argwhere((state[0] != 0) | (state[1] != 0) | (state[2] != 0))
        assert occupied[:, 0].min() >= box.x_start and occupied[:, 0].max() < box.x_stop
        assert occupied[:, 1].min() >= box.y_start and occupied[:, 1].max() < box.y_stop


# ============================================
# Same bits as stepping the whole grid
# ============================================


def localized_state(medium: Medium, seed: int) -> SolverState:
    """Random values in a few random blocks (one across y = 0), different for each array, with
    some −0.0 outside them."""
    generator = np.random.default_rng(seed)
    full = random_state(medium, step_number=17, seed=seed)
    cells_x, cells_y = medium.shape

    def keep(array):
        mask = np.zeros(medium.shape, dtype=bool)
        for _ in range(2):
            ix, iy = generator.integers(0, cells_x - 4), generator.integers(0, cells_y - 4)
            mask[ix : ix + 4, iy : iy + 3] = True
        result = np.where(mask, array, 0.0).astype(np.float32)
        result[generator.integers(0, cells_x), generator.integers(0, cells_y)] *= -0.0
        return result

    return SolverState(
        step_number=17,
        field=keep(full.field),
        previous_field=keep(full.previous_field),
        intensity=keep(full.intensity),
    )


def test_steps_from_arbitrary_states_match_the_whole_grid(solver_class):
    medium = random_medium((120, 100))
    with solver_class(medium) as solver:
        for seed in range(6):
            state = localized_state(medium, seed)
            for count in (1, 2, 5, 13, 60):
                solver.set_state(state)
                solver.step(count)
                result = solver.get_state()
                solver.set_state(state)
                step_whole_grid(solver, count)
                assert result.is_identical_to(solver.get_state()), f"seed {seed}, {count} steps"


def edge_scene(periodic_x: bool, periodic_y: bool, one_sided: bool = False) -> Scene:
    """90 × 70 cells with a late Pulse, a Line Source near a corner and a late Gaussian Beam."""

    def edges():
        kinds = {}
        if not periodic_x:
            kinds |= {"left": EdgeKind.ABSORBING, "right": EdgeKind.REFLECTIVE}
        else:
            kinds |= {"left": None, "right": None}
        if not periodic_y:
            kinds |= {"bottom": EdgeKind.REFLECTIVE, "top": EdgeKind.ABSORBING}
        else:
            kinds |= {"bottom": None, "top": None}
        return Edges(periodic_x=periodic_x, periodic_y=periodic_y, **kinds)

    return Scene(
        width=90 * CELL_SIZE,
        height=70 * CELL_SIZE,
        cell_size=CELL_SIZE,
        design_wavelength=WAVELENGTH,
        edges=edges(),
        sources=[
            Source(
                pose=Pose(x=70 * CELL_SIZE, y=60 * CELL_SIZE),
                amplitude=1.0,
                shape=PointSource(),
                time_signal=Pulse(envelope_width=0.3 * PERIOD),
                start_time=0.5 * PERIOD,
            ),
            Source(
                pose=Pose(x=1 * CELL_SIZE, y=3 * CELL_SIZE, angle=0.4),
                amplitude=0.5,
                shape=LineSource(length=20 * CELL_SIZE, one_sided=one_sided),
                time_signal=Pulse(envelope_width=0.3 * PERIOD),
                start_time=2 * PERIOD,
            ),
            Source(
                pose=Pose(x=45 * CELL_SIZE, y=35 * CELL_SIZE, angle=2.0),
                amplitude=0.5,
                shape=GaussianBeam(
                    waist=5 * CELL_SIZE, focus_distance=20 * CELL_SIZE, one_sided=one_sided
                ),
                time_signal=ContinuousWave.with_default_ramp(WAVELENGTH),
                start_time=5 * PERIOD,
            ),
        ],
    )


def active_boxes(medium: Medium, sources: Sequence[GridSource], step_count: int) -> list:
    """The active region after each step of a run from rest, one step at a time."""
    cells = [
        SourceCells(
            CellBox(
                int(source.cell_x.min()),
                int(source.cell_x.max()) + 1,
                int(source.cell_y.min()),
                int(source.cell_y.max()) + 1,
            ),
            source.active_steps()[0],
        )
        for source in sources
    ]
    closed = closed_axes(medium.reflective_mask)
    boxes = [None]
    for step in range(step_count):
        boxes.append(advanced_box(boxes[-1], step, 1, cells, medium.shape, closed))
    return boxes[1:]


@pytest.mark.parametrize("periodic_x", [False, True])
@pytest.mark.parametrize("periodic_y", [False, True])
@pytest.mark.parametrize("one_sided", [False, True], ids=["two-sided", "one-sided"])
def test_late_sources_and_periodic_axes_match_the_whole_grid(
    solver_class, periodic_x, periodic_y, one_sided
):
    scene = edge_scene(periodic_x, periodic_y, one_sided)
    layout = grid_layout(scene)
    counts = active_tiles_per_launch(scene.enabled_sources, layout, 200)
    with solver_class(Medium.from_rasterized(rasterize(scene), WAVELENGTH)) as solver:
        solver.load_sources(scene.sources, WAVELENGTH)
        checked = (1, 8, 9, 12, 20, 33, 40, 87, 100, 200)
        boxes = active_boxes(solver.medium, solver.sources, 200)
        states = []
        for step, box in enumerate(boxes, start=1):
            solver.step(1)
            if step in checked:
                state = solver.get_state()
                states.append(state)
                reached = nonzero_box((state.field, state.previous_field, state.intensity))
                assert reached is None or box.union(reached) == box, f"step {step}"
        solver.reset()
        for state in states:
            step_whole_grid(solver, state.step_number - solver.step_number)
            assert solver.get_state().is_identical_to(state), f"step {state.step_number}"
    assert np.abs(states[-1].field).max() > 0.1
    # the estimate counts the tiles of the same cells from the Scene alone, never fewer
    after_each_launch = [*boxes[STEPS_PER_LAUNCH - 1 :: STEPS_PER_LAUNCH], boxes[-1]]
    tiles = np.array(
        [0 if box is None else math.prod(touched_tiles(box)[2:]) for box in after_each_launch]
    )
    assert counts.size == tiles.size == 34
    assert np.all(counts >= tiles)
    assert counts.sum() <= 1.05 * tiles.sum()


@pytest.fixture(scope="module")
def simulation(solver_class):
    shared = Simulation(solver_factory=solver_class, memory_limit=lambda held: 2 * 10**9)  # [byte]
    yield shared
    shared.close()


def fingerprint(state: SolverState) -> tuple[int, bytes]:
    """The step and a hash of all bits. Three waves at six moments would take 2.4 GB of RAM."""
    bits = hashlib.blake2b()
    for values in (state.field, state.previous_field, state.intensity):
        bits.update(np.ascontiguousarray(values))
    return state.step_number, bits.digest()


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_precomputes_and_seeks_match_the_whole_grid(simulation, name):
    """WP1.12 acceptance: a straight whole-grid run against seeks after a Precompute."""
    project = load_project(EXAMPLES_FOLDER / f"{name}.json")
    result = simulation.precompute(project)
    interval = result.estimate.checkpoint_plan.interval
    targets = sorted({7, 150, interval - 1, interval, 3 * interval + 41, result.last_step})
    states = {}
    for target in reversed(targets):
        simulation.seek(target)
        states[target] = [fingerprint(solver.get_state()) for solver in simulation.waves.solvers]
    for number, with_whole_grid in enumerate(simulation.waves.solvers):  # one per wavelength
        with_whole_grid.reset()
        for target in targets:
            step_whole_grid(with_whole_grid, target - with_whole_grid.step_number)
            assert fingerprint(with_whole_grid.get_state()) == states[target][number], (
                f"step {target}"
            )


# ============================================
# The estimate
# ============================================


def test_the_estimate_waits_for_a_late_source_and_ends_at_the_whole_grid():
    scene = edge_scene(False, False)
    late = Scene(
        width=scene.width,
        height=scene.height,
        cell_size=scene.cell_size,
        design_wavelength=scene.design_wavelength,
        edges=scene.edges,
        sources=[scene.sources[2]],
    )
    layout = grid_layout(late)
    counts = active_tiles_per_launch(late.enabled_sources, layout, 1000)
    first_step = int(np.ceil(5 * PERIOD / stable_time_step(CELL_SIZE))) - 1  # [-]
    first = first_step // STEPS_PER_LAUNCH  # [-]
    assert np.all(counts[:first] == 0) and counts[first] > 0
    assert np.all(np.diff(counts) >= 0)
    assert counts[-1] == tile_count(layout.padded_shape)


def test_a_growing_region_costs_less_than_the_whole_grid():
    from test_app_estimates import CALIBRATION

    project = load_project(EXAMPLES_FOLDER / "plano_convex_lens.json")
    estimate = estimate_precompute(project, CALIBRATION)
    shape = estimate.layout.padded_shape
    counts = active_tiles_per_launch(
        project.scene.enabled_sources, estimate.layout, estimate.total_steps
    )
    assert counts.size == math.ceil(estimate.total_steps / STEPS_PER_LAUNCH)
    assert 0.3 * tile_count(shape) < counts.mean() < 0.95 * tile_count(shape)
    whole_grid_time = counts.size * CALIBRATION.launch_time(shape)  # [s]
    stepping_time = CALIBRATION.launch_times(counts).sum()  # [s]
    assert stepping_time < whole_grid_time
    assert estimate.precompute_time > stepping_time
