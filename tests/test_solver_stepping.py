"""A solver against the NumPy reference step, state handling and sample_line (WP1.5), and the
Intensity every second step (WP1.13)."""

from dataclasses import replace

import numpy as np
import pytest
from solver_checks import CELL_SIZE, random_medium, random_state

from wave_dojo.solver import Medium, Quantity, SolverState, reference_step, updates_intensity


@pytest.fixture(scope="module")
def solver(solver_class):
    with solver_class(random_medium()) as module_solver:
        yield module_solver


# ============================================
# The time step against the reference
# ============================================


@pytest.mark.parametrize("start_step", [0, 1])
@pytest.mark.parametrize(
    ("absorbing", "sponge"), [(True, False), (False, True), (True, True), (False, False)]
)
def test_steps_match_the_numpy_reference(solver_class, start_step, absorbing, sponge):
    """Both Intensity parities, with and without an absorbing Material and the Sponge Layer."""
    medium = random_medium(absorbing=absorbing, sponge=sponge)
    state = random_state(medium, step_number=start_step)
    with solver_class(medium) as gpu_solver:
        gpu_solver.set_state(state)
        gpu_solver.step(7)  # [-] not a multiple of the 6 steps of a launch, and odd
        result = gpu_solver.get_state()

    field, previous_field, intensity = state.field, state.previous_field, state.intensity
    for step_number in range(state.step_number, state.step_number + 7):
        field, previous_field, intensity = reference_step(
            field,
            previous_field,
            intensity,
            medium.step_coefficient(),
            medium.half_damping(),
            medium.intensity_rate(),
            step_number=step_number,
        )
    scale = np.abs(field).max()  # [u]
    assert result.step_number == start_step + 7
    np.testing.assert_allclose(result.field, field, rtol=0, atol=1e-5 * scale)
    np.testing.assert_allclose(result.previous_field, previous_field, rtol=0, atol=1e-5 * scale)
    np.testing.assert_allclose(result.intensity, intensity, rtol=0, atol=1e-5 * intensity.max())


@pytest.mark.parametrize("start_step", [0, 1, 6, 9])
def test_only_steps_to_an_even_step_number_update_the_intensity(solver, start_step):
    """SPEC §3.6: I^(n+1) = I^n unless n + 1 is even, after any set_state."""
    state = random_state(solver.medium, step_number=start_step)
    solver.set_state(state)
    intensities = [state.intensity]
    for _ in range(4):
        solver.step(1)
        intensities.append(solver.get_state().intensity)
    for offset in range(4):
        changed = not np.array_equal(intensities[offset], intensities[offset + 1])
        assert changed == updates_intensity(start_step + offset)
        assert changed == ((start_step + offset + 1) % 2 == 0)


def test_an_absorbing_material_without_effect_changes_no_bit(solver_class):
    """A solver may leave out the absorbing Materials' d_m where there are none (WP1.13). Adding a
    d_m of 0 to the Sponge Layer's d has to give the same bits. σ = 10⁻³⁰ 1/s counts as an absorbing
    Material, but its d_m = σΔt/2 is 0 in float32."""
    without = random_medium(absorbing=False, sponge=True)
    with_material = replace(without, damping=np.full(without.shape, 1e-30))
    assert with_material.has_absorbing_material and not without.has_absorbing_material
    assert not with_material.material_half_damping().any()
    states = []
    for medium in (without, with_material):
        with solver_class(medium) as gpu_solver:
            gpu_solver.set_state(random_state(medium, step_number=3))
            gpu_solver.step(11)
            states.append(gpu_solver.get_state())
    assert states[0].is_identical_to(states[1])


def test_the_medium_s_half_damping_is_the_sum_the_kernel_computes():
    medium = random_medium(absorbing=True, sponge=True)
    sponge_x, sponge_y = medium.sponge_half_damping()
    material = medium.material_half_damping()
    expected = (sponge_x[:, None] + sponge_y[None, :]) + material
    assert expected.dtype == np.float32
    assert np.array_equal(medium.half_damping(), expected)
    cell_x = np.array([0, 3, 47, 20])
    cell_y = np.array([39, 0, 35, 12])
    assert np.array_equal(medium.half_damping_at(cell_x, cell_y), expected[cell_x, cell_y])
    total = medium.damping.astype(np.float64)
    total += medium.sponge_damping[0][:, None].astype(np.float64)
    total += medium.sponge_damping[1][None, :].astype(np.float64)
    np.testing.assert_allclose(medium.half_damping(), total * medium.time_step / 2, rtol=1e-6)


@pytest.mark.parametrize("wall", ["column", "diagonal"])
def test_a_reflective_layer_one_cell_thick_seals_exactly(solver_class, wall):
    """WP1.15 acceptance: nothing gets through a closed one-cell wall, along an axis or along
    the diagonal (the GPU twin of the NumPy test in test_solver_interface.py)."""
    cells = 48
    ix, iy = np.meshgrid(np.arange(cells), np.arange(cells), indexing="ij")
    if wall == "column":
        reflective = (ix == 10) | (ix == 30)  # two walls: the periodic grid is a ring
        inside = (ix > 10) & (ix < 30)
        centre = (20, 24)
    else:
        offset = (ix - iy) % cells  # [-] constant along a diagonal
        reflective = (offset == 0) | (offset == 24)
        inside = (offset > 0) & (offset < 24)
        centre = (30, 18)
    medium = Medium(
        coefficient=np.where(reflective, 0.0, 1.0),
        damping=np.zeros((cells, cells)),
        cell_size=CELL_SIZE,
        intensity_time_constant=4e-15,
    )
    bump = np.exp(-((ix - centre[0]) ** 2 + (iy - centre[1]) ** 2) / 4.0) * inside  # [u]
    with solver_class(medium) as wall_solver:
        wall_solver.set_state(
            SolverState(
                step_number=0, field=bump, previous_field=bump, intensity=np.zeros(bump.shape)
            )
        )
        wall_solver.step(400)
        state = wall_solver.get_state()
    assert np.abs(state.field[inside]).max() > 0.01  # the wave is still there
    assert np.all(state.field[~inside] == 0.0)
    assert np.all(state.intensity[~inside] == 0.0)


def test_reflective_cells_stay_exactly_zero(solver):
    solver.set_state(random_state(solver.medium))
    solver.step(25)
    state = solver.get_state()
    reflective = solver.medium.reflective_mask
    assert np.all(state.field[reflective] == 0.0)
    assert np.all(state.previous_field[reflective] == 0.0)


def test_set_state_rejects_a_field_in_reflective_cells(solver):
    state = random_state(solver.medium)
    field = state.field.copy()
    field[21, 15] = 1.0  # inside the reflective block
    bad = SolverState(
        step_number=0,
        field=field,
        previous_field=state.previous_field,
        intensity=state.intensity,
    )
    with pytest.raises(ValueError, match="reflective"):
        solver.set_state(bad)


def test_set_state_rejects_a_wrong_shape(solver):
    with pytest.raises(ValueError, match="shape"):
        solver.set_state(SolverState.zeros((10, 10)))


# ============================================
# State, step number and time
# ============================================


def test_get_state_returns_what_set_state_loaded(solver):
    state = random_state(solver.medium, step_number=123)
    solver.set_state(state)
    assert solver.get_state().is_identical_to(state)
    assert solver.step_number == 123


@pytest.mark.parametrize("start_step", [0, 7])
def test_a_saved_state_is_the_state_it_was_saved_at(solver, start_step):
    """It stays the same while the solver steps on, and can be loaded more than once."""
    solver.set_state(random_state(solver.medium, step_number=start_step))
    solver.step(5)  # into the middle of a launch, and u^n into the other pair of arrays
    expected = solver.get_state()
    saved = solver.save_state()
    solver.step(9)
    later = solver.get_state()
    for _ in range(2):
        solver.set_state(saved)
        assert solver.step_number == start_step + 5
        assert solver.get_state().is_identical_to(expected)
        solver.step(9)
        assert solver.get_state().is_identical_to(later)
    assert saved.step_number == start_step + 5
    assert saved.nbytes == 12 * solver.shape[0] * solver.shape[1]
    saved.free()
    saved.free()
    with pytest.raises(RuntimeError, match="freed"):
        solver.set_state(saved)
    assert solver.get_state().is_identical_to(later)  # it failed before it changed anything


def test_the_state_at_rest_can_be_saved(solver):
    solver.reset()
    saved = solver.save_state()
    solver.set_state(random_state(solver.medium, step_number=3))
    solver.set_state(saved)
    saved.free()
    assert solver.get_state().is_identical_to(SolverState.zeros(solver.shape))
    solver.step(8)
    assert not np.any(solver.get_state().field)


def test_step_number_and_time_advance(solver):
    solver.reset()
    assert solver.step_number == 0
    assert solver.get_state().is_identical_to(SolverState.zeros(solver.shape))
    solver.step(5)
    solver.step()
    assert solver.step_number == 6
    assert solver.time == pytest.approx(6 * solver.medium.time_step, rel=1e-15, abs=0)


def test_step_rejects_a_negative_count(solver):
    with pytest.raises(ValueError, match="count"):
        solver.step(-1)


def test_load_medium_resets_the_state_and_uses_the_new_values(solver_class):
    first = random_medium(seed=3)
    second = random_medium(seed=4)  # same shape: reuses the allocated fields
    third = random_medium(shape=(30, 20), seed=5)  # new shape: reallocates
    with solver_class(first) as gpu_solver:
        for medium in (second, third):
            gpu_solver.set_state(SolverState.zeros(gpu_solver.shape))
            gpu_solver.step(3)
            gpu_solver.load_medium(medium)
            assert gpu_solver.step_number == 0
            assert gpu_solver.shape == medium.shape
            state = random_state(medium)
            gpu_solver.set_state(state)
            gpu_solver.step(1)
            expected, _, _ = reference_step(
                state.field,
                state.previous_field,
                state.intensity,
                medium.step_coefficient(),
                medium.half_damping(),
                medium.intensity_rate(),
                step_number=state.step_number,
            )
            np.testing.assert_allclose(gpu_solver.get_state().field, expected, atol=1e-5)


def test_a_closed_solver_refuses_to_work(solver_class):
    gpu_solver = solver_class(random_medium(shape=(8, 8)))
    gpu_solver.close()
    with pytest.raises(RuntimeError, match="closed"):
        gpu_solver.step()
    gpu_solver.close()  # does nothing


# ============================================
# sample_line
# ============================================


def linear_state(medium: Medium) -> SolverState:
    """u = 1 + 2x + 3y and I = 5 − x + 4y with x, y in µm at cell centres (no reflective cells)."""
    cells_x, cells_y = medium.shape
    centre_x = medium.origin[0] + (np.arange(cells_x) + 0.5) * medium.cell_size  # [m]
    centre_y = medium.origin[1] + (np.arange(cells_y) + 0.5) * medium.cell_size  # [m]
    x, y = np.meshgrid(centre_x * 1e6, centre_y * 1e6, indexing="ij")  # [µm]
    return SolverState(
        step_number=0,
        field=1 + 2 * x + 3 * y,
        previous_field=np.zeros_like(x),
        intensity=5 - x + 4 * y,
    )


@pytest.fixture(scope="module")
def open_solver(solver_class):
    medium = Medium(
        coefficient=np.ones((40, 30)),
        damping=np.zeros((40, 30)),
        cell_size=CELL_SIZE,
        intensity_time_constant=1e-14,
        origin=(-5 * CELL_SIZE, -3 * CELL_SIZE),
    )
    with solver_class(medium) as module_solver:
        module_solver.set_state(linear_state(medium))
        yield module_solver


def test_sample_line_interpolates_linear_fields_exactly(open_solver):
    start = (-0.234e-6, 0.37e-6)  # [m] Scene coordinates, inside the cell-centre range
    end = (2.9e-6, 2.31e-6)  # [m]
    count = 17
    x = np.linspace(start[0], end[0], count) * 1e6  # [µm]
    y = np.linspace(start[1], end[1], count) * 1e6  # [µm]
    field = open_solver.sample_line(start, end, count)
    intensity = open_solver.sample_line(start, end, count, Quantity.INTENSITY)
    assert field.dtype == np.float32
    assert field.shape == (count,)
    np.testing.assert_allclose(field, 1 + 2 * x + 3 * y, atol=1e-5)
    np.testing.assert_allclose(intensity, 5 - x + 4 * y, atol=1e-5)


def test_sample_line_uses_the_nearest_centre_beyond_the_outermost_centres(open_solver):
    medium = open_solver.medium
    left_edge = medium.origin[0]  # [m] Scene x of the grid's left edge
    first_centre = left_edge + 0.5 * medium.cell_size  # [m]
    y = 1e-6  # [m]
    at_edge = open_solver.sample_line((left_edge, y), (left_edge, y), 1)
    at_centre = open_solver.sample_line((first_centre, y), (first_centre, y), 1)
    assert at_edge[0] == pytest.approx(at_centre[0], abs=1e-6)


def test_sample_line_rejects_points_outside_the_grid(open_solver):
    medium = open_solver.medium
    outside_x = medium.origin[0] - 0.1 * medium.cell_size  # [m]
    with pytest.raises(ValueError, match="outside"):
        open_solver.sample_line((outside_x, 0.0), (0.0, 0.0), 5)
    with pytest.raises(ValueError, match="sample_count"):
        open_solver.sample_line((0.0, 0.0), (1e-7, 0.0), 0)
