"""Solver interface and scheme without a GPU: Medium, SolverState, time step, energy (WP1.5)."""

import math

import numpy as np
import pytest

from wave_dojo.model import (
    MATERIAL_LIBRARY,
    SPEED_OF_LIGHT,
    BasicShape,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    Pose,
    Rectangle,
    Scene,
)
from wave_dojo.raster import rasterize
from wave_dojo.solver import (
    COURANT_NUMBER,
    COURANT_SQUARED,
    Medium,
    SolverState,
    discrete_angular_frequency,
    discrete_energy,
    index_on_grid,
    intensity_time_constant,
    reference_laplacian,
    reference_step,
    stable_time_step,
    stencil_symbol,
    stencil_symbol_slope,
)
from wave_dojo.solver.sources import grid_wavenumber

CELL_SIZE = 100e-9  # [m]
DESIGN_WAVELENGTH = 1e-6  # [m]


def uniform_medium(shape=(8, 6), coefficient=1.0, damping=0.0, **overrides) -> Medium:
    arguments = dict(
        coefficient=np.full(shape, coefficient),
        damping=np.full(shape, damping),
        cell_size=CELL_SIZE,
        intensity_time_constant=1e-14,
    )
    arguments.update(overrides)
    return Medium(**arguments)


# ============================================
# Time step and constants
# ============================================


def test_time_step_is_95_percent_of_the_vacuum_stability_limit():
    expected = 0.95 * math.sqrt(3 / 8) * CELL_SIZE / SPEED_OF_LIGHT  # [s] SPEC §3.3
    assert stable_time_step(CELL_SIZE) == pytest.approx(expected, rel=1e-15, abs=0)
    assert COURANT_NUMBER == pytest.approx(SPEED_OF_LIGHT * expected / CELL_SIZE, rel=1e-15)
    assert COURANT_SQUARED == pytest.approx((SPEED_OF_LIGHT * expected / CELL_SIZE) ** 2)
    assert uniform_medium().time_step == pytest.approx(expected, rel=1e-15, abs=0)


def test_the_stability_limit_is_the_largest_eigenvalue_of_the_laplacian():
    """Leapfrog is stable while C · max|symbol| ≤ 4. The checkerboard (s = 1 on both axes) is
    the Laplacian's largest eigenvalue, 4 · 2 g(1) = 32/3, so C ≤ 3/8 in vacuum."""
    shape = (8, 8)
    ix, iy = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    checkerboard = (-1.0) ** (ix + iy)
    no_reflective = np.zeros(shape, dtype=bool)
    eigenvalue = reference_laplacian(checkerboard, no_reflective) / checkerboard
    np.testing.assert_allclose(eigenvalue, -4 * 2 * stencil_symbol(1.0), rtol=1e-14)
    assert COURANT_SQUARED * 32 / 3 == pytest.approx(0.95**2 * 4)


@pytest.mark.parametrize(("modes_x", "modes_y"), [(1, 0), (3, 2), (5, 7), (8, 8)])
def test_plane_waves_are_eigenvectors_with_the_fourth_order_symbol(modes_x, modes_y):
    """L e^(ik·x) = −4 (g(s_x) + g(s_y)) e^(ik·x), g(s) = s + s²/3, s = sin²(k dx/2)."""
    cells = 16
    ix, iy = np.meshgrid(np.arange(cells), np.arange(cells), indexing="ij")
    wavevector_x = 2 * math.pi * modes_x / cells  # [rad per cell]
    wavevector_y = 2 * math.pi * modes_y / cells  # [rad per cell]
    wave = np.exp(1j * (wavevector_x * ix + wavevector_y * iy))
    no_reflective = np.zeros(wave.shape, dtype=bool)
    applied = reference_laplacian(wave.real, no_reflective) + 1j * reference_laplacian(
        wave.imag, no_reflective
    )
    expected_symbol = -4 * (
        stencil_symbol(math.sin(wavevector_x / 2) ** 2)
        + stencil_symbol(math.sin(wavevector_y / 2) ** 2)
    )
    np.testing.assert_allclose(applied, expected_symbol * wave, atol=1e-12)


def test_the_laplacian_is_fourth_order_accurate():
    """The symbol's relative error against −k² falls as k⁴: 16× per halving of k."""
    errors = []
    for wavenumber in (0.4, 0.2, 0.1):  # [rad per cell]
        symbol = 4 * stencil_symbol(math.sin(wavenumber / 2) ** 2)
        errors.append(abs(symbol / wavenumber**2 - 1))
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.02)
    assert errors[1] / errors[2] == pytest.approx(16, rel=0.01)
    # the slope g'(s) = 1 + 2s/3 is the derivative of g
    for s in (0.0, 0.3, 1.0):
        numerical = (stencil_symbol(s + 1e-6) - stencil_symbol(s - 1e-6)) / 2e-6
        assert stencil_symbol_slope(s) == pytest.approx(numerical, rel=1e-8)


def test_intensity_time_constant_is_two_periods():
    assert intensity_time_constant(DESIGN_WAVELENGTH) == pytest.approx(
        2 * DESIGN_WAVELENGTH / SPEED_OF_LIGHT, rel=1e-12, abs=0
    )


def test_discrete_angular_frequency_tends_to_c_k_for_long_waves():
    wavenumber = 2 * math.pi / (1000 * CELL_SIZE)  # [rad/m] 1000 cells per wavelength
    omega = discrete_angular_frequency(wavenumber, 0.0, CELL_SIZE, refractive_index=1.5)
    assert omega == pytest.approx(SPEED_OF_LIGHT / 1.5 * wavenumber, rel=1e-5)


def test_discrete_waves_are_nearly_isotropic_and_fast_in_vacuum():
    """The fourth-order Laplacian leaves mostly leapfrog's time error, which makes waves
    slightly too fast and is the same in every direction (ADR 0005). At 10 cells per wavelength
    the speed is 0.47% (along an axis) to 0.56% (diagonal) high."""
    wavenumber = 2 * math.pi / (10 * CELL_SIZE)  # [rad/m] 10 cells per wavelength
    along_axis = discrete_angular_frequency(wavenumber, 0.0, CELL_SIZE)  # [rad/s]
    diagonal_component = wavenumber / math.sqrt(2)  # [rad/m]
    diagonal = discrete_angular_frequency(diagonal_component, diagonal_component, CELL_SIZE)
    exact = SPEED_OF_LIGHT * wavenumber  # [rad/s]
    assert exact < along_axis < diagonal
    assert diagonal / exact - 1 < 6e-3
    assert (diagonal - along_axis) / exact < 1e-3


# ============================================
# Medium
# ============================================


def test_medium_rejects_a_coefficient_above_one():
    with pytest.raises(ValueError, match="faster than in vacuum"):
        uniform_medium(coefficient=1.01)


def test_medium_rejects_negative_damping_and_nan():
    with pytest.raises(ValueError, match="damping"):
        uniform_medium(damping=-1.0)
    coefficient = np.ones((4, 4))
    coefficient[1, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        uniform_medium(shape=(4, 4), coefficient=coefficient)


def test_medium_rejects_mismatched_shapes_and_bad_scalars():
    with pytest.raises(ValueError, match="shape"):
        uniform_medium(damping=np.zeros((3, 3)))
    with pytest.raises(ValueError, match="cell_size"):
        uniform_medium(cell_size=0.0)
    with pytest.raises(ValueError, match="intensity_time_constant"):
        uniform_medium(intensity_time_constant=-1.0)


def test_medium_arrays_are_read_only_float32_copies():
    coefficient = np.full((4, 4), 0.5)
    medium = uniform_medium(shape=(4, 4), coefficient=coefficient)
    coefficient[0, 0] = 0.25
    assert medium.coefficient.dtype == np.float32
    assert medium.coefficient[0, 0] == 0.5
    with pytest.raises(ValueError):
        medium.coefficient[0, 0] = 0.1


def test_medium_derived_fields_are_dimensionless_step_factors():
    damping = 1e14  # [1/s]
    medium = uniform_medium(coefficient=1 / 2.25, damping=damping)
    np.testing.assert_allclose(medium.step_coefficient(), COURANT_SQUARED / 2.25, rtol=1e-7)
    np.testing.assert_allclose(medium.half_damping(), damping * medium.time_step / 2, rtol=1e-7)
    # the Intensity is updated every second step, with twice the weight (SPEC §3.6)
    assert medium.intensity_rate() == pytest.approx(2 * medium.time_step / 1e-14)


def test_medium_from_rasterized_scene_places_the_origin_outside_the_sponge_layer():
    scene = Scene(
        width=60 * CELL_SIZE,
        height=40 * CELL_SIZE,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=Edges(
            left=EdgeKind.ABSORBING,
            right=EdgeKind.REFLECTIVE,
            bottom=EdgeKind.ABSORBING,
            top=EdgeKind.REFLECTIVE,
        ),
        optical_elements=[
            BasicShape(
                pose=Pose(x=30 * CELL_SIZE, y=20 * CELL_SIZE),
                geometry=Rectangle(width=10 * CELL_SIZE, height=10 * CELL_SIZE),
                material=CustomIndexMaterial(refractive_index=1.5),
            )
        ],
    )
    rasterized = rasterize(scene)
    medium = Medium.from_rasterized(rasterized, DESIGN_WAVELENGTH)
    sponge_cells = rasterized.layout.sponge_cells_left  # [-]
    assert sponge_cells == 40
    assert medium.origin == pytest.approx((-sponge_cells * CELL_SIZE, -sponge_cells * CELL_SIZE))
    assert medium.shape == rasterized.layout.padded_shape
    np.testing.assert_array_equal(medium.reflective_mask, rasterized.reflective_mask)
    assert medium.intensity_time_constant == pytest.approx(
        intensity_time_constant(1e-6), rel=1e-12, abs=0
    )


# ============================================
# SolverState
# ============================================


def test_solver_state_rejects_mismatched_shapes_and_negative_steps():
    zeros = np.zeros((4, 4))
    with pytest.raises(ValueError, match="shape"):
        SolverState(step_number=0, field=zeros, previous_field=np.zeros((4, 5)), intensity=zeros)
    with pytest.raises(ValueError, match="step_number"):
        SolverState(step_number=-1, field=zeros, previous_field=zeros, intensity=zeros)


def test_solver_state_uses_twelve_bytes_per_cell():
    assert SolverState.zeros((100, 30)).nbytes == 12 * 100 * 30


def test_bit_identity_distinguishes_negative_zero():
    state = SolverState.zeros((3, 3))
    other_field = state.field.copy()
    other_field[1, 1] = -0.0
    other = SolverState(
        step_number=0,
        field=other_field,
        previous_field=state.previous_field,
        intensity=state.intensity,
    )
    assert state.is_identical_to(SolverState.zeros((3, 3)))
    assert not state.is_identical_to(other)


# ============================================
# Reference step and discrete energy
# ============================================


def thin_reflective_layers(shape: tuple[int, int]) -> np.ndarray:
    """A reflective mask with layers one cell thick: a column, a row with a gap, a diagonal
    staircase (cells touching only at corners), a single cell and a 4-cell block."""
    reflective = np.zeros(shape, dtype=bool)
    reflective[10, 3:25] = True  # a column one cell thick
    reflective[15:35, 20] = True  # a row one cell thick
    reflective[22, 20] = False  # with a gap
    for index in range(12):
        reflective[20 + index, 2 + index] = True  # diagonal staircase
    reflective[5, 27] = True  # a single cell
    reflective[30:32, 25:27] = True  # a block
    return reflective


def operator_matrix(reflective: np.ndarray) -> np.ndarray:
    """L as a matrix on the transparent cells, from reference_laplacian applied to unit
    vectors."""
    transparent = np.flatnonzero(~reflective.ravel())
    matrix = np.empty((transparent.size, transparent.size))
    for column, cell in enumerate(transparent):
        unit = np.zeros(reflective.size)
        unit[cell] = 1.0
        matrix[:, column] = reference_laplacian(unit.reshape(reflective.shape), reflective).ravel()[
            transparent
        ]
    return matrix


def test_the_reflective_rule_keeps_the_laplacian_symmetric_and_stable():
    """Left-out ±2 neighbours (SPEC §3.3) leave L symmetric and negative definite, and its
    largest eigenvalue no larger than the checkerboard's 32/3, so the time step stays stable."""
    reflective = thin_reflective_layers((38, 30))
    matrix = operator_matrix(reflective)
    np.testing.assert_array_equal(matrix, matrix.T)
    eigenvalues = np.linalg.eigvalsh(matrix)
    assert eigenvalues.max() < 0.0
    assert eigenvalues.min() >= -32 / 3 - 1e-12
    # the rule really leaves neighbours out: without it L would not stay inside the walls
    assert not np.array_equal(
        matrix, operator_matrix(np.zeros_like(reflective))[np.ix_(*[~reflective.ravel()] * 2)]
    )


def test_a_reflective_layer_one_cell_thick_seals_exactly():
    """Waves on one side of a closed one-cell wall (a column and a diagonal staircase, both
    wrapped around the periodic grid) never reach the other side: exactly 0 there."""
    shape = (48, 48)
    for wall in ("column", "diagonal"):
        reflective = np.zeros(shape, dtype=bool)
        if wall == "column":
            reflective[[10, 30], :] = True  # two walls: the periodic grid is a ring
        else:
            for index in range(48):
                reflective[index, index] = True  # wraps around: a closed diagonal wall
                reflective[(index + 24) % 48, index] = True
        step_coefficient = np.where(reflective, 0.0, COURANT_SQUARED)  # [-]
        ix, iy = np.meshgrid(np.arange(48), np.arange(48), indexing="ij")
        if wall == "column":
            inside = (ix > 10) & (ix < 30)
            centre = (20, 24)
        else:
            offset = (ix - iy) % 48  # [-] constant along a diagonal, 0 and 24 on the walls
            inside = (offset > 0) & (offset < 24)
            centre = (30, 18)
        field = np.exp(-((ix - centre[0]) ** 2 + (iy - centre[1]) ** 2) / 4.0) * inside  # [u]
        previous_field = field.copy()
        intensity = np.zeros(shape)
        for step_number in range(400):
            field, previous_field, intensity = reference_step(
                field,
                previous_field,
                intensity,
                step_coefficient,
                np.zeros(shape),
                0.05,
                step_number=step_number,
            )
        assert np.abs(field[inside]).max() > 0.01  # the wave is still there
        assert np.all(field[~inside] == 0.0), wall


def test_reference_step_conserves_the_discrete_energy_with_thin_reflective_layers():
    generator = np.random.default_rng(3)
    shape = (38, 30)
    reflective = thin_reflective_layers(shape)
    step_coefficient = COURANT_SQUARED * generator.uniform(0.3, 1.0, shape) * ~reflective  # [-]
    field = generator.normal(size=shape) * ~reflective  # [u]
    previous_field = np.roll(field, 1, axis=0) * ~reflective
    intensity = np.zeros(shape)
    no_damping = np.zeros(shape)
    initial_energy = discrete_energy(field, previous_field, step_coefficient)
    for step_number in range(500):
        field, previous_field, intensity = reference_step(
            field,
            previous_field,
            intensity,
            step_coefficient,
            no_damping,
            0.05,
            step_number=step_number,
        )
    assert initial_energy > 0
    assert discrete_energy(field, previous_field, step_coefficient) == pytest.approx(
        initial_energy, rel=1e-10
    )


def test_reference_step_conserves_the_discrete_energy_without_damping():
    generator = np.random.default_rng(1)
    shape = (40, 30)
    step_coefficient = COURANT_SQUARED * generator.uniform(0.3, 1.0, shape)  # [-]
    step_coefficient[10:14, 5:25] = 0.0  # a reflective block
    field = generator.normal(size=shape) * (step_coefficient > 0)  # [u]
    previous_field = field.copy()
    intensity = np.zeros(shape)
    no_damping = np.zeros(shape)
    initial_energy = discrete_energy(field, previous_field, step_coefficient)
    for step_number in range(500):
        field, previous_field, intensity = reference_step(
            field,
            previous_field,
            intensity,
            step_coefficient,
            no_damping,
            0.05,
            step_number=step_number,
        )
    final_energy = discrete_energy(field, previous_field, step_coefficient)
    assert initial_energy > 0
    assert final_energy == pytest.approx(initial_energy, rel=1e-10)


def test_reference_step_loses_energy_with_damping():
    generator = np.random.default_rng(2)
    shape = (20, 20)
    step_coefficient = np.full(shape, COURANT_SQUARED)  # [-]
    field = generator.normal(size=shape)  # [u]
    previous_field = field.copy()
    intensity = np.zeros(shape)
    half_damping = np.full(shape, 0.05)  # [-]
    energies = [discrete_energy(field, previous_field, step_coefficient)]
    for step_number in range(50):
        field, previous_field, intensity = reference_step(
            field,
            previous_field,
            intensity,
            step_coefficient,
            half_damping,
            0.05,
            step_number=step_number,
        )
        energies.append(discrete_energy(field, previous_field, step_coefficient))
    assert np.all(np.diff(energies) < 0)


# ============================================
# The refractive index corrected for the grid (WP4.3)
# ============================================


def test_the_corrected_index_has_the_values_of_the_study():
    """N-SF11 for 630, 532 and 467 nm at 12 cells per 467 nm, as calculated in WP4.1."""
    cell_size = 467e-9 / 12  # [m]
    glass = MATERIAL_LIBRARY["N-SF11"]
    for wavelength, true, corrected in (
        (630e-9, 1.7789, 1.7777),
        (532e-9, 1.7948, 1.7924),
        (467e-9, 1.8127, 1.8085),
    ):
        index = glass.refractive_index(wavelength)  # [-]
        assert round(index, 4) == true
        assert round(index_on_grid(index, wavelength, cell_size), 4) == corrected


@pytest.mark.parametrize("cells", [0.5, 2.0, 2.6, 6.0, 10.0, 40.0])
def test_vacuum_needs_no_correction_on_any_grid(cells):
    assert index_on_grid(1.0, cells * CELL_SIZE, CELL_SIZE) == 1.0


@pytest.mark.parametrize(("refractive_index", "cells"), [(1.5, 9), (1.5, 10), (1.8, 12), (2.4, 16)])
def test_wavelengths_in_vacuum_and_glass_have_the_true_ratio_on_average(refractive_index, cells):
    """The wavenumbers come from the bisection that the Sources use, which knows nothing of the
    correction. Without it, the ratio is too large in every direction."""
    wavelength = cells * CELL_SIZE  # [m]
    omega = 2 * math.pi * SPEED_OF_LIGHT / wavelength  # [rad/s]
    directions = (np.arange(45) + 0.5) / 45 * math.pi / 4  # [rad]

    def errors(solver_index: float) -> np.ndarray:
        """Of the ratio of the wavelengths, for each direction [-]."""
        in_vacuum, in_glass = (
            np.array([grid_wavenumber(omega, angle, CELL_SIZE, index) for angle in directions])
            for index in (1.0, solver_index)
        )  # [rad/m]
        return in_glass / in_vacuum / refractive_index - 1

    uncorrected = errors(refractive_index)
    corrected = errors(index_on_grid(refractive_index, wavelength, CELL_SIZE))
    assert uncorrected.min() > 0
    assert abs(corrected.mean()) < 0.01 * uncorrected.mean()
    assert corrected[0] > 0 > corrected[-1]  # along an axis of the grid, and along a diagonal
    assert np.abs(corrected).max() < 0.6 * uncorrected.max()


def test_the_corrected_index_tends_to_the_true_one_with_the_fourth_power_of_the_cell_size():
    errors = [1.5 - index_on_grid(1.5, 1e-6, 1e-6 / cells) for cells in (20, 40, 80)]  # [-]
    assert errors[0] / errors[1] == pytest.approx(16, rel=0.05)
    assert errors[1] / errors[2] == pytest.approx(16, rel=0.05)


def test_the_corrected_index_stays_usable_on_a_grid_that_is_too_coarse():
    """Between 1 and n, and never falling with n, or a denser glass would bend light less. Below
    2.48 cells per wavelength there is no wave in vacuum either, and n stays as it is."""
    indices = np.concatenate([[1.0, 1.0 + 1e-15], np.linspace(1.001, 5.0, 400)])  # [-]
    for cells in (2.5, 3.0, 4.0, 6.0, 10.0):
        corrected = [index_on_grid(n, cells * CELL_SIZE, CELL_SIZE) for n in indices]
        assert np.all(np.diff(corrected) >= 0)
        assert np.all(np.array(corrected) >= 1.0) and np.all(corrected <= indices + 1e-14)
    for cells in (0.6, 1.0, 2.0, 2.4):
        assert index_on_grid(1.5, cells * CELL_SIZE, CELL_SIZE) == 1.5
