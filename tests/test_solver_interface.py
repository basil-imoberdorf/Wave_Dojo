"""Solver interface and scheme without a GPU: Medium, SolverState, time step, energy (WP1.5)."""

import math

import numpy as np
import pytest

from wave_dojo.model import (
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
    COURANT_SQUARED,
    Medium,
    SolverState,
    discrete_angular_frequency,
    discrete_energy,
    intensity_time_constant,
    reference_step,
    stable_time_step,
)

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
    expected = 0.95 * CELL_SIZE / (math.sqrt(2.0) * SPEED_OF_LIGHT)  # [s]
    assert stable_time_step(CELL_SIZE) == pytest.approx(expected, rel=1e-15)
    assert COURANT_SQUARED == pytest.approx((SPEED_OF_LIGHT * expected / CELL_SIZE) ** 2)
    assert uniform_medium().time_step == pytest.approx(expected, rel=1e-15)


def test_intensity_time_constant_is_two_periods():
    assert intensity_time_constant(DESIGN_WAVELENGTH) == pytest.approx(
        2 * DESIGN_WAVELENGTH / SPEED_OF_LIGHT
    )


def test_discrete_angular_frequency_tends_to_c_k_for_long_waves():
    wavenumber = 2 * math.pi / (1000 * CELL_SIZE)  # [rad/m] 1000 cells per wavelength
    omega = discrete_angular_frequency(wavenumber, 0.0, CELL_SIZE, refractive_index=1.5)
    assert omega == pytest.approx(SPEED_OF_LIGHT / 1.5 * wavenumber, rel=1e-5)


def test_discrete_waves_are_slower_along_the_axes_than_along_the_diagonal():
    wavenumber = 2 * math.pi / (10 * CELL_SIZE)  # [rad/m] 10 cells per wavelength
    along_axis = discrete_angular_frequency(wavenumber, 0.0, CELL_SIZE)  # [rad/s]
    diagonal_component = wavenumber / math.sqrt(2)  # [rad/m]
    diagonal = discrete_angular_frequency(diagonal_component, diagonal_component, CELL_SIZE)
    exact = SPEED_OF_LIGHT * wavenumber  # [rad/s]
    assert along_axis < diagonal < exact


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
    assert medium.intensity_rate() == pytest.approx(medium.time_step / 1e-14)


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
    assert medium.intensity_time_constant == pytest.approx(intensity_time_constant(1e-6))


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
    for _ in range(500):
        field, previous_field, intensity = reference_step(
            field, previous_field, intensity, step_coefficient, no_damping, 0.05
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
    for _ in range(50):
        field, previous_field, intensity = reference_step(
            field, previous_field, intensity, step_coefficient, half_damping, 0.05
        )
        energies.append(discrete_energy(field, previous_field, step_coefficient))
    assert np.all(np.diff(energies) < 0)
