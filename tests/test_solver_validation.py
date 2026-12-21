"""Validation tests V1 (plane-wave speed), V5 (energy) and V6 (determinism), SPEC §7 (WP1.5)."""

import math

import numpy as np
import pytest

from wave_dojo.model import (
    SPEED_OF_LIGHT,
    AbsorbingMaterial,
    BasicShape,
    Circle,
    CurvedMirror,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    Lens,
    Pose,
    Rectangle,
    ReflectiveMaterial,
    Scene,
)
from wave_dojo.raster import rasterize
from wave_dojo.solver import (
    COURANT_SQUARED,
    Medium,
    SolverState,
    discrete_angular_frequency,
    discrete_energy,
)
from wave_dojo.solver.taichi_solver import TaichiSolver

CELL_SIZE = 100e-9  # [m]
DESIGN_WAVELENGTH = 1e-6  # [m] 10 cells per vacuum wavelength
GLASS = CustomIndexMaterial(refractive_index=1.5)


def lens_scene(cells_x: int, cells_y: int, edges: Edges, extra_elements=()) -> Scene:
    """A biconvex glass Lens, a concave mirror and a glass block in a Scene of the given size."""
    return Scene(
        width=cells_x * CELL_SIZE,
        height=cells_y * CELL_SIZE,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=edges,
        optical_elements=[
            Lens(
                pose=Pose(x=0.35 * cells_x * CELL_SIZE, y=0.5 * cells_y * CELL_SIZE),
                radius_1=40 * CELL_SIZE,
                radius_2=-40 * CELL_SIZE,
                centre_thickness=14 * CELL_SIZE,
                clear_aperture=40 * CELL_SIZE,
                material=GLASS,
            ),
            CurvedMirror(
                pose=Pose(x=0.85 * cells_x * CELL_SIZE, y=0.5 * cells_y * CELL_SIZE),
                radius=-60 * CELL_SIZE,
                clear_aperture=40 * CELL_SIZE,
                thickness=3 * CELL_SIZE,
            ),
            BasicShape(
                pose=Pose(x=0.6 * cells_x * CELL_SIZE, y=0.2 * cells_y * CELL_SIZE, angle=0.4),
                geometry=Rectangle(width=20 * CELL_SIZE, height=10 * CELL_SIZE),
                material=CustomIndexMaterial(refractive_index=2.0),
            ),
            *extra_elements,
        ],
    )


def gaussian_state(medium: Medium, centre_cells, width_cells, shift_cells=0.0) -> SolverState:
    """A Gaussian bump u^n, with u^(n−1) the same bump shifted along −x (a moving bump)."""
    cells_x, cells_y = medium.shape
    ix, iy = np.meshgrid(np.arange(cells_x), np.arange(cells_y), indexing="ij")
    transparent = ~medium.reflective_mask

    def bump(offset_x: float) -> np.ndarray:
        distance_squared = (ix - centre_cells[0] + offset_x) ** 2 + (iy - centre_cells[1]) ** 2
        return np.exp(-distance_squared / (2 * width_cells**2)) * transparent

    return SolverState(
        step_number=0,
        field=bump(0.0),
        previous_field=bump(shift_cells),
        intensity=np.zeros(medium.shape),
    )


# ============================================
# V1: plane-wave speed
# ============================================


@pytest.mark.parametrize(
    ("cells_x", "cells_y", "modes_x", "modes_y", "refractive_index"),
    [
        pytest.param(200, 4, 20, 0, 1.0, id="along x, vacuum"),
        pytest.param(4, 200, 0, 20, 1.0, id="along y, vacuum"),
        pytest.param(200, 4, 20, 0, 1.5, id="along x, glass"),
        # near the diagonal the scheme is almost dispersion-free at Courant 0.95 (0.08% slow at
        # 10 cells per wavelength), so use 5 cells per wavelength to see the discrete speed
        pytest.param(100, 100, 14, 14, 1.0, id="diagonal, vacuum"),
    ],
)
def test_v1_plane_wave_travels_at_the_discrete_phase_velocity(
    taichi_gpu, cells_x, cells_y, modes_x, modes_y, refractive_index
):
    """A plane wave on a periodic grid, started with the *continuous* speed c₀/n, must travel at
    the scheme's own discrete phase velocity within 0.1% (SPEC §7 V1)."""
    shape = (cells_x, cells_y)
    medium = Medium(
        coefficient=np.full(shape, 1 / refractive_index**2),
        damping=np.zeros(shape),
        cell_size=CELL_SIZE,
        intensity_time_constant=1e-14,
    )
    wavevector_x = 2 * math.pi * modes_x / (cells_x * CELL_SIZE)  # [rad/m]
    wavevector_y = 2 * math.pi * modes_y / (cells_y * CELL_SIZE)  # [rad/m]
    wavenumber = math.hypot(wavevector_x, wavevector_y)  # [rad/m]
    time_step = medium.time_step  # [s]

    ix, iy = np.meshgrid(np.arange(cells_x), np.arange(cells_y), indexing="ij")
    phase = (wavevector_x * ix + wavevector_y * iy) * CELL_SIZE  # [rad]
    continuous_step_phase = math.sqrt(COURANT_SQUARED) / refractive_index * wavenumber * CELL_SIZE
    state = SolverState(
        step_number=0,
        field=np.cos(phase),  # cos(k·x − ωt) at t = 0
        previous_field=np.cos(phase + continuous_step_phase),  # at t = −Δt, continuous ω
        intensity=np.zeros(shape),
    )
    projection_kernel = np.exp(-1j * phase)

    steps_per_sample = 2  # phase advances < 1 rad between samples
    sample_count = 400  # about 50 Periods in vacuum
    sample_steps = np.arange(sample_count) * steps_per_sample
    measured_phase = np.empty(sample_count)  # [rad]
    with TaichiSolver(medium) as solver:
        solver.set_state(state)
        for sample in range(sample_count):
            if sample:
                solver.step(steps_per_sample)
            measured_phase[sample] = np.angle(np.sum(solver.get_state().field * projection_kernel))
    # cos(k·x − ωt) projects onto exp(−i k·x) with phase −ωt
    phase_per_step = -np.polyfit(sample_steps, np.unwrap(measured_phase), 1)[0]  # [rad]
    measured_velocity = phase_per_step / time_step / wavenumber  # [m/s]

    discrete_velocity = (
        discrete_angular_frequency(wavevector_x, wavevector_y, CELL_SIZE, refractive_index)
        / wavenumber
    )  # [m/s]
    continuous_velocity = SPEED_OF_LIGHT / refractive_index  # [m/s]
    print(
        f"V1: measured/discrete - 1 = {measured_velocity / discrete_velocity - 1:+.1e}, "
        f"discrete/continuous - 1 = {discrete_velocity / continuous_velocity - 1:+.1e}"
    )
    # the test can tell the discrete speed from the continuous one
    assert abs(discrete_velocity / continuous_velocity - 1) > 2e-3
    assert measured_velocity == pytest.approx(discrete_velocity, rel=1e-3)


# ============================================
# V5: energy
# ============================================


def test_v5_discrete_energy_drifts_less_than_1e_3_over_10000_steps(taichi_gpu):
    """Closed reflective box with a Lens, a mirror, a glass block and a reflective circle, no
    damping: the scheme's discrete energy stays within 10⁻³ (SPEC §7 V5)."""
    reflector = BasicShape(
        pose=Pose(x=60 * CELL_SIZE, y=180 * CELL_SIZE),
        geometry=Circle(radius=12 * CELL_SIZE),
        material=ReflectiveMaterial(),
    )
    scene = lens_scene(256, 256, Edges.uniform(EdgeKind.REFLECTIVE), [reflector])
    rasterized = rasterize(scene)
    assert not rasterized.damping.any()
    medium = Medium.from_rasterized(rasterized, DESIGN_WAVELENGTH)
    state = gaussian_state(medium, centre_cells=(40, 128), width_cells=3.0, shift_cells=0.5)
    step_coefficient = medium.step_coefficient()

    energies = []
    with TaichiSolver(medium) as solver:
        solver.set_state(state)
        for _ in range(10):
            solver.step(1000)
            current = solver.get_state()
            energies.append(
                discrete_energy(current.field, current.previous_field, step_coefficient)
            )
    initial_energy = discrete_energy(state.field, state.previous_field, step_coefficient)
    relative_drift = np.abs(np.array(energies) / initial_energy - 1)
    print(f"V5: max relative energy drift over 10,000 steps = {relative_drift.max():.2e}")
    assert relative_drift.max() < 1e-3


# ============================================
# V6: determinism
# ============================================


@pytest.fixture(scope="module")
def damped_medium() -> Medium:
    """A Scene with every Material kind, Sponge Layers and a reflective Edge."""
    absorber = BasicShape(
        pose=Pose(x=50 * CELL_SIZE, y=90 * CELL_SIZE),
        geometry=Circle(radius=8 * CELL_SIZE),
        material=AbsorbingMaterial(damping=2e14),
    )
    edges = Edges(
        left=EdgeKind.ABSORBING,
        right=EdgeKind.ABSORBING,
        bottom=EdgeKind.REFLECTIVE,
        top=EdgeKind.ABSORBING,
    )
    scene = lens_scene(160, 120, edges, [absorber])
    medium = Medium.from_rasterized(rasterize(scene), DESIGN_WAVELENGTH)
    assert medium.damping.any() and medium.reflective_mask.any()
    return medium


def test_v6_two_runs_from_the_same_checkpoint_are_bit_identical(taichi_gpu, damped_medium):
    checkpoint = gaussian_state(
        damped_medium, centre_cells=(70, 80), width_cells=3.0, shift_cells=0.5
    )
    with TaichiSolver(damped_medium) as solver:
        solver.set_state(checkpoint)
        solver.step(1000)
        first = solver.get_state()
        solver.set_state(checkpoint)
        solver.step(1000)
        second = solver.get_state()
    assert first.step_number == 1000
    assert np.abs(first.field).max() > 1e-3  # the wave is still there
    assert first.is_identical_to(second)


def test_v6_split_runs_and_a_fresh_solver_give_the_same_bits(taichi_gpu, damped_medium):
    """Stopping at an odd step, or taking a Checkpoint there, changes nothing (needed by WP1.8's
    seek). A new solver instance gives the same result too."""
    checkpoint = gaussian_state(
        damped_medium, centre_cells=(70, 80), width_cells=3.0, shift_cells=0.5
    )
    with TaichiSolver(damped_medium) as solver:
        solver.set_state(checkpoint)
        solver.step(1000)
        straight = solver.get_state()

        solver.set_state(checkpoint)
        solver.step(377)
        solver.step(623)
        split = solver.get_state()

        solver.set_state(checkpoint)
        solver.step(377)
        intermediate = solver.get_state()  # a Checkpoint at an odd step
        solver.set_state(intermediate)
        solver.step(623)
        resumed = solver.get_state()
    with TaichiSolver(damped_medium) as fresh_solver:
        fresh_solver.set_state(checkpoint)
        fresh_solver.step(1000)
        fresh = fresh_solver.get_state()
    assert straight.is_identical_to(split)
    assert straight.is_identical_to(resumed)
    assert straight.is_identical_to(fresh)
