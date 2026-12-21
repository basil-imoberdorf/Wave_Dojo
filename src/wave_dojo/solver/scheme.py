"""The discretization shared by every solver implementation (SPEC §3.3, §3.6).

Pure Python and NumPy, with no Taichi. It defines:

- the automatic time step Δt = 0.95 dx / (√2 c₀) and the Courant factor (c₀Δt/dx)²,
- the scheme's discrete dispersion relation, used by validation test V1,
- the scheme's conserved discrete energy, used by validation test V5,
- a plain NumPy reference implementation of one time step, used by tests to check the GPU kernel.

The time step, in grid units (C = c²Δt²/dx² per cell, d = σΔt/2 per cell, L the 5-point sum
of the four neighbours minus 4 u, every index wrapped periodically):

    u^(n+1) = (2 u^n − (1 − d) u^(n−1) + C L u^n) / (1 + d)  +  s^n
    I^(n+1) = I^n + (Δt / τ_I) ((u^(n+1))² − I^n)

which is SPEC §3.3's damped leapfrog divided by (1 + σΔt/2), and SPEC §3.6's Intensity. The
Source increment s^n = Δt² f^n / (1 + d) is computed by ``wave_dojo.solver.sources``.
"""

import math

import numpy as np

from wave_dojo.model import SPEED_OF_LIGHT

COURANT_NUMBER = 0.95  # [-] fraction of the 2D stability limit c₀Δt/dx ≤ 1/√2 (SPEC §3.3)
COURANT_SQUARED = COURANT_NUMBER**2 / 2  # [-] (c₀Δt/dx)² = 0.45125, multiplies 1/n² per cell
INTENSITY_TIME_CONSTANT_IN_PERIODS = 2.0  # [-] τ_I in Periods (SPEC §3.6)


def stable_time_step(cell_size: float) -> float:
    """The automatic time step Δt [s] for a cell size dx [m]: 95% of the vacuum stability limit."""
    return COURANT_NUMBER * cell_size / (math.sqrt(2.0) * SPEED_OF_LIGHT)


def intensity_time_constant(design_wavelength: float) -> float:
    """τ_I [s] of the Intensity moving average: 2 Periods at a vacuum Design Wavelength [m]."""
    return INTENSITY_TIME_CONSTANT_IN_PERIODS * design_wavelength / SPEED_OF_LIGHT


def discrete_angular_frequency(
    wavevector_x: float, wavevector_y: float, cell_size: float, refractive_index: float = 1.0
) -> float:
    """Angular frequency ω [rad/s] of a plane wave on the grid, from the scheme's dispersion
    relation sin²(ωΔt/2) = (cΔt/dx)² (sin²(k_x dx/2) + sin²(k_y dx/2)).

    Args:
        wavevector_x, wavevector_y: wavevector components k_x, k_y [rad/m].
        cell_size: dx [m].
        refractive_index: n [-] of the uniform medium, c = c₀/n.

    The phase velocity on the grid is ω/|k|, slightly below c (ADR 0003).
    """
    time_step = stable_time_step(cell_size)  # [s]
    courant_squared = COURANT_SQUARED / refractive_index**2  # [-]
    sine_sum = (
        math.sin(wavevector_x * cell_size / 2) ** 2 + math.sin(wavevector_y * cell_size / 2) ** 2
    )  # [-]
    return 2.0 / time_step * math.asin(math.sqrt(courant_squared * sine_sum))


def discrete_energy(
    field: np.ndarray, previous_field: np.ndarray, step_coefficient: np.ndarray
) -> float:
    """The scheme's discrete energy [u²] at time step n − 1/2, in float64.

        E = Σ_cells (u^n − u^(n−1))² / C  +  Σ_links (u^n_j − u^n_i)(u^(n−1)_j − u^(n−1)_i)

    The first sum runs over non-reflective cells (C > 0), the second over every pair of
    neighbouring cells, wrap-around included. Without damping and Sources the undamped leapfrog
    keeps E exactly constant (up to rounding), for any c² field. E is the physical energy
    ∫(u_t²/c² + |∇u|²) dA in grid units, positive below the stability limit.

    Args:
        field: u^n [u].
        previous_field: u^(n−1) [u].
        step_coefficient: C = c²Δt²/dx² [-] per cell, exactly as the solver uses it.
    """
    field = np.asarray(field, dtype=np.float64)
    previous_field = np.asarray(previous_field, dtype=np.float64)
    step_coefficient = np.asarray(step_coefficient, dtype=np.float64)
    transparent = step_coefficient > 0.0
    change = (field - previous_field)[transparent]  # [u]
    kinetic = np.sum(change**2 / step_coefficient[transparent])  # [u²]
    potential = 0.0  # [u²]
    for axis in (0, 1):
        field_difference = np.roll(field, -1, axis=axis) - field  # [u]
        previous_difference = np.roll(previous_field, -1, axis=axis) - previous_field  # [u]
        potential += np.sum(field_difference * previous_difference)
    return float(kinetic + potential)


def reference_step(
    field: np.ndarray,
    previous_field: np.ndarray,
    intensity: np.ndarray,
    step_coefficient: np.ndarray,
    half_damping: np.ndarray,
    intensity_rate: float,
    source_increment: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One time step in float64 NumPy: the reference the GPU kernel is tested against.

    Args:
        field: u^n [u].
        previous_field: u^(n−1) [u].
        intensity: I^n [u²].
        step_coefficient: C = c²Δt²/dx² [-] per cell.
        half_damping: d = σΔt/2 [-] per cell.
        intensity_rate: Δt/τ_I [-].
        source_increment: s^n = Δt² f^n / (1 + d) [u] per cell, added to u^(n+1) before the
            Intensity update (``sources.source_increment``). None: no Sources.

    Returns (u^(n+1), u^n, I^(n+1)), all float64.
    """
    field = np.asarray(field, dtype=np.float64)
    previous_field = np.asarray(previous_field, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    step_coefficient = np.asarray(step_coefficient, dtype=np.float64)
    half_damping = np.asarray(half_damping, dtype=np.float64)
    laplacian = (
        np.roll(field, 1, axis=0)
        + np.roll(field, -1, axis=0)
        + np.roll(field, 1, axis=1)
        + np.roll(field, -1, axis=1)
        - 4.0 * field
    )  # [u] in grid units (no 1/dx²)
    next_field = (
        2.0 * field - (1.0 - half_damping) * previous_field + step_coefficient * laplacian
    ) / (1.0 + half_damping)  # [u]
    if source_increment is not None:
        next_field = next_field + np.asarray(source_increment, dtype=np.float64)  # [u]
    next_intensity = intensity + intensity_rate * (next_field**2 - intensity)  # [u²]
    return next_field, field, next_intensity
