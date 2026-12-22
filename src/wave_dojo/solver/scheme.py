"""The discretization shared by every solver implementation (SPEC §3.3, §3.6; ADR 0005).

Pure Python and NumPy, with no Taichi. It defines:

- the fourth-order Laplacian: its weights, its symbol g(s) along one axis, and the rule at
  reflective cells,
- the automatic time step Δt = 0.95 √(3/8) dx / c₀ and the Courant number c₀Δt/dx,
- the scheme's discrete dispersion relation, used by validation test V1 and the Sources,
- the scheme's conserved discrete energy, used by validation test V5,
- a plain NumPy reference implementation of one time step, used by tests to check the GPU kernel.

The time step, in grid units (C = c²Δt²/dx² per cell, d = σΔt/2 per cell, L the Laplacian
below without the 1/dx², every index wrapped periodically):

    u^(n+1) = (2 u^n − (1 − d) u^(n−1) + C L u^n) / (1 + d)  +  s^n
    I^(n+1) = I^n + (2Δt / τ_I) ((u^(n+1))² − I^n)   if n + 1 is even, otherwise I^(n+1) = I^n

which is SPEC §3.3's damped leapfrog divided by (1 + σΔt/2), and SPEC §3.6's Intensity. The
Source increment s^n = Δt² f^n / (1 + d) is computed by ``wave_dojo.solver.sources``.

**The Intensity is updated every second step** (WP1.13), with twice the weight, which saves
8 of 28 bytes on every other cell-update. τ_I = 2 Periods spans about 34 steps at the default
resolution, so the moving average barely changes: its mean is the same, and only its ripple at
twice the wave frequency (±4% of a Continuous Wave's mean) is sampled half as often.

**The Laplacian** takes the weights (−1, 16, −30, 16, −1) / 12 over the cells at offsets −2 … +2
along each axis. On a plane wave it multiplies by −4 (g(s_x) + g(s_y)) with s = sin²(k dx / 2)
and g(s) = s + s²/3, so the dispersion relation is sin²(ωΔt/2) = C Σ_axes g(s).

**Reflective cells** (C = 0) hold u = 0. A ±2 neighbour is left out wherever the ±1 neighbour
between them is reflective, so a layer one cell thick does not leak. The coupling between two
cells two apart is then present for both or for neither, so L stays symmetric and the discrete
energy is still conserved. Every surviving ±2 link joins two cells that are already joined
through the transparent cell between them, so the stencil seals exactly what the 5-point stencil
would. Each left-out link has weight −1/12, so leaving it out cannot raise L's largest
eigenvalue above the checkerboard's 32/3, and the Courant limit √(3/8) still holds.
"""

import math
from collections.abc import Iterable
from itertools import pairwise

import numpy as np

from wave_dojo.model import SPEED_OF_LIGHT, ContinuousWave, Source

LAPLACIAN_CENTRE_WEIGHT = -30.0 / 12.0  # [-] per axis, times u at the cell itself
LAPLACIAN_NEAR_WEIGHT = 16.0 / 12.0  # [-] times u at offset ±1
LAPLACIAN_FAR_WEIGHT = -1.0 / 12.0  # [-] times u at offset ±2, left out behind a reflective cell
STABILITY_FRACTION = 0.95  # [-] of the 2D stability limit (SPEC §3.3)
COURANT_LIMIT = math.sqrt(3.0 / 8.0)  # [-] c₀Δt/dx ≤ √(4 / (32/3)): checkerboard eigenvalue 32/3
COURANT_NUMBER = STABILITY_FRACTION * COURANT_LIMIT  # [-] c₀Δt/dx = 0.5818
COURANT_SQUARED = COURANT_NUMBER**2  # [-] (c₀Δt/dx)² = 0.33844, multiplies 1/n² per cell
INTENSITY_TIME_CONSTANT_IN_PERIODS = 2.0  # [-] τ_I in Periods (SPEC §3.6)
INTENSITY_TIME_CONSTANT_IN_BEATS = 4.0  # [-] τ_I in beat periods, where wavelengths differ
LONGEST_INTENSITY_TIME_CONSTANT_IN_PERIODS = 10.0  # [-] upper limit of that
INTENSITY_UPDATE_INTERVAL = 2  # [-] steps between Intensity updates (SPEC §3.6)


def stencil_symbol(half_angle_sine_squared):
    """g(s) [-] = s + s²/3: the Laplacian along one axis multiplies a plane wave by −4 g(s)/dx²,
    with s = sin²(k dx/2). Works on floats and arrays."""
    return half_angle_sine_squared + half_angle_sine_squared**2 / 3.0


def stencil_symbol_slope(half_angle_sine_squared):
    """dg/ds [-] = 1 + 2s/3. Works on floats and arrays."""
    return 1.0 + 2.0 * half_angle_sine_squared / 3.0


def stable_time_step(cell_size: float) -> float:
    """The automatic time step Δt [s] for a cell size dx [m]: 95% of the vacuum stability limit."""
    return COURANT_NUMBER * cell_size / SPEED_OF_LIGHT


def intensity_time_constant(design_wavelength: float, sources: Iterable[Source] = ()) -> float:
    """τ_I [s] of the Intensity moving average (SPEC §3.6).

    2 Periods at the vacuum Design Wavelength [m], unless Continuous Waves of different wavelengths
    beat: u² then swings by up to 100% of its mean with the beat period T_b = 1/|f₁ − f₂|, and the
    average lets 1/√(1 + (2π τ_I / T_b)²) of that through. So τ_I is 4 T_b, but between 2 and 10
    Periods. 4 T_b leaves ±4%, as much as 2 Periods leave of a single wave's own ripple, whose
    period is half a Period. The upper limit keeps the view following changes: slower beats (T_b
    above 2.5 Periods) are averaged less and less, and stay visible as what they are.

    With three or more wavelengths the slowest beat counts. Pulses and Wave Packets don't, because
    they meet other waves only for a moment, and a longer average would only dim them.
    """
    shortest = INTENSITY_TIME_CONSTANT_IN_PERIODS * design_wavelength / SPEED_OF_LIGHT  # [s]
    frequencies = sorted(
        {
            SPEED_OF_LIGHT / source.emitted_wavelength(design_wavelength)
            for source in sources
            if isinstance(source.time_signal, ContinuousWave)
        }
    )  # [Hz]
    if len(frequencies) < 2:
        return shortest
    slowest_beat = 1.0 / min(higher - lower for lower, higher in pairwise(frequencies))  # [s] T_b
    longest = LONGEST_INTENSITY_TIME_CONSTANT_IN_PERIODS * design_wavelength / SPEED_OF_LIGHT  # [s]
    return max(shortest, min(INTENSITY_TIME_CONSTANT_IN_BEATS * slowest_beat, longest))


def updates_intensity(step_number: int) -> bool:
    """Whether the step from n = step_number to n + 1 updates the Intensity: when n + 1 is even
    (SPEC §3.6). So I^n includes u^n at every even n."""
    return (step_number + 1) % INTENSITY_UPDATE_INTERVAL == 0


def discrete_angular_frequency(
    wavevector_x: float, wavevector_y: float, cell_size: float, refractive_index: float = 1.0
) -> float:
    """Angular frequency ω [rad/s] of a plane wave on the grid, from the scheme's dispersion
    relation sin²(ωΔt/2) = (cΔt/dx)² (g(s_x) + g(s_y)), s_i = sin²(k_i dx/2).

    Args:
        wavevector_x, wavevector_y: wavevector components k_x, k_y [rad/m].
        cell_size: dx [m].
        refractive_index: n [-] of the uniform medium, c = c₀/n.

    The phase velocity on the grid is ω/|k|. With the fourth-order Laplacian it is slightly
    above c in vacuum (leapfrog's time error) and can be either side of c in glass.
    """
    time_step = stable_time_step(cell_size)  # [s]
    courant_squared = COURANT_SQUARED / refractive_index**2  # [-]
    symbol_sum = stencil_symbol(math.sin(wavevector_x * cell_size / 2) ** 2) + stencil_symbol(
        math.sin(wavevector_y * cell_size / 2) ** 2
    )  # [-]
    return 2.0 / time_step * math.asin(math.sqrt(courant_squared * symbol_sum))


def reference_laplacian(field: np.ndarray, reflective: np.ndarray) -> np.ndarray:
    """L u [u] in grid units (no 1/dx²) in float64, every index wrapped periodically, with the
    ±2 neighbour left out wherever the ±1 neighbour is reflective (module docstring).

    Args:
        field: u [u].
        reflective: bool mask of the reflective cells (C = 0).
    """
    field = np.asarray(field, dtype=np.float64)
    reflective = np.asarray(reflective, dtype=bool)
    result = 2.0 * LAPLACIAN_CENTRE_WEIGHT * field  # [u] x and y share the centre
    for axis in (0, 1):
        for direction in (1, -1):
            # np.roll(a, −o)[i] = a[i + o]
            near = np.roll(field, -direction, axis=axis)  # [u] at offset ±1
            far = np.roll(field, -2 * direction, axis=axis)  # [u] at offset ±2
            near_reflective = np.roll(reflective, -direction, axis=axis)
            result += LAPLACIAN_NEAR_WEIGHT * near + LAPLACIAN_FAR_WEIGHT * np.where(
                near_reflective, 0.0, far
            )
    return result


def discrete_energy(
    field: np.ndarray, previous_field: np.ndarray, step_coefficient: np.ndarray
) -> float:
    """The scheme's discrete energy [u²] at time step n − 1/2, in float64.

        E = Σ_cells (u^n − u^(n−1))² / C  +  Σ_cells u^n (−L u^(n−1))

    The first sum runs over non-reflective cells (C > 0). L is the Laplacian exactly as the
    solver applies it, the rule at reflective cells included. Without damping and Sources the
    undamped leapfrog keeps E exactly constant (up to rounding), for any c² field, because L is
    symmetric. E is the physical energy ∫(u_t²/c² + |∇u|²) dA in grid units, positive below the
    stability limit.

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
    potential = -np.sum(field * reference_laplacian(previous_field, ~transparent))  # [u²]
    return float(kinetic + potential)


def reference_step(
    field: np.ndarray,
    previous_field: np.ndarray,
    intensity: np.ndarray,
    step_coefficient: np.ndarray,
    half_damping: np.ndarray,
    intensity_rate: float,
    source_increment: np.ndarray | None = None,
    *,
    step_number: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One time step in float64 NumPy: the reference the GPU kernel is tested against.

    Args:
        field: u^n [u].
        previous_field: u^(n−1) [u].
        intensity: I^n [u²].
        step_coefficient: C = c²Δt²/dx² [-] per cell. C = 0 marks a reflective cell.
        half_damping: d = σΔt/2 [-] per cell.
        intensity_rate: 2Δt/τ_I [-], the weight of u² at each Intensity update
            (``Medium.intensity_rate``).
        source_increment: s^n = Δt² f^n / (1 + d) [u] per cell, added to u^(n+1) before the
            Intensity update (``sources.source_increment``). None: no Sources.
        step_number: n [-]. The Intensity is updated only when n + 1 is even
            (``updates_intensity``).

    Returns (u^(n+1), u^n, I^(n+1)), all float64.
    """
    field = np.asarray(field, dtype=np.float64)
    previous_field = np.asarray(previous_field, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    step_coefficient = np.asarray(step_coefficient, dtype=np.float64)
    half_damping = np.asarray(half_damping, dtype=np.float64)
    laplacian = reference_laplacian(field, step_coefficient == 0.0)  # [u] grid units
    next_field = (
        2.0 * field - (1.0 - half_damping) * previous_field + step_coefficient * laplacian
    ) / (1.0 + half_damping)  # [u]
    if source_increment is not None:
        next_field = next_field + np.asarray(source_increment, dtype=np.float64)  # [u]
    if updates_intensity(step_number):
        intensity = intensity + intensity_rate * (next_field**2 - intensity)  # [u²]
    return next_field, field, intensity
