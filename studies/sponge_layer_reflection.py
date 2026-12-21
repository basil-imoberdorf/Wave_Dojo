"""How much the Sponge Layer reflects, and the tuning of σ_max (WP1.7, SPEC §3.4, §7 V4).

Computes the exact reflection coefficient of the discrete scheme at an absorbing Edge in the
frequency domain, so σ_max, the angle, the frequency, the resolution and the layer width can be
swept in seconds. The GPU test V4 (``tests/test_solver_validation.py``) measures the same thing in
the time domain with a Pulse Gaussian Beam and agrees (WP1.7 notes in ``docs/PLAN.md``).

Method: a time-harmonic plane wave u_j^n = U_j exp(i (k_y m − Ω n)) of the damped leapfrog
(``wave_dojo.solver.scheme``), cell j counted along the Edge normal and m along the Edge, turns
every cell's update into one row of a tridiagonal system

    C (U_(j+1) + U_(j−1)) − [C (2 + 4 sin²(k_y/2)) − 4 sin²(Ω/2) − 2i d_j sin Ω] U_j = 0,

with C = (cΔt/dx)², d_j = σ_j Δt/2 and Ω = ωΔt (lengths in cells). The Sponge Layer's cells
carry σ_max (d/W)² as the rasterizer sets it, the outermost row is reflective (U = 0), and a few
vacuum cells in front carry an incident wave plus the unknown reflected one. Everything is in grid
units, so the result depends only on σ_max/ω, W/λ, the angle, the cells per wavelength and n.

Usage: ``uv run python studies/sponge_layer_reflection.py``. No arguments. Prints tables.
"""

import math

import numpy as np

from wave_dojo.raster.layout import SPONGE_WIDTH_IN_WAVELENGTHS
from wave_dojo.solver import COURANT_NUMBER, COURANT_SQUARED

VACUUM_CELLS = 4  # [-] cells in front of the Sponge Layer that carry the incident wave


def design_step_phase(cells_per_wavelength: float) -> float:
    """Ω = ωΔt [rad] at the Design Wavelength, for λ/dx = cells_per_wavelength."""
    return 2.0 * math.pi * COURANT_NUMBER / (math.sqrt(2.0) * cells_per_wavelength)


def grid_wavenumber(step_phase: float, angle: float, refractive_index: float = 1.0) -> float:
    """|k| [rad/cell] of a plane wave at ``angle`` [rad] with Ω = ``step_phase`` [rad], from
    sin²(Ω/2) = C (sin²(k_x/2) + sin²(k_y/2)), by bisection."""
    courant_squared = COURANT_SQUARED / refractive_index**2  # [-]
    target = math.sin(step_phase / 2.0) ** 2 / courant_squared  # [-]
    low, high = 0.0, math.pi  # [rad/cell]
    for _ in range(80):
        middle = 0.5 * (low + high)
        value = (
            math.sin(middle * math.cos(angle) / 2.0) ** 2
            + math.sin(middle * math.sin(angle) / 2.0) ** 2
        )
        low, high = (middle, high) if value < target else (low, middle)
    return 0.5 * (low + high)


def sponge_reflection(
    angle: float,
    cells_per_wavelength: float,
    damping_max_per_angular_frequency: float,
    frequency_ratio: float = 1.0,
    width_wavelengths: float = SPONGE_WIDTH_IN_WAVELENGTHS,
    refractive_index: float = 1.0,
) -> complex:
    """Complex reflection coefficient r [-] of an absorbing Edge on the grid.

    Args:
        angle: angle of incidence from the Edge normal [rad].
        cells_per_wavelength: vacuum Design Wavelength / dx [-].
        damping_max_per_angular_frequency: σ_max / ω at the Design Wavelength [-].
        frequency_ratio: frequency of the wave / design frequency [-] (broadband signals).
        width_wavelengths: Sponge Layer width W in vacuum Design Wavelengths [-].
        refractive_index: n [-] of the Material at the Edge, copied into the layer.
    """
    sponge_cells = math.ceil(width_wavelengths * cells_per_wavelength - 1e-9)  # [-]
    courant_squared = COURANT_SQUARED / refractive_index**2  # [-]
    design_phase = design_step_phase(cells_per_wavelength)  # [rad]
    step_phase = frequency_ratio * design_phase  # [rad]
    wavenumber = grid_wavenumber(step_phase, angle, refractive_index)  # [rad/cell]
    wavenumber_x = wavenumber * math.cos(angle)  # [rad/cell]
    wavenumber_y = wavenumber * math.sin(angle)  # [rad/cell]

    # d = σΔt/2 = (σ/ω) Ω/2 with σ = σ_max (d/W)², d measured from the Edge to the cell centre
    depth = (np.arange(sponge_cells) + 0.5) / sponge_cells  # [-] d/W
    half_damping = np.concatenate(
        [np.zeros(VACUUM_CELLS), damping_max_per_angular_frequency * depth**2 * design_phase / 2]
    )
    unknown_count = VACUUM_CELLS + sponge_cells - 1  # the outermost row is reflective, U = 0
    half_damping = half_damping[:unknown_count]
    time_part = -4.0 * math.sin(step_phase / 2.0) ** 2 - 2j * half_damping * math.sin(step_phase)
    diagonal = -(courant_squared * (2.0 + 4.0 * math.sin(wavenumber_y / 2.0) ** 2) + time_part)

    matrix = np.diag(diagonal.astype(complex))
    index = np.arange(unknown_count - 1)
    matrix[index, index + 1] = courant_squared
    matrix[index + 1, index] = courant_squared
    # in front: U_j = e^(ik_x j) + r e^(−ik_x j), so r = U_0 − 1 and
    # U_(−1) = e^(−ik_x) − e^(ik_x) + e^(ik_x) U_0
    right_side = np.zeros(unknown_count, dtype=complex)
    matrix[0, 0] += courant_squared * np.exp(1j * wavenumber_x)
    right_side[0] = -courant_squared * (np.exp(-1j * wavenumber_x) - np.exp(1j * wavenumber_x))
    field = np.linalg.solve(matrix, right_side)
    return complex(field[0] - 1.0)


def reflection_magnitude(angle_degrees: float, ratio: float, **options) -> float:
    """|r| [-] at 16 cells per wavelength (the result barely depends on the resolution)."""
    options.setdefault("cells_per_wavelength", 16)
    return abs(sponge_reflection(math.radians(angle_degrees), **options,
                                 damping_max_per_angular_frequency=ratio))  # fmt: skip


def worst_case(ratio: float, largest_angle_degrees: float, **options) -> float:
    """Largest |r| [-] for angles from 0 to the given one [°], in 3° steps."""
    angles = np.arange(0.0, largest_angle_degrees + 1e-9, 3.0)  # [°]
    return max(reflection_magnitude(angle, ratio, **options) for angle in angles)


def main() -> None:
    angles = (0, 30, 45, 60, 70, 80)  # [°]
    ratios = (0.25, 0.5, 0.75, 0.9, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)  # [-] σ_max / ω

    for cells_per_wavelength in (12, 20, 40):
        print(
            f"\n|r| at the Design Wavelength, {cells_per_wavelength} cells per wavelength, W = 4 λ"
        )
        print("σmax/ω " + "".join(f"{angle:>9}°" for angle in angles))
        for ratio in ratios:
            row = [
                reflection_magnitude(angle, ratio, cells_per_wavelength=cells_per_wavelength)
                for angle in angles
            ]
            print(f"{ratio:6.2f} " + "".join(f"{value:10.2e}" for value in row))

    print("\nWorst case over angle ranges, and over 0–45° at other frequencies (Wave Packet)")
    print("σmax/ω   0–45°    0–60°     70°   | 0.5 ω    0.7 ω    1.3 ω    2 ω")
    for ratio in (0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0):
        frequencies = [
            worst_case(ratio, 45, frequency_ratio=frequency) for frequency in (0.5, 0.7, 1.3, 2.0)
        ]
        print(
            f"{ratio:6.2f} {worst_case(ratio, 45):8.1e} {worst_case(ratio, 60):8.1e} "
            f"{reflection_magnitude(70, ratio):8.1e} | "
            + " ".join(f"{value:8.1e}" for value in frequencies)
        )

    print("\nGlass (n = 1.5) at the Edge, σmax = ω:")
    print("  " + ", ".join(
        f"{angle}°: {reflection_magnitude(angle, 1.0, refractive_index=1.5):.1e}"
        for angle in (0, 45, 60, 70)
    ))  # fmt: skip

    print("\nLayer width W, with σmax/ω chosen for the smallest worst case over 0–45°:")
    for width in (2.0, 3.0, 4.0, 6.0, 8.0):
        candidates = np.arange(0.5, 4.01, 0.05)  # [-] σ_max / ω
        worst = [worst_case(ratio, 45, width_wavelengths=width) for ratio in candidates]
        best = float(candidates[int(np.argmin(worst))])
        print(
            f"  W = {width:.0f} λ: σmax/ω = {best:.2f}, 0–45° ≤ {min(worst):.1e}, "
            f"60°: {reflection_magnitude(60, best, width_wavelengths=width):.1e}, "
            f"70°: {reflection_magnitude(70, best, width_wavelengths=width):.1e}, "
            f"80°: {reflection_magnitude(80, best, width_wavelengths=width):.1e}"
        )


if __name__ == "__main__":
    main()
