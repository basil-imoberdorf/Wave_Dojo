"""Bulk dispersion of the current scheme against a fourth-order Laplacian (planning for WP1.14).

Both schemes step in time with second-order leapfrog (SPEC §3.3). Only the spatial stencil
differs. In a homogeneous medium their dispersion relation is

    sin²(ω Δt / 2) = ν² Σ_i g(s_i),   s_i = sin²(k_i dx / 2),   ν = c Δt / dx (local)
    second-order 5-point Laplacian:  g(s) = s
    fourth-order 9-point Laplacian:  g(s) = s + s²/3   (stencil -1, 16, -30, 16, -1 over 12)

Stability needs ν² · 2 · g(1) ≤ 1: ν ≤ 1/√2 for the second-order stencil and ν ≤ √(3/8) for the
fourth-order one. The time step is 95% of the limit for vacuum, as SPEC §3.3. Cost is counted as
cell-updates, cells × steps ∝ N³ / ν with N cells per vacuum wavelength.

Only bulk propagation is covered. Material interfaces, thin reflective elements, Sources and the
Sponge Layer are not, and they may limit the real gain (WP1.14).

Usage: ``uv run python studies/fourth_order_dispersion.py``. No arguments. Prints the worst
phase-velocity error over all directions at 20 cells per wavelength, and the resolution the
fourth-order stencil needs for the same worst error.
"""

import numpy as np

SAFETY = 0.95  # [-] fraction of the stability limit (SPEC §3.3)
SCHEMES = {
    "2nd order": (lambda s: s, SAFETY / np.sqrt(2.0)),
    "4th order": (lambda s: s + s**2 / 3.0, SAFETY * np.sqrt(3.0 / 8.0)),
}  # name: (spatial symbol g(s), vacuum Courant number ν)
DIRECTIONS = np.linspace(0.0, np.pi / 4, 91)  # [rad] the grid is symmetric beyond 45°
REFERENCE_RESOLUTION = 20.0  # [cells per vacuum wavelength] the example Projects
GLASS_INDEX = 1.5  # [-]


def worst_error(scheme: str, cells_per_vacuum_wavelength: float, index: float) -> float:
    """Largest |v_phase / v − 1| [-] over directions, in a medium of refractive index n."""
    symbol, courant_vacuum = SCHEMES[scheme]
    courant = courant_vacuum / index  # [-] local ν
    wavenumber = 2 * np.pi * index / cells_per_vacuum_wavelength  # [rad per cell] k dx
    s_x = np.sin(wavenumber * np.cos(DIRECTIONS) / 2) ** 2
    s_y = np.sin(wavenumber * np.sin(DIRECTIONS) / 2) ** 2
    omega_time_step = 2 * np.arcsin(np.sqrt(courant**2 * (symbol(s_x) + symbol(s_y))))  # [rad]
    return float(np.max(np.abs(omega_time_step / (courant * wavenumber) - 1)))


def needed_resolution(scheme: str, tolerance: float, indices: tuple[float, ...]) -> float:
    """Smallest cells per vacuum wavelength [-] whose worst error is ≤ tolerance in every medium."""
    for resolution in np.linspace(3, 60, 5701):
        if all(worst_error(scheme, resolution, index) <= tolerance for index in indices):
            return float(resolution)
    return float("nan")


def main() -> None:
    print(f"Worst phase-velocity error over directions at {REFERENCE_RESOLUTION:.0f} cells/λ:")
    for scheme in SCHEMES:
        vacuum = worst_error(scheme, REFERENCE_RESOLUTION, 1.0)
        glass = worst_error(scheme, REFERENCE_RESOLUTION, GLASS_INDEX)
        print(f"  {scheme}: vacuum {vacuum:.2e}, n = {GLASS_INDEX} {glass:.2e}")
    print("Fourth-order resolution for the same worst error as the current scheme:")
    for indices, label in (
        ((1.0,), "vacuum"),
        ((GLASS_INDEX,), f"n = {GLASS_INDEX}"),
        ((1.0, GLASS_INDEX), "both"),
    ):
        tolerance = max(worst_error("2nd order", REFERENCE_RESOLUTION, n) for n in indices)
        resolution = needed_resolution("4th order", tolerance, indices)
        cost_ratio = (REFERENCE_RESOLUTION**3 / SCHEMES["2nd order"][1]) / (
            resolution**3 / SCHEMES["4th order"][1]
        )
        print(f"  {label}: {resolution:.1f} cells/λ, {cost_ratio:.1f}× fewer cell-updates")


if __name__ == "__main__":
    main()
