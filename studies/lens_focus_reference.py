"""Where exact 2D physics puts the focus of a plano-convex Lens (WP1.9, SPEC §7 V3).

V3 compares the simulated intensity peak with the thick-lens (paraxial) focal length. Even exact
physics puts the peak short of it, for two reasons: spherical aberration (the marginal rays
cross the axis earlier) and the diffraction focal shift of a finite Fresnel number. This study
computes that continuum peak, so the GPU test can separate physics from grid dispersion.

Method, lengths in vacuum wavelengths, a plane wave arriving along +x:

1. Exact ray trace through the Lens, curved side first: refraction at the circular front
   surface, then at the flat rear surface. Each ray carries its optical path from the plane of
   the front vertex, the TE Fresnel amplitude transmission of both surfaces (u is the
   out-of-plane field, SPEC §1), and the ray-tube amplitude (power conserved between rays).
2. The resulting field on the flat rear surface is propagated to points on the axis with the 2D
   Rayleigh-Sommerfeld integral of the first kind, U(x) ∝ ∫ U₀(y) (x/r) H₁⁽¹⁾(kr) dy. H₁ is
   replaced by its asymptotic form, exact to better than 10⁻⁶ at kr > 800.

Neglected: the multiple reflections inside the Lens (a ghost focus of about 4% in intensity),
and the light that passes beside the Lens (none, the Line Source is as long as the aperture).

Usage: ``uv run python studies/lens_focus_reference.py``. No arguments. Prints, for the V3 Lens
and for the plano-convex example Project, the paraxial, marginal and continuum peak positions.
"""

import math

import numpy as np

RAY_COUNT = 20001  # [-] rays across the aperture
DISTANCE_STEP = 0.02  # [wavelengths] spacing of the axial samples around the peak


def thick_lens_focus(
    radius_1: float, radius_2: float, thickness: float, refractive_index: float
) -> tuple[float, float]:
    """(effective focal length, back focal distance) of a thick Lens in air, by the lensmaker's
    equation. Lengths in any one unit; a flat surface has radius ``math.inf``."""
    n = refractive_index
    power = (n - 1) * (
        1 / radius_1 - 1 / radius_2 + (n - 1) * thickness / (n * radius_1 * radius_2)
    )
    focal_length = 1 / power
    back_focal_distance = focal_length * (1 - (n - 1) * thickness / (n * radius_1))
    return focal_length, back_focal_distance


def exit_field(
    radius: float, thickness: float, half_aperture: float, refractive_index: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rays through a plano-convex Lens (front radius ``radius`` > 0, flat rear), all lengths in
    wavelengths. Returns (height on the rear surface, complex field there, height at entry),
    sorted by height on the rear surface."""
    n = refractive_index
    heights = np.linspace(-half_aperture, half_aperture, RAY_COUNT)
    entry_x = radius - np.sqrt(radius**2 - heights**2)  # front vertex at x = 0
    normal_x = (entry_x - radius) / radius  # outward normal of the front surface (toward −x)
    normal_y = heights / radius
    cos_incidence = -normal_x
    cos_refracted = np.sqrt(1 - (1 - cos_incidence**2) / n**2)
    # vector form of Snell's law, incident direction (1, 0)
    direction_x = 1 / n + (cos_incidence / n - cos_refracted) * normal_x
    direction_y = (cos_incidence / n - cos_refracted) * normal_y
    path_inside = (thickness - entry_x) / direction_x
    rear_heights = heights + path_inside * direction_y
    optical_path = entry_x + n * path_inside  # from the plane of the front vertex
    cos_exit = np.sqrt(1 - (n * direction_y) ** 2)
    transmission = (2 * cos_incidence / (cos_incidence + n * cos_refracted)) * (
        2 * n * direction_x / (n * direction_x + cos_exit)
    )  # TE amplitude transmission, front then rear surface
    # Power through a ray tube: the plane wave carries |U|² dh into it, and |U|² cos θ dy
    # leaves through the rear surface, times the Fresnel power transmission of both surfaces,
    # |t|² (cos θ_refracted / cos θ_incident) and |t|² (cos θ_exit / cos θ_inside) (the n
    # factors cancel between vacuum and vacuum).
    tube = np.abs(np.gradient(heights) / np.gradient(rear_heights))
    amplitude = transmission * np.sqrt(tube * cos_refracted / (cos_incidence * direction_x))
    field = amplitude * np.exp(2j * math.pi * optical_path)
    order = np.argsort(rear_heights)
    return rear_heights[order], field[order], heights[order]


def marginal_ray_focus(radius: float, thickness: float, half_aperture: float, n: float) -> float:
    """Distance [wavelengths] from the rear vertex where the marginal ray crosses the axis."""
    entry_x = radius - math.sqrt(radius**2 - half_aperture**2)
    sin_incidence = half_aperture / radius
    refracted = math.asin(sin_incidence / n)
    tilt = math.asin(sin_incidence) - refracted  # [rad] below the axis, inside the glass
    rear_height = half_aperture - (thickness - entry_x) * math.tan(tilt)
    exit_angle = math.asin(n * math.sin(tilt))  # [rad]
    return rear_height / math.tan(exit_angle)


def axial_intensity(
    rear_heights: np.ndarray, field: np.ndarray, distances: np.ndarray
) -> np.ndarray:
    """|U|² on the axis at the given distances [wavelengths] behind the rear surface (2D
    Rayleigh-Sommerfeld, asymptotic Hankel function), up to a constant factor."""
    wavenumber = 2 * math.pi  # [rad/wavelength]
    weights = field * np.gradient(rear_heights)
    intensity = np.empty(distances.size)
    for index, distance in enumerate(distances):
        r = np.hypot(distance, rear_heights)
        kr = wavenumber * r
        hankel = np.sqrt(2 / (math.pi * kr)) * np.exp(1j * (kr - 0.75 * math.pi))
        hankel *= 1 + 0.375j / kr  # next term of the asymptotic series
        intensity[index] = abs(np.sum(weights * (distance / r) * hankel)) ** 2
    return intensity


def continuum_peak(
    half_aperture: float, focal_length: float, edge_thickness: float, refractive_index: float
) -> dict[str, float]:
    """The plano-convex Lens of the given half aperture, focal length and edge thickness
    [wavelengths], curved side first. Returns lengths in wavelengths, from the rear vertex."""
    n = refractive_index
    radius = focal_length * (n - 1)
    thickness = radius - math.sqrt(radius**2 - half_aperture**2) + edge_thickness
    focal_length, back_focal_distance = thick_lens_focus(radius, math.inf, thickness, n)
    rear_heights, field, _ = exit_field(radius, thickness, half_aperture, n)
    distances = np.arange(0.8 * back_focal_distance, 1.05 * back_focal_distance, DISTANCE_STEP)
    intensity = axial_intensity(rear_heights, field, distances)
    peak = int(np.argmax(intensity))
    left, middle, right = intensity[peak - 1 : peak + 2]
    shift = 0.5 * (left - right) / (left - 2 * middle + right)  # [samples] parabola vertex
    return {
        "radius": radius,
        "thickness": thickness,
        "focal_length": focal_length,
        "back_focal_distance": back_focal_distance,
        "marginal_focus": marginal_ray_focus(radius, thickness, half_aperture, n),
        "peak": distances[peak] + shift * DISTANCE_STEP,
        "fresnel_number": half_aperture**2 / focal_length,
    }


def report(label: str, half_aperture: float, focal_length: float, edge: float, n: float) -> None:
    result = continuum_peak(half_aperture, focal_length, edge, n)
    f = result["focal_length"]
    bfd = result["back_focal_distance"]
    print(
        f"{label}: n = {n:.4f}, half aperture {half_aperture:g} λ, f = {f:.2f} λ, R = "
        f"{result['radius']:.2f} λ, t = {result['thickness']:.2f} λ, Fresnel number "
        f"{result['fresnel_number']:.1f}, numerical aperture {half_aperture / f:.3f}"
    )
    print(f"  from the rear vertex: paraxial focus (back focal distance) {bfd:.2f} λ")
    print(
        f"  marginal-ray focus {result['marginal_focus']:.2f} λ "
        f"({(result['marginal_focus'] - bfd) / f:+.2%} of f)"
    )
    peak = result["peak"]
    print(f"  continuum intensity peak {peak:.2f} λ ({(peak - bfd) / f:+.2%} of f)")


def main() -> None:
    report("V3 Lens", half_aperture=40.0, focal_length=160.0, edge=2.0, n=1.5)
    report("plano-convex example", half_aperture=20.0, focal_length=60.0, edge=1.5, n=1.5185224)


if __name__ == "__main__":
    main()
