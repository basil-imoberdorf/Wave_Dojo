"""Where the brightest point of a Lens or Curved Mirror is to be expected, without the solver
(SPEC §6, *Focal points*).

The textbook focal point holds for rays close to the axis. The brightest point lies elsewhere, for
two reasons: rays far from the axis cross it at another place (spherical aberration), and an
aperture of a few wavelengths can't hold the light together until the focal point (diffraction).
``expected_focus`` takes both into account, for a plane wave along the axis that fills the whole
aperture:

1. **Rays**, exactly (``rays_through_lens``, ``rays_from_mirror``): refraction by Snell's law at
   both real surfaces with their conic constants, nothing paraxial. Each ray brings along its
   optical path, and an amplitude. That follows from the power between neighbouring rays and the
   Fresnel transmission of both surfaces (TE polarization, which is what the scalar field u is,
   SPEC §1). Rays that are totally reflected or meet the rim are left out, and so is all light
   beyond them.
2. **Waves** (``axial_intensity``): what the rays bring to the surface where the light leaves is
   summed up on the axis, by Kirchhoff's diffraction integral in 2D,

       U(P) = 1/√λ · ∫ U(s) · (cos θ_ray + cos θ_P) / 2 · exp(i k r) / √r ds,

   with the distance r from the surface point to P, and the angles of the ray and of the direction
   to P with the surface normal. An incident wave of amplitude 1 gives |U|² = 1 without any Lens.
3. **The highest maximum** of |U|² on the axis, at first on samples close enough to miss none, then
   refined.

**No focus** (None) where the brightest point isn't the work of the surfaces:

- the light that leaves diverges, or meets inside the glass,
- the brightest point is right at the surface, less than a wavelength away,
- it is less than ``MINIMUM_BRIGHTNESS`` times as bright as the incident wave. An empty slit makes
  a maximum of 1.80 on its axis by diffraction alone, at a²/(λ z) = 0.73 (a: half aperture). A
  weak Lens moves that maximum only a little, so calling it the focus of the Lens would be wrong.

**Left out:** light reflected back and forth within the glass (some % of the intensity), light that
passes beside the Lens, that a wave is weaker along the glass of the rim, what happens beyond rays
right at the limit of total reflection, a second reflection in a deep mirror, the incident wave in
front of a mirror (with which the reflected one makes fringes, half a wavelength apart), and
whatever else is in the Scene. SPEC §6 says what this amounts to. ``exp(i k r) / √r`` holds from
about a wavelength on.

**Checked** against the studies of M1, an independent calculation, and the solver
(``tests/test_app_expected_focus.py``, ``tests/test_solver_focal_points.py``).
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

RAYS_PER_WAVELENGTH = 3.0  # [-] of the half aperture
MINIMUM_RAY_COUNT = 100  # [-] over the half aperture
SAMPLES_PER_FRINGE = 8.0  # [-] points on the axis while the outermost ray falls back by λ
SEARCH_MARGIN = 2.0  # [wavelengths] beyond where the rays cross the axis, counted as ``_lag``
SLIT_BRIGHTNESS = 1.80  # [-] the largest intensity behind an empty slit, that of the wave being 1
MINIMUM_BRIGHTNESS = 2 * SLIT_BRIGHTNESS  # [-] below that, it isn't called a focus
MAXIMUM_HALF_APERTURE = 1000.0  # [wavelengths] larger than any Scene, and slow to calculate
_NARROWINGS = 5  # [-] by the ray count each: finds the outermost ray to 10⁻¹⁰ of the aperture


@dataclass(frozen=True, eq=False)
class ExitRays:
    """Rays of one half of the aperture (the other one is its mirror image), where they leave the
    element. The light leaves toward +x, and x = 0 is the vertex of the surface that it leaves."""

    entry_height: np.ndarray  # [m] evenly spaced, from 0 on the axis outwards
    x: np.ndarray  # [m]
    y: np.ndarray  # [m] negative if the ray has crossed the axis inside the glass
    direction_x: np.ndarray  # [-] unit vector of the ray
    direction_y: np.ndarray  # [-]
    normal_x: np.ndarray  # [-] unit vector across the surface, out of the element
    normal_y: np.ndarray  # [-]
    optical_path: np.ndarray  # [m] since a plane across the axis in front of the element
    # Power that leaves over the power that arrived, divided by cos θ_ray. The quotient stays finite
    # where a ray leaves along the surface.
    transmission: np.ndarray  # [-]


# ============================================
# RAYS
# ============================================


def _outermost_height(comes_through, half_aperture: float) -> float:
    """The largest entry height [m] up to which every ray comes through."""
    inside, outside = 0.0, half_aperture  # [m]
    for _ in range(_NARROWINGS):  # many rays at once are as fast as one
        heights = np.linspace(inside, outside, MINIMUM_RAY_COUNT)  # [m]
        lost = np.flatnonzero(~comes_through(heights))
        if not len(lost):
            return outside
        if lost[0] == 0:
            return 0.0
        inside, outside = float(heights[lost[0] - 1]), float(heights[lost[0]])
    return inside


def _entry_heights(outermost: float, wavelength: float) -> np.ndarray:
    count = max(MINIMUM_RAY_COUNT, math.ceil(RAYS_PER_WAVELENGTH * outermost / wavelength))
    return np.linspace(0.0, outermost, count + 1)  # [m]


def _refracted(
    heights: np.ndarray,
    radii: tuple[float, float],
    conics: tuple[float, float],
    thickness: float,
    index: float,
) -> tuple[np.ndarray, ...]:
    """Trace rays that arrive along +x at some heights [m] through a Lens.

    Returns the fields of ``ExitRays`` after the entry height. NaN: totally reflected, or past the
    rear surface.

    From its own vertex, a surface is x = c ((1 + K) x² + y²) / 2, with its curvature c = 1/R at the
    vertex and its conic constant K, which holds for a flat one too. (1 − c (1 + K) x, −c y) is
    normal to it, and √(1 − K c² y²) long. The first component is √(1 − (1 + K) c² y²) on the side
    of the vertex, and negative on the other half of an ellipse or branch of a hyperbola."""
    curvature_1, curvature_2 = 1 / radii[0], 1 / radii[1]  # [1/m]
    conic_1, conic_2 = conics  # [-]
    index_squared = index * index  # [-] infinite for an absurd index, where ** would raise
    # front surface
    slope = curvature_1 * heights  # [-]
    root = np.sqrt(1 - (1 + conic_1) * slope**2)  # [-]
    normal_length = np.sqrt(1 - conic_1 * slope**2)  # [-]
    cos_in = root / normal_length  # [-] of the angle to the normal
    sag = curvature_1 * heights**2 / (1 + root)  # [m]
    cos_inside = np.sqrt(1 - (1 - cos_in**2) / index_squared)
    turn = cos_inside - cos_in / index  # [-]
    inside_x = 1 / index + turn * cos_in  # [-] direction in the glass
    inside_y = -turn * curvature_1 * heights / normal_length
    transmission = 4 * index * cos_in * cos_inside / (cos_in + index * cos_inside) ** 2
    # rear surface, from its vertex
    x, y = sag - thickness, heights  # [m]
    linear = inside_x - curvature_2 * ((1 + conic_2) * x * inside_x + y * inside_y)  # [-]
    constant = curvature_2 / 2 * ((1 + conic_2) * x**2 + y**2) - x  # [m]
    quadratic = curvature_2 * (1 + conic_2 * inside_x**2)  # [1/m]
    path = 2 * constant / (linear + np.sqrt(linear**2 - 2 * quadratic * constant))  # [m]
    x, y = x + path * inside_x, y + path * inside_y  # [m]
    normal_length = np.sqrt(1 - conic_2 * (curvature_2 * y) ** 2)  # [-]
    normal_x = (1 - curvature_2 * (1 + conic_2) * x) / normal_length  # [-]
    normal_y = -curvature_2 * y / normal_length  # [-]
    cos_arriving = inside_x * normal_x + inside_y * normal_y
    cos_leaving = np.sqrt(1 - index_squared * (1 - cos_arriving**2))
    turn = cos_leaving - index * cos_arriving
    return (
        x,
        y,
        index * inside_x + turn * normal_x,
        index * inside_y + turn * normal_y,
        normal_x,
        normal_y,
        sag + index * path,
        # Fresnel transmission of the rear surface (TE), without its factor cos_leaving
        transmission * 4 * index * cos_arriving / (index * cos_arriving + cos_leaving) ** 2,
    )


def rays_through_lens(
    radius_1: float,
    radius_2: float,
    thickness: float,
    half_aperture: float,
    index: float,
    wavelength: float,
    conic_1: float = 0.0,
    conic_2: float = 0.0,
) -> ExitRays | None:
    """Rays along +x through a Lens. None: none comes through.

    Args:
        radius_1, radius_2: of the surface that the light meets first, and of the other one [m],
            positive if the centre of curvature is on the +x side, ``math.inf`` if flat.
        thickness: on the axis [m].
        half_aperture: [m].
        index: refractive index of the glass [-].
        wavelength: in vacuum [m], for the number of rays.
        conic_1, conic_2: conic constants of the two surfaces [-], 0 for circles.
    """
    radii, conics = (radius_1, radius_2), (conic_1, conic_2)

    def traced(heights: np.ndarray) -> tuple[np.ndarray, ...]:
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            return _refracted(heights, radii, conics, thickness, index)

    def comes_through(heights: np.ndarray) -> np.ndarray:
        x, y, direction_x, _, normal_x, *_ = traced(heights)
        rounding = 1e-12 * half_aperture  # [m]
        with np.errstate(invalid="ignore"):  # a comparison with NaN is False
            return (np.abs(y) <= half_aperture + rounding) & (normal_x > 0) & (direction_x > 0)

    outermost = _outermost_height(comes_through, half_aperture)  # [m]
    if outermost <= 0:
        return None
    heights = _entry_heights(outermost, wavelength)  # [m]
    return ExitRays(heights, *traced(heights))


def _outermost_height_on_mirror(radius: float, conic: float) -> float:
    """The largest height [m] at which light meets a concave mirror only once before it crosses the
    axis. Rays from further out would cross the axis behind the mirror.

    A ray from the height h crosses the axis at s + h / tan(2 i), with the sag s and the angle i to
    the normal, tan i = (h/R) / w and w = √(1 − (1 + K) h²/R²). That is 0 where w = 1 / (1 + q),
    q = √(1 + K). For a circle, i is 60° there. A parabola and a hyperbola have no such height."""
    if conic <= -1.0:
        return math.inf
    q = math.sqrt(1.0 + conic)  # [-]
    return radius * math.sqrt((2.0 + q) / q) / (1.0 + q)


def rays_from_mirror(
    radius: float, half_aperture: float, wavelength: float, conic: float = 0.0
) -> ExitRays:
    """Rays reflected by a concave mirror of a radius of curvature > 0 [m] and a conic constant [-].
    The light arrives along −x and leaves toward +x. The other arguments are those of
    ``rays_through_lens``.

    Rays that would meet the mirror a second time before they cross the axis are left out
    (``_outermost_height_on_mirror``)."""
    outermost = min(half_aperture, _outermost_height_on_mirror(radius, conic))  # [m]
    heights = _entry_heights(outermost, wavelength)  # [m]
    slope = heights / radius  # [-]
    root = np.sqrt(1 - (1 + conic) * slope**2)  # [-]
    normal_length = np.sqrt(1 - conic * slope**2)  # [-] as in ``_refracted``
    sin_in, cos_in = slope / normal_length, root / normal_length  # [-] of the angle to the normal
    sag = heights * slope / (1 + root)  # [m] the surface bends toward the light
    return ExitRays(
        entry_height=heights,
        x=sag,
        y=heights,
        direction_x=2 * cos_in**2 - 1,
        direction_y=-2 * sin_in * cos_in,
        normal_x=cos_in,
        normal_y=-sin_in,
        optical_path=-sag,
        transmission=1 / cos_in,
    )


# ============================================
# WAVES
# ============================================


def axial_intensity(rays: ExitRays, distances: np.ndarray, wavelength: float) -> np.ndarray:
    """|U|² on the axis [-], for an incident wave of amplitude 1, at distances [m] from the vertex
    where the light leaves. See the module docstring."""
    heights = rays.entry_height
    # A tube of rays dh wide arrives with the power dh and covers ds of the surface, where
    # |U|² cos θ_ray ds = T dh. So |U| ds = √(T / cos θ_ray · dh ds).
    stretch = np.gradient(rays.y, heights) / rays.normal_x  # [-] ds/dh
    contribution = np.sqrt(rays.transmission * np.abs(stretch)) * (heights[1] - heights[0])  # [m]
    contribution[[0, -1]] /= 2  # trapezoidal rule
    wavenumber = 2 * math.pi / wavelength  # [rad/m]
    # rays that have crossed their neighbours are behind by a quarter of a wave
    phase = wavenumber * rays.optical_path - np.where(stretch < 0, math.pi / 2, 0.0)  # [rad]
    cos_ray = rays.direction_x * rays.normal_x + rays.direction_y * rays.normal_y  # [-]

    along = distances[:, None] - rays.x  # [m] from the surface point to P
    distance = np.hypot(along, rays.y)  # [m]
    cos_point = (along * rays.normal_x - rays.y * rays.normal_y) / distance  # [-]
    amplitude = contribution * (cos_ray + cos_point) / 2 / np.sqrt(distance)  # [√m]
    angle = phase + wavenumber * distance  # [rad]
    real = (amplitude * np.cos(angle)).sum(axis=1)  # [√m]
    imaginary = (amplitude * np.sin(angle)).sum(axis=1)  # [√m]
    return 4 * (real**2 + imaginary**2) / wavelength  # [-] both halves: (2 U)²


def _lag(distances: np.ndarray, x: float, y: float) -> np.ndarray:
    """How much further [m] it is to points on the axis from a point (x, y) [m] of the surface than
    from the axis beside it. While this changes by a wavelength, one fringe goes by."""
    along = distances - x  # [m]
    return y**2 / (np.hypot(along, y) + along)


def _distances(lags: np.ndarray, x: float, y: float) -> np.ndarray:
    """The inverse of ``_lag``."""
    return x + (y**2 - lags**2) / (2 * lags)


def _search_range(
    rays: ExitRays, edge_x: float, edge_y: float, wavelength: float
) -> tuple[float, float]:
    """The smallest and largest ``_lag`` [m] from (edge_x, edge_y) [m] between which the brightest
    point must be: around the part of the axis that the rays cross. Further out, only the waves
    from the rim and from the middle of the aperture add up."""
    with np.errstate(divide="ignore", invalid="ignore"):
        crossings = rays.x - rays.y * rays.direction_x / rays.direction_y  # [m] on the axis
    # a ray that never crosses the axis does so at infinity
    ahead = np.where(rays.y * rays.direction_y < 0, crossings, math.inf)[1:]  # [m]
    margin = SEARCH_MARGIN * wavelength  # [m]
    nearest, furthest = max(float(ahead.min()), 0.0), float(ahead.max())  # [m]
    at_the_glass = float(_lag(np.float64(wavelength), edge_x, edge_y))  # [m]
    smallest = 0.0
    if math.isfinite(furthest):
        smallest = float(_lag(np.float64(furthest), edge_x, edge_y)) - margin
    largest = at_the_glass
    if math.isfinite(nearest):
        largest = float(_lag(np.float64(nearest), edge_x, edge_y)) + margin
    return max(smallest, wavelength / SAMPLES_PER_FRINGE), min(largest, at_the_glass)


def _peak(positions: np.ndarray, values: np.ndarray, index: int) -> tuple[float, float]:
    """Position and height of the parabola through a sample and its two neighbours."""
    left, middle, right = values[index - 1 : index + 2]
    curvature = left - 2 * middle + right
    shift = 0.0 if curvature == 0 else 0.5 * (left - right) / curvature  # [samples]
    step = positions[index + 1] - positions[index]
    return float(positions[index] + shift * step), float(middle - 0.25 * (left - right) * shift)


def brightest_point(rays: ExitRays, wavelength: float) -> float | None:
    """Distance [m] of the brightest point on the axis from the vertex where the light leaves.
    None: there is no focus (see the module docstring)."""
    # where the light leaves furthest from the axis. Rays that cross in the glass leave near it.
    outermost = int(np.argmax(np.abs(rays.y)))
    edge = float(rays.x[outermost]), abs(float(rays.y[outermost]))  # [m]
    smallest, largest = _search_range(rays, *edge, wavelength)  # [m]
    if not smallest < largest:
        return None
    count = math.ceil((largest - smallest) / wavelength * SAMPLES_PER_FRINGE) + 2
    lags = np.linspace(smallest, largest, max(count, 5))  # [m]
    intensity = axial_intensity(rays, _distances(lags, *edge), wavelength)  # [-]
    inner = intensity[1:-1]
    maxima = 1 + np.flatnonzero((inner >= intensity[:-2]) & (inner > intensity[2:]))
    if not len(maxima):
        return None
    # between two samples, a maximum can be a little higher than another one that looks higher
    candidates = maxima[intensity[maxima] >= 0.8 * intensity.max()]
    best_height, best_lag = 0.0, 0.0  # [-], [m]
    for index in candidates:
        fine = np.linspace(lags[index - 1], lags[index + 1], 9)  # [m]
        heights = axial_intensity(rays, _distances(fine, *edge), wavelength)  # [-]
        lag, height = _peak(fine, heights, 1 + int(np.argmax(heights[1:-1])))
        if height > best_height:
            best_height, best_lag = height, lag
    # brighter at an end of the range: right at the glass, or nowhere
    if best_height < max(MINIMUM_BRIGHTNESS, intensity[0], intensity[-1]):
        return None
    return float(_distances(np.float64(best_lag), *edge))


# ============================================
# LENS AND MIRROR
# ============================================


@lru_cache(maxsize=512)
def expected_focus_of_lens(
    radius_1: float,
    radius_2: float,
    thickness: float,
    half_aperture: float,
    index: float,
    wavelength: float,
    conic_1: float = 0.0,
    conic_2: float = 0.0,
) -> float | None:
    """Distance [m] from the rear vertex of a Lens to the brightest point behind it, for light along
    +x. None: no focus. The arguments are those of ``rays_through_lens``.

    For light from the other side give −R₂ and −R₁, and exchange the conic constants. Results are
    kept, since moving or rotating a Lens changes none of the arguments."""
    if half_aperture > MAXIMUM_HALF_APERTURE * wavelength:
        return None
    rays = rays_through_lens(
        radius_1, radius_2, thickness, half_aperture, index, wavelength, conic_1, conic_2
    )
    return None if rays is None else brightest_point(rays, wavelength)


@lru_cache(maxsize=512)
def expected_focus_of_mirror(
    radius: float, half_aperture: float, wavelength: float, conic: float = 0.0
) -> float | None:
    """Distance [m] from the vertex of a concave mirror to the brightest point in front of it.
    None: no focus. The arguments are those of ``rays_from_mirror``."""
    if half_aperture > MAXIMUM_HALF_APERTURE * wavelength:
        return None
    return brightest_point(rays_from_mirror(radius, half_aperture, wavelength, conic), wavelength)
