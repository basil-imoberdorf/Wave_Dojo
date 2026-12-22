"""The Expected focus against limits that are known without it (WP2.11). The comparison with the
simulation is in ``test_solver_focal_points.py``. Lengths are in wavelengths, unless a test says
otherwise."""

import math

import numpy as np
import pytest

from wave_dojo.app import expected_focus
from wave_dojo.app.expected_focus import (
    MINIMUM_BRIGHTNESS,
    ExitRays,
    axial_intensity,
    brightest_point,
    expected_focus_of_lens,
    expected_focus_of_mirror,
    rays_from_mirror,
    rays_through_lens,
)


def plane_exit(half_aperture: float, focal_length: float) -> ExitRays:
    """A wave of amplitude 1 at a flat opening, that converges without any aberration to a point.
    An infinite focal length: a plane wave."""
    heights = np.linspace(0.0, half_aperture, 2001)
    zero, one = np.zeros_like(heights), np.ones_like(heights)
    cosine, sine, path = one, zero, zero
    if math.isfinite(focal_length):
        to_focus = np.hypot(focal_length, heights)
        cosine, sine = focal_length / to_focus, -heights / to_focus
        path = focal_length - to_focus
    return ExitRays(
        entry_height=heights,
        x=zero,
        y=heights,
        direction_x=cosine,
        direction_y=sine,
        normal_x=one,
        normal_y=zero,
        optical_path=path,
        transmission=1 / cosine,
    )


def paraxial_peak(fresnel_number: float) -> float:
    """Where the brightest point of a converging wave is by the Fresnel approximation, in focal
    lengths: the maximum of (1/z) |∫ exp(iπN h² (1/z − 1)) dh|² over the half aperture h = 0 … 1."""
    z = np.linspace(0.3, 1.2, 9001)
    h = (np.arange(4000) + 0.5) / 4000
    phase = math.pi * fresnel_number * (1 / z - 1)
    wave = np.array([np.exp(1j * each * h**2).mean() for each in phase])
    return float(z[np.argmax(np.abs(wave) ** 2 / z)])


# ============================================
# THE SUM OF THE WAVES
# ============================================


def test_an_empty_slit_is_brightest_where_fresnel_diffraction_says():
    """The intensity on the axis is 2 |C(w) + i S(w)|² of the Fresnel integrals, with
    w² / 2 = a² / (λ z). They are summed up here."""
    step = 1e-4  # [-]
    middles = (np.arange(30000) + 0.5) * step
    integral = np.cumsum(np.exp(0.5j * math.pi * middles**2)) * step  # up to w
    highest = int(np.argmax(np.abs(integral)))
    best_w, best = (highest + 1) * step, 2 * abs(integral[highest]) ** 2
    assert best == pytest.approx(1.80, abs=0.005)  # SLIT_BRIGHTNESS
    half_aperture = 60.0
    distances = np.linspace(2000.0, 12000.0, 4001)
    intensity = axial_intensity(plane_exit(half_aperture, math.inf), distances, 1.0)
    assert intensity.max() == pytest.approx(best, rel=1e-3)
    fresnel_number = half_aperture**2 / distances[np.argmax(intensity)]
    assert fresnel_number == pytest.approx(best_w**2 / 2, rel=5e-3)
    assert brightest_point(plane_exit(half_aperture, math.inf), 1.0) is None  # not a focus


def test_right_behind_a_wide_opening_a_plane_wave_is_as_bright_as_before():
    distances = np.linspace(20.0, 40.0, 400)
    intensity = axial_intensity(plane_exit(400.0, math.inf), distances, 1.0)
    assert intensity.mean() == pytest.approx(1.0, abs=0.02)


def test_a_perfect_wave_has_the_height_of_its_focus_and_peaks_there():
    """With many Fresnel zones the peak is at the focus. There, every part of the wave arrives in
    phase: |U|² = (2a)² / (λ f) for a small aperture angle."""
    rays = plane_exit(half_aperture=200.0, focal_length=1000.0)  # Fresnel number 40
    assert brightest_point(rays, 1.0) == pytest.approx(1000.0, rel=2e-3)
    height = axial_intensity(rays, np.array([1000.0]), 1.0)[0]
    assert height == pytest.approx(400.0**2 / 1000.0, rel=0.02)


@pytest.mark.parametrize("fresnel_number", [2.0, 3.0, 5.0, 10.0])
def test_a_small_aperture_pulls_the_peak_closer(fresnel_number):
    """The focal shift, against the Fresnel approximation, which holds for this small angle."""
    focal_length = 4000.0
    rays = plane_exit(math.sqrt(fresnel_number * focal_length), focal_length)
    peak = brightest_point(rays, 1.0) / focal_length
    assert peak == pytest.approx(paraxial_peak(fresnel_number), abs=2e-3)
    assert peak < 0.995


# ============================================
# THE RAYS
# ============================================


def test_the_two_lenses_that_were_studied_in_m1():
    """``studies/lens_focus_reference.py``: another ray trace, the Rayleigh-Sommerfeld integral from
    a flat rear surface. Its peaks are 3.77% and 6.61% of f short of the paraxial focus (WP1.9)."""
    for half_aperture, focal_length, rim, index, shift in (
        (40.0, 160.0, 2.0, 1.5, -0.0377),
        (20.0, 60.0, 1.5, 1.5185224, -0.0661),
    ):
        radius = focal_length * (index - 1)
        thickness = radius - math.sqrt(radius**2 - half_aperture**2) + rim
        textbook = focal_length - thickness / index
        peak = expected_focus_of_lens(radius, math.inf, thickness, half_aperture, index, 1.0)
        assert (peak - textbook) / focal_length == pytest.approx(shift, abs=1e-3)


def test_every_ray_obeys_snells_law_and_is_as_long_as_its_way():
    """Checked on the points where each ray meets the surfaces, which need no direction."""
    radius_1, radius_2, thickness, index = 60.0, -45.0, 14.0, 1.6
    rays = rays_through_lens(radius_1, radius_2, thickness, 25.0, index, 1.0)
    height = rays.entry_height
    entry_x = radius_1 - np.sqrt(radius_1**2 - height**2) - thickness  # from the rear vertex
    # it leaves on the rear surface, a circle about (radius_2, 0)
    assert np.allclose(np.hypot(rays.x - radius_2, rays.y), abs(radius_2))
    inside = np.hypot(rays.x - entry_x, rays.y - height)
    assert np.allclose(rays.optical_path, entry_x + thickness + index * inside)
    angle_inside = np.arctan2(rays.y - height, rays.x - entry_x)  # [rad]
    # angles of the outward normals with the axis
    front, rear = np.arcsin(-height / radius_1), np.arcsin(rays.y / -radius_2)  # [rad]
    assert np.allclose(np.sin(front), index * np.sin(front - angle_inside))
    angle_outside = np.arctan2(rays.direction_y, rays.direction_x)  # [rad]
    assert np.allclose(np.sin(angle_outside - rear), index * np.sin(angle_inside - rear))


def test_the_rays_of_a_mirror_cross_the_axis_where_geometry_says():
    radius = 80.0
    rays = rays_from_mirror(radius, 40.0, 1.0)
    crossing = rays.x - rays.y * rays.direction_x / np.where(
        rays.direction_y == 0, math.nan, rays.direction_y
    )
    angle = np.arcsin(rays.entry_height / radius)  # [rad]
    assert np.allclose(crossing[1:], (radius - radius / (2 * np.cos(angle)))[1:])
    # paraxial, a little closer because of the aberration
    assert 0.9 * 40.0 < expected_focus_of_mirror(radius, 20.0, 1.0) < 40.0


def test_total_reflection_and_the_rim_take_the_outer_rays_away():
    """Light from the flat side leaves a plano-convex Lens only up to sin θ = 1/n."""
    index, radius = 1.5, 30.0
    rays = rays_through_lens(math.inf, -radius, 20.0, 28.0, index, 1.0)
    assert rays.entry_height[-1] == pytest.approx(radius / index, rel=1e-6)
    assert np.all(np.isfinite(rays.transmission))
    # in a thick one, diverging rays end at the rim
    rays = rays_through_lens(-40.0, -35.0, 20.0, 20.0, index, 1.0)
    assert rays.entry_height[-1] < 19.0
    assert abs(rays.y[-1]) == pytest.approx(20.0, rel=1e-6)


# ============================================
# THE SEARCH
# ============================================


def test_the_search_finds_the_highest_of_all_points_on_the_axis():
    """Against a scan of the whole axis with four times as many rays, for Lenses of any form."""
    generator = np.random.default_rng(4)
    found = 0
    while found < 25:
        half_aperture = 10 ** generator.uniform(0.7, 1.7)
        curvatures = generator.uniform(-0.8, 0.8, 2) / half_aperture
        thickness = half_aperture * generator.uniform(0.9, 1.5)
        index = generator.uniform(1.3, 1.9)
        sizes = (1 / curvatures[0], 1 / curvatures[1], thickness, half_aperture, index, 1.0)
        peak = expected_focus_of_lens(*sizes)
        if peak is None:
            continue
        found += 1
        distances = 1 / np.linspace(1 / (3 * peak + 50), 1.0, 6000)
        fine = np.linspace(max(peak - 3.0, 1.0), peak + 3.0, 601)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(expected_focus, "RAYS_PER_WAVELENGTH", 12.0)
            rays = rays_through_lens(*sizes)
        best = axial_intensity(rays, fine, 1.0).max()
        assert axial_intensity(rays, distances, 1.0).max() <= best * 1.002
        assert axial_intensity(rays, np.array([peak]), 1.0)[0] >= best * 0.998


def test_no_focus_where_the_brightest_point_is_not_made_by_the_lens():
    # Fresnel number 0.3: the slit alone would do nearly the same
    assert expected_focus_of_lens(600.0, -600.0, 3.0, 13.4, 1.5, 1.0) is None
    # diverging
    assert expected_focus_of_lens(-60.0, 60.0, 3.0, 20.0, 1.5, 1.0) is None
    # a flat plate
    assert expected_focus_of_lens(math.inf, math.inf, 3.0, 20.0, 1.5, 1.0) is None
    # a ball with n = 2 focuses on its own rear surface
    assert expected_focus_of_lens(30.0, -30.0, 60.0, 15.0, 2.0, 1.0) is None
    # far too large to be calculated in time
    assert expected_focus_of_lens(3e6, -3e6, 1e6, 1e6, 1.5, 1.0) is None


def test_a_focus_is_brighter_than_an_empty_opening_could_be():
    """Bending the surface slowly, the dot appears where the light is as bright as required."""
    for radius in np.linspace(150.0, 800.0, 40):
        sizes = (radius, math.inf, 3.0, 15.0, 1.5, 1.0)
        peak = expected_focus_of_lens(*sizes)
        rays = rays_through_lens(*sizes)
        if peak is None:
            whole = axial_intensity(rays, np.linspace(5.0, 2000.0, 3000), 1.0)
            assert whole.max() < MINIMUM_BRIGHTNESS * 1.001
        else:
            assert axial_intensity(rays, np.array([peak]), 1.0)[0] >= MINIMUM_BRIGHTNESS * 0.999
    assert peak is None


def test_the_result_scales_with_all_lengths():
    """So no length is compared with a bare number: a dimensional check."""
    sizes = (50.0, 110.0, 9.0, 20.0)
    in_wavelengths = expected_focus_of_lens(*sizes, 1.5, 1.0)
    in_metres = expected_focus_of_lens(*(size * 550e-9 for size in sizes), 1.5, 550e-9)
    assert in_metres == pytest.approx(in_wavelengths * 550e-9, rel=1e-9, abs=0)
    mirror = expected_focus_of_mirror(80.0, 20.0, 1.0)
    assert expected_focus_of_mirror(80.0 * 550e-9, 20.0 * 550e-9, 550e-9) == pytest.approx(
        mirror * 550e-9, rel=1e-9, abs=0
    )
