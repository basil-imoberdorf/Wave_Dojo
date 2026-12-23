"""Study: do the two showcases of optical design convince? (WP3.7)

The Cooke triplet beside a single Lens of the same focal length, and a telescope of seven Lenses.
The study builds both setups, Precomputes them, and compares the steady wave with a calculation that
doesn't use the solver.

Parts:
    numbers   simulated and calculated numbers side by side, at 10 and 12 cells per wavelength
    pictures  pictures for the user, at 10 cells per wavelength, in ``docs/images/showcases``

**The calculation** follows exact rays through all surfaces (Snell's law, Fresnel transmission for
TE) and takes Kirchhoff's integral in 2D behind the last one. In the telescope the light passes a
focus on its way, so the integral is taken twice (``waves_behind_telescope``). It leaves out light
that is reflected twice, light that passes beside the Lenses, and diffraction at the rims inside a
group of Lenses. "Calculated for the grid" uses the refractive indices and the wavelength that waves
have on the grid (SPEC §3.3): at 10 cells per wavelength N-SK16 has 1.630 instead of 1.623.

**What it showed** (WP3.7, RTX 2070 SUPER; all numbers are in the notes of WP3.7):

- **The triplet convinces.** Both of its beams are sharp in the image plane: 1.7 and 2.2 µm wide at
  half the peak, with 94% or more of their highest Intensity. The 20° beam of the single Lens is
  4.5 µm wide there, with 34% of it.
- **The single Lens isn't blurred, its image is curved.** Its 20° beam has a sharp focus too, twice
  as bright as the triplet's, but 23 µm in front of the image plane. On the axis both are equally
  sharp, and the single Lens is brighter: the triplet's six surfaces cost it a third of the light.
- **The telescope works, but it shows less.** A star at 2° leaves at −8.6°, as calculated.
  Diffraction spreads the light behind it by 3 to 4°, so the outgoing beam isn't as parallel as its
  rays. Gaussian Beams (w₀ = 13 µm) show the path of the light much more clearly than Line Sources
  of 40 µm, whose ends diffract. Both stars at once make fringes, so they are better shown one at a
  time.
- **Simulation and calculation agree** within 3% in the peaks of the foci, if one beam is on. The
  brightest points are up to 2.5 µm apart: these foci are so long that 1 to 2% of Intensity moves
  them that far.
- **The reflections don't spoil either showcase.** In the triplet with both beams on, reflected and
  stray light changes the peaks by up to 9%. Behind the telescope the Gaussian Beam on the axis has
  the calculated profile within 0.5%, as long as only the direct light is there (865 Periods). Light
  reflected twice inside the objective or the eyepiece follows from about 900 Periods on and changes
  it by 3%.
- **The telescope isn't quite steady after its 1400 Periods.** By then the light reflected at the
  eyepiece has left through the left Edge. The part of it that the objective reflects once more
  arrives behind the telescope only after 2035. With it (2400 Periods, 8.6 s) the profile changes by
  4% for the Gaussian Beams and 6 to 8% for the Line Sources, and the direction by less than 0.01°.

Usage (matplotlib isn't a dependency of the project, and only ``pictures`` needs it):
    uv run --with matplotlib python studies/showcases.py [numbers] [pictures]

Arguments:
    parts  what to do (str): numbers, pictures. Default: both, about 4 minutes
"""

import argparse
import contextlib
import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wave_dojo.app import Simulation
from wave_dojo.app.calibration import default_calibration_path, load_calibration
from wave_dojo.app.colormaps import colormap_table
from wave_dojo.app.display_scale import fixed_value_range
from wave_dojo.app.overlays import OverlayStyle, scene_outlines
from wave_dojo.model import (
    MATERIAL_LIBRARY,
    AxisEntry,
    ContinuousWave,
    DisplaySettings,
    GaussianBeam,
    Lens,
    LibraryMaterial,
    LineSource,
    OpticalAxis,
    Pose,
    Project,
    Scene,
    SimulationSettings,
    Source,
    period,
)
from wave_dojo.solver import Quantity
from wave_dojo.solver.cuda_driver import device_name
from wave_dojo.solver.scheme import discrete_angular_frequency

MICROMETRE = 1e-6  # [m]
WAVELENGTH = 550e-9  # [m] Design Wavelength, green
CELLS_PER_WAVELENGTH = (10, 12)  # [-] the default, and finer to see what the grid contributes
PICTURE_FOLDER = Path(__file__).resolve().parents[1] / "docs" / "images" / "showcases"


# ============================================
# THE LENSES
# ============================================


@dataclass(frozen=True)
class LensData:
    """One row of a lens table. The radii are positive if the centre of curvature is behind."""

    radius_1: float  # [m]
    radius_2: float  # [m]
    thickness: float  # [m] on the axis
    clear_aperture: float  # [m]
    glass: str  # name in the Material Library
    gap_behind: float = 0.0  # [m] to the next Lens


def lens_table(*rows: tuple) -> tuple[LensData, ...]:
    """Rows of (R₁, R₂, thickness, clear aperture [µm], glass, Gap behind [µm]) in SI units."""
    return tuple(
        LensData(*(value * MICROMETRE for value in row[:4]), row[4], row[5] * MICROMETRE)
        for row in rows
    )


# A Cooke triplet, f = 100 µm: twice the published one, read in µm
TRIPLET = lens_table(
    (44.027, -871.52, 6.518, 44.0, "N-SK16", 12.015),
    (-44.427, 40.584, 2.000, 30.0, "F2", 9.501),
    (159.367, -36.791, 5.904, 36.0, "N-SK16", 0.0),
)
SINGLE_LENS = lens_table((102.8, -102.8, 6.0, 36.0, "N-BK7", 0.0))  # f = 100 µm too
IMAGE_DISTANCE = {"triplet": 84.8e-6, "single": 98.1e-6}  # [m] behind the last vertex

# The telescope: a cemented triplet as the objective, and a symmetrical Plössl eyepiece
OBJECTIVE = lens_table(
    (120.00, 63.43, 2.857, 41.0, "N-ZK7", 0.0),
    (63.43, -138.86, 5.429, 41.0, "S-FPL53", 0.0),
    (-138.86, -537.14, 2.857, 41.0, "N-ZK7", 330.04),
)
EYEPIECE = lens_table(
    (math.inf, 55.0, 2.5, 36.0, "F2", 0.0),
    (55.0, -55.0, 9.0, 36.0, "N-BK7", 1.0),
    (55.0, -55.0, 9.0, 36.0, "N-BK7", 0.0),
    (-55.0, math.inf, 2.5, 36.0, "F2", 0.0),
)
TELESCOPE = OBJECTIVE + EYEPIECE


def length_of(lenses: tuple[LensData, ...]) -> float:
    """From the first vertex to the last [m]."""
    return sum(lens.thickness for lens in lenses) + sum(lens.gap_behind for lens in lenses[:-1])


# ============================================
# THE TWO SETUPS
# x runs from the left Edge. The Optical Axis is horizontal, at half the height of the Scene.
# ============================================

TRIPLET_SCENE_SIZE = (172e-6, 96e-6)  # [m]
IMAGE_PLANE_X = 152e-6  # [m] where both the triplet and the single Lens have it
BEAM_WAIST = 16e-6  # [m] w₀
FIELD_ANGLE = math.radians(20.0)  # [rad] of the tilted beam
STRAIGHT_SOURCE_X = 18e-6  # [m]
TILTED_SOURCE_DISTANCE = 38e-6  # [m] from the middle of the triplet's second Lens
TRIPLET_DURATION = 400.0  # [Periods]

TELESCOPE_SCENE_SIZE = (462e-6, 60e-6)  # [m]
TELESCOPE_FRONT_X = 15e-6  # [m] of the first vertex
TELESCOPE_BEAMS = {  # as planned, and as recommended (see "What it showed")
    "line": LineSource(length=40e-6, one_sided=True),
    "gaussian": GaussianBeam(waist=13e-6, one_sided=True),
}
TELESCOPE_SOURCE_X = 6e-6  # [m]
STAR_ANGLE = math.radians(2.0)  # [rad] of the tilted beam
TELESCOPE_DURATION = 1400.0  # [Periods] light reflected by the eyepiece has left the Scene


def optical_axis(lenses: tuple[LensData, ...], front_x: float, y: float) -> OpticalAxis:
    """An Optical Axis from the left Edge with the Lenses on it, the first vertex at front_x [m]."""
    gaps = (front_x, *(lens.gap_behind for lens in lenses[:-1]))  # [m]
    return OpticalAxis(
        pose=Pose(0.0, y),
        entries=tuple(
            AxisEntry(
                gap=gap,
                element=Lens(
                    name=f"Lens {number}",
                    radius_1=lens.radius_1,
                    radius_2=lens.radius_2,
                    centre_thickness=lens.thickness,
                    clear_aperture=lens.clear_aperture,
                    material=LibraryMaterial(name=lens.glass),
                ),
            )
            for number, (gap, lens) in enumerate(zip(gaps, lenses, strict=True), start=1)
        ),
    )


def source(name: str, x: float, y: float, angle: float, shape) -> Source:
    """A Continuous Wave of amplitude 1 that leaves (x, y) [m] at an angle [rad]."""
    return Source(
        name=name,
        pose=Pose(x, y, angle),
        amplitude=1.0,
        shape=shape,
        time_signal=ContinuousWave.with_default_ramp(WAVELENGTH),
    )


def project(
    size: tuple[float, float],
    lenses: tuple[LensData, ...],
    front_x: float,
    sources: list[Source],
    duration: float,
    cells_per_wavelength: float,
) -> Project:
    """A Scene of a size [m] for a duration [Periods]."""
    scene = Scene(
        width=size[0],
        height=size[1],
        cell_size=WAVELENGTH / cells_per_wavelength,
        design_wavelength=WAVELENGTH,
        optical_elements=(optical_axis(lenses, front_x, size[1] / 2),),
        sources=tuple(sources),
    )
    return Project(
        scene=scene, simulation=SimulationSettings(duration=duration * period(WAVELENGTH))
    )


def triplet_front_x(name: str) -> float:
    """Where the first vertex is [m], so that the image plane of both is at the same place."""
    lenses = {"triplet": TRIPLET, "single": SINGLE_LENS}[name]
    return IMAGE_PLANE_X - IMAGE_DISTANCE[name] - length_of(lenses)


def triplet_sources() -> dict[str, Source]:
    """The two Gaussian Beams. The tilted one is aimed at the middle of the second Lens."""
    centre_y = TRIPLET_SCENE_SIZE[1] / 2  # [m]
    first, second, _ = TRIPLET
    aim_x = triplet_front_x("triplet") + first.thickness + first.gap_behind + second.thickness / 2
    beam = GaussianBeam(waist=BEAM_WAIST, one_sided=True)
    return {
        "straight": source("Straight beam", STRAIGHT_SOURCE_X, centre_y, 0.0, beam),
        "tilted": source(
            "20° beam",
            aim_x - TILTED_SOURCE_DISTANCE * math.cos(FIELD_ANGLE),
            centre_y - TILTED_SOURCE_DISTANCE * math.sin(FIELD_ANGLE),
            FIELD_ANGLE,
            beam,
        ),
    }


def triplet_project(name: str, beams: tuple[str, ...], cells_per_wavelength: float) -> Project:
    """The Cooke triplet or the single Lens (name: "triplet", "single") with some of the beams."""
    sources = triplet_sources()
    return project(
        TRIPLET_SCENE_SIZE,
        {"triplet": TRIPLET, "single": SINGLE_LENS}[name],
        triplet_front_x(name),
        [sources[beam] for beam in beams],
        TRIPLET_DURATION,
        cells_per_wavelength,
    )


def telescope_sources(kind: str) -> dict[str, Source]:
    """The light of two stars, along the axis and at 2° through the middle of the first Lens, as one
    kind of ``TELESCOPE_BEAMS``."""
    centre_y = TELESCOPE_SCENE_SIZE[1] / 2  # [m]
    beam = TELESCOPE_BEAMS[kind]
    lead = TELESCOPE_FRONT_X - TELESCOPE_SOURCE_X  # [m]
    return {
        "straight": source("Star on the axis", TELESCOPE_SOURCE_X, centre_y, 0.0, beam),
        "tilted": source(
            "Star at 2°",
            TELESCOPE_SOURCE_X,
            centre_y - lead * math.tan(STAR_ANGLE),
            STAR_ANGLE,
            beam,
        ),
    }


def telescope_project(kind: str, beams: tuple[str, ...], cells_per_wavelength: float) -> Project:
    """The telescope with some of the beams ("straight", "tilted")."""
    sources = telescope_sources(kind)
    return project(
        TELESCOPE_SCENE_SIZE,
        TELESCOPE,
        TELESCOPE_FRONT_X,
        [sources[beam] for beam in beams],
        TELESCOPE_DURATION,
        cells_per_wavelength,
    )


# ============================================
# CALCULATION: rays through all surfaces, and diffraction behind the last one
# ============================================


@dataclass(frozen=True)
class Optics:
    """Wavelength and refractive indices to calculate with: the real ones, or those that waves have
    on a grid, where glass is a little denser and the wavelength in vacuum a little longer."""

    wavelength: float  # [m] in vacuum
    indices: dict[str, float]  # [-] glass name: n


REAL_OPTICS = Optics(
    WAVELENGTH,
    {name: entry.refractive_index(WAVELENGTH) for name, entry in MATERIAL_LIBRARY.items()},
)


def grid_optics(cells_per_wavelength: float) -> Optics:
    """What the solver's waves see, along x, from its dispersion relation (SPEC §3.3)."""
    cell_size = WAVELENGTH / cells_per_wavelength  # [m]
    frequency = 2 * math.pi * period(WAVELENGTH) ** -1  # [rad/s]

    def wavenumber(index: float) -> float:
        low, high = 0.0, 1.5 * index * 2 * math.pi / WAVELENGTH  # [rad/m]
        for _ in range(60):
            middle = (low + high) / 2
            too_low = discrete_angular_frequency(middle, 0.0, cell_size, index) < frequency
            low, high = (middle, high) if too_low else (low, middle)
        return (low + high) / 2

    vacuum = wavenumber(1.0)  # [rad/m]
    return Optics(
        2 * math.pi / vacuum,
        {name: wavenumber(index) / vacuum for name, index in REAL_OPTICS.indices.items()},
    )


@dataclass(frozen=True)
class Surface:
    x: float  # [m] vertex
    curvature: float  # [1/m] 1/R
    half_aperture: float  # [m]
    index_behind: float  # [-]


def surfaces_of(lenses: tuple[LensData, ...], front_x: float, optics: Optics) -> list[Surface]:
    """The surfaces in the order in which light meets them. Two cemented ones become one."""
    surfaces = []
    x = front_x  # [m]
    for number, lens in enumerate(lenses):
        cemented = number > 0 and lenses[number - 1].gap_behind == 0.0
        if cemented:
            surfaces.pop()
        index = optics.indices[lens.glass]
        half = lens.clear_aperture / 2  # [m]
        surfaces.append(Surface(x, 1 / lens.radius_1, half, index))
        surfaces.append(Surface(x + lens.thickness, 1 / lens.radius_2, half, 1.0))
        x += lens.thickness + lens.gap_behind
    return surfaces


@dataclass(frozen=True)
class Rays:
    """Rays that came through, where they leave the last surface. y counts from the axis."""

    x: np.ndarray  # [m]
    y: np.ndarray  # [m]
    direction_x: np.ndarray  # [-] unit vector
    direction_y: np.ndarray  # [-]
    normal_x: np.ndarray  # [-] unit vector across the surface
    normal_y: np.ndarray  # [-]
    optical_path: np.ndarray  # [m] since the Source
    power: np.ndarray  # [u² m] that the ray stands for
    transmission: np.ndarray  # [-] part of its power that came through all surfaces

    @property
    def angle(self) -> np.ndarray:
        """[rad] to the axis."""
        return np.arctan2(self.direction_y, self.direction_x)


RAY_COUNT = 1601  # [-] along the Source


def rays_from(light: Source, scene_height: float, surfaces: list[Surface]) -> Rays:
    """Trace the light of a Source through the surfaces, exactly: Snell's law and the Fresnel
    transmission (TE) at each. Rays that miss a clear aperture are left out."""
    along = np.linspace(-0.5, 0.5, RAY_COUNT) * light.shape.length  # [m] along the Source
    amplitude = np.full(RAY_COUNT, light.amplitude)  # [u]
    if isinstance(light.shape, GaussianBeam):
        amplitude = amplitude * np.exp(-((along / light.shape.waist) ** 2))
    power = amplitude**2 * (along[1] - along[0])  # [u² m]
    x = light.pose.x - along * math.sin(light.pose.angle)  # [m]
    y = light.pose.y - scene_height / 2 + along * math.cos(light.pose.angle)  # [m]
    direction_x = np.full(RAY_COUNT, math.cos(light.pose.angle))
    direction_y = np.full(RAY_COUNT, math.sin(light.pose.angle))
    normal_x, normal_y = np.ones(RAY_COUNT), np.zeros(RAY_COUNT)
    optical_path = np.zeros(RAY_COUNT)  # [m]
    transmission = np.ones(RAY_COUNT)
    index = 1.0  # [-]
    through = np.ones(RAY_COUNT, dtype=bool)
    with np.errstate(invalid="ignore"):  # rays that miss a surface become NaN
        for surface in surfaces:
            # the surface is x = c (x² + y²) / 2, from its own vertex (as in expected_focus.py)
            c = surface.curvature  # [1/m]
            x = x - surface.x
            linear = direction_x - c * (x * direction_x + y * direction_y)  # [-]
            constant = c / 2 * (x**2 + y**2) - x  # [m]
            path = 2 * constant / (linear + np.sqrt(linear**2 - 2 * c * constant))  # [m]
            x, y = x + path * direction_x, y + path * direction_y
            optical_path = optical_path + index * path
            through &= np.abs(y) <= surface.half_aperture
            normal_x, normal_y = 1 - c * x, -c * y
            cos_in = direction_x * normal_x + direction_y * normal_y
            ratio = index / surface.index_behind  # [-]
            cos_out = np.sqrt(1 - ratio**2 * (1 - cos_in**2))
            turn = cos_out - ratio * cos_in
            direction_x = ratio * direction_x + turn * normal_x
            direction_y = ratio * direction_y + turn * normal_y
            arriving, leaving = index * cos_in, surface.index_behind * cos_out
            transmission = transmission * 4 * arriving * leaving / (arriving + leaving) ** 2
            index = surface.index_behind
            x = x + surface.x
    through &= np.isfinite(x)
    return Rays(
        *(
            values[through]
            for values in (
                x,
                y,
                direction_x,
                direction_y,
                normal_x,
                normal_y,
                optical_path,
                power,
                transmission,
            )
        )
    )


def waves_behind(rays: Rays, x: np.ndarray, y: np.ndarray, wavelength: float) -> np.ndarray:
    """The complex wave [u] at every pair of x [m] and y [m], as an array [x, y]: Kirchhoff's
    diffraction integral in 2D over the last surface, as in ``app/expected_focus.py``.

    A ray of the power P that covers ds of the surface has |U|² cos θ_ray ds = P T there."""
    # signed: rays that have crossed their neighbours are behind by a quarter of a wave
    covered = np.gradient(rays.y) / rays.normal_x  # [m] ds
    cos_ray = rays.direction_x * rays.normal_x + rays.direction_y * rays.normal_y  # [-]
    contribution = np.sqrt(rays.power * rays.transmission * np.abs(covered) / cos_ray)  # [u m]
    wavenumber = 2 * math.pi / wavelength  # [rad/m]
    phase = wavenumber * rays.optical_path - np.where(covered < 0, math.pi / 2, 0.0) - math.pi / 4
    waves = np.empty((x.size, y.size), dtype=complex)
    for index, position in enumerate(x):
        along = position - rays.x  # [m]
        across = y[:, None] - rays.y  # [m]
        distance = np.hypot(along, across)  # [m]
        cos_point = (along * rays.normal_x + across * rays.normal_y) / distance  # [-]
        waves[index] = (
            contribution
            * (cos_ray + cos_point)
            / 2
            / np.sqrt(wavelength * distance)
            * np.exp(1j * (phase + wavenumber * distance))
        ).sum(axis=1)
    return waves


def ray_matrix(surfaces: list[Surface]) -> np.ndarray:
    """From the first vertex to the last, for rays close to the axis. It acts on
    (y [m], n · angle [rad])."""
    matrix = np.eye(2)
    index = 1.0  # [-]
    for number, surface in enumerate(surfaces):
        power = (surface.index_behind - index) * surface.curvature  # [1/m]
        matrix = np.array([[1.0, 0.0], [-power, 1.0]]) @ matrix
        index = surface.index_behind
        if number < len(surfaces) - 1:
            distance = surfaces[number + 1].x - surface.x  # [m]
            matrix = np.array([[1.0, distance / index], [0.0, 1.0]]) @ matrix
    return matrix


def reversed_surfaces(surfaces: list[Surface]) -> list[Surface]:
    """The same surfaces for light from behind. x runs the other way, from the last vertex."""
    indices = [1.0, *(surface.index_behind for surface in surfaces)]  # [-]
    last = surfaces[-1].x  # [m]
    return [
        Surface(last - surface.x, -surface.curvature, surface.half_aperture, index)
        for surface, index in reversed(list(zip(surfaces, indices[:-1], strict=True)))
    ]


EYEPIECE_SAMPLE_SPACING = 0.05e-6  # [m]
EXIT_ANGLES = np.radians(np.arange(-35.0, 35.0, 0.1))  # [rad] far more than the light takes


def waves_behind_telescope(light: Source, x: np.ndarray, y: np.ndarray, optics: Optics):
    """The complex wave [u] behind the eyepiece, as an array [x, y], up to a constant phase.

    Between objective and eyepiece the light is close to its focus, where rays say nothing about
    the wave. So the wave goes in two steps: Kirchhoff's integral from the objective to the flat
    front of the eyepiece, and from there to the directions in which it leaves. How much of it
    leaves in one direction follows by reciprocity: a plane wave of that direction is sent backwards
    through the eyepiece, by exact rays, which are far from any focus there. The overlap of the wave
    that arrives with this one is the plane wave that leaves. All directions together are the wave
    behind the eyepiece. So its aberrations and all its rims are included."""
    surfaces = surfaces_of(TELESCOPE, TELESCOPE_FRONT_X, optics)
    first = 1 + len(OBJECTIVE)  # its three Lenses are cemented and have four surfaces
    objective, eyepiece = surfaces[:first], surfaces[first:]
    rays = rays_from(light, TELESCOPE_SCENE_SIZE[1], objective)
    half = eyepiece[0].half_aperture  # [m]
    front = np.arange(-half, half, EYEPIECE_SAMPLE_SPACING)  # [m]
    arriving = waves_behind(rays, np.array([eyepiece[0].x]), front, optics.wavelength)[0]
    wavenumber = 2 * math.pi / optics.wavelength  # [rad/m]
    distance = 20e-6  # [m] of the backward Source from the last vertex
    leaving = np.zeros(EXIT_ANGLES.size, dtype=complex)  # [u m] ∫ U exp(−i k y sin θ) dy
    for number, angle in enumerate(EXIT_ANGLES):
        backward = source(
            "",
            -distance * math.cos(angle),
            distance * math.sin(angle),
            -angle,
            LineSource(length=4 * half),
        )
        traced = rays_from(backward, 0.0, reversed_surfaces(eyepiece))
        if traced.y.size < 2:
            continue
        order = np.argsort(traced.y)
        # |G|² cos θ_ray dy = P T, as in ``waves_behind``, and once more cos θ_ray for the flux
        covered = np.abs(np.gradient(traced.y))  # [m]
        amplitude = np.sqrt(traced.power * traced.transmission / covered * traced.direction_x)
        within = (front >= traced.y.min()) & (front <= traced.y.max())
        path = np.interp(front[within], traced.y[order], traced.optical_path[order])  # [m]
        backward_wave = np.interp(front[within], traced.y[order], amplitude[order]) * np.exp(
            1j * wavenumber * (path - distance)
        )
        leaving[number] = (arriving[within] * backward_wave).sum() * EYEPIECE_SAMPLE_SPACING
    leaving /= np.sqrt(np.cos(EXIT_ANGLES))  # the overlap is a flux, across the direction
    step = (EXIT_ANGLES[1] - EXIT_ANGLES[0]) * np.cos(EXIT_ANGLES)  # [-] d(sin θ)
    waves = np.empty((x.size, y.size), dtype=complex)
    for number, position in enumerate(x - eyepiece[-1].x):
        path = position * np.cos(EXIT_ANGLES) + y[:, None] * np.sin(EXIT_ANGLES)  # [m]
        waves[number] = (leaving * step * np.exp(1j * wavenumber * path)).sum(axis=1)
    return waves * wavenumber / (2 * math.pi)


# ============================================
# SIMULATION
# ============================================


@dataclass(frozen=True)
class Lines:
    """Complex amplitudes [u] of the steady wave on upright lines through the centres of cells."""

    x: np.ndarray  # [m] from the left Edge
    y: np.ndarray  # [m] from the axis
    waves: np.ndarray  # [u] (x, y)


def cell_centres(first: float, last: float, spacing: float, cell_size: float) -> np.ndarray:
    """Centres of cells [m] between two positions [m], about a spacing [m] apart."""
    step = max(1, round(spacing / cell_size))  # [cells]
    return (np.arange(math.ceil(first / cell_size), math.floor(last / cell_size), step) + 0.5) * (
        cell_size
    )


def steady_wave(simulation: Simulation, x: np.ndarray, height: float) -> Lines:
    """The steady wave at the end of the Precompute on upright lines at x [m], through the whole
    Scene of a height [m]. Its amplitude and phase come from a fit to the last two Periods."""
    solver = simulation.solver
    cell_size = solver.medium.cell_size  # [m]
    y = cell_centres(0.0, height, cell_size, cell_size)
    phase_per_step = solver.sources[0].phase_per_step  # [rad]
    last = simulation.result.last_step
    steps = range(last - round(4 * math.pi / phase_per_step), last + 1)
    phases = np.array(steps) * phase_per_step  # [rad]
    # least squares for u = Re(U) cos + Im(U) sin + constant: U is a weighted sum of the samples
    basis = np.column_stack([np.cos(phases), np.sin(phases), np.ones(phases.size)])
    weights = np.linalg.pinv(basis)
    waves = np.zeros((x.size, y.size), dtype=complex)
    for step, weight in zip(steps, weights[0] + 1j * weights[1], strict=True):
        simulation.seek(step)
        for index, position in enumerate(x):
            waves[index] += weight * solver.sample_line((position, y[0]), (position, y[-1]), y.size)
    return Lines(x, y - height / 2, waves)


def run(simulation: Simulation, showcase: Project, label: str) -> None:
    """Precompute a Project, and print what it costs and which overlaps are reported."""
    estimate = simulation.estimate(showcase)
    result = simulation.precompute(showcase)
    layout = estimate.layout
    elements = showcase.scene.placed_optical_elements()
    print(
        f"{label}: {layout.visible_cells_x} x {layout.visible_cells_y} visible cells, "
        f"{estimate.cells_per_wavelength:.1f} cells per wavelength in the densest glass, "
        f"{result.total_steps} steps"
    )
    if estimate.precompute_time is not None:
        print(f"  estimated {estimate.precompute_time:.2f} s, took {result.elapsed_time:.2f} s")
    for warning in estimate.warnings:
        print(f"  warning: {warning}")
    for overlap in result.overlaps:
        print(
            f"  overlap: {elements[overlap.lower_index].name} and "
            f"{elements[overlap.upper_index].name}, {overlap.area / MICROMETRE**2:.4f} µm²"
        )


# ============================================
# NUMBERS
# ============================================


def width_at_half(y: np.ndarray, intensity: np.ndarray) -> float:
    """Full width [m] at half of the highest value, by linear interpolation. NaN: no fall to half
    on both sides."""
    peak = int(np.argmax(intensity))
    half = intensity[peak] / 2
    below = np.flatnonzero(intensity < half)
    if not (below.size and below[0] < peak < below[-1]):
        return math.nan
    left = below[below < peak][-1]
    right = below[below > peak][0]
    rising = (half - intensity[left]) / (intensity[left + 1] - intensity[left])
    falling = (half - intensity[right]) / (intensity[right - 1] - intensity[right])
    return float((y[right] - falling * (y[1] - y[0])) - (y[left] + rising * (y[1] - y[0])))


def source_power(light: Source) -> float:
    """∫ A² ds along the Source [u² m]."""
    if isinstance(light.shape, GaussianBeam):
        return light.amplitude**2 * light.shape.waist * math.sqrt(math.pi / 2)
    return light.amplitude**2 * light.shape.length


@dataclass(frozen=True)
class Focus:
    """The numbers of one focus. Intensities are |U|² [u²], that of the Source being 1."""

    shift: float  # [m] of the brightest point from the image plane, negative: in front of it
    peak_height: float  # [m] of the brightest point from the axis
    peak: float  # [u²] there
    share: float  # [-] highest intensity in the image plane, relative to that
    width: float  # [m] at half the peak, in the image plane
    height: float  # [m] of the highest intensity in the image plane, from the axis
    power: float  # [-] part of the Source's power that arrives there

    def __str__(self) -> str:
        return (
            f"{self.shift / MICROMETRE:+7.1f} {self.peak:7.2f} {self.share:7.0%} "
            f"{self.peak * self.share:9.2f} {self.width / MICROMETRE:8.2f} "
            f"{self.height / MICROMETRE:+8.2f} {self.power:7.0%}"
        )


FOCUS_HEADINGS = (
    f"{'':34}{'brightest':>9}{'peak':>6}{'image plane:':>14}{'':>4}{'width':>7}{'height':>9}"
    f"{'power':>8}\n{'':34}{'at [µm]':>9}{'[A²]':>6}{'share':>8}{'[A²]':>10}{'[µm]':>9}{'[µm]':>9}"
)
FOCUS_WINDOWS = {"straight": (-12e-6, 12e-6), "tilted": (20e-6, 47e-6)}  # [m] y from the axis
FOCUS_RANGE = (-34e-6, 14e-6)  # [m] x from the image plane
FOCUS_LINE_SPACING = 0.55e-6  # [m]
BEAM_ANGLES = {"straight": 0.0, "tilted": FIELD_ANGLE}  # [rad]


def focus_of(lines: Lines, beam: str) -> Focus:
    """The numbers of the focus of one beam, from lines around the image plane."""
    low, high = FOCUS_WINDOWS[beam]
    inside = (lines.y >= low) & (lines.y <= high)
    y = lines.y[inside]
    intensity = np.abs(lines.waves[:, inside]) ** 2  # [u²]
    brightest = intensity.max(axis=1)
    index = int(np.argmax(brightest))
    left, middle, right = brightest[index - 1 : index + 2]
    offset = 0.5 * (left - right) / (left - 2 * middle + right)  # [samples] parabola
    peak = middle - 0.25 * (left - right) * offset
    plane = intensity[int(np.argmin(np.abs(lines.x - IMAGE_PLANE_X)))]
    power = plane.sum() * (y[1] - y[0]) * math.cos(BEAM_ANGLES[beam])  # [u² m] across the beam
    return Focus(
        shift=lines.x[index] + offset * (lines.x[1] - lines.x[0]) - IMAGE_PLANE_X,
        peak_height=float(y[np.argmax(intensity[index])]),
        peak=peak,
        share=plane.max() / peak,
        width=width_at_half(y, plane),
        height=float(y[np.argmax(plane)]),
        power=power / source_power(triplet_sources()[beam]),
    )


def calculated_focus_lines(name: str, beam: str, x: np.ndarray, optics: Optics) -> Lines:
    """The calculated wave of one beam around its focus, at some x [m]."""
    lenses = {"triplet": TRIPLET, "single": SINGLE_LENS}[name]
    surfaces = surfaces_of(lenses, triplet_front_x(name), optics)
    rays = rays_from(triplet_sources()[beam], TRIPLET_SCENE_SIZE[1], surfaces)
    y = np.arange(*FOCUS_WINDOWS[beam], 0.05e-6)  # [m]
    return Lines(x, y, waves_behind(rays, x, y, optics.wavelength))


def compare_triplet(simulation: Simulation, cells_per_wavelength: float) -> None:
    """The triplet and the single Lens: simulated with each beam alone and with both, and
    calculated with the real and with the grid's refractive indices."""
    x = cell_centres(
        IMAGE_PLANE_X + FOCUS_RANGE[0],
        IMAGE_PLANE_X + FOCUS_RANGE[1],
        FOCUS_LINE_SPACING,
        WAVELENGTH / cells_per_wavelength,
    )
    for name in ("triplet", "single"):
        waves = {}
        for beams in (("straight", "tilted"), ("straight",), ("tilted",)):
            showcase = triplet_project(name, beams, cells_per_wavelength)
            run(simulation, showcase, f"{name}, {' and '.join(beams)}")
            waves[beams] = steady_wave(simulation, x, TRIPLET_SCENE_SIZE[1])
        print(FOCUS_HEADINGS)
        for beam in ("straight", "tilted"):
            rows = {
                "calculated": calculated_focus_lines(name, beam, x, REAL_OPTICS),
                "calculated for the grid": calculated_focus_lines(
                    name, beam, x, grid_optics(cells_per_wavelength)
                ),
                "simulated, alone": waves[(beam,)],
                "simulated, both beams on": waves[("straight", "tilted")],
            }
            for label, lines in rows.items():
                print(f"{beam:9}{label:25}{focus_of(lines, beam)}")


# Far behind the eyepiece only the direction counts: the direction in which most light leaves, and
# how far diffraction spreads it. An angle is measured from the axis, positive is up.
DIRECTIONS = np.radians(np.linspace(-20.0, 20.0, 4001))  # [rad]


def brightness_by_direction(lines: Lines, index: int, wavelength: float) -> np.ndarray:
    """|∫ U exp(−i k y sin θ) dy|² of one line for all ``DIRECTIONS`` θ, relative to the highest."""
    phases = 2 * math.pi / wavelength * np.sin(DIRECTIONS)[:, None] * lines.y  # [rad]
    brightness = np.abs((np.exp(-1j * phases) * lines.waves[index]).sum(axis=1)) ** 2
    return brightness / brightness.max()


BEAM_REACH = 14e-6  # [m] from the axis: the beam is well within this in the exit pupil


def beam_only(lines: Lines) -> Lines:
    """The last line without the weak light far from the axis (0.1 to 1% of the peak), which isn't
    part of the beam. With it, the brightness by direction shows ripples of up to 30%."""
    beyond = np.clip((np.abs(lines.y) - BEAM_REACH + 3e-6) / 3e-6, 0.0, 1.0)  # [-]
    window = np.cos(math.pi / 2 * beyond) ** 2  # [-] fades out over the last 3 µm
    return Lines(lines.x[-1:], lines.y, lines.waves[-1:] * window)


def direction_of(brightness: np.ndarray) -> tuple[float, float]:
    """The middle between both points at half the highest brightness, and their distance [rad]."""
    peak = int(np.argmax(brightness))
    left = peak - int(np.argmax(brightness[peak::-1] < 0.5))
    right = peak + int(np.argmax(brightness[peak:] < 0.5))
    return (DIRECTIONS[left] + DIRECTIONS[right]) / 2, DIRECTIONS[right] - DIRECTIONS[left]


def last_vertex_x() -> float:
    """Of the telescope [m]."""
    return TELESCOPE_FRONT_X + length_of(TELESCOPE)


def exit_pupil_x() -> float:
    """Where the eyepiece images the front of the objective [m]. There the light of all stars
    passes through the same place, and the eye would be."""
    (_, b), (_, d) = ray_matrix(surfaces_of(TELESCOPE, 0.0, REAL_OPTICS))
    return last_vertex_x() - b / d


def objective_focus_x() -> float:
    """The textbook focal point of the objective [m]."""
    (a, _), (c, _) = ray_matrix(surfaces_of(OBJECTIVE, 0.0, REAL_OPTICS))
    return TELESCOPE_FRONT_X + length_of(OBJECTIVE) - a / c


def telescope_lines_x(cells_per_wavelength: float) -> np.ndarray:
    """x [m] of the two lines to measure along: just behind the Source, and in the exit pupil."""
    cell_size = WAVELENGTH / cells_per_wavelength  # [m]
    return (np.floor(np.array([TELESCOPE_SOURCE_X + 4e-6, exit_pupil_x()]) / cell_size) + 0.5) * (
        cell_size
    )


def describe_beam(lines: Lines, light: Source, optics: Optics) -> str:
    """Direction, spread, width and power of the beam in the last line."""
    lines = beam_only(lines)
    direction, spread = direction_of(brightness_by_direction(lines, -1, optics.wavelength))
    intensity = np.abs(lines.waves[-1]) ** 2  # [u²]
    power = intensity.sum() * (lines.y[1] - lines.y[0]) * math.cos(direction)  # [u² m]
    return (
        f"{math.degrees(direction):+8.2f} {math.degrees(spread):8.2f} "
        f"{width_at_half(lines.y, intensity) / MICROMETRE:8.2f} {power / source_power(light):8.0%}"
    )


def compare_telescope(simulation: Simulation, cells_per_wavelength: float) -> None:
    """The light of each star behind the telescope: simulated, by diffraction, and by rays."""
    x = telescope_lines_x(cells_per_wavelength)
    y = np.arange(-28e-6, 28e-6, 0.05e-6)  # [m]
    grid = grid_optics(cells_per_wavelength)
    rows = []
    for kind in TELESCOPE_BEAMS:
        for beam in ("straight", "tilted"):
            light = telescope_sources(kind)[beam]
            showcase = telescope_project(kind, (beam,), cells_per_wavelength)
            run(simulation, showcase, f"telescope, {kind}, {beam}")
            simulated = steady_wave(simulation, x, TELESCOPE_SCENE_SIZE[1])
            for label, optics in (("calculated", REAL_OPTICS), ("calculated for the grid", grid)):
                calculated = Lines(x[-1:], y, waves_behind_telescope(light, x[-1:], y, optics))
                rows.append((kind, beam, label, describe_beam(calculated, light, optics)))
            rows.append((kind, beam, "simulated", describe_beam(simulated, light, grid)))
    print("behind the telescope, in the exit pupil")
    print(f"{'':43}{'leaves':>8}{'spread':>9}{'width':>9}{'power':>9}")
    print(f"{'':43}{'at [°]':>8}{'[°]':>9}{'[µm]':>9}")
    for kind, beam, label, numbers in rows:
        print(f"{kind:9}{beam:9}{label:25}{numbers}")


def ray_summary() -> None:
    """The numbers of the plan that follow from rays alone."""
    matrix = ray_matrix(surfaces_of(TELESCOPE, 0.0, REAL_OPTICS))
    focus = objective_focus_x() - TELESCOPE_FRONT_X - length_of(OBJECTIVE)  # [m]
    pupil = exit_pupil_x() - last_vertex_x()  # [m]
    print(
        f"telescope: magnification {matrix[1, 1]:.2f}, focal point of the objective "
        f"{focus / MICROMETRE:.2f} µm behind it, exit pupil {pupil / MICROMETRE:.1f} µm behind "
        "the last surface"
    )
    surfaces = surfaces_of(TELESCOPE, TELESCOPE_FRONT_X, REAL_OPTICS)
    for beam, light in telescope_sources("line").items():
        rays = rays_from(light, TELESCOPE_SCENE_SIZE[1], surfaces)
        angles = np.degrees(rays.angle)  # [°]
        width = np.ptp(rays.y) * math.cos(rays.angle.mean())  # [m] across the beam
        print(
            f"  {beam}: rays leave at {angles.min():+.2f}° to {angles.max():+.2f}°, "
            f"{width / MICROMETRE:.2f} µm wide, with {rays.transmission.mean():.0%} of the light"
        )
    for name, lenses in (("triplet", TRIPLET), ("single", SINGLE_LENS), ("objective", OBJECTIVE)):
        surfaces = surfaces_of(lenses, 0.0, REAL_OPTICS)
        (a, _), (c, _) = ray_matrix(surfaces)
        print(
            f"{name}: f = {-1 / c / MICROMETRE:.2f} µm, focal point {-a / c / MICROMETRE:.2f} µm "
            "behind the last vertex"
        )


# ============================================
# PICTURES (matplotlib, which isn't a dependency of the project: see the usage above)
# ============================================

SURFACE, INK, QUIET_INK, LINE = "#191919", "#efefef", "#9c9c9c", "#474747"
SIMULATED, CALCULATED = "#338ced", "#e76624"
OUTLINE_COLOURS = {
    OverlayStyle.TRANSPARENT: "#7fdbff",
    OverlayStyle.SOURCE: "#ffd166",
    OverlayStyle.OPTICAL_AXIS: "#8a8a8a",
}
PICTURE_RESOLUTION = 100  # [px/inch]
PICTURE_CELLS_PER_WAVELENGTH = 10  # [-] as in the application


def prepare_pictures():
    """matplotlib.pyplot with the colours of the application."""
    import matplotlib

    matplotlib.use("Agg")
    matplotlib.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": LINE,
            "axes.labelcolor": QUIET_INK,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titlelocation": "left",
            "xtick.color": QUIET_INK,
            "ytick.color": QUIET_INK,
            "text.color": INK,
            "font.size": 10,
            "legend.frameon": False,
            "savefig.dpi": PICTURE_RESOLUTION,
        }
    )
    import matplotlib.pyplot

    return matplotlib.pyplot


def save_picture(figure, name: str) -> None:
    """Save a picture as a JPEG, which is much smaller than a PNG for waves."""
    PICTURE_FOLDER.mkdir(parents=True, exist_ok=True)
    path = PICTURE_FOLDER / f"{name}.jpg"
    figure.savefig(path, pil_kwargs={"quality": 88, "subsampling": 0, "optimize": True})
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def draw_wave(
    axes,
    simulation: Simulation,
    showcase: Project,
    quantity: Quantity,
    gain: float,
    view: tuple[float, float, float, float] | None = None,
    pixels: int = 1500,
) -> None:
    """Draw u or the Intensity as the application shows it, with the outlines.

    Args:
        gain: of the fixed colour scale [-].
        view: (x_min, y_min, x_max, y_max) [m] in Scene coordinates. None: the whole Scene.
        pixels: width of the image [px].
    """
    scene = showcase.scene
    left, bottom, right, top = view or (0.0, 0.0, scene.width, scene.height)
    display = DisplaySettings()
    colormap = display.field_colormap if quantity is Quantity.FIELD else display.intensity_colormap
    image = simulation.solver.render(
        (left, bottom, right, top),
        (pixels, round(pixels * (top - bottom) / (right - left))),
        quantity,
        colormap_table(colormap),
        fixed_value_range(showcase, quantity, gain),
    )
    middle = scene.height / 2  # [m]
    axes.imshow(
        image.pixels,
        origin="lower",
        extent=[value / MICROMETRE for value in (left, right, bottom - middle, top - middle)],
        interpolation="antialiased",
    )
    for outline in scene_outlines(scene, (right - left) / pixels):
        for line in outline.lines:
            points = np.vstack([line.points, line.points[:1]]) if line.closed else line.points
            axes.plot(
                points[:, 0] / MICROMETRE,
                (points[:, 1] - middle) / MICROMETRE,
                color=OUTLINE_COLOURS[outline.style],
                linewidth=0.8,
                linestyle="--" if outline.style is OverlayStyle.OPTICAL_AXIS else "-",
            )
    axes.set_xlim(left / MICROMETRE, right / MICROMETRE)
    axes.set_ylim((bottom - middle) / MICROMETRE, (top - middle) / MICROMETRE)
    axes.set_ylabel("y [µm]")


def mark_plane(axes, x: float, label: str) -> None:
    """A dotted line across the picture at x [m]."""
    axes.axvline(x / MICROMETRE, color=INK, linestyle=":", linewidth=1.0)
    axes.annotate(
        label,
        (x / MICROMETRE, 0.03),
        xycoords=("data", "axes fraction"),
        xytext=(-5, 0),
        textcoords="offset points",
        ha="right",
        color=INK,
    )


def mark_foci(axes, calculated: list[Focus], simulated: list[Focus]) -> None:
    """The brightest points: a ring where it is calculated, a cross where it is simulated."""
    from matplotlib import patheffects

    contour = [patheffects.withStroke(linewidth=4, foreground="black")]
    styles = (
        (calculated, "o", 12, "white", "brightest point, calculated"),
        (simulated, "x", 7, SIMULATED, "brightest point, simulated"),
    )
    for foci, marker, size, colour, label in styles:
        axes.plot(
            [(IMAGE_PLANE_X + focus.shift) / MICROMETRE for focus in foci],
            [focus.peak_height / MICROMETRE for focus in foci],
            marker,
            markersize=size,
            markerfacecolor="none",
            markeredgecolor=colour,
            markeredgewidth=1.8,
            path_effects=contour,
            label=label,
        )


TRIPLET_NAMES = {"triplet": "Cooke triplet", "single": "Single Lens of the same focal length"}


def triplet_pictures(simulation: Simulation) -> None:
    """Triplet beside single Lens: the whole Scene in both views, and the four foci."""
    pyplot = prepare_pictures()
    beams = ("straight", "tilted")
    x = cell_centres(
        IMAGE_PLANE_X + FOCUS_RANGE[0],
        IMAGE_PLANE_X + FOCUS_RANGE[1],
        FOCUS_LINE_SPACING,
        WAVELENGTH / PICTURE_CELLS_PER_WAVELENGTH,
    )
    size = (13, 15.6)  # [inch]
    intensity, intensity_axes = pyplot.subplots(2, 1, figsize=size, layout="constrained")
    field, field_axes = pyplot.subplots(2, 1, figsize=size, layout="constrained")
    foci, foci_axes = pyplot.subplots(
        2, 4, figsize=(15, 7), layout="constrained", height_ratios=(0.72, 1)
    )
    for row, (name, title) in enumerate(TRIPLET_NAMES.items()):
        showcase = triplet_project(name, beams, PICTURE_CELLS_PER_WAVELENGTH)
        simulation.precompute(showcase)
        end = simulation.result.last_step
        lines = steady_wave(simulation, x, TRIPLET_SCENE_SIZE[1])
        simulation.seek(end)
        calculated_lines = {
            beam: calculated_focus_lines(name, beam, x, REAL_OPTICS) for beam in beams
        }
        calculated = {beam: focus_of(calculated_lines[beam], beam) for beam in beams}
        simulated = {beam: focus_of(lines, beam) for beam in beams}
        summary = ", ".join(
            f"{angle} beam {simulated[beam].width / MICROMETRE:.1f} µm wide at "
            f"{simulated[beam].share:.0%} of its peak"
            for beam, angle in (("straight", "0°"), ("tilted", "20°"))
        )
        for quantity, axes, gain in (
            (Quantity.INTENSITY, intensity_axes[row], 0.45),
            (Quantity.FIELD, field_axes[row], 0.6),
        ):
            draw_wave(axes, simulation, showcase, quantity, gain)
            axes.set_title(f"{title}. In the image plane: {summary}")
            axes.set_xlabel("x [µm]")
            mark_plane(axes, IMAGE_PLANE_X, "image plane")
            mark_foci(axes, list(calculated.values()), list(simulated.values()))
        for column, (beam, angle) in enumerate((("straight", "0°"), ("tilted", "20°"))):
            above, below = foci_axes[:, 2 * row + column]
            centre = calculated[beam].height  # [m] from the axis
            middle = TRIPLET_SCENE_SIZE[1] / 2 + centre  # [m]
            view = (
                IMAGE_PLANE_X - 32e-6,
                middle - 18e-6,
                IMAGE_PLANE_X + 12e-6,
                middle + 11e-6,
            )
            draw_wave(above, simulation, showcase, Quantity.INTENSITY, 0.45, view, 700)
            mark_plane(above, IMAGE_PLANE_X, "image plane")
            mark_foci(above, [calculated[beam]], [simulated[beam]])
            short = "Triplet" if name == "triplet" else "Single Lens"
            above.set_title(f"{short}, {angle} beam")
            above.set_xlabel("x [µm]")
            plane = int(np.argmin(np.abs(x - IMAGE_PLANE_X)))
            for source_of, colour, style, label in (
                (lines, SIMULATED, "-", "simulated"),
                (calculated_lines[beam], CALCULATED, "--", "calculated"),
            ):
                below.plot(
                    (source_of.y - centre) / MICROMETRE,
                    np.abs(source_of.waves[plane]) ** 2,
                    color=colour,
                    linestyle=style,
                    linewidth=2,
                    label=label,
                )
            below.set_xlim(-8, 8)
            below.set_ylim(0, 11.5)
            below.grid(color=LINE, linewidth=0.5)
            below.set_axisbelow(True)
            below.set_title(f"In the image plane: {simulated[beam].width / MICROMETRE:.1f} µm wide")
            below.set_xlabel(
                "y [µm]" if beam == "straight" else f"y − {centre / MICROMETRE:.1f} µm [µm]"
            )
            below.set_ylabel("|U|², Source = 1")
    foci_axes[1, 0].legend(loc="upper left")
    for figure, axes, view_name in (
        (intensity, intensity_axes, "Intensity view"),
        (field, field_axes, "Field view"),
    ):
        axes[0].legend(loc="upper left")
        figure.suptitle(
            f"A Cooke triplet focuses both beams in its image plane, a single Lens only the "
            f"straight one ({view_name})",
            fontsize=13,
        )
    foci.suptitle(
        "The four foci, all at the same scales. The triplet is weaker (six surfaces reflect "
        "light), but sharp in the image plane at 20° too",
        fontsize=13,
    )
    save_picture(intensity, "cooke_triplet_intensity")
    save_picture(field, "cooke_triplet_field")
    save_picture(foci, "cooke_triplet_foci")


def telescope_pictures(simulation: Simulation) -> None:
    """The telescope with both kinds of beam, and the light behind it."""
    pyplot = prepare_pictures()
    whole, whole_axes = pyplot.subplots(5, 1, figsize=(18, 15.5), layout="constrained")
    behind = pyplot.figure(figsize=(15, 8.6), layout="constrained")
    grid = behind.add_gridspec(2, 2, height_ratios=(0.85, 1))
    panels = (
        ("gaussian", ("straight",), "Recommended: Gaussian Beam, w₀ = 13 µm. Star on the axis"),
        ("gaussian", ("tilted",), "Recommended. Star at 2°: it leaves downwards, more steeply"),
        ("line", ("straight",), "As planned: Line Source, 40 µm. Star on the axis"),
        ("line", ("tilted",), "As planned. Star at 2°"),
        (
            "gaussian",
            ("straight", "tilted"),
            "Both stars at once, Gaussian Beams: fringes where the beams overlap",
        ),
    )
    x = telescope_lines_x(PICTURE_CELLS_PER_WAVELENGTH)
    optics = grid_optics(PICTURE_CELLS_PER_WAVELENGTH)
    y = np.arange(-28e-6, 28e-6, 0.05e-6)  # [m]
    directions = behind.add_subplot(grid[1, :])
    for axes, (kind, beams, title) in zip(whole_axes, panels, strict=True):
        showcase = telescope_project(kind, beams, PICTURE_CELLS_PER_WAVELENGTH)
        simulation.precompute(showcase)
        gain = 0.6 if kind == "gaussian" else 0.45  # [-]
        draw_wave(axes, simulation, showcase, Quantity.INTENSITY, gain, pixels=1750)
        axes.set_title(f"{title}  (Intensity view, Gain {gain:g})")
        mark_plane(axes, objective_focus_x(), "focal plane of the objective")
        mark_plane(axes, exit_pupil_x(), "exit pupil")
        if kind != "gaussian" or len(beams) > 1:
            continue
        if beams == ("tilted",):
            view = (345e-6, 5e-6, showcase.scene.width, 55e-6)  # [m]
            for column, quantity in enumerate((Quantity.FIELD, Quantity.INTENSITY)):
                part = behind.add_subplot(grid[0, column])
                draw_wave(part, simulation, showcase, quantity, gain, view, 750)
                part.set_title(f"Eyepiece, star at 2° ({quantity.value.capitalize()} view)")
                part.set_xlabel("x [µm]")
                mark_plane(part, exit_pupil_x(), "exit pupil")
        lines = steady_wave(simulation, x, TELESCOPE_SCENE_SIZE[1])
        light = telescope_sources(kind)[beams[0]]
        calculated = Lines(x[-1:], y, waves_behind_telescope(light, x[-1:], y, REAL_OPTICS))
        first = beams == ("straight",)
        brightness = brightness_by_direction(beam_only(lines), -1, optics.wavelength)
        for values, colour, style, width, label in (
            (
                brightness_by_direction(lines, 0, optics.wavelength),
                QUIET_INK,
                "-",
                1.5,
                "in front of the telescope, simulated",
            ),
            (brightness, SIMULATED, "-", 2, "behind it, simulated"),
            (
                brightness_by_direction(beam_only(calculated), -1, WAVELENGTH),
                CALCULATED,
                "--",
                2,
                "behind it, calculated",
            ),
        ):
            directions.plot(
                np.degrees(DIRECTIONS),
                values,
                color=colour,
                linestyle=style,
                linewidth=width,
                label=label if first else None,
            )
        leaves = math.degrees(direction_of(brightness)[0])  # [°]
        text = f"{'0' if first else '2'}°\nleaves at {leaves:.1f}°".replace("-", "−")
        directions.annotate(f"star at {text}", (leaves, 1.03), ha="center", color=INK)
    whole_axes[-1].set_xlabel("x [µm]")
    whole.suptitle(
        "Telescope of seven Lenses: it makes a beam 4.3 times narrower and its angle 4.3 times "
        "larger, upside down",
        fontsize=13,
    )
    directions.set_xlim(-14, 6)
    directions.set_ylim(0, 1.25)
    directions.grid(color=LINE, linewidth=0.5)
    directions.set_axisbelow(True)
    directions.set_xlabel("direction of the light [°], positive is up")
    directions.set_ylabel("brightness, highest = 1")
    directions.set_title(
        "Two stars 2° apart are 8.6° apart behind the telescope, and diffraction spreads their "
        "light more, by about the same factor"
    )
    directions.legend(loc="upper left")
    behind.suptitle("Behind the telescope (Gaussian Beams)", fontsize=13)
    save_picture(whole, "telescope_intensity")
    save_picture(behind, "telescope_behind")


def main() -> None:
    parser = argparse.ArgumentParser(description="Do the showcases of optical design convince?")
    parser.add_argument("parts", nargs="*", default=["numbers", "pictures"])
    parts = parser.parse_args().parts
    if unknown := set(parts) - {"numbers", "pictures"}:
        parser.error(f"unknown parts: {', '.join(sorted(unknown))}")
    if "pictures" in parts and importlib.util.find_spec("matplotlib") is None:
        parser.error("pictures need matplotlib: uv run --with matplotlib python ...")
    calibration = load_calibration(default_calibration_path(), device_name())
    with contextlib.closing(Simulation(calibration)) as simulation:
        if "numbers" in parts:
            ray_summary()
            for cells_per_wavelength in CELLS_PER_WAVELENGTH:
                print(f"\n=== {cells_per_wavelength} cells per wavelength ===")
                compare_triplet(simulation, cells_per_wavelength)
                compare_telescope(simulation, cells_per_wavelength)
        if "pictures" in parts:
            triplet_pictures(simulation)
            telescope_pictures(simulation)


if __name__ == "__main__":
    main()
