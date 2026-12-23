"""Study: do a grating and a prism convince with a white beam? (WP4.1)

A white beam is red, green and blue light (630, 532 and 467 nm) from the same place. Every colour
gets a run of its own, on the same grid and with its own refractive index. The Intensities are then
added up in the colours of the light, as WP4.4 to WP4.6 will do it in the application. The solver is
the one of the application, unchanged.

Parts:
    grid      the splitting of a prism of N-SF11 with n corrected for the grid and not, at 10 and 12
              cells per 467 nm, with the light in the glass along the grid's axis and at 45°
    prisms    three glasses, collimated and focused: numbers and a picture
    gratings  spacings of 0.8 and 1 µm, bars that reflect and bars of glass, collimated and focused
    setup     prism and grating in one Scene, as proposed for the example of WP4.8

**How a direction is measured.** The steady wave (amplitude and phase) on an upright line behind the
element is taken apart into plane waves. Each has a wavenumber k_y along the line, and the scheme's
dispersion relation (SPEC §3.3) gives the k_x that belongs to it on this grid. The direction of a
beam is the mean over its plane waves. For a focused beam that is less sharp, because the element
can let more light through on one side of the beam than on the other.

**What is expected** comes from Snell's law at both faces of the prism, and from sin θ = m λ/d at
the grating. "Expected on the grid" is the same calculation with the wavenumbers that waves have on
the grid, which depend on their direction.

**What it showed** (WP4.1, RTX 2070 SUPER; more numbers are in the notes of WP4.1):

- **Both convince, with focused beams.** The grating bends red the most, the prism blue. A
  collimated beam keeps a white core over most of its way, with coloured rims.
- **A prism of real glass is a close call:** N-SF11 needs the largest Scene, and its colours still
  touch. A Custom n of 1.7 with an Abbe number of 10 separates them better in a smaller Scene. With
  5 they are clearly apart, but blue leaves the prism at 69° to its normal and gets a tail.
- **The grating should have d = 0.8 µm.** At 1 µm blue has a second order at 69°. At 0.9 µm a
  focused beam still has some of it, because parts of it arrive at an angle.
- **Reflective bars** send 12% of the light into each first order, and leave order 0 white. Glass
  bars send 27 to 44%, but order 0 turns brown, because they are half a wave thick for green only.
- **The corrected n works.** Splitting between red and blue behind N-SF11, at 12 cells per 467 nm:
  7% too large with the light along the grid's axis and 7% too small at 45°. Without it: 18% and 3%
  too large. All of this agrees with the calculation for the grid within 1%.
- **The focus of a tilted beam lies aside of its direction,** by up to 1.4°, where the light is
  bent more. This is coma. An ideal grating, calculated without the solver, does the same (0.7° for
  red in the proposed Setup). So measure directions with collimated beams, or as the mean over plane
  waves, but not from the peak of a focus.
- **It takes long until a prism is steady,** because light goes round in it. At the end of its run
  the large prism of N-SF11 still isn't.

Usage (matplotlib isn't a dependency of the project, and only the pictures need it):
    uv run --with matplotlib python studies/white_light.py [grid] [prisms] [gratings] [setup]

Arguments:
    parts          what to do (str). Default: all, about 3 minutes
    --no-pictures  print the numbers only
"""

import argparse
import contextlib
import importlib.util
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import ClassVar, Protocol

import numpy as np

from wave_dojo.app.calibration import default_calibration_path, load_calibration
from wave_dojo.app.conversions import damping_from_absorption_length
from wave_dojo.app.estimates import estimate_precompute, solver_gpu_memory
from wave_dojo.app.overlays import OverlayStyle, scene_outlines
from wave_dojo.model import (
    MATERIAL_LIBRARY,
    SPEED_OF_LIGHT,
    AbsorbingMaterial,
    BasicShape,
    ContinuousWave,
    CustomIndexMaterial,
    GaussianBeam,
    Polygon,
    Pose,
    Project,
    Rectangle,
    ReflectiveMaterial,
    Scene,
    SimulationSettings,
    Source,
    period,
)
from wave_dojo.raster import rasterize
from wave_dojo.solver import (
    COURANT_NUMBER,
    Medium,
    Quantity,
    Solver,
    stable_time_step,
    stencil_symbol,
    stencil_symbol_slope,
)
from wave_dojo.solver.cuda_driver import device_name
from wave_dojo.solver.cuda_solver import CudaSolver

MICROMETRE = 1e-6  # [m]
COLOURS = ("red", "green", "blue")
WAVELENGTHS = {"red": 630e-9, "green": 532e-9, "blue": 467e-9}  # [m] primaries of Rec. 2020
SHORTEST_WAVELENGTH = min(WAVELENGTHS.values())  # [m] sets the grid
DESIGN_WAVELENGTH = 550e-9  # [m] the same in all runs, for the Sponge Layer and the Intensity
CELLS_PER_WAVELENGTH = 12  # [-] of the shortest wavelength, as planned for a Spectrum
PICTURE_FOLDER = Path(__file__).resolve().parents[1] / "docs" / "images" / "white_light"


# ============================================
# GLASS
# ============================================


class Glass(Protocol):
    """A refractive index that depends on the wavelength. Every Material Library entry is one."""

    def refractive_index(self, wavelength: float) -> float:
        """n [-] at a vacuum wavelength [m]."""


F_LINE, C_LINE = 486.1e-9, 656.3e-9  # [m] the wavelengths that the Abbe number refers to


@dataclass(frozen=True)
class CustomGlass:
    """A Custom n with an Abbe number (SPEC §3.2): n(λ) = n_D + B (1/λ² − 1/λ_D²)."""

    index: float  # [-] n_D at the Design Wavelength
    abbe_number: float  # [-] V

    def refractive_index(self, wavelength: float) -> float:
        dispersion = (self.index - 1) / (
            self.abbe_number * (1 / F_LINE**2 - 1 / C_LINE**2)
        )  # [m²] B
        return self.index + dispersion * (1 / wavelength**2 - 1 / DESIGN_WAVELENGTH**2)


N_SF11 = MATERIAL_LIBRARY["N-SF11"]
N_BK7 = MATERIAL_LIBRARY["N-BK7"]


# ============================================
# WAVES ON THE GRID (SPEC §3.3)
# ============================================


def frequency_symbol(wavelength: float, cell_size: float, index: float = 1.0) -> float:
    """Σ g(s) [-] over both axes, which the dispersion relation asks of a wave of this vacuum
    wavelength [m]: (n sin(ωΔt/2) / (c₀Δt/dx))²."""
    half_phase = math.pi * SPEED_OF_LIGHT * stable_time_step(cell_size) / wavelength  # [rad] ωΔt/2
    return (index * math.sin(half_phase) / COURANT_NUMBER) ** 2


def grid_wavenumber(
    direction: np.ndarray | float, index: float, wavelength: float, cell_size: float
) -> np.ndarray:
    """|k| [rad/m] that a plane wave has on the grid, by Newton's method from n k₀.

    Args:
        direction: of the wave, from the x axis [rad].
        index: n [-] that the solver was given.
        wavelength: in vacuum [m].
        cell_size: dx [m].
    """
    axes = np.stack([np.cos(direction), np.sin(direction)])  # [-]
    target = frequency_symbol(wavelength, cell_size, index)  # [-]
    wavenumber = np.full(np.shape(direction), index * 2 * math.pi / wavelength)  # [rad/m]
    for _ in range(8):
        sine_squared = np.sin(wavenumber * axes * cell_size / 2) ** 2  # [-] s
        slope = (  # [m] d(Σ g)/dk
            stencil_symbol_slope(sine_squared)
            * np.sin(wavenumber * axes * cell_size)
            * axes
            * cell_size
            / 2
        ).sum(axis=0)
        wavenumber = wavenumber - (stencil_symbol(sine_squared).sum(axis=0) - target) / slope
    return wavenumber


def corrected_index(index: float, wavelength: float, cell_size: float) -> float:
    """n′ [-]: with it, the wavelengths in vacuum and in glass have the ratio n on the grid, on
    average over all directions (PLAN, WP4.1).

    For each direction, k = n k₀ is the wavenumber that the glass should have, k₀ being that of the
    same wave on the grid in vacuum. Then n′ = (c₀Δt/dx) √(Σ g(s)) / sin(ωΔt/2). It is exactly 1 for
    n = 1."""
    if index == 1.0:
        return 1.0
    count = 180  # [-]
    direction = (np.arange(count) + 0.5) / count * math.pi / 4  # [rad] the rest is symmetric
    wavenumber = index * grid_wavenumber(direction, 1.0, wavelength, cell_size)  # [rad/m]
    axes = np.stack([np.cos(direction), np.sin(direction)])  # [-]
    symbol = stencil_symbol(np.sin(wavenumber * axes * cell_size / 2) ** 2).sum(axis=0)  # [-]
    return float(np.sqrt(symbol / frequency_symbol(wavelength, cell_size)).mean())


def refracted_direction(
    direction: float,
    normal: float,
    index_in: float,
    index_out: float,
    wavelength: float,
    cell_size: float | None = None,
) -> float:
    """Direction [rad] behind a flat surface: the part of k along the surface stays the same.

    Args:
        direction: in front of it [rad].
        normal: of the surface, on the side where the light goes [rad].
        index_in, index_out: n in front and behind [-].
        cell_size: dx [m] for waves on the grid. None: Snell's law.
    """

    def wavenumber(angle: float, index: float) -> float:
        if cell_size is None:
            return index  # in units of k₀
        return float(grid_wavenumber(angle, index, wavelength, cell_size))

    along = wavenumber(direction, index_in) * math.sin(direction - normal)
    behind = direction
    for _ in range(40):  # k depends only weakly on the direction, so this converges at once
        behind = normal + math.asin(along / wavenumber(behind, index_out))
    return behind


# ============================================
# THE TWO SETUPS, each with a white beam of its own
# ============================================


@dataclass(frozen=True)
class Beam:
    """The middle of a beam that leaves an element, as calculated."""

    name: str
    x: float  # [m] where it leaves
    y: float  # [m]
    direction: float  # [rad] from the x axis

    def point(self, distance: float, aside: float = 0.0) -> tuple[float, float]:
        """Scene coordinates [m] after a distance [m] along the beam, and to its left [m]."""
        cos, sin = math.cos(self.direction), math.sin(self.direction)
        return self.x + distance * cos - aside * sin, self.y + distance * sin + aside * cos


def focus_distance_for(peak: float, waist: float) -> float:
    """The focus distance [m] with which a Gaussian Beam is brightest at a distance [m] for green
    light. It lies beyond it, because diffraction spreads the beam (SPEC §3.5)."""
    rayleigh_range = math.pi * waist**2 / WAVELENGTHS["green"]  # [m]
    if not peak < rayleigh_range / 2:
        raise ValueError(f"a beam with w0 = {waist} m can't be focused {peak} m away")
    root = math.sqrt(1 - (2 * peak / rayleigh_range) ** 2)
    return rayleigh_range**2 / (2 * peak) * (1 - root)


def white_source(x: float, y: float, angle: float, shape: GaussianBeam, colour: str) -> Source:
    """The part of a white beam that has one colour. It leaves (x, y) [m] at an angle [rad]."""
    wavelength = WAVELENGTHS[colour]  # [m]
    return Source(
        name=f"White beam ({colour})",
        pose=Pose(x, y, angle),
        amplitude=1.0,
        shape=shape,
        time_signal=ContinuousWave.with_default_ramp(DESIGN_WAVELENGTH),
        wavelength=wavelength,
    )


@dataclass(frozen=True)
class PrismArm:
    """An equilateral prism, lit at the angle of minimum deviation for green light.

    Its own frame has the origin in the middle of the prism, halfway up. There green light runs
    along +x, from the middle of one face to the middle of the other, and the base is below."""

    glass: Glass
    side: float = 55e-6  # [m]
    waist: float = 8e-6  # [m] w₀
    lead: float = 34e-6  # [m] from the Source to the prism
    focus: float | None = None  # [m] from the prism to the focus of green light. None: collimated
    x: float = 0.0  # [m] of the middle, in the Scene
    y: float = 0.0  # [m]
    inside_direction: float = 0.0  # [rad] of green light in the glass

    def _pose(self) -> Pose:
        return Pose(self.x, self.y, self.inside_direction)

    @property
    def incidence(self) -> float:
        """Angle [rad] between the arriving light and the normal of the first face."""
        return math.asin(self.glass.refractive_index(WAVELENGTHS["green"]) * math.sin(math.pi / 6))

    @property
    def arrival(self) -> float:
        """Direction [rad] of the arriving light."""
        return self.inside_direction + self.incidence - math.pi / 6

    def elements(self, colour: str, index_on_grid: Callable[[float, float], float]) -> list:
        """The prism for one colour. ``index_on_grid`` turns (n, wavelength [m]) into the n that the
        solver gets."""
        wavelength = WAVELENGTHS[colour]  # [m]
        half, height = self.side / 2, self.side * math.sqrt(3) / 2  # [m]
        return [
            BasicShape(
                name="Prism",
                pose=self._pose(),
                geometry=Polygon(
                    vertices=((-half, -height / 2), (half, -height / 2), (0.0, height / 2))
                ),
                material=CustomIndexMaterial(
                    refractive_index=index_on_grid(
                        self.glass.refractive_index(wavelength), wavelength
                    )
                ),
            )
        ]

    def source(self, colour: str) -> Source:
        entry_x, entry_y = self._pose().to_scene(-self.side / 4, 0.0)
        cos_in, cos_glass = math.cos(self.incidence), math.cos(math.pi / 6)
        # A prism acts on the curvature of the wave as a shorter way through air
        through = (  # [m]
            self.side
            / 2
            * (cos_in / cos_glass) ** 2
            / self.glass.refractive_index(WAVELENGTHS["green"])
        )
        focus = (
            math.inf
            if self.focus is None
            else focus_distance_for(self.lead + through + self.focus, self.waist)
        )
        return white_source(
            entry_x - self.lead * math.cos(self.arrival),
            entry_y - self.lead * math.sin(self.arrival),
            self.arrival,
            GaussianBeam(waist=self.waist, focus_distance=focus, one_sided=True),
            colour,
        )

    def beams(
        self, colour: str, index: float | None = None, cell_size: float | None = None
    ) -> list[Beam]:
        """The beam behind the prism, for the true n, or for an n [-] on a grid with cells of this
        size [m]."""
        wavelength = WAVELENGTHS[colour]  # [m]
        if index is None:
            index = self.glass.refractive_index(wavelength)
        first, second = (self.inside_direction + sign * math.pi / 6 for sign in (-1, 1))  # normals
        inside = refracted_direction(self.arrival, first, 1.0, index, wavelength, cell_size)
        leaving = refracted_direction(inside, second, index, 1.0, wavelength, cell_size)
        # The second face goes through (side/4, 0), with the slope −tan 60°
        slope = math.tan(inside - self.inside_direction)  # [-]
        local_x = self.side / 4 * (math.sqrt(3) - slope) / (math.sqrt(3) + slope)  # [m]
        exit_x, exit_y = self._pose().to_scene(local_x, slope * (local_x + self.side / 4))
        return [Beam("", exit_x, exit_y, leaving)]

    def outline(self) -> list[tuple[float, float]]:
        """Corners of the prism [m]."""
        half, height = self.side / 2, self.side * math.sqrt(3) / 2  # [m]
        corners = ((-half, -height / 2), (half, -height / 2), (0.0, height / 2))
        return [self._pose().to_scene(*corner) for corner in corners]

    @property
    def light_path(self) -> float:
        """Optical path [m] from the Source to where the light leaves the prism, for blue light. At
        minimum deviation it is the same for the whole width of the beam."""
        return self.lead + self.glass.refractive_index(SHORTEST_WAVELENGTH) * self.side / 2

    # [-] of the time until the light has left, to get steady. Light that goes round in the prism
    # once more has a long way, and changes the beams by some percent
    settling: ClassVar[float] = 1.35


@dataclass(frozen=True)
class GratingArm:
    """A Diffraction grating, lit along its normal. Its middle is the origin of its own frame."""

    spacing: float = 1.0e-6  # [m] d
    glass: Glass | None = None  # of the bars. None: they reflect
    thickness: float = 0.55e-6  # [m] along the light
    height: float = 40e-6  # [m] about
    waist: float = 8e-6  # [m] w₀
    lead: float = 12e-6  # [m] from the Source to the grating
    focus: float | None = None  # [m] from the grating to the focus of the light that goes straight
    x: float = 0.0  # [m] of the middle, in the Scene
    y: float = 0.0  # [m]
    direction: float = 0.0  # [rad] of the arriving light
    orders: tuple[int, ...] = (-1, 0, 1)

    def _pose(self) -> Pose:
        return Pose(self.x, self.y, self.direction)

    @property
    def slit_count(self) -> int:
        return round(self.height / self.spacing)

    def elements(self, colour: str, index_on_grid: Callable[[float, float], float]) -> list:
        """The bars, half a spacing wide, as rectangles."""
        wavelength = WAVELENGTHS[colour]  # [m]
        material = (
            ReflectiveMaterial()
            if self.glass is None
            else CustomIndexMaterial(
                refractive_index=index_on_grid(self.glass.refractive_index(wavelength), wavelength)
            )
        )
        shape = Rectangle(width=self.thickness, height=self.spacing / 2)
        return [
            BasicShape(
                name=f"Bar {number + 1}",
                pose=Pose(
                    *self._pose().to_scene(0.0, (number - self.slit_count / 2) * self.spacing),
                    self.direction,
                ),
                geometry=shape,
                material=material,
            )
            for number in range(self.slit_count + 1)
        ]

    def source(self, colour: str) -> Source:
        focus = (
            math.inf
            if self.focus is None
            else focus_distance_for(self.lead + self.focus, self.waist)
        )
        return white_source(
            *self._pose().to_scene(-self.lead, 0.0),
            self.direction,
            GaussianBeam(waist=self.waist, focus_distance=focus, one_sided=True),
            colour,
        )

    def beams(
        self, colour: str, index: float | None = None, cell_size: float | None = None
    ) -> list[Beam]:
        """One beam per order: sin θ = m λ/d."""
        exit_x, exit_y = self._pose().to_scene(self.thickness / 2, 0.0)
        return [
            Beam(
                f"order {order:+d}" if order else "order 0",
                exit_x,
                exit_y,
                self.direction + math.asin(order * WAVELENGTHS[colour] / self.spacing),
            )
            for order in self.orders
        ]

    def outline(self) -> list[tuple[float, float]]:
        half = (self.slit_count + 0.5) * self.spacing / 2  # [m]
        return [self._pose().to_scene(0.0, side * half) for side in (-1, 1)]

    @property
    def light_path(self) -> float:
        """Optical path [m] from the Source to behind the grating."""
        return self.lead + 2 * self.thickness

    settling: ClassVar[float] = 1.1  # [-] of the time until the light has left, to get steady


type Arm = PrismArm | GratingArm


@dataclass(frozen=True)
class Setup:
    """A Scene with one or more arms, and how far behind them the light is followed."""

    title: str
    width: float  # [m]
    height: float  # [m]
    arms: tuple[Arm, ...]
    walls: tuple[BasicShape, ...] = ()  # absorbing blocks
    cells_per_wavelength: float = CELLS_PER_WAVELENGTH  # [-] of the shortest wavelength
    corrected: bool = True  # whether the solver gets the corrected n′

    @property
    def cell_size(self) -> float:
        """dx [m]"""
        return SHORTEST_WAVELENGTH / self.cells_per_wavelength

    def index_on_grid(self, index: float, wavelength: float) -> float:
        """The n [-] that the solver gets for a glass with the true n [-] at a wavelength [m]."""
        return corrected_index(index, wavelength, self.cell_size) if self.corrected else index

    @property
    def duration(self) -> float:
        """Simulated time [s] until every beam has left the Scene, and more until it is steady."""
        path = max(  # [m]
            arm.settling * (arm.light_path + self.distance_to_edge(beam))
            for arm in self.arms
            for colour in COLOURS
            for beam in arm.beams(colour)
        )
        return path / SPEED_OF_LIGHT + 10 * period(DESIGN_WAVELENGTH)

    def distance_to_edge(self, beam: Beam) -> float:
        """How far [m] a beam runs behind its element until it leaves the Scene or meets a wall."""
        x, y = beam.point(1.0)  # [m] far outside
        right = min([wall.pose.x for wall in self.walls if wall.pose.x > beam.x] + [self.width])
        return min(  # [m] to the Edges that it runs towards
            (end if point > start else 0.0) / (point - start) - start / (point - start)
            for start, point, end in ((beam.x, x, right), (beam.y, y, self.height))
            if abs(point - start) > 1e-9
        )

    def project(self, colour: str) -> Project:
        """The Project of one colour. Grid, time step and duration are the same for all."""
        return Project(
            scene=Scene(
                width=self.width,
                height=self.height,
                cell_size=self.cell_size,
                design_wavelength=DESIGN_WAVELENGTH,
                optical_elements=tuple(
                    element
                    for arm in self.arms
                    for element in arm.elements(colour, self.index_on_grid)
                )
                + self.walls,
                sources=tuple(arm.source(colour) for arm in self.arms),
            ),
            simulation=SimulationSettings(duration=self.duration),
        )


def setup_around(title: str, arm: Arm, reach: float, margin: float = 4e-6, **options) -> Setup:
    """A Scene just large enough for one arm and its beams over a reach [m], with a margin [m]."""
    points = arm.outline()
    source = arm.source("green")
    half_length = source.shape.length / 2  # [m]
    points += [source.pose.to_scene(0.0, side * half_length) for side in (-1, 1)]
    for colour in COLOURS:
        for beam in arm.beams(colour):
            half_width = arm.waist if arm.focus is None else 0.4 * arm.waist  # [m]
            points += [beam.point(reach, side * half_width) for side in (-1, 1)]
    low = np.min(points, axis=0) - margin  # [m]
    high = np.max(points, axis=0) + margin  # [m]
    width, height = (math.ceil(size / MICROMETRE) * MICROMETRE for size in high - low)
    placed = replace(arm, x=float(arm.x - low[0]), y=float(arm.y - low[1]))
    return Setup(title, width, height, (placed,), **options)


# ============================================
# RUNNING IT
# ============================================


@dataclass
class ColourRun:
    """What one run leaves behind."""

    colour: str
    field: np.ndarray  # [u] averaged over the pixels of the picture, [ix, iy]
    intensity: np.ndarray  # [-] the same, 1 = in the middle of the Source's beam
    numbers: dict = field(default_factory=dict)  # whatever the part measures


def binned(values: np.ndarray, factor: int) -> np.ndarray:
    """The mean over squares of factor × factor cells."""
    count_x, count_y = (size // factor for size in values.shape)
    cut = values[: count_x * factor, : count_y * factor].astype(np.float64)
    return cut.reshape(count_x, factor, count_y, factor).mean(axis=(1, 3)).astype(np.float32)


class Laboratory:
    """One solver for all runs."""

    def __init__(self) -> None:
        self._solver: Solver | None = None

    def close(self) -> None:
        if self._solver is not None:
            self._solver.close()

    def run(
        self,
        setup: Setup,
        measure: Callable[[Solver, str], dict] | None = None,
        cells_per_pixel: int = 3,
    ) -> dict[str, ColourRun]:
        """Run a Setup once per colour. ``measure`` gets the solver at the end of each run."""
        runs = {}
        for colour in COLOURS:
            project = setup.project(colour)
            scene = project.scene
            medium = Medium.from_rasterized(rasterize(scene), DESIGN_WAVELENGTH, scene.sources)
            if self._solver is None:
                self._solver = CudaSolver(medium)
            else:
                self._solver.load_medium(medium)
            solver = self._solver
            solver.load_sources(scene.sources, DESIGN_WAVELENGTH)
            solver.step(math.ceil(setup.duration / solver.time_step))
            numbers = {} if measure is None else measure(solver, colour)
            state = solver.get_state()
            padding = [round(-origin / medium.cell_size) for origin in medium.origin]  # [cells]
            visible = tuple(
                slice(first, first + round(size / medium.cell_size))
                for first, size in zip(padding, medium.visible_size, strict=True)
            )
            runs[colour] = ColourRun(
                colour,
                binned(state.field[visible], cells_per_pixel),
                2 * binned(state.intensity[visible], cells_per_pixel),  # ⟨u²⟩ = A²/2
                numbers,
            )
        return runs


# ============================================
# MEASURING
# ============================================


@dataclass(frozen=True)
class PlaneWaves:
    """The light that passes an upright line to the right, taken apart into plane waves."""

    x: float  # [m] of the line
    y: float  # [m] of its lowest point
    wavenumber_x: np.ndarray  # [rad/m]
    wavenumber_y: np.ndarray  # [rad/m]
    amplitude: np.ndarray  # [u] complex, at (x, y)
    power: np.ndarray  # [u² m] that passes the line

    @property
    def direction(self) -> np.ndarray:
        """[rad] from the x axis."""
        return np.arctan2(self.wavenumber_y, self.wavenumber_x)

    def near(self, direction: float, reach: float) -> "PlaneWaves":
        """Only those that run within an angle of a direction [rad]."""
        chosen = np.abs(self.direction - direction) < reach
        return PlaneWaves(
            self.x,
            self.y,
            self.wavenumber_x[chosen],
            self.wavenumber_y[chosen],
            self.amplitude[chosen],
            self.power[chosen],
        )

    def intensity_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """|U|² [u²] that they add up to at points [m] behind the line, in empty space."""
        phases = np.multiply.outer(x - self.x, self.wavenumber_x)  # [rad]
        phases += np.multiply.outer(y - self.y, self.wavenumber_y)
        return np.abs(np.exp(1j * phases) @ self.amplitude) ** 2


def plane_waves(solver: Solver, x: float, wavelength: float) -> PlaneWaves:
    """The steady wave on the upright line at x [m]. The solver advances by two Periods."""
    medium = solver.medium
    cell_size = medium.cell_size  # [m]
    count = round(medium.visible_size[1] / cell_size)  # [-]
    y = (np.arange(count) + 0.5) * cell_size  # [m] centres of cells
    line_x = (math.floor(x / cell_size) + 0.5) * cell_size  # [m]
    phase_per_step = 2 * math.pi * SPEED_OF_LIGHT * solver.time_step / wavelength  # [rad]
    phases = np.arange(round(4 * math.pi / phase_per_step)) * phase_per_step  # [rad]
    # least squares for u = Re(U exp(−iωt)) + constant: U is a weighted sum of the samples
    basis = np.column_stack([np.cos(phases), np.sin(phases), np.ones(phases.size)])
    weights = np.linalg.pinv(basis)
    wave = np.zeros(count, dtype=complex)  # [u]
    for weight in weights[0] + 1j * weights[1]:
        wave += weight * solver.sample_line((line_x, y[0]), (line_x, y[-1]), count)
        solver.step(1)
    padded = 4 * count  # [-] finer steps of k_y
    amplitude = np.fft.fft(wave, padded) / padded  # [u]
    along_y = np.fft.fftfreq(padded, cell_size) * 2 * math.pi  # [rad/m] k_y
    order = np.argsort(along_y)
    amplitude, along_y = amplitude[order], along_y[order]
    # Σ g(s) over both axes is given, so g along x follows, and s from g = s + s²/3
    remaining = frequency_symbol(wavelength, cell_size) - stencil_symbol(
        np.sin(along_y * cell_size / 2) ** 2
    )  # [-]
    travelling = remaining > 0  # the others fade away behind the element
    amplitude, along_y = amplitude[travelling], along_y[travelling]
    sine_squared = 1.5 * (np.sqrt(1 + 4 / 3 * remaining[travelling]) - 1)  # [-]
    along_x = 2 / cell_size * np.arcsin(np.sqrt(sine_squared))  # [rad/m] k_x
    # Parseval: Σ |U|² dy = Σ |amplitude|² padded dy, and the power goes with cos θ
    power = (
        np.abs(amplitude) ** 2 * padded * cell_size * along_x / np.hypot(along_x, along_y)
    )  # [u² m]
    return PlaneWaves(line_x, float(y[0]), along_x, along_y, amplitude, power)


def beam_waves(waves: PlaneWaves, beam: Beam, arm: Arm) -> PlaneWaves:
    """The plane waves of one beam. A focused one holds more directions."""
    return waves.near(beam.direction, math.radians(4.0 if arm.focus is None else 10.0))


def mean_direction(waves: PlaneWaves) -> float:
    """[rad] of a beam: the mean over its plane waves with at least a tenth of the highest power."""
    strong = waves.power > 0.1 * waves.power.max()
    return float(np.average(waves.direction[strong], weights=waves.power[strong]))


def profile_across(
    solver: Solver, beam: Beam, distance: float, half_width: float = 28e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Intensity [-] along a line across a beam, after a distance [m] behind the element. Returns
    the positions from the middle of the beam [m], positive to its left, and the values."""
    width, height = solver.medium.visible_size  # [m]
    offsets = np.arange(-half_width, half_width, 0.05e-6)  # [m]
    x, y = beam.point(distance, offsets)
    offsets = offsets[(x > 0) & (x < width) & (y > 0) & (y < height)]
    if offsets.size < 2:
        return np.zeros(1), np.zeros(1)
    ends = [beam.point(distance, offset) for offset in (offsets[0], offsets[-1])]
    return offsets, 2 * solver.sample_line(*ends, offsets.size, Quantity.INTENSITY)


@dataclass(frozen=True)
class Spot:
    position: float  # [m] across the line
    radius: float  # [m] 1/e² radius of the Gaussian that is as wide at half its height
    peak: float  # [-] Intensity


def spot_in(offsets: np.ndarray, intensity: np.ndarray) -> Spot:
    """The highest peak of a profile. A radius of NaN means that it doesn't fall to half."""
    top = int(np.argmax(intensity))
    below = np.flatnonzero(intensity < intensity[top] / 2)
    left, right = below[below < top], below[below > top]
    if not (left.size and right.size):
        return Spot(float(offsets[top]), math.nan, float(intensity[top]))
    width = offsets[right[0]] - offsets[left[-1]]  # [m] at half the height
    middle = (offsets[right[0]] + offsets[left[-1]]) / 2  # [m]
    return Spot(float(middle), float(width) / math.sqrt(2 * math.log(2)), float(intensity[top]))


def separation(one: Spot, other: Spot) -> float:
    """Distance of two peaks over the sum of their 1/e² radii [-]: from about 0.5 on there are two
    peaks, from 1 on two beams."""
    return abs(one.position - other.position) / (one.radius + other.radius)


@dataclass(frozen=True)
class BeamReport:
    """What a run says about one beam."""

    beam: Beam  # as calculated
    direction: float  # [rad] measured
    power: float  # [-] part of the Source's power
    narrowest: float  # [m] distance behind the element where the beam, alone, is narrowest
    spot: Spot  # there, across the beam
    profile: tuple[np.ndarray, np.ndarray]  # on the common line of all three colours


def narrowest_spot(waves: PlaneWaves, beam: Beam, distances: np.ndarray) -> tuple[float, Spot]:
    """Where [m] behind the element a beam is narrowest, without the light around it, and the spot
    there. It is followed through empty space from its plane waves."""
    offsets = np.linspace(-20e-6, 20e-6, 401)  # [m]
    spots = [
        spot_in(offsets, waves.intensity_at(*beam.point(distance, offsets)))
        for distance in distances
    ]
    best = int(np.nanargmin([spot.radius for spot in spots]))
    return float(distances[best]), spots[best]


def report_beams(setup: Setup, line_distances: Sequence[float]) -> Callable[[Solver, str], dict]:
    """A ``measure`` for ``Laboratory.run``: a list of BeamReport per arm. The common line of an arm
    lies across its green beam, at a distance [m] of ``line_distances``."""

    def measure(solver: Solver, colour: str) -> dict:
        numbers = {}
        for number, (arm, line_distance) in enumerate(zip(setup.arms, line_distances, strict=True)):
            right = max(x for x, _ in arm.outline())  # [m]
            waves = plane_waves(solver, right + 2.5e-6, WAVELENGTHS[colour])
            emitted = arm.waist * math.sqrt(math.pi / 2)  # [u² m] ∫ A² ds along the Source
            numbers[number] = []
            for beam, green in zip(arm.beams(colour), arm.beams("green"), strict=True):
                alone = beam_waves(waves, beam, arm)
                narrowest, spot = narrowest_spot(alone, beam, np.arange(10e-6, 140e-6, 2e-6))
                numbers[number].append(
                    BeamReport(
                        beam,
                        mean_direction(alone),
                        float(alone.power.sum()) / emitted,
                        narrowest,
                        spot,
                        profile_across(solver, green, line_distance),
                    )
                )
        return numbers

    return measure


def print_beams(setup: Setup, runs: dict[str, ColourRun], line_distances: Sequence[float]) -> None:
    """The numbers of all beams of a Setup."""
    for number, line_distance in enumerate(line_distances):
        reports = {colour: runs[colour].numbers[number] for colour in COLOURS}
        for index in range(len(reports["green"])):
            of_colour = {colour: reports[colour][index] for colour in COLOURS}
            name = of_colour["green"].beam.name or "prism"
            print(f"  {name}")
            for colour, report in of_colour.items():
                expected = math.degrees(report.beam.direction)  # [°]
                measured = math.degrees(report.direction)  # [°]
                focus = ""
                if setup.arms[number].focus is not None:
                    aside = math.degrees(math.atan(report.spot.position / report.narrowest))  # [°]
                    focus = (
                        f", narrowest after {report.narrowest / MICROMETRE:3.0f} µm, "
                        f"{aside:+5.2f}° aside: radius {report.spot.radius / MICROMETRE:4.2f} µm, "
                        f"peak {report.spot.peak:4.2f}"
                    )
                print(
                    f"    {colour:6} leaves at {measured:+7.2f}° (expected {expected:+7.2f}°, "
                    f"{measured - expected:+5.2f}°), {report.power:5.1%} of the light{focus}"
                )
            if name == "order 0":
                continue
            spots = {colour: spot_in(*report.profile) for colour, report in of_colour.items()}
            print(
                f"    {line_distance / MICROMETRE:.0f} µm behind it: separation red to green "
                f"{separation(spots['red'], spots['green']):.2f}, green to blue "
                f"{separation(spots['green'], spots['blue']):.2f}"
            )


def print_cost(setup: Setup) -> None:
    """Size, steps, and what three Precomputes are estimated to take [s]. No clock is read here."""
    calibration = load_calibration(default_calibration_path(), device_name())
    estimate = estimate_precompute(setup.project("blue"), calibration, 6 * 10**9)
    layout = estimate.layout
    memory = solver_gpu_memory(layout.padded_shape, 10_000)  # [byte]
    print(
        f"  {setup.width / MICROMETRE:.0f} x {setup.height / MICROMETRE:.0f} µm, "
        f"{layout.visible_cells_x} x {layout.visible_cells_y} cells "
        f"({layout.cell_count / 1e6:.1f} million with the Sponge Layer), "
        f"{estimate.total_steps} steps, {setup.duration * 1e15:.0f} fs, "
        f"{3 * memory / 1e9:.2f} GB for three waves"
    )
    if estimate.precompute_time is None:
        print("  no estimated time: this machine isn't calibrated")
        return
    print(f"  estimated {3 * estimate.precompute_time:.1f} s for three Precomputes")


# ============================================
# PART 1: n CORRECTED FOR THE GRID, AND NOT
# ============================================


def grid_part(laboratory: Laboratory) -> None:
    """Splitting between red and blue behind a prism of N-SF11, in four versions and at 45°."""
    print("\n=== n corrected for the grid, and not: prism of N-SF11, collimated ===")
    arm = PrismArm(glass=N_SF11, side=60e-6, waist=6e-6, lead=30e-6)
    true = {colour: arm.beams(colour)[0].direction - arm.arrival for colour in COLOURS}  # [rad]
    true_split = true["red"] - true["blue"]  # [rad]
    print(
        "true deviation: "
        + ", ".join(f"{colour} {-math.degrees(true[colour]):.2f}°" for colour in COLOURS)
        + f", splitting {math.degrees(true_split):.2f}°"
    )
    print(
        f"{'cells':>5} {'light in glass':>15} {'n':>10} | {'error of the deviation [°]':^26} | "
        f"{'splitting [°]':>13} {'error':>7} {'expected on the grid':>21}"
    )
    for cells in (10, 12):
        for corrected in (False, True):
            for degrees in (0, 45):
                setup = setup_around(
                    "grid",
                    replace(arm, inside_direction=math.radians(degrees)),
                    reach=45e-6,
                    cells_per_wavelength=cells,
                    corrected=corrected,
                )
                turned = setup.arms[0]

                def measure(solver: Solver, colour: str, arm: PrismArm = turned) -> dict:
                    right = max(x for x, _ in arm.outline())  # [m]
                    waves = plane_waves(solver, right + 2.5e-6, WAVELENGTHS[colour])
                    beam = arm.beams(colour)[0]
                    return {"direction": mean_direction(beam_waves(waves, beam, arm))}

                runs = laboratory.run(setup, measure)
                deviation, on_grid = {}, {}  # [rad]
                for colour in COLOURS:
                    wavelength = WAVELENGTHS[colour]  # [m]
                    deviation[colour] = runs[colour].numbers["direction"] - turned.arrival
                    index = setup.index_on_grid(N_SF11.refractive_index(wavelength), wavelength)
                    beam = turned.beams(colour, index, setup.cell_size)[0]
                    on_grid[colour] = beam.direction - turned.arrival
                split = deviation["red"] - deviation["blue"]  # [rad]
                expected_split = on_grid["red"] - on_grid["blue"]  # [rad]
                errors = " ".join(
                    f"{-math.degrees(deviation[colour] - true[colour]):+8.2f}" for colour in COLOURS
                )
                print(
                    f"{cells:5} {'along the axis' if degrees == 0 else 'at 45°':>15} "
                    f"{'corrected' if corrected else 'true':>10} | {errors} | "
                    f"{math.degrees(split):13.2f} {split / true_split - 1:+7.0%} "
                    f"{expected_split / true_split - 1:+21.0%}"
                )


# ============================================
# COLOURS (Wyman, Sloan, Shirley: "Simple Analytic Approximations to the CIE XYZ Color Matching
# Functions", JCGT 2 (2), 2013. Wrong beyond about 680 nm)
# ============================================


def _lobe(wavelength: float, height: float, centre: float, left: float, right: float) -> float:
    """A Gaussian with different widths on both sides. All arguments but the height in nm."""
    width = left if wavelength < centre else right
    return height * math.exp(-0.5 * ((wavelength - centre) / width) ** 2)


XYZ_TO_LINEAR_SRGB = np.array(
    [[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]
)


def colour_of_light(wavelength: float) -> np.ndarray:
    """Linear red, green and blue [-] of a wavelength [m]: negative parts cut off, and the largest
    one at 1."""
    nanometres = wavelength * 1e9
    observer = np.array(
        [
            _lobe(nanometres, 1.056, 599.8, 37.9, 31.0)
            + _lobe(nanometres, 0.362, 442.0, 16.0, 26.7)
            + _lobe(nanometres, -0.065, 501.1, 20.4, 26.2),
            _lobe(nanometres, 0.821, 568.8, 46.9, 40.5)
            + _lobe(nanometres, 0.286, 530.9, 16.3, 31.1),
            _lobe(nanometres, 1.217, 437.0, 11.8, 36.0)
            + _lobe(nanometres, 0.681, 459.0, 26.0, 13.8),
        ]
    )
    linear = np.clip(XYZ_TO_LINEAR_SRGB @ observer, 0.0, None)
    return linear / linear.max()


def screen_colours(linear: np.ndarray) -> np.ndarray:
    """Linear light [-] converted for the screen (sRGB)."""
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def coloured_picture(runs: dict[str, ColourRun], quantity: Quantity, gain: float) -> np.ndarray:
    """An RGB picture (y, x, 3): the Intensities, or the crests of the Fields, of all colours added
    up as light. At Gain 1, an Intensity or a crest as high as in the Source's beam is as bright as
    the screen allows. The Gain multiplies the amplitude, as in the application."""
    colours = {colour: colour_of_light(WAVELENGTHS[colour]) for colour in runs}
    total = sum(colours.values()).max()
    picture = 0.0
    for colour, run in runs.items():
        if quantity is Quantity.INTENSITY:
            values = gain**2 * run.intensity
        else:
            values = gain * np.clip(run.field, 0.0, None)
        picture = picture + values.T[:, :, None] * colours[colour]
    return screen_colours(picture / total)


# ============================================
# PICTURES (matplotlib, which isn't a dependency of the project: see the usage above)
# ============================================

SURFACE, INK, QUIET_INK, LINE = "#191919", "#efefef", "#9c9c9c", "#474747"
CURVE_COLOURS = {"red": "#ff5a4f", "green": "#4fd06a", "blue": "#5a8cff"}
OUTLINE_COLOURS = {OverlayStyle.SOURCE: "#ffd166"}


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
            "savefig.dpi": 100,
        }
    )
    import matplotlib.pyplot

    return matplotlib.pyplot


def save_picture(figure, name: str) -> None:
    """Save a picture as a JPEG, which is much smaller than a PNG for waves."""
    PICTURE_FOLDER.mkdir(parents=True, exist_ok=True)
    path = PICTURE_FOLDER / f"{name}.jpg"
    figure.savefig(path, pil_kwargs={"quality": 90, "subsampling": 0, "optimize": True})
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def draw_light(
    axes, setup: Setup, runs: dict[str, ColourRun], quantity: Quantity, gain: float
) -> None:
    """The whole Scene in the colours of light, with thin outlines."""
    axes.imshow(
        coloured_picture(runs, quantity, gain),
        origin="lower",
        extent=(0, setup.width / MICROMETRE, 0, setup.height / MICROMETRE),
        interpolation="antialiased",
    )
    scene = setup.project("green").scene
    for outline in scene_outlines(scene, setup.width / 1500):
        for line in outline.lines:
            points = np.vstack([line.points, line.points[:1]]) if line.closed else line.points
            axes.plot(
                points[:, 0] / MICROMETRE,
                points[:, 1] / MICROMETRE,
                color=OUTLINE_COLOURS.get(outline.style, "#8a8a8a"),
                linewidth=0.6,
            )
    axes.set_xlim(0, setup.width / MICROMETRE)
    axes.set_ylim(0, setup.height / MICROMETRE)


def draw_profiles(axes, reports: dict[str, BeamReport]) -> None:
    """The Intensity of each colour along the common line."""
    for colour, report in reports.items():
        offsets, intensity = report.profile
        axes.plot(offsets / MICROMETRE, intensity, color=CURVE_COLOURS[colour], linewidth=2)
    axes.set_ylim(bottom=0)
    axes.grid(color=LINE, linewidth=0.5)
    axes.set_axisbelow(True)


# ============================================
# PART 2: THE PRISM
# ============================================

PRISM_REACH = 104e-6  # [m] that the pictures show behind the prism
PRISM_LINE = 100e-6  # [m] behind the prism, where the colours are compared


def prism_setups() -> list[Setup]:
    """The variants of the prism."""
    strong, stronger = CustomGlass(1.7, 10), CustomGlass(1.7, 5)
    real = PrismArm(glass=N_SF11, side=100e-6, waist=11.5e-6, lead=54e-6)
    return [
        setup_around(title, arm, PRISM_REACH)
        for title, arm in (
            ("N-SF11 (a real glass, V = 26), focused", replace(real, focus=PRISM_LINE)),
            ("Custom n = 1.7, V = 10, collimated", PrismArm(glass=strong)),
            ("Custom n = 1.7, V = 10, focused", PrismArm(glass=strong, focus=PRISM_LINE)),
            ("Custom n = 1.7, V = 5, collimated", PrismArm(glass=stronger)),
            ("Custom n = 1.7, V = 5, focused", PrismArm(glass=stronger, focus=PRISM_LINE)),
        )
    ]


def run_variants(
    laboratory: Laboratory, setups: Iterable[Setup], *line_distances: float
) -> list[tuple[Setup, dict[str, ColourRun]]]:
    """Run some Setups and print their numbers. There is one line distance [m] per arm."""
    results = []
    for setup in setups:
        print(f"\n{setup.title}")
        print_cost(setup)
        runs = laboratory.run(setup, report_beams(setup, line_distances))
        print_beams(setup, runs, line_distances)
        results.append((setup, runs))
    return results


def prisms_part(laboratory: Laboratory, pictures: bool) -> None:
    print("\n=== Prisms ===")
    results = run_variants(laboratory, prism_setups(), PRISM_LINE)
    if not pictures:
        return
    pyplot = prepare_pictures()
    figure, rows = pyplot.subplots(
        len(results), 2, figsize=(14, 24.5), layout="constrained", width_ratios=(2.1, 1)
    )
    for (picture, curves), (setup, runs) in zip(rows, results, strict=True):
        draw_light(picture, setup, runs, Quantity.INTENSITY, 1.4 if setup.arms[0].focus else 1.8)
        picture.set_title(setup.title)
        picture.set_ylabel("y [µm]")
        draw_profiles(curves, {colour: runs[colour].numbers[0][0] for colour in COLOURS})
        curves.set_title("Intensity 100 µm behind the prism (Source = 1)")
    rows[-1][0].set_xlabel("x [µm]")
    rows[-1][1].set_xlabel("position across the green beam [µm]")
    save_picture(figure, "prisms")


# ============================================
# PART 3: THE GRATING
# ============================================

GRATING_SCENE_SIZE = (100e-6, 130e-6)  # [m]
GRATING_LINE = 70e-6  # [m] behind the grating, where the first order of green has its focus
HALF_WAVE_THICKNESS = WAVELENGTHS["green"] / 2 / (N_BK7.refractive_index(WAVELENGTHS["green"]) - 1)
REFLECTIVE_THICKNESS = 0.55e-6  # [m] one Design Wavelength


def grating_arm(spacing: float, glass: Glass | None, focus: float | None, **options) -> GratingArm:
    """A grating, and a beam whose first order of green light has its focus at a distance [m], or a
    collimated one (None).

    The focus of an order lies cos²θ times as far away as that of order 0, because the tilted beam
    is narrower by cos θ."""
    cos_squared = 1 - (WAVELENGTHS["green"] / spacing) ** 2  # [-]
    return GratingArm(
        spacing=spacing,
        glass=glass,
        thickness=REFLECTIVE_THICKNESS if glass is None else HALF_WAVE_THICKNESS,
        focus=None if focus is None else focus / cos_squared,
        **options,
    )


def grating_setups() -> list[Setup]:
    """The variants of the grating."""
    width, height = GRATING_SCENE_SIZE
    return [
        Setup(
            f"d = {spacing / MICROMETRE:g} µm, {bars}, {light}",
            width,
            height,
            (grating_arm(spacing, glass, focus, x=16e-6, y=height / 2),),
        )
        for spacing in (1.0e-6, 0.8e-6)
        for glass, bars in ((None, "reflective bars"), (N_BK7, "glass bars"))
        for focus, light in ((None, "collimated"), (GRATING_LINE, "focused"))
    ]


def gratings_part(laboratory: Laboratory, pictures: bool) -> None:
    print("\n=== Gratings ===")
    results = run_variants(laboratory, grating_setups(), GRATING_LINE)
    if not pictures:
        return
    pyplot = prepare_pictures()
    figure, axes = pyplot.subplots(
        4, 4, figsize=(18, 20.5), layout="constrained", height_ratios=(2.9, 1, 2.9, 1)
    )
    for number, (setup, runs) in enumerate(results):
        row, column = divmod(number, 4)
        above, below = axes[2 * row, column], axes[2 * row + 1, column]
        draw_light(above, setup, runs, Quantity.INTENSITY, 1.4 if setup.arms[0].focus else 1.8)
        above.set_title(setup.title)
        above.set_xlabel("x [µm]")
        draw_profiles(below, {colour: runs[colour].numbers[0][2] for colour in COLOURS})
        below.set_title("Intensity across order +1, 70 µm behind")
        below.set_xlabel("position across the green beam [µm]")
        if column == 0:
            above.set_ylabel("y [µm]")
            below.set_ylabel("Intensity, Source = 1")
    save_picture(figure, "gratings")


# ============================================
# PART 4: BOTH IN ONE SCENE, AS PROPOSED FOR WP4.8
# ============================================

SETUP_SIZE = (208e-6, 80e-6)  # [m]
WALL_X, WALL_THICKNESS = 137e-6, 6e-6  # [m] it keeps the light of one half out of the other
WALL_ABSORPTION_LENGTH = 2 * DESIGN_WAVELENGTH  # [m] a softer start reflects less
SETUP_LINES = (62e-6, 46e-6)  # [m] behind prism and grating, where the foci of green light are


def both_setups() -> list[Setup]:
    """Prism on the left, grating on the right, an absorbing wall in between. The second Setup has
    the stronger alternatives of both."""
    width, height = SETUP_SIZE
    wall = BasicShape(
        name="Wall",
        pose=Pose(WALL_X, height / 2),
        geometry=Rectangle(width=WALL_THICKNESS, height=height),
        material=AbsorbingMaterial(
            damping=damping_from_absorption_length(WALL_ABSORPTION_LENGTH, DESIGN_WAVELENGTH)
        ),
    )
    return [
        Setup(
            f"Prism: Custom n = 1.7, V = {abbe_number}. Grating: d = 0.8 µm, {bars}",
            width,
            height,
            (
                PrismArm(
                    glass=CustomGlass(1.7, abbe_number),
                    lead=30e-6,
                    focus=SETUP_LINES[0],
                    x=54e-6,
                    y=51e-6,
                ),
                grating_arm(0.8e-6, glass, SETUP_LINES[1], x=156e-6, y=height / 2),
            ),
            walls=(wall,),
        )
        for abbe_number, glass, bars in (
            (10, None, "reflective bars"),
            (5, N_BK7, "glass bars"),
        )
    ]


def setup_part(laboratory: Laboratory, pictures: bool) -> None:
    print("\n=== Prism and grating in one Scene ===")
    results = run_variants(laboratory, both_setups(), *SETUP_LINES)
    if not pictures:
        return
    pyplot = prepare_pictures()
    for number, (setup, runs) in enumerate(results, start=1):
        figure = pyplot.figure(figsize=(17, 16.5), layout="constrained")
        grid = figure.add_gridspec(3, 2, height_ratios=(2, 2, 0.9))
        for row, (quantity, gain) in enumerate(((Quantity.INTENSITY, 1.4), (Quantity.FIELD, 1.4))):
            axes = figure.add_subplot(grid[row, :])
            draw_light(axes, setup, runs, quantity, gain)
            axes.set_title(f"{quantity.value.capitalize()} view, Gain {gain:g}")
            axes.set_ylabel("y [µm]")
        axes.set_xlabel("x [µm]")
        for column, (index, name) in enumerate(((0, "the prism"), (2, "the grating, order +1"))):
            axes = figure.add_subplot(grid[2, column])
            draw_profiles(axes, {c: runs[c].numbers[column][index] for c in COLOURS})
            axes.set_title(f"{SETUP_LINES[column] / MICROMETRE:.0f} µm behind {name}")
            axes.set_xlabel("position across the green beam [µm], positive to its left")
            axes.set_ylabel("Intensity, Source = 1")
        figure.suptitle(setup.title, fontsize=13)
        save_picture(figure, f"setup_{number}")


# ============================================
# MAIN
# ============================================

PARTS = ("grid", "prisms", "gratings", "setup")


def main() -> None:
    parser = argparse.ArgumentParser(description="Do a grating and a prism convince?")
    parser.add_argument("parts", nargs="*", default=list(PARTS))
    parser.add_argument("--no-pictures", action="store_true")
    arguments = parser.parse_args()
    if unknown := set(arguments.parts) - set(PARTS):
        parser.error(f"unknown parts: {', '.join(sorted(unknown))}")
    pictures = not arguments.no_pictures
    if pictures and importlib.util.find_spec("matplotlib") is None:
        parser.error("pictures need matplotlib: uv run --with matplotlib python ...")
    with contextlib.closing(Laboratory()) as laboratory:
        if "grid" in arguments.parts:
            grid_part(laboratory)
        if "prisms" in arguments.parts:
            prisms_part(laboratory, pictures)
        if "gratings" in arguments.parts:
            gratings_part(laboratory, pictures)
        if "setup" in arguments.parts:
            setup_part(laboratory, pictures)


if __name__ == "__main__":
    main()
