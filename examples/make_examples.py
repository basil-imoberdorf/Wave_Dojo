"""Build the example Projects and write them to this folder as JSON (WP1.9).

The examples are demos and regression tests (``tests/test_examples.py``). This script is
their source of truth: every length is derived here from the Design Wavelength, so the numbers
in the files can be traced. The test checks that the files still match this script. After
changing an example, run the script again:

    uv run python examples/make_examples.py

No arguments. It overwrites the JSON files next to it.

The first five use a 1024² visible grid at the default 10 cells per vacuum wavelength (6.6 in
N-BK7, above the resolution warning of 6; ADR 0005), absorbing Edges, and a Design Wavelength of
550 nm (green). The Scenes are 102.4 wavelengths across, as they were on 2048² at 20 cells per
wavelength with the 5-point Laplacian (decided 2026-12-21).

``plano_convex_lens_2048`` is the plano-convex Lens with half the cell size: 2048² visible at
20 cells per vacuum wavelength, M1's playback check at the larger size (SPEC §8).

``cooke_triplet`` and ``telescope`` are the two showcases of optical design. Their lens tables,
Sources and sizes are those of ``studies/showcases.py``, which found out what they show (WP3.7), so
its numbers hold for them.

``newtonian_telescope`` is a third instrument of the same kind (WP3.20). Its numbers are explained
where it is built.

``white_light`` has a white beam on a prism and one on a Diffraction grating (WP4.8), with the setup
that the user chose from the variants of ``studies/white_light.py`` (WP4.1). It has the resolution
that a Spectrum asks for, 12 cells per 467 nm.

An example gets its title in ``wave_dojo/app/examples.py`` and its text in
``wave_dojo/gui/help.md``.
"""

import dataclasses
import math
import sys
from pathlib import Path

from wave_dojo.app.conversions import (
    CELLS_PER_WAVELENGTH_WITH_SPECTRUM,
    damping_from_absorption_length,
)
from wave_dojo.model import (
    DEFAULT_SPECTRUM,
    SPECTRUM,
    AbsorbingMaterial,
    AxisEntry,
    BasicShape,
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    DisplaySettings,
    EdgeKind,
    Edges,
    GaussianBeam,
    Lens,
    LibraryMaterial,
    LineSource,
    OpticalAxis,
    Polygon,
    Pose,
    Probe,
    Project,
    Pulse,
    Rectangle,
    ReflectiveMaterial,
    Scene,
    SimulationSettings,
    Source,
    period,
)
from wave_dojo.model.project_json import save_project

EXAMPLES_FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(EXAMPLES_FOLDER.parent / "studies"))
import showcases  # noqa: E402

DESIGN_WAVELENGTH = 550e-9  # [m] in vacuum
CELLS_PER_WAVELENGTH = 10  # [-] in vacuum, the default (SPEC §3.3)
CELL_SIZE = DESIGN_WAVELENGTH / CELLS_PER_WAVELENGTH  # [m] 55 nm
GRID_CELLS = 1024  # [-] visible cells each way
SCENE_SIZE = GRID_CELLS * CELL_SIZE  # [m] 56.32 µm = 102.4 wavelengths
GLASS = LibraryMaterial(name="N-BK7")
GLASS_INDEX = GLASS.refractive_index_at(DESIGN_WAVELENGTH)  # [-] 1.5185


def wavelengths(count: float) -> float:
    """A length [m] given in vacuum Design Wavelengths."""
    return count * DESIGN_WAVELENGTH


def scene(optical_elements, sources, probes=()) -> Scene:
    return Scene(
        width=SCENE_SIZE,
        height=SCENE_SIZE,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=Edges.uniform(EdgeKind.ABSORBING),
        optical_elements=tuple(optical_elements),
        sources=tuple(sources),
        probes=tuple(probes),
    )


def project(scene_: Scene, duration_periods: float, gain: float = 1.0) -> Project:
    return Project(
        scene=scene_,
        simulation=SimulationSettings(duration=duration_periods * period(DESIGN_WAVELENGTH)),
        display=DisplaySettings(gain=gain),
    )


# ============================================
# PLANE WAVE THROUGH A PLANO-CONVEX LENS
# Curved side toward the light (the orientation with the least spherical aberration).
# f = R / (n − 1) = 60 λ, half aperture 20 λ: numerical aperture 0.33, Fresnel number 6.7.
# The marginal rays focus about 8 λ short of the paraxial focus, so the focus is visibly
# drawn out along the axis.
# ============================================


def plano_convex_lens() -> Project:
    centre_y = SCENE_SIZE / 2  # [m]
    focal_length = wavelengths(60)  # [m]
    half_aperture = wavelengths(20)  # [m]
    radius = focal_length * (GLASS_INDEX - 1)  # [m] 31.1 λ
    sag = radius - math.sqrt(radius**2 - half_aperture**2)  # [m] 7.3 λ
    thickness = sag + wavelengths(1.5)  # [m] edge thickness 1.5 λ
    front_vertex_x = wavelengths(12)  # [m]
    back_focal_distance = focal_length - thickness / GLASS_INDEX  # [m] thick lens, R2 = ∞
    paraxial_focus_x = front_vertex_x + thickness + back_focal_distance  # [m] 72.6 λ
    lens = Lens(
        pose=Pose(x=front_vertex_x + thickness / 2, y=centre_y),
        radius_1=radius,
        radius_2=math.inf,
        centre_thickness=thickness,
        clear_aperture=2 * half_aperture,
        material=GLASS,
    )
    plane_wave = Source(
        pose=Pose(x=wavelengths(6), y=centre_y),
        amplitude=1.0,
        shape=LineSource(length=wavelengths(38)),  # a little short of the aperture
        time_signal=ContinuousWave.with_default_ramp(DESIGN_WAVELENGTH),
    )
    focal_plane = Probe(pose=Pose(x=paraxial_focus_x, y=centre_y), length=wavelengths(20))
    return project(scene([lens], [plane_wave], [focal_plane]), duration_periods=130)


def plano_convex_lens_2048() -> Project:
    """The same Lens and Scene on 2048² visible cells: half the cell size, 20 cells per
    vacuum wavelength."""
    base = plano_convex_lens()
    scene_ = dataclasses.replace(base.scene, cell_size=CELL_SIZE / 2)
    return dataclasses.replace(base, scene=scene_)


# ============================================
# DOUBLE SLIT
# A reflective screen with two slits 2 λ wide, 10 λ apart (centre to centre). The fringes are
# λ / d = 0.1 rad apart, under the single-slit envelope with its first zero at
# asin(λ / w) = 30°.
# ============================================


def double_slit() -> Project:
    centre_y = SCENE_SIZE / 2  # [m]
    screen_x = wavelengths(30)  # [m]
    screen_thickness = wavelengths(1)  # [m]
    slit_width = wavelengths(2)  # [m]
    slit_separation = wavelengths(10)  # [m] centre to centre
    overhang = wavelengths(2)  # [m] past the Edge, so the screen reaches it (clipped there)
    inner_edge = slit_separation / 2 - slit_width / 2  # [m] 4 λ from the centre
    outer_edge = slit_separation / 2 + slit_width / 2  # [m] 6 λ from the centre
    outer_height = centre_y - outer_edge + overhang  # [m] each outer piece of the screen

    def screen_piece(low_y: float, high_y: float) -> BasicShape:
        return BasicShape(
            pose=Pose(x=screen_x, y=(low_y + high_y) / 2),
            geometry=Rectangle(width=screen_thickness, height=high_y - low_y),
            material=ReflectiveMaterial(),
        )

    screen = [
        screen_piece(-overhang, -overhang + outer_height),
        screen_piece(centre_y - inner_edge, centre_y + inner_edge),
        screen_piece(centre_y + outer_edge, centre_y + outer_edge + outer_height),
    ]
    plane_wave = Source(
        pose=Pose(x=wavelengths(12), y=centre_y),
        amplitude=1.0,
        shape=LineSource(length=SCENE_SIZE + 2 * overhang),  # clipped at the Scene
        time_signal=ContinuousWave.with_default_ramp(DESIGN_WAVELENGTH),
    )
    observation_line = Probe(pose=Pose(x=wavelengths(90), y=centre_y), length=wavelengths(80))
    # little light gets through the slits: Gain 3 shows the fringes in both views (and saturates
    # the standing wave in front of the screen)
    return project(scene(screen, [plane_wave], [observation_line]), duration_periods=140, gain=3.0)


# ============================================
# PRISM
# An equilateral N-BK7 prism, apex up, with a Gaussian Beam at minimum deviation: the beam
# crosses the prism parallel to its base and leaves symmetrically, deviated by
# δ = 2 asin(n sin 30°) − 60° = 38.8°. Its light has one wavelength, so nothing is split. The
# example with white light is further down.
# ============================================


def prism() -> Project:
    side = wavelengths(40)  # [m]
    height = side * math.sqrt(3) / 2  # [m]
    centroid = (wavelengths(52), wavelengths(56))  # [m]
    apex_angle = math.radians(60.0)  # [rad]
    deviation = 2 * math.asin(GLASS_INDEX * math.sin(apex_angle / 2)) - apex_angle  # [rad]
    incidence = (deviation + apex_angle) / 2  # [rad] 49.4°, from the face normal
    # the left face's inward normal points at −30°; the beam arrives at `incidence` to it
    beam_angle = math.radians(-30.0) + incidence  # [rad] 19.4°
    glass_prism = BasicShape(
        pose=Pose(x=centroid[0], y=centroid[1]),
        geometry=Polygon(
            vertices=[(-side / 2, -height / 3), (side / 2, -height / 3), (0.0, 2 * height / 3)]
        ),
        material=GLASS,
    )
    entry_point = (centroid[0] - side / 4, centroid[1] + height / 6)  # [m] left face midpoint
    source_distance = wavelengths(30)  # [m] from the Source to the entry point
    beam = Source(
        pose=Pose(
            x=entry_point[0] - source_distance * math.cos(beam_angle),
            y=entry_point[1] - source_distance * math.sin(beam_angle),
            angle=beam_angle,
        ),
        amplitude=1.0,
        shape=GaussianBeam(waist=wavelengths(4)),
        time_signal=ContinuousWave.with_default_ramp(DESIGN_WAVELENGTH),
    )
    return project(scene([glass_prism], [beam]), duration_periods=130)


# ============================================
# CONCAVE MIRROR FOCUSING
# A spherical (circular in 2D) Curved Mirror, R = −80 λ, focuses a plane-wave Pulse at
# |R| / 2 = 40 λ in front of its vertex. Aperture 56 λ: the marginal rays cross the axis about
# 3 λ closer to the mirror (spherical aberration). After the focus the Pulse spreads out
# again, passes back through the (soft) Line Source and leaves through the left Edge.
# ============================================


def concave_mirror() -> Project:
    centre_y = SCENE_SIZE / 2  # [m]
    radius = wavelengths(-80)  # [m] concave toward light from −x
    thickness = wavelengths(2)  # [m]
    front_vertex_x = wavelengths(92)  # [m]
    focus_x = front_vertex_x + radius / 2  # [m] paraxial, 52 λ
    mirror = CurvedMirror(
        pose=Pose(x=front_vertex_x + thickness / 2, y=centre_y),
        radius=radius,
        clear_aperture=wavelengths(56),
        thickness=thickness,
    )
    plane_pulse = Source(
        pose=Pose(x=wavelengths(20), y=centre_y),
        amplitude=1.0,
        shape=LineSource(length=wavelengths(50)),
        time_signal=Pulse.with_default_width(DESIGN_WAVELENGTH),
    )
    focal_plane = Probe(pose=Pose(x=focus_x, y=centre_y), length=wavelengths(20))
    return project(scene([mirror], [plane_pulse], [focal_plane]), duration_periods=180)


# ============================================
# COOKE TRIPLET AND SINGLE LENS
# Both have f = 100 µm and their image plane at the same place, and each is an Optical Axis of its
# own, so that one click exchanges them. A straight and a 20° Gaussian Beam. The Probe stands in the
# image plane across both foci, which are 36 µm apart: pushed 8 µm or more upwards it has only that
# of the tilted beam.
# ============================================

SHOWCASE_PLAYBACK_SPEED = 20.0  # [Periods/s] the fastest: 20 s and 70 s from start to end
PLACE_DIGITS = 9  # [-] decimal places of a length in m: whole nanometres


def named_axis(name: str, lenses, lens_names, front_x: float, y: float, enabled=True):
    """An Optical Axis with the Lenses of a table on it, the first vertex at (front_x, y) [m]."""
    axis = showcases.optical_axis(lenses, round(front_x, PLACE_DIGITS), y)
    entries = tuple(
        dataclasses.replace(entry, element=dataclasses.replace(entry.element, name=lens_name))
        for entry, lens_name in zip(axis.entries, lens_names, strict=True)
    )
    return dataclasses.replace(axis, name=name, entries=entries, enabled=enabled)


def cooke_triplet() -> Project:
    beams = ("straight", "tilted")
    base = showcases.triplet_project("triplet", beams, CELLS_PER_WAVELENGTH)
    centre_y = base.scene.height / 2  # [m]
    triplet = named_axis(
        "Cooke triplet",
        showcases.TRIPLET,
        ("Front crown", "Flint", "Rear crown"),
        showcases.triplet_front_x("triplet"),
        centre_y,
    )
    single_lens = named_axis(
        "Single Lens instead",
        showcases.SINGLE_LENS,
        ("Single Lens",),
        showcases.triplet_front_x("single"),
        centre_y,
        enabled=False,
    )
    image_plane = Probe(
        name="Image plane",
        pose=Pose(x=showcases.IMAGE_PLANE_X, y=centre_y + 18e-6),  # [m] midway between the foci
        length=50e-6,  # [m]
    )
    return dataclasses.replace(
        base,
        scene=dataclasses.replace(
            base.scene, optical_elements=(triplet, single_lens), probes=(image_plane,)
        ),
        display=DisplaySettings(gain=0.45, playback_speed=SHOWCASE_PLAYBACK_SPEED),
    )


# ============================================
# TELESCOPE
# A cemented triplet as the objective and a Plössl eyepiece on one Optical Axis. Of the two stars
# only the one at 2° is on: both together would make fringes. Only the Intensity view is open,
# because with the whole Scene in view a wavelength has about 2 pixels, which gives false patterns
# (moiré) in the Field view.
# ============================================


def telescope() -> Project:
    base = showcases.telescope_project("gaussian", ("straight", "tilted"), CELLS_PER_WAVELENGTH)
    axis = named_axis(
        "Telescope",
        showcases.TELESCOPE,
        (
            *(f"Objective {number}" for number in range(1, 4)),
            *(f"Eyepiece {number}" for number in range(1, 5)),
        ),
        showcases.TELESCOPE_FRONT_X,
        base.scene.height / 2,
    )
    star_on_the_axis, star_at_2_degrees = base.scene.sources
    sources = (dataclasses.replace(star_on_the_axis, enabled=False), star_at_2_degrees)
    return dataclasses.replace(
        base,
        scene=dataclasses.replace(base.scene, optical_elements=(axis,), sources=sources),
        display=DisplaySettings(
            gain=0.6, playback_speed=SHOWCASE_PLAYBACK_SPEED, field_view_visible=False
        ),
    )


# ============================================
# NEWTONIAN TELESCOPE
# A parabolic main mirror, f₁ = 150 µm, and one Lens as the eyepiece, f₂ = R / (n − 1) = 50.1 µm, so
# it magnifies angles 2.99 times. A flat mirror at 45° stands 37 µm in front of the focus and brings
# it out of the tube: 12 µm beyond the rim of the main mirror. The focus is exactly in the front
# focal point of the eyepiece.
# - The eyepiece has its flat side toward the focus, and the other one is an ellipse, K = −0.6. With
#   that, the rays of the star on the axis leave parallel within 0.01°, and those of the one at 2°
#   at 6.0° to 6.7°. With a circle it would be 0.3°, and 6.0° to 8.9°.
# - The flat mirror shades the middle of the main mirror. So the light of a star is drawn as two
#   Gaussian Beams, one above it and one below. They are in step and stand on one wave front, so
#   they are two parts of one plane wave. A beam in the middle would hit the back of that mirror.
# - The flat mirror reaches 9.5 µm up and down from the axis. The light from the rims of the main
#   mirror needs 5.3 µm above and 7.4 µm below, and that of the star at 2° arrives 4 µm further up.
# - Only one star is on, and only the Intensity view is open, as in the telescope of Lenses.
# ============================================

MAIN_FOCAL_LENGTH = 150e-6  # [m]
FOLDED_LENGTH = 37e-6  # [m] of the way to the focus, behind the flat mirror
TUBE_Y = 35e-6  # [m] height of the main axis
CROSSING_X = 24e-6  # [m] where the light on the main axis meets the flat mirror
EYEPIECE_RADIUS = 26e-6  # [m]
EYEPIECE_THICKNESS = 7e-6  # [m]
STAR_ANGLE = math.radians(2.0)  # [rad] of the second star
BEAM_DISTANCE = 17.5e-6  # [m] of both beams from the middle of the light


def newtonian_telescope() -> Project:
    main_mirror_x = CROSSING_X + MAIN_FOCAL_LENGTH - FOLDED_LENGTH  # [m] of its vertex, 137 µm
    main_axis = OpticalAxis(
        name="Main axis",
        pose=Pose(x=0.0, y=TUBE_Y),
        entries=(
            AxisEntry(
                gap=main_mirror_x,
                element=CurvedMirror(
                    name="Main mirror",
                    radius=-2 * MAIN_FOCAL_LENGTH,
                    conic=-1.0,
                    clear_aperture=50e-6,
                    thickness=2e-6,
                ),
            ),
        ),
    )
    flat_thickness = 1e-6  # [m]
    behind_the_surface = flat_thickness / 2 * math.sqrt(0.5)  # [m] in x and in y
    flat_mirror = BasicShape(
        name="Flat mirror",
        pose=Pose(
            x=CROSSING_X - behind_the_surface, y=TUBE_Y - behind_the_surface, angle=math.pi / 4
        ),
        geometry=Rectangle(width=flat_thickness, height=27e-6),
        material=ReflectiveMaterial(),
    )
    # the front focal point of a plano-convex Lens is f − t / n in front of its flat side
    front_focal_distance = (
        EYEPIECE_RADIUS / (GLASS_INDEX - 1) - EYEPIECE_THICKNESS / GLASS_INDEX
    )  # [m] 45.5 µm
    eyepiece_axis = OpticalAxis(
        name="Eyepiece axis",
        pose=Pose(x=CROSSING_X, y=TUBE_Y, angle=math.pi / 2),
        entries=(
            AxisEntry(
                gap=FOLDED_LENGTH + front_focal_distance,
                element=Lens(
                    name="Eyepiece",
                    radius_1=math.inf,
                    radius_2=-EYEPIECE_RADIUS,
                    conic_2=-0.6,
                    centre_thickness=EYEPIECE_THICKNESS,
                    clear_aperture=34e-6,
                    material=GLASS,
                ),
            ),
        ),
    )
    sources = tuple(
        _part_of_a_star(name, angle, side, (CROSSING_X + main_mirror_x) / 2)
        for name, angle in (("Star on the axis", 0.0), ("Star at 2°", STAR_ANGLE))
        for side in (1, -1)
    )
    return Project(
        scene=Scene(
            width=142e-6,
            height=186e-6,
            cell_size=CELL_SIZE,
            design_wavelength=DESIGN_WAVELENGTH,
            edges=Edges.uniform(EdgeKind.ABSORBING),
            optical_elements=(main_axis, flat_mirror, eyepiece_axis),
            sources=sources,
        ),
        simulation=SimulationSettings(duration=1100 * period(DESIGN_WAVELENGTH)),
        display=DisplaySettings(
            gain=0.7, playback_speed=SHOWCASE_PLAYBACK_SPEED, field_view_visible=False
        ),
    )


def _part_of_a_star(name: str, angle: float, side: int, aim_x: float) -> Source:
    """One of the two beams of a star, whose light arrives at an angle [rad] and crosses the main
    axis at aim_x [m]. ``side`` is 1 for the upper one, −1 for the lower one [-]."""
    middle = Pose(x=4e-6, y=TUBE_Y - math.tan(angle) * (aim_x - 4e-6), angle=angle)
    x, y = middle.to_scene(0.0, side * BEAM_DISTANCE)  # [m] on the same wave front
    return Source(
        name=f"{name}, {'upper' if side > 0 else 'lower'} beam",
        enabled=angle == 0.0,
        pose=Pose(x=x, y=y, angle=angle),
        amplitude=1.0,
        shape=GaussianBeam(waist=7e-6, one_sided=True),
        time_signal=ContinuousWave.with_default_ramp(DESIGN_WAVELENGTH),
    )


# ============================================
# WHITE LIGHT ON A PRISM AND A GRATING
# Two white beams (630, 532 and 467 nm). The prism bends blue the most, the grating red. An
# absorbing wall between them keeps the light of one half out of the other.
# - The prism is equilateral. Green light crosses it parallel to its base, so it arrives at
#   asin(n sin 30°) − 30° = 28.7° and leaves at −28.7°, red at −24.8° and blue at −33.2°.
# - Its glass is a Custom n with an Abbe number of 10, which no real glass has. With N-SF11 (V = 26)
#   the colours still touch, and the Scene would have to be twice as large (WP4.1).
# - The grating sends its first orders to asin(λ / d) = ±52.0°, ±41.7° and ±35.7°. There is no
#   second one, because 2 λ > d also for blue.
# - Both beams are focused, because the colours of a collimated one would still overlap at the end
#   of the Scene. Green light is narrowest 62 µm behind the prism and, in the first order, 46 µm
#   behind the grating. The focus distances for that are longer, as light from w₀ = 8 µm spreads
#   (``focus_distance_for`` in the study).
# - 370 Periods: light that goes round in the prism once more arrives at about 350, and changes the
#   colours of the beam that its front reflects upwards.
# ============================================


def white_light() -> Project:
    width, height = 204e-6, 77e-6  # [m]
    prism_x, prism_y = 50e-6, 51e-6  # [m] halfway up, in the middle of the green light
    grating_x, grating_y = 152e-6, height / 2  # [m]
    wall_x = 133e-6  # [m]
    shortest, green, _ = sorted(line.wavelength for line in DEFAULT_SPECTRUM)  # [m] 467, 532 nm

    side = 55e-6  # [m]
    half_side, half_height = side / 2, round(side * math.sqrt(3) / 4, 8)  # [m] whole 10 nm
    glass = CustomIndexMaterial(refractive_index=1.7, abbe_number=10.0)
    green_index = glass.refractive_index_at(DESIGN_WAVELENGTH, green)  # [-]
    # rounded to what one would type, 28.7°
    arrival = math.radians(round(math.degrees(math.asin(green_index / 2)) - 30.0, 1))  # [rad]
    prism = BasicShape(
        name="Prism (exaggerated dispersion)",
        pose=Pose(x=prism_x, y=prism_y),
        geometry=Polygon(
            vertices=((-half_side, -half_height), (half_side, -half_height), (0.0, half_height))
        ),
        material=glass,
    )
    spacing = 0.8e-6  # [m]
    grating = BasicShape(
        name="Grating",
        pose=Pose(x=grating_x, y=grating_y),
        geometry=DiffractionGrating(
            spacing=spacing, slit_width=spacing / 2, slit_count=50, thickness=DESIGN_WAVELENGTH
        ),
        material=ReflectiveMaterial(),
    )
    wall = BasicShape(
        name="Wall",
        pose=Pose(x=wall_x, y=height / 2),
        geometry=Rectangle(width=6e-6, height=height),
        # twice the default length: a softer start reflects less
        material=AbsorbingMaterial(
            damping=damping_from_absorption_length(2 * DESIGN_WAVELENGTH, DESIGN_WAVELENGTH)
        ),
    )

    def white_beam(name: str, x: float, y: float, angle: float, focus_distance: float) -> Source:
        return Source(
            name=name,
            pose=Pose(x=round(x, 8), y=round(y, 8), angle=angle),  # [m] whole 10 nm
            amplitude=1.0,
            shape=GaussianBeam(waist=8e-6, focus_distance=focus_distance, one_sided=True),
            time_signal=ContinuousWave.with_default_ramp(DESIGN_WAVELENGTH),
            wavelength=SPECTRUM,
        )

    def probe_across(name: str, x: float, y: float, angle: float, length: float) -> Probe:
        return Probe(name=name, pose=Pose(x=round(x, 7), y=round(y, 7), angle=angle), length=length)

    to_the_prism = 30e-6  # [m] from the Source to the middle of the first face
    beams = (
        white_beam(
            "White beam on the prism",
            prism_x - side / 4 - to_the_prism * math.cos(arrival),
            prism_y - to_the_prism * math.sin(arrival),
            arrival,
            105.4e-6,
        ),
        white_beam("White beam on the grating", grating_x - 12e-6, grating_y, 0.0, 101.3e-6),
    )
    first_order = math.radians(round(math.degrees(math.asin(green / spacing)), 1))  # [rad] 41.7°
    behind_prism, behind_grating = 62e-6, 40e-6  # [m] along the green light
    probes = (
        probe_across(
            "Behind the prism",
            prism_x + side / 4 + behind_prism * math.cos(arrival),
            prism_y - behind_prism * math.sin(arrival),
            -arrival,
            28e-6,
        ),
        probe_across(
            "Behind the grating",
            grating_x + behind_grating * math.cos(first_order),
            grating_y + behind_grating * math.sin(first_order),
            first_order,
            24e-6,
        ),
    )
    return Project(
        scene=Scene(
            width=width,
            height=height,
            cell_size=shortest / CELLS_PER_WAVELENGTH_WITH_SPECTRUM,
            design_wavelength=DESIGN_WAVELENGTH,
            edges=Edges.uniform(EdgeKind.ABSORBING),
            optical_elements=(prism, grating, wall),
            sources=beams,
            probes=probes,
        ),
        simulation=SimulationSettings(duration=370 * period(DESIGN_WAVELENGTH)),
        display=DisplaySettings(gain=1.4, playback_speed=10.0),
    )


EXAMPLES = {
    "plano_convex_lens": plano_convex_lens,
    "plano_convex_lens_2048": plano_convex_lens_2048,
    "double_slit": double_slit,
    "prism": prism,
    "concave_mirror": concave_mirror,
    "cooke_triplet": cooke_triplet,
    "telescope": telescope,
    "newtonian_telescope": newtonian_telescope,
    "white_light": white_light,
}


def main() -> None:
    for name, build in EXAMPLES.items():
        path = EXAMPLES_FOLDER / f"{name}.json"
        save_project(build(), path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
