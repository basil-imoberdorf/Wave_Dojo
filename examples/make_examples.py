"""Build the example Projects and write them to this folder as JSON (WP1.9).

The examples are demos and regression tests (``tests/test_examples.py``). This script is
their source of truth: every length is derived here from the Design Wavelength, so the numbers
in the files can be traced. The test checks that the files still match this script. After
changing an example, run the script again:

    uv run python examples/make_examples.py

No arguments. It overwrites the JSON files next to it.

Every example uses a 1024² visible grid at the default 10 cells per vacuum wavelength (6.6 in
N-BK7, above the resolution warning of 6; ADR 0005), absorbing Edges, and a Design Wavelength of
550 nm (green). The Scenes are 102.4 wavelengths across, as they were on 2048² at 20 cells per
wavelength with the 5-point Laplacian (decided 2026-12-21).

``plano_convex_lens_2048`` is the plano-convex Lens with half the cell size: 2048² visible at
20 cells per vacuum wavelength, M1's playback check at the larger size (SPEC §8).
"""

import dataclasses
import math
from pathlib import Path

from wave_dojo.model import (
    BasicShape,
    ContinuousWave,
    CurvedMirror,
    DisplaySettings,
    EdgeKind,
    Edges,
    GaussianBeam,
    Lens,
    LibraryMaterial,
    LineSource,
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
# δ = 2 asin(n sin 30°) − 60° = 38.8°. One wavelength only until M4, so no rainbow yet.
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
# 3 λ further from the mirror (spherical aberration). After the focus the Pulse spreads out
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


EXAMPLES = {
    "plano_convex_lens": plano_convex_lens,
    "plano_convex_lens_2048": plano_convex_lens_2048,
    "double_slit": double_slit,
    "prism": prism,
    "concave_mirror": concave_mirror,
}


def main() -> None:
    for name, build in EXAMPLES.items():
        path = EXAMPLES_FOLDER / f"{name}.json"
        save_project(build(), path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
