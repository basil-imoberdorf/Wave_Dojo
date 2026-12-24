"""Defaults: a new Project, and the nodes that the Builder's items add (SPEC §5, §6).

``new_project(plot_width)`` is the empty Project of File → New. ``builder_node(item, scene, x, y)``
makes the node that dropping a Builder item at (x, y) adds. Its sizes follow the Scene height H and
are rounded to the tidy step. A Preset only sets starting values, so all six Lens Presets give
plain Lenses, also the Aspheric Lens, and the Parabolic Mirror is a plain Curved Mirror. An Optical
Axis always begins at the left Edge, so of its position only the height counts.
"""

import math
from dataclasses import replace
from enum import StrEnum

from wave_dojo.app.conversions import (
    USUAL_CELLS_PER_WAVELENGTH,
    damping_from_absorption_length,
    round_to_step,
    tidy_step,
)
from wave_dojo.app.edits import ListedNode, names_in, numbered_name, type_name
from wave_dojo.model import (
    AbsorbingMaterial,
    BasicShape,
    Circle,
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    DisplaySettings,
    Ellipse,
    GaussianBeam,
    Lens,
    LibraryMaterial,
    LineSource,
    OpticalAxis,
    PointSource,
    Polygon,
    Pose,
    Probe,
    Project,
    ProjectError,
    Rectangle,
    ReflectiveMaterial,
    Scene,
    SimulationSettings,
    Source,
    period,
    surface_sag,
)
from wave_dojo.model.elements import MAXIMUM_SLIT_COUNT

# ============================================
# NEW PROJECT
# ============================================

NEW_DESIGN_WAVELENGTH = 550e-9  # [m]
NEW_CELLS_PER_WAVELENGTH = (
    USUAL_CELLS_PER_WAVELENGTH  # [-] per vacuum wavelength (ADR 0005), one cell per screen pixel
)
NEW_WIDTH_PER_HEIGHT = 3  # [-]
MINIMUM_NEW_HEIGHT = 34  # [Design Wavelengths]
MAXIMUM_NEW_HEIGHT = 133  # [Design Wavelengths]
NEW_DURATION_IN_CROSSINGS = 1.5  # [-] times light needs to cross the Scene's width in vacuum
NEW_PLAYBACK_SPEED = 10.0  # [Periods/s]


def new_project(plot_width: int) -> Project:
    """An empty Project whose Scene fills a plot of this width [device pixels] with one cell per
    pixel. The Scene is exactly three times as wide as high, a whole number of wavelengths."""
    width_per_pixel = NEW_WIDTH_PER_HEIGHT * NEW_CELLS_PER_WAVELENGTH  # [pixels] per λ of height
    height_in_wavelengths = min(
        max(round(plot_width / width_per_pixel), MINIMUM_NEW_HEIGHT), MAXIMUM_NEW_HEIGHT
    )  # [-]
    height = height_in_wavelengths * NEW_DESIGN_WAVELENGTH  # [m]
    width_in_wavelengths = NEW_WIDTH_PER_HEIGHT * height_in_wavelengths  # [-]
    # light crosses one vacuum wavelength per Period
    duration = (
        NEW_DURATION_IN_CROSSINGS * width_in_wavelengths * period(NEW_DESIGN_WAVELENGTH)
    )  # [s]
    return Project(
        scene=Scene(
            width=NEW_WIDTH_PER_HEIGHT * height,
            height=height,
            cell_size=NEW_DESIGN_WAVELENGTH / NEW_CELLS_PER_WAVELENGTH,
            design_wavelength=NEW_DESIGN_WAVELENGTH,
        ),
        simulation=SimulationSettings(duration=duration),
        display=DisplaySettings(playback_speed=NEW_PLAYBACK_SPEED),
    )


# ============================================
# MATERIALS
# ============================================

DEFAULT_GLASS = LibraryMaterial(name="N-BK7")
FALLBACK_GLASS = CustomIndexMaterial(refractive_index=1.5)
DEFAULT_ABSORPTION_LENGTH = 1.0  # [Design Wavelengths] (SPEC §3.2)


def default_glass(design_wavelength: float) -> LibraryMaterial | CustomIndexMaterial:
    """N-BK7, or Custom n = 1.5 if the Design Wavelength [m] is outside its valid range."""
    try:
        DEFAULT_GLASS.refractive_index_at(design_wavelength)
    except ProjectError:
        return FALLBACK_GLASS
    return DEFAULT_GLASS


def default_absorber(design_wavelength: float) -> AbsorbingMaterial:
    """An absorbing Material with an absorption length of one Design Wavelength [m]."""
    absorption_length = DEFAULT_ABSORPTION_LENGTH * design_wavelength  # [m]
    return AbsorbingMaterial(
        damping=damping_from_absorption_length(absorption_length, design_wavelength)
    )


# ============================================
# BUILDER ITEMS
# ============================================


class BuilderItem(StrEnum):
    """The Builder's items, with the text shown for each."""

    BICONVEX_LENS = "Biconvex Lens"
    PLANO_CONVEX_LENS = "Plano-convex Lens"
    BICONCAVE_LENS = "Biconcave Lens"
    PLANO_CONCAVE_LENS = "Plano-concave Lens"
    MENISCUS_LENS = "Meniscus Lens"
    ASPHERIC_LENS = "Aspheric Lens"
    CONCAVE_MIRROR = "Concave Mirror"
    CONVEX_MIRROR = "Convex Mirror"
    PARABOLIC_MIRROR = "Parabolic Mirror"
    RECTANGLE = "Rectangle"
    CIRCLE = "Circle"
    ELLIPSE = "Ellipse"
    POLYGON = "Polygon"
    DIFFRACTION_GRATING = "Diffraction Grating"
    OPTICAL_AXIS = "Optical Axis"
    POINT_SOURCE = "Point Source"
    LINE_SOURCE = "Line Source"
    GAUSSIAN_BEAM = "Gaussian Beam"
    PROBE = "Probe"


LENS_PRESETS = (
    BuilderItem.BICONVEX_LENS,
    BuilderItem.PLANO_CONVEX_LENS,
    BuilderItem.BICONCAVE_LENS,
    BuilderItem.PLANO_CONCAVE_LENS,
    BuilderItem.MENISCUS_LENS,
    BuilderItem.ASPHERIC_LENS,
)
CURVED_MIRRORS = (
    BuilderItem.CONCAVE_MIRROR,
    BuilderItem.CONVEX_MIRROR,
    BuilderItem.PARABOLIC_MIRROR,
)
BASIC_SHAPES = (
    BuilderItem.RECTANGLE,
    BuilderItem.CIRCLE,
    BuilderItem.ELLIPSE,
    BuilderItem.POLYGON,
    BuilderItem.DIFFRACTION_GRATING,
)
SOURCES = (BuilderItem.POINT_SOURCE, BuilderItem.LINE_SOURCE, BuilderItem.GAUSSIAN_BEAM)

BUILDER_GROUPS: dict[str, tuple[BuilderItem, ...]] = {
    "Optical Elements": (
        *LENS_PRESETS,
        *CURVED_MIRRORS,
        *BASIC_SHAPES,
        BuilderItem.OPTICAL_AXIS,
    ),
    "Sources": SOURCES,
    "Probes": (BuilderItem.PROBE,),
}

# all in Scene heights H [-]
LENS_APERTURE = 0.6
LENS_FOCAL_LENGTH = 1.0
MENISCUS_FRONT_RADIUS = 0.4
ASPHERIC_FOCAL_LENGTH = 0.6  # behind the rear vertex. A weak one can't be told from a circle
MIRROR_APERTURE = 0.6
MIRROR_RADIUS = 2.0  # a mirror's focal length is half its radius
PARABOLIC_APERTURE = 0.8
PARABOLIC_RADIUS = 0.7
RECTANGLE_SIZE = (0.2, 0.6)  # along x and y
CIRCLE_RADIUS = 0.15
ELLIPSE_SEMI_AXES = (0.1, 0.2)  # along x and y
PRISM_SIDE = 0.5
GRATING_HEIGHT = 0.6
LINE_SOURCE_LENGTH = 0.6
GAUSSIAN_BEAM_WAIST = 0.1
PROBE_LENGTH = 0.6

MINIMUM_THICKNESS = 2.0  # [Design Wavelengths] of a Lens at its thinnest place, and of a mirror
# [Design Wavelengths] d. The first orders leave at 43° and there is no second one, also for blue
# light at 0.85 of the Design Wavelength (WP4.1)
GRATING_SPACING = 1.45
GRATING_THICKNESS = 1.0  # [Design Wavelengths]
SOURCE_AMPLITUDE = 1.0  # [u]
CONIC_DECIMALS = 4  # [-] of a calculated conic constant: right to 0.001 wavelengths at the rim


class _TidyLengths:
    """Lengths [m] for a Scene, rounded to its tidy step but never to 0."""

    def __init__(self, scene: Scene) -> None:
        self._step = tidy_step(scene.design_wavelength)  # [m]
        self._height = scene.height  # [m]
        self.minimum_thickness = MINIMUM_THICKNESS * scene.design_wavelength  # [m] not rounded

    def tidy(self, length: float) -> float:
        """A length [m] of either sign, rounded. Infinity stays."""
        if math.isinf(length):
            return length
        return math.copysign(max(self._step, round_to_step(abs(length), self._step)), length)

    def heights(self, count: float) -> float:
        """A length given in Scene heights, rounded."""
        return self.tidy(count * self._height)


def _lens(item: BuilderItem, scene: Scene, lengths: _TidyLengths) -> Lens:
    """A Lens Preset with the thin-lens focal length ±H: 1/f = (n − 1)(1/R₁ − 1/R₂) [1/m].

    A plano Lens has its curved side toward −x, where the light comes from (least spherical
    aberration for a collimated beam).

    The Aspheric Lens has its flat side there, which leaves parallel light as it is. Its rear
    surface then brings all of it to one point, at the distance f behind the vertex: n s + √((f −
    s)² + h²) = f for every height h, with the sag s < 0. That is h² = 2 R s − (1 + K) s² with
    R = −(n − 1) f and K = −n², a hyperbola. It holds for any f, but only for this n."""
    glass = default_glass(scene.design_wavelength)
    index_step = glass.refractive_index_at(scene.design_wavelength) - 1.0  # [-] n − 1
    plano_radius = index_step * LENS_FOCAL_LENGTH  # [Scene heights] one surface does all
    flat = math.inf
    rear_conic = 0.0  # [-]
    match item:
        case BuilderItem.BICONVEX_LENS:
            radii = (2.0 * plano_radius, -2.0 * plano_radius)
        case BuilderItem.PLANO_CONVEX_LENS:
            radii = (plano_radius, flat)
        case BuilderItem.BICONCAVE_LENS:
            radii = (-2.0 * plano_radius, 2.0 * plano_radius)
        case BuilderItem.PLANO_CONCAVE_LENS:
            radii = (-plano_radius, flat)
        case BuilderItem.MENISCUS_LENS:
            rear_curvature = 1.0 / MENISCUS_FRONT_RADIUS - 1.0 / plano_radius  # [1/H] 1/R₂
            radii = (MENISCUS_FRONT_RADIUS, 1.0 / rear_curvature)
        case BuilderItem.ASPHERIC_LENS:
            radii = (flat, -index_step * ASPHERIC_FOCAL_LENGTH)
            rear_conic = round(-((1.0 + index_step) ** 2), CONIC_DECIMALS)
        case _:
            raise ValueError(f"{item} is not a Lens Preset")
    radius_1, radius_2 = (lengths.heights(radius) for radius in radii)  # [m]
    aperture = lengths.heights(LENS_APERTURE)  # [m]
    # how much thicker the centre is than the rim, negative for a diverging Lens
    front_sag = surface_sag(radius_1, aperture / 2)  # [m]
    bulge = front_sag - surface_sag(radius_2, aperture / 2, rear_conic)  # [m]
    return Lens(
        radius_1=radius_1,
        radius_2=radius_2,
        conic_2=rear_conic,
        centre_thickness=lengths.tidy(lengths.minimum_thickness + max(0.0, bulge)),
        clear_aperture=aperture,
        material=glass,
    )


def _curved_mirror(item: BuilderItem, lengths: _TidyLengths) -> CurvedMirror:
    aperture, conic = MIRROR_APERTURE, 0.0
    match item:  # concave toward light arriving from −x: R < 0 (SPEC §5)
        case BuilderItem.CONCAVE_MIRROR:
            radius = -MIRROR_RADIUS
        case BuilderItem.CONVEX_MIRROR:
            radius = MIRROR_RADIUS
        case BuilderItem.PARABOLIC_MIRROR:
            radius, aperture, conic = -PARABOLIC_RADIUS, PARABOLIC_APERTURE, -1.0
        case _:
            raise ValueError(f"{item} is not a Curved Mirror")
    return CurvedMirror(
        radius=lengths.heights(radius),
        conic=conic,
        clear_aperture=lengths.heights(aperture),
        thickness=lengths.tidy(lengths.minimum_thickness),
    )


def _basic_shape(item: BuilderItem, scene: Scene, lengths: _TidyLengths) -> BasicShape:
    match item:
        case BuilderItem.RECTANGLE:
            width, height = (lengths.heights(size) for size in RECTANGLE_SIZE)  # [m]
            geometry = Rectangle(width=width, height=height)
        case BuilderItem.CIRCLE:
            geometry = Circle(radius=lengths.heights(CIRCLE_RADIUS))
        case BuilderItem.ELLIPSE:
            semi_axis_x, semi_axis_y = (lengths.heights(size) for size in ELLIPSE_SEMI_AXES)
            geometry = Ellipse(semi_axis_x=semi_axis_x, semi_axis_y=semi_axis_y)
        case BuilderItem.POLYGON:  # an equilateral prism, apex up, centroid at the local origin
            half_side = lengths.heights(PRISM_SIDE / 2)  # [m]
            base_y = lengths.heights(-PRISM_SIDE * math.sqrt(3) / 6)  # [m]
            apex_y = lengths.heights(PRISM_SIDE * math.sqrt(3) / 3)  # [m]
            geometry = Polygon(vertices=((-half_side, base_y), (half_side, base_y), (0.0, apex_y)))
        case BuilderItem.DIFFRACTION_GRATING:
            return BasicShape(geometry=_grating(scene, lengths), material=ReflectiveMaterial())
        case _:
            raise ValueError(f"{item} is not a Basic Shape")
    return BasicShape(geometry=geometry, material=default_glass(scene.design_wavelength))


def _grating(scene: Scene, lengths: _TidyLengths) -> DiffractionGrating:
    """Bars as wide as the slits, so N slits are N d + d/2 high [m]. The thickness isn't rounded: it
    is exactly one Design Wavelength."""
    spacing = lengths.tidy(GRATING_SPACING * scene.design_wavelength)  # [m]
    slit_width = spacing / 2  # [m]
    slit_count = round((GRATING_HEIGHT * scene.height - slit_width) / spacing)  # [-]
    return DiffractionGrating(
        spacing=spacing,
        slit_width=slit_width,
        slit_count=min(max(slit_count, 1), MAXIMUM_SLIT_COUNT),
        thickness=GRATING_THICKNESS * scene.design_wavelength,
    )


def _source(item: BuilderItem, scene: Scene, pose: Pose, lengths: _TidyLengths) -> Source:
    match item:
        case BuilderItem.POINT_SOURCE:
            shape = PointSource()
        case BuilderItem.LINE_SOURCE:
            shape = LineSource(length=lengths.heights(LINE_SOURCE_LENGTH), one_sided=True)
        case BuilderItem.GAUSSIAN_BEAM:
            waist = lengths.heights(GAUSSIAN_BEAM_WAIST)  # [m]
            shape = GaussianBeam(waist=waist, one_sided=True)  # collimated
        case _:
            raise ValueError(f"{item} is not a Source")
    return Source(
        pose=pose,
        amplitude=SOURCE_AMPLITUDE,
        shape=shape,
        time_signal=ContinuousWave.with_default_ramp(scene.design_wavelength),
    )


def builder_node(item: BuilderItem, scene: Scene, x: float, y: float) -> ListedNode:
    """The node that a Builder item adds to a Scene at a position [m], which is taken as it is,
    except that an Optical Axis begins at the left Edge.

    It is named after its type with the lowest number still free in the Scene ("Lens 1"). Add it
    with ``edits.add_node``."""
    lengths = _TidyLengths(scene)
    pose = Pose(x, y)
    if item in SOURCES:
        node = _source(item, scene, pose, lengths)
    elif item is BuilderItem.OPTICAL_AXIS:
        pose = Pose(0.0, y)  # horizontal
        node = OpticalAxis(pose=pose)
    elif item is BuilderItem.PROBE:
        node = Probe(pose=pose, length=lengths.heights(PROBE_LENGTH))
    elif item in CURVED_MIRRORS:
        node = _curved_mirror(item, lengths)
    elif item in BASIC_SHAPES:
        node = _basic_shape(item, scene, lengths)
    else:
        node = _lens(item, scene, lengths)
    return replace(node, pose=pose, name=numbered_name(type_name(node), names_in(scene)))
