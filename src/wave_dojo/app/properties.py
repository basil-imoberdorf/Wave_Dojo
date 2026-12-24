"""The table of fields: what the Properties panel shows for each type of node, and how (SPEC §6).

``FIELDS`` has one entry per model class, and in it one field per attribute: its label, unit,
allowed kinds and tooltip. ``placed_fields`` lists the fields of a node. An attribute that holds
another model object (a Pose, a Material, a Source shape) contributes the fields of that object, so
the list follows the kinds chosen. A new attribute in the model needs one new line here, and a test
fails as long as it is missing.

**Units.** The model stores SI units. A ``Unit`` converts between them and what the panel shows:

=================  ==========  ================================================================
shown              stored      conversion
=================  ==========  ================================================================
µm                 m           10⁻⁶, exactly as if the number had been written in m
Periods (fs)       s           × T = λ / c₀ [s], and 10⁻¹⁵ s for fs
THz                m           λ = c₀ / f, f in 10¹² Hz
°                  rad         × π / 180
absorption length  σ in 1/s    ``conversions.damping_from_absorption_length`` (SPEC §3.2)
cells per λ        dx in m     dx = λ / cells
GiB                byte        × 2³⁰, rounded to a whole byte
× width, × height  m           × the Scene's extent along that axis [m] (relative positions)
=================  ==========  ================================================================

λ is the Design Wavelength, except for the times of a Source that has a wavelength of its own
(``Unit.of_the_source``), and for the cells per λ (``conversions``). The user may also type a value
in one of the unit's ``others``, such as "550 nm".

**Wavelength and frequency** are two fields for one attribute (``stored_as``): the model stores λ,
and f = c₀/λ. One of them is typed and the other only shown, as a preference of the panel says. What
a Source emits (the Design Wavelength, its own, or the Spectrum) is a third field for the same
attribute.

**The Spectrum** (``SpectrumField``) is a list, and the fields of each entry are those of
``SpectrumEntry`` (``spectrum_fields``).

**Fields without an attribute of their own:** the Scene's cells per wavelength (its cell size), and
whether the views are linked. A ``ToggleField`` may change several attributes at once. A
``PreferenceField`` changes how the panel works and nothing in the Project.
"""

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import StrEnum

from wave_dojo.app.colormaps import COLORMAP_NAMES
from wave_dojo.app.conversions import (
    absorption_length_from_damping,
    cells_per_vacuum_wavelength,
    damping_from_absorption_length,
    round_to_step,
    tidy_step,
)
from wave_dojo.app.defaults import (
    FALLBACK_GLASS,
    BuilderItem,
    builder_node,
    default_absorber,
)
from wave_dojo.app.number_text import FEMTOSECOND, short_text
from wave_dojo.model import (
    MATERIAL_LIBRARY_NAMES,
    SPECTRUM,
    SPEED_OF_LIGHT,
    AbsorbingMaterial,
    AxisEntry,
    BasicShape,
    Circle,
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    DisplaySettings,
    EdgeKind,
    Edges,
    Ellipse,
    FieldColormap,
    GaussianBeam,
    IntensityColormap,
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
    Pulse,
    Rectangle,
    ReflectiveMaterial,
    ScaleMode,
    Scene,
    SimulationSettings,
    Source,
    SpectrumEntry,
    WavePacket,
    period,
)
from wave_dojo.model.common import positive

CELLS_PER_WAVELENGTH = "cells_per_wavelength"  # the attribute that stands for Scene.cell_size

type Path = tuple[str | int, ...]  # from a node to a value inside it: ("pose", "x")
type Read = Callable[[str], object]  # the present value of a neighbouring attribute, by its name


# ============================================
# UNITS
# ============================================


@dataclass(frozen=True, kw_only=True)
class Unit:
    """How a stored number is shown and typed. The functions take the number and a wavelength [m]:
    the Design Wavelength, or ``Source.period_wavelength`` if ``of_the_source``."""

    symbol: str
    to_shown: Callable[[float, float], float | Decimal]
    to_model: Callable[[Decimal, float], float]
    # other units the user may type, with their conversion to the stored number
    others: Mapping[str, Callable[[Decimal, float], float]] = field(default_factory=dict)
    note: Callable[[float, float], str] | None = None  # the stored number in another unit
    of_the_source: bool = False


def _in_metres(exponent: int) -> Callable[[Decimal, float], float]:
    """A typed length × 10^exponent [m], shifted as a decimal number, so that 12.3 µm gives
    exactly the float 12.3e-6."""
    return lambda number, _wavelength: float(number.scaleb(exponent))


def _in_micrometres(length: float) -> Decimal:
    """A length [m] in µm."""
    return Decimal(repr(length)).scaleb(6)


def _plain(number: float | Decimal, _wavelength: float) -> float:
    return float(number)


def _as_it_is(symbol: str) -> Unit:
    """A number that is stored as it is typed."""
    return Unit(symbol=symbol, to_shown=_plain, to_model=_plain)


MICROMETRE_SPELLINGS = ("um", "\N{GREEK SMALL LETTER MU}m")

MICROMETRES = Unit(
    symbol="µm",
    to_shown=lambda length, _wavelength: _in_micrometres(length),
    to_model=_in_metres(-6),
    others={
        "nm": _in_metres(-9),
        **dict.fromkeys(MICROMETRE_SPELLINGS, _in_metres(-6)),
        "mm": _in_metres(-3),
    },
)
PERIODS = Unit(
    symbol="Periods",
    to_shown=lambda time, wavelength: time / period(wavelength),
    to_model=lambda number, wavelength: float(number) * period(wavelength),
    others={"fs": lambda number, _wavelength: float(number.scaleb(-15))},
    note=lambda time, _wavelength: f"({short_text(time / FEMTOSECOND)} fs)",
)
PERIODS_OF_THE_SOURCE = replace(PERIODS, of_the_source=True)


def _checked(value: float) -> float:
    """A typed length or frequency that can be converted: greater than 0 and not infinite."""
    if math.isinf(value):
        raise OverflowError
    return positive("value", value)


def _wavelength_from(frequency_exponent: int) -> Callable[[Decimal, float], float]:
    """A typed frequency × 10^exponent [Hz] as a vacuum wavelength λ = c₀/f [m]."""

    def convert(number: Decimal, _wavelength: float) -> float:
        frequency = _checked(float(number.scaleb(frequency_exponent)))  # [Hz]
        return _checked(SPEED_OF_LIGHT / frequency)

    return convert


# the frequency f = c₀/λ of a stored vacuum wavelength
TERAHERTZ = Unit(
    symbol="THz",
    to_shown=lambda wavelength, _: SPEED_OF_LIGHT / wavelength * 1e-12,
    to_model=_wavelength_from(12),
    others={"PHz": _wavelength_from(15), "GHz": _wavelength_from(9), "Hz": _wavelength_from(0)},
)


def _absorption_length(convert: Callable[[Decimal, float], float]) -> Callable[..., float]:
    """A conversion to a length [m] made one to the damping [1/s] with that absorption length."""
    return lambda number, wavelength: damping_from_absorption_length(
        convert(number, wavelength), wavelength
    )


def _positive_length(convert: Callable[[Decimal, float], float]) -> Callable[..., float]:
    """A conversion to a length [m] that refuses what isn't greater than 0."""
    return lambda number, wavelength: _checked(convert(number, wavelength))


# of a Source: its times are shown in Periods of it, so it must make sense also within a Draft
POSITIVE_MICROMETRES = replace(
    MICROMETRES,
    to_model=_positive_length(MICROMETRES.to_model),
    others={symbol: _positive_length(convert) for symbol, convert in MICROMETRES.others.items()},
)
DEGREES = Unit(
    symbol="°",
    to_shown=lambda angle, _wavelength: math.degrees(angle),
    to_model=lambda number, _wavelength: math.radians(float(number)),
    others={"rad": _plain},
)
ABSORPTION_LENGTH = Unit(
    symbol="µm",
    to_shown=lambda damping, wavelength: _in_micrometres(
        absorption_length_from_damping(damping, wavelength)
    ),
    to_model=_absorption_length(MICROMETRES.to_model),
    others={symbol: _absorption_length(convert) for symbol, convert in MICROMETRES.others.items()},
)


def position_unit(extent_name: str, extent: float, relative: bool) -> Unit:
    """The unit of a position along one axis of the Scene.

    Args:
        extent_name: "width" or "height".
        extent: of the Scene along that axis [m].
        relative: whether it is shown as a fraction of the extent, or in µm. Either way the
            other one, and percent, may be typed too.
    """
    size = Decimal(repr(extent))  # [m] decimal, so that 0.2 × 99 µm gives exactly 19.8e-6 m

    def from_fraction(number: Decimal, _wavelength: float) -> float:
        return float(number * size)

    def from_percent(number: Decimal, _wavelength: float) -> float:
        return float(number.scaleb(-2) * size)

    if not relative:
        return replace(MICROMETRES, others={**MICROMETRES.others, "%": from_percent})
    return Unit(
        symbol=f"× {extent_name}",
        to_shown=lambda position, _wavelength: Decimal(repr(position)) / size,
        to_model=from_fraction,
        others={"%": from_percent, "µm": MICROMETRES.to_model, **MICROMETRES.others},
        note=lambda position, _wavelength: f"({short_text(float(_in_micrometres(position)))} µm)",
    )


def _whole(number: Decimal, _wavelength: float) -> int:
    """A typed number of things."""
    if number != number.to_integral_value():
        raise ValueError("it must be a whole number")
    if abs(number) > 1e9:
        raise OverflowError
    return int(number)


PERIODS_PER_SECOND = _as_it_is("Periods/s")
PLAIN_NUMBER = _as_it_is("")
WHOLE_NUMBER = Unit(symbol="", to_shown=_plain, to_model=_whole)


# ============================================
# FIELDS
# ============================================


@dataclass(frozen=True, kw_only=True)
class Special:
    """The one value of a number field that isn't a number: a flat surface, or a collimated beam.
    The panel has a button for it beside the number."""

    value: object  # the stored value
    label: str  # of the button
    shown: str  # in the field, in place of a number
    tooltip: str
    # the number to start from when it is switched off, from the neighbours and the Project
    start: Callable[[Read, Project], object]


@dataclass(frozen=True, kw_only=True)
class Field:
    """One line of the panel."""

    name: str  # the attribute of the model class
    label: str
    tooltip: str = ""
    heading: str = ""  # a new section begins above this field
    is_shown: Callable[[Read], bool] = lambda read: True
    # the attribute it shows and changes, if not ``name``: a frequency is stored as a wavelength
    stored_as: str | None = None


@dataclass(frozen=True, kw_only=True)
class TextField(Field):
    """Free text."""


@dataclass(frozen=True, kw_only=True)
class NumberField(Field):
    unit: Unit
    special: Special | None = None
    # for a position: the Scene's attribute with its extent along the same axis. The panel then has
    # a button that centres it, and may show it relative to the extent (``position_unit``).
    extent: str | None = None
    # for a wavelength or frequency, where None stands for the Design Wavelength
    follows_design_wavelength: bool = False
    # what stands beside the number instead of a unit, from the neighbours: the name of a curve
    remark: Callable[[Read], str] | None = None
    # typed only while the panel's ``type_frequency`` is on (True) or off (False), otherwise only
    # shown. None: always typed
    typed_as_frequency: bool | None = None


@dataclass(frozen=True, kw_only=True)
class ToggleField(Field):
    """On or off."""

    # the attributes to change when it is switched; default: its own
    changes: Callable[[bool, Read], dict[str, object]] | None = None
    # its present value; default: its own attribute
    value: Callable[[Read], bool] | None = None
    is_locked: Callable[[Read], bool] = lambda read: False


@dataclass(frozen=True, kw_only=True)
class PreferenceField(Field):
    """On or off, for a way in which the panel works: an attribute of ``PanelPreferences``. It is
    the same for all nodes and Projects, and switching it is no Edit."""

    states: tuple[str, str] = ("Off", "On")  # what its button says


@dataclass(frozen=True, kw_only=True)
class Option:
    """One entry of a dropdown."""

    label: str
    make: Callable[[Project], object]  # the value to store, with sensible starting values
    matches: Callable[[object], bool]  # whether a stored value is of this kind


@dataclass(frozen=True, kw_only=True)
class ChoiceField(Field):
    """One of several values or kinds. The fields of the chosen kind follow it. With only one
    option there is nothing to choose, and it is shown as a text."""

    options: tuple[Option, ...]


@dataclass(frozen=True, kw_only=True)
class VerticesField(Field):
    """The vertices of a Polygon, a small table of x and y. ``coordinates`` are its columns."""

    coordinates: tuple[NumberField, NumberField]


@dataclass(frozen=True, kw_only=True)
class Part:
    """An attribute that always holds an object of the same class (a Pose): its fields are shown,
    and nothing for the attribute itself. None, as for the Pose of an element on an Optical Axis,
    shows nothing."""

    name: str
    heading: str = ""


@dataclass(frozen=True, kw_only=True)
class ColourField(Field):
    """The colour of the light of a wavelength, which is the attribute ``wavelength`` beside it.
    None: it follows the wavelength."""


@dataclass(frozen=True, kw_only=True)
class SpectrumField(Field):
    """The Spectrum, a list with the fields of a ``SpectrumEntry`` in each line."""


type Entry = Field | Part


# ============================================
# STARTING VALUES
# ============================================


def _starting_front_radius(read: Read, project: Project) -> float:
    return _starting_radius(read, project, "radius_1", +1.0)


def _starting_rear_radius(read: Read, project: Project) -> float:
    return _starting_radius(read, project, "radius_2", -1.0)


def _starting_radius(read: Read, project: Project, name: str, sign: float) -> float:
    """A radius [m] for a Lens surface that was flat: that of the biconvex Preset, bulging
    outwards, or a multiple of it if the Lens is too thin or too high for that."""
    radius = builder_node(BuilderItem.BICONVEX_LENS, project.scene, 0.0, 0.0).radius_1  # [m]
    values = {
        attribute: read(attribute)
        for attribute in (
            "radius_1",
            "radius_2",
            "conic_1",
            "conic_2",
            "centre_thickness",
            "clear_aperture",
            "material",
        )
    }
    return _first_valid(
        sign * radius, lambda candidate: Lens(**(values | {name: candidate})), doublings=40
    )


def _starting_mirror_radius(read: Read, project: Project) -> float:
    """The radius [m] of the concave Preset, or a multiple of it if the mirror is too high."""
    radius = builder_node(BuilderItem.CONCAVE_MIRROR, project.scene, 0.0, 0.0).radius  # [m]
    values = {name: read(name) for name in ("conic", "clear_aperture", "thickness")}
    return _first_valid(
        radius, lambda candidate: CurvedMirror(radius=candidate, **values), doublings=40
    )


def _first_valid(radius: float, build: Callable[[float], object], doublings: int) -> float:
    """The radius [m], doubled as often as it takes to build something valid. If that doesn't help,
    because something else is wrong, the radius itself."""
    candidate = radius
    for _ in range(doublings):
        try:
            build(candidate)
        except ProjectError:
            candidate *= 2.0
        else:
            return candidate
    return radius


def _starting_focus_distance(read: Read, project: Project) -> float:
    """One Scene height [m], like the focal length of the Lens Presets."""
    scene = project.scene
    step = tidy_step(scene.design_wavelength)  # [m]
    return max(step, round_to_step(scene.height, step))


# ============================================
# OPTIONS
# ============================================


def _members(names: Mapping[StrEnum, str]) -> tuple[Option, ...]:
    """Options for the members of an enum, with their labels."""
    return tuple(
        Option(
            label=label,
            make=lambda project, member=member: member,
            matches=lambda value, member=member: value is member,
        )
        for member, label in names.items()
    )


def _kind(label: str, model_class: type, make: Callable[[Project], object]) -> Option:
    return Option(label=label, make=make, matches=lambda value: isinstance(value, model_class))


def _built(item: BuilderItem, attribute: str) -> Callable[[Project], object]:
    """The geometry or shape that a new node from the Builder has in this Scene."""
    return lambda project: getattr(builder_node(item, project.scene, 0.0, 0.0), attribute)


TRANSPARENT_OPTIONS = (
    *(
        Option(
            label=name.replace("CaF2", "CaF₂"),
            make=lambda project, name=name: LibraryMaterial(name=name),
            matches=lambda value, name=name: (
                isinstance(value, LibraryMaterial) and value.name == name
            ),
        )
        for name in MATERIAL_LIBRARY_NAMES
    ),
    _kind("Custom n", CustomIndexMaterial, lambda project: FALLBACK_GLASS),
)
REFLECTIVE_OPTIONS = (
    _kind("Reflective", ReflectiveMaterial, lambda project: ReflectiveMaterial()),
)
ABSORBING_OPTIONS = (
    _kind(
        "Absorbing",
        AbsorbingMaterial,
        lambda project: default_absorber(project.scene.design_wavelength),
    ),
)
GEOMETRY_OPTIONS = (
    _kind("Rectangle", Rectangle, _built(BuilderItem.RECTANGLE, "geometry")),
    _kind("Circle", Circle, _built(BuilderItem.CIRCLE, "geometry")),
    _kind("Ellipse", Ellipse, _built(BuilderItem.ELLIPSE, "geometry")),
    _kind("Polygon", Polygon, _built(BuilderItem.POLYGON, "geometry")),
    _kind(
        "Diffraction Grating",
        DiffractionGrating,
        _built(BuilderItem.DIFFRACTION_GRATING, "geometry"),
    ),
)
SOURCE_SHAPE_OPTIONS = (
    _kind("Point Source", PointSource, _built(BuilderItem.POINT_SOURCE, "shape")),
    _kind("Line Source", LineSource, _built(BuilderItem.LINE_SOURCE, "shape")),
    _kind("Gaussian Beam", GaussianBeam, _built(BuilderItem.GAUSSIAN_BEAM, "shape")),
)
TIME_SIGNAL_OPTIONS = (
    _kind(
        "Continuous Wave",
        ContinuousWave,
        lambda project: ContinuousWave.with_default_ramp(project.scene.design_wavelength),
    ),
    _kind(
        "Pulse", Pulse, lambda project: Pulse.with_default_width(project.scene.design_wavelength)
    ),
    _kind("Wave Packet", WavePacket, lambda project: WavePacket()),
)
EMITTED_OPTIONS = (
    Option(
        label="Design Wavelength",
        make=lambda project: None,
        matches=lambda value: value is None,
    ),
    _kind("Own wavelength", float, lambda project: project.scene.design_wavelength),
    Option(
        label="Spectrum",
        make=lambda project: SPECTRUM,
        matches=lambda value: value == SPECTRUM,
    ),
)
EDGE_OPTIONS = _members({EdgeKind.ABSORBING: "Absorbing", EdgeKind.REFLECTIVE: "Reflective"})
SCALE_MODE_OPTIONS = _members({ScaleMode.FIXED: "Fixed", ScaleMode.AUTO: "Auto"})
FIELD_COLORMAP_OPTIONS, INTENSITY_COLORMAP_OPTIONS = (
    _members({colormap: COLORMAP_NAMES[colormap] for colormap in colormaps})
    for colormaps in (FieldColormap, IntensityColormap)
)
_COLORMAP_TOOLTIP = "Used while all Sources that are on have the same wavelength."
_COLORMAP_SEVERAL_TOOLTIP = (
    "Used while more than one wavelength is emitted. Colours of light shows each\n"
    "wavelength in its own colour, all others show the sum of the waves."
)


# ============================================
# THE TABLE
# ============================================

_NAME = TextField(
    name="name",
    label="Name",
    tooltip="The name in the Project tree. It may be left empty.",
)


def _length(name: str, label: str, tooltip: str = "", **options) -> NumberField:
    return NumberField(name=name, label=label, unit=MICROMETRES, tooltip=tooltip, **options)


def _material(options: tuple[Option, ...]) -> ChoiceField:
    return ChoiceField(name="material", label="Material", heading="Material", options=options)


def _flat(start: Callable[[Read, Project], float]) -> Special:
    return Special(
        value=math.inf,
        label="Flat",
        shown="∞",
        tooltip="A flat surface: its radius is infinite. Type a number to curve it again.",
        start=start,
    )


def curve_name(radius: float, conic: float) -> str:
    """What the curve of a surface is called, from its radius [m] and conic constant [-]."""
    if math.isinf(radius):
        return "flat"
    if conic == 0.0:
        return "circle"
    if conic == -1.0:
        return "parabola"
    return "hyperbola" if conic < -1.0 else "ellipse"


def _conic(name: str, label: str, radius_name: str) -> NumberField:
    """The conic constant of the surface whose radius is another attribute."""
    return NumberField(
        name=name,
        label=label,
        unit=PLAIN_NUMBER,
        remark=lambda read: curve_name(read(radius_name), read(name)),
        tooltip=(
            "Which curve the surface follows. The radius holds in its middle, and the conic\n"
            "constant says how it goes on from there to the rim:\n"
            "0 is a circle. −1 is a parabola: a mirror of it sends parallel light to one point.\n"
            "Between them lie ellipses, flatter toward the rim than a circle, and below −1\n"
            "hyperbolas, still flatter. Above 0, ellipses that curve more toward the rim.\n"
            "Without effect on a flat surface."
        ),
    )


def _periodic(name: str, label: str, edge_names: tuple[str, str]) -> ToggleField:
    """Periodic Edges have no kind of their own. When they get one again, both absorb, as in a new
    Project."""
    return ToggleField(
        name=name,
        label=label,
        tooltip=(
            f"The {edge_names[0]} and the {edge_names[1]} Edge connect to each other:\n"
            "a wave that leaves through one comes back in through the other."
        ),
        changes=lambda on, read: (
            {name: on} | dict.fromkeys(edge_names, None if on else EdgeKind.ABSORBING)
        ),
    )


def _edge(name: str, periodic_name: str) -> ChoiceField:
    return ChoiceField(
        name=name,
        label=f"{name.capitalize()} Edge",
        tooltip="Absorbing: waves leave the Scene. Reflective: they are thrown back.",
        options=EDGE_OPTIONS,
        is_shown=lambda read: not read(periodic_name),
    )


def _one_sided(remains: str) -> ToggleField:
    """The direction of a Line Source or Gaussian Beam (SPEC §3.5).

    Args:
        remains: what a one-sided Source of this shape still emits backwards.
    """
    return ToggleField(
        name="one_sided",
        label="One-sided",
        tooltip=(
            "On: the wave leaves along the Source's x axis only, to the right at 0° rotation.\n"
            "Off: the same wave also leaves to the other side.\n"
            f"{remains}\n"
            "Keep the Source inside one Material: across a surface, some light leaves backwards.\n"
            "Waves that come back pass through the Source either way."
        ),
    )


def _emits_one_wavelength(read: Read) -> bool:
    return read("wavelength") != SPECTRUM


def _wavelength_and_frequency(
    name: str,
    frequency_name: str,
    label: str,
    unit: Unit,
    tooltip: str,
    of_a_source: bool = False,
    heading: str = "",
) -> tuple[NumberField, NumberField, PreferenceField]:
    """A wavelength, its frequency, and the switch that says which of the two is typed.

    Args:
        name: the attribute with the wavelength.
        frequency_name: what the field of the frequency is called.
        label, unit, tooltip: of the wavelength.
        of_a_source: it may follow the Design Wavelength, or not be there because of the Spectrum.
        heading: of the section that begins with it.
    """
    is_shown = _emits_one_wavelength if of_a_source else lambda read: True
    return (
        NumberField(
            name=name,
            label=label,
            unit=unit,
            tooltip=tooltip,
            typed_as_frequency=False,
            follows_design_wavelength=of_a_source,
            is_shown=is_shown,
            heading=heading,
        ),
        NumberField(
            name=frequency_name,
            stored_as=name,
            label="Frequency",
            unit=TERAHERTZ,
            tooltip=(
                "The speed of light divided by the wavelength in vacuum, so 550 nm are 545.1 THz.\n"
                "It stays the same inside glass, where the wave is shorter and slower."
            ),
            typed_as_frequency=True,
            follows_design_wavelength=of_a_source,
            is_shown=is_shown,
        ),
        PreferenceField(
            name="type_frequency",
            is_shown=is_shown,
            label="Type in",
            states=("Wavelength", "Frequency"),
            tooltip=(
                "Which of the two you type. The other one is calculated and shown in grey.\n"
                "Switching changes neither of them."
            ),
        ),
    )


def _colour(is_shown: Callable[[Read], bool] = lambda read: True) -> ColourField:
    return ColourField(
        name="colour",
        label="Colour",
        tooltip=(
            "In which colour this light is shown. It changes nothing in the waves.\n"
            "Click to pick another one."
        ),
        is_shown=is_shown,
    )


def _visible_view(name: str, other_name: str, is_field_view: bool, heading: str) -> ToggleField:
    """A Project file may hide both views, and the window then shows the Field view."""

    def is_visible(read: Read) -> bool:
        return read(name) or (is_field_view and not read(other_name))

    return ToggleField(
        name=name,
        label="Visible",
        tooltip="The last visible view can't be hidden.",
        heading=heading,
        value=is_visible,
        is_locked=lambda read: is_visible(read) and not read(other_name),
    )


def _is_unlinked(read: Read) -> bool:
    return read("intensity_gain") is not None


_GAIN_TOOLTIP = "Multiplies the wave's amplitude before it is coloured."
_SCALE_TOOLTIP = (
    "Fixed: the colours span a range set by the largest Source amplitude.\n"
    "Auto: they span the largest value shown in each Frame."
)

STARTING_ABBE_NUMBER = 10.0  # [-] splits colours well in a small Scene (WP4.1)

FIELDS: dict[type, tuple[Entry, ...]] = {
    # ---- the Scene ----
    Scene: (
        _length("width", "Width", "Extent of the visible Scene along x", heading="Size"),
        _length("height", "Height", "Extent of the visible Scene along y"),
        PreferenceField(
            name="scale_positions",
            label="Scale positions",
            tooltip=(
                "What happens to the Sources, Optical Elements and Probes when the width or height "
                "changes.\n"
                "Off: they stay where they are.\n"
                "On: they move along, so that one at 20% of the width stays at 20%. Their sizes, "
                "and the\nGaps on an Optical Axis, stay as they are."
            ),
        ),
        *_wavelength_and_frequency(
            "design_wavelength",
            "design_frequency",
            "Design Wavelength",
            MICROMETRES,
            "The wavelength in vacuum of every Source that has none of its own, and the one at\n"
            "which glass has its refractive index. 550 nm can be typed as 0.55 or as 550 nm.\n"
            "Changing it keeps the cells per wavelength, and the number of oscillations in a\n"
            "Source's ramp or Pulse. All other lengths and times stay.",
            heading="Wave and grid",
        ),
        NumberField(
            name=CELLS_PER_WAVELENGTH,
            label="Cells per wavelength",
            unit=PLAIN_NUMBER,
            tooltip=(
                "Grid cells per wavelength in vacuum, which sets the cell size. The shortest\n"
                "wavelength counts: the Design Wavelength, or a shorter one of a Source.\n"
                "More cells are more accurate. Twice as many take 4 times the memory and\n"
                "about 8 times as long."
            ),
        ),
        SpectrumField(
            name="spectrum",
            label="Spectrum",
            heading="Spectrum",
            tooltip=(
                "The wavelengths that a Source emits at once if “Spectrum” is chosen for it.\n"
                "All Sources share this list."
            ),
        ),
        Part(name="edges", heading="Edges"),
    ),
    SpectrumEntry: (
        NumberField(
            name="wavelength",
            label="Wavelength",
            unit=POSITIVE_MICROMETRES,
            tooltip=(
                "In vacuum. 532 nm can be typed as 0.532 or as 532 nm. While a Source emits the\n"
                "Spectrum, the shortest wavelength of all sets the grid, also if it is off."
            ),
        ),
        ToggleField(
            name="enabled",
            label="On",
            tooltip="On: Sources with the Spectrum emit it. Each one that is on takes as much\n"
            "time and memory as the first.",
        ),
        _colour(),
    ),
    Edges: (
        _periodic("periodic_x", "Periodic along x", ("left", "right")),
        _edge("left", "periodic_x"),
        _edge("right", "periodic_x"),
        _periodic("periodic_y", "Periodic along y", ("bottom", "top")),
        _edge("bottom", "periodic_y"),
        _edge("top", "periodic_y"),
    ),
    # ---- the settings ----
    SimulationSettings: (
        NumberField(
            name="duration",
            label="Duration",
            unit=PERIODS,
            tooltip=(
                "Simulated time, in Periods of the Design Wavelength. In one Period, light\n"
                "travels one Design Wavelength in vacuum.\n"
                "In fs: type for example 500 fs."
            ),
        ),
        ToggleField(
            name="auto_precompute",
            label="Automatic Precompute",
            tooltip="Precompute by itself, right after every edit.",
        ),
    ),
    DisplaySettings: (
        _visible_view("field_view_visible", "intensity_view_visible", True, heading="Field view"),
        ChoiceField(
            name="field_colormap",
            label="Colormap",
            tooltip=_COLORMAP_TOOLTIP,
            options=FIELD_COLORMAP_OPTIONS,
        ),
        ChoiceField(
            name="field_colormap_several",
            label="With several wavelengths",
            tooltip=_COLORMAP_SEVERAL_TOOLTIP,
            options=FIELD_COLORMAP_OPTIONS,
        ),
        _visible_view(
            "intensity_view_visible", "field_view_visible", False, heading="Intensity view"
        ),
        ChoiceField(
            name="intensity_colormap",
            label="Colormap",
            tooltip=_COLORMAP_TOOLTIP,
            options=INTENSITY_COLORMAP_OPTIONS,
        ),
        ChoiceField(
            name="intensity_colormap_several",
            label="With several wavelengths",
            tooltip=_COLORMAP_SEVERAL_TOOLTIP,
            options=INTENSITY_COLORMAP_OPTIONS,
        ),
        ToggleField(
            name="linked",
            label="Linked views",
            heading="Gain and scale",
            tooltip=(
                "Both views use the same Gain and the same scale mode.\n"
                "Linking them again takes those of the Field view."
            ),
            value=lambda read: not _is_unlinked(read),
            changes=lambda on, read: {
                "intensity_gain": None if on else read("gain"),
                "intensity_scale_mode": None if on else read("scale_mode"),
            },
        ),
        NumberField(name="gain", label="Gain", unit=PLAIN_NUMBER, tooltip=_GAIN_TOOLTIP),
        ChoiceField(
            name="scale_mode",
            label="Scale mode",
            tooltip=_SCALE_TOOLTIP,
            options=SCALE_MODE_OPTIONS,
        ),
        NumberField(
            name="intensity_gain",
            label="Gain, Intensity view",
            unit=PLAIN_NUMBER,
            tooltip=f"{_GAIN_TOOLTIP}\nThe intensity is multiplied by its square.",
            is_shown=_is_unlinked,
        ),
        ChoiceField(
            name="intensity_scale_mode",
            label="Scale mode, Intensity view",
            tooltip=_SCALE_TOOLTIP,
            options=SCALE_MODE_OPTIONS,
            is_shown=_is_unlinked,
        ),
        NumberField(
            name="playback_speed",
            label="Playback speed",
            unit=PERIODS_PER_SECOND,
            tooltip="Simulated Periods of the Design Wavelength per second of real time,\n"
            "from 0.25 to 20.",
            heading="Playback",
        ),
    ),
    # ---- Optical Elements ----
    Lens: (
        _NAME,
        Part(name="pose", heading="Position"),
        _length(
            "radius_1",
            "Front radius R₁",
            "Radius of the surface that light travelling along the element's x axis meets first.\n"
            "Positive: it bulges toward the light. Negative: it is hollow toward the light.",
            heading="Shape",
            special=_flat(_starting_front_radius),
        ),
        _conic("conic_1", "Conic constant K₁", "radius_1"),
        _length(
            "radius_2",
            "Rear radius R₂",
            "Radius of the surface where the light leaves the Lens.\n"
            "Negative: it bulges outwards, as in a biconvex Lens. Positive: it is hollow.",
            special=_flat(_starting_rear_radius),
        ),
        _conic("conic_2", "Conic constant K₂", "radius_2"),
        _length(
            "centre_thickness",
            "Centre thickness",
            "Thickness of the Lens on its axis, from the front surface to the rear one",
        ),
        _length(
            "clear_aperture",
            "Clear aperture",
            "The full height of the Lens across its axis. It can't be larger than twice\n"
            "a surface's radius, less for a conic constant above 0, more for one below.",
        ),
        _material(TRANSPARENT_OPTIONS),
    ),
    CurvedMirror: (
        _NAME,
        Part(name="pose", heading="Position"),
        _length(
            "radius",
            "Radius R",
            "Radius of the reflecting surface, for light travelling along the element's x axis.\n"
            "Negative: concave, it focuses the light at half the radius.\n"
            "Positive: convex, it spreads the light.",
            heading="Shape",
            special=_flat(_starting_mirror_radius),
        ),
        _conic("conic", "Conic constant K", "radius"),
        _length(
            "clear_aperture",
            "Clear aperture",
            "The full height of the mirror across its axis. It can't be larger than twice\n"
            "the radius, less for a conic constant above 0, more for one below.",
        ),
        _length("thickness", "Thickness", "Thickness along the axis, the same everywhere"),
        _material(REFLECTIVE_OPTIONS),
    ),
    BasicShape: (
        _NAME,
        Part(name="pose", heading="Position"),
        ChoiceField(name="geometry", label="Geometry", heading="Shape", options=GEOMETRY_OPTIONS),
        _material((*TRANSPARENT_OPTIONS, *REFLECTIVE_OPTIONS, *ABSORBING_OPTIONS)),
    ),
    OpticalAxis: (_NAME, Part(name="pose", heading="Position")),
    AxisEntry: (
        _length(
            "gap",
            "Gap",
            "Distance along the Optical Axis from the element before this one,\n"
            "or from the start of the axis for the first element",
            heading="Position on the Optical Axis",
        ),
        Part(name="element"),
    ),
    Pose: (
        _length("x", "Position x", "Distance from the left Edge of the Scene", extent="width"),
        _length("y", "Position y", "Distance from the bottom Edge of the Scene", extent="height"),
        PreferenceField(
            name="relative_positions",
            label="Relative position",
            tooltip=(
                "On: positions are shown and typed as a fraction of the Scene's width and height, "
                "so 0.2 is at 20%.\n"
                "Off: in µm. 20% can be typed either way."
            ),
        ),
        NumberField(
            name="angle",
            label="Rotation",
            unit=DEGREES,
            tooltip="Counter-clockwise. At 0° the element's x axis points to the right.",
        ),
    ),
    Rectangle: (
        _length("width", "Width", "Along the element's x axis"),
        _length("height", "Height", "Along the element's y axis"),
    ),
    Circle: (_length("radius", "Radius"),),
    Ellipse: (
        _length("semi_axis_x", "Semi-axis x", "Half the extent along the element's x axis"),
        _length("semi_axis_y", "Semi-axis y", "Half the extent along the element's y axis"),
    ),
    Polygon: (
        VerticesField(
            name="vertices",
            label="Vertices",
            tooltip=(
                "Relative to the element's position and rotation, in order around the shape.\n"
                "The sides must not cross each other."
            ),
            coordinates=(_length("x", "x"), _length("y", "y")),
        ),
    ),
    DiffractionGrating: (
        _length(
            "spacing",
            "Spacing d",
            "From the middle of one bar to the middle of the next one. Together with the\n"
            "wavelength, it alone decides in which directions the light leaves: the closer the\n"
            "bars, the larger the angles.",
        ),
        _length(
            "slit_width",
            "Slit width",
            "Of every gap between two bars, less than the spacing. The bars take up the rest.\n"
            "It decides how bright the orders are, but not where they go.",
        ),
        NumberField(
            name="slit_count",
            label="Number of slits",
            unit=WHOLE_NUMBER,
            tooltip=(
                "There is one bar more than slits, so the grating ends in a bar on both sides.\n"
                "The more slits the light covers, the sharper the orders."
            ),
        ),
        _length("thickness", "Thickness", "Of the bars, along the element's x axis"),
    ),
    # ---- Materials ----
    LibraryMaterial: (),  # its name is the choice itself
    ReflectiveMaterial: (),
    CustomIndexMaterial: (
        NumberField(
            name="refractive_index",
            label="Refractive index n",
            unit=PLAIN_NUMBER,
            tooltip="At the Design Wavelength. At least 1.",
        ),
        NumberField(
            name="abbe_number",
            label="Abbe number V",
            unit=PLAIN_NUMBER,
            tooltip=(
                "How little n depends on the wavelength: the smaller the number, the more the\n"
                "glass spreads the colours. Real glasses have about 20 to 95.\n"
                "At least 1, and n must stay at least 1 at every wavelength in use.\n"
                "It matters for Sources with another wavelength than the Design Wavelength."
            ),
            special=Special(
                value=None,
                label="Constant n",
                shown="∞",
                tooltip="On: n is the same at every wavelength. "
                "Type a number to make it depend on the wavelength.",
                start=lambda read, project: STARTING_ABBE_NUMBER,
            ),
        ),
    ),
    AbsorbingMaterial: (
        NumberField(
            name="damping",
            label="Absorption length",
            unit=ABSORPTION_LENGTH,
            tooltip=(
                "The distance over which the wave's amplitude falls to 1/e, about a third.\n"
                "A shorter one absorbs in less space but reflects more."
            ),
        ),
    ),
    # ---- Sources and Probes ----
    Source: (
        _NAME,
        Part(name="pose", heading="Position"),
        ChoiceField(name="shape", label="Shape", heading="Shape", options=SOURCE_SHAPE_OPTIONS),
        NumberField(
            name="amplitude",
            label="Amplitude",
            unit=PLAIN_NUMBER,
            tooltip=(
                "Height of the emitted wave, relative to the other Sources.\n"
                "A negative amplitude inverts the wave."
            ),
            heading="Wave",
        ),
        ChoiceField(
            name="light",
            stored_as="wavelength",
            label="Light",
            options=EMITTED_OPTIONS,
            tooltip=(
                "Design Wavelength: that of the Scene. The Source follows its changes.\n"
                "Own wavelength: a number that you type below.\n"
                "Spectrum: all wavelengths in the list of the Scene at once, by default red,\n"
                "green and blue, each with the full amplitude. Each is computed on its own, and\n"
                "the grid gets at least 12 cells for the shortest one. So a Precompute with red,\n"
                "green and blue takes about 8 times as long as with 550 nm alone."
            ),
        ),
        *_wavelength_and_frequency(
            "wavelength",
            "frequency",
            "Wavelength",
            POSITIVE_MICROMETRES,
            "In vacuum. 550 nm can be typed as 0.55 or as 550 nm. Typing a number gives the\n"
            "Source a wavelength of its own.\n"
            "A shorter one than all others makes the grid finer: half of it takes 4 times the\n"
            "memory and about 8 times as long.",
            of_a_source=True,
        ),
        _colour(is_shown=lambda read: isinstance(read("wavelength"), float)),
        ChoiceField(name="time_signal", label="Time signal", options=TIME_SIGNAL_OPTIONS),
        NumberField(
            name="start_time",
            label="Start time",
            unit=PERIODS,
            tooltip="When the Source begins to emit, in Periods of the Design Wavelength like the\n"
            "time slider. Sources with the same number start together, whatever their wavelength.",
        ),
    ),
    PointSource: (),
    LineSource: (
        _length("length", "Length", "Length of the emitting line, across the beam"),
        _one_sided("The two ends of the line still send weak round waves backwards."),
    ),
    GaussianBeam: (
        _length(
            "waist",
            "Waist radius w₀",
            "Distance from the beam's axis at which the amplitude falls to 1/e, about a third.\n"
            "The emitting line is 4 times as long.",
        ),
        _length(
            "focus_distance",
            "Focus distance",
            "Distance from the Source to the point the beam is aimed at. Diffraction moves\n"
            "the brightest spot closer to the Source, above all for a narrow beam.",
            special=Special(
                value=math.inf,
                label="Collimated",
                shown="∞",
                tooltip="A parallel beam: its focus is infinitely far away. "
                "Type a number to focus it.",
                start=_starting_focus_distance,
            ),
        ),
        _one_sided("A narrow or strongly focused beam still sends a little light backwards."),
    ),
    ContinuousWave: (
        NumberField(
            name="ramp_time",
            label="Ramp time",
            unit=PERIODS_OF_THE_SOURCE,
            tooltip="How long the wave takes to grow to its full amplitude, in oscillations of\n"
            "this Source. Another wavelength keeps their number. With the Spectrum, they are\n"
            "oscillations of the Design Wavelength.\n"
            "A sudden start would emit other wavelengths too.",
        ),
    ),
    Pulse: (
        NumberField(
            name="envelope_width",
            label="Envelope width τ",
            unit=PERIODS_OF_THE_SOURCE,
            tooltip="Duration of the Pulse: the amplitude falls to 61% at τ before and after\n"
            "its middle, which is emitted 4 τ after the start time. It counts oscillations of\n"
            "this Source, and another wavelength keeps their number. With the Spectrum, they\n"
            "are oscillations of the Design Wavelength, and all colours take equally long.",
        ),
    ),
    WavePacket: (),
    Probe: (
        _NAME,
        Part(name="pose", heading="Position"),
        _length("length", "Length", "Length of the line along which it measures", heading="Shape"),
    ),
}


# ============================================
# THE FIELDS OF A NODE
# ============================================


@dataclass(frozen=True, kw_only=True)
class PlacedField:
    """A field of a particular node, with the way from the node to its value."""

    field: Field
    path: Path
    heading: str  # of the section that begins with it, or ""

    @property
    def parent(self) -> Path:
        """The way to the object that has the attribute."""
        return self.path[:-1]

    @property
    def value_path(self) -> Path:
        """The way from the node to the stored value: ``path``, unless the field shows a value that
        belongs to another one."""
        stored_as = self.field.stored_as
        return self.path if stored_as is None else (*self.parent, stored_as)


def attribute(owner: object, name: str | int) -> object:
    """An attribute of a model object, those that only the panel has included, or the item of a
    tuple."""
    if isinstance(name, int):
        return owner[name]
    if name == CELLS_PER_WAVELENGTH and isinstance(owner, Scene):
        return cells_per_vacuum_wavelength(owner)
    return getattr(owner, name)


def placed_fields(
    model_class: type, value_at: Callable[[Path], object], path: Path = (), heading: str = ""
) -> Iterator[PlacedField]:
    """The fields to show for an object of a class, in the order of the panel.

    Args:
        model_class: of the object at the path.
        value_at: returns the present value at a path.
        path: from the node to the object.
        heading: of the section the first field begins, if it has none of its own.
    """
    for entry in FIELDS[model_class]:
        entry_path = (*path, entry.name)
        heading = entry.heading or heading
        if isinstance(entry, Part):
            part = value_at(entry_path)
            if part is None:
                continue
            for placed in placed_fields(type(part), value_at, entry_path, heading):
                heading = ""
                yield placed
        elif entry.is_shown(lambda name: value_at((*path, name))):
            placed = PlacedField(field=entry, path=entry_path, heading=heading)
            yield placed
            heading = ""
            if isinstance(entry, ChoiceField):
                chosen = type(value_at(placed.value_path))
                if chosen in FIELDS:
                    yield from placed_fields(chosen, value_at, entry_path)


def spectrum_fields(placed: PlacedField, index: int) -> dict[str, PlacedField]:
    """The fields of one entry in a ``SpectrumField``, by the names of its attributes."""
    return {
        entry.name: PlacedField(field=entry, path=(*placed.path, index, entry.name), heading="")
        for entry in FIELDS[SpectrumEntry]
    }


def vertex_fields(placed: PlacedField, index: int) -> tuple[PlacedField, PlacedField]:
    """The x and y field of one vertex in a ``VerticesField``."""
    return tuple(
        PlacedField(field=coordinate, path=(*placed.path, index, axis), heading="")
        for axis, coordinate in enumerate(placed.field.coordinates)
    )
