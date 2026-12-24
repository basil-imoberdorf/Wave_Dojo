"""Save and load a Project as JSON (SPEC §5).

File layout: a top-level object with ``format_version``, ``scene``, ``simulation`` and ``display``.
Every value is in SI units. Choices between kinds (element, geometry, Material, Source shape, time
signal) are objects with a ``"type"`` key. An infinite radius or focus distance is stored as
``null``, so the file is strict JSON (no ``Infinity``). So is the wavelength of a Source that
follows the Design Wavelength, and the Abbe number of a Custom n that is the same for all
wavelengths, and a colour that follows its wavelength. The wavelength of a Source may also be the
word ``"spectrum"``. Elements on an Optical Axis have no ``pose`` key.

Reading is strict: missing required keys, unknown keys (usually typos), wrong types and invalid
values are all rejected with a ProjectError that names the place in the file, for example
``scene.optical_elements[2].radius_1: expected a number or null, got string``. Keys that have a
default in the model may be left out.
"""

import json
import math
import os
from collections.abc import Callable
from enum import Enum
from pathlib import Path

from wave_dojo.model.common import Pose, ProjectError
from wave_dojo.model.elements import (
    AxisEntry,
    BasicShape,
    Circle,
    CurvedMirror,
    DiffractionGrating,
    Ellipse,
    Lens,
    OpticalAxis,
    Polygon,
    Rectangle,
)
from wave_dojo.model.materials import (
    AbsorbingMaterial,
    CustomIndexMaterial,
    LibraryMaterial,
    ReflectiveMaterial,
)
from wave_dojo.model.project import (
    DisplaySettings,
    FieldColormap,
    IntensityColormap,
    Project,
    ScaleMode,
    SimulationSettings,
)
from wave_dojo.model.scene import EdgeKind, Edges, Probe, Scene
from wave_dojo.model.sources import (
    DEFAULT_SPECTRUM,
    SPECTRUM,
    ContinuousWave,
    GaussianBeam,
    LineSource,
    PointSource,
    Pulse,
    Source,
    SpectrumEntry,
    WavePacket,
)

FORMAT_VERSION = 1

_MISSING = object()  # marks a key that has no default and must be present


# ============================================
# Writing
# ============================================


def _length_or_null(value: float) -> float | None:
    return None if math.isinf(value) else value


def _pose_to_dict(pose: Pose) -> dict:
    return {"x": pose.x, "y": pose.y, "angle": pose.angle}


def _material_to_dict(material) -> dict:
    match material:
        case LibraryMaterial():
            return {"type": "library", "name": material.name}
        case CustomIndexMaterial():
            return {
                "type": "custom_index",
                "refractive_index": material.refractive_index,
                "abbe_number": material.abbe_number,
            }
        case ReflectiveMaterial():
            return {"type": "reflective"}
        case AbsorbingMaterial():
            return {"type": "absorbing", "damping": material.damping}
    raise TypeError(f"not a Material: {material!r}")


def _geometry_to_dict(geometry) -> dict:
    match geometry:
        case Rectangle():
            return {"type": "rectangle", "width": geometry.width, "height": geometry.height}
        case Circle():
            return {"type": "circle", "radius": geometry.radius}
        case Ellipse():
            return {
                "type": "ellipse",
                "semi_axis_x": geometry.semi_axis_x,
                "semi_axis_y": geometry.semi_axis_y,
            }
        case Polygon():
            return {"type": "polygon", "vertices": [list(vertex) for vertex in geometry.vertices]}
        case DiffractionGrating():
            return {
                "type": "diffraction_grating",
                "spacing": geometry.spacing,
                "slit_width": geometry.slit_width,
                "slit_count": geometry.slit_count,
                "thickness": geometry.thickness,
            }
    raise TypeError(f"not a Basic Shape geometry: {geometry!r}")


def _element_to_dict(element) -> dict:
    match element:
        case Lens():
            data = {
                "type": "lens",
                "radius_1": _length_or_null(element.radius_1),
                "radius_2": _length_or_null(element.radius_2),
                "conic_1": element.conic_1,
                "conic_2": element.conic_2,
                "centre_thickness": element.centre_thickness,
                "clear_aperture": element.clear_aperture,
                "material": _material_to_dict(element.material),
            }
        case CurvedMirror():
            data = {
                "type": "curved_mirror",
                "radius": _length_or_null(element.radius),
                "conic": element.conic,
                "clear_aperture": element.clear_aperture,
                "thickness": element.thickness,
                "material": _material_to_dict(element.material),
            }
        case BasicShape():
            data = {
                "type": "basic_shape",
                "geometry": _geometry_to_dict(element.geometry),
                "material": _material_to_dict(element.material),
            }
        case OpticalAxis():
            data = {
                "type": "optical_axis",
                "entries": [
                    {"gap": entry.gap, "element": _element_to_dict(entry.element)}
                    for entry in element.entries
                ],
            }
        case _:
            raise TypeError(f"not an Optical Element: {element!r}")
    placement = {} if element.pose is None else {"pose": _pose_to_dict(element.pose)}
    return {
        "type": data.pop("type"),
        "name": element.name,
        "enabled": element.enabled,
        **placement,
        **data,
    }


def _source_shape_to_dict(shape) -> dict:
    match shape:
        case PointSource():
            return {"type": "point"}
        case LineSource():
            return {"type": "line", "length": shape.length, "one_sided": shape.one_sided}
        case GaussianBeam():
            return {
                "type": "gaussian_beam",
                "waist": shape.waist,
                "focus_distance": _length_or_null(shape.focus_distance),
                "one_sided": shape.one_sided,
            }
    raise TypeError(f"not a Source shape: {shape!r}")


def _time_signal_to_dict(signal) -> dict:
    match signal:
        case ContinuousWave():
            return {"type": "continuous_wave", "ramp_time": signal.ramp_time}
        case Pulse():
            return {"type": "pulse", "envelope_width": signal.envelope_width}
        case WavePacket():
            return {"type": "wave_packet"}
    raise TypeError(f"not a time signal: {signal!r}")


def _source_to_dict(source: Source) -> dict:
    return {
        "name": source.name,
        "enabled": source.enabled,
        "pose": _pose_to_dict(source.pose),
        "amplitude": source.amplitude,
        "shape": _source_shape_to_dict(source.shape),
        "time_signal": _time_signal_to_dict(source.time_signal),
        "start_time": source.start_time,
        "wavelength": source.wavelength,
        "colour": source.colour,
    }


def _spectrum_entry_to_dict(entry: SpectrumEntry) -> dict:
    return {"wavelength": entry.wavelength, "enabled": entry.enabled, "colour": entry.colour}


def _probe_to_dict(probe: Probe) -> dict:
    return {
        "name": probe.name,
        "enabled": probe.enabled,
        "pose": _pose_to_dict(probe.pose),
        "length": probe.length,
    }


def _edges_to_dict(edges: Edges) -> dict:
    def kind_or_null(kind: EdgeKind | None) -> str | None:
        return None if kind is None else kind.value

    return {
        "periodic_x": edges.periodic_x,
        "periodic_y": edges.periodic_y,
        "left": kind_or_null(edges.left),
        "right": kind_or_null(edges.right),
        "bottom": kind_or_null(edges.bottom),
        "top": kind_or_null(edges.top),
    }


def project_to_dict(project: Project) -> dict:
    """The Project as plain JSON-compatible data, including ``format_version``."""
    scene = project.scene
    simulation = project.simulation
    display = project.display
    return {
        "format_version": FORMAT_VERSION,
        "scene": {
            "width": scene.width,
            "height": scene.height,
            "cell_size": scene.cell_size,
            "design_wavelength": scene.design_wavelength,
            "spectrum": [_spectrum_entry_to_dict(entry) for entry in scene.spectrum],
            "edges": _edges_to_dict(scene.edges),
            "optical_elements": [_element_to_dict(element) for element in scene.optical_elements],
            "sources": [_source_to_dict(source) for source in scene.sources],
            "probes": [_probe_to_dict(probe) for probe in scene.probes],
        },
        "simulation": {
            "duration": simulation.duration,
            "auto_precompute": simulation.auto_precompute,
        },
        "display": {
            "field_colormap": display.field_colormap.value,
            "intensity_colormap": display.intensity_colormap.value,
            "field_colormap_several": display.field_colormap_several.value,
            "intensity_colormap_several": display.intensity_colormap_several.value,
            "gain": display.gain,
            "scale_mode": display.scale_mode.value,
            "intensity_gain": display.intensity_gain,
            "intensity_scale_mode": (
                None if display.intensity_scale_mode is None else display.intensity_scale_mode.value
            ),
            "playback_speed": display.playback_speed,
            "field_view_visible": display.field_view_visible,
            "intensity_view_visible": display.intensity_view_visible,
        },
    }


def project_to_json(project: Project) -> str:
    """The Project as strict JSON text."""
    return json.dumps(project_to_dict(project), indent=2, allow_nan=False) + "\n"


def save_project(project: Project, path: str | os.PathLike) -> None:
    """Write the Project to a JSON file (UTF-8).

    The text goes to a temporary file next to the target first, which then replaces the target.
    A crash while writing therefore never leaves a half-written Project file.
    """
    path = Path(path)
    text = project_to_json(project)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(text, encoding="utf-8")
    os.replace(temporary_path, path)


# ============================================
# Reading
# ============================================


def _json_type_name(value: object) -> str:
    match value:
        case None:
            return "null"
        case bool():
            return "boolean"
        case int() | float():
            return "number"
        case str():
            return f"string {value!r}"
        case list():
            return "array"
        case dict():
            return "object"
    return type(value).__name__


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


class _ObjectReader:
    """Reads the keys of one JSON object with type checks, and remembers which keys were read
    so that ``finish`` can reject unknown ones."""

    def __init__(self, data: object, path: str) -> None:
        if not isinstance(data, dict):
            raise ProjectError(f"{path or 'file'}: expected an object, got {_json_type_name(data)}")
        self.path = path
        self._data = data
        self._read: set[str] = set()

    def _has(self, key: str, default: object) -> bool:
        """Whether the key is present. Raises if it is missing and has no default."""
        self._read.add(key)
        if key in self._data:
            return True
        if default is _MISSING:
            raise ProjectError(f"{self.path or 'file'}: missing required key {key!r}")
        return False

    def _type_error(self, key: str, expected: str) -> ProjectError:
        return ProjectError(
            f"{_join(self.path, key)}: expected {expected}, got {_json_type_name(self._data[key])}"
        )

    def number(self, key: str, default: object = _MISSING) -> float:
        if not self._has(key, default):
            return default
        value = self._data[key]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise self._type_error(key, "a number")
        return float(value)

    def number_or_infinity(self, key: str, default: object = _MISSING) -> float:
        """A number, where null stands for infinity (a flat surface, a collimated beam)."""
        if not self._has(key, default):
            return default
        if self._data[key] is None:
            return math.inf
        value = self._data[key]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise self._type_error(key, "a number or null")
        return float(value)

    def number_or_null(self, key: str, default: object = _MISSING) -> float | None:
        """A number, where null means that it isn't set."""
        if not self._has(key, default):
            return default
        if self._data[key] is None:
            return None
        value = self._data[key]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise self._type_error(key, "a number or null")
        return float(value)

    def wavelength(self, key: str) -> float | str | None:
        """A Source's wavelength: a number, "spectrum", or null, which a missing key means, too."""
        if self._has(key, None) and isinstance(self._data[key], str):
            if self._data[key] != SPECTRUM:
                raise self._type_error(key, f'a number, null or "{SPECTRUM}"')
            return SPECTRUM
        return self.number_or_null(key, None)

    def string_or_null(self, key: str) -> str | None:
        """A text, where null or a missing key means that it isn't set."""
        if not self._has(key, None) or self._data[key] is None:
            return None
        if not isinstance(self._data[key], str):
            raise self._type_error(key, "a string or null")
        return self._data[key]

    def boolean(self, key: str, default: object = _MISSING) -> bool:
        if not self._has(key, default):
            return default
        value = self._data[key]
        if not isinstance(value, bool):
            raise self._type_error(key, "true or false")
        return value

    def string(self, key: str, default: object = _MISSING) -> str:
        if not self._has(key, default):
            return default
        value = self._data[key]
        if not isinstance(value, str):
            raise self._type_error(key, "a string")
        return value

    def enum[E: Enum](self, key: str, enum_class: type[E], default: object = _MISSING) -> E:
        if not self._has(key, default):
            return default
        value = self._data[key]
        allowed = ", ".join(repr(member.value) for member in enum_class)
        try:
            return enum_class(value)
        except ValueError:
            raise ProjectError(
                f"{_join(self.path, key)}: expected one of {allowed}, got {_json_type_name(value)}"
            ) from None

    def optional_enum[E: Enum](self, key: str, enum_class: type[E]) -> E | None:
        """An enum value or null. A missing key also means None."""
        if not self._has(key, None) or self._data[key] is None:
            return None
        return self.enum(key, enum_class)

    def integer(self, key: str) -> int:
        self._has(key, _MISSING)
        value = self._data[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise self._type_error(key, "an integer")
        return value

    def child(self, key: str) -> "_ObjectReader":
        self._has(key, _MISSING)
        return _ObjectReader(self._data[key], _join(self.path, key))

    def tagged[T](
        self, key: str, readers: dict[str, Callable[["_ObjectReader"], T]], what: str
    ) -> T:
        """Read a required child object whose "type" key selects one of several readers."""
        self._has(key, _MISSING)
        return _read_tagged(self._data[key], _join(self.path, key), readers, what)

    def has(self, key: str) -> bool:
        """Whether an optional key is present (marks it as read)."""
        return self._has(key, None)

    def array(self, key: str, default: object = _MISSING) -> list[tuple[str, object]]:
        """The items of an array, each with its path for error messages."""
        if not self._has(key, default):
            return list(default)
        value = self._data[key]
        if not isinstance(value, list):
            raise self._type_error(key, "an array")
        item_path = _join(self.path, key)
        return [(f"{item_path}[{index}]", item) for index, item in enumerate(value)]

    def replace(self, key: str, old: object, new: object) -> None:
        """Read an old value that no longer exists as a new one."""
        if self._data.get(key) == old:
            self._data = {**self._data, key: new}

    def ignore(self, key: str) -> None:
        """Accept a key that files from older versions have, whatever its value, and drop it."""
        self._data = {name: value for name, value in self._data.items() if name != key}

    def finish(self) -> None:
        unknown = sorted(set(self._data) - self._read)
        if unknown:
            keys = ", ".join(repr(key) for key in unknown)
            allowed = ", ".join(repr(key) for key in sorted(self._read))
            plural = "s" if len(unknown) > 1 else ""
            raise ProjectError(
                f"{self.path or 'file'}: unknown key{plural} {keys}. Allowed keys: {allowed}"
            )


def _build[T](path: str, build: Callable[..., T], **arguments) -> T:
    """Construct a model object and prefix any validation error with its place in the file."""
    try:
        return build(**arguments)
    except ProjectError as error:
        raise ProjectError(f"{path or 'file'}: {error}") from None


def _read_tagged[T](
    data: object, path: str, readers: dict[str, Callable[[_ObjectReader], T]], what: str
) -> T:
    """Read an object whose "type" key selects one of several readers."""
    reader = _ObjectReader(data, path)
    type_name = reader.string("type")
    if type_name not in readers:
        allowed = ", ".join(readers)
        raise ProjectError(
            f"{_join(path, 'type')}: unknown {what} type {type_name!r}. Expected one of: {allowed}"
        )
    result = readers[type_name](reader)
    reader.finish()
    return result


def _read_pose(reader: _ObjectReader) -> Pose:
    result = _build(
        reader.path,
        Pose,
        x=reader.number("x"),
        y=reader.number("y"),
        angle=reader.number("angle", 0.0),
    )
    reader.finish()
    return result


def _read_optional_pose(reader: _ObjectReader) -> Pose | None:
    return _read_pose(reader.child("pose")) if reader.has("pose") else None


_MATERIAL_READERS = {
    "library": lambda reader: _build(reader.path, LibraryMaterial, name=reader.string("name")),
    "custom_index": lambda reader: _build(
        reader.path,
        CustomIndexMaterial,
        refractive_index=reader.number("refractive_index"),
        abbe_number=reader.number_or_null("abbe_number", None),
    ),
    "reflective": lambda reader: ReflectiveMaterial(),
    "absorbing": lambda reader: _build(
        reader.path, AbsorbingMaterial, damping=reader.number("damping")
    ),
}


def _read_material(reader: _ObjectReader):
    return reader.tagged("material", _MATERIAL_READERS, "Material")


def _read_vertices(reader: _ObjectReader) -> list:
    vertices = []
    for path, item in reader.array("vertices"):
        if not isinstance(item, list) or len(item) != 2:
            raise ProjectError(f"{path}: expected an [x, y] pair, got {_json_type_name(item)}")
        for coordinate in item:
            if isinstance(coordinate, bool) or not isinstance(coordinate, int | float):
                raise ProjectError(f"{path}: coordinates must be numbers")
        vertices.append((float(item[0]), float(item[1])))
    return vertices


_GEOMETRY_READERS = {
    "rectangle": lambda reader: _build(
        reader.path, Rectangle, width=reader.number("width"), height=reader.number("height")
    ),
    "circle": lambda reader: _build(reader.path, Circle, radius=reader.number("radius")),
    "ellipse": lambda reader: _build(
        reader.path,
        Ellipse,
        semi_axis_x=reader.number("semi_axis_x"),
        semi_axis_y=reader.number("semi_axis_y"),
    ),
    "polygon": lambda reader: _build(reader.path, Polygon, vertices=_read_vertices(reader)),
    "diffraction_grating": lambda reader: _build(
        reader.path,
        DiffractionGrating,
        spacing=reader.number("spacing"),
        slit_width=reader.number("slit_width"),
        slit_count=reader.integer("slit_count"),
        thickness=reader.number("thickness"),
    ),
}


def _read_lens(reader: _ObjectReader) -> Lens:
    return _build(
        reader.path,
        Lens,
        name=reader.string("name", ""),
        enabled=reader.boolean("enabled", True),
        pose=_read_optional_pose(reader),
        radius_1=reader.number_or_infinity("radius_1"),
        radius_2=reader.number_or_infinity("radius_2"),
        conic_1=reader.number("conic_1", 0.0),
        conic_2=reader.number("conic_2", 0.0),
        centre_thickness=reader.number("centre_thickness"),
        clear_aperture=reader.number("clear_aperture"),
        material=_read_material(reader),
    )


def _read_curved_mirror(reader: _ObjectReader) -> CurvedMirror:
    material_arguments = {"material": _read_material(reader)} if reader.has("material") else {}
    return _build(
        reader.path,
        CurvedMirror,
        name=reader.string("name", ""),
        enabled=reader.boolean("enabled", True),
        pose=_read_optional_pose(reader),
        radius=reader.number_or_infinity("radius"),
        conic=reader.number("conic", 0.0),
        clear_aperture=reader.number("clear_aperture"),
        thickness=reader.number("thickness"),
        **material_arguments,
    )


def _read_basic_shape(reader: _ObjectReader) -> BasicShape:
    geometry = reader.tagged("geometry", _GEOMETRY_READERS, "Basic Shape geometry")
    return _build(
        reader.path,
        BasicShape,
        name=reader.string("name", ""),
        enabled=reader.boolean("enabled", True),
        pose=_read_optional_pose(reader),
        geometry=geometry,
        material=_read_material(reader),
    )


_ATTACHABLE_ELEMENT_READERS = {
    "lens": _read_lens,
    "curved_mirror": _read_curved_mirror,
    "basic_shape": _read_basic_shape,
}


def _read_axis_entry(data: object, path: str) -> AxisEntry:
    reader = _ObjectReader(data, path)
    gap = reader.number("gap")
    element = reader.tagged("element", _ATTACHABLE_ELEMENT_READERS, "attached Optical Element")
    reader.finish()
    return _build(path, AxisEntry, gap=gap, element=element)


def _read_optical_axis(reader: _ObjectReader) -> OpticalAxis:
    return _build(
        reader.path,
        OpticalAxis,
        name=reader.string("name", ""),
        enabled=reader.boolean("enabled", True),
        pose=_read_pose(reader.child("pose")),
        entries=[_read_axis_entry(item, path) for path, item in reader.array("entries", ())],
    )


_OPTICAL_ELEMENT_READERS = {**_ATTACHABLE_ELEMENT_READERS, "optical_axis": _read_optical_axis}

_SOURCE_SHAPE_READERS = {
    "point": lambda reader: PointSource(),
    "line": lambda reader: _build(
        reader.path,
        LineSource,
        length=reader.number("length"),
        one_sided=reader.boolean("one_sided", False),
    ),
    "gaussian_beam": lambda reader: _build(
        reader.path,
        GaussianBeam,
        waist=reader.number("waist"),
        focus_distance=reader.number_or_infinity("focus_distance", math.inf),
        one_sided=reader.boolean("one_sided", False),
    ),
}

_TIME_SIGNAL_READERS = {
    "continuous_wave": lambda reader: _build(
        reader.path, ContinuousWave, ramp_time=reader.number("ramp_time")
    ),
    "pulse": lambda reader: _build(
        reader.path, Pulse, envelope_width=reader.number("envelope_width")
    ),
    "wave_packet": lambda reader: WavePacket(),
}


def _read_source(data: object, path: str) -> Source:
    reader = _ObjectReader(data, path)
    name = reader.string("name", "")
    enabled = reader.boolean("enabled", True)
    pose = _read_pose(reader.child("pose"))
    amplitude = reader.number("amplitude")
    shape = reader.tagged("shape", _SOURCE_SHAPE_READERS, "Source shape")
    time_signal = reader.tagged("time_signal", _TIME_SIGNAL_READERS, "time signal")
    start_time = reader.number("start_time", 0.0)
    wavelength = reader.wavelength("wavelength")
    colour = reader.string_or_null("colour")
    reader.finish()
    return _build(
        path,
        Source,
        name=name,
        enabled=enabled,
        pose=pose,
        amplitude=amplitude,
        shape=shape,
        time_signal=time_signal,
        start_time=start_time,
        wavelength=wavelength,
        colour=colour,
    )


def _read_spectrum_entry(data: object, path: str) -> SpectrumEntry:
    reader = _ObjectReader(data, path)
    result = _build(
        path,
        SpectrumEntry,
        wavelength=reader.number("wavelength"),
        enabled=reader.boolean("enabled", True),
        colour=reader.string_or_null("colour"),
    )
    reader.finish()
    return result


def _read_probe(data: object, path: str) -> Probe:
    reader = _ObjectReader(data, path)
    result = _build(
        path,
        Probe,
        name=reader.string("name", ""),
        enabled=reader.boolean("enabled", True),
        pose=_read_pose(reader.child("pose")),
        length=reader.number("length"),
    )
    reader.finish()
    return result


def _read_edges(reader: _ObjectReader) -> Edges:
    result = _build(
        reader.path,
        Edges,
        periodic_x=reader.boolean("periodic_x", False),
        periodic_y=reader.boolean("periodic_y", False),
        left=reader.optional_enum("left", EdgeKind),
        right=reader.optional_enum("right", EdgeKind),
        bottom=reader.optional_enum("bottom", EdgeKind),
        top=reader.optional_enum("top", EdgeKind),
    )
    reader.finish()
    return result


def _read_scene(reader: _ObjectReader) -> Scene:
    edges_arguments = {"edges": _read_edges(reader.child("edges"))} if reader.has("edges") else {}
    spectrum = DEFAULT_SPECTRUM  # also of files from before WP4.5
    if reader.has("spectrum"):
        spectrum = [_read_spectrum_entry(item, path) for path, item in reader.array("spectrum")]
    elements = [
        _read_tagged(item, path, _OPTICAL_ELEMENT_READERS, "Optical Element")
        for path, item in reader.array("optical_elements", ())
    ]
    result = _build(
        reader.path,
        Scene,
        width=reader.number("width"),
        height=reader.number("height"),
        cell_size=reader.number("cell_size"),
        design_wavelength=reader.number("design_wavelength"),
        spectrum=spectrum,
        optical_elements=elements,
        sources=[_read_source(item, path) for path, item in reader.array("sources", ())],
        probes=[_read_probe(item, path) for path, item in reader.array("probes", ())],
        **edges_arguments,
    )
    reader.finish()
    return result


def _read_simulation(reader: _ObjectReader) -> SimulationSettings:
    reader.ignore("checkpoint_budget")  # a setting until WP3.3
    result = _build(
        reader.path,
        SimulationSettings,
        duration=reader.number("duration"),
        auto_precompute=reader.boolean("auto_precompute", True),
    )
    reader.finish()
    return result


def _read_display(reader: _ObjectReader) -> DisplaySettings:
    defaults = DisplaySettings()
    # the default until WP3.16, removed since
    reader.replace("field_colormap", "wildfire", FieldColormap.RED_BLACK_BLUE.value)
    result = _build(
        reader.path,
        DisplaySettings,
        field_colormap=reader.enum("field_colormap", FieldColormap, defaults.field_colormap),
        intensity_colormap=reader.enum(
            "intensity_colormap", IntensityColormap, defaults.intensity_colormap
        ),
        field_colormap_several=reader.enum(
            "field_colormap_several", FieldColormap, defaults.field_colormap_several
        ),
        intensity_colormap_several=reader.enum(
            "intensity_colormap_several", IntensityColormap, defaults.intensity_colormap_several
        ),
        gain=reader.number("gain", defaults.gain),
        scale_mode=reader.enum("scale_mode", ScaleMode, defaults.scale_mode),
        intensity_gain=reader.number_or_null("intensity_gain", None),
        intensity_scale_mode=reader.optional_enum("intensity_scale_mode", ScaleMode),
        playback_speed=reader.number("playback_speed", defaults.playback_speed),
        field_view_visible=reader.boolean("field_view_visible", defaults.field_view_visible),
        intensity_view_visible=reader.boolean(
            "intensity_view_visible", defaults.intensity_view_visible
        ),
    )
    reader.finish()
    return result


def project_from_dict(data: object) -> Project:
    """Build a Project from parsed JSON data. Raises ProjectError if anything is wrong."""
    reader = _ObjectReader(data, "")
    if not reader.has("format_version"):
        raise ProjectError("file: missing 'format_version', so this is not a Wave Dojo Project")
    version = reader.integer("format_version")
    if version > FORMAT_VERSION:
        raise ProjectError(
            f"format_version {version}: the file was written by a newer version of Wave Dojo "
            f"(this version reads format {FORMAT_VERSION})"
        )
    if version != FORMAT_VERSION:
        raise ProjectError(f"format_version {version} is not supported (expected {FORMAT_VERSION})")
    display_arguments = (
        {"display": _read_display(reader.child("display"))} if reader.has("display") else {}
    )
    project = _build(
        "",
        Project,
        scene=_read_scene(reader.child("scene")),
        simulation=_read_simulation(reader.child("simulation")),
        **display_arguments,
    )
    reader.finish()
    return project


def _reject_constant(name: str) -> None:
    raise ProjectError(f"file: {name} is not allowed in a Project file (strict JSON only)")


def project_from_json(text: str) -> Project:
    """Build a Project from JSON text. Raises ProjectError if anything is wrong."""
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except json.JSONDecodeError as error:
        raise ProjectError(f"file: not valid JSON: {error}") from None
    return project_from_dict(data)


def load_project(path: str | os.PathLike) -> Project:
    """Read a Project from a JSON file (UTF-8). Raises ProjectError if anything is wrong."""
    path = Path(path)
    try:
        return project_from_json(path.read_text(encoding="utf-8"))
    except ProjectError as error:
        raise ProjectError(f"{path.name}: {error}") from None
