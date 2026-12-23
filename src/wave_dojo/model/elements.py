"""Optical Elements: Lens, Curved Mirror, Basic Shape and Optical Axis (SPEC §5).

Geometry conventions (all in the element's local frame, before its Pose is applied):

- Lens and Curved Mirror: local +x is the direction light travels. The local origin is midway
  between the front vertex at x = -t/2 and the rear vertex at x = +t/2. A radius R > 0 means the
  centre of curvature lies on the +x side of the surface's vertex; R = inf is a flat surface.
  The conic constant K says which curve the surface follows away from its vertex, where R holds:
  0 is a circle, -1 a parabola (``surface_sag``).
- Curved Mirror: the front surface is the reflecting one. The rear surface is the same surface
  shifted by the thickness along x, so the mirror has the same axial thickness everywhere.
- Basic Shape: rectangle, circle, ellipse and Diffraction grating are centred on the local origin.
  A polygon's vertices are given in the local frame.

An element placed directly in the Scene has a Pose. An element attached to an Optical Axis has
none (pose is None): its Pose is derived from the axis and the Gaps (``placed_elements``).

An element that is Switched off (``enabled`` is False) keeps its place in every list, and on an
Optical Axis. Whoever computes waves, warnings or estimates leaves it out. What is attached to a
Switched off axis is off, but keeps its own setting: ``placed_elements`` says what counts.

Two neighbours on an Optical Axis are *cemented* where the rear surface of one is the front surface
of the next (``are_cemented``): they touch, and both surfaces are curved alike. They have one common
surface then, with neither vacuum nor an overlap between them.
"""

import math
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import NamedTuple

from wave_dojo.model.common import (
    Pose,
    ProjectError,
    boolean,
    check_fields,
    finite,
    instance_of,
    non_negative,
    optional,
    positive,
    radius_of_curvature,
    text,
    tuple_of,
    whole_number,
)
from wave_dojo.model.materials import (
    MATERIAL_TYPES,
    Material,
    MaterialKind,
    ReflectiveMaterial,
)

_optional_pose = optional(instance_of(Pose, "a Pose"))
_material = instance_of(MATERIAL_TYPES, "a Material")


def surface_sag(radius: float, height: float, conic: float = 0.0) -> float:
    """Axial distance [m] from a surface's vertex to the surface at a height [m] off the axis.

    Positive when the surface bends toward +x, which is the case for R > 0. A flat surface
    (R = inf) has zero sag. A surface is the conic h² = 2 R s − (1 + K) s², solved for s on the
    side of the vertex. Requires (1 + K) h² <= R².
    """
    if math.isinf(radius):
        return 0.0
    if conic == 0.0:
        # The same for a circle, but it rounds differently. A Lens whose surfaces just touch at
        # the rim, in a file from before there were conic constants, must stay valid.
        return radius - math.copysign(math.sqrt(radius**2 - height**2), radius)
    height_squared = height * height  # [m²]
    root = math.sqrt(1.0 - (1.0 + conic) * height_squared / (radius * radius))  # [-]
    return height_squared / (radius * (1.0 + root))


class EndSurface(NamedTuple):
    """The front or the rear surface of an element, as far as it reaches from the axis."""

    radius: float  # [m]
    conic: float  # [-]
    half_aperture: float  # [m]


def _check_surface_spans_aperture(
    owner: str, names: tuple[str, str], radius: float, conic: float, aperture: float
) -> None:
    """Raise a ProjectError if a surface ends before the rim. ``names`` are the attributes with its
    radius and its conic constant."""
    radius_name, conic_name = names
    half_aperture = aperture / 2  # [m]
    if conic == 0.0:
        if half_aperture > abs(radius):
            raise ProjectError(
                f"{owner}.{radius_name} ({radius!r} m) is smaller than half the clear_aperture "
                f"({half_aperture!r} m), so the surface cannot span the aperture"
            )
    # rounded as in the sag, so that no height within the aperture has a negative root there
    elif (1.0 + conic) * (half_aperture * half_aperture) / (radius * radius) > 1.0:
        end = abs(radius) / math.sqrt(1.0 + conic)  # [m] half the height of the whole ellipse
        raise ProjectError(
            f"{owner}.{radius_name} ({radius!r} m) is too small for {owner}.{conic_name} "
            f"({conic!r}): the surface ends {end!r} m from the axis, before half the "
            f"clear_aperture ({half_aperture!r} m)"
        )


# ============================================
# Lens and Curved Mirror
# ============================================


@dataclass(frozen=True, kw_only=True)
class Lens:
    """A Lens: two conic (circular by default) or flat surfaces and a transparent Material."""

    name: str = ""  # label in the Project tree, may be empty
    enabled: bool = True  # False: Switched off (SPEC §5)
    pose: Pose | None = None
    radius_1: float  # [m] front surface, inf = flat
    radius_2: float  # [m] rear surface, inf = flat
    conic_1: float = 0.0  # [-] conic constant of the front surface, without effect if it is flat
    conic_2: float = 0.0  # [-] of the rear surface
    centre_thickness: float  # [m]
    clear_aperture: float  # [m] full height of the Lens across the axis
    material: Material

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "name": text,
                "enabled": boolean,
                "pose": _optional_pose,
                "radius_1": radius_of_curvature,
                "radius_2": radius_of_curvature,
                "conic_1": finite,
                "conic_2": finite,
                "centre_thickness": positive,
                "clear_aperture": positive,
                "material": _material,
            },
        )
        if self.material.kind is not MaterialKind.TRANSPARENT:
            raise ProjectError(
                f"Lens.material must be transparent, got a {self.material.kind} Material"
            )
        for names in (("radius_1", "conic_1"), ("radius_2", "conic_2")):
            radius, conic = (getattr(self, name) for name in names)
            _check_surface_spans_aperture("Lens", names, radius, conic, self.clear_aperture)
        if self.edge_thickness < 0.0:
            raise ProjectError(
                "Lens surfaces cross inside the clear aperture: the edge thickness would be "
                f"{self.edge_thickness!r} m. Increase centre_thickness or reduce clear_aperture."
            )

    @property
    def edge_thickness(self) -> float:
        """Axial distance [m] between the two surfaces at the rim of the clear aperture.

        The larger of the two results that rounding gives for the Lens and for the same one turned
        front to back. So a Lens without any edge, which is still possible, can be reversed."""
        half_aperture = self.clear_aperture / 2  # [m]
        front_sag = surface_sag(self.radius_1, half_aperture, self.conic_1)  # [m]
        rear_sag = surface_sag(self.radius_2, half_aperture, self.conic_2)  # [m]
        return max(
            (self.centre_thickness + rear_sag) - front_sag,
            (self.centre_thickness - front_sag) + rear_sag,
        )

    def axial_extent(self) -> tuple[float, float]:
        """Local x [m] of the front and rear vertex, used to place the Lens on an Optical Axis."""
        return (-self.centre_thickness / 2, self.centre_thickness / 2)

    def end_surfaces(self) -> tuple[EndSurface, EndSurface]:
        """The front and the rear surface."""
        half = self.clear_aperture / 2  # [m]
        return (
            EndSurface(radius=self.radius_1, conic=self.conic_1, half_aperture=half),
            EndSurface(radius=self.radius_2, conic=self.conic_2, half_aperture=half),
        )


@dataclass(frozen=True, kw_only=True)
class CurvedMirror:
    """A Curved Mirror: one Lens-like surface with a reflective Material behind it."""

    name: str = ""  # label in the Project tree, may be empty
    enabled: bool = True  # False: Switched off (SPEC §5)
    pose: Pose | None = None
    radius: float  # [m] reflecting (front) surface, inf = flat. Concave toward -x: R < 0
    conic: float = 0.0  # [-] conic constant, without effect if the surface is flat
    clear_aperture: float  # [m]
    thickness: float  # [m] axial thickness, the same across the aperture
    material: Material = field(default_factory=ReflectiveMaterial)

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "name": text,
                "enabled": boolean,
                "pose": _optional_pose,
                "radius": radius_of_curvature,
                "conic": finite,
                "clear_aperture": positive,
                "thickness": positive,
                "material": _material,
            },
        )
        if self.material.kind is not MaterialKind.REFLECTIVE:
            raise ProjectError(
                f"CurvedMirror.material must be reflective, got a {self.material.kind} Material"
            )
        _check_surface_spans_aperture(
            "CurvedMirror", ("radius", "conic"), self.radius, self.conic, self.clear_aperture
        )

    def axial_extent(self) -> tuple[float, float]:
        """Local x [m] of the front and rear vertex."""
        return (-self.thickness / 2, self.thickness / 2)

    def end_surfaces(self) -> tuple[EndSurface, EndSurface]:
        """The front and the rear surface, which are the same curve."""
        surface = EndSurface(
            radius=self.radius, conic=self.conic, half_aperture=self.clear_aperture / 2
        )
        return (surface, surface)


# ============================================
# Basic Shape and its geometries
# ============================================


@dataclass(frozen=True, kw_only=True)
class Rectangle:
    """An axis-aligned rectangle (in the local frame) centred on the local origin."""

    width: float  # [m] along local x
    height: float  # [m] along local y

    def __post_init__(self) -> None:
        check_fields(self, {"width": positive, "height": positive})

    def x_extent(self) -> tuple[float, float]:
        return (-self.width / 2, self.width / 2)


@dataclass(frozen=True, kw_only=True)
class Circle:
    """A circle centred on the local origin."""

    radius: float  # [m]

    def __post_init__(self) -> None:
        check_fields(self, {"radius": positive})

    def x_extent(self) -> tuple[float, float]:
        return (-self.radius, self.radius)


@dataclass(frozen=True, kw_only=True)
class Ellipse:
    """An ellipse centred on the local origin, with its axes along local x and y."""

    semi_axis_x: float  # [m]
    semi_axis_y: float  # [m]

    def __post_init__(self) -> None:
        check_fields(self, {"semi_axis_x": positive, "semi_axis_y": positive})

    def x_extent(self) -> tuple[float, float]:
        return (-self.semi_axis_x, self.semi_axis_x)


def _vertex(label: str, value: object) -> tuple[float, float]:
    if isinstance(value, str | bytes) or not hasattr(value, "__len__") or len(value) != 2:
        raise ProjectError(f"{label} must be an (x, y) pair, got {value!r}")
    return (finite(f"{label}.x", value[0]), finite(f"{label}.y", value[1]))


def _cross(origin, point_a, point_b) -> float:
    """z-component of (point_a - origin) × (point_b - origin)."""
    return (point_a[0] - origin[0]) * (point_b[1] - origin[1]) - (point_a[1] - origin[1]) * (
        point_b[0] - origin[0]
    )


def _on_segment(start, end, point) -> bool:
    """Whether a point already known to be collinear with the segment lies on it."""
    return min(start[0], end[0]) <= point[0] <= max(start[0], end[0]) and min(
        start[1], end[1]
    ) <= point[1] <= max(start[1], end[1])


def _segments_intersect(start_a, end_a, start_b, end_b) -> bool:
    """Whether two closed line segments share at least one point (orientation test)."""
    cross_1 = _cross(start_b, end_b, start_a)
    cross_2 = _cross(start_b, end_b, end_a)
    cross_3 = _cross(start_a, end_a, start_b)
    cross_4 = _cross(start_a, end_a, end_b)
    if cross_1 * cross_2 < 0.0 and cross_3 * cross_4 < 0.0:
        return True  # proper crossing: each segment's ends lie on opposite sides of the other
    return (
        (cross_1 == 0 and _on_segment(start_b, end_b, start_a))
        or (cross_2 == 0 and _on_segment(start_b, end_b, end_a))
        or (cross_3 == 0 and _on_segment(start_a, end_a, start_b))
        or (cross_4 == 0 and _on_segment(start_a, end_a, end_b))
    )


@dataclass(frozen=True, kw_only=True)
class Polygon:
    """A simple (not self-crossing) polygon, vertices in the local frame, in either order."""

    vertices: tuple[tuple[float, float], ...]  # [m]

    def __post_init__(self) -> None:
        if isinstance(self.vertices, str | bytes) or not hasattr(self.vertices, "__iter__"):
            raise ProjectError(f"Polygon.vertices must be a sequence, got {self.vertices!r}")
        vertices = tuple(
            _vertex(f"Polygon.vertices[{index}]", vertex)
            for index, vertex in enumerate(self.vertices)
        )
        object.__setattr__(self, "vertices", vertices)
        if len(vertices) < 3:
            raise ProjectError(f"Polygon needs at least 3 vertices, got {len(vertices)}")
        # The fan of triangles from vertex 0 all have zero area only if every vertex is on one
        # line. Not the same as signed_area() == 0, which a symmetric bow tie also gives.
        fan_areas = (
            _cross(vertices[0], vertices[index], vertices[index + 1])
            for index in range(1, len(vertices) - 1)
        )
        if all(area == 0.0 for area in fan_areas):
            raise ProjectError("Polygon has zero area: its vertices are collinear")
        self._check_simple()  # a simple polygon that is not collinear has nonzero area

    def _check_simple(self) -> None:
        vertices = self.vertices
        vertex_count = len(vertices)
        edges = [(vertices[i], vertices[(i + 1) % vertex_count]) for i in range(vertex_count)]
        for index, (start, end) in enumerate(edges):
            if start == end:
                raise ProjectError(f"Polygon.vertices[{index}] repeats the next vertex")
            # adjacent edges share a vertex: only folding straight back onto itself is invalid
            next_end = edges[(index + 1) % vertex_count][1]
            folds_back = _cross(start, end, next_end) == 0.0 and (
                (end[0] - start[0]) * (next_end[0] - end[0])
                + (end[1] - start[1]) * (next_end[1] - end[1])
                < 0.0
            )
            if folds_back:
                raise ProjectError(
                    f"Polygon crosses itself: it folds back at vertex {(index + 1) % vertex_count}"
                )
        for index_a in range(vertex_count):
            for index_b in range(index_a + 2, vertex_count):
                if index_a == 0 and index_b == vertex_count - 1:
                    continue  # adjacent through the closing edge
                if _segments_intersect(*edges[index_a], *edges[index_b]):
                    raise ProjectError(
                        f"Polygon crosses itself: edge {index_a} and edge {index_b} intersect"
                    )

    def signed_area(self) -> float:
        """Area [m²] by the shoelace formula, positive for counter-clockwise vertices."""
        vertices = self.vertices
        twice_area = 0.0  # [m²]
        for index, (x_start, y_start) in enumerate(vertices):
            x_end, y_end = vertices[(index + 1) % len(vertices)]
            twice_area += x_start * y_end - x_end * y_start
        return twice_area / 2

    def x_extent(self) -> tuple[float, float]:
        x_values = [x for x, _ in self.vertices]
        return (min(x_values), max(x_values))


MAXIMUM_SLIT_COUNT = 2000  # [-] more would need a Scene of over 16,000 cells to be of any use


@dataclass(frozen=True, kw_only=True)
class DiffractionGrating:
    """A row of equal bars along local y with slits between them, centred on the local origin.

    N slits lie between N + 1 bars, so the row ends in a bar on both sides. Only the bars are made
    of the Material. The slits don't belong to the element."""

    spacing: float  # [m] d, from the middle of one bar to that of the next
    slit_width: float  # [m] along local y, less than the spacing
    slit_count: int  # [-] N
    thickness: float  # [m] along local x

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "spacing": positive,
                "slit_width": positive,
                "slit_count": whole_number(1, MAXIMUM_SLIT_COUNT),
                "thickness": positive,
            },
        )
        if not self.slit_width < self.spacing:
            raise ProjectError(
                f"DiffractionGrating.slit_width must be less than the spacing of {self.spacing!r} "
                f"m, got {self.slit_width!r}"
            )

    @property
    def bar_width(self) -> float:
        """Of one bar along local y [m]."""
        return self.spacing - self.slit_width

    @property
    def height(self) -> float:
        """From the outer side of the first bar to that of the last one [m]."""
        return self.slit_count * self.spacing + self.bar_width

    def bar_positions(self) -> tuple[float, ...]:
        """Local y of the middle of every bar [m], from below to above."""
        return tuple(
            (index - self.slit_count / 2) * self.spacing for index in range(self.slit_count + 1)
        )

    def x_extent(self) -> tuple[float, float]:
        return (-self.thickness / 2, self.thickness / 2)


type Geometry = Rectangle | Circle | Ellipse | Polygon | DiffractionGrating
GEOMETRY_TYPES = (Rectangle, Circle, Ellipse, Polygon, DiffractionGrating)


@dataclass(frozen=True, kw_only=True)
class BasicShape:
    """A Basic Shape: simple geometry with any Material, used for prisms, stops, blockers and
    gratings."""

    name: str = ""  # label in the Project tree, may be empty
    enabled: bool = True  # False: Switched off (SPEC §5)
    pose: Pose | None = None
    geometry: Geometry
    material: Material

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "name": text,
                "enabled": boolean,
                "pose": _optional_pose,
                "geometry": instance_of(
                    GEOMETRY_TYPES, "a Rectangle, Circle, Ellipse, Polygon or DiffractionGrating"
                ),
                "material": _material,
            },
        )

    def axial_extent(self) -> tuple[float, float]:
        """Local x [m] of the front and rear of the shape. Its x-extent counts as its thickness
        on an Optical Axis (SPEC §5)."""
        return self.geometry.x_extent()

    def end_surfaces(self) -> tuple[EndSurface, EndSurface] | None:
        """The front and the rear surface of a rectangle, which are flat. None for every other
        shape, a grating too: nothing can be cemented to it."""
        if not isinstance(self.geometry, Rectangle):
            return None
        surface = EndSurface(radius=math.inf, conic=0.0, half_aperture=self.geometry.height / 2)
        return (surface, surface)


# ============================================
# Optical Axis
# ============================================

type AttachableElement = Lens | CurvedMirror | BasicShape
ATTACHABLE_ELEMENT_TYPES = (Lens, CurvedMirror, BasicShape)

# [-] of the Design Wavelength: a Gap this thin counts as none, 1.1 nm at 550 nm. Light doesn't
# notice it. A film of vacuum in glass of index n reflects (π d / λ) (n − 1/n) of the amplitude,
# which is 0.5% for n = 1.5, and 3·10⁻⁵ of the light. The grid can't show such a film: it leaves it
# out, or makes it a quarter of a cell thick, which reflects 12 times the amplitude.
TOUCHING_GAP = 1 / 500
_COMPARED_HEIGHTS = 9  # [-] where two surfaces are compared, from the axis to the rim


def are_touching(gap: float, design_wavelength: float) -> bool:
    """Whether a Gap [m] is so thin that the elements on both sides count as touching."""
    return gap <= TOUCHING_GAP * design_wavelength


def are_cemented(
    front: AttachableElement, rear: AttachableElement, gap: float, design_wavelength: float
) -> bool:
    """Whether the rear surface of one element and the front surface of the next one behind it are
    a common surface: nowhere, as far as both reach from the axis, is one further from the other
    than a Gap that counts as none.

    Args:
        front, rear: two neighbours on an Optical Axis.
        gap: between their vertices [m].
        design_wavelength: [m].
    """
    if not are_touching(gap, design_wavelength):
        return False
    front_ends, rear_ends = front.end_surfaces(), rear.end_surfaces()
    if front_ends is None or rear_ends is None:
        return False
    first, second = front_ends[1], rear_ends[0]
    rim = min(first.half_aperture, second.half_aperture)  # [m]
    for step in range(1, _COMPARED_HEIGHTS):
        height = rim * (step / (_COMPARED_HEIGHTS - 1))  # [m]
        distance = (
            gap
            + surface_sag(second.radius, height, second.conic)
            - surface_sag(first.radius, height, first.conic)
        )  # [m]
        if not are_touching(abs(distance), design_wavelength):
            return False
    return True


@dataclass(frozen=True, kw_only=True)
class AxisEntry:
    """One Optical Element attached to an Optical Axis, with its Gap to the element before it.

    The Gap runs from the rear vertex of the previous element (or from the axis origin, for the
    first entry) to the front vertex of this element.
    """

    gap: float  # [m]
    element: AttachableElement

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "gap": non_negative,
                "element": instance_of(
                    ATTACHABLE_ELEMENT_TYPES, "a Lens, CurvedMirror or BasicShape"
                ),
            },
        )
        if self.element.pose is not None:
            raise ProjectError(
                f"A {type(self.element).__name__} on an Optical Axis is positioned by its Gap "
                "and must not have its own Pose"
            )


@dataclass(frozen=True, kw_only=True)
class OpticalAxis:
    """A straight line through the Scene that owns an ordered sequence of Optical Elements.

    The axis starts at its Pose's position and runs along the Pose's angle. Every attached
    element sits on the axis and takes the axis angle as its rotation. While the axis is Switched
    off, so is everything on it.
    """

    name: str = ""  # label in the Project tree, may be empty
    enabled: bool = True  # False: Switched off (SPEC §5)
    pose: Pose
    entries: tuple[AxisEntry, ...] = ()

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "name": text,
                "enabled": boolean,
                "pose": instance_of(Pose, "a Pose"),
                "entries": tuple_of(AxisEntry, "an AxisEntry"),
            },
        )

    def vertices(self) -> tuple[tuple[float, float], ...]:
        """How far along the axis from its origin [m] every element begins and ends, those Switched
        off too. A Gap reaches from the end of one to the beginning of the next."""
        places = []
        distance = 0.0  # [m] to the rear vertex of the previous element
        for entry in self.entries:
            front, rear = entry.element.axial_extent()  # [m] local x
            front_distance = distance + entry.gap  # [m]
            distance = front_distance + (rear - front)
            places.append((front_distance, distance))
        return tuple(places)

    def placed_elements(self) -> tuple[AttachableElement, ...]:
        """The attached elements in order, those Switched off too. Each has its Pose derived from
        the Gaps, and is enabled only if the axis is, too."""
        placed = []
        for entry, (front_distance, _) in zip(self.entries, self.vertices(), strict=True):
            front, _ = entry.element.axial_extent()  # [m] local x
            origin_distance = front_distance - front  # [m]
            x, y = self.pose.to_scene(origin_distance, 0.0)
            placed.append(
                replace(
                    entry.element,
                    pose=Pose(x, y, self.pose.angle),
                    enabled=self.enabled and entry.element.enabled,
                )
            )
        return tuple(placed)

    def cemented_indices(self, design_wavelength: float) -> tuple[int, ...]:
        """The index of the first of every two neighbours that are cemented and both on. The Design
        Wavelength is in m."""
        if not self.enabled:
            return ()
        return tuple(
            index
            for index, (entry, following) in enumerate(pairwise(self.entries))
            if entry.element.enabled
            and following.element.enabled
            and are_cemented(entry.element, following.element, following.gap, design_wavelength)
        )


type OpticalElement = Lens | CurvedMirror | BasicShape | OpticalAxis
OPTICAL_ELEMENT_TYPES = (Lens, CurvedMirror, BasicShape, OpticalAxis)
