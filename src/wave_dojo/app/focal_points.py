"""Focal point and Expected focus of every Lens and Curved Mirror, and the marks that show them over
the waves (SPEC §6, *Focal points*).

**Focal point:** the textbook value, for rays close to the axis (paraxial). Of a Lens of refractive
index n and thickness t, by the lensmaker's equation for a thick Lens:

    1/f = (n − 1) (1/R₁ − 1/R₂ + (n − 1) t / (n R₁ R₂)),

and it lies f (1 − (n − 1) t / (n R₁)) behind the rear vertex. For light from the other side the
Lens is turned around: −R₂ and −R₁ take the places of R₁ and R₂. The focal length f is the same, but
not the distance from the glass. That of a mirror lies |R|/2 in front of a concave one and behind a
convex one. Where the light only seems to come from the focal point, it is *virtual*, and its
distance here is negative. Conic constants change nothing about it, because close to its vertex
every surface is like a circle.

**Expected focus:** where the brightest point should really be (``expected_focus.py``). Only for a
focal point that isn't virtual.

**Of a whole Optical Axis:** the Focal points of all its Lenses together (``ray_matrices.py``),
without an Expected focus.

**Marks.** An element of its own always shows them. An Optical Axis and what is on it do only while
one of them is selected (decided with the user, WP3.12), because a telescope of seven Lenses would
have up to 28 (WP3.18 changed what they show):

- *An element on it:* its own marks. If it is a Lens cemented to others, those of the whole
  *cemented group* instead, which counts as one Lens (``contacts.py``). What a cemented Lens would
  do alone in air never happens.
- *The axis:* the Focal points of all Lenses together, and those of every single Lens, cemented
  group and Curved Mirror. Each of the latter has a number (``FocalMark.group``), which gives its
  marks and the outlines of its elements the same colour. If there is only one, its Focal points are
  those of all together, and show once. There are no dots here: a group has no Expected focus, and
  one that is missing at some of the crosshairs would be a riddle.

**Flat mirrors** in the way of the light turn it, and the mark is where it is focused then
(``flat_mirrors.py``, WP3.20). The mark says so in its tooltip and label (``reflected_by``). The
distances of a FocalPoint count along the light, so they stay the same. Everything else in the
Scene is ignored, as always. A virtual focal point stays, because no light goes there.

A mark says whose it is (``owner``), and whether that has to be written beside it (``is_labelled``),
because it isn't the mark of what is selected or stands alone.

Distances count from the vertex where the light leaves. Both sides of a Lens are given, but only the
front of a Curved Mirror, which is its reflecting surface (SPEC §5). All at the Design Wavelength,
unless a function is asked for another ``light``. The Focal points of the other wavelengths in use
are shown apart from these (``chromatic_shift.py``).
"""

import math
from dataclasses import dataclass, replace
from enum import Enum, auto

from wave_dojo.app.contacts import cemented_group, lens_groups
from wave_dojo.app.edits import ListedNode, NodeGroup, NodePath, display_name
from wave_dojo.app.expected_focus import expected_focus_of_lens, expected_focus_of_mirror
from wave_dojo.app.flat_mirrors import FlatSide, light_path, names_of, scene_flat_sides
from wave_dojo.app.number_text import MICROMETRE, short_text
from wave_dojo.app.ray_matrices import WEAKEST_POWER, LensSystem, lens_system
from wave_dojo.model import BasicShape, CurvedMirror, Lens, OpticalAxis, Scene


@dataclass(frozen=True, kw_only=True)
class FocalPoint:
    """Where light along the axis is focused that arrives from one side."""

    from_front: bool  # the light arrives along local +x
    along: float  # [-] 1 if the light leaves along local +x, −1 if along −x
    focal_length: float  # [m] negative if the light diverges
    distance: float  # [m] of the focal point, negative if it is virtual
    expected_distance: float | None  # [m] of the Expected focus, None if there is none
    local_x: float  # [m] of the focal point, on the axis of the element or on the Optical Axis
    expected_local_x: float | None  # [m]

    @property
    def is_virtual(self) -> bool:
        return self.distance <= 0


def _lens_focal_point(lens: Lens, index: float, wavelength: float | None, front: bool):
    """The FocalPoint for light from the front or from the rear, None without any power. The
    wavelength [m] is for the Expected focus. None: leave that out."""
    thickness = lens.centre_thickness  # [m]
    # as the light meets them, with x along its way [m]
    first, second = lens.radius_1, lens.radius_2
    conics = lens.conic_1, lens.conic_2  # [-]
    if not front:
        first, second = -second, -first
        conics = conics[::-1]
    power = (index - 1) * (
        1 / first - 1 / second + (index - 1) * thickness / (index * first) / second
    )  # [1/m]
    if abs(power) * lens.clear_aperture < WEAKEST_POWER:
        return None
    focal_length = 1 / power  # [m]
    distance = focal_length * (1 - (index - 1) * thickness / (index * first))  # [m]
    expected = None
    if distance > 0 and wavelength is not None:
        half_aperture = lens.clear_aperture / 2  # [m]
        expected = expected_focus_of_lens(
            first, second, thickness, half_aperture, index, wavelength, *conics
        )
    along = 1.0 if front else -1.0  # [-] the way of the light, on the local x axis
    return FocalPoint(
        from_front=front,
        along=along,
        focal_length=focal_length,
        distance=distance,
        expected_distance=expected,
        local_x=along * (thickness / 2 + distance),
        expected_local_x=None if expected is None else along * (thickness / 2 + expected),
    )


def _mirror_focal_point(mirror: CurvedMirror, wavelength: float) -> FocalPoint | None:
    if mirror.clear_aperture / abs(mirror.radius) < WEAKEST_POWER:
        return None
    distance = -mirror.radius / 2  # [m] R < 0 is concave toward the light
    expected = None
    if distance > 0:
        expected = expected_focus_of_mirror(
            -mirror.radius, mirror.clear_aperture / 2, wavelength, mirror.conic
        )
    vertex = -mirror.thickness / 2  # [m]
    return FocalPoint(
        from_front=True,
        along=-1.0,  # back to where it came from
        focal_length=distance,
        distance=distance,
        expected_distance=expected,
        local_x=vertex - distance,
        expected_local_x=None if expected is None else vertex - expected,
    )


def focal_points(
    element: Lens | CurvedMirror | BasicShape, design_wavelength: float, light: float | None = None
) -> tuple[FocalPoint, ...]:
    """The FocalPoints of an element: first that for light from the front. Empty without any power,
    and for a Basic Shape. The element needs no Pose.

    Args:
        element: a Lens, a Curved Mirror or a Basic Shape.
        design_wavelength: of the Scene [m].
        light: a vacuum wavelength [m] for which a Lens should have its n, instead of the Design
            Wavelength. Then there is no Expected focus, which takes long to calculate.
    """
    if isinstance(element, Lens):
        index = element.material.refractive_index_at(design_wavelength, light)  # [-]
        wavelength = design_wavelength if light is None else None  # [m]
        sides = (_lens_focal_point(element, index, wavelength, front) for front in (True, False))
    elif isinstance(element, CurvedMirror):
        sides = (_mirror_focal_point(element, design_wavelength),)
    else:
        return ()
    return tuple(point for point in sides if point is not None)


def system_focal_points(
    system: LensSystem, although_afocal: bool = False
) -> tuple[FocalPoint, ...]:
    """The FocalPoints of all Lenses on an Optical Axis together: first that for light from the
    front. Empty if they are afocal, or with ``although_afocal`` only if they have no power at all.
    There is no Expected focus."""
    if not system.has_power or (system.is_afocal and not although_afocal):
        return ()
    return tuple(
        FocalPoint(
            from_front=front,
            along=1.0 if front else -1.0,
            focal_length=system.focal_length,
            distance=distance,
            expected_distance=None,
            local_x=place,
            expected_local_x=None,
        )
        for front, distance, place in (
            (True, system.distance_behind, system.rear_vertex + system.distance_behind),
            (False, system.distance_before, system.front_vertex - system.distance_before),
        )
    )


# ============================================
# MARKS
# ============================================


class MarkKind(Enum):
    """What a FocalMark shows, which decides how it is drawn (``gui/overlays.py``)."""

    FOCAL_POINT = auto()
    VIRTUAL_FOCAL_POINT = auto()
    EXPECTED_FOCUS = auto()


@dataclass(frozen=True, kw_only=True)
class FocalMark:
    """A mark on the axis of an element, or on an Optical Axis."""

    path: NodePath  # of the element or the Optical Axis that shows it
    kind: MarkKind
    x: float  # [m] in the Scene
    y: float  # [m]
    angle: float  # [rad] of the element, or of the light after a reflection
    owner: str  # "Lens 1", "Lens 1–3", "all 7 Lenses"
    is_labelled: bool = False  # the owner is written beside it
    group: int | None = None  # [-] decides the colour, if it is only a part of what is on an axis
    members: tuple[int, ...] = ()  # [-] indices along the axis of the elements with that colour
    reflected_by: str = ""  # the flat mirrors that turn the light on its way: "Rectangle 1"
    # of a single wavelength in use (``chromatic_shift.py``). None: of the Design Wavelength
    wavelength: float | None = None  # [m] in vacuum
    colour: str = ""  # "#rrggbb" of its light

    @property
    def label(self) -> str:
        """What is written beside it, or ""."""
        if not self.is_labelled:
            return ""
        virtual = ", virtual" * (self.kind is MarkKind.VIRTUAL_FOCAL_POINT)
        return self.owner + virtual + ", reflected" * bool(self.reflected_by)

    @property
    def text(self) -> str:
        """What it means, for the user."""
        reflected = f", reflected by {self.reflected_by}" * bool(self.reflected_by)
        if self.wavelength is not None:
            light = f"for light of {short_text(self.wavelength / MICROMETRE)} µm"
            if self.kind is MarkKind.VIRTUAL_FOCAL_POINT:
                return (
                    f"Virtual focal point of {self.owner} {light}, which seems to come from here."
                )
            return f"Focal point of {self.owner} {light}{reflected}."
        return {
            MarkKind.FOCAL_POINT: f"Focal point of {self.owner}{reflected}: rays close to the axis "
            "meet here.",
            MarkKind.VIRTUAL_FOCAL_POINT: f"Virtual focal point of {self.owner}: light only seems "
            "to come from here. Nothing is focused, so the cross is pale and has no dot.",
            MarkKind.EXPECTED_FOCUS: f"Expected focus of {self.owner}{reflected}: a plane wave "
            "along the axis should be brightest here.",
        }[self.kind]


def marks_of(
    points: tuple[FocalPoint, ...],
    frame: Lens | CurvedMirror | OpticalAxis,
    sides: tuple[FlatSide, ...],
    **attributes,
) -> tuple[FocalMark, ...]:
    """The marks of FocalPoints that lie on the x axis of a frame, which has the Pose, or where
    flat mirrors send their light. The other attributes of the marks are given."""
    angle = frame.pose.angle  # [rad]
    marks = []
    for point in points:
        kind = MarkKind.VIRTUAL_FOCAL_POINT if point.is_virtual else MarkKind.FOCAL_POINT
        way = point.along * math.cos(angle), point.along * math.sin(angle)  # [-] of the light
        for shown, local_x, distance in (
            (kind, point.local_x, point.distance),
            (MarkKind.EXPECTED_FOCUS, point.expected_local_x, point.expected_distance),
        ):
            if local_x is not None and math.isfinite(local_x):
                x, y = frame.pose.to_scene(local_x, 0.0)
                shown_angle, mirrors = angle, ()  # [rad]
                if sides:
                    light = light_path((x, y), way, distance, sides)
                    if mirrors := light.sides:
                        x, y = light.point
                        shown_angle = math.atan2(light.direction[1], light.direction[0])
                marks.append(
                    FocalMark(
                        kind=shown,
                        x=x,
                        y=y,
                        angle=shown_angle,
                        reflected_by=names_of(mirrors),
                        **attributes,
                    )
                )
    return tuple(marks)


def _marks_of_an_axis(
    axis: OpticalAxis, path: NodePath, design_wavelength: float, sides: tuple[FlatSide, ...]
) -> tuple[FocalMark, ...]:
    """Those of all Lenses together, then those of its parts. See the module docstring."""
    system = lens_system(axis, design_wavelength)
    groups = lens_groups(axis, design_wavelength)
    marks = ()
    if system is not None:
        owner = groups[0].name if len(groups) == 1 else f"all {system.lens_count} Lenses"
        marks = marks_of(
            system_focal_points(system),
            axis,
            sides,
            path=path,
            owner=owner,
            is_labelled=True,
        )
        if len(groups) == 1:
            return marks
    parts = [  # (where it begins, its FocalPoints, whose Pose they count from, name, members)
        (
            group.first,
            system_focal_points(lens_system(axis, design_wavelength, group.first, group.end)),
            axis,
            group.name,
            tuple(range(group.first, group.end)),
        )
        for group in groups
    ]
    for index, element in enumerate(axis.placed_elements()):
        if isinstance(element, CurvedMirror) and element.enabled:
            points = tuple(
                replace(point, expected_local_x=None)
                for point in focal_points(element, design_wavelength)
            )
            parts.append((index, points, element, display_name(element), (index,)))
    parts = sorted((part for part in parts if part[1]), key=lambda part: part[0])
    for number, (_, points, frame, name, members) in enumerate(parts):
        marks += marks_of(
            points,
            frame,
            sides,
            path=path,
            owner=name,
            is_labelled=True,
            group=number,
            members=members,
        )
    return marks


def focal_marks(
    node: ListedNode, path: NodePath, design_wavelength: float, sides: tuple[FlatSide, ...] = ()
) -> tuple[FocalMark, ...]:
    """The marks of a node on its own, which needn't be in the Scene: of a Lens, a Curved Mirror, or
    all that is on an Optical Axis. Empty for everything else, and for what is Switched off.
    ``sides`` are the flat mirrors that can turn the light."""
    if isinstance(node, OpticalAxis):
        return _marks_of_an_axis(node, path, design_wavelength, sides)
    if isinstance(node, Lens | CurvedMirror) and node.enabled:
        points = focal_points(node, design_wavelength)
        return marks_of(points, node, sides, path=path, owner=display_name(node))
    return ()


def attached_focal_marks(
    axis: OpticalAxis, path: NodePath, design_wavelength: float, sides: tuple[FlatSide, ...] = ()
) -> tuple[FocalMark, ...]:
    """The marks of one element on an Optical Axis: its own, or those of the cemented group that it
    is a part of. ``path`` is that of the element, and ``sides`` are the flat mirrors."""
    group = cemented_group(axis, path.attached_index, design_wavelength)
    if group is None:
        element = axis.placed_elements()[path.attached_index]
        return focal_marks(element, path, design_wavelength, sides)
    system = lens_system(axis, design_wavelength, group.first, group.end)
    points = system_focal_points(system)
    return marks_of(points, axis, sides, path=path, owner=group.name, is_labelled=True)


def scene_focal_marks(scene: Scene) -> tuple[FocalMark, ...]:
    """The marks that always show: of the elements of a Scene that are on, and on no Optical
    Axis."""
    sides = scene_flat_sides(scene)
    return tuple(
        mark
        for index, node in enumerate(scene.optical_elements)
        if not isinstance(node, OpticalAxis)
        for mark in focal_marks(
            node, NodePath(NodeGroup.OPTICAL_ELEMENTS, index), scene.design_wavelength, sides
        )
    )


def selected_focal_marks(scene: Scene, selection: NodePath | None) -> tuple[FocalMark, ...]:
    """The marks that only show while their node is selected: of an Optical Axis, or of an element
    on one. Empty for any other selection."""
    if selection is None or selection.group is not NodeGroup.OPTICAL_ELEMENTS:
        return ()
    node = scene.optical_elements[selection.index]
    if not isinstance(node, OpticalAxis):
        return ()
    sides = scene_flat_sides(scene)
    if selection.is_attached:
        return attached_focal_marks(node, selection, scene.design_wavelength, sides)
    return focal_marks(node, selection, scene.design_wavelength, sides)
