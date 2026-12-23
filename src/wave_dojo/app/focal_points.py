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

**Marks.** An element of its own always shows them. An Optical Axis, or an element on one, does only
while it is selected (decided with the user, WP3.12): a telescope of seven Lenses would have up to
28.

Distances count from the vertex where the light leaves. Both sides of a Lens are given, but only the
front of a Curved Mirror, which is its reflecting surface (SPEC §5). All at the Design Wavelength.
"""

import math
from dataclasses import dataclass
from enum import Enum, auto

from wave_dojo.app.edits import ListedNode, NodeGroup, NodePath
from wave_dojo.app.expected_focus import expected_focus_of_lens, expected_focus_of_mirror
from wave_dojo.app.ray_matrices import WEAKEST_POWER, LensSystem, lens_system
from wave_dojo.model import BasicShape, CurvedMirror, Lens, OpticalAxis, Scene


@dataclass(frozen=True, kw_only=True)
class FocalPoint:
    """Where light along the axis is focused that arrives from one side."""

    from_front: bool  # the light arrives along local +x
    focal_length: float  # [m] negative if the light diverges
    distance: float  # [m] of the focal point, negative if it is virtual
    expected_distance: float | None  # [m] of the Expected focus, None if there is none
    local_x: float  # [m] of the focal point, on the axis of the element or on the Optical Axis
    expected_local_x: float | None  # [m]

    @property
    def is_virtual(self) -> bool:
        return self.distance <= 0


def _lens_focal_point(lens: Lens, index: float, wavelength: float, front: bool):
    """The FocalPoint for light from the front or from the rear, None without any power."""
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
    if distance > 0:
        half_aperture = lens.clear_aperture / 2  # [m]
        expected = expected_focus_of_lens(
            first, second, thickness, half_aperture, index, wavelength, *conics
        )
    along = 1.0 if front else -1.0  # [-] the way of the light, on the local x axis
    return FocalPoint(
        from_front=front,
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
        focal_length=distance,
        distance=distance,
        expected_distance=expected,
        local_x=vertex - distance,
        expected_local_x=None if expected is None else vertex - expected,
    )


def focal_points(
    element: Lens | CurvedMirror | BasicShape, design_wavelength: float
) -> tuple[FocalPoint, ...]:
    """The FocalPoints of an element: first that for light from the front. Empty without any power,
    and for a Basic Shape. The Design Wavelength is in m. The element needs no Pose."""
    if isinstance(element, Lens):
        index = element.material.refractive_index_at(design_wavelength)  # [-]
        sides = (
            _lens_focal_point(element, index, design_wavelength, front) for front in (True, False)
        )
    elif isinstance(element, CurvedMirror):
        sides = (_mirror_focal_point(element, design_wavelength),)
    else:
        return ()
    return tuple(point for point in sides if point is not None)


def system_focal_points(system: LensSystem) -> tuple[FocalPoint, ...]:
    """The FocalPoints of all Lenses on an Optical Axis together: first that for light from the
    front. Empty if they are afocal. There is no Expected focus."""
    if system.is_afocal:
        return ()
    return tuple(
        FocalPoint(
            from_front=front,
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

    path: NodePath  # of the element or the Optical Axis
    kind: MarkKind
    x: float  # [m] in the Scene
    y: float  # [m]
    angle: float  # [rad] of the element


def focal_marks(
    node: ListedNode, path: NodePath, design_wavelength: float
) -> tuple[FocalMark, ...]:
    """The marks of a node, which needn't be in the Scene: of a Lens, a Curved Mirror, or all the
    Lenses on an Optical Axis together. Empty for everything else, and for what is Switched off."""
    if isinstance(node, OpticalAxis):
        system = lens_system(node, design_wavelength)
        points = () if system is None else system_focal_points(system)
    elif isinstance(node, Lens | CurvedMirror) and node.enabled:
        points = focal_points(node, design_wavelength)
    else:
        return ()
    marks = []
    for point in points:
        kind = MarkKind.VIRTUAL_FOCAL_POINT if point.is_virtual else MarkKind.FOCAL_POINT
        for shown, local_x in (
            (kind, point.local_x),
            (MarkKind.EXPECTED_FOCUS, point.expected_local_x),
        ):
            if local_x is not None and math.isfinite(local_x):
                x, y = node.pose.to_scene(local_x, 0.0)
                marks.append(FocalMark(path=path, kind=shown, x=x, y=y, angle=node.pose.angle))
    return tuple(marks)


def scene_focal_marks(scene: Scene) -> tuple[FocalMark, ...]:
    """The marks that always show: of the elements of a Scene that are on, and on no Optical
    Axis."""
    return tuple(
        mark
        for index, node in enumerate(scene.optical_elements)
        if not isinstance(node, OpticalAxis)
        for mark in focal_marks(
            node, NodePath(NodeGroup.OPTICAL_ELEMENTS, index), scene.design_wavelength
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
    if selection.is_attached:
        node = node.placed_elements()[selection.attached_index]
    return focal_marks(node, selection, scene.design_wavelength)
