"""Where neighbours on an Optical Axis touch, and which Lenses are cemented into one (SPEC §6,
*Docking* and *Focal points*). Without Qt.

**The rules are not here.** ``are_touching`` and ``are_cemented`` (``model/elements.py``) decide
whether two elements touch or are cemented, as for the grid, and ``overlap_places``
(``raster/overlaps.py``) whether they overlap, as for the warning icons. This module only asks them.

**A Contact** is a place on an axis where a sign is drawn (``gui/overlays.py``):

- ``CEMENTED``: both have the same surface there, so there is nothing between them,
- ``MISMATCHED``: they touch at their vertices, but their surfaces differ,
- ``OVERLAPPING``: some of the grid belongs to both, maybe only at the rims, where a strongly curved
  surface can reach over a Gap. Only looked for at the element that is dragged: in the Scene as it
  is, the warning icon already says it.

A Gap that is small but not none is no contact, so there is no sign. That is how the two can be told
apart. What is Switched off touches nothing.

**A cemented group** counts as one Lens: its members have common focal points, and those that each
one would have alone in air are of no use. Only Lenses form a group, because ``ray_matrices.py``
knows nothing else.
"""

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import Enum, auto

from wave_dojo.app.edits import AxisPlace, NodeGroup, NodePath, display_name
from wave_dojo.model import Lens, OpticalAxis, Scene
from wave_dojo.model.elements import AttachableElement, are_cemented, are_touching, surface_sag
from wave_dojo.raster import overlap_places
from wave_dojo.raster.geometry import local_bounds

SIGN_DISTANCE = 28.0  # [px] of a sign from the axis, where focal marks and handles are
SIGN_SHARE = 0.45  # [-] of the way from the axis to the rim, if that is less
SIGN_ROOM = 18.0  # [px] signs closer than this would run into each other
SMALLEST_HEIGHT = 12.0  # [px] elements that reach less far from the axis are too small for a sign


class ContactKind(Enum):
    """How two neighbours meet. See the module docstring."""

    CEMENTED = auto()
    MISMATCHED = auto()
    OVERLAPPING = auto()


@dataclass(frozen=True, kw_only=True)
class Contact:
    """Two neighbours on an Optical Axis that meet."""

    kind: ContactKind
    path: NodePath  # of the one in front
    front: AttachableElement  # with its Pose, like the other one
    rear: AttachableElement
    is_new: bool = False  # it is about the dragged element: a release would make it so

    @property
    def angle(self) -> float:
        """Of the axis [rad]."""
        return self.front.pose.angle

    @property
    def half_height(self) -> float:
        """How far from the axis both of them reach [m]."""
        return min(_half_height(self.front), _half_height(self.rear))

    def sign_point(self, pixel_size: float, above: bool = False) -> tuple[float, float]:
        """Where the sign goes [m]: below the axis or above it, in the middle between both surfaces.
        The zoom is in m per logical pixel."""
        height = min(SIGN_DISTANCE * pixel_size, SIGN_SHARE * self.half_height)  # [m]
        rear_x, _ = self.front.pose.to_local(self.rear.pose.x, self.rear.pose.y)  # [m]
        first = self.front.axial_extent()[1] + _sag(self.front, 1, height)  # [m]
        second = rear_x + self.rear.axial_extent()[0] + _sag(self.rear, 0, height)  # [m]
        return self.front.pose.to_scene((first + second) / 2, height if above else -height)

    def text(self, dragged: AttachableElement | None = None) -> str:
        """For the user: a sentence, or what the dragged one of the two does to the other."""
        front, rear = display_name(self.front), display_name(self.rear)
        if dragged is None:
            return {
                ContactKind.CEMENTED: f"{front} and {rear} are cemented: they share this surface.",
                ContactKind.MISMATCHED: f"{front} and {rear} touch, but their surfaces don't "
                "match. Cement, beside the radius in the Properties panel, copies one.",
                ContactKind.OVERLAPPING: f"{front} and {rear} overlap.",
            }[self.kind]
        other = rear if dragged is self.front else front
        return {
            ContactKind.CEMENTED: f"cemented to {other}",
            ContactKind.MISMATCHED: f"touches {other}, but the surfaces don't match",
            ContactKind.OVERLAPPING: f"collides with {other}",
        }[self.kind]


def _half_height(element: AttachableElement) -> float:
    """How far an element reaches from its axis [m]."""
    ends = element.end_surfaces()
    if ends is not None:
        return ends[0].half_aperture
    _, _, y_min, y_max = local_bounds(element)  # [m]
    return max(min(-y_min, y_max), 0.0)


def _sag(element: AttachableElement, end: int, height: float) -> float:
    """How far behind its vertex the front (0) or rear surface (1) is at a height [m]. 0 for a shape
    that has none."""
    ends = element.end_surfaces()
    return 0.0 if ends is None else surface_sag(ends[end].radius, height, ends[end].conic)


def _are_neighbours(axis: OpticalAxis, index: int) -> bool:
    """Whether the elements before and at an index are both there and on."""
    return (
        axis.enabled
        and 0 < index < len(axis.entries)
        and axis.entries[index - 1].element.enabled
        and axis.entries[index].element.enabled
    )


def _overlap(axis: OpticalAxis, index: int, scene: Scene) -> bool:
    """Whether the elements before and at an index have a sample of the Scene's grid in common."""
    entries = tuple(
        replace(entry, element=replace(entry.element, enabled=number in (index - 1, index)))
        for number, entry in enumerate(axis.entries)
    )
    alone = replace(scene, optical_elements=(replace(axis, entries=entries),))
    try:
        return bool(overlap_places(alone))
    except (ArithmeticError, MemoryError):  # numbers near the largest there are
        return False


def axis_contacts(
    axis: OpticalAxis,
    axis_path: NodePath,
    design_wavelength: float,
    dragged: Iterable[int] = (),
    scene: Scene | None = None,
) -> tuple[Contact, ...]:
    """Where the neighbours on an Optical Axis touch, from its origin on.

    Args:
        axis: as it is, or as a drag would leave it.
        axis_path: where it is in the Project.
        design_wavelength: [m].
        dragged: the Gaps that a drag decides about, by the index of the element behind each. There
            it is also looked for overlaps.
        scene: for its grid. Only needed with ``dragged``.
    """
    dragged = frozenset(dragged)
    placed = None
    contacts = []
    for index in range(1, len(axis.entries)):
        if not _are_neighbours(axis, index):
            continue
        front, rear = axis.entries[index - 1].element, axis.entries[index].element
        gap = axis.entries[index].gap  # [m]
        if are_cemented(front, rear, gap, design_wavelength):
            kind = ContactKind.CEMENTED
        elif index in dragged and _overlap(axis, index, scene):
            kind = ContactKind.OVERLAPPING
        elif are_touching(gap, design_wavelength):
            kind = ContactKind.MISMATCHED
        else:
            continue
        placed = placed or axis.placed_elements()
        contacts.append(
            Contact(
                kind=kind,
                path=replace(axis_path, attached_index=index - 1),
                front=placed[index - 1],
                rear=placed[index],
                is_new=index in dragged,
            )
        )
    return tuple(contacts)


def scene_contacts(scene: Scene) -> tuple[Contact, ...]:
    """Those on all Optical Axes of a Scene as it is."""
    return tuple(
        contact
        for index, node in enumerate(scene.optical_elements)
        if isinstance(node, OpticalAxis)
        for contact in axis_contacts(
            node, NodePath(NodeGroup.OPTICAL_ELEMENTS, index), scene.design_wavelength
        )
    )


def placed_signs(
    contacts: Iterable[Contact], pixel_size: float
) -> tuple[tuple[Contact, float, float], ...]:
    """The contacts with a sign at a zoom [m per logical pixel], and where it goes, x and y [m].

    In a thin Lens between two others, the second sign goes above the axis, or both would look like
    one. Elements that are too small have none, but for what a drag is about."""
    signs = []
    below = None  # [m] the last sign below the axis
    for contact in contacts:
        if not contact.is_new and contact.half_height < SMALLEST_HEIGHT * pixel_size:
            continue
        point = contact.sign_point(pixel_size)  # [m]
        if below is not None and math.dist(point, below) < SIGN_ROOM * pixel_size:
            point = contact.sign_point(pixel_size, above=True)
        else:
            below = point
        signs.append((contact, *point))
    return tuple(signs)


def contact_texts(contacts: Iterable[Contact], place: AxisPlace) -> tuple[str, ...]:
    """What a release would do at both ends of a dragged element, for the status bar."""
    return tuple(
        contact.text(contact.front if contact.path.attached_index == place.index else contact.rear)
        for contact in contacts
        if contact.is_new
    )


# ============================================
# CEMENTED GROUPS
# ============================================


@dataclass(frozen=True, kw_only=True)
class LensGroup:
    """Lenses on an Optical Axis that are cemented to one, or a single one."""

    first: int  # [-] index along the axis
    end: int  # [-] of the first element behind them
    name: str  # "Lens 1–3"

    @property
    def is_cemented(self) -> bool:
        return self.end - self.first > 1


def common_name(names: Iterable[str]) -> str:
    """A short name for several neighbours: "Lens 1–3", or "Crown + Flint"."""
    names = tuple(names)
    if len(names) == 1:
        return names[0]
    numbered = [re.fullmatch(r"(.*?)(\d+)", name) for name in names]
    if all(numbered) and len({match[1] for match in numbered}) == 1:
        numbers = [int(match[2]) for match in numbered]
        if numbers == list(range(numbers[0], numbers[0] + len(numbers))):
            return f"{names[0]}\N{EN DASH}{numbers[-1]}"
    return " + ".join(names) if len(names) == 2 else f"{names[0]} to {names[-1]}"


def lens_groups(axis: OpticalAxis, design_wavelength: float) -> tuple[LensGroup, ...]:
    """All Lenses on an Optical Axis that are on, those that are cemented together as one. The
    Design Wavelength is in m."""
    if not axis.enabled:
        return ()
    cemented = set(axis.cemented_indices(design_wavelength))
    elements = [entry.element for entry in axis.entries]
    runs: list[list[int]] = []
    for index, element in enumerate(elements):
        if not isinstance(element, Lens) or not element.enabled:
            continue
        if index - 1 in cemented and runs and runs[-1][-1] == index - 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    return tuple(
        LensGroup(
            first=run[0],
            end=run[-1] + 1,
            name=common_name(display_name(elements[index]) for index in run),
        )
        for run in runs
    )


def cemented_group(axis: OpticalAxis, index: int, design_wavelength: float) -> LensGroup | None:
    """The cemented Lenses that an attached element is one of, or None if it stands alone."""
    for group in lens_groups(axis, design_wavelength):
        if group.first <= index < group.end and group.is_cemented:
            return group
    return None
