"""Where light of each wavelength in use is focused, and how far these places are apart (SPEC §6,
*Focal points*; WP4.7). Without Qt.

Glass has another n for every wavelength, so a Lens has another Focal point for each. The usual
marks (``focal_points.py``) are those of the Design Wavelength. A Lens, a cemented group or an
Optical Axis that is selected also shows a small crosshair for each wavelength in use, in the colour
of its light (``wavelength_marks``). The *Chromatic shift* is the distance between those of the
longest and the shortest wavelength (``LightFoci.shift``).

**The true n** counts, not the one corrected for the grid: the crosshairs show where the light would
go in reality, as those of the Design Wavelength do.

**What shows none:** a Curved Mirror, because every wavelength is reflected alike, and everything
without a Focal point at the Design Wavelength, such as Lenses that are afocal together. If every
wavelength in use is focused where the Design Wavelength is, because n doesn't depend on it, the
crosshairs would only hide each other, so there are none either.

**They only show something.** Nothing snaps to them, and there is no Expected focus for them. That
is why no function here is used by ``snapping.py``.
"""

from dataclasses import dataclass

from wave_dojo.app.contacts import cemented_group, lens_groups
from wave_dojo.app.edits import ListedNode, NodeGroup, NodePath, display_name
from wave_dojo.app.flat_mirrors import FlatSide, scene_flat_sides
from wave_dojo.app.focal_points import (
    FocalMark,
    FocalPoint,
    focal_points,
    marks_of,
    system_focal_points,
)
from wave_dojo.app.light_colours import light_colour
from wave_dojo.app.ray_matrices import lens_system
from wave_dojo.app.wavelength_runs import sources_by_wavelength
from wave_dojo.model import Lens, OpticalAxis, Scene


@dataclass(frozen=True, kw_only=True)
class LightFoci:
    """The Focal points of a Lens, or of several together, for every wavelength in use."""

    frame: Lens | OpticalAxis  # on whose x axis they lie
    owner: str  # "Lens 1", "Lens 1–3", "all 7 Lenses"
    of_the_design_wavelength: tuple[FocalPoint, ...]
    # by vacuum wavelength [m], the longest first. Empty where the light isn't focused at all
    by_wavelength: dict[float, tuple[FocalPoint, ...]]

    @property
    def outermost(self) -> tuple[float, float]:
        """The longest and the shortest wavelength in use [m]."""
        wavelengths = tuple(self.by_wavelength)
        return wavelengths[0], wavelengths[-1]

    def shift(self, from_front: bool) -> float | None:
        """The Chromatic shift [m] for light from one side: the distance along the axis between the
        Focal points of the longest and the shortest wavelength in use. None: one of them isn't
        focused at all."""
        distances = [
            point.distance
            for wavelength in self.outermost
            for point in self.by_wavelength[wavelength]
            if point.from_front is from_front
        ]  # [m]
        return abs(distances[0] - distances[1]) if len(distances) == 2 else None

    @property
    def are_all_the_same(self) -> bool:
        """Whether every wavelength is focused where the Design Wavelength is."""
        there = [point.distance for point in self.of_the_design_wavelength]  # [m]
        return all(
            [point.distance for point in points] == there for points in self.by_wavelength.values()
        )


def light_foci(node: ListedNode, scene: Scene, member: int | None = None) -> LightFoci | None:
    """Where the light of a Scene is focused by a node, which needn't be in the Scene.

    Args:
        node: anything. Only a Lens and an Optical Axis can have an answer.
        scene: says which wavelengths are in use, and in which order.
        member: of an Optical Axis, only the element with this index along it. If it is cemented to
            others, the whole group. None: all Lenses on the axis together.

    Returns:
        None if there is no Focal point at the Design Wavelength either.
    """
    design_wavelength = scene.design_wavelength  # [m]
    wavelengths = tuple(sources_by_wavelength(scene))  # [m]
    if isinstance(node, OpticalAxis):
        first, end = 0, None
        if member is not None:
            group = cemented_group(node, member, design_wavelength)
            if group is None:
                return light_foci(node.placed_elements()[member], scene)
            first, end, owner = group.first, group.end, group.name
        system = lens_system(node, design_wavelength, first, end)
        if system is None:
            return None
        if member is None:
            groups = lens_groups(node, design_wavelength)
            owner = groups[0].name if len(groups) == 1 else f"all {system.lens_count} Lenses"
        own = system_focal_points(system)
        if not own:
            return None
        # "afocal" is said for the Design Wavelength only, so it is no reason to leave out others
        by_wavelength = {
            light: system_focal_points(
                lens_system(node, design_wavelength, first, end, light), although_afocal=True
            )
            for light in wavelengths
        }
    elif isinstance(node, Lens):
        owner = display_name(node)
        own = focal_points(node, design_wavelength, design_wavelength)
        if not own:
            return None
        by_wavelength = {
            light: focal_points(node, design_wavelength, light) for light in wavelengths
        }
    else:
        return None
    return LightFoci(
        frame=node, owner=owner, of_the_design_wavelength=own, by_wavelength=by_wavelength
    )


def wavelength_marks(
    node: ListedNode,
    path: NodePath,
    scene: Scene,
    sides: tuple[FlatSide, ...] = (),
    member: int | None = None,
) -> tuple[FocalMark, ...]:
    """The small crosshairs of a node, which needn't be in the Scene: one for each wavelength in use
    and each side that light can come from.

    Args:
        node, scene, member: those of ``light_foci``.
        path: whose marks they are.
        sides: the flat mirrors that can turn the light.
    """
    if tuple(sources_by_wavelength(scene)) == (scene.design_wavelength,):
        return ()
    shown = node
    if member is not None and isinstance(node, OpticalAxis):
        shown = node.placed_elements()[member]
    if not shown.enabled:
        return ()
    foci = light_foci(node, scene, member)
    if foci is None or foci.are_all_the_same:
        return ()
    return tuple(
        mark
        for wavelength, points in foci.by_wavelength.items()
        for mark in marks_of(
            points,
            foci.frame,
            sides,
            path=path,
            owner=foci.owner,
            wavelength=wavelength,
            colour=light_colour(scene, wavelength),
        )
    )


def selected_wavelength_marks(scene: Scene, selection: NodePath | None) -> tuple[FocalMark, ...]:
    """The small crosshairs of the selected node."""
    if selection is None or selection.group is not NodeGroup.OPTICAL_ELEMENTS:
        return ()
    node = scene.optical_elements[selection.index]
    if not isinstance(node, Lens | OpticalAxis):
        return ()
    return wavelength_marks(
        node, selection, scene, scene_flat_sides(scene), selection.attached_index
    )
