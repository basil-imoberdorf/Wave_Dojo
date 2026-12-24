"""The Scene: extent, grid, Design Wavelength, Edges, and everything placed in it (SPEC §5)."""

import math
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Self

from wave_dojo.model.common import (
    Pose,
    ProjectError,
    boolean,
    check_fields,
    enum_member,
    instance_of,
    optional,
    positive,
    text,
    tuple_of,
)
from wave_dojo.model.elements import (
    OPTICAL_ELEMENT_TYPES,
    AttachableElement,
    OpticalAxis,
    OpticalElement,
)
from wave_dojo.model.material_library import MATERIAL_LIBRARY
from wave_dojo.model.materials import CustomIndexMaterial, LibraryMaterial
from wave_dojo.model.sources import DEFAULT_SPECTRUM, Source, SpectrumEntry, spectrum


class EdgeKind(StrEnum):
    REFLECTIVE = "reflective"
    ABSORBING = "absorbing"


_optional_edge_kind = optional(enum_member(EdgeKind))


@dataclass(frozen=True, kw_only=True)
class Edges:
    """Boundary conditions of the four Edges (SPEC §3.4).

    On a periodic axis both Edges connect to each other and have no setting of their own (None).
    On a non-periodic axis each Edge is reflective or absorbing.
    """

    periodic_x: bool = False
    periodic_y: bool = False
    left: EdgeKind | None = None
    right: EdgeKind | None = None
    bottom: EdgeKind | None = None
    top: EdgeKind | None = None

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "periodic_x": boolean,
                "periodic_y": boolean,
                "left": _optional_edge_kind,
                "right": _optional_edge_kind,
                "bottom": _optional_edge_kind,
                "top": _optional_edge_kind,
            },
        )
        for axis_name, periodic, edge_names in (
            ("x", self.periodic_x, ("left", "right")),
            ("y", self.periodic_y, ("bottom", "top")),
        ):
            for edge_name in edge_names:
                kind = getattr(self, edge_name)
                if periodic and kind is not None:
                    raise ProjectError(
                        f"Edges.{edge_name} must be None because the {axis_name} axis is "
                        "periodic: both of its Edges connect to each other"
                    )
                if not periodic and kind is None:
                    raise ProjectError(
                        f"Edges.{edge_name} needs a kind (reflective or absorbing) because the "
                        f"{axis_name} axis is not periodic"
                    )

    @classmethod
    def uniform(cls, kind: EdgeKind) -> Self:
        """No periodic axis, and all four Edges of the same kind."""
        return cls(left=kind, right=kind, bottom=kind, top=kind)


@dataclass(frozen=True, kw_only=True)
class Probe:
    """A line segment along local y, centred on the Probe's position, that measures the wave."""

    name: str = ""  # label in the Project tree, may be empty
    enabled: bool = True  # False: Switched off (SPEC §5)
    pose: Pose
    length: float  # [m]

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "name": text,
                "enabled": boolean,
                "pose": instance_of(Pose, "a Pose"),
                "length": positive,
            },
        )

    def endpoints(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Scene coordinates [m] of the start (local y = -length/2) and end of the segment."""
        return (self.pose.to_scene(0.0, -self.length / 2), self.pose.to_scene(0.0, self.length / 2))


def source_wavelengths(
    sources: Iterable[Source], design_wavelength: float, entries: Iterable[SpectrumEntry]
) -> tuple[float, ...]:
    """The vacuum wavelengths [m] of all Sources, in tree order. Those Switched off count too, and
    where a Source has the Spectrum, all entries of it, also those that are off."""
    spectral = tuple(entry.wavelength for entry in entries)  # [m]
    return tuple(
        wavelength
        for source in sources
        for wavelength in (
            spectral if source.has_spectrum else (source.emitted_wavelength(design_wavelength),)
        )
    )


@dataclass(frozen=True, kw_only=True)
class Scene:
    """The simulation domain and everything placed in it.

    The visible Scene spans [0, width] × [0, height] with the origin at the bottom-left corner.
    Optical Elements are in tree order: where two overlap, the later one wins.

    Nodes that are Switched off stay in every list. ``enabled_sources`` and the ``enabled`` of
    ``placed_optical_elements`` say what the waves meet.
    """

    width: float  # [m]
    height: float  # [m]
    cell_size: float  # [m] dx, the same for both axes
    design_wavelength: float  # [m] in vacuum
    spectrum: tuple[SpectrumEntry, ...] = DEFAULT_SPECTRUM  # for the Sources that emit it
    edges: Edges = field(default_factory=lambda: Edges.uniform(EdgeKind.ABSORBING))
    optical_elements: tuple[OpticalElement, ...] = ()
    sources: tuple[Source, ...] = ()
    probes: tuple[Probe, ...] = ()

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "width": positive,
                "height": positive,
                "cell_size": positive,
                "design_wavelength": positive,
                "spectrum": spectrum,
                "edges": instance_of(Edges, "an Edges"),
                "optical_elements": tuple_of(
                    OPTICAL_ELEMENT_TYPES,
                    "a Lens, CurvedMirror, BasicShape or OpticalAxis",
                ),
                "sources": tuple_of(Source, "a Source"),
                "probes": tuple_of(Probe, "a Probe"),
            },
        )
        if min(self.width, self.height) < self.cell_size:
            raise ProjectError(
                f"Scene must be at least one cell wide and high: width {self.width!r} m and "
                f"height {self.height!r} m, cell_size {self.cell_size!r} m"
            )
        for index, element in enumerate(self.optical_elements):
            if element.pose is None:
                raise ProjectError(
                    f"Scene.optical_elements[{index}] ({type(element).__name__}) needs a Pose. "
                    "Only elements on an Optical Axis are positioned without one."
                )
        self._check_design_wavelength_against_materials()
        self._check_indices_at_every_wavelength()

    @property
    def enabled_sources(self) -> tuple[Source, ...]:
        """The Sources that emit: those that aren't Switched off, in tree order."""
        return tuple(source for source in self.sources if source.enabled)

    @property
    def single_wavelength_sources(self) -> tuple[Source, ...]:
        """The Sources that emit, as if each had a single wavelength: in the place of one with the
        Spectrum, a copy for every entry that is on, with this wavelength as its own. This is what
        gets computed."""
        return tuple(
            single
            for source in self.enabled_sources
            for single in (
                [replace(source, wavelength=one.wavelength) for one in self.spectrum if one.enabled]
                if source.has_spectrum
                else [source]
            )
        )

    @property
    def uses_spectrum(self) -> bool:
        """Whether a Source has the Spectrum, also one that is Switched off."""
        return any(source.has_spectrum for source in self.sources)

    @property
    def source_wavelengths(self) -> tuple[float, ...]:
        """The vacuum wavelengths [m] of all Sources (the function ``source_wavelengths``)."""
        return source_wavelengths(self.sources, self.design_wavelength, self.spectrum)

    @property
    def shortest_wavelength(self) -> float:
        """The shortest vacuum wavelength [m] in use, which the grid has to resolve. The Design
        Wavelength always counts as in use, also when no Source emits it, and so does a Source
        or an entry of the Spectrum that is off: switching it must not change the grid (SPEC §3.3).
        """
        return min((self.design_wavelength, *self.source_wavelengths))

    def _check_design_wavelength_against_materials(self) -> None:
        """Every Material Library entry in use must be valid at the Design Wavelength, so that
        n can be evaluated for every transparent element (SPEC §3.2). An element that is Switched
        off counts too, so that switching it on is always possible."""
        for index, element in enumerate(self.placed_optical_elements()):
            if isinstance(element.material, LibraryMaterial):
                MATERIAL_LIBRARY[element.material.name].check_wavelength(
                    f"Scene.design_wavelength (needed by placed Optical Element {index}, "
                    f"a {type(element).__name__})",
                    self.design_wavelength,
                )

    def _check_indices_at_every_wavelength(self) -> None:
        """A Custom n with an Abbe number must be at least 1 at every wavelength in use, as n at the
        Design Wavelength must (SPEC §3.2). What is Switched off counts too, as above. The glasses
        of the Material Library are above 1 in their whole range."""
        wavelengths = sorted({self.design_wavelength, *self.source_wavelengths})  # [m]
        for index, element in enumerate(self.placed_optical_elements()):
            material = element.material
            if not isinstance(material, CustomIndexMaterial) or material.abbe_number is None:
                continue
            for wavelength in wavelengths:
                there = material.refractive_index_at(self.design_wavelength, wavelength)  # [-]
                if not 1.0 <= there < math.inf:  # also refuses NaN
                    raise ProjectError(
                        "The Abbe number of the Material is too small (placed Optical Element "
                        f"{index}, a {type(element).__name__}): n would be {there:.4g} at "
                        f"{wavelength!r} m, and must be at least 1 at every wavelength in use"
                    )

    def placed_optical_elements(self) -> tuple[AttachableElement, ...]:
        """Every Optical Element in tree order, with each Optical Axis replaced by its attached
        elements, all with a Pose. Those Switched off are in it, with ``enabled`` False, because
        an Overlap refers to an element by its place in this list."""
        placed = []
        for element in self.optical_elements:
            if isinstance(element, OpticalAxis):
                placed.extend(element.placed_elements())
            else:
                placed.append(element)
        return tuple(placed)

    def cemented_pairs(self) -> tuple[tuple[int, int], ...]:
        """(front, rear) of every two elements that are on and cemented (``are_cemented``), by their
        places in ``placed_optical_elements``."""
        pairs, first = [], 0
        for element in self.optical_elements:
            if not isinstance(element, OpticalAxis):
                first += 1
                continue
            for index in element.cemented_indices(self.design_wavelength):
                pairs.append((first + index, first + index + 1))
            first += len(element.entries)
        return tuple(pairs)
