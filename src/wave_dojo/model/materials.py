"""Materials of Optical Elements: transparent, reflective or absorbing (SPEC §3.2, §5).

A transparent Material is either a reference to a Material Library entry or a custom fixed
refractive index. Custom n and the absorbing damping coefficient are stored inline.
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar

from wave_dojo.model.common import ProjectError, at_least, check_fields, positive
from wave_dojo.model.material_library import MATERIAL_LIBRARY, MATERIAL_LIBRARY_NAMES


class MaterialKind(StrEnum):
    TRANSPARENT = "transparent"
    REFLECTIVE = "reflective"
    ABSORBING = "absorbing"


@dataclass(frozen=True, kw_only=True)
class LibraryMaterial:
    """A transparent Material from the Material Library, referred to by name."""

    kind: ClassVar[MaterialKind] = MaterialKind.TRANSPARENT
    name: str

    def __post_init__(self) -> None:
        if self.name not in MATERIAL_LIBRARY_NAMES:
            known = ", ".join(MATERIAL_LIBRARY_NAMES)
            raise ProjectError(
                f"Unknown Material {self.name!r}. The Material Library has: {known}. "
                "For any other index use a custom index Material."
            )

    def refractive_index_at(self, design_wavelength: float) -> float:
        """Refractive index [-] at the Design Wavelength [m], from the Material Library entry.

        Raises ProjectError when the wavelength is outside the entry's valid range."""
        return MATERIAL_LIBRARY[self.name].refractive_index(design_wavelength)


@dataclass(frozen=True, kw_only=True)
class CustomIndexMaterial:
    """A transparent Material with a fixed refractive index (the "Custom n" entry).

    n must be at least 1: a smaller n makes waves faster than in vacuum, and the automatic time
    step (SPEC §3.3) is only stable up to the vacuum speed of light.
    """

    kind: ClassVar[MaterialKind] = MaterialKind.TRANSPARENT
    refractive_index: float  # [-]

    def __post_init__(self) -> None:
        check_fields(self, {"refractive_index": at_least(1.0)})

    def refractive_index_at(self, design_wavelength: float) -> float:
        """The fixed refractive index [-], the same at every Design Wavelength [m]."""
        return self.refractive_index


@dataclass(frozen=True, kw_only=True)
class ReflectiveMaterial:
    """A reflective Material: the wave is held at zero inside it."""

    kind: ClassVar[MaterialKind] = MaterialKind.REFLECTIVE


@dataclass(frozen=True, kw_only=True)
class AbsorbingMaterial:
    """An absorbing Material that damps the wave with coefficient σ."""

    kind: ClassVar[MaterialKind] = MaterialKind.ABSORBING
    damping: float  # [1/s]

    def __post_init__(self) -> None:
        check_fields(self, {"damping": positive})


type Material = LibraryMaterial | CustomIndexMaterial | ReflectiveMaterial | AbsorbingMaterial
MATERIAL_TYPES = (LibraryMaterial, CustomIndexMaterial, ReflectiveMaterial, AbsorbingMaterial)
