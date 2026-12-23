"""Materials of Optical Elements: transparent, reflective or absorbing (SPEC §3.2, §5).

A transparent Material is either a reference to a Material Library entry or a custom refractive
index, with or without dispersion. Custom n, its Abbe number and the absorbing damping coefficient
are stored inline.

**n at any wavelength.** ``refractive_index_at(design_wavelength)`` is n at the Design Wavelength,
and ``refractive_index_at(design_wavelength, wavelength)`` that at another one (WP4.3). This is the
true n. The solver gets a slightly smaller one, corrected for its grid
(``solver.scheme.index_on_grid``).
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar

from wave_dojo.model.common import ProjectError, at_least, check_fields, optional, positive
from wave_dojo.model.material_library import (
    HYDROGEN_C_LINE_WAVELENGTH,
    HYDROGEN_F_LINE_WAVELENGTH,
    MATERIAL_LIBRARY,
    MATERIAL_LIBRARY_NAMES,
)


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

    def refractive_index_at(
        self, design_wavelength: float, wavelength: float | None = None
    ) -> float:
        """Refractive index [-] at a vacuum wavelength [m], default the Design Wavelength [m], from
        the Material Library entry.

        Raises ProjectError when the Design Wavelength is outside the entry's valid range. Another
        wavelength outside it gets n at the nearest end of the range (``has_data_at`` tells)."""
        entry = MATERIAL_LIBRARY[self.name]
        if wavelength is None:
            return entry.refractive_index(design_wavelength)
        entry.check_wavelength("design_wavelength", design_wavelength)
        return entry.nearest_refractive_index(wavelength)

    def has_data_at(self, wavelength: float) -> bool:
        """Whether n is known at a vacuum wavelength [m]. If not, ``refractive_index_at`` gives that
        at the nearest end of the entry's valid range."""
        return MATERIAL_LIBRARY[self.name].covers(wavelength)

    @property
    def abbe_number(self) -> float:
        """The Abbe number V_d [-] of the glass."""
        return MATERIAL_LIBRARY[self.name].abbe_number


@dataclass(frozen=True, kw_only=True)
class CustomIndexMaterial:
    """A transparent Material with a typed refractive index (the "Custom n" entry).

    n must be at least 1: a smaller n makes waves faster than in vacuum, and the automatic time
    step (SPEC §3.3) is only stable up to the vacuum speed of light.

    ``refractive_index`` is n_D at the Design Wavelength λ_D. Without an Abbe number V it is the
    same at every wavelength. With one, n(λ) = n_D + B (1/λ² − 1/λ_D²), Cauchy's formula, with
    B = (n_D − 1) / (V (1/λ_F² − 1/λ_C²)) [m²]. So V = (n_D − 1) / (n(λ_F) − n(λ_C)), as for real
    glasses, except that those have n at the d line in it and not at λ_D. A small V can take n below
    1 at a long wavelength. The Scene refuses that, because only it knows the wavelengths in use.
    V below 1 is refused at once: n would change by more than n − 1 from blue to red.
    """

    kind: ClassVar[MaterialKind] = MaterialKind.TRANSPARENT
    refractive_index: float  # [-] n_D, at the Design Wavelength
    abbe_number: float | None = None  # [-] V. None: no dispersion

    def __post_init__(self) -> None:
        check_fields(
            self,
            {"refractive_index": at_least(1.0), "abbe_number": optional(at_least(1.0))},
        )

    def refractive_index_at(
        self, design_wavelength: float, wavelength: float | None = None
    ) -> float:
        """Refractive index [-] at a vacuum wavelength [m], default the Design Wavelength [m]."""
        if self.abbe_number is None or wavelength in (None, design_wavelength):
            return self.refractive_index
        between_the_lines = _inverse_square(HYDROGEN_F_LINE_WAVELENGTH) - _inverse_square(
            HYDROGEN_C_LINE_WAVELENGTH
        )  # [1/m²]
        dispersion = (self.refractive_index - 1.0) / (
            self.abbe_number * between_the_lines
        )  # [m²] B
        return self.refractive_index + dispersion * (
            _inverse_square(wavelength) - _inverse_square(design_wavelength)
        )

    def has_data_at(self, wavelength: float) -> bool:
        """Always: the formula has no limits."""
        return True


def _inverse_square(wavelength: float) -> float:
    """1/λ² [1/m²] of a wavelength [m]: infinite if it is absurdly short, but never an error."""
    inverse = 1.0 / wavelength  # [1/m]
    return inverse * inverse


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
