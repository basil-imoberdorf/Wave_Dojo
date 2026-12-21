"""The Material Library: the named transparent Materials a Project can refer to (SPEC §3.2).

Each entry holds three-term Sellmeier coefficients from a cited primary source, the wavelength
range the formula is valid for, and the published n_d used to check the transcription:

    n²(λ) = 1 + Σᵢ Bᵢ λ² / (λ² − Cᵢ)

The sources tabulate Cᵢ in µm² (Schott) or give the resonance wavelength λᵢ in µm with
Cᵢ = λᵢ² (Malitson). The coefficients below are written with the source's digits unchanged and
an exponent that converts them to SI: µm² → m² is ``e-12``, and µm → m is ``e-6`` before
squaring. The wavelength passed in is therefore in m.

Air or vacuum: the sources give the index relative to air and the wavelength in air. Wave Dojo
evaluates the formula at the Design Wavelength directly. The ambient medium (n = 1) then plays
the part of air, so a Lens bends light as it would in air. The difference to absolute indices at
vacuum wavelengths is at most about 5e-4 in n, far below the fidelity target (ADR 0003).

The names are the keys stored in Project files: renaming one breaks existing files.
"""

import math
from dataclasses import dataclass

from wave_dojo.model.common import ProjectError, positive

HELIUM_D_LINE_WAVELENGTH = 587.5618e-9  # [m] in air, the wavelength n_d refers to


@dataclass(frozen=True, kw_only=True)
class SellmeierEntry:
    """One Material Library entry: a transparent Material defined by a Sellmeier formula."""

    name: str
    b_coefficients: tuple[float, float, float]  # [-]
    c_coefficients: tuple[float, float, float]  # [m²]
    minimum_wavelength: float  # [m] lower end of the formula's valid range
    maximum_wavelength: float  # [m] upper end of the formula's valid range
    published_index_d: float  # [-] n_d as printed in the source, at HELIUM_D_LINE_WAVELENGTH
    source: str  # citation of the primary source of the coefficients and n_d
    conditions: str  # temperature and reference medium of the source data

    def check_wavelength(self, label: str, wavelength: float) -> float:
        """Raise ProjectError unless ``wavelength`` [m] lies in this entry's valid range."""
        wavelength = positive(label, wavelength)
        if not self.minimum_wavelength <= wavelength <= self.maximum_wavelength:
            raise ProjectError(
                f"{label} {wavelength * 1e6:g} µm is outside the range of the Material "
                f"{self.name!r}, whose dispersion formula is valid from "
                f"{self.minimum_wavelength * 1e6:g} to {self.maximum_wavelength * 1e6:g} µm"
            )
        return wavelength

    def refractive_index(self, wavelength: float) -> float:
        """Refractive index [-] at ``wavelength`` [m], which must lie in the valid range."""
        wavelength = self.check_wavelength("wavelength", wavelength)
        wavelength_squared = wavelength * wavelength  # [m²]
        index_squared = 1.0
        for b_coefficient, c_coefficient in zip(
            self.b_coefficients, self.c_coefficients, strict=True
        ):
            index_squared += (
                b_coefficient * wavelength_squared / (wavelength_squared - c_coefficient)
            )
        return math.sqrt(index_squared)


_SCHOTT_SOURCE = (
    "SCHOTT AG, optical glass data sheet {name} and SCHOTT Zemax glass catalogue 2017-01-20 "
    "(schott.com). Cross-checked against the transcription in the refractiveindex.info "
    "database (specs/schott/optical/{name}.yml)."
)
_SCHOTT_CONDITIONS = "20 °C, index relative to air at 1013.25 hPa, wavelength in air"

MATERIAL_LIBRARY: dict[str, SellmeierEntry] = {
    entry.name: entry
    for entry in (
        SellmeierEntry(
            name="N-BK7",
            b_coefficients=(1.03961212, 0.231792344, 1.01046945),
            c_coefficients=(0.00600069867e-12, 0.0200179144e-12, 103.560653e-12),  # [m²]
            minimum_wavelength=0.3e-6,  # [m]
            maximum_wavelength=2.5e-6,  # [m]
            published_index_d=1.51680,
            source=_SCHOTT_SOURCE.format(name="N-BK7"),
            conditions=_SCHOTT_CONDITIONS,
        ),
        SellmeierEntry(
            name="N-SF11",
            b_coefficients=(1.73759695, 0.313747346, 1.89878101),
            c_coefficients=(0.013188707e-12, 0.0623068142e-12, 155.23629e-12),  # [m²]
            minimum_wavelength=0.37e-6,  # [m]
            maximum_wavelength=2.5e-6,  # [m]
            published_index_d=1.78472,
            source=_SCHOTT_SOURCE.format(name="N-SF11"),
            conditions=_SCHOTT_CONDITIONS,
        ),
        SellmeierEntry(
            name="Fused silica",
            b_coefficients=(0.6961663, 0.4079426, 0.8974794),
            c_coefficients=(0.0684043e-6**2, 0.1162414e-6**2, 9.896161e-6**2),  # [m²] = λᵢ²
            minimum_wavelength=0.21e-6,  # [m]
            maximum_wavelength=3.71e-6,  # [m]
            published_index_d=1.45846,
            source=(
                "I. H. Malitson, 'Interspecimen comparison of the refractive index of fused "
                "silica', J. Opt. Soc. Am. 55, 1205-1208 (1965). Coefficients cross-checked "
                "against the refractiveindex.info database (main/SiO2/Malitson). n_d is the "
                "commonly quoted d-line value of this formula."
            ),
            conditions="20 °C",
        ),
        SellmeierEntry(
            name="CaF2",
            b_coefficients=(0.5675888, 0.4710914, 3.8484723),
            c_coefficients=(0.050263605e-6**2, 0.1003909e-6**2, 34.649040e-6**2),  # [m²] = λᵢ²
            minimum_wavelength=0.23e-6,  # [m]
            maximum_wavelength=9.7e-6,  # [m]
            published_index_d=1.43385,
            source=(
                "I. H. Malitson, 'A redetermination of some optical properties of calcium "
                "fluoride', Appl. Opt. 2, 1103-1107 (1963). Coefficients cross-checked against "
                "the refractiveindex.info database (main/CaF2/Malitson). n_d is the commonly "
                "quoted d-line value of this formula."
            ),
            conditions="24 °C",
        ),
    )
}

MATERIAL_LIBRARY_NAMES = tuple(MATERIAL_LIBRARY)
