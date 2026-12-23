"""The Material Library: the named transparent Materials a Project can refer to (SPEC §3.2).

Each entry holds three-term Sellmeier coefficients from a cited primary source, the wavelength
range the formula is valid for, and the published n_d used to check the transcription:

    n²(λ) = 1 + Σᵢ Bᵢ λ² / (λ² − Cᵢ)

The sources tabulate Cᵢ in µm² (SCHOTT, OHARA; OHARA writes Aᵢ, Bᵢ for Bᵢ, Cᵢ) or give
the resonance wavelength λᵢ in µm with Cᵢ = λᵢ² (Malitson). The coefficients below are written with
the source's digits unchanged and an exponent that converts them to SI: µm² → m² is ``e-12``, and
µm → m is ``e-6`` before squaring. The wavelength passed in is therefore in m.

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
# [m] in air, the blue and the red line between which an Abbe number compares n
HYDROGEN_F_LINE_WAVELENGTH = 486.1327e-9
HYDROGEN_C_LINE_WAVELENGTH = 656.2725e-9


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

    def covers(self, wavelength: float) -> bool:
        """Whether ``wavelength`` [m] lies in this entry's valid range."""
        return self.minimum_wavelength <= wavelength <= self.maximum_wavelength

    def check_wavelength(self, label: str, wavelength: float) -> float:
        """Raise ProjectError unless ``wavelength`` [m] lies in this entry's valid range."""
        wavelength = positive(label, wavelength)
        if not self.covers(wavelength):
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

    def nearest_refractive_index(self, wavelength: float) -> float:
        """Refractive index [-] at ``wavelength`` [m], or at the nearest end of the valid range if
        it lies outside."""
        wavelength = positive("wavelength", wavelength)
        return self.refractive_index(
            min(max(wavelength, self.minimum_wavelength), self.maximum_wavelength)
        )

    @property
    def abbe_number(self) -> float:
        """V_d = (n_d − 1) / (n_F − n_C) [-], from the formula: the smaller, the stronger the
        dispersion."""
        index_d, index_f, index_c = (
            self.refractive_index(line)
            for line in (
                HELIUM_D_LINE_WAVELENGTH,
                HYDROGEN_F_LINE_WAVELENGTH,
                HYDROGEN_C_LINE_WAVELENGTH,
            )
        )
        return (index_d - 1.0) / (index_f - index_c)


_SCHOTT_SOURCE = (
    "SCHOTT AG, optical glass data sheet {name} and SCHOTT Zemax glass catalogue 2017-01-20 "
    "(schott.com). Cross-checked against the transcription in the refractiveindex.info "
    "database (specs/schott/optical/{name}.yml)."
)
_SCHOTT_CONDITIONS = "20 °C, index relative to air at 1013.25 hPa, wavelength in air"


def _schott_sheet_source(name: str, sheet: str) -> str:
    """Citation of a glass read from SCHOTT's own data sheet (WP3.7)."""
    return (
        f"SCHOTT AG, {sheet} (media.schott.com), for the coefficients and n_d. Range: SCHOTT Zemax "
        "glass catalogue 2017-01-20, which has the same coefficients. Cross-checked against the "
        f"refractiveindex.info database (specs/schott/optical/{name}.yml)."
    )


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
            name="N-ZK7",
            b_coefficients=(1.07715032, 0.168079109, 0.851889892),
            c_coefficients=(0.00676601657e-12, 0.0230642817e-12, 89.0498778e-12),  # [m²]
            minimum_wavelength=0.3e-6,  # [m]
            maximum_wavelength=2.5e-6,  # [m]
            published_index_d=1.50847,
            source=_schott_sheet_source(
                "N-ZK7", "optical glass data sheet N-ZK7 508612.249, as of 1 Feb 2014"
            ),
            conditions=_SCHOTT_CONDITIONS,
        ),
        SellmeierEntry(
            name="N-SK16",
            b_coefficients=(1.34317774, 0.241144399, 0.994317969),
            c_coefficients=(0.00704687339e-12, 0.0229005e-12, 92.7508526e-12),  # [m²]
            minimum_wavelength=0.31e-6,  # [m]
            maximum_wavelength=2.5e-6,  # [m]
            published_index_d=1.62041,
            source=_schott_sheet_source(
                "N-SK16", "optical glass data sheet N-SK16 620603.358, as of 1 Feb 2014"
            ),
            conditions=_SCHOTT_CONDITIONS,
        ),
        SellmeierEntry(
            name="F2",
            b_coefficients=(1.34533359, 0.209073176, 0.937357162),
            c_coefficients=(0.00997743871e-12, 0.0470450767e-12, 111.886764e-12),  # [m²]
            minimum_wavelength=0.32e-6,  # [m]
            maximum_wavelength=2.5e-6,  # [m]
            published_index_d=1.62004,
            source=_schott_sheet_source(
                "F2",
                "collection of optical glass data sheets, F2 620364.360, as of 1 Feb 2014",
            ),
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
            name="S-FPL53",
            b_coefficients=(0.983532327, 0.0695688140, 1.11409238),
            c_coefficients=(0.00492234955e-12, 0.0193581091e-12, 264.275294e-12),  # [m²]
            minimum_wavelength=0.28e-6,  # [m]
            maximum_wavelength=2.4e-6,  # [m]
            published_index_d=1.43875,
            source=(
                "OHARA Corporation, glass data sheet S-FPL53 439950 (oharacorp.com, 2025-04), for "
                "the coefficients and n_d. Range: OHARA Zemax glass catalogue 2017-11-30, which "
                "has the same coefficients. Cross-checked against the refractiveindex.info "
                "database (specs/ohara/optical/S-FPL53.yml)."
            ),
            conditions="25 °C, index relative to air, wavelength in air",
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
