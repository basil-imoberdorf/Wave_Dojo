"""Sources: a Pose, an amplitude, a shape and a time signal (SPEC §3.5, §5).

Shapes are defined in the Source's local frame, which emits along local ±x, or along +x only if
the shape is one-sided. That is off by default, which is also what a Project file without the key
means. New Sources from the Builder switch it on (``app/defaults.py``). Time signal
parameters are stored in seconds like every other quantity. The interface shows them in Periods,
and ``period`` converts between the two.

A Source emits the Design Wavelength, a vacuum wavelength of its own (WP2.5b), or the Spectrum of
the Scene (WP4.5): several wavelengths at once, each with the full amplitude. Its ramp time and
envelope width [s] are then the same for all of them, so the colours of a Pulse arrive together in
vacuum. They are shown in Periods of ``Source.period_wavelength``: the Source's own wavelength, or
else the Design Wavelength. The start time is always shown in Periods of the Design Wavelength.

The Spectrum is a tuple of ``SpectrumEntry`` and belongs to the Scene. What computes waves never
meets a Source with the Spectrum: ``Scene.single_wavelength_sources`` has one with a wavelength of
its own for each entry instead.
"""

import math
from dataclasses import dataclass
from typing import Literal, Self

from wave_dojo.model.common import (
    SPEED_OF_LIGHT,
    Pose,
    ProjectError,
    boolean,
    check_fields,
    colour,
    instance_of,
    non_negative,
    nonzero,
    optional,
    positive,
    positive_or_infinite,
    text,
    tuple_of,
)

DEFAULT_RAMP_PERIODS = 3.0  # [Periods] Continuous Wave ramp time T_r
DEFAULT_ENVELOPE_PERIODS = 2.0  # [Periods] Pulse envelope width τ
GAUSSIAN_BEAM_LENGTH_IN_WAISTS = 4.0  # [-] Gaussian Beam line length = 4 w₀


def period(wavelength: float) -> float:
    """One Period [s] at a vacuum wavelength [m]."""
    return wavelength / SPEED_OF_LIGHT


# ============================================
# The Spectrum
# ============================================

SPECTRUM = "spectrum"  # the wavelength of a Source that emits the Spectrum of the Scene

# [-] relative. Wavelengths this close count as the same, because 467 * 1e-9 and 467e-9 differ in
# the last bit, and such Sources have to interfere. Over a million Periods, the longest runs,
# their waves shift by only 0.006 rad
SAME_WAVELENGTH_TOLERANCE = 1e-9


def are_same_wavelength(first: float, second: float) -> bool:
    """Whether two wavelengths [m] count as one, so that their light interferes."""
    return math.isclose(first, second, rel_tol=SAME_WAVELENGTH_TOLERANCE)


@dataclass(frozen=True, kw_only=True)
class SpectrumEntry:
    """One wavelength of the Spectrum."""

    wavelength: float  # [m] in vacuum
    enabled: bool = True  # False: no Source emits it
    colour: str | None = None  # "#rrggbb" in sRGB. None: it follows the wavelength

    def __post_init__(self) -> None:
        check_fields(self, {"wavelength": positive, "enabled": boolean, "colour": optional(colour)})


# red, green and blue, the primaries of the screen standard Rec. 2020
DEFAULT_SPECTRUM = tuple(SpectrumEntry(wavelength=each) for each in (630e-9, 532e-9, 467e-9))
_spectrum_entries = tuple_of(SpectrumEntry, "a SpectrumEntry")


def spectrum(label: str, value: object) -> tuple[SpectrumEntry, ...]:
    """Rule for a Spectrum: at least one entry is on, and no wavelength is in it twice. Two equal
    ones would interfere, and give twice the amplitude."""
    entries = _spectrum_entries(label, value)
    if not any(entry.enabled for entry in entries):
        raise ProjectError("At least one wavelength of the Spectrum must be there and be on")
    for index, entry in enumerate(entries):
        if any(are_same_wavelength(entry.wavelength, one.wavelength) for one in entries[:index]):
            raise ProjectError(f"The Spectrum has the wavelength {entry.wavelength!r} m twice")
    return entries


# ============================================
# Shapes
# ============================================


@dataclass(frozen=True, kw_only=True)
class PointSource:
    """Emits from a single cell."""


@dataclass(frozen=True, kw_only=True)
class LineSource:
    """Emits from a segment along local y, centred on the Source's position, uniform amplitude."""

    length: float  # [m]
    one_sided: bool = False  # emits along local +x only, instead of ±x

    def __post_init__(self) -> None:
        check_fields(self, {"length": positive, "one_sided": boolean})


@dataclass(frozen=True, kw_only=True)
class GaussianBeam:
    """A Line Source with amplitude profile exp(-s²/w₀²) over a length of 4 w₀.

    An optional focus distance along local +x is produced by delaying the time signal along the
    line. Infinity means a collimated beam.
    """

    waist: float  # [m] w₀
    focus_distance: float = math.inf  # [m]
    one_sided: bool = False  # emits along local +x only, instead of ±x

    def __post_init__(self) -> None:
        check_fields(
            self,
            {"waist": positive, "focus_distance": positive_or_infinite, "one_sided": boolean},
        )

    @property
    def length(self) -> float:
        """Length [m] of the emitting line."""
        return GAUSSIAN_BEAM_LENGTH_IN_WAISTS * self.waist

    def expected_peak_distance(self, wavelength: float) -> float:
        """Where a focused beam of this vacuum wavelength λ [m] is brightest in empty space, as a
        distance [m] along local +x: d / (1 + (d/z_R)²), with z_R = π w₀²/λ (SPEC §3.5).

        That is the new waist of an ideal Gaussian beam. It lies short of the focus distance d,
        because diffraction spreads a narrow beam before it gets there. Infinite if collimated."""
        if math.isinf(self.focus_distance):
            return math.inf
        rayleigh_range = math.pi * self.waist**2 / wavelength  # [m] z_R
        return self.focus_distance / (1.0 + (self.focus_distance / rayleigh_range) ** 2)


type SourceShape = PointSource | LineSource | GaussianBeam
SOURCE_SHAPE_TYPES = (PointSource, LineSource, GaussianBeam)


# ============================================
# Time signals
# ============================================


@dataclass(frozen=True, kw_only=True)
class ContinuousWave:
    """A sine wave at the Source's wavelength, switched on smoothly over the ramp time."""

    ramp_time: float  # [s] T_r

    def __post_init__(self) -> None:
        check_fields(self, {"ramp_time": positive})

    @classmethod
    def with_default_ramp(cls, wavelength: float) -> Self:
        """A Continuous Wave with the default ramp of 3 Periods at the Source's wavelength [m]."""
        return cls(ramp_time=DEFAULT_RAMP_PERIODS * period(wavelength))


@dataclass(frozen=True, kw_only=True)
class Pulse:
    """A sine wave under a Gaussian envelope of width τ, centred at t₀ = 4τ."""

    envelope_width: float  # [s] τ

    def __post_init__(self) -> None:
        check_fields(self, {"envelope_width": positive})

    @classmethod
    def with_default_width(cls, wavelength: float) -> Self:
        """A Pulse with the default width of 2 Periods at the Source's wavelength [m]."""
        return cls(envelope_width=DEFAULT_ENVELOPE_PERIODS * period(wavelength))


@dataclass(frozen=True, kw_only=True)
class WavePacket:
    """A single smoothly windowed cycle. No parameters."""


type TimeSignal = ContinuousWave | Pulse | WavePacket
TIME_SIGNAL_TYPES = (ContinuousWave, Pulse, WavePacket)


# ============================================
# Source
# ============================================


def _wavelength(label: str, value: object) -> float | str:
    """A wavelength [m], or the word for the Spectrum."""
    return SPECTRUM if value == SPECTRUM else positive(label, value)


@dataclass(frozen=True, kw_only=True)
class Source:
    """A soft Source: its term is added to the field (SPEC §3.5).

    A negative amplitude inverts the phase, so two Sources can be set up in antiphase.
    """

    name: str = ""  # label in the Project tree, may be empty
    enabled: bool = True  # False: Switched off (SPEC §5)
    pose: Pose
    amplitude: float  # [u]
    shape: SourceShape
    time_signal: TimeSignal
    start_time: float = 0.0  # [s] when the Source starts emitting
    # [m] in vacuum. None: it follows the Design Wavelength. SPECTRUM: all those of the Spectrum
    wavelength: float | Literal["spectrum"] | None = None
    # "#rrggbb" in sRGB, only for a wavelength of its own. None: it follows the wavelength
    colour: str | None = None

    def __post_init__(self) -> None:
        check_fields(
            self,
            {
                "name": text,
                "enabled": boolean,
                "pose": instance_of(Pose, "a Pose"),
                "amplitude": nonzero,
                "shape": instance_of(
                    SOURCE_SHAPE_TYPES, "a PointSource, LineSource or GaussianBeam"
                ),
                "time_signal": instance_of(
                    TIME_SIGNAL_TYPES, "a ContinuousWave, Pulse or WavePacket"
                ),
                "start_time": non_negative,
                "wavelength": optional(_wavelength),
                "colour": optional(colour),
            },
        )
        if self.colour is not None and not self.has_own_wavelength:
            raise ProjectError(
                "Source.colour must be None unless the Source has a wavelength of its own"
            )

    @property
    def has_spectrum(self) -> bool:
        """Whether it emits the Spectrum of the Scene."""
        return self.wavelength == SPECTRUM

    @property
    def has_own_wavelength(self) -> bool:
        """Whether it emits neither the Design Wavelength nor the Spectrum."""
        return self.wavelength is not None and not self.has_spectrum

    def emitted_wavelength(self, design_wavelength: float) -> float:
        """The vacuum wavelength [m] of this Source's wave: its own, or else the Scene's Design
        Wavelength [m]. Raises ValueError for a Source with the Spectrum, which has several
        (``Scene.single_wavelength_sources``)."""
        if self.has_spectrum:
            raise ValueError("a Source with the Spectrum emits more than one wavelength")
        return self.period_wavelength(design_wavelength)

    def period_wavelength(self, design_wavelength: float) -> float:
        """The wavelength [m] in whose Periods its ramp time and envelope width count: its own, or
        else the Scene's Design Wavelength [m]."""
        return self.wavelength if self.has_own_wavelength else design_wavelength
