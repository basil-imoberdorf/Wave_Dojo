"""Sources: a Pose, an amplitude, a shape and a time signal (SPEC §3.5, §5).

Shapes are defined in the Source's local frame, which emits along local ±x, or along +x only if
the shape is one-sided. That is off by default, which is also what a Project file without the key
means. New Sources from the Builder switch it on (``app/defaults.py``). Time signal
parameters are stored in seconds like every other quantity. The interface shows them in Periods,
and ``period`` converts between the two.

A Source may have a vacuum wavelength of its own (WP2.5b). Without one it follows the Design
Wavelength. Its ramp time and envelope width are shown in Periods of the wavelength it emits
(``Source.emitted_wavelength``), its start time in Periods of the Design Wavelength.
"""

import math
from dataclasses import dataclass
from typing import Self

from wave_dojo.model.common import (
    SPEED_OF_LIGHT,
    Pose,
    boolean,
    check_fields,
    instance_of,
    non_negative,
    nonzero,
    optional,
    positive,
    positive_or_infinite,
    text,
)

DEFAULT_RAMP_PERIODS = 3.0  # [Periods] Continuous Wave ramp time T_r
DEFAULT_ENVELOPE_PERIODS = 2.0  # [Periods] Pulse envelope width τ
GAUSSIAN_BEAM_LENGTH_IN_WAISTS = 4.0  # [-] Gaussian Beam line length = 4 w₀


def period(wavelength: float) -> float:
    """One Period [s] at a vacuum wavelength [m]."""
    return wavelength / SPEED_OF_LIGHT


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
    wavelength: float | None = None  # [m] in vacuum. None: it follows the Design Wavelength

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
                "wavelength": optional(positive),
            },
        )

    def emitted_wavelength(self, design_wavelength: float) -> float:
        """The vacuum wavelength [m] of this Source's wave: its own, or else the Scene's Design
        Wavelength [m]."""
        return design_wavelength if self.wavelength is None else self.wavelength
