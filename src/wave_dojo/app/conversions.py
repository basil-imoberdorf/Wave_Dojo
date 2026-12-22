"""Conversions between what the interface shows and what the model stores (SPEC §3.2, §5, §6).

- **Absorption length ↔ damping.** An absorbing Material stores its damping coefficient σ. The
  interface shows the absorption length L_a, over which a wave's amplitude falls to 1/e.
- **Tidy step.** The round length to which dragged positions and the defaults of new items are
  rounded.
- **Cells per wavelength ↔ cell size.** The Scene's resolution is entered in cells per vacuum
  Design Wavelength and stored as the cell size.

All lengths are in m, times in s and angles in rad, as everywhere in the model.
"""

import math
from dataclasses import replace

from wave_dojo.model import SPEED_OF_LIGHT, Scene
from wave_dojo.model.common import positive

TIDY_STEPS_PER_WAVELENGTH = 5.0  # [-] the tidy step is the round length nearest to λ/5
_SIGNIFICANT_DIGITS = 12  # [-] kept by _without_float_noise


def _without_float_noise(value: float) -> float:
    """1.65e-05 instead of 1.6499999999999998e-05, and 10 instead of 10.000000000000002."""
    return float(f"{value:.{_SIGNIFICANT_DIGITS}g}")


# ============================================
# ABSORPTION LENGTH
# The absorbing Material has the complex index N = √(1 + iσ/ω) = a + iκ. The amplitude falls as
# exp(−2π κ x / λ), so κ = λ / (2π L_a) [-]. Squaring N gives a² − κ² = 1 and 2aκ = σ/ω, hence
# σ = 2ωκ √(1 + κ²) [1/s].
# ============================================


def _angular_frequency(design_wavelength: float) -> float:
    """ω [rad/s] at a vacuum Design Wavelength [m]."""
    return 2.0 * math.pi * SPEED_OF_LIGHT / positive("design_wavelength", design_wavelength)


def damping_from_absorption_length(absorption_length: float, design_wavelength: float) -> float:
    """Damping coefficient σ [1/s] of an absorbing Material with an absorption length L_a [m] at
    the Design Wavelength [m]. Raises ProjectError unless both lengths are > 0."""
    absorption_length = positive("Absorption length", absorption_length)
    angular_frequency = _angular_frequency(design_wavelength)  # [rad/s]
    extinction = design_wavelength / (2.0 * math.pi * absorption_length)  # [-] κ
    return 2.0 * angular_frequency * extinction * math.hypot(1.0, extinction)


def absorption_length_from_damping(damping: float, design_wavelength: float) -> float:
    """Absorption length L_a [m] at the Design Wavelength [m] of an absorbing Material with
    damping coefficient σ [1/s]. The inverse of ``damping_from_absorption_length``."""
    damping = positive("Damping", damping)
    half_ratio = damping / (2.0 * _angular_frequency(design_wavelength))  # [-] κ √(1 + κ²)
    # κ² = (√(1 + 4s²) − 1) / 2 with s = half_ratio, rearranged so that a small s doesn't cancel
    extinction = half_ratio * math.sqrt(2.0 / (1.0 + math.hypot(1.0, 2.0 * half_ratio)))  # [-] κ
    return design_wavelength / (2.0 * math.pi * extinction)


# ============================================
# TIDY STEP
# ============================================


def tidy_step(design_wavelength: float) -> float:
    """The tidy step [m]: the number 1, 2 or 5 × 10ⁿ m nearest to a fifth of the Design
    Wavelength [m]. 0.1 µm at 550 nm."""
    target = positive("design_wavelength", design_wavelength) / TIDY_STEPS_PER_WAVELENGTH  # [m]
    exponent = math.floor(math.log10(target))  # [-]
    candidates = [
        float(f"{digit}e{power}") for power in (exponent, exponent + 1) for digit in (1, 2, 5)
    ]  # [m]
    return min(candidates, key=lambda candidate: abs(candidate - target))


def round_to_step(value: float, step: float) -> float:
    """The multiple of ``step`` nearest to ``value``, both in the same unit, without float noise."""
    return _without_float_noise(round(value / step) * step)


# ============================================
# RESOLUTION
# ============================================


def cells_per_vacuum_wavelength(scene: Scene) -> float:
    """Cells per vacuum Design Wavelength [-], λ / dx, without float noise.

    Not the same as ``estimates.cells_per_wavelength``, which counts in the densest Material."""
    return _without_float_noise(scene.design_wavelength / scene.cell_size)


def cell_size_from_resolution(design_wavelength: float, cells: float) -> float:
    """Cell size [m] for a number of cells [-] per vacuum Design Wavelength [m]. Raises ProjectError
    unless both are > 0."""
    design_wavelength = positive("Scene.design_wavelength", design_wavelength)
    return design_wavelength / positive("Scene.cells_per_wavelength", cells)


def with_design_wavelength(scene: Scene, design_wavelength: float) -> Scene:
    """The Scene at another Design Wavelength [m], with the same cells per wavelength, so the cell
    size follows (SPEC §6). All other lengths and times stay as they are.

    Raises ProjectError if the Scene is invalid at that wavelength, for example outside the range
    of a Material it uses."""
    # a change and its reverse give back the same cell size, because the ratio has no float noise
    cell_size = cell_size_from_resolution(design_wavelength, cells_per_vacuum_wavelength(scene))
    return replace(scene, design_wavelength=design_wavelength, cell_size=cell_size)
