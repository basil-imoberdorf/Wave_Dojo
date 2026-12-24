"""Conversions between what the interface shows and what the model stores (SPEC §3.2, §5, §6).

- **Absorption length ↔ damping.** An absorbing Material stores its damping coefficient σ. The
  interface shows the absorption length L_a, over which a wave's amplitude falls to 1/e.
- **Tidy step.** The round length to which dragged positions and the defaults of new items are
  rounded.
- **Cells per wavelength ↔ cell size.** The Scene's resolution is entered in cells per vacuum
  wavelength, counted at the shortest one in use, and stored as the cell size. Whatever changes the
  shortest wavelength keeps the cells per wavelength, so the cell size follows. Only the Spectrum
  changes them: when the first Source gets it, there are at least 12, because colours bend wrongly
  on a coarser grid (SPEC §3.3). When the last Source loses it, exactly 12 becomes 10 again.
- **Times of a Source.** Its ramp time or envelope width counts in Periods of the wavelength it
  emits, or of the Design Wavelength if it emits the Spectrum. Whatever changes what it emits keeps
  the number of Periods, so the stored time follows. Another Design Wavelength changes nothing in
  the light of a Source with the Spectrum, so its times stay.

All lengths are in m, times in s and angles in rad, as everywhere in the model.
"""

import math
from dataclasses import replace

from wave_dojo.model import (
    SPEED_OF_LIGHT,
    ContinuousWave,
    Pulse,
    Scene,
    Source,
    SpectrumEntry,
    period,
)
from wave_dojo.model.common import positive
from wave_dojo.model.scene import source_wavelengths
from wave_dojo.model.sources import TimeSignal

TIDY_STEPS_PER_WAVELENGTH = 5.0  # [-] the tidy step is the round length nearest to λ/5
# [-] per vacuum wavelength, counted at the shortest one
USUAL_CELLS_PER_WAVELENGTH = 10  # of a new Project (ADR 0005)
CELLS_PER_WAVELENGTH_WITH_SPECTRUM = 12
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


def round_number_below(value: float) -> float:
    """The largest number 1, 2 or 5 × 10ⁿ that is no larger than a value > 0, in the same unit."""
    exponent = math.floor(math.log10(value))  # [-]
    candidates = [
        float(f"{digit}e{power}") for power in (exponent - 1, exponent) for digit in (1, 2, 5)
    ]
    return max(candidate for candidate in candidates if candidate <= value)


# ============================================
# TIMES OF A SOURCE
# ============================================

# the attribute that counts in Periods of the Source's own wavelength; a Wave Packet has none
TIME_IN_PERIODS = {ContinuousWave: "ramp_time", Pulse: "envelope_width"}


def periods_of(time: float, wavelength: float) -> float:
    """A time [s] in Periods [-] of a vacuum wavelength [m], without float noise."""
    return _without_float_noise(time / period(wavelength))


def time_at_wavelength(time: float, old_wavelength: float, new_wavelength: float) -> float:
    """The time [s] that is as many Periods of the new vacuum wavelength [m] as this one is of the
    old one."""
    if new_wavelength == old_wavelength:
        return time
    # through the number of Periods, so that 3 Periods stay exactly 3, and the way back is exact
    return periods_of(time, old_wavelength) * period(new_wavelength)


def time_signal_at_wavelength(
    signal: TimeSignal, old_wavelength: float, new_wavelength: float
) -> TimeSignal:
    """The time signal of a Source that changes from one emitted wavelength [m] to another: with as
    many oscillations as before (SPEC §6)."""
    name = TIME_IN_PERIODS.get(type(signal))
    if name is None or new_wavelength == old_wavelength:
        return signal
    time = time_at_wavelength(getattr(signal, name), old_wavelength, new_wavelength)  # [s]
    return replace(signal, **{name: time})


def with_wavelength(
    source: Source, wavelength: float | str | None, design_wavelength: float
) -> Source:
    """The Source with another vacuum wavelength [m], None to follow the Design Wavelength [m], or
    SPECTRUM. Its ramp time or envelope width keeps its number of Periods. The start time stays. A
    colour that was picked belongs to the wavelength, so it goes."""
    changed = replace(source, wavelength=wavelength, colour=None)
    signal = time_signal_at_wavelength(
        source.time_signal,
        source.period_wavelength(design_wavelength),
        changed.period_wavelength(design_wavelength),
    )
    return replace(changed, time_signal=signal)


# ============================================
# RESOLUTION
# ============================================


def cells_per_vacuum_wavelength(scene: Scene) -> float:
    """Cells per vacuum wavelength [-], λ / dx, without float noise, at the shortest wavelength in
    use (``Scene.shortest_wavelength``).

    Not the same as ``estimates.cells_per_wavelength``, which counts in the densest Material."""
    return _without_float_noise(scene.shortest_wavelength / scene.cell_size)


def cell_size_from_resolution(shortest_wavelength: float, cells: float) -> float:
    """Cell size [m] for a number of cells [-] per vacuum wavelength [m]. Raises ProjectError
    unless both are > 0."""
    return shortest_wavelength / positive("Scene.cells_per_wavelength", cells)


def with_resolution_of(scene: Scene, before: Scene) -> Scene:
    """A Scene whose Sources were changed, with as many cells per wavelength as before. Unless the
    shortest wavelength in use is another one now, that is the same cell size, bit for bit.

    If the first Source got the Spectrum, there are at least 12 cells, and if the last one lost it,
    exactly 12 becomes 10."""
    cells = kept = cells_per_vacuum_wavelength(before)  # [-]
    if scene.uses_spectrum and not before.uses_spectrum:
        cells = max(cells, CELLS_PER_WAVELENGTH_WITH_SPECTRUM)
    elif before.uses_spectrum and not scene.uses_spectrum:
        if cells == CELLS_PER_WAVELENGTH_WITH_SPECTRUM:
            cells = USUAL_CELLS_PER_WAVELENGTH
    if cells == kept and scene.shortest_wavelength == before.shortest_wavelength:
        return scene
    return replace(scene, cell_size=cell_size_from_resolution(scene.shortest_wavelength, cells))


def resolution_notice(before: Scene, after: Scene) -> str | None:
    """What to tell the user if an Edit has changed the cells per wavelength because of the
    Spectrum. None if it hasn't."""
    old, new = (cells_per_vacuum_wavelength(scene) for scene in (before, after))  # [-]
    if old == new or before.uses_spectrum == after.uses_spectrum:
        return None
    if after.uses_spectrum:
        return (
            f"The Scene now has {new:g} cells per wavelength instead of {old:g}, because a Source "
            "emits the Spectrum: glass bends colours wrongly on a coarser grid."
        )
    return (
        f"The Scene has {new:g} cells per wavelength again instead of {old:g}, because no Source "
        "emits the Spectrum any more."
    )


def wavelength_changes(
    scene: Scene,
    design_wavelength: float,
    cells: float | None = None,
    spectrum: tuple[SpectrumEntry, ...] | None = None,
) -> dict[str, object]:
    """The attributes of a Scene that change with its Design Wavelength [m] and, if there is a new
    one, with its Spectrum (SPEC §6).

    - The Sources that follow the Design Wavelength get another wavelength, and so another ramp
      time or envelope width [s], as many Periods as before. All others stay as they are.
    - The cell size follows the shortest wavelength in use, with the same cells per wavelength, or
      with this many [-].

    All other lengths and times stay. Raises ProjectError unless the numbers are > 0."""
    design_wavelength = positive("Scene.design_wavelength", design_wavelength)
    sources = tuple(
        replace(
            source,
            time_signal=time_signal_at_wavelength(
                source.time_signal, scene.design_wavelength, design_wavelength
            ),
        )
        if source.wavelength is None
        else source
        for source in scene.sources
    )
    spectrum = scene.spectrum if spectrum is None else spectrum
    changes = {"design_wavelength": design_wavelength, "sources": sources, "spectrum": spectrum}
    in_use = source_wavelengths(sources, design_wavelength, spectrum)  # [m]
    shortest = min((design_wavelength, *in_use))  # [m]
    if cells is not None or shortest != scene.shortest_wavelength:
        # a change and its reverse give back the same cell size: the ratio has no float noise
        cells = cells_per_vacuum_wavelength(scene) if cells is None else cells
        changes["cell_size"] = cell_size_from_resolution(shortest, cells)
    return changes


def with_design_wavelength(scene: Scene, design_wavelength: float) -> Scene:
    """The Scene at another Design Wavelength [m], with everything that follows it
    (``wavelength_changes``).

    Raises ProjectError if the Scene is invalid at that wavelength, for example outside the range
    of a Material it uses."""
    return replace(scene, **wavelength_changes(scene, design_wavelength))
