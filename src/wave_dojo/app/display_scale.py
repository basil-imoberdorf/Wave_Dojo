"""What the display controls mean: which Gain, scale mode and colormap each view uses, and the
value range that follows from them (SPEC §6).

``DisplaySettings`` keeps one Gain and one scale mode for both views, and a second pair for the
Intensity view while the views are not linked. The functions here hide that: they take the
``Quantity`` a view shows. The ``with_…`` functions return changed settings, so a control only
has to put them into the document (``Document.set_display``). Colormaps are never linked.

**Each view remembers two colormaps**, one for a single wavelength in use and one for several
(``has_several_wavelengths``), which is *Colours of light* unless the user picks another one. So a
prism shows its colours as soon as a Source gets the Spectrum, and a picture with one wavelength
stays as it was. *Colours of light* begins at 0 in the Field view, too, where it shows crests only.

**Gain** multiplies the wave's amplitude, so the Intensity view, which shows u², multiplies by its
square. With A_max the largest Source amplitude:

- fixed scale: ±A_max / Gain [u] and [0, (A_max / Gain)²] [u²],
- auto scale: ±max|u| / Gain and [0, max I / Gain²], with the maxima of the image itself. Only the
  solver knows them, so ``value_range_of`` returns an ``AutomaticRange`` for it to fill in,
- *Colours of light*: from 0 to the same high end. A channel of the screen, red, green or blue, is
  at its brightest there, and the auto scale takes the largest channel for the maximum.

**While a Precompute shows the waves on their way** (SPEC §4.1), the auto scale keeps the maximum
of the image before the edit (``held_range``). It would otherwise follow the first weak waves of the
new run, and change with every Preview until they have arrived.
"""

import math
from dataclasses import replace

from wave_dojo.app.colormaps import Colormap
from wave_dojo.model import DisplaySettings, FieldColormap, Project, ScaleMode
from wave_dojo.solver import Quantity
from wave_dojo.solver.rendering import AutomaticRange, ValueRange

# ============================================
# THE SETTINGS OF ONE VIEW
# ============================================


def views_are_linked(display: DisplaySettings) -> bool:
    """Whether both views share one Gain and one scale mode."""
    return display.intensity_gain is None


def _has_its_own(display: DisplaySettings, quantity: Quantity) -> bool:
    """Whether a view uses the ``intensity_…`` settings."""
    return quantity is Quantity.INTENSITY and not views_are_linked(display)


def gain_of(display: DisplaySettings, quantity: Quantity) -> float:
    """The Gain [-] of a view."""
    return display.intensity_gain if _has_its_own(display, quantity) else display.gain


def scale_mode_of(display: DisplaySettings, quantity: Quantity) -> ScaleMode:
    return display.intensity_scale_mode if _has_its_own(display, quantity) else display.scale_mode


def colormap_of(display: DisplaySettings, quantity: Quantity, several: bool = False) -> Colormap:
    """The colormap of a view, for one wavelength in use or for several."""
    if quantity is Quantity.FIELD:
        return display.field_colormap_several if several else display.field_colormap
    return display.intensity_colormap_several if several else display.intensity_colormap


def with_gain(display: DisplaySettings, quantity: Quantity, gain: float) -> DisplaySettings:
    """Set the Gain [-] of a view, and so of both while they are linked."""
    if _has_its_own(display, quantity):
        return replace(display, intensity_gain=gain)
    return replace(display, gain=gain)


def with_scale_mode(
    display: DisplaySettings, quantity: Quantity, scale_mode: ScaleMode
) -> DisplaySettings:
    """Set the scale mode of a view, and so of both while they are linked."""
    if _has_its_own(display, quantity):
        return replace(display, intensity_scale_mode=scale_mode)
    return replace(display, scale_mode=scale_mode)


def with_colormap(
    display: DisplaySettings, colormap: Colormap, several: bool = False
) -> DisplaySettings:
    """Set the colormap of the view it is made for, for one wavelength in use or for several. The
    other choice stays."""
    name = "field_colormap" if isinstance(colormap, FieldColormap) else "intensity_colormap"
    return replace(display, **{f"{name}_several" if several else name: colormap})


def with_linked_views(display: DisplaySettings, linked: bool) -> DisplaySettings:
    """Link the views, which gives both the Field view's Gain and scale mode, or unlink them,
    which starts both from the shared ones."""
    if linked == views_are_linked(display):
        return display
    if linked:
        return replace(display, intensity_gain=None, intensity_scale_mode=None)
    return replace(display, intensity_gain=display.gain, intensity_scale_mode=display.scale_mode)


# ============================================
# THE VALUE RANGE
# ============================================


def maximum_source_amplitude(project: Project) -> float:
    """A_max [u], the largest |amplitude| of the Scene's Sources; 1 without Sources. One that is
    Switched off counts too, so that the colours mean the same with and without it."""
    amplitudes = [abs(source.amplitude) for source in project.scene.sources]
    return max(amplitudes, default=1.0)


def scale_unit(project: Project, quantity: Quantity) -> float:
    """The unit in which the colour bar gives its range: A_max [u] for the Field view, A_max²
    [u²] for the Intensity view."""
    amplitude = maximum_source_amplitude(project)  # [u]
    return amplitude if quantity is Quantity.FIELD else amplitude * amplitude


def fixed_value_range(project: Project, quantity: Quantity, gain: float) -> tuple[float, float]:
    """The fixed scale: ±A_max / Gain [u] for the Field view and [0, (A_max / Gain)²] [u²] for the
    Intensity view."""
    if not (math.isfinite(gain) and gain > 0):
        raise ValueError(f"gain must be a positive number, got {gain!r}")
    amplitude = maximum_source_amplitude(project) / gain  # [u] the one that fills the range
    if quantity is Quantity.FIELD:
        return (-amplitude, amplitude)
    return (0.0, amplitude * amplitude)


def value_range_of(
    project: Project, quantity: Quantity, coloured_light: bool = False
) -> ValueRange:
    """The range of a view, from the Project's Display settings. With *Colours of light*
    (``coloured_light``) it begins at 0."""
    gain = gain_of(project.display, quantity)  # [-]
    fixed = fixed_value_range(project, quantity, gain)
    if coloured_light:
        fixed = (0.0, fixed[1])
    if scale_mode_of(project.display, quantity) is ScaleMode.FIXED:
        return fixed
    divisor = gain if quantity is Quantity.FIELD else gain * gain  # [-]
    return AutomaticRange(fallback=fixed, divisor=divisor)


def held_range(
    value_range: ValueRange, scale_unit: float, largest: float | None
) -> tuple[float, float]:
    """A range that doesn't depend on the image it colours. A fixed one stays as it is.

    Args:
        value_range: from ``value_range_of``.
        scale_unit: of the same Project and view, from ``scale_unit`` [u] or [u²].
        largest: the largest |value| of an earlier image, in its own scale units [-], so that it
            also fits after a change of the Source amplitudes. None: there is none, so the range
            is that of the fixed scale.
    """
    if not isinstance(value_range, AutomaticRange):
        return value_range
    if largest is None:
        return value_range.fallback
    return value_range.range_up_to(largest * scale_unit / value_range.divisor)
