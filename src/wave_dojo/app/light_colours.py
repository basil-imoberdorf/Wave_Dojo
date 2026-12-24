"""The colour in which light of a wavelength is shown (SPEC §6, WP4.5).

**A colour is a text "#rrggbb"** in sRGB, as a colour dialog gives it and a Project file has it.
``linear_light`` turns it into amounts of red, green and blue light, which can be added up.

**The automatic colour** follows the wavelength. The CIE 1931 colour-matching functions x, y, z say
how the eye sees it, and the matrix of IEC 61966-2-1 turns them into the red, green and blue light
of an sRGB screen. No screen can show a single wavelength: one or two of the three would have to be
negative. They are cut off at 0, and then the largest is scaled to 1, so that all wavelengths are
equally bright. At 630, 532 and 467 nm two of the three are negative, so these wavelengths are
exactly the red, green and blue of the screen, and add up to white.

**Beyond the visible range** light gets the colour at its end. The ends are 400 and 650 nm: beyond
them the hue hardly changes, and the eye's response, which is divided by, soon falls to nothing.

**What a user picked** goes before the automatic colour. A wavelength has only one colour in a
Scene, as all its light is computed together. ``light_colour`` says whose choice counts.

**Lines and curves** in the colour of light need more than that: pure blue is hardly seen on a dark
ground. ``line_colour`` adds as much white as makes it bright enough.

Source and licence of the table: ``CIE_xyz_1931_2deg_licence.txt``.
"""

from collections.abc import Iterable
from functools import cache
from pathlib import Path

import numpy as np

from wave_dojo.app.wavelength_runs import sources_by_wavelength
from wave_dojo.model import Scene, are_same_wavelength
from wave_dojo.solver.rendering import LightColours, srgb_encoded

SHORTEST_COLOURED = 400e-9  # [m] shorter light has the colour of this wavelength
LONGEST_COLOURED = 650e-9  # [m] longer light has the colour of this one
NANOMETRE = 1e-9  # [m]
# [-] relative luminance, white has 1. It gives a contrast of 3 to the ground of the Scope's plots,
# which is what WCAG 2.2 asks for lines
DARKEST_LINE = 0.14
_LUMINANCE = np.array([0.2126, 0.7152, 0.0722])  # [-] of the primaries of sRGB (IEC 61966-2-1)

_TABLE_FILE = Path(__file__).with_name("CIE_xyz_1931_2deg.csv")
# from CIE XYZ to linear light of the primaries of sRGB with its white point D65 (IEC 61966-2-1)
_XYZ_TO_SRGB = np.array(
    [[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]
)


@cache
def _colour_matching_table() -> np.ndarray:
    """Rows of wavelength [nm], x, y, z [-], from 360 to 830 nm in steps of 1 nm."""
    return np.loadtxt(_TABLE_FILE, delimiter=",")


def _encoded(light: float) -> str:
    """An amount of light from 0 to 1 as two hexadecimal digits in sRGB."""
    return f"{round(255 * float(srgb_encoded(light))):02x}"


def linear_light(colour: str) -> tuple[float, float, float]:
    """The red, green and blue light [-] of a colour "#rrggbb", each from 0 to 1."""
    values = [int(colour[start : start + 2], 16) / 255 for start in (1, 3, 5)]  # [-] in sRGB
    return tuple(
        value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in values
    )


def _colour_text(light: Iterable[float]) -> str:
    """Amounts of red, green and blue light from 0 to 1 as a colour "#rrggbb"."""
    return "#" + "".join(_encoded(float(part)) for part in light)


def mixed_colour(colours: Iterable[str]) -> str:
    """The colour "#rrggbb" of light of several colours together, as bright as the screen can show
    it: red, green and blue make white."""
    light = np.sum([linear_light(colour) for colour in colours], axis=0)  # [-]
    return _colour_text(light / max(light.max(), 1e-9))


@cache
def line_colour(colour: str) -> str:
    """A colour "#rrggbb" for thin lines on a dark ground: the same, with so much white in it that
    its luminance is at least ``DARKEST_LINE``."""
    light = np.array(linear_light(colour))  # [-]
    luminance = float(_LUMINANCE @ light)  # [-]
    if luminance >= DARKEST_LINE:
        return colour
    white = (DARKEST_LINE - luminance) / (1.0 - luminance)  # [-] share of white light
    return _colour_text(light + white * (1.0 - light))


@cache
def automatic_colour(wavelength: float) -> str:
    """The colour "#rrggbb" that follows from a vacuum wavelength [m]."""
    seen = min(max(wavelength, SHORTEST_COLOURED), LONGEST_COLOURED) / NANOMETRE  # [nm]
    table = _colour_matching_table()
    tristimulus = [np.interp(seen, table[:, 0], table[:, column]) for column in (1, 2, 3)]  # [-]
    light = np.maximum(_XYZ_TO_SRGB @ tristimulus, 0.0)  # [-] what a screen can show of it
    return _colour_text(light / light.max())


def light_colour(scene: Scene, wavelength: float) -> str:
    """The colour "#rrggbb" in which a Scene shows its light of a vacuum wavelength [m].

    What was picked in the Spectrum counts first, then what was picked for the first Source in the
    tree that has this wavelength as its own. What is Switched off counts too, so that switching
    changes no colours. If nobody picked one, it is the automatic colour."""
    own = [source for source in scene.sources if source.has_own_wavelength]
    for one in (*scene.spectrum, *own):
        if one.colour is not None and are_same_wavelength(one.wavelength, wavelength):
            return one.colour
    return automatic_colour(wavelength)


def colours_of_waves(computed_scene: Scene, scene: Scene) -> LightColours:
    """The colour of every wave that a Precompute made, for ``Waves.render``.

    Args:
        computed_scene: what the waves were computed from. It says which there are, and in which
            order (``sources_by_wavelength``).
        scene: the present Scene, which says what colours they have. A new colour needs no
            Precompute, so it isn't in the computed Scene.
    """
    return LightColours(
        tuple(
            linear_light(light_colour(scene, wavelength))
            for wavelength in sources_by_wavelength(computed_scene)
        )
    )
