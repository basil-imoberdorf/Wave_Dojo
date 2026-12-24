"""The colormaps of both views (SPEC §6): their centre, their ends, and that they are the ones
they are named after. Pure Python: no GPU and no Qt.
"""

import importlib.util
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest

from wave_dojo.app import (
    COLORMAP_DESCRIPTIONS,
    COLORMAP_NAMES,
    TABLE_SIZE,
    colormap_table,
    is_coloured_light,
)
from wave_dojo.model import DisplaySettings, FieldColormap, IntensityColormap

# those that show crests and troughs, unlike Colours of light
DIVERGING = [one for one in FieldColormap if not is_coloured_light(one)]
CENTRE = TABLE_SIZE // 2  # [-] the table entry of u = 0
BLACK, WHITE = [0, 0, 0, 255], [255, 255, 255, 255]


def lightness(table: np.ndarray) -> np.ndarray:
    """CIELAB L* [-], 0 to 100, of sRGB uint8 colours."""
    srgb = table[:, :3] / 255.0
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ [0.2126, 0.7152, 0.0722]  # [-]
    return np.where(luminance > 0.008856, 116 * np.cbrt(luminance) - 16, 903.3 * luminance)


@pytest.mark.parametrize("colormap", [*FieldColormap, *IntensityColormap])
def test_every_colormap_has_a_name_and_an_opaque_read_only_table(colormap):
    assert COLORMAP_NAMES[colormap] and COLORMAP_DESCRIPTIONS[colormap].endswith(".")
    table = colormap_table(colormap)
    assert table.shape == (TABLE_SIZE, 4) and table.dtype == np.uint8
    assert np.all(table[:, 3] == 255)
    assert not table.flags.writeable


@pytest.mark.parametrize("colormap", DIVERGING)
def test_the_field_colormaps_show_zero_in_their_exact_centre_colour(colormap):
    centre = WHITE if colormap is FieldColormap.RED_WHITE_BLUE else BLACK
    table = colormap_table(colormap)
    assert np.array_equal(table[CENTRE], centre)
    assert np.count_nonzero(np.all(table == centre, axis=1)) == 1  # and nothing else in it


@pytest.mark.parametrize("colormap", DIVERGING)
def test_the_field_colormaps_are_equally_strong_on_both_sides(colormap):
    """The higher a crest or trough, the lighter it is (on white: the darker), and one is as light
    as the other. So nothing looks stronger than it is, also in a greyscale print."""
    values = lightness(colormap_table(colormap))
    assert np.abs(values - values[::-1]).max() < 6.0  # of 100
    direction = np.sign(values[-1] - values[CENTRE])
    for away_from_zero in (values[CENTRE:], values[CENTRE::-1]):
        steps = direction * np.diff(away_from_zero)
        assert steps.min() > -0.25  # rounding to uint8
        assert away_from_zero.size == CENTRE + 1


@pytest.mark.parametrize("colormap", [FieldColormap.ICEFIRE, FieldColormap.MANAGUA])
def test_crests_have_the_warmer_colour(colormap):
    table = colormap_table(colormap).astype(int)
    assert np.all(table[CENTRE + 8 :, 0] > table[CENTRE + 8 :, 2])  # more red than blue
    assert np.all(table[: CENTRE - 8, 2] > table[: CENTRE - 8, 0])


@pytest.mark.parametrize("colormap", [FieldColormap.RED_BLACK_BLUE, FieldColormap.RED_WHITE_BLUE])
def test_crests_are_red_and_troughs_blue_and_equally_strong(colormap):
    table = colormap_table(colormap).astype(int)
    red, blue = table[:, 0], table[:, 2]
    assert np.all(red[CENTRE + 1 :] > blue[CENTRE + 1 :])
    assert np.all(blue[:CENTRE] > red[:CENTRE])
    values = lightness(table)
    assert np.abs(values - values[::-1]).max() < 5.0
    away_from_zero = np.diff(values[CENTRE:])
    assert np.all(away_from_zero > 0) or np.all(away_from_zero < 0)


@pytest.mark.parametrize("name", ["magma", "viridis", "inferno", "plasma"])
def test_the_matplotlib_colormaps_match_the_tables_that_pyqtgraph_ships(name):
    # read as a file: importing pyqtgraph would start Qt
    package = Path(importlib.util.find_spec("pyqtgraph").origin).parent
    lines = (package / "colors/maps" / f"{name}.csv").read_text(encoding="utf-8").splitlines()
    assert "CC0" in " ".join(lines[:12])  # the licence named in colormaps.py
    shipped = np.array(
        [line.split(",") for line in lines if line.strip() and not line.startswith(";")],
        dtype=float,
    )
    assert shipped.shape == (256, 3)
    table = colormap_table(IntensityColormap(name))[:, :3]
    positions, ours = np.linspace(0, 1, 256), np.linspace(0, 1, TABLE_SIZE)
    for channel in range(3):
        expected = 255 * np.interp(ours, positions, shipped[:, channel])
        assert np.abs(table[:, channel] - expected).max() < 1.6
    assert np.all(np.diff(lightness(table)) >= -0.5)  # brightness rises evenly


def test_jet_is_piecewise_linear():
    table = colormap_table(IntensityColormap.JET)[:, :3]
    assert table[0].tolist() == [0, 0, 128] and table[-1].tolist() == [128, 0, 0]
    position = np.linspace(0, 1, TABLE_SIZE)  # [-]
    for channel, peak in enumerate((0.75, 0.5, 0.25)):
        expected = np.clip(1.5 - 4 * np.abs(position - peak), 0, 1)
        assert np.abs(table[:, channel] - 255 * expected).max() <= 1.0


def test_the_colour_bar_of_coloured_light_is_grey_and_even_in_light():
    for colormap in (FieldColormap.COLOURS_OF_LIGHT, IntensityColormap.COLOURS_OF_LIGHT):
        assert is_coloured_light(colormap)
        table = colormap_table(colormap)
        assert np.array_equal(table[0], BLACK) and np.array_equal(table[-1], WHITE)
        assert np.all(table[:, :3] == table[:, :1])
        assert table[CENTRE, 0] == 188  # half of the light, in sRGB
    assert sum(map(is_coloured_light, [*FieldColormap, *IntensityColormap])) == 2


def test_the_default_is_the_first_one_in_the_list():
    assert DisplaySettings().field_colormap is FieldColormap.RED_BLACK_BLUE
    assert next(iter(FieldColormap)) is FieldColormap.RED_BLACK_BLUE
    offered = [colormap for colormap in COLORMAP_NAMES if isinstance(colormap, FieldColormap)]
    assert offered == list(FieldColormap)


def test_the_licences_of_what_was_taken_over_go_along():
    text = files("wave_dojo.app").joinpath("colormap_licences.txt").read_text(encoding="utf-8")
    for words in ("MIT License", "Fabio Crameri", "Michael L. Waskom", "Redistributions of source"):
        assert words in text
