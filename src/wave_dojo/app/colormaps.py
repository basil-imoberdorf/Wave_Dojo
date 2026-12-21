"""Colormaps for the Field view and Intensity view, as RGBA lookup tables (SPEC §6).

A colormap is stored as 65 evenly spaced RGB anchors and expanded by linear interpolation into a
table of ``TABLE_SIZE`` RGBA uint8 entries, which ``Solver.render`` indexes. The table size is
odd so that its centre entry sits exactly at the middle of the range: in the Field view, u = 0
then maps to the wildfire anchor at the centre, which is exactly black.

Available in WP1.10: wildfire (Field view) and magma (Intensity view). The other colormaps in
``FieldColormap`` and ``IntensityColormap`` follow in M2.

Sources:
- wildfire: slanCM (MATLAB File Exchange), anchors sampled from its reference bar, taken over
  from ``reference/wave_taichi.py``. Its licence is still to be checked (SPEC §9).
- magma: Nathaniel J. Smith and Stéfan van der Walt, the matplotlib colormaps, released under
  CC0 (public domain). Anchors sampled from the 256-entry table pyqtgraph ships; expanding them
  again reproduces that table within 1/255.
"""

from functools import cache

import numpy as np

from wave_dojo.model import FieldColormap, IntensityColormap

TABLE_SIZE = 257  # [-] entries per lookup table; odd, so the centre entry is the exact middle

# Diverging, black at the centre anchor (32): troughs green, u = 0 black, crests yellow.
WILDFIRE_ANCHORS = np.array(
    [
        [0.569, 0.992, 0.149], [0.498, 0.961, 0.247], [0.431, 0.929, 0.306],
        [0.373, 0.894, 0.353], [0.318, 0.859, 0.392], [0.275, 0.824, 0.424],
        [0.235, 0.788, 0.451], [0.204, 0.753, 0.471], [0.178, 0.719, 0.486],
        [0.157, 0.684, 0.498], [0.146, 0.648, 0.505], [0.134, 0.612, 0.509],
        [0.125, 0.577, 0.510], [0.114, 0.545, 0.510], [0.106, 0.513, 0.506],
        [0.094, 0.482, 0.502], [0.081, 0.450, 0.501], [0.069, 0.421, 0.497],
        [0.057, 0.389, 0.490], [0.051, 0.353, 0.486], [0.057, 0.323, 0.482],
        [0.075, 0.288, 0.478], [0.101, 0.252, 0.467], [0.125, 0.216, 0.443],
        [0.141, 0.184, 0.396], [0.137, 0.157, 0.337], [0.125, 0.133, 0.274],
        [0.106, 0.106, 0.215], [0.086, 0.082, 0.160], [0.059, 0.055, 0.110],
        [0.031, 0.031, 0.059], [0.012, 0.008, 0.016], [0.000, 0.000, 0.000],
        [0.008, 0.004, 0.008], [0.043, 0.020, 0.035], [0.086, 0.035, 0.075],
        [0.129, 0.051, 0.110], [0.176, 0.066, 0.149], [0.219, 0.078, 0.184],
        [0.271, 0.082, 0.216], [0.318, 0.082, 0.247], [0.369, 0.078, 0.275],
        [0.417, 0.071, 0.294], [0.468, 0.063, 0.302], [0.517, 0.063, 0.302],
        [0.563, 0.077, 0.296], [0.605, 0.104, 0.284], [0.643, 0.135, 0.272],
        [0.676, 0.171, 0.256], [0.709, 0.203, 0.240], [0.741, 0.242, 0.224],
        [0.769, 0.278, 0.208], [0.797, 0.314, 0.196], [0.825, 0.351, 0.180],
        [0.848, 0.393, 0.164], [0.872, 0.434, 0.144], [0.896, 0.476, 0.128],
        [0.916, 0.519, 0.108], [0.929, 0.561, 0.090], [0.945, 0.604, 0.075],
        [0.961, 0.651, 0.063], [0.973, 0.698, 0.059], [0.980, 0.749, 0.067],
        [0.984, 0.800, 0.086], [0.988, 0.847, 0.094],
    ]
)  # fmt: skip

# Sequential, brightness rising evenly from black to pale yellow.
MAGMA_ANCHORS = np.array(
    [
        [0.000, 0.000, 0.016], [0.008, 0.004, 0.035], [0.012, 0.012, 0.070],
        [0.024, 0.020, 0.102], [0.039, 0.031, 0.133], [0.055, 0.043, 0.168],
        [0.074, 0.051, 0.203], [0.093, 0.059, 0.238], [0.113, 0.066, 0.277],
        [0.133, 0.067, 0.313], [0.160, 0.067, 0.352], [0.183, 0.067, 0.387],
        [0.210, 0.063, 0.418], [0.238, 0.059, 0.442], [0.265, 0.059, 0.462],
        [0.289, 0.063, 0.474], [0.316, 0.071, 0.485], [0.340, 0.081, 0.493],
        [0.364, 0.089, 0.498], [0.390, 0.101, 0.502], [0.413, 0.110, 0.506],
        [0.437, 0.120, 0.506], [0.461, 0.129, 0.506], [0.485, 0.137, 0.510],
        [0.511, 0.148, 0.506], [0.536, 0.155, 0.506], [0.562, 0.165, 0.506],
        [0.585, 0.173, 0.502], [0.610, 0.180, 0.498], [0.636, 0.188, 0.494],
        [0.663, 0.198, 0.490], [0.686, 0.206, 0.482], [0.714, 0.214, 0.476],
        [0.739, 0.224, 0.469], [0.764, 0.233, 0.459], [0.788, 0.243, 0.449],
        [0.813, 0.253, 0.438], [0.837, 0.268, 0.426], [0.860, 0.280, 0.414],
        [0.881, 0.300, 0.402], [0.901, 0.317, 0.391], [0.919, 0.339, 0.379],
        [0.935, 0.360, 0.369], [0.949, 0.387, 0.363], [0.958, 0.414, 0.361],
        [0.969, 0.442, 0.361], [0.976, 0.472, 0.365], [0.980, 0.500, 0.370],
        [0.985, 0.531, 0.380], [0.988, 0.559, 0.393], [0.992, 0.590, 0.409],
        [0.996, 0.617, 0.424], [0.996, 0.649, 0.444], [0.996, 0.676, 0.463],
        [0.996, 0.707, 0.483], [0.996, 0.734, 0.506], [0.996, 0.762, 0.530],
        [0.996, 0.793, 0.554], [0.996, 0.820, 0.581], [0.996, 0.848, 0.605],
        [0.992, 0.879, 0.632], [0.992, 0.906, 0.663], [0.988, 0.934, 0.690],
        [0.988, 0.965, 0.722], [0.988, 0.992, 0.749],
    ]
)  # fmt: skip

_ANCHORS = {
    FieldColormap.WILDFIRE: WILDFIRE_ANCHORS,
    IntensityColormap.MAGMA: MAGMA_ANCHORS,
}

type Colormap = FieldColormap | IntensityColormap


def available_colormaps() -> tuple[Colormap, ...]:
    """The colormaps ``colormap_table`` can build."""
    return tuple(_ANCHORS)


def expand_anchors(anchors: np.ndarray, size: int = TABLE_SIZE) -> np.ndarray:
    """A (size, 4) RGBA uint8 table, interpolated linearly between evenly spaced RGB anchors in
    [0, 1], fully opaque."""
    anchor_positions = np.linspace(0.0, 1.0, len(anchors))  # [-]
    table_positions = np.linspace(0.0, 1.0, size)  # [-]
    table = np.full((size, 4), 255, dtype=np.uint8)
    for channel in range(3):
        values = np.interp(table_positions, anchor_positions, anchors[:, channel])
        table[:, channel] = np.round(values * 255.0).astype(np.uint8)
    return table


@cache
def colormap_table(colormap: Colormap) -> np.ndarray:
    """The read-only (TABLE_SIZE, 4) RGBA uint8 lookup table of a colormap. Entry 0 is the low
    end of the display range, the last entry the high end.

    Raises NotImplementedError for colormaps that come with M2.
    """
    if colormap not in _ANCHORS:
        raise NotImplementedError(
            f"colormap {str(colormap)!r} is not available yet (M2); available: "
            f"{', '.join(str(name) for name in _ANCHORS)}"
        )
    table = expand_anchors(_ANCHORS[colormap])
    table.setflags(write=False)
    return table
