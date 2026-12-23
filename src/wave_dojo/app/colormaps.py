"""Colormaps for the Field view and Intensity view, as RGBA lookup tables (SPEC §6).

A colormap is stored as evenly spaced RGB anchors and expanded by linear interpolation into a
table of ``TABLE_SIZE`` RGBA uint8 entries, which ``Solver.render`` indexes. The table size is
odd so that its centre entry sits exactly at the middle of the range: in the Field view, u = 0
then maps to the centre anchor, which is exactly black or white. Troughs are at the low end of
the table, crests at the high end.

Sources and licences:
- wildfire: slanCM (MATLAB File Exchange), anchors sampled from its reference bar, taken over
  from ``reference/wave_taichi.py``. Its licence is still to be checked (SPEC §9).
- Red-Black-Blue and Red-White-Blue: defined here, taken from nowhere, so no licence applies. Red
  and blue anchors at the same distance from the centre have the same CIELAB lightness, so a
  crest and a trough of the same height look equally strong.
- Icefire: Michael Waskom, seaborn 0.13.2 (``seaborn/cm.py``), BSD licence.
- Managua and Vanimo: Fabio Crameri, Scientific colour maps 8.0 (doi 10.5281/zenodo.8035877), MIT
  licence, from the package cmcrameri 1.9. Version 9.0 of 2026 has a duller Vanimo. Both are
  reversed here, so that crests have the warmer colour, as in all others.
- jet: the piecewise linear colormap known from MATLAB, computed from its corner points (each
  channel rises, stays at 1 and falls between multiples of 1/8). No data file was copied.
- magma, inferno, plasma, viridis: Nathaniel J. Smith, Stéfan van der Walt and (viridis) Eric
  Firing, the matplotlib colormaps, released under CC0 (public domain). Anchors sampled from the
  256-entry tables that pyqtgraph ships, whose file headers state the licence; expanding them
  again reproduces those tables within 1.5/255.

``colormap_licences.txt`` holds the texts of the MIT and BSD licences, which have to go along.

**Moved to black.** The centres of Icefire, Vanimo and Managua are not quite black: (31, 30, 30),
(26, 21, 19) and even a dark purple (87, 41, 72) of 255. A Scene at rest would be grey or purple. So
the colour of the centre is subtracted there, and less and less of it towards the ends, which stay
as they are: c'(t) = c(t) − (1 − |t|) c(0), with t from −1 to 1. The lightness still rises all the
way on both sides (tests). The anchors were sampled from the 256 entries before that.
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

# Diverging, black at the centre: troughs blue, crests red.
RED_BLACK_BLUE_ANCHORS = np.array(
    [[0.200, 0.550, 1.000], [0.000, 0.000, 0.000], [1.000, 0.300, 0.200]]
)

# Diverging, white at the centre: troughs blue, crests red, both darker toward the ends.
RED_WHITE_BLUE_ANCHORS = np.array(
    [
        [0.020, 0.186, 0.420], [0.160, 0.449, 0.860], [1.000, 1.000, 1.000],
        [0.850, 0.220, 0.180], [0.420, 0.000, 0.050],
    ]
)  # fmt: skip

# Dark blue, blue, cyan, green, yellow, red, dark red, with uneven brightness.
JET_ANCHORS = np.array(
    [
        [0.0, 0.0, 0.5], [0.0, 0.0, 1.0], [0.0, 0.5, 1.0],
        [0.0, 1.0, 1.0], [0.5, 1.0, 0.5], [1.0, 1.0, 0.0],
        [1.0, 0.5, 0.0], [1.0, 0.0, 0.0], [0.5, 0.0, 0.0],
    ]
)  # fmt: skip

# Diverging, black at the centre: troughs blue to pale green, crests red to pale orange.
ICEFIRE_ANCHORS = np.array(
    [
        [0.739, 0.904, 0.858], [0.693, 0.869, 0.843], [0.646, 0.835, 0.829],
        [0.598, 0.802, 0.816], [0.549, 0.769, 0.804], [0.499, 0.737, 0.794],
        [0.448, 0.706, 0.785], [0.396, 0.674, 0.779], [0.346, 0.642, 0.775],
        [0.301, 0.609, 0.771], [0.259, 0.575, 0.769], [0.223, 0.540, 0.767],
        [0.191, 0.505, 0.767], [0.168, 0.468, 0.767], [0.162, 0.429, 0.763],
        [0.173, 0.388, 0.750], [0.192, 0.348, 0.724], [0.207, 0.309, 0.686],
        [0.216, 0.272, 0.640], [0.216, 0.240, 0.582], [0.207, 0.213, 0.518],
        [0.191, 0.189, 0.454], [0.171, 0.165, 0.391], [0.149, 0.143, 0.332],
        [0.126, 0.121, 0.277], [0.103, 0.099, 0.226], [0.080, 0.079, 0.179],
        [0.059, 0.059, 0.136], [0.040, 0.041, 0.097], [0.025, 0.026, 0.064],
        [0.012, 0.014, 0.036], [0.004, 0.005, 0.015], [0.000, 0.000, 0.000],
        [0.018, 0.002, 0.004], [0.042, 0.006, 0.013], [0.070, 0.013, 0.025],
        [0.103, 0.023, 0.039], [0.139, 0.034, 0.057], [0.178, 0.046, 0.076],
        [0.220, 0.057, 0.096], [0.264, 0.069, 0.117], [0.310, 0.080, 0.137],
        [0.357, 0.090, 0.156], [0.407, 0.098, 0.173], [0.457, 0.105, 0.187],
        [0.508, 0.111, 0.197], [0.560, 0.117, 0.202], [0.609, 0.127, 0.200],
        [0.655, 0.145, 0.193], [0.699, 0.168, 0.184], [0.738, 0.197, 0.174],
        [0.774, 0.232, 0.166], [0.805, 0.272, 0.161], [0.834, 0.314, 0.160],
        [0.860, 0.358, 0.165], [0.881, 0.405, 0.181], [0.898, 0.454, 0.213],
        [0.912, 0.503, 0.258], [0.925, 0.551, 0.311], [0.938, 0.598, 0.369],
        [0.951, 0.645, 0.430], [0.963, 0.691, 0.491], [0.975, 0.738, 0.553],
        [0.987, 0.784, 0.614], [0.999, 0.831, 0.676],
    ]
)  # fmt: skip

# Diverging, black at the centre: troughs light blue, crests orange.
MANAGUA_ANCHORS = np.array(
    [
        [0.504, 0.907, 1.000], [0.483, 0.870, 0.972], [0.461, 0.834, 0.945],
        [0.440, 0.798, 0.918], [0.418, 0.762, 0.891], [0.397, 0.728, 0.864],
        [0.376, 0.693, 0.837], [0.355, 0.660, 0.810], [0.334, 0.627, 0.783],
        [0.313, 0.594, 0.756], [0.292, 0.562, 0.729], [0.271, 0.530, 0.702],
        [0.251, 0.499, 0.675], [0.230, 0.469, 0.647], [0.210, 0.439, 0.619],
        [0.191, 0.409, 0.591], [0.171, 0.380, 0.562], [0.153, 0.352, 0.532],
        [0.134, 0.323, 0.501], [0.116, 0.294, 0.469], [0.099, 0.266, 0.435],
        [0.083, 0.237, 0.400], [0.068, 0.209, 0.363], [0.054, 0.181, 0.326],
        [0.041, 0.154, 0.287], [0.030, 0.128, 0.248], [0.020, 0.103, 0.209],
        [0.012, 0.080, 0.170], [0.006, 0.059, 0.132], [0.001, 0.040, 0.096],
        [0.000, 0.024, 0.061], [0.000, 0.010, 0.029], [0.000, 0.000, 0.000],
        [0.025, 0.003, 0.000], [0.053, 0.009, 0.000], [0.082, 0.019, 0.000],
        [0.113, 0.031, 0.000], [0.146, 0.046, 0.000], [0.180, 0.063, 0.000],
        [0.215, 0.082, 0.001], [0.250, 0.103, 0.011], [0.286, 0.126, 0.022],
        [0.322, 0.150, 0.034], [0.357, 0.174, 0.047], [0.392, 0.200, 0.060],
        [0.426, 0.225, 0.075], [0.459, 0.251, 0.090], [0.491, 0.278, 0.105],
        [0.522, 0.304, 0.120], [0.553, 0.331, 0.136], [0.584, 0.359, 0.152],
        [0.614, 0.387, 0.169], [0.643, 0.415, 0.185], [0.673, 0.445, 0.202],
        [0.703, 0.475, 0.220], [0.732, 0.506, 0.237], [0.762, 0.537, 0.255],
        [0.791, 0.569, 0.273], [0.821, 0.602, 0.291], [0.850, 0.635, 0.309],
        [0.880, 0.669, 0.328], [0.910, 0.704, 0.346], [0.940, 0.739, 0.365],
        [0.970, 0.776, 0.385], [1.000, 0.813, 0.404],
    ]
)  # fmt: skip

# Diverging, black at the centre: troughs green, crests pink.
VANIMO_ANCHORS = np.array(
    [
        [0.745, 0.991, 0.647], [0.708, 0.946, 0.584], [0.672, 0.902, 0.523],
        [0.635, 0.858, 0.465], [0.600, 0.815, 0.412], [0.565, 0.773, 0.364],
        [0.531, 0.732, 0.322], [0.499, 0.693, 0.285], [0.468, 0.655, 0.253],
        [0.439, 0.619, 0.225], [0.412, 0.584, 0.202], [0.386, 0.551, 0.182],
        [0.361, 0.519, 0.165], [0.337, 0.489, 0.150], [0.314, 0.459, 0.137],
        [0.292, 0.430, 0.124], [0.269, 0.400, 0.112], [0.245, 0.369, 0.101],
        [0.222, 0.338, 0.089], [0.198, 0.306, 0.078], [0.174, 0.275, 0.067],
        [0.151, 0.243, 0.057], [0.128, 0.211, 0.047], [0.106, 0.180, 0.037],
        [0.085, 0.150, 0.029], [0.065, 0.122, 0.021], [0.048, 0.095, 0.014],
        [0.033, 0.072, 0.008], [0.021, 0.051, 0.002], [0.012, 0.034, 0.000],
        [0.005, 0.019, 0.000], [0.001, 0.009, 0.000], [0.000, 0.000, 0.000],
        [0.008, 0.000, 0.009], [0.019, 0.000, 0.021], [0.034, 0.002, 0.035],
        [0.054, 0.007, 0.053], [0.078, 0.013, 0.074], [0.107, 0.022, 0.100],
        [0.140, 0.032, 0.129], [0.178, 0.045, 0.161], [0.219, 0.059, 0.197],
        [0.263, 0.076, 0.234], [0.307, 0.094, 0.273], [0.352, 0.113, 0.313],
        [0.397, 0.134, 0.352], [0.441, 0.156, 0.391], [0.483, 0.180, 0.429],
        [0.524, 0.205, 0.466], [0.562, 0.231, 0.501], [0.598, 0.258, 0.535],
        [0.631, 0.286, 0.567], [0.663, 0.315, 0.598], [0.693, 0.346, 0.629],
        [0.722, 0.379, 0.659], [0.751, 0.414, 0.691], [0.779, 0.451, 0.722],
        [0.808, 0.490, 0.754], [0.835, 0.531, 0.786], [0.863, 0.573, 0.819],
        [0.891, 0.617, 0.853], [0.918, 0.662, 0.887], [0.945, 0.708, 0.921],
        [0.973, 0.755, 0.956], [1.000, 0.803, 0.992],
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

# Sequential, from black over red and orange to pale yellow.
INFERNO_ANCHORS = np.array(
    [
        [0.001, 0.000, 0.014], [0.006, 0.005, 0.038], [0.014, 0.011, 0.072],
        [0.026, 0.019, 0.106], [0.042, 0.028, 0.141], [0.061, 0.036, 0.177],
        [0.081, 0.043, 0.214], [0.104, 0.047, 0.252], [0.128, 0.047, 0.290],
        [0.155, 0.045, 0.324], [0.182, 0.040, 0.354], [0.210, 0.037, 0.378],
        [0.237, 0.037, 0.396], [0.263, 0.039, 0.409], [0.289, 0.045, 0.418],
        [0.315, 0.053, 0.425], [0.340, 0.062, 0.429], [0.365, 0.071, 0.432],
        [0.390, 0.080, 0.433], [0.414, 0.090, 0.433], [0.439, 0.099, 0.432],
        [0.464, 0.108, 0.429], [0.489, 0.116, 0.426], [0.514, 0.125, 0.421],
        [0.539, 0.134, 0.416], [0.563, 0.143, 0.409], [0.588, 0.152, 0.401],
        [0.613, 0.161, 0.392], [0.637, 0.170, 0.382], [0.662, 0.180, 0.371],
        [0.686, 0.191, 0.359], [0.710, 0.202, 0.346], [0.733, 0.214, 0.332],
        [0.756, 0.227, 0.317], [0.778, 0.241, 0.302], [0.799, 0.257, 0.285],
        [0.820, 0.273, 0.269], [0.839, 0.290, 0.251], [0.858, 0.309, 0.233],
        [0.875, 0.329, 0.215], [0.892, 0.350, 0.197], [0.907, 0.372, 0.178],
        [0.921, 0.395, 0.158], [0.934, 0.420, 0.139], [0.945, 0.445, 0.119],
        [0.955, 0.471, 0.098], [0.964, 0.497, 0.078], [0.971, 0.525, 0.057],
        [0.977, 0.553, 0.038], [0.982, 0.581, 0.026], [0.985, 0.610, 0.025],
        [0.987, 0.639, 0.036], [0.988, 0.669, 0.060], [0.987, 0.699, 0.089],
        [0.985, 0.730, 0.122], [0.981, 0.760, 0.158], [0.976, 0.791, 0.197],
        [0.970, 0.822, 0.240], [0.962, 0.852, 0.287], [0.955, 0.882, 0.339],
        [0.949, 0.911, 0.396], [0.946, 0.937, 0.459], [0.952, 0.961, 0.525],
        [0.966, 0.981, 0.587], [0.988, 0.998, 0.645],
    ]
)  # fmt: skip

# Sequential, from dark blue over purple and orange to yellow.
PLASMA_ANCHORS = np.array(
    [
        [0.050, 0.030, 0.528], [0.096, 0.025, 0.547], [0.132, 0.022, 0.563],
        [0.164, 0.020, 0.577], [0.193, 0.018, 0.590], [0.221, 0.017, 0.602],
        [0.247, 0.014, 0.613], [0.273, 0.012, 0.622], [0.299, 0.010, 0.631],
        [0.324, 0.007, 0.639], [0.349, 0.004, 0.646], [0.374, 0.002, 0.652],
        [0.398, 0.001, 0.656], [0.422, 0.001, 0.659], [0.446, 0.002, 0.660],
        [0.470, 0.005, 0.660], [0.493, 0.012, 0.658], [0.516, 0.021, 0.654],
        [0.539, 0.034, 0.649], [0.561, 0.050, 0.642], [0.583, 0.067, 0.634],
        [0.604, 0.084, 0.624], [0.624, 0.102, 0.612], [0.644, 0.119, 0.600],
        [0.663, 0.137, 0.587], [0.682, 0.155, 0.573], [0.700, 0.172, 0.559],
        [0.717, 0.190, 0.544], [0.734, 0.208, 0.530], [0.750, 0.225, 0.515],
        [0.766, 0.243, 0.500], [0.782, 0.260, 0.486], [0.796, 0.278, 0.471],
        [0.811, 0.296, 0.457], [0.825, 0.313, 0.443], [0.838, 0.331, 0.429],
        [0.851, 0.349, 0.416], [0.864, 0.367, 0.402], [0.877, 0.385, 0.389],
        [0.889, 0.404, 0.375], [0.900, 0.422, 0.362], [0.911, 0.441, 0.348],
        [0.922, 0.460, 0.335], [0.932, 0.479, 0.322], [0.941, 0.499, 0.308],
        [0.950, 0.519, 0.295], [0.958, 0.540, 0.281], [0.965, 0.561, 0.268],
        [0.972, 0.582, 0.254], [0.978, 0.603, 0.241], [0.983, 0.625, 0.227],
        [0.988, 0.648, 0.214], [0.991, 0.671, 0.201], [0.993, 0.694, 0.189],
        [0.994, 0.718, 0.177], [0.994, 0.742, 0.166], [0.993, 0.766, 0.157],
        [0.991, 0.791, 0.149], [0.988, 0.817, 0.144], [0.983, 0.842, 0.142],
        [0.976, 0.868, 0.143], [0.968, 0.895, 0.147], [0.959, 0.922, 0.152],
        [0.949, 0.949, 0.152], [0.940, 0.975, 0.131],
    ]
)  # fmt: skip

# Sequential, from dark purple over blue-green to yellow.
VIRIDIS_ANCHORS = np.array(
    [
        [0.267, 0.005, 0.329], [0.273, 0.025, 0.353], [0.277, 0.050, 0.376],
        [0.280, 0.073, 0.397], [0.282, 0.095, 0.417], [0.283, 0.115, 0.436],
        [0.283, 0.135, 0.453], [0.281, 0.155, 0.469], [0.279, 0.175, 0.483],
        [0.275, 0.194, 0.496], [0.271, 0.213, 0.507], [0.265, 0.232, 0.516],
        [0.259, 0.251, 0.524], [0.253, 0.269, 0.531], [0.245, 0.287, 0.537],
        [0.238, 0.304, 0.542], [0.230, 0.321, 0.545], [0.223, 0.338, 0.549],
        [0.215, 0.354, 0.551], [0.207, 0.371, 0.553], [0.200, 0.386, 0.555],
        [0.193, 0.402, 0.556], [0.186, 0.417, 0.557], [0.180, 0.432, 0.557],
        [0.173, 0.447, 0.558], [0.167, 0.462, 0.558], [0.161, 0.477, 0.558],
        [0.155, 0.492, 0.558], [0.150, 0.506, 0.557], [0.144, 0.521, 0.556],
        [0.138, 0.536, 0.555], [0.133, 0.550, 0.553], [0.128, 0.565, 0.551],
        [0.124, 0.580, 0.548], [0.121, 0.594, 0.544], [0.119, 0.609, 0.540],
        [0.120, 0.624, 0.534], [0.124, 0.638, 0.528], [0.131, 0.653, 0.521],
        [0.141, 0.667, 0.513], [0.155, 0.682, 0.503], [0.173, 0.696, 0.493],
        [0.193, 0.710, 0.481], [0.216, 0.723, 0.468], [0.241, 0.737, 0.455],
        [0.269, 0.750, 0.439], [0.299, 0.762, 0.423], [0.330, 0.775, 0.405],
        [0.363, 0.787, 0.387], [0.397, 0.798, 0.367], [0.433, 0.809, 0.345],
        [0.470, 0.819, 0.323], [0.508, 0.829, 0.299], [0.547, 0.838, 0.275],
        [0.587, 0.847, 0.249], [0.628, 0.855, 0.222], [0.669, 0.862, 0.195],
        [0.711, 0.869, 0.169], [0.753, 0.875, 0.143], [0.795, 0.881, 0.120],
        [0.836, 0.886, 0.102], [0.877, 0.891, 0.095], [0.917, 0.896, 0.101],
        [0.955, 0.901, 0.118], [0.993, 0.906, 0.144],
    ]
)  # fmt: skip

type Colormap = FieldColormap | IntensityColormap

_ANCHORS: dict[Colormap, np.ndarray] = {
    FieldColormap.RED_BLACK_BLUE: RED_BLACK_BLUE_ANCHORS,
    FieldColormap.RED_WHITE_BLUE: RED_WHITE_BLUE_ANCHORS,
    FieldColormap.WILDFIRE: WILDFIRE_ANCHORS,
    FieldColormap.ICEFIRE: ICEFIRE_ANCHORS,
    FieldColormap.MANAGUA: MANAGUA_ANCHORS,
    FieldColormap.VANIMO: VANIMO_ANCHORS,
    IntensityColormap.MAGMA: MAGMA_ANCHORS,
    IntensityColormap.JET: JET_ANCHORS,
    IntensityColormap.VIRIDIS: VIRIDIS_ANCHORS,
    IntensityColormap.INFERNO: INFERNO_ANCHORS,
    IntensityColormap.PLASMA: PLASMA_ANCHORS,
}

# How the interface writes them, in the order in which it offers them
COLORMAP_NAMES: dict[Colormap, str] = {
    FieldColormap.RED_BLACK_BLUE: "Red-Black-Blue",
    FieldColormap.RED_WHITE_BLUE: "Red-White-Blue",
    FieldColormap.WILDFIRE: "Wildfire",
    FieldColormap.ICEFIRE: "Icefire",
    FieldColormap.MANAGUA: "Managua",
    FieldColormap.VANIMO: "Vanimo",
    IntensityColormap.MAGMA: "Magma",
    IntensityColormap.JET: "Jet",
    IntensityColormap.VIRIDIS: "Viridis",
    IntensityColormap.INFERNO: "Inferno",
    IntensityColormap.PLASMA: "Plasma",
}

# What to choose each one for, in the tooltips of the dropdown
COLORMAP_DESCRIPTIONS: dict[Colormap, str] = {
    FieldColormap.RED_BLACK_BLUE: "Crests red, troughs blue, and black where nothing moves.",
    FieldColormap.RED_WHITE_BLUE: "Crests red, troughs blue, on white: good for prints and slides.",
    FieldColormap.WILDFIRE: "Crests red to yellow, troughs blue to green. Many colours show many "
    "heights, but with red-green colour blindness high crests and troughs look the same.",
    FieldColormap.ICEFIRE: "Crests red to pale orange, troughs blue to pale green. Many heights "
    "can be told apart.",
    FieldColormap.MANAGUA: "Crests orange, troughs light blue: bright, and as clear with "
    "red-green colour blindness.",
    FieldColormap.VANIMO: "Crests pink, troughs green, both very light at the ends.",
    IntensityColormap.MAGMA: "Black over purple to pale yellow. Its lightness rises evenly.",
    IntensityColormap.JET: "The rainbow. Its bright bands can look like steps that aren't there.",
    IntensityColormap.VIRIDIS: "Dark purple over green to yellow. Its lightness rises evenly.",
    IntensityColormap.INFERNO: "Black over red to pale yellow. Its lightness rises evenly.",
    IntensityColormap.PLASMA: "Dark blue over pink to yellow: colourful also where it is dark.",
}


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
    end of the display range, the last entry the high end."""
    table = expand_anchors(_ANCHORS[colormap])
    table.setflags(write=False)
    return table
