"""Rasterization: turn a Scene into the grid fields the solver reads (SPEC §3.2, §3.4, §4).

Pure Python and NumPy, with no Taichi or Qt. ``rasterize(scene)`` returns, for the padded grid
(visible Scene plus Sponge Layers), the coefficient c²/c₀² = 1/n², the reflective mask and the
damping σ, plus the overlaps between Optical Elements. ``grid_layout(scene)`` gives the grid
size without rasterizing, for memory estimates.
"""

from wave_dojo.raster.layout import (
    SPONGE_WIDTH_IN_WAVELENGTHS,
    GridLayout,
    default_sponge_damping_max,
    grid_layout,
)
from wave_dojo.raster.rasterize import (
    SAMPLES_PER_CELL_AXIS,
    STAIRCASE_COVERAGE,
    Overlap,
    RasterizedScene,
    rasterize,
)

__all__ = [
    "SAMPLES_PER_CELL_AXIS",
    "SPONGE_WIDTH_IN_WAVELENGTHS",
    "STAIRCASE_COVERAGE",
    "GridLayout",
    "Overlap",
    "RasterizedScene",
    "default_sponge_damping_max",
    "grid_layout",
    "rasterize",
]
