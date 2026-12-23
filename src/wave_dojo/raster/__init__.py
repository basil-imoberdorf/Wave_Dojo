"""Rasterization: turn a Scene into the grid fields the solver reads (SPEC §3.2, §3.4, §4).

Python, NumPy and Numba (CPU only), with no Qt. ``rasterize(scene)`` returns, for the
padded grid (visible Scene plus Sponge Layers), the coefficient c²/c₀² = 1/n², the reflective
mask and the damping σ, plus the overlaps between Optical Elements. ``rasterize_reference`` gives
the same with NumPy only, for tests. ``rasterize_several`` does it for several wavelengths at
once, which have different n in the same elements. ``overlap_places(scene)`` finds the same overlaps
without rasterizing, and where they are. ``grid_layout(scene)`` gives the grid size without
rasterizing, for memory estimates.
"""

from wave_dojo.raster.layout import (
    SPONGE_WIDTH_IN_WAVELENGTHS,
    GridLayout,
    default_sponge_damping_max,
    grid_layout,
)
from wave_dojo.raster.overlaps import OverlapPlace, overlap_places
from wave_dojo.raster.rasterize import (
    SAMPLES_PER_CELL_AXIS,
    STAIRCASE_COVERAGE,
    Overlap,
    RasterizedScene,
    prepare_rasterizer,
    rasterize,
    rasterize_reference,
    rasterize_several,
)

__all__ = [
    "SAMPLES_PER_CELL_AXIS",
    "SPONGE_WIDTH_IN_WAVELENGTHS",
    "STAIRCASE_COVERAGE",
    "GridLayout",
    "Overlap",
    "OverlapPlace",
    "RasterizedScene",
    "default_sponge_damping_max",
    "grid_layout",
    "overlap_places",
    "prepare_rasterizer",
    "rasterize",
    "rasterize_reference",
    "rasterize_several",
]
