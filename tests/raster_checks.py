"""Helpers for the raster tests: run both rasterizers and check they agree (WP1.11).

``rasterize_checked`` is what the WP1.4 tests call in place of ``rasterize``, so every Scene they
build also checks the Numba kernel against the NumPy reference.
"""

import numpy as np

from wave_dojo.model import Scene
from wave_dojo.raster import RasterizedScene, rasterize, rasterize_reference


def differing_cells(fast: RasterizedScene, reference: RasterizedScene) -> int:
    """Number of padded cells [-] where any of the three fields differs, bit for bit."""
    differs = (
        (fast.coefficient.view(np.uint32) != reference.coefficient.view(np.uint32))
        | (fast.reflective_mask != reference.reflective_mask)
        | (fast.damping.view(np.uint32) != reference.damping.view(np.uint32))
    )
    return int(np.count_nonzero(differs))


def assert_identical(fast: RasterizedScene, reference: RasterizedScene) -> None:
    """The kernel's result equals the reference's: same arrays bit for bit, same overlaps."""
    assert fast.layout == reference.layout
    for name in ("coefficient", "reflective_mask", "damping"):
        fast_array = getattr(fast, name)
        reference_array = getattr(reference, name)
        assert fast_array.dtype == reference_array.dtype, name
        assert fast_array.shape == reference_array.shape, name
    assert differing_cells(fast, reference) == 0
    assert fast.overlaps == reference.overlaps
    assert fast.sponge_damping_max == reference.sponge_damping_max


def rasterize_checked(
    scene: Scene, sponge_damping_max: float | None = None, refractive_indices=None
) -> RasterizedScene:
    """``rasterize``, after checking that it matches ``rasterize_reference`` exactly."""
    fast = rasterize(scene, sponge_damping_max, refractive_indices)
    assert_identical(fast, rasterize_reference(scene, sponge_damping_max, refractive_indices))
    return fast
