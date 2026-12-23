"""The runs of a Scene: one for every wavelength that its Sources emit (SPEC §3.2, *One n per
wavelength*; ADR 0008; WP4.4a).

In glass every wavelength has its own n, and a solver has one n per cell. So the Sources of each
wavelength get a run of their own, with the n of their light. Those of the same wavelength share
one, so they interfere. A ``SolverGroup`` computes the runs together and adds up their waves.
"""

import math
from dataclasses import dataclass

from wave_dojo.app.glass_on_grid import indices_on_grid
from wave_dojo.model import Scene, Source

# [-] relative. Wavelengths this close count as the same, because 550 * 1e-9 and 550e-9 can differ
# in the last bit, and such Sources have to interfere. Over a million Periods, the longest runs,
# their waves shift by only 0.006 rad
SAME_WAVELENGTH_TOLERANCE = 1e-9


@dataclass(frozen=True, kw_only=True)
class WavelengthRun:
    """What one solver computes: the light of one wavelength."""

    wavelength: float  # [m] in vacuum
    sources: tuple[Source, ...]  # those that are on and emit it, in tree order
    # [-] n′ of every element of ``scene.placed_optical_elements()``, for ``rasterize_several``
    refractive_indices: tuple[float, ...]


def wavelength_runs(scene: Scene) -> tuple[WavelengthRun, ...]:
    """One run for every wavelength that a Source of the Scene emits. Sources that are Switched off
    don't count. The longest wavelength comes first, whatever the order in the tree.

    Without any Source that is on, it is one run at the Design Wavelength without Sources, so that
    there is always a grid to show."""

    def same(first: float, second: float) -> bool:
        return math.isclose(first, second, rel_tol=SAME_WAVELENGTH_TOLERANCE)

    emitted = [
        (source.emitted_wavelength(scene.design_wavelength), source)
        for source in scene.enabled_sources
    ]
    sources_of: dict[float, list[Source]] = {}  # by wavelength [m], the longest first
    for wavelength in sorted({wavelength for wavelength, _ in emitted}, reverse=True):
        if not any(same(wavelength, longer) for longer in sources_of):
            sources_of[wavelength] = []
    for wavelength, source in emitted:
        run = next(longest for longest in sources_of if same(wavelength, longest))  # [m]
        sources_of[run].append(source)
    return tuple(
        WavelengthRun(
            wavelength=wavelength,
            sources=tuple(sources),
            refractive_indices=indices_on_grid(scene, wavelength),
        )
        for wavelength, sources in (sources_of or {scene.design_wavelength: []}).items()
    )
