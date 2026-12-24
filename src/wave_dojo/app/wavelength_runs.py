"""The runs of a Scene: one for every wavelength that its Sources emit (SPEC §3.2, *One n per
wavelength*; ADR 0008; WP4.4a).

In glass every wavelength has its own n, and a solver has one n per cell. So the Sources of each
wavelength get a run of their own, with the n of their light. Those of the same wavelength share
one, so they interfere. A Source with the Spectrum is in the run of each of its wavelengths. A
``SolverGroup`` computes the runs together and adds up their waves.

To set up a Scene, ``rasterize_runs`` and then ``load_runs``. They are two steps, because a
Precompute can be cancelled in between. The calibration times the same two.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from wave_dojo.app.glass_on_grid import indices_on_grid
from wave_dojo.model import Scene, Source, are_same_wavelength
from wave_dojo.raster import RasterizedScene, rasterize_several
from wave_dojo.solver import Medium, SolverGroup


@dataclass(frozen=True, kw_only=True)
class WavelengthRun:
    """What one solver computes: the light of one wavelength."""

    wavelength: float  # [m] in vacuum
    sources: tuple[Source, ...]  # those that are on, as if they emitted only this, in tree order
    # [-] n′ of every element of ``scene.placed_optical_elements()``, for ``rasterize_several``
    refractive_indices: tuple[float, ...]


def sources_by_wavelength(scene: Scene) -> dict[float, tuple[Source, ...]]:
    """The Sources of every run by its vacuum wavelength [m], the longest wavelength first, whatever
    the order in the tree. What is Switched off doesn't count, neither a Source nor an entry of the
    Spectrum. One that emits the Spectrum counts as a Source for each of its wavelengths.

    Without any Source that is on, it is one run at the Design Wavelength without Sources, so that
    there is always a grid to show. ``estimates`` needs no more than this."""

    emitted = [
        (source.emitted_wavelength(scene.design_wavelength), source)
        for source in scene.single_wavelength_sources
    ]
    sources_of: dict[float, list[Source]] = {}  # by wavelength [m], the longest first
    for wavelength in sorted({wavelength for wavelength, _ in emitted}, reverse=True):
        if not any(are_same_wavelength(wavelength, longer) for longer in sources_of):
            sources_of[wavelength] = []
    for wavelength, source in emitted:
        run = next(one for one in sources_of if are_same_wavelength(wavelength, one))  # [m]
        sources_of[run].append(source)
    if not sources_of:
        return {scene.design_wavelength: ()}
    return {wavelength: tuple(sources) for wavelength, sources in sources_of.items()}


def has_several_wavelengths(scene: Scene) -> bool:
    """Whether more than one wavelength is in use, so that there is more than one run."""
    return len(sources_by_wavelength(scene)) > 1


def wavelength_runs(scene: Scene) -> tuple[WavelengthRun, ...]:
    """What the solvers of a ``SolverGroup`` compute: a run for each of ``sources_by_wavelength``,
    with every n at its wavelength."""
    return tuple(
        WavelengthRun(
            wavelength=wavelength,
            sources=sources,
            refractive_indices=indices_on_grid(scene, wavelength),
        )
        for wavelength, sources in sources_by_wavelength(scene).items()
    )


def rasterize_runs(scene: Scene) -> tuple[RasterizedScene, ...]:
    """The grid fields of every run, in the order of ``wavelength_runs``. They differ only in 1/n²,
    and all have the same overlaps."""
    return rasterize_several(scene, [run.refractive_indices for run in wavelength_runs(scene)])


def load_runs(group: SolverGroup, scene: Scene, rasterized: Sequence[RasterizedScene]) -> None:
    """Set up a solver for every run, at rest at step 0 (``SolverGroup.load``).

    Args:
        group: its solvers are used again, with their memory if the grid keeps its shape.
        scene: the Scene.
        rasterized: what ``rasterize_runs`` made of this Scene.
    """
    group.load(
        [Medium.from_rasterized(fields, scene.design_wavelength) for fields in rasterized],
        tuple(sources_by_wavelength(scene).values()),
        scene.design_wavelength,
    )
