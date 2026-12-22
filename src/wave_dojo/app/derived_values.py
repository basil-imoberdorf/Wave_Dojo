"""The derived values and warnings below the fields of the Properties panel (SPEC §3.3, §4.2, §6).

- **Scene and Simulation:** the grid, the cells per wavelength in the densest Material, what a
  Precompute costs (``estimates``), all its warnings, and every overlap.
- **An Optical Element:** its refractive index at the Design Wavelength, the cells per wavelength
  inside it with the warning if they are too few, and the overlaps it takes part in.
- **Where wavelengths differ:** a note, for the Scene, for a Source with another wavelength than the
  Design Wavelength, and for a transparent Optical Element, that glass treats all of them alike. For
  the Scene also which wavelength sets the cell size, and how long the Intensity view averages.

Overlaps are found by the rasterizer, so they come from the Precompute of the present Scene and are
missing until there is one.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from wave_dojo.app.conversions import cells_per_vacuum_wavelength
from wave_dojo.app.edits import NodeGroup, NodePath, node_at
from wave_dojo.app.estimates import (
    MINIMUM_CELLS_PER_WAVELENGTH,
    PrecomputeEstimate,
    cells_per_wavelength,
    gpu_memory_estimate,
    maximum_refractive_index,
    resolution_warning,
)
from wave_dojo.app.number_text import format_duration, format_memory, short_text
from wave_dojo.app.project_tree import placed_element_paths, tree_names
from wave_dojo.model import MaterialKind, OpticalAxis, Project, Scene, period
from wave_dojo.raster import Overlap, grid_layout
from wave_dojo.solver.scheme import intensity_time_constant

MICROMETRE = 1e-6  # [m]
FEMTOSECOND = 1e-15  # [s]


@dataclass(frozen=True, kw_only=True)
class DerivedValue:
    """One line: a label and a value that can't be edited."""

    label: str
    text: str
    tooltip: str = ""


@dataclass(frozen=True, kw_only=True)
class DerivedValues:
    values: tuple[DerivedValue, ...] = ()
    notes: tuple[str, ...] = ()  # what the user should know, though nothing is wrong
    warnings: tuple[str, ...] = ()


NOTHING = DerivedValues()


def derived_values(
    project: Project,
    path: NodePath | None,
    estimate: PrecomputeEstimate | str,
    overlaps: Sequence[Overlap] = (),
) -> DerivedValues:
    """What to show below the fields of a node.

    Args:
        project: the open Project.
        path: the selected node, or None.
        estimate: of the open Project, or a sentence that says why there is none.
        overlaps: of the present Scene, from its Precompute.
    """
    if path is None:
        return NOTHING
    if path.group in (NodeGroup.SCENE, NodeGroup.SIMULATION):
        return _of_the_simulation(project, estimate, overlap_texts(project, overlaps))
    node = node_at(project, path)
    if path.group is NodeGroup.OPTICAL_ELEMENTS and not isinstance(node, OpticalAxis):
        return _of_an_element(project, path, overlaps)
    if path.group is NodeGroup.SOURCES:
        design_wavelength = project.scene.design_wavelength  # [m]
        if node.emitted_wavelength(design_wavelength) != design_wavelength:
            return DerivedValues(notes=_dispersion_notes(project.scene))
    return NOTHING


def _dispersion_notes(scene: Scene) -> tuple[str, ...]:
    """That there is no dispersion, if it matters: one n for every wavelength (SPEC §3.2)."""
    if not scene.has_other_wavelengths:
        return ()
    wavelength = short_text(scene.design_wavelength / MICROMETRE)  # [µm]
    return (
        "The wavelengths in this Scene differ, but glass treats them all alike: it has the "
        f"refractive index of the Design Wavelength ({wavelength} µm) for every one. So a prism "
        "doesn't split colours, and a Lens focuses all of them at nearly the same place.",
    )


def _wavelength_values(project: Project) -> list[DerivedValue]:
    """What follows from wavelengths that differ: nothing if they don't."""
    scene = project.scene
    values = []
    shortest = scene.shortest_wavelength  # [m]
    if shortest != scene.design_wavelength:
        path = NodePath(NodeGroup.SOURCES, scene.source_wavelengths.index(shortest))
        values.append(
            DerivedValue(
                label="Shortest wavelength",
                text=f"{short_text(shortest / MICROMETRE)} µm ({tree_names(project)[path]})",
                tooltip="It sets the cell size, for the chosen cells per wavelength",
            )
        )
    design_period = period(scene.design_wavelength)  # [s]
    average = intensity_time_constant(scene.design_wavelength, scene.sources)  # [s]
    if average != intensity_time_constant(scene.design_wavelength):
        values.append(
            DerivedValue(
                label="Intensity averaged over",
                text=f"{short_text(average / design_period)} Periods "
                f"({short_text(average / FEMTOSECOND)} fs)",
                tooltip="Waves of different wavelengths beat: they grow and fade in turn.\n"
                "So the Intensity view averages over a longer time, to flicker less, and\n"
                "follows changes more slowly. With one wavelength it is 2 Periods.",
            )
        )
    return values


def overlap_texts(
    project: Project, overlaps: Sequence[Overlap], only: NodePath | None = None
) -> tuple[str, ...]:
    """A sentence for every overlap, or for those one element takes part in."""
    paths, names = placed_element_paths(project), tree_names(project)
    texts = []
    for overlap in overlaps:
        lower, upper = paths[overlap.lower_index], paths[overlap.upper_index]
        if only in (None, lower, upper):
            texts.append(
                f"{names[upper]} overlaps {names[lower]} and wins there, because it is lower in "
                "the Project tree."
            )
    return tuple(texts)


def _of_the_simulation(
    project: Project, estimate: PrecomputeEstimate | str, overlaps: tuple[str, ...]
) -> DerivedValues:
    scene = project.scene
    layout = grid_layout(scene)
    padded_x, padded_y = layout.padded_shape
    densest = maximum_refractive_index(scene)  # [-]
    values = [
        DerivedValue(
            label="Cell size",
            text=f"{short_text(scene.cell_size / MICROMETRE)} µm",
            tooltip="The shortest wavelength in use / cells per wavelength",
        ),
        *_wavelength_values(project),
        DerivedValue(
            label="Grid",
            text=f"{layout.visible_cells_x:,} × {layout.visible_cells_y:,} cells",
            tooltip=f"{padded_x:,} × {padded_y:,} cells with the hidden layers that absorb waves "
            "behind absorbing Edges",
        ),
        DerivedValue(
            label="Cells per wavelength in the densest Material",
            text=f"{cells_per_wavelength(scene):.1f} (n = {densest:.4g})",
            tooltip="Waves are shorter in a denser Material, by the factor n. "
            f"At least {MINIMUM_CELLS_PER_WAVELENGTH:.0f} are recommended.",
        ),
        DerivedValue(label="GPU memory", text=format_memory(gpu_memory_estimate(layout))),
    ]
    if isinstance(estimate, str):
        resolution = resolution_warning(scene)
        warnings = (estimate,) if resolution is None else (estimate, resolution)
        return DerivedValues(
            values=tuple(values), notes=_dispersion_notes(scene), warnings=(*warnings, *overlaps)
        )
    plan = estimate.checkpoint_plan
    unknown = "not measured yet"
    precompute_time, seek_time = estimate.precompute_time, estimate.longest_seek_time  # [s]
    values += [
        DerivedValue(
            label="Checkpoint memory",
            text=f"{format_memory(estimate.checkpoint_memory)} ({plan.checkpoint_count:,} "
            "Checkpoints)",
            tooltip="Main memory (RAM) for the saved states from which playback starts",
        ),
        DerivedValue(label="Time steps", text=f"{estimate.total_steps:,}"),
        DerivedValue(
            label="Precompute time",
            text=unknown
            if precompute_time is None
            else f"about {format_duration(precompute_time)}",
        ),
        DerivedValue(
            label="Longest seek",
            text=unknown if seek_time is None else f"up to {format_duration(seek_time)}",
            tooltip="How long it takes at most to jump to another moment",
        ),
    ]
    return DerivedValues(
        values=tuple(values),
        notes=_dispersion_notes(scene),
        warnings=(*estimate.warnings, *overlaps),
    )


def _of_an_element(project: Project, path: NodePath, overlaps: Sequence[Overlap]) -> DerivedValues:
    scene = project.scene
    material = node_at(project, path).material
    texts = overlap_texts(project, overlaps, only=path)
    if material.kind is not MaterialKind.TRANSPARENT:
        return DerivedValues(warnings=texts)
    index = material.refractive_index_at(scene.design_wavelength)  # [-]
    cells = cells_per_vacuum_wavelength(scene) / index  # [-]
    warning = resolution_warning(scene)
    if cells < MINIMUM_CELLS_PER_WAVELENGTH and warning is not None:
        texts = (warning, *texts)
    wavelength = short_text(scene.design_wavelength / MICROMETRE)  # [µm]
    values = (
        DerivedValue(
            label=f"n at {wavelength} µm",
            text=f"{index:.4f}",
            tooltip="Refractive index at the Design Wavelength",
        ),
        DerivedValue(
            label="Cells per wavelength inside",
            text=f"{cells:.1f}",
            tooltip="Counted at the shortest wavelength in use",
        ),
    )
    return DerivedValues(values=values, notes=_dispersion_notes(scene), warnings=texts)
