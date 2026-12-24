"""The derived values and warnings below the fields of the Properties panel (SPEC §3.3, §4.2, §6).

- **Scene and Simulation:** the grid, the cells per wavelength in the densest Material, what a
  Precompute costs (``estimates``), all its warnings, and every overlap.
- **An Optical Element:** its refractive index at the Design Wavelength, the Abbe number of a glass
  from the Material Library, the cells per wavelength inside it with the warning if they are too
  few, and the overlaps it takes part in. A note if a Custom n spreads colours more than any glass.
- **A Lens or Curved Mirror** also: its focal length, and how far its Focal points and its Expected
  focus are from it, with a note on what the latter assumes.
- **A Lens cemented to others:** those of the cemented group instead, with the names of its Lenses,
  as the marks in the views are the group's. Of the Lens alone only the focal length.
- **Where a flat mirror turns the light** to a Focal point: a note that says which one, as the
  distances count along the light then.
- **An Optical Axis:** the same of all its Lenses together, or that they are afocal, with the
  magnification, or why there is no such value.
- **Where several wavelengths are in use:** the Chromatic shift of a Lens, a cemented group or all
  Lenses on an axis, which is how far apart they focus the longest and the shortest.
- **A focused Gaussian Beam:** how far from the Source it should be brightest, for each wavelength.
- **A Source with the Spectrum:** a note with its wavelengths, and what they cost.
- **A Source whose colour doesn't count**, because the same wavelength has another one: a note.
- **A Diffraction grating:** its height, and the angle of every order for every wavelength in use,
  for light along its own axis and in vacuum. Warnings if there is none, or if the cells can't show
  its slits or bars.
- **Where wavelengths differ:** for the Scene which one sets the cell size, and that each is
  computed on its own. The cells per wavelength are those of the shortest, with the n of its light.
- **A glass without data at a wavelength in use:** a note which n it has there, for the Scene, the
  Optical Element and the Source.

Overlaps are those of the present Scene (``raster/overlaps.py``), whether or not it has been
Precomputed. The icons in the views show the same ones.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from wave_dojo.app.chromatic_shift import light_foci
from wave_dojo.app.contacts import LensGroup, cemented_group
from wave_dojo.app.conversions import (
    CELLS_PER_WAVELENGTH_WITH_SPECTRUM,
    cells_per_vacuum_wavelength,
)
from wave_dojo.app.diffraction_orders import MOST_ORDERS, angle_text, highest_order, order_angle
from wave_dojo.app.edits import NodeGroup, NodePath, node_at
from wave_dojo.app.estimates import (
    MINIMUM_CELLS_PER_WAVELENGTH,
    PrecomputeEstimate,
    cells_per_wavelength,
    gpu_memory_estimate,
    maximum_refractive_index,
    resolution_warning,
)
from wave_dojo.app.focal_points import (
    FocalPoint,
    focal_points,
    scene_focal_marks,
    selected_focal_marks,
    system_focal_points,
)
from wave_dojo.app.gpu_memory import CUDA_CONTEXT_MEMORY
from wave_dojo.app.light_colours import light_colour
from wave_dojo.app.number_text import (
    MICROMETRE,
    format_duration,
    format_memory,
    short_text,
    wavelengths_text,
)
from wave_dojo.app.project_tree import placed_element_paths, tree_names
from wave_dojo.app.ray_matrices import LensSystem, lens_system, other_elements
from wave_dojo.app.wavelength_runs import sources_by_wavelength
from wave_dojo.model import (
    MATERIAL_LIBRARY,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    GaussianBeam,
    Lens,
    LibraryMaterial,
    Material,
    MaterialKind,
    OpticalAxis,
    Project,
    Scene,
    Source,
)
from wave_dojo.raster import Overlap, OverlapPlace, grid_layout

FEWEST_CELLS_PER_BAR = 4  # [-] for the slits and the bars of a Diffraction grating
SMALLEST_REAL_ABBE_NUMBER = 20.0  # [-] about that of the densest flint glasses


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
    overlaps: Sequence[Overlap | OverlapPlace] = (),
) -> DerivedValues:
    """What to show below the fields of a node.

    Args:
        project: the open Project.
        path: the selected node, or None.
        estimate: of the open Project, or a sentence that says why there is none.
        overlaps: of the present Scene.
    """
    if path is None:
        return NOTHING
    if path.group in (NodeGroup.SCENE, NodeGroup.SIMULATION):
        return _of_the_simulation(project, estimate, overlap_texts(project, overlaps))
    node = node_at(project, path)
    if isinstance(node, OpticalAxis):
        return _of_an_axis(project, path)
    if path.group is NodeGroup.OPTICAL_ELEMENTS:
        return _of_an_element(project, path, overlaps)
    if path.group is NodeGroup.SOURCES:
        return _of_a_source(project.scene, node)
    return NOTHING


def _of_a_source(scene: Scene, source: Source) -> DerivedValues:
    if source.has_spectrum:
        wavelengths = [entry.wavelength for entry in scene.spectrum if entry.enabled]  # [m]
    else:
        wavelengths = [source.emitted_wavelength(scene.design_wavelength)]  # [m]
    values = ()
    if isinstance(source.shape, GaussianBeam) and math.isfinite(source.shape.focus_distance):
        values = tuple(
            DerivedValue(
                label="Expected peak"
                if len(wavelengths) == 1
                else f"Expected peak, {_length_text(wavelength)}",
                text=f"{_length_text(source.shape.expected_peak_distance(wavelength))} "
                "from the Source",
                tooltip="Where the beam should be brightest, if nothing is in its way.\n"
                "It lies short of the focus distance, because every beam spreads,\n"
                "a narrow one or one of a long wavelength more than others.",
            )
            for wavelength in wavelengths
        )
    notes = (
        *_spectrum_notes(source, wavelengths),
        *_colour_notes(scene, source),
        *_missing_data_notes(scene, _materials_in_use(scene), wavelengths),
    )
    return DerivedValues(values=values, notes=notes)


def _spectrum_notes(source: Source, wavelengths: Sequence[float]) -> tuple[str, ...]:
    """What a Source with the Spectrum emits [m], and what that costs."""
    if not source.has_spectrum:
        return ()
    if len(wavelengths) == 1:
        return (f"Only {_length_text(wavelengths[0])} of the Spectrum is switched on.",)
    return (
        f"It emits {wavelengths_text(wavelengths)} at once, each with the full amplitude. The "
        "list is in the properties of the Scene. Each wavelength is computed on its own, so they "
        f"take about {len(wavelengths)} times as long as one.",
    )


def _colour_notes(scene: Scene, source: Source) -> tuple[str, ...]:
    """That the colour picked for a Source doesn't count, if it doesn't."""
    if source.colour is None or light_colour(scene, source.wavelength) == source.colour:
        return ()
    return (
        "Light of this wavelength has another colour, picked in the Spectrum or for a Source "
        "higher in the Project tree. That one counts.",
    )


def _resolution_notes(scene: Scene) -> tuple[str, ...]:
    """That the grid is coarser than the Spectrum should have, if it is."""
    fewest = CELLS_PER_WAVELENGTH_WITH_SPECTRUM  # [-]
    if not scene.uses_spectrum or cells_per_vacuum_wavelength(scene) >= fewest:
        return ()
    return (
        f"A Source emits the Spectrum. With fewer than {fewest} cells per wavelength, glass bends "
        "the colours too differently.",
    )


def _materials_in_use(scene: Scene) -> list[Material]:
    """Those of all placed Optical Elements that aren't Switched off."""
    return [element.material for element in scene.placed_optical_elements() if element.enabled]


def _emitted_wavelengths(scene: Scene) -> list[float]:
    """The vacuum wavelengths [m] of everything that isn't Switched off."""
    return [
        source.emitted_wavelength(scene.design_wavelength)
        for source in scene.single_wavelength_sources
    ]


def _missing_data_notes(
    scene: Scene, materials: Iterable[Material], wavelengths: Iterable[float]
) -> tuple[str, ...]:
    """Which n a glass has for light [m] outside the range of its data (SPEC §3.2): one note for
    each glass and wavelength."""
    glasses = {
        material.name: material for material in materials if isinstance(material, LibraryMaterial)
    }
    notes = []
    for wavelength in dict.fromkeys(wavelengths):
        for name, glass in glasses.items():
            if glass.has_data_at(wavelength):
                continue
            entry = MATERIAL_LIBRARY[name]
            index = glass.refractive_index_at(scene.design_wavelength, wavelength)  # [-]
            shortest, longest = (
                short_text(end / MICROMETRE)
                for end in (entry.minimum_wavelength, entry.maximum_wavelength)
            )  # [µm]
            notes.append(
                f"The data of {name} reach from {shortest} to {longest} µm. For light of "
                f"{short_text(wavelength / MICROMETRE)} µm it has the n of the nearest end, "
                f"{index:.4f}."
            )
    return tuple(notes)


def _wavelength_values(project: Project) -> list[DerivedValue]:
    """What follows from wavelengths that differ: nothing if they don't."""
    scene = project.scene
    values = []
    shortest = scene.shortest_wavelength  # [m]
    if shortest != scene.design_wavelength:
        own = [source.wavelength for source in scene.sources]  # [m], or None, or the Spectrum
        origin = "the Spectrum"
        if shortest in own:
            origin = tree_names(project)[NodePath(NodeGroup.SOURCES, own.index(shortest))]
        values.append(
            DerivedValue(
                label="Shortest wavelength",
                text=f"{short_text(shortest / MICROMETRE)} µm ({origin})",
                tooltip="It sets the cell size, for the chosen cells per wavelength",
            )
        )
    return values


def overlap_texts(
    project: Project, overlaps: Sequence[Overlap | OverlapPlace], only: NodePath | None = None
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
    notes = (
        *_resolution_notes(scene),
        *_missing_data_notes(scene, _materials_in_use(scene), _emitted_wavelengths(scene)),
    )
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
            tooltip="Waves are shorter in a denser Material, by the factor n. Counted at the\n"
            "shortest wavelength in use, with n at this wavelength. "
            f"At least {MINIMUM_CELLS_PER_WAVELENGTH:.0f} are recommended.",
        ),
    ]
    if isinstance(estimate, str):
        grid_memory = gpu_memory_estimate(scene) + CUDA_CONTEXT_MEMORY  # [byte]
        values.append(
            DerivedValue(
                label="GPU memory",
                text=format_memory(grid_memory),
                tooltip="For the grid and for CUDA, without any Checkpoints",
            )
        )
        resolution = resolution_warning(scene)
        warnings = (estimate,) if resolution is None else (estimate, resolution)
        return DerivedValues(values=tuple(values), notes=notes, warnings=(*warnings, *overlaps))
    plan = estimate.checkpoint_plan
    unknown = "not measured yet"
    grids, separately = "the grid", ""
    if estimate.run_count > 1:
        grids = f"{estimate.run_count} grids, one per wavelength"
        separately = (
            f"Each of the {estimate.run_count} wavelengths is computed on its own, because glass\n"
            f"has another n for it. Together they take about {estimate.run_count} times as long."
        )
    precompute_time, seek_time = estimate.precompute_time, estimate.longest_seek_time  # [s]
    values += [
        DerivedValue(
            label="GPU memory",
            text=format_memory(estimate.total_gpu_memory),
            tooltip=f"In all: {format_memory(estimate.gpu_memory)} for {grids}, "
            f"{format_memory(estimate.checkpoint_memory)} for Checkpoints, and "
            f"{format_memory(CUDA_CONTEXT_MEMORY)} that CUDA takes for any Scene",
        ),
        DerivedValue(
            label="Checkpoint memory",
            text=f"{format_memory(estimate.checkpoint_memory)} ({plan.checkpoint_count:,} "
            "Checkpoints)",
            tooltip="The part of the GPU memory for the saved states from which playback starts",
        ),
        DerivedValue(label="Time steps", text=f"{estimate.total_steps:,}"),
        DerivedValue(
            label="Precompute time",
            text=unknown
            if precompute_time is None
            else f"about {format_duration(precompute_time)}",
            tooltip=separately,
        ),
        DerivedValue(
            label="Longest seek",
            text=unknown if seek_time is None else f"up to {format_duration(seek_time)}",
            tooltip="How long it takes at most to jump to another moment",
        ),
    ]
    return DerivedValues(
        values=tuple(values),
        notes=notes,
        warnings=(*estimate.warnings, *overlaps),
    )


def _of_an_element(
    project: Project, path: NodePath, overlaps: Sequence[Overlap | OverlapPlace]
) -> DerivedValues:
    scene = project.scene
    element = node_at(project, path)
    material = element.material
    texts = overlap_texts(project, overlaps, only=path)
    focus_values, focus_notes = (), ()
    group = None
    if path.is_attached:
        axis = node_at(project, replace(path, attached_index=None))
        group = cemented_group(axis, path.attached_index, scene.design_wavelength)
    if group is not None:
        focus_values, focus_notes = _focus_of_a_group(project, path, axis, group)
    elif isinstance(element, Lens | CurvedMirror):
        focus_values, focus_notes = _focus(element, scene.design_wavelength)
        focus_values += _chromatic_values(element, scene)
    elif isinstance(element.geometry, DiffractionGrating):
        focus_values, focus_notes, warnings = _of_a_grating(scene, element.geometry)
        if element.enabled:
            texts = (*warnings, *texts)
    if material.kind is not MaterialKind.TRANSPARENT:
        notes = (*focus_notes, *_reflection_notes(scene, path))
        return DerivedValues(values=focus_values, notes=notes, warnings=texts)
    index = material.refractive_index_at(scene.design_wavelength)  # [-]
    shortest = scene.shortest_wavelength  # [m]
    index_there = material.refractive_index_at(scene.design_wavelength, shortest)  # [-]
    cells = cells_per_vacuum_wavelength(scene) / index_there  # [-]
    warning = resolution_warning(scene)
    if element.enabled and cells < MINIMUM_CELLS_PER_WAVELENGTH and warning is not None:
        texts = (warning, *texts)
    wavelength = short_text(scene.design_wavelength / MICROMETRE)  # [µm]
    values = (
        DerivedValue(
            label=f"n at {wavelength} µm",
            text=f"{index:.4f}",
            tooltip="Refractive index at the Design Wavelength",
        ),
        *_abbe_values(material),
        DerivedValue(
            label="Cells per wavelength inside",
            text=f"{cells:.1f}",
            tooltip="Counted at the shortest wavelength in use, with n at this wavelength",
        ),
        *focus_values,
    )
    notes = (
        *focus_notes,
        *_reflection_notes(scene, path),
        *_abbe_notes(material),
        *_missing_data_notes(scene, [material], _emitted_wavelengths(scene)),
    )
    return DerivedValues(values=values, notes=notes, warnings=texts)


def _abbe_values(material: Material) -> tuple[DerivedValue, ...]:
    """The Abbe number of a glass from the Material Library. That of a Custom n is typed."""
    if not isinstance(material, LibraryMaterial):
        return ()
    return (
        DerivedValue(
            label="Abbe number",
            text=f"{material.abbe_number:.1f}",
            tooltip="How little n depends on the wavelength: the smaller, the more the glass\n"
            "spreads the colours. Real glasses have about 20 to 95.",
        ),
    )


def _abbe_notes(material: Material) -> tuple[str, ...]:
    """That a Custom n exaggerates, if it does."""
    if (
        not isinstance(material, CustomIndexMaterial)
        or material.abbe_number is None
        or material.abbe_number >= SMALLEST_REAL_ABBE_NUMBER
    ):
        return ()
    return (
        f"No real glass spreads the colours as much as an Abbe number of "
        f"{short_text(material.abbe_number)}. The smallest are about "
        f"{SMALLEST_REAL_ABBE_NUMBER:.0f}.",
    )


def _of_a_grating(
    scene: Scene, grating: DiffractionGrating
) -> tuple[tuple[DerivedValue, ...], tuple[str, ...], tuple[str, ...]]:
    """The values, notes and warnings of a Diffraction grating."""
    wavelengths = tuple(sources_by_wavelength(scene))  # [m] the longest first
    several = len(wavelengths) > 1
    highest = highest_order(grating.spacing, wavelengths[-1])  # the shortest has the most
    values = [
        DerivedValue(
            label="Total height",
            text=_length_text(grating.height),
            tooltip="Number of slits × spacing + the width of one bar",
        )
    ]
    for order in range(1, min(highest, MOST_ORDERS) + 1):
        values += [
            DerivedValue(
                label=f"Order ±{order}" + f", {_length_text(wavelength)}" * several,
                text=f"±{angle_text(order_angle(order, grating.spacing, wavelength))}",
                tooltip="Where this order leaves, measured from the grating's own axis:\n"
                "sin θ = order × wavelength / spacing. Order 0 goes straight on.",
            )
            for wavelength in wavelengths
            if order <= highest_order(grating.spacing, wavelength)
        ]
    if highest > MOST_ORDERS:
        values.append(
            DerivedValue(label="Higher orders", text=f"up to ±{highest}, neither listed nor drawn")
        )
    warnings = []
    not_split = [each for each in wavelengths if highest_order(grating.spacing, each) == 0]  # [m]
    if not_split:
        warnings.append(
            f"The spacing isn't larger than the wavelength ({wavelengths_text(not_split)}), so "
            "this light isn't split where it arrives along the grating's axis. It only goes "
            "straight on and back."
        )
    widths = {"slits": grating.slit_width, "bars": grating.bar_width}  # [m]
    cells = {name: width / scene.cell_size for name, width in widths.items()}  # [-]
    narrow = [name for name in cells if cells[name] < FEWEST_CELLS_PER_BAR * (1 - 1e-9)]
    if narrow:
        fewest = min(cells[name] for name in narrow)
        warnings.append(
            f"The {' and '.join(narrow)} are only {short_text(fewest)} cells wide. With fewer than "
            f"{FEWEST_CELLS_PER_BAR}, the grid can't show them well. Make them wider, or use more "
            "cells per wavelength."
        )
    note = (
        f"The angles, and the rays in the views, hold for light of {wavelengths_text(wavelengths)} "
        "that arrives along the grating's own axis, and in vacuum."
    )
    return tuple(values), (note,) if highest else (), tuple(warnings)


def _reflection_notes(scene: Scene, path: NodePath) -> tuple[str, ...]:
    """Which flat mirrors turn the light to the Focal points of a node, if any does."""
    marks = scene_focal_marks(scene) + selected_focal_marks(scene, path)
    mirrors = dict.fromkeys(
        mark.reflected_by for mark in marks if mark.path == path and mark.reflected_by
    )
    return tuple(
        f"The light is reflected by {names} on its way to a focal point, so the mark is where the "
        "light goes from there. The distance above counts along the light."
        for names in mirrors
    )


def _of_an_axis(project: Project, path: NodePath) -> DerivedValues:
    """The focal length and the Focal points of all Lenses on an Optical Axis together."""
    axis, wavelength = node_at(project, path), project.scene.design_wavelength  # [m]
    if not axis.entries:
        return NOTHING
    system = lens_system(axis, wavelength)
    if system is None or (system.group_count == 1 and system.is_afocal):
        if not axis.enabled:
            reason = "none, the Optical Axis is switched off"
        elif others := other_elements(axis):
            name = tree_names(project)[replace(path, attached_index=others[0])]
            reason = f"none, because {name} is not a Lens"
        elif system is None:
            reason = "none, no Lens on it is switched on"
        else:
            reason = "none, it doesn't focus"
        tooltip = "Calculated if all that is switched on along the axis are Lenses"
        return DerivedValues(
            values=(DerivedValue(label="Focal length", text=reason, tooltip=tooltip),)
        )
    if system.is_afocal:
        return DerivedValues(values=_afocal_values(system), notes=(_AXIS_NOTE,))
    notes = (_AXIS_NOTE, *_reflection_notes(project.scene, path))
    values = (*_system_values(system, "the axis"), *_chromatic_values(axis, project.scene))
    return DerivedValues(values=values, notes=notes)


def _system_values(system: LensSystem, where: str) -> tuple[DerivedValue, ...]:
    """The focal length and the Focal points of Lenses that aren't afocal. ``where`` says where
    they are, for the tooltip."""
    behind, before = system_focal_points(system)
    values = [
        DerivedValue(
            label="Focal length",
            text=_length_text(system.focal_length),
            tooltip=f"Of all Lenses on {where} together that are switched on, for rays close to\n"
            "the axis, at the Design Wavelength.\n"
            "Negative if light from far away spreads instead of meeting in a point.",
        )
    ]
    for point, side, words in (
        (behind, "front", ("behind the last vertex", "before the last vertex")),
        (before, "rear", ("before the first vertex", "behind the first vertex")),
    ):
        values.append(
            DerivedValue(
                label=f"Focal point, light from the {side}",
                text=_distance_texts(point, words)[0],
                tooltip="The crosshair: where rays close to the axis meet, or seem to come from\n"
                "(virtual). Measured on the axis, from the outermost surface where the light\n"
                "leaves the Lenses.",
            )
        )
    return tuple(values)


def _chromatic_values(
    node: Lens | CurvedMirror | OpticalAxis, scene: Scene, member: int | None = None
) -> tuple[DerivedValue, ...]:
    """The Chromatic shift, if more than one wavelength is in use and there is a Focal point. The
    arguments are those of ``light_foci``. One line, or one for each side that light can come from
    if they differ."""
    foci = light_foci(node, scene, member)
    if foci is None or len(foci.by_wavelength) == 1:
        return ()
    texts = {}
    for front, side in ((True, "front"), (False, "rear")):
        shift = foci.shift(front)  # [m]
        if shift is None:
            texts[side] = "none, not every wavelength is focused"
        elif foci.are_all_the_same:
            texts[side] = "none, n is the same for every wavelength"
        else:
            texts[side] = _length_text(shift)
    longest, shortest = map(_length_text, foci.outermost)
    tooltip = (
        f"How far apart light of {longest} and of {shortest} is focused, the longest and\n"
        "the shortest wavelength in use. Measured along the axis, for rays close to it.\n"
        "The small crosshairs show the focal point of each wavelength in its colour."
    )
    if texts["front"] == texts["rear"]:
        return (DerivedValue(label="Chromatic shift", text=texts["front"], tooltip=tooltip),)
    return tuple(
        DerivedValue(label=f"Chromatic shift, light from the {side}", text=text, tooltip=tooltip)
        for side, text in texts.items()
    )


def _focus_of_a_group(
    project: Project, path: NodePath, axis: OpticalAxis, group: LensGroup
) -> tuple[tuple[DerivedValue, ...], tuple[str, ...]]:
    """The values and the note of a Lens that is cemented to others: those of all together."""
    wavelength = project.scene.design_wavelength  # [m]
    names = tree_names(project)
    members = ", ".join(
        names[replace(path, attached_index=index)] for index in range(group.first, group.end)
    )
    system = lens_system(axis, wavelength, group.first, group.end)
    if system.is_afocal:  # said of a group only if it has no power at all
        values = (DerivedValue(label="Focal length", text="none, it doesn't focus"),)
    else:
        values = (
            *_system_values(system, "the group"),
            *_chromatic_values(axis, project.scene, path.attached_index),
        )
    alone = focal_points(axis.entries[path.attached_index].element, wavelength)
    return (
        DerivedValue(
            label="Cemented group",
            text=members,
            tooltip="These Lenses share their surfaces and act as one Lens. The values below\n"
            "and the marks in the views are those of all of them together.",
        ),
        *(replace(value, label=f"{value.label} (group)") for value in values),
        DerivedValue(
            label="Focal length of this Lens alone",
            text=_length_text(alone[0].focal_length) if alone else "none, it doesn't focus",
            tooltip="As if it stood in air, without the Lenses that it is cemented to",
        ),
    ), (
        "This Lens is cemented to others. The crosshairs in the views belong to the whole group, "
        "for rays close to the axis. There is no expected focus (dot) for a group.",
    )


_AXIS_NOTE = (
    "These values count only the Lenses on this Optical Axis, for rays close to it. Rays further "
    "out may meet elsewhere, which the waves show."
)


def _afocal_values(system: LensSystem) -> tuple[DerivedValue, ...]:
    """Of Lenses behind which parallel light is still parallel."""
    exactly = "" if not system.has_power else f"\nCalculated: {_length_text(system.focal_length)}."
    return (
        DerivedValue(
            label="Focal length",
            text="afocal",
            tooltip="Parallel light leaves the Lenses parallel, as from a telescope or a beam\n"
            "expander. If there is a focus at all, it is so far away that diffraction hides\n"
            f"it.{exactly}",
        ),
        DerivedValue(
            label="Magnification",
            text=f"{short_text(system.magnification)} ×",
            tooltip="A beam tilted by a small angle against the axis leaves at this many times\n"
            "that angle, and it leaves this many times narrower. Negative: the image is\n"
            "upside down. For light from the front.",
        ),
    )


def _length_text(length: float) -> str:
    """A length [m] for reading, in µm."""
    return f"{short_text(length / MICROMETRE)} µm"


def _distance_texts(point: FocalPoint, sides: tuple[str, str]) -> tuple[str, str]:
    """How far the Focal point and the Expected focus are from the element, in words.

    Args:
        sides: what to call the side where the light goes, and the other one."""
    ahead, back = sides
    if point.is_virtual:
        focal_point = f"{_length_text(-point.distance)} {back} (virtual)"
        return focal_point, "none, the light spreads"
    focal_point = f"{_length_text(point.distance)} {ahead}"
    if point.expected_distance is None:
        return focal_point, "none, too faint or right at the glass"
    return focal_point, f"{_length_text(point.expected_distance)} {ahead}"


def _focus(
    element: Lens | CurvedMirror, design_wavelength: float
) -> tuple[tuple[DerivedValue, ...], tuple[str, ...]]:
    """The values and notes about where an element focuses light."""
    points = focal_points(element, design_wavelength)
    if not points:
        return (DerivedValue(label="Focal length", text="none, it doesn't focus"),), ()
    values = [
        DerivedValue(
            label="Focal length",
            text=_length_text(points[0].focal_length),
            tooltip="For rays close to the axis, at the Design Wavelength.\n"
            "Negative if light from far away spreads instead of meeting in a point.",
        )
    ]
    for point in points:
        if isinstance(element, CurvedMirror):
            origin, sides = "", ("in front of the mirror", "behind its surface")
        elif point.from_front:
            origin, sides = ", light from the front", ("behind the rear", "before the rear")
        else:
            origin, sides = ", light from the rear", ("before the front", "behind the front")
        focal_point, expected = _distance_texts(point, sides)
        values += [
            DerivedValue(
                label=f"Focal point{origin}",
                text=focal_point,
                tooltip="The crosshair: where rays close to the axis meet, or seem to come from\n"
                "(virtual). Measured on the axis, from the surface where the light leaves.",
            ),
            DerivedValue(
                label=f"Expected focus{origin}",
                text=expected,
                tooltip="The dot: where the light should really be brightest. Rays far from the\n"
                "axis meet elsewhere, and a small aperture pulls the focus closer.\n"
                "Measured like the focal point.",
            ),
        ]
    if all(point.is_virtual for point in points):
        return tuple(values), ()
    note = (
        "The expected focus (the dot) is for a plane wave along the axis that fills the whole "
        "aperture, at the Design Wavelength. Light from a shorter or tilted Line Source, a "
        "Gaussian Beam or a Point Source is brightest somewhere else."
    )
    return tuple(values), (note,)
