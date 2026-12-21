"""Scene → grid fields: the coefficient, reflective mask and damping arrays (SPEC §3.2, §3.4).

Every cell is sampled at 4 × 4 points. Each sample belongs to the last Optical Element in tree
order (``Scene.placed_optical_elements()``) that contains it, or to vacuum. From its samples a
cell gets:

- **Reflective** (staircase): when at least half of its samples are reflective.
- **Damping σ** (staircase): when the cell is not reflective and at least half of its samples are
  absorbing, σ is the mean σ of those samples; otherwise 0.
- **Coefficient c²/c₀² = 1/n²** (sub-cell smoothing): the mean of 1/n² over the cell's samples
  that are not reflective. Vacuum and absorbing samples count as n = 1. In a reflective cell the
  coefficient is 0, so ``reflective_mask == (coefficient == 0)`` always holds (n ≥ 1 elsewhere).

Then the Edges are applied: the outermost row of cells at a reflective Edge becomes reflective,
the fields are padded with a Sponge Layer at each absorbing Edge by copying the values at the
Edge outward, the Sponge Layer damping σ_max (d/W)² is added (d = distance from the cell centre
to the visible Scene, W = layer width), and the outermost row of each Sponge Layer is made
reflective. On a periodic axis nothing is added. The solver can therefore wrap every index
periodically: on a non-periodic axis the wrapped neighbour sits next to a reflective cell.

Overlaps: two elements overlap when at least one sample lies inside both. Each overlapping pair
is reported once, with the overlap area measured on the samples.
"""

import math
from dataclasses import dataclass

import numpy as np

from wave_dojo.model import EdgeKind, MaterialKind, Scene
from wave_dojo.raster.geometry import PlacedElement, contains, local_bounds
from wave_dojo.raster.layout import GridLayout, default_sponge_damping_max, grid_layout

SAMPLES_PER_CELL_AXIS = 4  # [-] sub-cell samples along each axis (SPEC §3.2)
STAIRCASE_COVERAGE = 0.5  # [-] fraction of a cell that must be covered to count as inside
_SAMPLES_PER_BLOCK = 4_000_000  # [-] bounds the memory of one block of samples (about 100 MB)
_BOUNDS_MARGIN_SAMPLES = 1  # [-] widens bounding boxes against rounding at their edges


@dataclass(frozen=True, kw_only=True)
class Overlap:
    """Two Optical Elements that cover a common area. ``upper_index`` comes later in the tree
    and wins there. Indices refer to ``Scene.placed_optical_elements()``."""

    lower_index: int
    upper_index: int
    area: float  # [m²] measured on the 4 × 4 sub-cell samples


@dataclass(frozen=True, kw_only=True, eq=False)
class RasterizedScene:
    """The grid fields of a Scene, all of shape ``layout.padded_shape``, indexed [ix, iy]."""

    layout: GridLayout
    coefficient: np.ndarray  # [-] float32, c²/c₀² = 1/n²; 0 in reflective cells
    reflective_mask: np.ndarray  # bool, True where u is held at 0
    damping: np.ndarray  # [1/s] float32, σ of absorbing Materials plus the Sponge Layer
    overlaps: tuple[Overlap, ...]
    sponge_damping_max: float  # [1/s] σ_max used for the Sponge Layer


@dataclass(frozen=True)
class _ElementSamples:
    """Where one element sits on the sample grid of the visible Scene."""

    element: PlacedElement
    first_sample_x: int  # [-] bounding box on the sample grid, inclusive
    last_sample_x: int  # [-]
    first_sample_y: int  # [-]
    last_sample_y: int  # [-]


def rasterize(scene: Scene, sponge_damping_max: float | None = None) -> RasterizedScene:
    """Rasterize a Scene onto its grid.

    Args:
        scene: the Scene, already validated by the model.
        sponge_damping_max: σ_max [1/s] of the Sponge Layer. None uses
            ``default_sponge_damping_max(scene.design_wavelength)``.
    """
    if sponge_damping_max is None:
        sponge_damping_max = default_sponge_damping_max(scene.design_wavelength)  # [1/s]
    layout = grid_layout(scene)
    coefficient, reflective_mask, damping, overlaps = _rasterize_visible(scene, layout)
    coefficient, reflective_mask, damping = _apply_edges(
        layout, coefficient, reflective_mask, damping, sponge_damping_max
    )
    return RasterizedScene(
        layout=layout,
        coefficient=coefficient,
        reflective_mask=reflective_mask,
        damping=damping,
        overlaps=overlaps,
        sponge_damping_max=sponge_damping_max,
    )


# ============================================
# VISIBLE SCENE
# Sample every block of cells, paint the samples in tree order, reduce to cell values
# ============================================


def _sample_coordinates(first_sample: int, last_sample: int, sample_spacing: float) -> np.ndarray:
    """Scene coordinates [m] of the samples first..last (inclusive) along one axis."""
    return (np.arange(first_sample, last_sample + 1) + 0.5) * sample_spacing


def _locate(element: PlacedElement, sample_spacing: float, samples_x: int, samples_y: int):
    """The element's bounding box on the sample grid, or None when it misses the visible Scene."""
    x_min, x_max, y_min, y_max = local_bounds(element)  # [m] local frame
    corners = [element.pose.to_scene(x, y) for x in (x_min, x_max) for y in (y_min, y_max)]
    scene_x = [x for x, _ in corners]  # [m]
    scene_y = [y for _, y in corners]  # [m]
    # sample s sits at (s + 0.5) * spacing
    first_x = math.ceil(min(scene_x) / sample_spacing - 0.5) - _BOUNDS_MARGIN_SAMPLES
    last_x = math.floor(max(scene_x) / sample_spacing - 0.5) + _BOUNDS_MARGIN_SAMPLES
    first_y = math.ceil(min(scene_y) / sample_spacing - 0.5) - _BOUNDS_MARGIN_SAMPLES
    last_y = math.floor(max(scene_y) / sample_spacing - 0.5) + _BOUNDS_MARGIN_SAMPLES
    first_x = max(first_x, 0)
    first_y = max(first_y, 0)
    last_x = min(last_x, samples_x - 1)
    last_y = min(last_y, samples_y - 1)
    if first_x > last_x or first_y > last_y:
        return None
    return _ElementSamples(element, first_x, last_x, first_y, last_y)


def _material_tables(elements, design_wavelength: float):
    """Per-sample lookup tables, indexed by owner: 0 is vacuum, k is element k − 1."""
    owner_count = len(elements) + 1
    inverse_index_squared = np.ones(owner_count, dtype=np.float32)  # [-] 1/n²
    is_reflective = np.zeros(owner_count, dtype=bool)
    is_absorbing = np.zeros(owner_count, dtype=bool)
    damping = np.zeros(owner_count, dtype=np.float32)  # [1/s]
    for owner, element in enumerate(elements, start=1):
        material = element.material
        match material.kind:
            case MaterialKind.TRANSPARENT:
                refractive_index = material.refractive_index_at(design_wavelength)  # [-]
                inverse_index_squared[owner] = 1.0 / refractive_index**2
            case MaterialKind.REFLECTIVE:
                is_reflective[owner] = True
                inverse_index_squared[owner] = 0.0  # excluded from the mean anyway
            case MaterialKind.ABSORBING:
                is_absorbing[owner] = True
                damping[owner] = material.damping
    return inverse_index_squared, is_reflective, is_absorbing, damping


def _rasterize_visible(scene: Scene, layout: GridLayout):
    cells_x = layout.visible_cells_x
    cells_y = layout.visible_cells_y
    per_axis = SAMPLES_PER_CELL_AXIS
    sample_spacing = layout.cell_size / per_axis  # [m]
    elements = scene.placed_optical_elements()

    coefficient = np.ones((cells_x, cells_y), dtype=np.float32)  # [-] vacuum
    reflective_mask = np.zeros((cells_x, cells_y), dtype=bool)
    damping = np.zeros((cells_x, cells_y), dtype=np.float32)  # [1/s]
    overlap_samples: dict[tuple[int, int], int] = {}

    located = [
        (owner, placement)
        for owner, element in enumerate(elements, start=1)
        if (placement := _locate(element, sample_spacing, cells_x * per_axis, cells_y * per_axis))
        is not None
    ]
    if not located:
        return coefficient, reflective_mask, damping, ()
    tables = _material_tables(elements, scene.design_wavelength)
    owner_dtype = np.min_scalar_type(len(elements))  # uint8 for up to 255 elements

    block_cells_x = max(1, _SAMPLES_PER_BLOCK // (per_axis * per_axis * cells_y))  # [-]
    for first_cell_x in range(0, cells_x, block_cells_x):
        last_cell_x = min(first_cell_x + block_cells_x, cells_x) - 1
        block_first_sample = first_cell_x * per_axis
        block_last_sample = (last_cell_x + 1) * per_axis - 1
        in_block = [
            (owner, placement)
            for owner, placement in located
            if placement.first_sample_x <= block_last_sample
            and placement.last_sample_x >= block_first_sample
        ]
        if not in_block:
            continue  # all vacuum, already set
        # only the rows of cells that some element reaches need sampling
        first_cell_y = min(p.first_sample_y for _, p in in_block) // per_axis
        last_cell_y = max(p.last_sample_y for _, p in in_block) // per_axis
        sample_origin_x = block_first_sample
        sample_origin_y = first_cell_y * per_axis
        block_samples_x = block_last_sample - block_first_sample + 1  # [-]
        block_samples_y = (last_cell_y - first_cell_y + 1) * per_axis  # [-]
        owner = np.zeros((block_samples_x, block_samples_y), dtype=owner_dtype)  # 0 = vacuum

        masks = []  # (owner, x slice, y slice, inside) of each element in this block
        for element_owner, placement in in_block:
            first_x = max(placement.first_sample_x, block_first_sample)
            last_x = min(placement.last_sample_x, block_last_sample)
            sample_x = _sample_coordinates(first_x, last_x, sample_spacing)[:, None]  # [m]
            sample_y = _sample_coordinates(
                placement.first_sample_y, placement.last_sample_y, sample_spacing
            )[None, :]  # [m]
            pose = placement.element.pose
            cos_angle = math.cos(pose.angle)
            sin_angle = math.sin(pose.angle)
            offset_x = sample_x - pose.x  # [m]
            offset_y = sample_y - pose.y  # [m]
            local_x = cos_angle * offset_x + sin_angle * offset_y  # [m] rotate by −angle
            local_y = -sin_angle * offset_x + cos_angle * offset_y  # [m]
            inside = contains(placement.element, local_x, local_y)
            slice_x = slice(first_x - sample_origin_x, last_x - sample_origin_x + 1)
            slice_y = slice(
                placement.first_sample_y - sample_origin_y,
                placement.last_sample_y - sample_origin_y + 1,
            )
            _record_overlaps(masks, element_owner, slice_x, slice_y, inside, overlap_samples)
            owner[slice_x, slice_y][inside] = element_owner  # later elements win
            masks.append((element_owner, slice_x, slice_y, inside))

        cells = (slice(first_cell_x, last_cell_x + 1), slice(first_cell_y, last_cell_y + 1))
        _reduce_to_cells(
            owner,
            tables,
            coefficient[cells],
            reflective_mask[cells],
            damping[cells],
        )

    sample_area = sample_spacing * sample_spacing  # [m²]
    overlaps = tuple(
        Overlap(lower_index=lower - 1, upper_index=upper - 1, area=count * sample_area)
        for (lower, upper), count in sorted(overlap_samples.items())
    )
    return coefficient, reflective_mask, damping, overlaps


def _reduce_to_cells(owner, tables, coefficient, reflective_mask, damping) -> None:
    """Turn the owners of a block's samples into cell values, written into the given views.

    Most cells lie wholly inside one owner and take its values directly. Only mixed cells, on
    the boundary of an element, are reduced sample by sample (module docstring).
    """
    inverse_index_squared_table, is_reflective_table, is_absorbing_table, damping_table = tables
    per_axis = SAMPLES_PER_CELL_AXIS
    staircase_samples = STAIRCASE_COVERAGE * per_axis * per_axis  # [-]
    # axes: (cell x, sample x, cell y, sample y)
    cell_view = owner.reshape(owner.shape[0] // per_axis, per_axis, owner.shape[1] // per_axis, -1)
    lowest_owner = cell_view.min(axis=(1, 3))
    highest_owner = cell_view.max(axis=(1, 3))

    coefficient[...] = inverse_index_squared_table[lowest_owner]  # 0 for a reflective owner
    reflective_mask[...] = is_reflective_table[lowest_owner]
    damping[...] = damping_table[lowest_owner]  # 0 unless absorbing

    mixed_x, mixed_y = np.nonzero(lowest_owner != highest_owner)
    if mixed_x.size == 0:
        return
    samples = cell_view[mixed_x, :, mixed_y, :]  # (mixed cells, 4, 4)
    reflective_count = is_reflective_table[samples].sum(axis=(1, 2))  # [-]
    absorbing_count = is_absorbing_table[samples].sum(axis=(1, 2))  # [-]
    damping_sum = damping_table[samples].sum(axis=(1, 2), dtype=np.float64)  # [1/s]
    inverse_index_squared_sum = inverse_index_squared_table[samples].sum(
        axis=(1, 2), dtype=np.float64
    )  # [-] reflective samples add 0
    is_reflective = reflective_count >= staircase_samples
    is_absorbing = ~is_reflective & (absorbing_count >= staircase_samples)
    open_count = per_axis * per_axis - reflective_count  # [-] samples that are not reflective
    with np.errstate(invalid="ignore", divide="ignore"):  # 0/0 only where replaced by 0
        coefficient[mixed_x, mixed_y] = np.where(
            is_reflective, 0.0, inverse_index_squared_sum / open_count
        )
        damping[mixed_x, mixed_y] = np.where(is_absorbing, damping_sum / absorbing_count, 0.0)
    reflective_mask[mixed_x, mixed_y] = is_reflective


def _record_overlaps(masks, upper_owner, slice_x, slice_y, inside, overlap_samples) -> None:
    """Count the samples that the new element shares with each earlier element in the block."""
    for lower_owner, lower_slice_x, lower_slice_y, lower_inside in masks:
        start_x = max(slice_x.start, lower_slice_x.start)
        stop_x = min(slice_x.stop, lower_slice_x.stop)
        start_y = max(slice_y.start, lower_slice_y.start)
        stop_y = min(slice_y.stop, lower_slice_y.stop)
        if start_x >= stop_x or start_y >= stop_y:
            continue
        shared = np.count_nonzero(
            inside[start_x - slice_x.start : stop_x - slice_x.start,
                   start_y - slice_y.start : stop_y - slice_y.start]
            & lower_inside[start_x - lower_slice_x.start : stop_x - lower_slice_x.start,
                           start_y - lower_slice_y.start : stop_y - lower_slice_y.start]
        )  # fmt: skip
        if shared:
            key = (lower_owner, upper_owner)
            overlap_samples[key] = overlap_samples.get(key, 0) + shared


# ============================================
# EDGES AND SPONGE LAYER
# ============================================


def _apply_edges(layout, coefficient, reflective_mask, damping, sponge_damping_max):
    edge_rows = _edge_rows(layout)

    # 1. a reflective Edge holds u = 0 on the outermost row of visible cells
    for axis, side, kind in edge_rows:
        if kind is EdgeKind.REFLECTIVE:
            _edge_row(reflective_mask, axis, side)[...] = True

    # 2. Sponge Layers: copy the values at the Edge outward
    padding = (
        (layout.sponge_cells_left, layout.sponge_cells_right),
        (layout.sponge_cells_bottom, layout.sponge_cells_top),
    )
    coefficient = np.pad(coefficient, padding, mode="edge")
    reflective_mask = np.pad(reflective_mask, padding, mode="edge")
    damping = np.pad(damping, padding, mode="edge")

    # 3. add σ_max (d/W)², with d the distance from the cell centre to the visible Scene. In a
    # corner d² is the sum of the squared depths along x and y.
    damping += (sponge_damping_max * _sponge_depth_squared(layout)).astype(np.float32)

    # 4. every Edge of a non-periodic axis ends in a reflective row: the outer end of its Sponge
    # Layer, or (already set in step 1) the Edge itself
    for axis, side, _ in edge_rows:
        _edge_row(reflective_mask, axis, side)[...] = True

    coefficient[reflective_mask] = 0.0
    damping[reflective_mask] = 0.0
    return coefficient, reflective_mask, damping


def _edge_rows(layout: GridLayout) -> list[tuple[int, int, EdgeKind]]:
    """(array axis, side: 0 = low or −1 = high, kind) of every Edge on a non-periodic axis."""
    rows = []
    if not layout.periodic_x:
        rows += [(0, 0, layout.sponge_cells_left), (0, -1, layout.sponge_cells_right)]
    if not layout.periodic_y:
        rows += [(1, 0, layout.sponge_cells_bottom), (1, -1, layout.sponge_cells_top)]
    return [
        (axis, side, EdgeKind.ABSORBING if sponge_cells else EdgeKind.REFLECTIVE)
        for axis, side, sponge_cells in rows
    ]


def _edge_row(array: np.ndarray, axis: int, side: int) -> np.ndarray:
    """View of the outermost row of cells on one side of an array."""
    return array[side, :] if axis == 0 else array[:, side]


def _relative_depth_squared(sponge_cells_low: int, visible_cells: int, sponge_cells_high: int):
    """(d / W)² [-] along one axis for every padded cell, 0 in the visible Scene."""
    index = np.arange(sponge_cells_low + visible_cells + sponge_cells_high, dtype=np.float64)
    depth_low = np.clip(sponge_cells_low - index - 0.5, 0.0, None)  # [cells]
    depth_high = np.clip(index + 0.5 - (sponge_cells_low + visible_cells), 0.0, None)  # [cells]
    width = max(sponge_cells_low, sponge_cells_high, 1)  # [cells] all Sponge Layers are as wide
    return ((depth_low + depth_high) / width) ** 2


def _sponge_depth_squared(layout: GridLayout) -> np.ndarray:
    """(d / W)² [-] for every padded cell, d being the distance to the visible Scene."""
    along_x = _relative_depth_squared(
        layout.sponge_cells_left, layout.visible_cells_x, layout.sponge_cells_right
    )
    along_y = _relative_depth_squared(
        layout.sponge_cells_bottom, layout.visible_cells_y, layout.sponge_cells_top
    )
    return along_x[:, None] + along_y[None, :]
