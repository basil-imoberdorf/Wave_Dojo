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

**Which n** the elements have is up to the caller (``refractive_indices``). A Precompute hands over
the ones corrected for the grid (``app.glass_on_grid``), which only the solver's scheme knows how to
calculate. Without the argument it is the true n at the Design Wavelength.

**Several wavelengths** (``rasterize_several``, WP4.4a) have different n in the same elements. Which
element a sample belongs to is the same for all of them, so one pass over the cells gives a
coefficient for each. Everything else exists once, and the results share it.

Then the Edges are applied: the outermost row of cells at a reflective Edge becomes reflective,
the fields are padded with a Sponge Layer at each absorbing Edge by copying the values at the
Edge outward, and the outermost row of each Sponge Layer is made reflective. The Sponge Layer
damping σ_max (d/W)² (d = distance from the cell centre to the visible Scene, W = layer width)
is not added to the damping array: d² is a sum of one term per axis, so it is returned as two
profiles, one value per column and one per row (``RasterizedScene.sponge_damping``), which the
solver adds itself (WP1.13). ``RasterizedScene.total_damping`` gives the sum. On a periodic
axis nothing is added. The solver can therefore wrap every index periodically: on a
non-periodic axis the wrapped neighbour sits next to a reflective cell.

Overlaps: two elements overlap when at least one sample lies inside both. Each overlapping pair
is reported once, with the overlap area measured on the samples.

**Cemented elements** (``Scene.cemented_pairs``) have one surface in common, and there the test of
the front element decides for both (``geometry.cemented_contains``). So every sample beside the
surface belongs to exactly one of them. Otherwise rounding would decide twice for samples that lie
on it, as whole columns do with a flat surface. That made a false overlap, or a film of vacuum a
quarter of a cell thick, which reflects light (WP3.12). A Gap that counts as none does the same.

Two implementations give the same result (WP1.11):
- ``rasterize`` samples the visible Scene with a Numba kernel (``sampling_kernel.py``), all CPU
  cores, one fused pass per cell. Only cells in the boundary band, which an element's boundary
  may cross (``_boundary_band``), get their 16 samples. Every other cell is uniform, and one of
  its samples gives exactly the same values and overlap counts. Numba is imported on the first
  call (``prepare_rasterizer`` does it ahead).
- ``rasterize_reference`` does it with NumPy arrays, block by block. It is the reference the
  tests check the kernel against, one list of n at a time.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from wave_dojo.model import (
    BasicShape,
    Circle,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    EdgeKind,
    Edges,
    Ellipse,
    Lens,
    MaterialKind,
    Polygon,
    Pose,
    Rectangle,
    Scene,
)
from wave_dojo.raster.geometry import (
    PlacedElement,
    boundary_points,
    cemented_contains,
    contains,
    local_bounds,
)
from wave_dojo.raster.layout import GridLayout, default_sponge_damping_max, grid_layout

SAMPLES_PER_CELL_AXIS = 4  # [-] sub-cell samples along each axis (SPEC §3.2)
STAIRCASE_COVERAGE = 0.5  # [-] fraction of a cell that must be covered to count as inside
_SAMPLES_PER_BLOCK = 4_000_000  # [-] bounds the memory of one block of samples (about 100 MB)
_BOUNDS_MARGIN_SAMPLES = 1  # [-] widens bounding boxes against rounding at their edges
BOUNDARY_POINT_SPACING = 0.5  # [cells] largest distance between boundary points (_boundary_band)
# [-] marking a point with its neighbours takes as long (0.16 µs) as widening this many cells
CELLS_WIDENED_PER_POINT = 100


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
    damping: np.ndarray  # [1/s] float32, σ of absorbing Materials (copied into Sponge Layers)
    # [1/s] float32, the Sponge Layer's σ per column ix and per row iy: cell (ix, iy) adds both
    sponge_damping: tuple[np.ndarray, np.ndarray]
    overlaps: tuple[Overlap, ...]
    sponge_damping_max: float  # [1/s] σ_max used for the Sponge Layer

    def total_damping(self) -> np.ndarray:
        """σ [1/s] per cell, float32: the absorbing Materials plus the Sponge Layer, 0 in
        reflective cells. For tests and inspection; the solver adds the parts itself."""
        sponge_x, sponge_y = self.sponge_damping
        total = self.damping + (sponge_x[:, None] + sponge_y[None, :])  # [1/s]
        total[self.reflective_mask] = 0.0
        return total


@dataclass(frozen=True)
class _ElementSamples:
    """Where one element sits on the sample grid of the visible Scene."""

    element: PlacedElement
    first_sample_x: int  # [-] bounding box on the sample grid, inclusive
    last_sample_x: int  # [-]
    first_sample_y: int  # [-]
    last_sample_y: int  # [-]


def rasterize(
    scene: Scene,
    sponge_damping_max: float | None = None,
    refractive_indices: Sequence[float] | None = None,
) -> RasterizedScene:
    """Rasterize a Scene onto its grid, with the Numba kernel.

    Args:
        scene: the Scene, already validated by the model.
        sponge_damping_max: σ_max [1/s] of the Sponge Layer. None uses
            ``default_sponge_damping_max(scene.design_wavelength)``.
        refractive_indices: n [-] ≥ 1 of every element of ``scene.placed_optical_elements()``, of
            which only those of transparent ones count. None: the true n at the Design
            Wavelength.
    """
    return rasterize_several(scene, (refractive_indices,), sponge_damping_max)[0]


def rasterize_several(
    scene: Scene,
    index_lists: Sequence[Sequence[float] | None],
    sponge_damping_max: float | None = None,
) -> tuple[RasterizedScene, ...]:
    """Rasterize a Scene once for each of several lists of n, in a single pass (module docstring).

    Each result has the same bits as ``rasterize`` with its list. They differ only in the
    coefficient, and share all other arrays.

    Args:
        index_lists: at least one. Each is what ``rasterize`` takes as ``refractive_indices``.
        scene, sponge_damping_max: as for ``rasterize``.
    """
    return _rasterize(scene, sponge_damping_max, index_lists, _rasterize_visible)


def rasterize_reference(
    scene: Scene,
    sponge_damping_max: float | None = None,
    refractive_indices: Sequence[float] | None = None,
) -> RasterizedScene:
    """Rasterize a Scene onto its grid with NumPy only: the reference for ``rasterize``.

    Same arguments and result as ``rasterize``, several times slower.
    """
    index_lists = (refractive_indices,)
    return _rasterize(scene, sponge_damping_max, index_lists, _rasterize_visible_reference)[0]


def prepare_rasterizer() -> None:
    """Import Numba and load the compiled kernel, so that the next ``rasterize`` is fast.

    The first ``rasterize`` in a process otherwise takes about 0.5 s longer (importing Numba,
    loading the kernel from Numba's disk cache), during which it holds the GIL. On the first
    run on a machine, or after the kernel's source changed, the kernel is compiled instead:
    about 4 s. Call this where a pause is harmless, such as when the worker starts.
    """
    tiny = Scene(
        width=8e-6,
        height=8e-6,
        cell_size=1e-6,
        design_wavelength=10e-6,
        edges=Edges(periodic_x=True, periodic_y=True),
        optical_elements=[
            BasicShape(
                pose=Pose(x=4e-6, y=4e-6),
                geometry=Circle(radius=2e-6),
                material=CustomIndexMaterial(refractive_index=1.5),
            )
        ],
    )
    rasterize(tiny)


def _rasterize(
    scene: Scene,
    sponge_damping_max: float | None,
    index_lists: Sequence[Sequence[float] | None],
    rasterize_visible,
) -> tuple[RasterizedScene, ...]:
    if not index_lists:
        raise ValueError("rasterizing needs at least one list of refractive indices")
    if sponge_damping_max is None:
        sponge_damping_max = default_sponge_damping_max(scene.design_wavelength)  # [1/s]
    layout = grid_layout(scene)
    tables = _material_tables(scene, index_lists)
    coefficients, reflective_mask, damping, overlaps = rasterize_visible(scene, layout, tables)
    coefficients, reflective_mask, damping, sponge_damping = _apply_edges(
        layout, coefficients, reflective_mask, damping, sponge_damping_max
    )
    return tuple(
        RasterizedScene(
            layout=layout,
            coefficient=coefficient,
            reflective_mask=reflective_mask,
            damping=damping,
            sponge_damping=sponge_damping,
            overlaps=overlaps,
            sponge_damping_max=sponge_damping_max,
        )
        for coefficient in coefficients
    )


# ============================================
# VISIBLE SCENE, SHARED
# Where elements sit on the sample grid, and their Material values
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


def _located_elements(scene: Scene, layout: GridLayout) -> list[tuple[int, _ElementSamples]]:
    """(owner, placement) of every element that is on and reaches the visible Scene, in tree order.
    Owner k is element k − 1 of ``scene.placed_optical_elements()``, where those Switched off keep
    their place; 0 is vacuum."""
    per_axis = SAMPLES_PER_CELL_AXIS
    sample_spacing = layout.cell_size / per_axis  # [m]
    samples_x = layout.visible_cells_x * per_axis  # [-]
    samples_y = layout.visible_cells_y * per_axis  # [-]
    return [
        (owner, placement)
        for owner, element in enumerate(scene.placed_optical_elements(), start=1)
        if element.enabled
        and (placement := _locate(element, sample_spacing, samples_x, samples_y)) is not None
    ]


def _front_neighbours(scene: Scene, located: list[tuple[int, _ElementSamples]]) -> list[int]:
    """For each located element the position in the list of the one it is cemented to, in front of
    it, or −1."""
    position_of = {owner - 1: position for position, (owner, _) in enumerate(located)}
    neighbours = [-1] * len(located)
    for front, rear in scene.cemented_pairs():
        if front in position_of and rear in position_of:
            neighbours[position_of[rear]] = position_of[front]
    return neighbours


def _material_tables(scene: Scene, index_lists: Sequence[Sequence[float] | None]):
    """Per-sample lookup tables, indexed by owner: 0 is vacuum, k is element k − 1. The first one,
    1/n², has a row per list of n."""
    elements = scene.placed_optical_elements()
    for refractive_indices in index_lists:
        if refractive_indices is not None and len(refractive_indices) != len(elements):
            raise ValueError(
                f"{len(refractive_indices)} refractive indices for {len(elements)} Optical Elements"
            )
    owner_count = len(elements) + 1
    inverse_index_squared = np.ones((len(index_lists), owner_count), dtype=np.float32)  # [-] 1/n²
    is_reflective = np.zeros(owner_count, dtype=bool)
    is_absorbing = np.zeros(owner_count, dtype=bool)
    damping = np.zeros(owner_count, dtype=np.float32)  # [1/s]
    for owner, element in enumerate(elements, start=1):
        material = element.material
        match material.kind:
            case MaterialKind.TRANSPARENT:
                for row, refractive_indices in enumerate(index_lists):
                    if refractive_indices is None:
                        refractive_index = material.refractive_index_at(
                            scene.design_wavelength
                        )  # [-]
                    else:
                        refractive_index = refractive_indices[owner - 1]  # [-]
                    inverse_index_squared[row, owner] = 1.0 / refractive_index**2
            case MaterialKind.REFLECTIVE:
                is_reflective[owner] = True
                inverse_index_squared[:, owner] = 0.0  # excluded from the mean anyway
            case MaterialKind.ABSORBING:
                is_absorbing[owner] = True
                damping[owner] = material.damping
    return inverse_index_squared, is_reflective, is_absorbing, damping


def _overlaps_from_counts(overlap_samples: dict[tuple[int, int], int], sample_spacing: float):
    """Overlaps sorted by (lower, upper) from the shared sample count of each pair of owners."""
    sample_area = sample_spacing * sample_spacing  # [m²]
    return tuple(
        Overlap(lower_index=lower - 1, upper_index=upper - 1, area=count * sample_area)
        for (lower, upper), count in sorted(overlap_samples.items())
        if count > 0
    )


# ============================================
# VISIBLE SCENE, NUMBA KERNEL
# ============================================


def _rasterize_visible(scene: Scene, layout: GridLayout, tables):
    """Same as ``_rasterize_visible_reference``, with ``sampling_kernel``, and for any number of
    lists of n. The first result has a coefficient array for each."""
    from wave_dojo.raster import sampling_kernel  # imports Numba, about 0.4 s the first time

    assert sampling_kernel.SAMPLES_PER_CELL_AXIS == SAMPLES_PER_CELL_AXIS
    cells_x = layout.visible_cells_x
    cells_y = layout.visible_cells_y
    per_axis = SAMPLES_PER_CELL_AXIS
    sample_spacing = layout.cell_size / per_axis  # [m]
    located = _located_elements(scene, layout)
    coefficients = np.empty((len(tables[0]), cells_x, cells_y), dtype=np.float32)  # [-]
    reflective_mask = np.empty((cells_x, cells_y), dtype=bool)
    damping = np.empty((cells_x, cells_y), dtype=np.float32)  # [1/s]
    arrays = _kernel_elements(located)
    pairs = _box_pairs(arrays["sample_boxes"])
    pair_index = np.full((len(located), len(located)), -1, dtype=np.int64)
    for column, (lower, upper) in enumerate(pairs):
        pair_index[lower, upper] = column
    strip_count = -(-cells_x // sampling_kernel.STRIP_CELLS)
    pair_counts = np.zeros((strip_count, len(pairs)), dtype=np.int64)
    sampling_kernel.rasterize_visible_cells(
        sample_spacing,
        arrays["kinds"],
        arrays["parameters"],
        arrays["poses"],
        arrays["sample_boxes"],
        arrays["polygon_offsets"],
        arrays["polygon_vertices"],
        arrays["owners"],
        np.array(_front_neighbours(scene, located), dtype=np.int64),
        pair_index,
        *tables,
        _boundary_band(located, layout),
        coefficients,
        reflective_mask,
        damping,
        pair_counts,
    )  # fills the three cell arrays and the shared sample counts
    owners = arrays["owners"]
    shared_samples = pair_counts.sum(axis=0)  # [-] exact integer sums
    overlap_samples = {
        (int(owners[lower]), int(owners[upper])): int(shared_samples[column])
        for column, (lower, upper) in enumerate(pairs)
    }
    return (
        coefficients,
        reflective_mask,
        damping,
        _overlaps_from_counts(overlap_samples, sample_spacing),
    )


def _boundary_band(located, layout: GridLayout) -> np.ndarray:
    """Cells that an element's boundary may cross: bool (cells_x, cells_y) of the visible Scene.

    Points are placed along every boundary at most half a cell apart, so every boundary point
    lies within a quarter cell of one of them, and the cells they fall in are widened by one
    cell on each side (3 × 3). A cell outside the band is therefore at least three quarters of
    a cell from every boundary: far beyond rounding, so each element contains either all of its
    samples or none. This holds for thin mirrors and sharp corners too, because the band
    follows the boundary itself, not the element's area.
    """
    cells_x = layout.visible_cells_x
    cells_y = layout.visible_cells_y
    cell_size = layout.cell_size  # [m]
    band = np.zeros((cells_x, cells_y), dtype=bool)
    for _, placement in located:
        element = placement.element
        local_x, local_y = boundary_points(element, BOUNDARY_POINT_SPACING * cell_size)  # [m]
        cos_angle = math.cos(element.pose.angle)
        sin_angle = math.sin(element.pose.angle)
        scene_x = element.pose.x + cos_angle * local_x - sin_angle * local_y  # [m]
        scene_y = element.pose.y + sin_angle * local_x + cos_angle * local_y  # [m]
        # clipping first keeps far-away points from overflowing the integer conversion
        cell_x = np.floor(np.clip(scene_x / cell_size, -2.0, cells_x + 1.0)).astype(np.int64)
        cell_y = np.floor(np.clip(scene_y / cell_size, -2.0, cells_y + 1.0)).astype(np.int64)
        box_cells = np.ptp(cell_x) * np.ptp(cell_y)  # [-]
        if box_cells > CELLS_WIDENED_PER_POINT * cell_x.size:
            _mark_by_shifting(band, cell_x, cell_y)
        else:
            _mark_by_widening(band, cell_x, cell_y)
    return band


def _mark_by_shifting(band: np.ndarray, cell_x: np.ndarray, cell_y: np.ndarray) -> None:
    """Set the band to True at the given cells, which may lie outside it, and at the eight around
    each. The time goes with the number of points."""
    cells_x, cells_y = band.shape
    for shift_x in (-1, 0, 1):
        for shift_y in (-1, 0, 1):
            marked_x = cell_x + shift_x
            marked_y = cell_y + shift_y
            valid = (marked_x >= 0) & (marked_x < cells_x) & (marked_y >= 0) & (marked_y < cells_y)
            band[marked_x[valid], marked_y[valid]] = True


def _mark_by_widening(band: np.ndarray, cell_x: np.ndarray, cell_y: np.ndarray) -> None:
    """The same as ``_mark_by_shifting``, but the time goes mostly with the size of the box around
    the cells: 3 times faster for the million points of a thick Diffraction grating."""
    first_x, first_y = int(cell_x.min()) - 2, int(cell_y.min()) - 2
    marked = np.zeros(
        (int(cell_x.max()) + 3 - first_x, int(cell_y.max()) + 3 - first_y), dtype=bool
    )  # two cells of margin on each side
    marked[cell_x - first_x, cell_y - first_y] = True
    widened = marked[:, :-2] | marked[:, 1:-1]
    widened |= marked[:, 2:]
    box = widened[:-2] | widened[1:-1]
    box |= widened[2:]  # its first cell is (first_x + 1, first_y + 1)
    low_x, low_y = max(first_x + 1, 0), max(first_y + 1, 0)
    inside = box[low_x - first_x - 1 :, low_y - first_y - 1 :]
    target = band[low_x : low_x + inside.shape[0], low_y : low_y + inside.shape[1]]
    target |= inside[: target.shape[0], : target.shape[1]]


def _kernel_elements(located) -> dict[str, np.ndarray]:
    """The located elements as the arrays ``sampling_kernel`` takes (its module docstring)."""
    from wave_dojo.raster import sampling_kernel as kernel

    kind_of_geometry = {
        Rectangle: kernel.KIND_RECTANGLE,
        Circle: kernel.KIND_CIRCLE,
        Ellipse: kernel.KIND_ELLIPSE,
        Polygon: kernel.KIND_POLYGON,
        DiffractionGrating: kernel.KIND_GRATING,
    }
    count = len(located)
    kinds = np.empty(count, dtype=np.int64)
    parameters = np.zeros((count, 6), dtype=np.float64)
    poses = np.empty((count, 4), dtype=np.float64)
    sample_boxes = np.empty((count, 4), dtype=np.int64)
    owners = np.empty(count, dtype=np.int64)
    polygon_offsets = np.zeros(count + 1, dtype=np.int64)
    polygon_vertices: list[tuple[float, float]] = []
    for index, (owner, placement) in enumerate(located):
        element = placement.element
        owners[index] = owner
        poses[index] = (
            element.pose.x,
            element.pose.y,
            math.cos(element.pose.angle),
            math.sin(element.pose.angle),
        )
        sample_boxes[index] = (
            placement.first_sample_x,
            placement.last_sample_x,
            placement.first_sample_y,
            placement.last_sample_y,
        )
        match element:
            case Lens():
                kinds[index] = kernel.KIND_LENS
                parameters[index] = (
                    element.clear_aperture / 2,
                    element.centre_thickness / 2,
                    element.radius_1,
                    element.conic_1,
                    element.radius_2,
                    element.conic_2,
                )
            case CurvedMirror():
                kinds[index] = kernel.KIND_CURVED_MIRROR
                parameters[index, :4] = (
                    element.clear_aperture / 2,
                    element.thickness,
                    element.radius,
                    element.conic,
                )
            case BasicShape(geometry=geometry):
                kinds[index] = kind_of_geometry[type(geometry)]
                match geometry:
                    case Rectangle():
                        parameters[index, :2] = (geometry.width / 2, geometry.height / 2)
                    case Circle():
                        parameters[index, 0] = geometry.radius
                    case Ellipse():
                        parameters[index, :2] = (geometry.semi_axis_x, geometry.semi_axis_y)
                    case Polygon():
                        polygon_vertices.extend(geometry.vertices)
                    case DiffractionGrating():
                        parameters[index, :4] = (
                            geometry.thickness / 2,
                            geometry.bar_width / 2,
                            geometry.spacing,
                            geometry.slit_count,
                        )
            case _:
                raise TypeError(f"Cannot rasterize a {type(element).__name__}")
        polygon_offsets[index + 1] = len(polygon_vertices)
    return {
        "kinds": kinds,
        "parameters": parameters,
        "poses": poses,
        "sample_boxes": sample_boxes,
        "owners": owners,
        "polygon_offsets": polygon_offsets,
        "polygon_vertices": np.array(polygon_vertices, dtype=np.float64).reshape(-1, 2),
    }


def _box_pairs(sample_boxes: np.ndarray) -> list[tuple[int, int]]:
    """(lower, upper) positions of the elements whose sample boxes intersect, lower < upper."""
    pairs = []
    for upper in range(len(sample_boxes)):
        for lower in range(upper):
            if (
                sample_boxes[lower, 0] <= sample_boxes[upper, 1]
                and sample_boxes[upper, 0] <= sample_boxes[lower, 1]
                and sample_boxes[lower, 2] <= sample_boxes[upper, 3]
                and sample_boxes[upper, 2] <= sample_boxes[lower, 3]
            ):
                pairs.append((lower, upper))
    return pairs


# ============================================
# VISIBLE SCENE, NUMPY REFERENCE
# ============================================


def _rasterize_visible_reference(scene: Scene, layout: GridLayout, tables):
    """(coefficients, reflective mask, damping, overlaps) of the visible Scene, for one list of n:
    ``coefficients`` holds a single array."""
    (inverse_index_squared,), *other_tables = tables
    cells_x = layout.visible_cells_x
    cells_y = layout.visible_cells_y
    per_axis = SAMPLES_PER_CELL_AXIS
    sample_spacing = layout.cell_size / per_axis  # [m]
    elements = scene.placed_optical_elements()

    coefficient = np.ones((cells_x, cells_y), dtype=np.float32)  # [-] vacuum
    reflective_mask = np.zeros((cells_x, cells_y), dtype=bool)
    damping = np.zeros((cells_x, cells_y), dtype=np.float32)  # [1/s]
    overlap_samples: dict[tuple[int, int], int] = {}

    located = _located_elements(scene, layout)
    if not located:
        return (coefficient,), reflective_mask, damping, ()
    owner_dtype = np.min_scalar_type(len(elements))  # uint8 for up to 255 elements
    cemented_to = {  # by owner
        owner: located[neighbour][1].element
        for (owner, _), neighbour in zip(located, _front_neighbours(scene, located), strict=True)
        if neighbour >= 0
    }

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
            local = placement.element.pose.to_local(sample_x, sample_y)  # [m]
            neighbour = cemented_to.get(element_owner)
            if neighbour is None:
                inside = contains(placement.element, *local)
            else:
                in_neighbour = neighbour.pose.to_local(sample_x, sample_y)  # [m]
                inside = cemented_contains(placement.element, *local, neighbour, *in_neighbour)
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
            (inverse_index_squared, *other_tables),
            coefficient[cells],
            reflective_mask[cells],
            damping[cells],
        )

    return (
        (coefficient,),
        reflective_mask,
        damping,
        _overlaps_from_counts(overlap_samples, sample_spacing),
    )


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


def _apply_edges(layout, coefficients, reflective_mask, damping, sponge_damping_max):
    """Edge rows, Sponge Layer padding and the Sponge Layer's damping profiles (module
    docstring). Returns (coefficients, reflective_mask, damping, sponge_damping)."""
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
    coefficients = [np.pad(coefficient, padding, mode="edge") for coefficient in coefficients]
    reflective_mask = np.pad(reflective_mask, padding, mode="edge")
    damping = np.pad(damping, padding, mode="edge")

    # 3. σ_max (d/W)², with d the distance from the cell centre to the visible Scene. In a corner
    # d² is the sum of the squared depths along x and y, so σ is one term per column plus one per
    # row, and the solver needs no 2D array for it (WP1.13)
    sponge_damping = tuple(
        (sponge_damping_max * depth_squared).astype(np.float32)
        for depth_squared in _sponge_depth_squared_per_axis(layout)
    )  # [1/s]

    # 4. every Edge of a non-periodic axis ends in a reflective row: the outer end of its Sponge
    # Layer, or (already set in step 1) the Edge itself
    for axis, side, _ in edge_rows:
        _edge_row(reflective_mask, axis, side)[...] = True

    for array in (*coefficients, damping):
        array[reflective_mask] = 0.0
    return coefficients, reflective_mask, damping, sponge_damping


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


def _sponge_depth_squared_per_axis(layout: GridLayout) -> tuple[np.ndarray, np.ndarray]:
    """(d_x / W)² [-] per column and (d_y / W)² [-] per row of the padded grid, d_x and d_y
    being the depths into the Sponge Layers along x and y (0 in the visible Scene)."""
    return (
        _relative_depth_squared(
            layout.sponge_cells_left, layout.visible_cells_x, layout.sponge_cells_right
        ),
        _relative_depth_squared(
            layout.sponge_cells_bottom, layout.visible_cells_y, layout.sponge_cells_top
        ),
    )
