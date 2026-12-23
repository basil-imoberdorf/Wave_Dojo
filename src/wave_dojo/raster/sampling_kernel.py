"""Numba kernel that samples the visible Scene and reduces the samples to cell values (WP1.11).

It does the same as the NumPy reference in ``rasterize.py`` (``_rasterize_visible_reference``),
fused into one pass per cell: for each sample it rotates the sample into each candidate
element's local frame, runs the inside test, finds the owner (the last element in tree order
that contains it), counts the samples shared by overlapping elements, and reduces the cell's
samples to its coefficient 1/n², reflective flag and damping σ (SPEC §3.2). With several lists of n,
one per wavelength, a cell gets a coefficient for each of them, from the same owners (WP4.4a).

Only cells in the boundary band (cells an element's boundary may cross, found by the caller)
get their 4 × 4 samples. Every other cell lies wholly inside or outside each element, so all
16 of its samples have the same owner and the same set of containing elements, and its first
sample gives exactly what 16 would. That is most cells of a typical Scene.

Every floating-point operation is written in the reference's order (no fused multiply-add, no
fastmath), so the results match the reference bit for bit, samples on a boundary included:
no differing cell was found in 300 random Scenes and the hard cases (WP1.11).

Cells are independent, so the parallel loop over strips of cell columns is deterministic. The
overlap counts are integers, summed per strip and then over strips, which is exact in any order
(ADR 0004). The kernel releases the GIL (``nogil``), so a GUI thread keeps running while it
works on the worker thread.

Element description (all arrays indexed by the element's position among the located elements,
in tree order):
- ``kinds`` (int64): one of the ``KIND_*`` constants below.
- ``parameters`` (float64, n × 6), per kind, the rest unused:
    Lens: half aperture [m], half centre thickness [m], R₁ [m], K₁ [-], R₂ [m], K₂ [-]
    Curved Mirror: half aperture [m], thickness [m], R [m], K [-]
    Rectangle: half width [m], half height [m]
    Circle: radius [m]
    Ellipse: semi-axis x [m], semi-axis y [m]
    Polygon: none (vertices in ``polygon_vertices``)
    Diffraction grating: half thickness [m], half width of a bar [m], spacing [m], slits [-]
- ``poses`` (float64, n × 4): x [m], y [m], cos(angle) [-], sin(angle) [-].
- ``sample_boxes`` (int64, n × 4): first and last sample along x, first and last along y,
  inclusive, on the visible Scene's sample grid. Samples outside the box are never tested.
- ``polygon_offsets`` (int64, n + 1) and ``polygon_vertices`` (float64, m × 2): element k's
  vertices are rows ``polygon_offsets[k]`` to ``polygon_offsets[k + 1]``, local frame [m].
- ``owners`` (int64): the element's owner number, the row of the Material tables (0 = vacuum).
- ``front_neighbours`` (int64): the element whose rear surface is this one's front surface, because
  the two are cemented; −1 for none.
- ``pair_index`` (int64, n × n): for elements a < b whose sample boxes intersect, the column of
  ``pair_counts`` that counts their shared samples; −1 otherwise.
"""

import math

import numba
import numpy as np

KIND_LENS = 0
KIND_CURVED_MIRROR = 1
KIND_RECTANGLE = 2
KIND_CIRCLE = 3
KIND_ELLIPSE = 4
KIND_POLYGON = 5
KIND_GRATING = 6

SAMPLES_PER_CELL_AXIS = 4  # [-] must equal rasterize.SAMPLES_PER_CELL_AXIS (checked there)
STRIP_CELLS = 8  # [-] cell columns per parallel work item


@numba.njit(cache=True, inline="always")
def _surface_sag(radius, height, conic):
    """Same as ``geometry.surface_sag_array``: y² / (R (1 + √(1 − (1 + K) y²/R²))) [m]."""
    height_squared = height * height  # [m²]
    scaled = (1.0 + conic) * height_squared  # [m²]
    return height_squared / (radius * (1.0 + math.sqrt(1.0 - scaled / (radius * radius))))


@numba.njit(cache=True, inline="always")
def _clip(value, lowest, highest):
    """Same as ``np.clip`` for a scalar."""
    return min(max(value, lowest), highest)


@numba.njit(cache=True)
def _contains(
    element, kinds, parameters, polygon_offsets, polygon_vertices, local_x, local_y, is_behind
) -> bool:
    """Same as ``geometry.contains`` for one point (local_x, local_y) [m] of one element. If the
    point is known to be behind the front surface (``is_behind``), that isn't tested."""
    kind = kinds[element]
    if kind == KIND_LENS:
        half_aperture = parameters[element, 0]  # [m]
        if not abs(local_y) <= half_aperture:
            return False
        half_thickness = parameters[element, 1]  # [m]
        height = _clip(local_y, -half_aperture, half_aperture)  # [m]
        front_sag = _surface_sag(parameters[element, 2], height, parameters[element, 3])  # [m]
        rear_sag = _surface_sag(parameters[element, 4], height, parameters[element, 5])  # [m]
        front = -half_thickness + front_sag  # [m]
        rear = half_thickness + rear_sag  # [m]
        return (is_behind or local_x >= front) and local_x <= rear
    if kind == KIND_CURVED_MIRROR:
        half_aperture = parameters[element, 0]  # [m]
        if not abs(local_y) <= half_aperture:
            return False
        thickness = parameters[element, 1]  # [m]
        height = _clip(local_y, -half_aperture, half_aperture)  # [m]
        front_sag = _surface_sag(parameters[element, 2], height, parameters[element, 3])  # [m]
        front = -thickness / 2 + front_sag  # [m]
        return (is_behind or local_x >= front) and local_x <= front + thickness
    if kind == KIND_RECTANGLE:
        half_width = parameters[element, 0]  # [m]
        if not abs(local_y) <= parameters[element, 1]:
            return False
        return (is_behind or local_x >= -half_width) and local_x <= half_width
    if kind == KIND_CIRCLE:
        radius = parameters[element, 0]  # [m]
        return local_x * local_x + local_y * local_y <= radius * radius
    if kind == KIND_ELLIPSE:
        scaled_x = local_x / parameters[element, 0]  # [-]
        scaled_y = local_y / parameters[element, 1]  # [-]
        return scaled_x * scaled_x + scaled_y * scaled_y <= 1.0
    if kind == KIND_GRATING:  # same as geometry._grating_contains
        if not abs(local_x) <= parameters[element, 0]:
            return False
        spacing = parameters[element, 2]  # [m]
        slit_count = parameters[element, 3]  # [-]
        half_count = slit_count / 2  # [-]
        nearest_bar = _clip(
            np.floor(local_y / spacing + (half_count + 0.5)), 0.0, slit_count
        )  # [-]
        return abs(local_y - (nearest_bar - half_count) * spacing) <= parameters[element, 1]
    # KIND_POLYGON: even-odd rule, edges half-open in y (geometry._polygon_contains)
    inside = False
    first_vertex = polygon_offsets[element]
    vertex_count = polygon_offsets[element + 1] - first_vertex
    for index in range(vertex_count):
        x_start = polygon_vertices[first_vertex + index, 0]  # [m]
        y_start = polygon_vertices[first_vertex + index, 1]  # [m]
        next_vertex = first_vertex + (index + 1) % vertex_count
        x_end = polygon_vertices[next_vertex, 0]  # [m]
        y_end = polygon_vertices[next_vertex, 1]  # [m]
        if y_start == y_end:
            continue
        if (y_start > local_y) != (y_end > local_y):
            crossing_x = x_start + (local_y - y_start) * (x_end - x_start) / (y_end - y_start)
            if local_x < crossing_x:
                inside = not inside
    return inside


@numba.njit(cache=True, inline="always")
def _local_point(element, poses, scene_x, scene_y):
    """A point of the Scene [m] in an element's local frame [m]: rotated by −angle."""
    offset_x = scene_x - poses[element, 0]  # [m]
    offset_y = scene_y - poses[element, 1]  # [m]
    cos_angle = poses[element, 2]
    sin_angle = poses[element, 3]
    return (
        cos_angle * offset_x + sin_angle * offset_y,
        -sin_angle * offset_x + cos_angle * offset_y,
    )


@numba.njit(cache=True)
def _side_of_rear_surface(element, kinds, parameters, local_x, local_y) -> int:
    """Where a point (local_x, local_y) [m] is, for an element that another one is cemented to:
    1 behind its rear surface, −1 on it or in front of it, 0 further from the axis than it reaches.
    The surface is computed exactly as in ``_contains``."""
    kind = kinds[element]
    if kind == KIND_RECTANGLE:
        if not abs(local_y) <= parameters[element, 1]:
            return 0
        rear = parameters[element, 0]  # [m]
    else:  # a Lens or a Curved Mirror
        half_aperture = parameters[element, 0]  # [m]
        if not abs(local_y) <= half_aperture:
            return 0
        height = _clip(local_y, -half_aperture, half_aperture)  # [m]
        if kind == KIND_LENS:
            rear_sag = _surface_sag(parameters[element, 4], height, parameters[element, 5])  # [m]
            rear = parameters[element, 1] + rear_sag  # [m]
        else:
            thickness = parameters[element, 1]  # [m]
            front_sag = _surface_sag(parameters[element, 2], height, parameters[element, 3])  # [m]
            front = -thickness / 2 + front_sag  # [m]
            rear = front + thickness  # [m]
    return 1 if local_x > rear else -1


@numba.njit(cache=True, inline="always")
def _sample_owner(
    sample_x,
    sample_y,
    sample_spacing,
    cell_elements,
    cell_count,
    kinds,
    parameters,
    poses,
    sample_boxes,
    polygon_offsets,
    polygon_vertices,
    owners,
    front_neighbours,
    pair_index,
    hits,
    pair_counts,
    strip,
    weight,
):
    """Owner of sample (sample_x, sample_y): the last element in tree order that contains it,
    or 0 (vacuum). When pair_counts has columns, every pair of elements that both contain the
    sample gets weight added to its count."""
    track_overlaps = pair_counts.shape[1] > 0
    scene_x = (sample_x + 0.5) * sample_spacing  # [m]
    scene_y = (sample_y + 0.5) * sample_spacing  # [m]
    owner = 0
    hit_count = 0
    for position in range(cell_count - 1, -1, -1):  # downward from the last in tree order
        element = cell_elements[position]
        if (
            sample_x < sample_boxes[element, 0]
            or sample_x > sample_boxes[element, 1]
            or sample_y < sample_boxes[element, 2]
            or sample_y > sample_boxes[element, 3]
        ):
            continue
        side = 0
        neighbour = front_neighbours[element]
        if neighbour >= 0:  # same as geometry.cemented_contains
            neighbour_x, neighbour_y = _local_point(neighbour, poses, scene_x, scene_y)  # [m]
            side = _side_of_rear_surface(neighbour, kinds, parameters, neighbour_x, neighbour_y)
            if side < 0:
                continue
        local_x, local_y = _local_point(element, poses, scene_x, scene_y)  # [m]
        if not _contains(
            element,
            kinds,
            parameters,
            polygon_offsets,
            polygon_vertices,
            local_x,
            local_y,
            side > 0,
        ):
            continue
        if hit_count == 0:
            owner = owners[element]
        if not track_overlaps:
            break
        for hit in range(hit_count):  # every earlier hit lies above this element
            pair_counts[strip, pair_index[element, hits[hit]]] += weight
        hits[hit_count] = element
        hit_count += 1
    return owner


@numba.njit(cache=True, parallel=True, nogil=True, error_model="numpy")
def rasterize_visible_cells(
    sample_spacing,
    kinds,
    parameters,
    poses,
    sample_boxes,
    polygon_offsets,
    polygon_vertices,
    owners,
    front_neighbours,
    pair_index,
    inverse_index_squared_table,
    is_reflective_table,
    is_absorbing_table,
    damping_table,
    boundary_band,
    coefficients,
    reflective_mask,
    damping,
    pair_counts,
):
    """Fill the visible cells' coefficient, reflective mask and damping, and count overlaps.

    Args:
        sample_spacing: distance [m] between samples, dx / 4. Sample s sits at (s + 0.5)·spacing.
        kinds … pair_index: the located elements (module docstring).
        inverse_index_squared_table … damping_table: per-owner Material values (owner 0 is
            vacuum), as ``rasterize._material_tables`` builds them. The first one is
            float32 (lists, owners), a row for each list of n.
        boundary_band: bool (cells_x, cells_y), True for every cell that an element's boundary
            may cross. Those get all 4 × 4 samples. Any other cell lies wholly inside or
            outside each element, so its first sample stands for all 16.
        coefficients: float32 (lists, cells_x, cells_y), filled with 1/n² [-] for each list.
        reflective_mask: bool (cells_x, cells_y), filled.
        damping: float32 (cells_x, cells_y), filled with σ [1/s].
        pair_counts: int64 (strips, pairs), zeroed; strips = ceil(cells_x / STRIP_CELLS). Gets
            the number of samples each pair shares, per strip.
    """
    per_axis = SAMPLES_PER_CELL_AXIS
    samples_per_cell = per_axis * per_axis
    staircase_samples = samples_per_cell / 2  # [-] STAIRCASE_COVERAGE × 16
    list_count, cells_x, cells_y = coefficients.shape
    element_count = kinds.shape[0]
    strip_count = (cells_x + STRIP_CELLS - 1) // STRIP_CELLS

    for strip in numba.prange(strip_count):
        column_elements = np.empty(element_count, dtype=np.int64)  # in tree order
        cell_elements = np.empty(element_count, dtype=np.int64)
        hits = np.empty(element_count, dtype=np.int64)
        sample_owners = np.empty(samples_per_cell, dtype=np.int64)
        for cell_x in range(strip * STRIP_CELLS, min((strip + 1) * STRIP_CELLS, cells_x)):
            first_sample_x = cell_x * per_axis
            last_sample_x = first_sample_x + per_axis - 1
            column_count = 0
            for element in range(element_count):
                if (
                    sample_boxes[element, 0] <= last_sample_x
                    and sample_boxes[element, 1] >= first_sample_x
                ):
                    column_elements[column_count] = element
                    column_count += 1

            for cell_y in range(cells_y):
                first_sample_y = cell_y * per_axis
                last_sample_y = first_sample_y + per_axis - 1
                cell_count = 0
                for position in range(column_count):
                    element = column_elements[position]
                    if (
                        sample_boxes[element, 2] <= last_sample_y
                        and sample_boxes[element, 3] >= first_sample_y
                    ):
                        cell_elements[cell_count] = element
                        cell_count += 1
                if cell_count == 0:
                    for row in range(list_count):
                        coefficients[row, cell_x, cell_y] = 1.0  # vacuum
                    reflective_mask[cell_x, cell_y] = False
                    damping[cell_x, cell_y] = 0.0
                    continue

                if not boundary_band[cell_x, cell_y]:
                    # one sample stands for all 16: the cell is uniform
                    owner = _sample_owner(
                        first_sample_x,
                        first_sample_y,
                        sample_spacing,
                        cell_elements,
                        cell_count,
                        kinds,
                        parameters,
                        poses,
                        sample_boxes,
                        polygon_offsets,
                        polygon_vertices,
                        owners,
                        front_neighbours,
                        pair_index,
                        hits,
                        pair_counts,
                        strip,
                        samples_per_cell,
                    )
                    for row in range(list_count):
                        coefficients[row, cell_x, cell_y] = inverse_index_squared_table[row, owner]
                    reflective_mask[cell_x, cell_y] = is_reflective_table[owner]
                    damping[cell_x, cell_y] = damping_table[owner]
                    continue

                sample = 0
                for sample_x in range(first_sample_x, last_sample_x + 1):
                    for sample_y in range(first_sample_y, last_sample_y + 1):
                        sample_owners[sample] = _sample_owner(
                            sample_x,
                            sample_y,
                            sample_spacing,
                            cell_elements,
                            cell_count,
                            kinds,
                            parameters,
                            poses,
                            sample_boxes,
                            polygon_offsets,
                            polygon_vertices,
                            owners,
                            front_neighbours,
                            pair_index,
                            hits,
                            pair_counts,
                            strip,
                            1,
                        )
                        sample += 1

                # reduce the 16 samples to the cell's values (rasterize._reduce_to_cells)
                lowest_owner = sample_owners[0]
                highest_owner = sample_owners[0]
                for sample in range(1, samples_per_cell):
                    lowest_owner = min(lowest_owner, sample_owners[sample])
                    highest_owner = max(highest_owner, sample_owners[sample])
                if lowest_owner == highest_owner:
                    for row in range(list_count):
                        coefficients[row, cell_x, cell_y] = inverse_index_squared_table[
                            row, lowest_owner
                        ]
                    reflective_mask[cell_x, cell_y] = is_reflective_table[lowest_owner]
                    damping[cell_x, cell_y] = damping_table[lowest_owner]
                    continue
                reflective_count = 0
                absorbing_count = 0
                damping_sum = 0.0  # [1/s] float64, as the reference sums
                for sample in range(samples_per_cell):
                    owner = sample_owners[sample]
                    reflective_count += is_reflective_table[owner]
                    absorbing_count += is_absorbing_table[owner]
                    damping_sum += np.float64(damping_table[owner])
                is_reflective = reflective_count >= staircase_samples
                is_absorbing = not is_reflective and absorbing_count >= staircase_samples
                reflective_mask[cell_x, cell_y] = is_reflective
                open_count = samples_per_cell - reflective_count
                for row in range(list_count):
                    if is_reflective:
                        coefficients[row, cell_x, cell_y] = 0.0
                        continue
                    inverse_index_squared_sum = 0.0  # [-] reflective samples add 0
                    for sample in range(samples_per_cell):
                        inverse_index_squared_sum += np.float64(
                            inverse_index_squared_table[row, sample_owners[sample]]
                        )
                    coefficients[row, cell_x, cell_y] = np.float32(
                        inverse_index_squared_sum / open_count
                    )
                if is_absorbing:
                    damping[cell_x, cell_y] = np.float32(damping_sum / absorbing_count)
                else:
                    damping[cell_x, cell_y] = 0.0
