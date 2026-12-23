"""Where Optical Elements overlap, without rasterizing the Scene (SPEC §3.2, WP3.12).

``overlap_places(scene)`` finds exactly the pairs that ``rasterize(scene).overlaps`` reports, by the
same rule: at least one sample of the grid lies inside both. It takes about a millisecond, so the
interface can ask at every edit, also where no Precompute follows. Instead of the area it gives a
point where the two overlap.

**Few samples are enough.** Two elements can only overlap where their bounding boxes do. There it
looks first at samples far apart. If none of them lies inside both elements, the area that they
share is small or thin, or there is none. If it holds a sample at all, it also holds one right at
its border: go from that sample along x until you leave the area. The border is a piece of one of
the two outlines, or the end of the box. So it is enough to look at the samples beside the outlines,
along x, and at the first and the last column of the box.

NumPy only: Numba's threads must not be used from two threads at once, and the worker rasterizes
with them.
"""

from dataclasses import dataclass

import numpy as np

from wave_dojo.model import Scene
from wave_dojo.raster.geometry import PlacedElement, boundary_points, cemented_contains, contains
from wave_dojo.raster.layout import grid_layout
from wave_dojo.raster.rasterize import (
    SAMPLES_PER_CELL_AXIS,
    _box_pairs,
    _ElementSamples,
    _front_neighbours,
    _located_elements,
)

MOST_CELLS = 1_000_000  # [-] along an axis: following outlines over more of them takes seconds
COARSE_SAMPLES = 48  # [-] per axis, those looked at first
OUTLINE_SPACING = 0.5  # [samples] between the points along an outline


@dataclass(frozen=True, kw_only=True)
class OverlapPlace:
    """Two Optical Elements that cover a common area, and a point in it. ``upper_index`` comes later
    in the tree and wins there. Indices refer to ``Scene.placed_optical_elements()``."""

    lower_index: int
    upper_index: int
    x: float  # [m] in the Scene
    y: float  # [m]


def overlap_places(scene: Scene) -> tuple[OverlapPlace, ...]:
    """Every overlap in the visible Scene, in the order of ``rasterize(scene).overlaps``. Empty for
    a grid of more than ``MOST_CELLS`` along an axis."""
    layout = grid_layout(scene)
    if max(layout.visible_cells_x, layout.visible_cells_y) > MOST_CELLS:
        return ()
    sample_spacing = layout.cell_size / SAMPLES_PER_CELL_AXIS  # [m]
    located = _located_elements(scene, layout)
    if len(located) < 2:
        return ()
    neighbours = _front_neighbours(scene, located)
    boxes = np.array([_box(placement) for _, placement in located])
    places = []
    for lower, upper in sorted(_box_pairs(boxes)):
        if neighbours[upper] == lower:
            continue  # cemented: every sample belongs to one of them at most
        shared_box = (
            max(boxes[lower][0], boxes[upper][0]),
            min(boxes[lower][1], boxes[upper][1]),
            max(boxes[lower][2], boxes[upper][2]),
            min(boxes[lower][3], boxes[upper][3]),
        )
        members = tuple(
            (
                located[position][1].element,
                None if neighbours[position] < 0 else located[neighbours[position]][1].element,
            )
            for position in (lower, upper)
        )
        point = _shared_point(members, shared_box, sample_spacing)
        if point is not None:
            places.append(
                OverlapPlace(
                    lower_index=located[lower][0] - 1,
                    upper_index=located[upper][0] - 1,
                    x=point[0],
                    y=point[1],
                )
            )
    return tuple(places)


type _Member = tuple[PlacedElement, PlacedElement | None]  # and what it is cemented to, in front


def _box(placement: _ElementSamples) -> tuple[int, int, int, int]:
    """First and last sample along x, first and last along y, as in the kernel."""
    return (
        placement.first_sample_x,
        placement.last_sample_x,
        placement.first_sample_y,
        placement.last_sample_y,
    )


def _shared_point(
    members: tuple[_Member, _Member], box: tuple[int, int, int, int], sample_spacing: float
) -> tuple[float, float] | None:
    """A sample [m] within a box of samples that lies inside both elements, near the middle of what
    they share. None if there is none."""
    first_x, last_x, first_y, last_y = box
    coarse_x = _spread(first_x, last_x)
    coarse_y = _spread(first_y, last_y)
    candidates = [np.meshgrid(coarse_x, coarse_y, indexing="ij")]
    hits = _inside_both(members, *(grid.ravel() for grid in candidates[0]), sample_spacing)
    if not len(hits):
        near_x, near_y = _samples_near_borders(members, box, sample_spacing)
        hits = _inside_both(members, near_x, near_y, sample_spacing)
    if not len(hits):
        return None
    distance_squared = ((hits - hits.mean(axis=0)) ** 2).sum(axis=1)  # [m²]
    x, y = hits[int(distance_squared.argmin())].tolist()  # the middle itself may lie outside
    return x, y


def _spread(first: int, last: int) -> np.ndarray:
    """Up to ``COARSE_SAMPLES`` samples from the first to the last, both included."""
    count = min(COARSE_SAMPLES, last - first + 1)
    return np.linspace(first, last, count).round().astype(np.int64)


def _samples_near_borders(members, box, sample_spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """The samples of a box beside one of the two outlines along x, or in its first or last column.

    Where a row of samples crosses an outline, there is a point of ``boundary_points`` within a
    quarter of a sample. It lies in the same row, and at most one column from the last sample before
    the crossing."""
    first_x, last_x, first_y, last_y = box
    rows = np.arange(first_y, last_y + 1)
    all_x, all_y = [np.full(len(rows), first_x), np.full(len(rows), last_x)], [rows, rows]
    for element, _ in members:
        local = boundary_points(element, OUTLINE_SPACING * sample_spacing)  # [m]
        x, y = (  # [-] sample s is at (s + 0.5) · spacing: the one whose square a point lies in
            np.floor(coordinate / sample_spacing) for coordinate in element.pose.to_scene(*local)
        )
        near = (x >= first_x - 1) & (x <= last_x + 1) & (y >= first_y) & (y <= last_y)
        x, y = x[near].astype(np.int64), y[near].astype(np.int64)
        for shift in (-1, 0, 1):
            within = (x + shift >= first_x) & (x + shift <= last_x)
            all_x.append(x[within] + shift)
            all_y.append(y[within])
    return np.concatenate(all_x), np.concatenate(all_y)


def _inside_both(members, sample_x, sample_y, sample_spacing: float) -> np.ndarray:
    """Those of some samples that lie inside both elements: (count, 2) [m], Scene coordinates."""
    x = (sample_x + 0.5) * sample_spacing  # [m]
    y = (sample_y + 0.5) * sample_spacing  # [m]
    for element, neighbour in members:
        local = element.pose.to_local(x, y)  # [m]
        if neighbour is None:
            inside = contains(element, *local)
        else:
            in_neighbour = neighbour.pose.to_local(x, y)  # [m]
            inside = cemented_contains(element, *local, neighbour, *in_neighbour)
        x, y = x[inside], y[inside]
    return np.column_stack([x, y])
