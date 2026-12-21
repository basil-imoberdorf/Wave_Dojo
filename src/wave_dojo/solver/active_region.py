"""The active region: a box of cells outside which u^n, u^(n−1) and I are exactly 0 (WP1.12).

A time step maps zeros to zeros, so a solver that steps only the cells in this box gets the same
bits as one that steps the whole grid. Used by ``TaichiSolver`` to skip work, and by the estimates
to count that work. Pure Python and NumPy, with no Taichi.

**Growth.** The 9-point stencil reaches two cells along each axis (SPEC §3.3), so a step carries a
non-zero value at most two cells further. This bound is exact, whatever the medium.

**Sources.** A Source writes into its own cells at every step at which it is active, so those cells
join the box at the first such step. The box never shrinks, so when a Source stops doesn't matter.

**Edges.** Neighbour indices wrap around. An axis is *closed* when its first or last row of cells
is wholly reflective: nothing passes through that row (the stencil drops a ±2 neighbour behind a
reflective cell), so the box is clipped at the grid. On any other axis, a box that reaches past an
Edge covers the whole axis.

**"Zero" means the bits of +0.0.** A step turns −0.0 surrounded by zeros into +0.0, so
``nonzero_box`` counts −0.0 as a value. Skipping such a cell would change bits.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Self

import numpy as np

STENCIL_REACH = 2  # [-] cells per step and axis that the fourth-order Laplacian reaches


@dataclass(frozen=True)
class CellBox:
    """The cells x_start ≤ ix < x_stop, y_start ≤ iy < y_stop. Never empty: None stands for that."""

    x_start: int  # [-]
    x_stop: int  # [-]
    y_start: int  # [-]
    y_stop: int  # [-]

    @classmethod
    def whole(cls, shape: tuple[int, int]) -> Self:
        """Every cell of a grid."""
        return cls(0, shape[0], 0, shape[1])

    @property
    def cell_count(self) -> int:
        """Number of cells [-]."""
        return (self.x_stop - self.x_start) * (self.y_stop - self.y_start)

    def union(self, other: "CellBox") -> "CellBox":
        """The smallest box holding both."""
        return CellBox(
            min(self.x_start, other.x_start),
            max(self.x_stop, other.x_stop),
            min(self.y_start, other.y_start),
            max(self.y_stop, other.y_stop),
        )


@dataclass(frozen=True)
class SourceCells:
    """Where and when one Source may write: the bounding box of its cells, and the first step
    (from n to n + 1) at which it can inject."""

    box: CellBox
    first_step: int  # [-] n


def _grown_interval(start: int, stop: int, margin: int, cells: int, closed: bool):
    """[start, stop) widened by margin cells each way on an axis of so many cells."""
    start -= margin
    stop += margin
    if closed:
        return max(start, 0), min(stop, cells)
    if start < 0 or stop > cells:
        return 0, cells
    return start, stop


def grown_box(
    box: CellBox, steps: int, shape: tuple[int, int], closed_axes: tuple[bool, bool]
) -> CellBox:
    """The box that holds everything a wave inside ``box`` can reach in so many steps."""
    margin = STENCIL_REACH * steps  # [-] cells
    x_start, x_stop = _grown_interval(box.x_start, box.x_stop, margin, shape[0], closed_axes[0])
    y_start, y_stop = _grown_interval(box.y_start, box.y_stop, margin, shape[1], closed_axes[1])
    return CellBox(x_start, x_stop, y_start, y_stop)


def advanced_box(
    box: CellBox | None,
    step_number: int,
    count: int,
    sources: Iterable[SourceCells],
    shape: tuple[int, int],
    closed_axes: tuple[bool, bool],
) -> CellBox | None:
    """The active region after ``count`` ≥ 1 steps from step_number. It also holds the active
    region of every step on the way, so one box serves a launch of several steps.

    Args:
        box: the active region at step_number, None if everything is 0.
        step_number: n [-].
        count: steps [-].
        sources: the Sources' cells and first steps.
        shape: grid shape [-].
        closed_axes: per axis, whether nothing can wrap around it (``closed_axes``).
    """
    if box is not None:
        if box.cell_count == shape[0] * shape[1]:
            return box
        box = grown_box(box, count, shape, closed_axes)
    for source in sources:
        if source.first_step < step_number + count:
            # written at the end of its first step, then carried on by the others
            source_box = grown_box(source.box, count - 1, shape, closed_axes)
            box = source_box if box is None else box.union(source_box)
    return box


def closed_axes(reflective_mask: np.ndarray) -> tuple[bool, bool]:
    """Per axis, whether a wholly reflective first or last row of cells stops every wave from
    wrapping around it (module docstring)."""
    return (
        bool(reflective_mask[0, :].all() or reflective_mask[-1, :].all()),
        bool(reflective_mask[:, 0].all() or reflective_mask[:, -1].all()),
    )


_SCAN_BLOCK = 64  # [-] rows or columns scanned at a time


def _first_occupied(bits: np.ndarray, axis: int, reverse: bool) -> int | None:
    """Index along ``axis`` of the first (or last, if reverse) row with a set bit, or None.
    Scans inward from the grid's edge, so a full grid costs one block."""
    length = bits.shape[axis]
    for offset in range(0, length, _SCAN_BLOCK):
        size = min(_SCAN_BLOCK, length - offset)
        start = length - offset - size if reverse else offset
        block = bits[start : start + size] if axis == 0 else bits[:, start : start + size]
        occupied = np.flatnonzero(block.any(axis=1 - axis))
        if occupied.size:
            return start + int(occupied[-1 if reverse else 0])
    return None


def nonzero_box(arrays: Sequence[np.ndarray]) -> CellBox | None:
    """The smallest box holding every cell whose float32 value is not +0.0 in any of the arrays
    (all of one shape), or None if there is none."""
    result = None
    for array in arrays:
        bits = np.asarray(array, dtype=np.float32).view(np.uint32)
        x_first = _first_occupied(bits, 0, reverse=False)
        if x_first is None:
            continue
        x_stop = _first_occupied(bits, 0, reverse=True) + 1
        occupied_rows = bits[x_first:x_stop]
        y_first = _first_occupied(occupied_rows, 1, reverse=False)
        y_stop = _first_occupied(occupied_rows, 1, reverse=True) + 1
        box = CellBox(x_first, x_stop, y_first, y_stop)
        result = box if result is None else result.union(box)
    return result
