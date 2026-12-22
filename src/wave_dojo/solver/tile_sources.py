"""The tiles of the CUDA step kernel, and the Sources in the form it reads, sorted by tile
(ADR 0007).

The step kernel advances the grid in tiles that overlap (``wave_kernels.cu``). Each tile adds the
Sources by itself, in its halo too, because the halo has to be right for as long as the inner part
depends on it. So a Source cell belongs to every tile that contains it, and may even appear several
times in one, on a grid smaller than a tile.

``pack_sources`` makes four arrays:

- ``signals``: the time signal of each Source.
- ``entries``: what each Source does in each of its cells, sorted by cell. A cell that several
  Sources share has several entries, in the order of the Sources, so their sum is always formed in
  the same order.
- ``tile_cells``: the Source cells of each tile, sorted by tile, each with its range of entries.
- ``tile_starts``: where each tile's part of ``tile_cells`` begins. Tile (x, y) has the number
  x · tiles_y + y, and one more value at the end closes the last part.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from wave_dojo.solver.active_region import CellBox
from wave_dojo.solver.cuda_kernels import (
    HALO_CELLS,
    INNER_CELLS,
    SOURCE_ENTRY,
    SOURCE_SIGNAL,
    TILE_CELLS,
    TILE_SOURCE_CELL,
)
from wave_dojo.solver.sources import GridSource


@dataclass(frozen=True, eq=False)
class PackedSources:
    """The arrays of the module docstring."""

    signals: np.ndarray  # SOURCE_SIGNAL
    entries: np.ndarray  # SOURCE_ENTRY
    tile_cells: np.ndarray  # TILE_SOURCE_CELL
    tile_starts: np.ndarray  # int32


def tile_counts(shape: tuple[int, int]) -> tuple[int, int]:
    """How many tiles [-] along x and y cover a grid."""
    return math.ceil(shape[0] / INNER_CELLS[0]), math.ceil(shape[1] / INNER_CELLS[1])


def tile_count(shape: tuple[int, int]) -> int:
    """How many tiles [-] cover a grid."""
    tiles_x, tiles_y = tile_counts(shape)
    return tiles_x * tiles_y


def touched_tiles(box: CellBox) -> tuple[int, int, int, int]:
    """The tiles whose inner part has a cell in the box, which are the ones a launch works on: the
    number of the first one along x and along y, and how many there are along x and along y [-]."""
    first_x, first_y = box.x_start // INNER_CELLS[0], box.y_start // INNER_CELLS[1]
    return (
        first_x,
        first_y,
        -(-box.x_stop // INNER_CELLS[0]) - first_x,  # rounded up
        -(-box.y_stop // INNER_CELLS[1]) - first_y,
    )


def copies_along_axis(indices: np.ndarray, cells: int, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Where grid cells appear in the tiles, along one axis.

    Args:
        indices: grid indices along the axis [cells].
        cells: the grid's cells along the axis [-].
        axis: 0 for x, 1 for y.

    Returns two arrays with one row per index: the numbers of the tiles that contain it, and its
    position in each of them [cells]. Rows with fewer copies than others are filled up with −1.
    """
    size, inner = TILE_CELLS[axis], INNER_CELLS[axis]  # [cells]
    tiles = math.ceil(cells / inner)  # [-]
    # the grid index at each position of each tile, one tile after the other
    held = (np.arange(tiles)[:, None] * inner - HALO_CELLS + np.arange(size)[None, :]) % cells
    # all copies of grid index 0, then all of 1, and so on, and where each of them begins
    by_index = np.argsort(held, axis=None, kind="stable")
    first = np.searchsorted(held.ravel()[by_index], np.arange(cells + 1))
    copy_counts = np.diff(first)[indices]  # [-]
    copy = np.arange(copy_counts.max(initial=0))[None, :]
    exists = copy < copy_counts[:, None]
    places = by_index[np.where(exists, first[indices][:, None] + copy, 0)]
    return np.where(exists, places // size, -1), np.where(exists, places % size, -1)


def _pack_signals(grid_sources: Sequence[GridSource]) -> np.ndarray:
    signals = np.zeros(len(grid_sources), SOURCE_SIGNAL)
    for index, source in enumerate(grid_sources):
        phase_increment, phase_offset = source.phase_fixed_point()
        start_integer = math.floor(source.start_steps)
        signals[index] = (
            int(source.signal_kind),
            phase_increment,  # [2π / 2^32]
            phase_offset,  # [2π / 2^32]
            start_integer,  # [steps]
            source.start_steps - start_integer,  # [steps]
            source.phase_per_step,  # [rad]
            source.ramp_phase,  # [rad]
            source.envelope_width,  # [rad]
            source.envelope_centre,  # [rad]
        )
    return signals


def pack_sources(grid_sources: Sequence[GridSource], shape: tuple[int, int]) -> PackedSources:
    """Sort the cells of all Sources into the tiles of a grid of a shape [cells]."""

    def of_all(name: str, dtype: type) -> np.ndarray:
        """One of the per-cell arrays, of all Sources one after the other."""
        parts = [getattr(source, name) for source in grid_sources]
        return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)

    # [-] each cell as one number, ix · cells_y + iy
    cell = of_all("cell_x", np.int64) * shape[1] + of_all("cell_y", np.int64)
    order = np.argsort(cell, kind="stable")  # stable: a cell's entries keep the Sources' order
    entries = np.zeros(cell.size, SOURCE_ENTRY)
    cell_counts = np.array([source.cell_count for source in grid_sources], np.int64)  # [-]
    entries["source"] = np.repeat(np.arange(cell_counts.size), cell_counts)[order]
    for name in ("strength", "value_strength", "delay"):  # [u], [u], [rad]
        entries[name] = of_all(name, np.float64)[order]

    cells, entry_start = np.unique(cell[order], return_index=True)
    entry_end = np.append(entry_start[1:], cell.size)[: cells.size]
    # each cell's copies: every pair of a place along x and a place along y
    tile_x, local_x = copies_along_axis(cells // shape[1], shape[0], axis=0)
    tile_y, local_y = copies_along_axis(cells % shape[1], shape[1], axis=1)
    source_cell, copy_x, copy_y = np.nonzero((tile_x[:, :, None] >= 0) & (tile_y[:, None, :] >= 0))
    tiles_x, tiles_y = tile_counts(shape)
    tile = tile_x[source_cell, copy_x] * tiles_y + tile_y[source_cell, copy_y]
    by_tile = np.argsort(tile, kind="stable")
    tile_cells = np.zeros(tile.size, TILE_SOURCE_CELL)
    tile_cells["local_x"] = local_x[source_cell, copy_x][by_tile]
    tile_cells["local_y"] = local_y[source_cell, copy_y][by_tile]
    tile_cells["entry_start"] = entry_start[source_cell][by_tile]
    tile_cells["entry_end"] = entry_end[source_cell][by_tile]
    tile_starts = np.zeros(tiles_x * tiles_y + 1, np.int32)
    tile_starts[1:] = np.cumsum(np.bincount(tile, minlength=tiles_x * tiles_y))
    return PackedSources(_pack_signals(grid_sources), entries, tile_cells, tile_starts)
