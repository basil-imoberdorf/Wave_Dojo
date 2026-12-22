"""The tiles that a box of cells touches (WP3.4), and the Sources sorted by tile (WP3.2), against
going through every cell of every tile."""

import numpy as np
import pytest
from test_solver_reference import SCENES, medium_of

from wave_dojo.solver import grid_source
from wave_dojo.solver.active_region import CellBox
from wave_dojo.solver.cuda_kernels import HALO_CELLS, INNER_CELLS, TILE_CELLS
from wave_dojo.solver.tile_sources import (
    copies_along_axis,
    pack_sources,
    tile_count,
    tile_counts,
    touched_tiles,
)


def test_a_box_touches_the_tiles_that_hold_its_cells():
    random = np.random.default_rng(3)
    shape = (161, 145)  # [-] cells
    edges = [np.sort(random.integers(0, [size, size], size=(50, 2))) for size in shape]
    for (x_start, x_last), (y_start, y_last) in zip(*edges, strict=True):
        box = CellBox(x_start, x_last + 1, y_start, y_last + 1)
        tiles_with_a_cell = {
            (ix // INNER_CELLS[0], iy // INNER_CELLS[1])
            for ix in range(x_start, x_last + 1)
            for iy in range(y_start, y_last + 1)
        }
        first_x, first_y, tiles_x, tiles_y = touched_tiles(box)
        assert tiles_with_a_cell == {
            (first_x + tile_x, first_y + tile_y)
            for tile_x in range(tiles_x)
            for tile_y in range(tiles_y)
        }
    whole_grid = CellBox(0, shape[0], 0, shape[1])
    assert touched_tiles(whole_grid) == (0, 0, *tile_counts(shape))
    assert tile_count(shape) == 5 * 3


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("cells", [1, 23, 40, 72, 100, 161])
def test_copies_along_an_axis_are_where_the_tiles_hold_them(axis, cells):
    indices = np.array([0, cells // 2, cells - 1, 0])
    tiles, positions = copies_along_axis(indices, cells, axis)
    for row, index in enumerate(indices):
        expected = {
            (tile, position)
            for tile in range(tile_counts((cells, cells))[axis])
            for position in range(TILE_CELLS[axis])
            if (tile * INNER_CELLS[axis] - HALO_CELLS + position) % cells == index
        }
        exists = tiles[row] >= 0
        found = list(zip(tiles[row][exists], positions[row][exists], strict=True))
        assert len(found) == len(expected) and set(found) == expected


@pytest.mark.parametrize("name", ["161 x 145, closed", "23 x 31, several times in one tile"])
def test_every_tile_lists_its_source_cells_with_all_their_entries(name):
    scene = SCENES[name]
    medium = medium_of(scene)
    sources = [grid_source(source, medium, scene.design_wavelength) for source in scene.sources]
    packed = pack_sources(sources, medium.shape)
    by_cell = {}  # (ix, iy) -> [(Source, strength, value strength, delay)], in the Sources' order
    for number, source in enumerate(sources):
        columns = (
            source.cell_x,
            source.cell_y,
            source.strength,
            source.value_strength,
            source.delay,
        )
        for ix, iy, *values in zip(*columns, strict=True):
            entry = (number, *(np.float32(value) for value in values))
            by_cell.setdefault((ix, iy), []).append(entry)
    assert max(len(entries) for entries in by_cell.values()) > 1  # Sources share cells
    tiles_x, tiles_y = tile_counts(medium.shape)
    assert packed.tile_starts.size == tiles_x * tiles_y + 1
    for tile_x in range(tiles_x):
        for tile_y in range(tiles_y):
            expected = {}
            for local_x in range(TILE_CELLS[0]):
                ix = (tile_x * INNER_CELLS[0] - HALO_CELLS + local_x) % medium.shape[0]
                for local_y in range(TILE_CELLS[1]):
                    iy = (tile_y * INNER_CELLS[1] - HALO_CELLS + local_y) % medium.shape[1]
                    if (ix, iy) in by_cell:
                        expected[local_x, local_y] = by_cell[ix, iy]
            tile = tile_x * tiles_y + tile_y
            cells = packed.tile_cells[packed.tile_starts[tile] : packed.tile_starts[tile + 1]]
            found = {
                (int(cell["local_x"]), int(cell["local_y"])): [
                    entry.item()
                    for entry in packed.entries[cell["entry_start"] : cell["entry_end"]]
                ]
                for cell in cells
            }
            assert len(cells) == len(expected)
            assert found == expected


def test_without_sources_every_tile_has_an_empty_list():
    packed = pack_sources([], (100, 100))
    assert packed.entries.size == packed.tile_cells.size == packed.signals.size == 0
    assert packed.tile_starts.tolist() == [0] * (3 * 2 + 1)
