"""The Medium in the form the CUDA step kernel reads: a 2-byte code per cell and a table (ADR 0007).

The step kernel needs three things about a cell's material: C = c²Δt²/dx², the absorbing
Materials' d_m = σΔt/2, and which ±2 neighbours to leave out because the ±1 neighbour between is
reflective (SPEC §3.3). As numbers that is 8 bytes per cell plus a look at four neighbours. But a
Scene has few different materials: one pair (C, d_m) per glass, and up to 16 mixtures with vacuum
along its outline. So the pairs go into a table, and each cell stores

    bits 0–11   the number of its pair in the table
    bit 12      leave out the neighbour at ix + 2, because the cell at ix + 1 is reflective
    bit 13      the same for ix − 2 and ix − 1
    bit 14      the same for iy + 2 and iy + 1
    bit 15      the same for iy − 2 and iy − 1

The table holds the exact values, so nothing is rounded. 12 bits allow 4,096 different pairs. More
is an error (``TooManyMaterialValuesError``).

Going through all cells is a hot loop on the CPU (4.9 million of them at 2048²), so it is done with
Numba on all cores (ADR 0004). ``tests/test_solver_material_codes.py`` has the same in plain NumPy.
The pairs are numbered in ascending order of their bits, so the result doesn't depend on how the
work was divided.
"""

from dataclasses import dataclass

import numba
import numpy as np

from wave_dojo.solver.cuda_kernels import MATERIAL_NUMBER_BITS, MAXIMUM_MATERIAL_VALUES
from wave_dojo.solver.interface import Medium
from wave_dojo.solver.scheme import COURANT_SQUARED

_CHUNKS = 8  # [-] parts of the grid that are numbered independently, one per CPU thread
_HASH_BITS = MATERIAL_NUMBER_BITS + 1  # [-] so that the hash table is at most half full
_HASH_SLOTS = 1 << _HASH_BITS  # [-]
_HASH_FACTOR = np.uint64(0x9E3779B97F4A7C15)  # 2⁶⁴ / golden ratio: spreads similar keys
_HASH_SHIFT = np.uint64(64 - _HASH_BITS)


class TooManyMaterialValuesError(ValueError):
    """A Scene has more different materials than a cell's code can number."""

    def __init__(self) -> None:
        super().__init__(
            f"the Scene has more than {MAXIMUM_MATERIAL_VALUES:,} different material values, "
            "which is the most the solver can hold. Every glass counts at least 16 times, because "
            "of the mixtures along its outline. Use fewer different refractive indices or "
            "absorption lengths."
        )


@dataclass(frozen=True, eq=False)
class MaterialCodes:
    """A Medium's 1/n² and absorbing Materials' σ, encoded (module docstring)."""

    codes: np.ndarray  # uint16 per cell, indexed [ix, iy]
    table: np.ndarray  # [-] float32 (count, 2): C and d_m of each pair


@numba.njit(cache=True, parallel=True, nogil=True)
def _number_pairs(coefficient, damping, pairs, counts, numbers):
    """Number the different pairs (1/n², σ), separately in each chunk of columns.

    Args:
        coefficient, damping: uint32, the bits of 1/n² [-] and σ [1/s] per cell.
        pairs: receives each chunk's pairs as uint64, 1/n² in the upper half, in the order they
            appear. Shape (chunks, MAXIMUM_MATERIAL_VALUES).
        counts: receives how many pairs each chunk has, or −1 if there are too many.
        numbers: receives per cell the number of its pair within its chunk.
    """
    cells_x, cells_y = coefficient.shape
    for chunk in numba.prange(_CHUNKS):
        # A hash table: a pair's bits give the slot where its number is stored, or the next free one
        slots = np.full(_HASH_SLOTS, -1, np.int32)
        count = 0
        last_pair = np.uint64(0)
        last_number = -1  # [-] none yet
        for ix in range(chunk * cells_x // _CHUNKS, (chunk + 1) * cells_x // _CHUNKS):
            for iy in range(cells_y):
                upper, lower = np.uint64(coefficient[ix, iy]), np.uint64(damping[ix, iy])
                pair = (upper << np.uint64(32)) | lower
                if pair != last_pair or last_number < 0:  # most cells are like the one before
                    slot = np.int64((pair * _HASH_FACTOR) >> _HASH_SHIFT)
                    while slots[slot] >= 0 and pairs[chunk, slots[slot]] != pair:
                        slot = (slot + 1) % _HASH_SLOTS
                    if slots[slot] < 0:
                        if count == MAXIMUM_MATERIAL_VALUES:
                            count = -1
                            break
                        pairs[chunk, count] = pair
                        slots[slot] = count
                        count += 1
                    last_pair = pair
                    last_number = slots[slot]
                numbers[ix, iy] = last_number
            if count < 0:
                break
        counts[chunk] = count


@numba.njit(cache=True, parallel=True, nogil=True)
def _finish_codes(coefficient, table_numbers, codes):
    """Turn each chunk's numbers into numbers of the table, and add the four bits.

    Args:
        coefficient: 1/n² [-] per cell. 0 marks a reflective one.
        table_numbers: per chunk and pair the number in the table.
        codes: the chunks' numbers per cell, replaced by the codes.
    """
    cells_x, cells_y = coefficient.shape
    for chunk in numba.prange(_CHUNKS):
        for ix in range(chunk * cells_x // _CHUNKS, (chunk + 1) * cells_x // _CHUNKS):
            here = coefficient[ix]
            east = coefficient[ix + 1 if ix + 1 < cells_x else 0]  # indices wrap around
            west = coefficient[ix - 1 if ix > 0 else cells_x - 1]
            for iy in range(cells_y):
                north = here[iy + 1 if iy + 1 < cells_y else 0]
                south = here[iy - 1 if iy > 0 else cells_y - 1]
                leave_out = (
                    (east[iy] == 0.0)
                    | ((west[iy] == 0.0) << 1)
                    | ((north == 0.0) << 2)
                    | ((south == 0.0) << 3)
                )
                codes[ix, iy] = table_numbers[chunk, codes[ix, iy]] | (
                    leave_out << MATERIAL_NUMBER_BITS
                )


def encode_materials(medium: Medium) -> MaterialCodes:
    """Encode a Medium. Raises TooManyMaterialValuesError above 4,096 different pairs."""
    coefficient, damping = medium.coefficient, medium.damping
    pairs = np.empty((_CHUNKS, MAXIMUM_MATERIAL_VALUES), np.uint64)
    counts = np.zeros(_CHUNKS, np.int64)
    codes = np.empty(medium.shape, np.uint16)
    _number_pairs(coefficient.view(np.uint32), damping.view(np.uint32), pairs, counts, codes)
    if counts.min() < 0:
        raise TooManyMaterialValuesError
    # the chunks' tables become one, sorted and without repetitions
    table_pairs, table_numbers = np.unique(
        np.concatenate([pairs[chunk, : counts[chunk]] for chunk in range(_CHUNKS)]),
        return_inverse=True,
    )
    if table_pairs.size > MAXIMUM_MATERIAL_VALUES:
        raise TooManyMaterialValuesError
    renumbering = np.zeros(pairs.shape, np.uint16)
    chunk_ends = np.cumsum(counts)
    for chunk, end in enumerate(chunk_ends):
        renumbering[chunk, : counts[chunk]] = table_numbers[end - counts[chunk] : end]
    _finish_codes(coefficient, renumbering, codes)
    # [-] 1/n² and [1/s] σ, back from the bits, then the same roundings as
    # Medium.step_coefficient and Medium.material_half_damping
    values = np.stack((table_pairs >> np.uint64(32), table_pairs & np.uint64(0xFFFFFFFF)), axis=-1)
    values = np.ascontiguousarray(values.astype(np.uint32)).view(np.float32).astype(np.float64)
    table = (values * (COURANT_SQUARED, medium.time_step / 2.0)).astype(np.float32)  # [-]
    return MaterialCodes(codes=codes, table=table)
