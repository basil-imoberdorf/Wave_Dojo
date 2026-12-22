"""CudaSolver: the Solver interface with CUDA C kernels, several time steps per launch (prototype).

wave_kernels.cu holds the kernels, cuda_api.py the calls of the CUDA driver. The grid shape is a run-time
argument, so nothing is compiled when it changes."""
import ctypes as ct
import math
from pathlib import Path

import numba
import numpy as np

import cuda_api as cuda
from wave_dojo.solver.active_region import CellBox, SourceCells, advanced_box, nonzero_box
from wave_dojo.solver.interface import Medium, Quantity, Solver, SolverState
from wave_dojo.solver.rendering import (
    SMALLEST_AUTOMATIC_RANGE, AutomaticRange, RenderedImage, check_value_range, pack_colormap)
from wave_dojo.solver.scheme import (
    COURANT_SQUARED, LAPLACIAN_CENTRE_WEIGHT, LAPLACIAN_FAR_WEIGHT, LAPLACIAN_NEAR_WEIGHT)
from wave_dojo.solver.sources import PULSE_CUTOFF_IN_WIDTHS, grid_source

HERE = Path(__file__).parent
PALETTE_SIZE = 4096  # [-] distinct pairs (C, d_m): 12 bits


class Tile:
    """Shape of the block of cells that one block of threads advances: at most `steps` steps per launch,
    sx x sy cells with the halo, rx rows of threads (each owns sx / rx <= 8 cells)."""
    def __init__(self, steps=6, sx=64, sy=96, rx=8):
        self.K, self.SX, self.SY, self.RX = steps, sx, sy, rx
        self.TX, self.TY = sx - 4 * steps, sy - 4 * steps


class StepArguments(ct.Structure):
    _fields_ = [(n, ct.c_uint64) for n in (
        "current", "previous", "next_current", "next_previous", "intensity", "code", "palette",
        "sponge_x", "sponge_y", "tile_source_start", "tile_sources", "entries", "signals")] + [
        (n, ct.c_int) for n in ("cells_x", "cells_y", "tile_x", "tile_y", "tiles_y", "step_number", "steps")
    ] + [("intensity_rate", ct.c_float)]


class RenderArguments(ct.Structure):
    _fields_ = [(n, ct.c_uint64) for n in ("source", "output", "table", "largest")] + [
        (n, ct.c_int) for n in ("cells_x", "cells_y", "width", "height", "samples", "table_size")] + [
        (n, ct.c_float) for n in ("grid_left", "grid_bottom", "step_x", "step_y", "left", "bottom",
                                  "right", "top", "low", "scale", "divisor")]


SIGNAL = np.dtype([("kind", "i4"), ("phase_increment", "u4"), ("phase_offset", "u4"), ("start_integer", "i4"),
    ("start_fraction", "f4"), ("phase_per_step", "f4"), ("ramp_phase", "f4"), ("envelope_width", "f4"), ("envelope_centre", "f4")])
ENTRY = np.dtype([("source", "i4"), ("strength", "f4"), ("value_strength", "f4"), ("delay", "f4")])
TILE_SOURCE = np.dtype([("row", "u2"), ("column", "u2"), ("entry_start", "i4"), ("entry_end", "i4")])
CHUNKS = 8


@numba.njit(cache=True, parallel=True, nogil=True)
def _encode(c, d, pairs, counts, index):
    """Per chunk of rows, number the distinct pairs (1/n^2, sigma) in the order they appear."""
    X = c.shape[0]
    for chunk in numba.prange(CHUNKS):
        table = {}
        count = 0
        last_c = np.float32(-1); last_d = np.float32(-1); last = 0
        for ix in range(chunk * X // CHUNKS, (chunk + 1) * X // CHUNKS):
            for iy in range(c.shape[1]):
                if c[ix, iy] != last_c or d[ix, iy] != last_d:
                    last_c = c[ix, iy]; last_d = d[ix, iy]
                    key = (last_c, last_d)
                    if key in table:
                        last = table[key]
                    elif count < PALETTE_SIZE:
                        pairs[chunk, count, 0] = last_c; pairs[chunk, count, 1] = last_d
                        table[key] = count; last = count; count += 1
                    else:
                        counts[chunk] = -1
                index[ix, iy] = last
        if counts[chunk] == 0:
            counts[chunk] = count


@numba.njit(cache=True, parallel=True, nogil=True)
def _finish(c, renumber, index):
    """Chunk numbers -> palette numbers, plus the 4 bits "the +-1 neighbour is reflective: drop the +-2 one"."""
    X, Y = c.shape
    for chunk in numba.prange(CHUNKS):
        for ix in range(chunk * X // CHUNKS, (chunk + 1) * X // CHUNKS):
            east = c[(ix + 1) % X]; west = c[ix - 1]; here = c[ix]
            for iy in range(Y):
                north = here[iy + 1] if iy + 1 < Y else here[0]
                bits = (east[iy] == 0) | ((west[iy] == 0) << 1) | ((north == 0) << 2) | ((here[iy - 1] == 0) << 3)
                index[ix, iy] = renumber[chunk, index[ix, iy]] | (bits << 12)


@numba.njit(cache=True, parallel=True, nogil=True)
def _nonzero_where_reflective(c, u, v):
    bad = np.zeros(c.shape[0], np.bool_)
    for ix in numba.prange(c.shape[0]):
        for iy in range(c.shape[1]):
            if c[ix, iy] == 0 and (u[ix, iy] != 0 or v[ix, iy] != 0):
                bad[ix] = True
    return bad.any()


def _palette(pairs, medium):
    """(1/n^2, sigma) -> (C, d_m) with the same roundings as Medium.step_coefficient."""
    return (pairs.astype(np.float64) * (COURANT_SQUARED, medium.time_step / 2.0)).astype(np.float32)


def medium_code(medium):
    """(uint16 code per cell, palette of (C, d_m), number of distinct pairs)."""
    c = medium.coefficient
    pairs = np.empty((CHUNKS, PALETTE_SIZE, 2), np.float32); counts = np.zeros(CHUNKS, np.int64)
    index = np.empty(c.shape, np.uint16)
    _encode(c, medium.damping, pairs, counts, index)
    numbers = {}; renumber = np.zeros((CHUNKS, PALETTE_SIZE), np.uint16)
    for chunk in range(CHUNKS):
        for i in range(counts[chunk]):
            renumber[chunk, i] = numbers.setdefault(pairs[chunk, i].tobytes(), len(numbers))
    if counts.min() < 0 or len(numbers) > PALETTE_SIZE:  # hardly a real Scene: 28 bits of index, slower
        both = np.stack((c, medium.damping), axis=-1).view("V8")[..., 0]
        values, index = np.unique(both, return_inverse=True)
        index = index.reshape(c.shape).astype(np.uint32)
        for bit, (axis, shift) in enumerate(((0, -1), (0, 1), (1, -1), (1, 1))):
            index |= (np.roll(c, shift, axis) == 0).astype(np.uint32) << np.uint32(28 + bit)
        return index, _palette(values.view(np.float32).reshape(-1, 2), medium), len(values)
    _finish(c, renumber, index)
    return index, _palette(np.frombuffer(b"".join(numbers), np.float32).reshape(-1, 2), medium), len(numbers)


def _axis_matches(cells, tiles, inner, halo, size):
    """For each cell of an axis, the (tile, local index) pairs that hold it, padded with -1."""
    flat = ((np.arange(tiles)[:, None] * inner - halo + np.arange(size)) % cells).ravel()
    order = np.argsort(flat, kind="stable"); ordered = flat[order]
    slot = np.arange(ordered.size) - np.searchsorted(ordered, np.arange(cells))[ordered]
    out = np.full((cells, slot.max() + 1, 2), -1, np.int32)
    out[ordered, slot, 0] = order // size; out[ordered, slot, 1] = order % size
    return out


class GpuCheckpoint:
    """A Checkpoint that stays in GPU memory: u^n, u^(n-1) and I one after the other."""
    def __init__(self, solver):
        self.step_number, self.shape, self.box = solver._step_number, solver.shape, solver._active_box
        self.nbytes = 12 * self.shape[0] * self.shape[1]
        self.pointer = cuda.allocate(self.nbytes)
        for i, p in enumerate((solver._level(0), solver._level(1), solver._pointers["I"])):
            cuda.copy(self.part(i), p, self.nbytes // 3)
    def part(self, i): return ct.c_uint64(self.pointer.value + i * self.nbytes // 3)
    def __del__(self):
        cuda.cu.cuMemFree_v2(self.pointer)


class CudaSolver(Solver):
    _functions = {}

    def __init__(self, medium: Medium, tile: Tile = Tile()):
        cuda.start(); self.tile = tile; self._code_bytes = 0
        _, self._values, self._colours, self._sample = self._load_functions("unsigned short")
        self._medium = None; self._pointers = {}; self._source_pointers = {}; self._image = (0, None)
        self.load_medium(medium)

    def _load_functions(self, code_type):
        t = self.tile; key = (t.K, t.SX, t.SY, t.RX, code_type)
        if key not in CudaSolver._functions:
            source = (HERE / "wave_kernels.cu").read_text(encoding="utf-8")
            options = ("--gpu-architecture=compute_75", "-std=c++14", "-fmad=false",
                *(f"-D{n}={v}" for n, v in zip(("K", "SX", "SY", "RX", "CODE"), key)),
                f"-DPULSE_CUTOFF={PULSE_CUTOFF_IN_WIDTHS}f", f"-DCENTRE_WEIGHT=({LAPLACIAN_CENTRE_WEIGHT!r}f)",
                f"-DNEAR_WEIGHT={LAPLACIAN_NEAR_WEIGHT!r}f", f"-DFAR_WEIGHT=({LAPLACIAN_FAR_WEIGHT!r}f)",
                f"-DSMALLEST_RANGE={SMALLEST_AUTOMATIC_RANGE!r}f")
            module = cuda.load_module(cuda.compile_ptx(source, options, HERE / "ptx_cache"))
            CudaSolver._functions[key] = (cuda.function(module, "tile_step", 8 * t.SX * t.SY),
                *(cuda.function(module, n) for n in ("render_values", "render_colours", "sample_line")))
        return CudaSolver._functions[key]

    # Memory
    def load_medium(self, medium):
        if not isinstance(medium, Medium): raise TypeError(f"expected a Medium, got {type(medium).__name__}")
        X, Y = medium.shape
        if self._medium is None or medium.shape != self._medium.shape:
            self._free(self._pointers)
            sizes = dict.fromkeys(("a0", "a1", "b0", "b1", "I"), 4 * X * Y) | {
                "sponge_x": 4 * X, "sponge_y": 4 * Y}
            self._pointers = {name: cuda.allocate(size) for name, size in sizes.items()}
        code, palette, self.palette_size = medium_code(medium)
        if self._code_bytes != code.nbytes or self._pointers.get("code") is None:
            if "code" in self._pointers: cuda.free(self._pointers["code"])
            self._pointers["code"] = cuda.allocate(code.nbytes); self._code_bytes = code.nbytes
        if "palette" in self._pointers: cuda.free(self._pointers["palette"])
        self._pointers["palette"] = cuda.allocate(palette.nbytes)
        self._step_function = self._load_functions("unsigned short" if code.dtype == np.uint16 else "unsigned int")[0]
        for name, values in zip(("code", "palette", "sponge_x", "sponge_y"), (code, palette, *medium.sponge_half_damping())):
            cuda.upload(self._pointers[name], values)
        self._medium = medium; c = medium.coefficient
        self._closed_axes = (not (c[0].any() and c[-1].any()), not (c[:, 0].any() and c[:, -1].any()))
        self._rate = medium.intensity_rate()
        self._tiles = (math.ceil(X / self.tile.TX), math.ceil(Y / self.tile.TY)); self._matches = None
        self._windows = (); self._source_cells = (); self._grid_sources = ()
        self.reset()

    def _free(self, pointers):
        for p in pointers.values(): cuda.free(p)
        pointers.clear()

    def reset(self):
        self._check_open()
        for name in ("a0", "a1", "b0", "b1", "I"): cuda.clear(self._pointers[name], self.shape[0] * self.shape[1])
        self._pair = "a"; self._step_number = 0; self._active_box = None

    def _check_open(self):
        if self._medium is None: raise RuntimeError("this CudaSolver is closed")

    @property
    def medium(self):
        self._check_open(); return self._medium
    @property
    def step_number(self): return self._step_number
    @property
    def sources(self): return self._grid_sources
    def _level(self, age):
        """Pointer to u^n (age 0) or u^(n-1) (age 1)."""
        self._check_open(); return self._pointers[f"{self._pair}{age}"]

    def get_state(self):
        u, v = self._level(0), self._level(1)
        new = lambda p: cuda.download(p, np.empty(self.shape, np.float32))
        return SolverState(step_number=self._step_number, field=new(u), previous_field=new(v), intensity=new(self._pointers["I"]))

    def checkpoint(self): return GpuCheckpoint(self)

    def set_state(self, state):
        self._check_open(); n = self.shape[0] * self.shape[1]
        if state.shape != self.shape:
            raise ValueError(f"state has shape {state.shape}, the solver's grid is {self.shape}")
        targets = [self._pointers[name] for name in ("a0", "a1", "I")]
        if isinstance(state, GpuCheckpoint):
            for i, p in enumerate(targets): cuda.copy(p, state.part(i), 4 * n)
            box = state.box
        else:
            if _nonzero_where_reflective(self._medium.coefficient, state.field, state.previous_field):
                raise ValueError("u must be 0 in reflective cells (coefficient 0), in both time levels")
            for p, values in zip(targets, (state.field, state.previous_field, state.intensity)): cuda.upload(p, values)
            box = nonzero_box((state.field, state.previous_field, state.intensity))
        for name in ("b0", "b1"): cuda.clear(self._pointers[name], n)
        self._pair = "a"; self._step_number = state.step_number; self._active_box = box

    # Sources
    def load_sources(self, sources, design_wavelength):
        self._check_open(); self._free(self._source_pointers); t = self.tile
        gs = self._grid_sources = tuple(grid_source(s, self._medium, design_wavelength) for s in sources)
        signals = np.zeros(max(len(gs), 1), SIGNAL)
        for i, g in enumerate(gs):
            increment, offset = g.phase_fixed_point(); start = math.floor(g.start_steps)
            signals[i] = (int(g.signal_kind), increment, offset, start, g.start_steps - start, g.phase_per_step,
                g.ramp_phase, g.envelope_width, g.envelope_centre)
        joined = lambda name, dtype: np.concatenate([getattr(g, name) for g in gs]).astype(dtype) if gs else np.zeros(0, dtype)
        linear = joined("cell_x", np.int64) * self.shape[1] + joined("cell_y", np.int64)
        number = np.concatenate([np.full(g.cell_count, i) for i, g in enumerate(gs)] or [np.zeros(0)]).astype(np.int32)
        order = np.argsort(linear, kind="stable"); linear = linear[order]
        entries = np.zeros(linear.size, ENTRY); entries["source"] = number[order]
        for name in ("strength", "value_strength", "delay"): entries[name] = joined(name, np.float64)[order]
        first = np.ones(linear.size, bool); first[1:] = linear[1:] != linear[:-1]
        start = np.flatnonzero(first); end = np.append(start[1:], linear.size)[: start.size]
        # every tile that holds a Source cell, halo included, gets a list entry for it
        if self._matches is None:
            self._matches = (_axis_matches(self.shape[0], self._tiles[0], t.TX, 2 * t.K, t.SX),
                             _axis_matches(self.shape[1], self._tiles[1], t.TY, 2 * t.K, t.SY))
        x, y = np.divmod(linear[start], self.shape[1])
        mx, my = self._matches[0][x][:, :, None], self._matches[1][y][:, None, :]
        ok = (mx[..., 0] >= 0) & (my[..., 0] >= 0)
        pick = lambda values: np.broadcast_to(values, ok.shape)[ok]
        tile = pick(mx[..., 0]) * self._tiles[1] + pick(my[..., 0])
        items = np.zeros(tile.size, TILE_SOURCE)
        for name, values in zip(TILE_SOURCE.names, (mx[..., 1], my[..., 1], start[:, None, None], end[:, None, None])): items[name] = pick(values)
        starts = np.zeros(self._tiles[0] * self._tiles[1] + 1, np.int32)
        starts[1:] = np.cumsum(np.bincount(tile, minlength=starts.size - 1))
        self._source_pointers = {"signals": cuda.new_array(signals), "entries": cuda.new_array(entries),
            "tile_sources": cuda.new_array(items[np.argsort(tile, kind="stable")]), "tile_source_start": cuda.new_array(starts)}
        active = [(g, w) for g in gs if (w := g.active_steps()) is not None]
        self._windows = tuple(w for _, w in active)
        self._source_cells = tuple(SourceCells(CellBox(int(g.cell_x.min()), int(g.cell_x.max()) + 1,
            int(g.cell_y.min()), int(g.cell_y.max()) + 1), w[0]) for g, w in active)

    # Stepping
    def step(self, count=1):
        self._check_open()
        if not isinstance(count, int) or count < 0: raise ValueError(f"step count must be an integer >= 0, got {count!r}")
        t = self.tile; p = self._pointers
        a = StepArguments(cells_x=self.shape[0], cells_y=self.shape[1], tiles_y=self._tiles[1], intensity_rate=self._rate,
            intensity=p["I"].value, **{n: p[n].value for n in ("code", "palette", "sponge_x", "sponge_y")},
            **{n: v.value for n, v in self._source_pointers.items()})
        source_lists = a.tile_source_start; shared = 8 * t.SX * t.SY
        argument = (ct.c_void_p * 1)(ct.cast(ct.pointer(a), ct.c_void_p)); launch = cuda.cu.cuLaunchKernel
        while count > 0:
            k = min(count, t.K); n = self._step_number
            b = self._active_box = advanced_box(self._active_box, n, k, self._source_cells, self.shape, self._closed_axes)
            if b is not None:  # None: everything is and stays 0
                other = "b" if self._pair == "a" else "a"
                a.current, a.previous = p[self._pair + "0"].value, p[self._pair + "1"].value
                a.next_current, a.next_previous = p[other + "0"].value, p[other + "1"].value
                active = any(n + k > first and (last is None or n <= last) for first, last in self._windows)
                a.tile_source_start = source_lists if active else 0
                a.tile_x, a.tile_y = b.x_start // t.TX, b.y_start // t.TY
                a.step_number, a.steps = n, k
                cuda.check(launch(self._step_function, (b.y_stop - 1) // t.TY + 1 - a.tile_y, (b.x_stop - 1) // t.TX + 1 - a.tile_x, 1,
                    t.SY, t.RX, 1, shared, None, argument, None))
                self._pair = other
            self._step_number += k; count -= k

    def synchronize(self):
        self._check_open(); cuda.synchronize()

    # Reading
    def _quantity(self, quantity):
        return self._level(0) if Quantity(quantity) is Quantity.FIELD else self._pointers["I"]

    def sample_line(self, start, end, sample_count, quantity=Quantity.FIELD):
        self._check_open(); m = self._medium; coordinates = []
        if not isinstance(sample_count, int) or sample_count < 1: raise ValueError(f"sample_count must be an integer >= 1, got {sample_count!r}")
        for axis in (0, 1):
            g = (np.linspace(start[axis], end[axis], sample_count) - m.origin[axis]) / m.cell_size
            if g.min() < -1e-6 or g.max() > m.shape[axis] + 1e-6: raise ValueError("sample_line reaches outside the grid")
            coordinates.append(np.clip(g - 0.5, 0, m.shape[axis] - 1).astype(np.float32))
        b = [cuda.new_array(v) for v in (*coordinates, coordinates[0])]
        cuda.launch(self._sample, ((sample_count + 255) // 256, 1, 1), (256, 1, 1), self._quantity(quantity), *b,
            ct.c_int(m.shape[0]), ct.c_int(m.shape[1]), ct.c_int(sample_count))
        out = cuda.download(b[2], np.empty(sample_count, np.float32))
        for p in b: cuda.free(p)
        return out

    def render(self, view, output_size, quantity, colormap, value_range):
        g = self.render_geometry(view, output_size); automatic = isinstance(value_range, AutomaticRange)
        low, high = check_value_range(value_range.fallback if automatic else value_range); table = pack_colormap(colormap)
        n = g.width * g.height; words = n + table.size + 1
        if self._image[0] < words:
            if self._image[1]: cuda.free(self._image[1])
            self._image = (words, cuda.allocate(4 * words))
        out = self._image[1].value; table_at = out + 4 * n; largest = table_at + 4 * table.size
        cuda.upload(ct.c_uint64(table_at), table); cuda.clear(ct.c_uint64(largest), 1)
        a = RenderArguments(self._quantity(quantity).value, out, table_at, largest, g.cells_x, g.cells_y, g.width, g.height,
            g.samples_per_pixel, table.size, g.grid_left, g.grid_bottom, g.cells_per_pixel_x, g.cells_per_pixel_y,
            g.visible_left, g.visible_bottom, g.visible_right, g.visible_top, low, 1.0 / (high - low), value_range.divisor if automatic else 0.0)
        cuda.launch(self._values, ((g.width + 15) // 16, (g.height + 15) // 16, 1), (16, 16, 1), a)
        cuda.launch(self._colours, ((n + 255) // 256, 1, 1), (256, 1, 1), a)
        pixels = cuda.download(ct.c_uint64(out), np.empty((g.height, g.width), np.uint32))
        if automatic:
            top = cuda.download(ct.c_uint64(largest), np.empty(1, np.float32))[0] / np.float32(value_range.divisor)
            low, high = value_range.range_up_to(float(top) if top >= SMALLEST_AUTOMATIC_RANGE else 0.0)
        return RenderedImage(pixels=pixels.view(np.uint8).reshape(g.height, g.width, 4), value_range=(low, high))

    def close(self):
        self._free(self._pointers); self._free(self._source_pointers); self._medium = None
        if self._image[1]: cuda.free(self._image[1])
        self._image = (0, None)
