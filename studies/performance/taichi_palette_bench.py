"""Kernel variants for the medium: float32 C and d fields against a palette index. Same bits?"""
import sys, time, statistics
from pathlib import Path
import numpy as np, numba, taichi as ti
sys.path.insert(0, str(Path(__file__).parent.parent / "repo_taichi/benchmarks"))
import bench_solver as b
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium
import wave_dojo.solver.taichi_solver as ts
from wave_dojo.solver.taichi_solver import initialize_taichi, TaichiSolver, _in_box, _next_value, _KernelLauncher, _pack_box
from wave_dojo.solver.scheme import *
from wave_dojo.solver.active_region import CellBox

@numba.njit(cache=True, nogil=True)
def build_palette(C, d, code, table_C, table_d, use_mask):
    """code: low 12 bits palette index, bits 12-15: the +-1 neighbour (E, W, N, S) is not reflective.
    Returns the number of entries, or -1 when there are too many."""
    nx, ny = C.shape
    count = 0
    # open-addressing hash of the pair of bit patterns
    slots = np.full(16384, -1, np.int32)
    Cb = C.view(np.uint32); db = d.view(np.uint32)
    last_c = np.uint32(0); last_d = np.uint32(0); last_i = -1
    for i in range(nx):
        for j in range(ny):
            c = Cb[i, j]; e = db[i, j]
            if last_i >= 0 and c == last_c and e == last_d:
                index = last_i
            else:
                h = (np.uint64(c) * np.uint64(2654435761) ^ np.uint64(e) * np.uint64(40503)) >> np.uint64(7)
                h = np.int64(h & np.uint64(16383))
                while True:
                    index = slots[h]
                    if index < 0:
                        if count == table_C.size: return -1
                        index = count; slots[h] = count
                        table_C[count] = C[i, j]; table_d[count] = d[i, j]; count += 1
                        break
                    if table_C.view(np.uint32)[index] == c and table_d.view(np.uint32)[index] == e: break
                    h = (h + 1) & 16383
                last_c = c; last_d = e; last_i = index
            code[i, j] = index
    if use_mask:
        for i in range(nx):
            e = i + 1 if i + 1 < nx else 0
            w = i - 1 if i > 0 else nx - 1
            for j in range(ny):
                n = j + 1 if j + 1 < ny else 0
                s = j - 1 if j > 0 else ny - 1
                m = (C[e, j] > 0) | ((C[w, j] > 0) << 1) | ((C[i, n] > 0) << 2) | ((C[i, s] > 0) << 3)
                code[i, j] |= m << 12
    return count

@ti.func
def laplacian_mask(field, code, ix, iy):
    cx, cy = field.shape
    east = (ix + 1) % cx; west = (ix + cx - 1) % cx; north = (iy + 1) % cy; south = (iy + cy - 1) % cy
    near = field[east, iy] + field[west, iy] + field[ix, north] + field[ix, south]
    far = (ti.select((code & 0x1000) != 0, field[(ix + 2) % cx, iy], 0.0)
           + ti.select((code & 0x2000) != 0, field[(ix + 2 * cx - 2) % cx, iy], 0.0)
           + ti.select((code & 0x4000) != 0, field[ix, (iy + 2) % cy], 0.0)
           + ti.select((code & 0x8000) != 0, field[ix, (iy + 2 * cy - 2) % cy], 0.0))
    return 2.0 * LAPLACIAN_CENTRE_WEIGHT * field[ix, iy] + LAPLACIAN_NEAR_WEIGHT * near + LAPLACIAN_FAR_WEIGHT * far

@ti.func
def laplacian_u8(field, code, ix, iy):
    cx, cy = field.shape   # reflective = index 0
    east = (ix + 1) % cx; west = (ix + cx - 1) % cx; north = (iy + 1) % cy; south = (iy + cy - 1) % cy
    near = field[east, iy] + field[west, iy] + field[ix, north] + field[ix, south]
    far = (ti.select(code[east, iy] != 0, field[(ix + 2) % cx, iy], 0.0)
           + ti.select(code[west, iy] != 0, field[(ix + 2 * cx - 2) % cx, iy], 0.0)
           + ti.select(code[ix, north] != 0, field[ix, (iy + 2) % cy], 0.0)
           + ti.select(code[ix, south] != 0, field[ix, (iy + 2 * cy - 2) % cy], 0.0))
    return 2.0 * LAPLACIAN_CENTRE_WEIGHT * field[ix, iy] + LAPLACIAN_NEAR_WEIGHT * near + LAPLACIAN_FAR_WEIGHT * far

@ti.kernel
def step_palette(field: ti.template(), previous_field: ti.template(), intensity: ti.template(),
                 code: ti.template(), table_C: ti.template(), table_d: ti.template(),
                 sx: ti.template(), sy: ti.template(), update_intensity: ti.template(), variant: ti.template(),
                 intensity_rate: ti.f32, active_box: ti.i64):
    for ix, iy in field:
        if _in_box(active_box, ix, iy):
            word = ti.cast(code[ix, iy], ti.i32)
            index = word
            if ti.static(variant != "u8"): index = word & 0xFFF
            C = table_C[index]
            d = (sx[ix] + sy[iy])
            if ti.static(variant != "nodamp"): d += table_d[index]
            lap = 0.0
            if ti.static(variant == "u8"): lap = laplacian_u8(field, code, ix, iy)
            else: lap = laplacian_mask(field, word, ix, iy)
            next_value = _next_value(field[ix, iy], previous_field[ix, iy], C, d, lap)
            previous_field[ix, iy] = next_value
            if ti.static(update_intensity):
                intensity[ix, iy] += intensity_rate * (next_value * next_value - intensity[ix, iy])

initialize_taichi()
sizes = [int(s) for s in sys.argv[1:]] or [1024, 2048]
for n in sizes:
    steps = {1024: 3000, 2048: 1500, 4096: 400}[n]
    for stop in (False, True):
        medium = Medium.from_rasterized(rasterize(b.benchmark_scene(n, stop)), b.DESIGN_WAVELENGTH)
        solver = TaichiSolver(medium); state = b.initial_state(medium)
        C = medium.step_coefficient(); d = medium.material_half_damping()
        table_C = np.zeros(4096, np.float32); table_d = np.zeros(4096, np.float32); code = np.zeros(C.shape, np.uint16)
        for _ in range(3):
            t = time.perf_counter(); count = build_palette(C, d, code, table_C, table_d, True); t = time.perf_counter() - t
        # u8 variant: a palette whose entry 0 is reflective
        t8C = np.zeros(4096, np.float32); t8d = np.zeros(4096, np.float32); code8 = np.zeros(C.shape, np.uint16)
        count8 = build_palette(C, d, code8, t8C, t8d, False)
        order = np.arange(4096); z = int(np.flatnonzero(t8C[:count8] == 0)[0]); assert z == 0 or True
        fields = {}
        ftC = ti.field(ti.f32, 4096); ftd = ti.field(ti.f32, 4096); ftC.from_numpy(table_C); ftd.from_numpy(table_d)
        f16 = ti.field(ti.u16, C.shape); f16.from_numpy(code)
        f8 = ti.field(ti.u8, C.shape); f8.from_numpy(code8.astype(np.uint8))
        f8C = ti.field(ti.f32, 256); f8d = ti.field(ti.f32, 256); f8C.from_numpy(t8C[:256]); f8d.from_numpy(t8d[:256])
        print(f"{n}² stop={stop}: palette {count} entries, reflective index {z}, built in {t*1e3:.1f} ms")
        box = _pack_box(CellBox(0, n, 0, n))
        ref = None
        for name in ("now", "u16", "nodamp", "u8", "now", "u16", "nodamp", "u8"):
            if name == "nodamp" and stop: continue
            if name == "u8" and (count8 > 256 or z != 0): continue
            solver.set_state(state)
            if name == "now":
                run = solver.step
            else:
                a, bb = solver._first_buffer, solver._second_buffer
                cd, tc, td = (f8, f8C, f8d) if name == "u8" else (f16, ftC, ftd)
                L = [_KernelLauncher(step_palette, f, p, solver._intensity, cd, tc, td, solver._sponge_half_damping_x, solver._sponge_half_damping_y, u, name, 0.5, 0)
                     for f, p, u in ((a, bb, False), (bb, a, True))]
                pos = [0]
                def run(k):
                    for _ in range(k):
                        L[pos[0] & 1](solver._intensity_rate, box); pos[0] += 1
            run(20); ti.sync()
            rates = []
            for _ in range(5):
                t0 = time.perf_counter(); run(steps // 5); ti.sync(); rates.append(n * n * (steps // 5) / (time.perf_counter() - t0) / 1e9)
            out = [solver._first_buffer.to_numpy(), solver._second_buffer.to_numpy(), solver._intensity.to_numpy()]
            if ref is None: ref = out
            same = all(np.array_equal(x.view(np.uint32), y.view(np.uint32)) for x, y in zip(ref, out))
            print(f"   {name:7s} median {statistics.median(rates):6.2f} G/s ({min(rates):.2f}-{max(rates):.2f}) same bits {same}", flush=True)
        solver.close()
