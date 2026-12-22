"""Temporal blocking inside Taichi (shared memory through ti.simt), without Sources, against TaichiSolver.
Arguments: K SX SY cells-per-thread"""
import sys, time
from pathlib import Path
import numpy as np, taichi as ti
sys.path.insert(0, str(Path(__file__).parent))
import cuda_solver as cs
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium, SolverState
from wave_dojo.solver.taichi_solver import TaichiSolver
from wave_dojo.solver.scheme import LAPLACIAN_CENTRE_WEIGHT as WC, LAPLACIAN_NEAR_WEIGHT as W1, LAPLACIAN_FAR_WEIGHT as W2
K, SX, SY, CPT = map(int, sys.argv[1:5]); H = 2 * K; TX, TY = SX - 2 * H, SY - 2 * H; TH = SX // CPT * SY; S = SX * SY
ti.init(arch=ti.cuda, default_fp=ti.f32, log_level=ti.WARN, saturating_grid_dim=8192, max_block_dim=max(TH, 128))
R = Path(__file__).parent.parent

@ti.kernel
def tiles(cur: ti.template(), prev: ti.template(), ncur: ti.template(), nprev: ti.template(), I: ti.template(), code: ti.template(),
          table: ti.template(), dx: ti.template(), dy: ti.template(), NX: ti.i32, NY: ti.i32, n0: ti.i32, steps: ti.i32, rate: ti.f32):
    X, Y = cur.shape
    ti.loop_config(block_dim=TH)
    for t in range(NX * NY * TH):
        pool = ti.simt.block.SharedArray((2 * S,), ti.f32)
        lane = t % TH; tile = t // TH; tx = tile // NY; ty = tile % NY
        col = lane % SY; first = lane // SY * CPT
        plain_y = ty * TY - H + col; gy = (plain_y + Y) % Y; px = tx * TX - H + first
        inner = col >= H and col < SY - H and plain_y < Y
        c = ti.Vector([0.0] * CPT); p = ti.Vector([0.0] * CPT); C = ti.Vector([0.0] * CPT)
        r = ti.Vector([0.0] * CPT); q = ti.Vector([0.0] * CPT); A = ti.Vector([0.0] * CPT); drop = ti.u32(0)
        for m in ti.static(range(CPT)):
            gx = (px + m + X) % X; w = ti.cast(code[gx, gy], ti.u32); d = dx[gx] + dy[gy]
            drop |= (w >> 12) << (4 * m); C[m] = table[w & 4095]; r[m] = 1.0 / (1.0 + d); q[m] = 1.0 - d
            c[m] = cur[gx, gy]; p[m] = prev[gx, gy]; pool[(first + m) * SY + col] = c[m]
            if inner and first + m >= H and first + m < SX - H and px + m < X: A[m] = I[gx, gy]
        ti.simt.block.sync()
        now = 0
        for j in range(1, steps + 1):
            g = 2 * j; o = now * S; e = (1 - now) * S
            if col >= g and col < SY - g and first + CPT > g and first < SX - g:
                a2 = 0.0; a1 = 0.0; b1 = 0.0; b2 = 0.0
                if first > 0: a2 = pool[o + (first - 2) * SY + col]; a1 = pool[o + (first - 1) * SY + col]
                if first + CPT < SX: b1 = pool[o + (first + CPT) * SY + col]; b2 = pool[o + (first + CPT + 1) * SY + col]
                line = [a2, a1] + [c[m] + 0.0 for m in range(CPT)] + [b1, b2]
                for m in ti.static(range(CPT)):
                    k = o + (first + m) * SY + col; bits = drop >> (4 * m)
                    near = line[m + 3] + line[m + 1] + pool[k + 1] + pool[k - 1]
                    far = ti.select(bits & 1, 0.0, line[m + 4]) + ti.select(bits & 2, 0.0, line[m]) + ti.select(bits & 4, 0.0, pool[k + 2]) + ti.select(bits & 8, 0.0, pool[k - 2])
                    v = (2.0 * line[m + 2] - q[m] * p[m] + C[m] * (2.0 * WC * line[m + 2] + W1 * near + W2 * far)) * r[m]
                    p[m] = line[m + 2]; c[m] = v; pool[e + (first + m) * SY + col] = v
            ti.simt.block.sync()
            if (n0 + j) % 2 == 0:
                for m in ti.static(range(CPT)): A[m] += rate * (c[m] * c[m] - A[m])
            now = 1 - now
        if inner:
            for m in ti.static(range(CPT)):
                if first + m >= H and first + m < SX - H and px + m < X:
                    ncur[px + m, gy] = c[m]; nprev[px + m, gy] = p[m]; I[px + m, gy] = A[m]

for name in ("plano_convex_lens", "plano_convex_lens_2048"):
    s = load_project(R / f"repo/examples/{name}.json").scene
    med = Medium.from_rasterized(rasterize(s), s.design_wavelength, s.sources); X, Y = med.shape
    z = np.load(R / f"states_{name}_501.npz"); state = SolverState(step_number=500, field=z["u"], previous_field=z["p"], intensity=z["i"] + 1e-20)
    index, palette, count = cs.medium_code(med)
    f = [ti.field(ti.f32, (X, Y)) for _ in range(5)]; code = ti.field(ti.u16, (X, Y)); table = ti.field(ti.f32, 4096); dx = ti.field(ti.f32, X); dy = ti.field(ti.f32, Y)
    code.from_numpy(index); table.from_numpy(np.pad(palette[:, 0], (0, 4096 - len(palette)))); [a.from_numpy(b) for a, b in zip((dx, dy), med.sponge_half_damping())]
    f[0].from_numpy(state.field); f[1].from_numpy(state.previous_field); f[4].from_numpy(state.intensity)
    NX, NY = -(-X // TX), -(-Y // TY); n = 500; pair = 0
    def run(count):
        global n, pair
        for _ in range(count // K):
            a, b = f[2 * pair:2 * pair + 2], f[2 - 2 * pair:4 - 2 * pair]
            tiles(*a, *b, f[4], code, table, dx, dy, NX, NY, n, K, med.intensity_rate()); n += K; pair = 1 - pair
    t = time.perf_counter(); run(2 * K); ti.sync(); first = time.perf_counter() - t
    old = TaichiSolver(med); old.set_state(state); old.step(2 * K + 240); run(240); u = old.get_state()
    print(name, "largest difference: u %.2g of %.3g, I %.2g" % (np.abs(f[2 * pair].to_numpy() - u.field).max(), np.abs(u.field).max(), np.abs(f[4].to_numpy() - u.intensity).max()), flush=True)
    rates = []
    for _ in range(4): t = time.perf_counter(); run(960); ti.sync(); rates.append(X * Y * 960 / (time.perf_counter() - t) / 1e9)
    print("  first launches (compile) %.2f s," % first, "G cell-updates/s", [round(v, 1) for v in rates], flush=True)
