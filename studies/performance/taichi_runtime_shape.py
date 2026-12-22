"""The step kernel on fixed-capacity flat fields with the grid shape as a run-time value: speed and bits."""
import sys, time, statistics
from pathlib import Path
import numpy as np, taichi as ti
sys.path.insert(0, str(Path(__file__).parent.parent / "repo_taichi/benchmarks"))
import bench_solver as b
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium
from wave_dojo.solver.taichi_solver import *
from wave_dojo.solver.taichi_solver import _in_box, _next_value, _KernelLauncher, _pack_box
from wave_dojo.solver.scheme import *
from wave_dojo.solver.medium_palette import medium_palette
T=time.perf_counter
@ti.kernel
def step_flat(field: ti.template(), previous: ti.template(), intensity: ti.template(), mat: ti.template(), tC: ti.template(), td: ti.template(),
              sx: ti.template(), sy: ti.template(), update: ti.template(), shape: ti.template(), rate: ti.template(), box: ti.template()):
    for i in field:
        cx = shape[0]; cy = shape[1]
        if i < cx * cy:
            ix = i // cy; iy = i - ix * cy
            if _in_box(box[None], ix, iy):
                m = ti.cast(mat[i], ti.i32)
                d = sx[ix] + sy[iy] + td[m]
                total = cx * cy
                east = ti.select(ix + 1 < cx, i + cy, i + cy - total); west = ti.select(ix > 0, i - cy, i - cy + total)
                north = ti.select(iy + 1 < cy, i + 1, i + 1 - cy); south = ti.select(iy > 0, i - 1, i - 1 + cy)
                east2 = ti.select(ix + 2 < cx, i + 2 * cy, i + 2 * cy - total); west2 = ti.select(ix > 1, i - 2 * cy, i - 2 * cy + total)
                north2 = ti.select(iy + 2 < cy, i + 2, i + 2 - cy); south2 = ti.select(iy > 1, i - 2, i - 2 + cy)
                near = field[east] + field[west] + field[north] + field[south]
                far = (ti.select(mat[east] != 0, field[east2], 0.0) + ti.select(mat[west] != 0, field[west2], 0.0)
                       + ti.select(mat[north] != 0, field[north2], 0.0) + ti.select(mat[south] != 0, field[south2], 0.0))
                lap = 2.0 * LAPLACIAN_CENTRE_WEIGHT * field[i] + LAPLACIAN_NEAR_WEIGHT * near + LAPLACIAN_FAR_WEIGHT * far
                nv = _next_value(field[i], previous[i], tC[m], d, lap)
                previous[i] = nv
                if ti.static(update): intensity[i] += rate[None] * (nv * nv - intensity[i])
initialize_taichi()
for n, capacities in ((1024, (1<<20, 3<<19, 1<<21)), (2048, (1<<22, 3<<21, 1<<23))):
    steps = {1024: 3000, 2048: 1500}[n]
    medium = Medium.from_rasterized(rasterize(b.benchmark_scene(n, False)), b.DESIGN_WAVELENGTH)
    solver = TaichiSolver(medium); state = b.initial_state(medium)
    index, c, s_ = medium_palette(medium.coefficient, medium.damping)
    ref=None
    def report(name, run, fields):
        global ref
        run(20); ti.sync(); R=[]
        for _ in range(5):
            t=T(); run(steps//5); ti.sync(); R.append(n*n*(steps//5)/(T()-t)/1e9)
        out=[f.to_numpy().reshape(-1)[:n*n] for f in fields]
        if ref is None: ref=out
        same=all(np.array_equal(x.view(np.uint32),y.view(np.uint32)) for x,y in zip(ref,out))
        print(f"{n}² {name:34s} median {statistics.median(R):6.2f} G/s ({min(R):.2f}-{max(R):.2f}) same bits {same}", flush=True)
    solver.set_state(state); report("compile-time shape", solver.step, (solver._first_buffer, solver._second_buffer, solver._intensity))
    for cap in capacities:
        a, bb, I = (ti.field(ti.f32, cap) for _ in range(3)); mat = ti.field(ti.u8, cap)
        sx, sy = ti.field(ti.f32, 8192), ti.field(ti.f32, 8192); shape = ti.field(ti.i32, 2); shape[0]=n; shape[1]=n
        def pad(x, size, dt): o=np.zeros(size, dt); o[:x.size]=x.reshape(-1); return o
        a.from_numpy(pad(state.field, cap, np.float32)); bb.from_numpy(pad(state.previous_field, cap, np.float32)); I.from_numpy(pad(state.intensity, cap, np.float32)); mat.from_numpy(pad(index, cap, np.uint8))
        px, py = medium.sponge_half_damping(); sx.from_numpy(pad(px, 8192, np.float32)); sy.from_numpy(pad(py, 8192, np.float32))
        box = ti.field(ti.i64, ()); box[None] = _pack_box(CellBox(0, n, 0, n))
        t=T(); L=[_KernelLauncher(step_flat, f, p, I, mat, solver._step_coefficient, solver._half_damping, sx, sy, u, shape, solver._rate_value, box) for f,p,u in ((a,bb,False),(bb,a,True))]; tc=T()-t
        pos=[0]
        def run(k):
            for _ in range(k): L[pos[0]&1](); pos[0]+=1
        report(f"run-time shape, capacity {cap/n/n:.2f}x", run, (a, bb, I))
    solver.close()
