"""Copy bandwidth of the GPU, start-up cost of the native solver, throughput with an absorbing Material."""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent / "repo/benchmarks"))
import cuda_api as cuda, cuda_solver as cs, bench_solver as bs
from wave_dojo.raster import rasterize, prepare_rasterizer
from wave_dojo.solver import Medium
t = time.perf_counter; a = t(); cuda.start(); print("CUDA context %.3f s" % (t() - a)); prepare_rasterizer()
n = 512 * 2**20; p, q = cuda.allocate(n), cuda.allocate(n); cuda.copy(p, q, n); cuda.synchronize(); r = []
for _ in range(5): a = t(); [cuda.copy(p, q, n) for _ in range(4)]; cuda.synchronize(); r.append(8 * n / (t() - a) / 1e9)
print("copy on the GPU, read + write [GB/s]", [round(x) for x in r]); cuda.free(p); cuda.free(q)
for absorbing in (False, True):
    sc = bs.benchmark_scene(2208, absorbing); med = Medium.from_rasterized(rasterize(sc), bs.DESIGN_WAVELENGTH)
    a = t(); so = cs.CudaSolver(med); so.synchronize(); first = t() - a
    so.set_state(bs.initial_state(med)); so.load_sources(bs.benchmark_sources(sc), bs.DESIGN_WAVELENGTH); so.step(60); so.synchronize(); r = []
    for _ in range(5): a = t(); so.step(960); so.synchronize(); r.append(2208**2 * 960 / (t() - a) / 1e9)
    print("absorbing Material" if absorbing else "no absorbing Material", "with Sources [G/s]", [round(x, 1) for x in r], "solver ready after %.3f s, palette %d" % (first, so.palette_size)); so.close()
