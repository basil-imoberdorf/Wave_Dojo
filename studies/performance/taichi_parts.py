import time, statistics, cProfile, pstats, io, numpy as np, taichi as ti
from pathlib import Path
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize, prepare_rasterizer
import sys; rr=sys.modules["wave_dojo.raster.rasterize"]
from wave_dojo.solver import Medium
from wave_dojo.solver.taichi_solver import *
from wave_dojo.solver.medium_palette import medium_palette
from wave_dojo.solver import cuda_memory as cm
from wave_dojo.solver.sources import grid_source
T=time.perf_counter; initialize_taichi(); prepare_rasterizer()
def med(name,f,n=9):
    f(); R=[]
    for _ in range(n): t=T(); f(); R.append((T()-t)*1e3)
    print(f"   {name:46s} {statistics.median(R):7.2f} ms ({min(R):.2f}-{max(R):.2f})", flush=True)
for ex,total in (("plano_convex_lens",2235),("plano_convex_lens_2048",4470)):
    p=load_project(Path(__file__).parent.parent/f"repo_taichi/examples/{ex}.json"); sc=p.scene
    ras=rasterize(sc); mk=lambda: Medium.from_rasterized(ras, sc.design_wavelength, sc.sources); m=mk(); print(ex, m.shape)
    med("rasterize", lambda: rasterize(sc))
    lay=ras.layout
    med("  of which _rasterize_visible (Numba)", lambda: rr._rasterize_visible(sc, lay))
    vis=rr._rasterize_visible(sc, lay)
    med("  of which _apply_edges (NumPy)", lambda: rr._apply_edges(lay, *vis[:3], ras.sponge_damping_max))
    med("Medium.from_rasterized", mk)
    med("palette (Numba, one thread)", lambda: medium_palette(m.coefficient, m.damping))
    s=TaichiSolver(m); med("load_medium (all)", lambda: s.load_medium(m))
    med("load_sources (all)", lambda: s.load_sources(sc.sources, sc.design_wavelength))
    gs=tuple(grid_source(x, m, sc.design_wavelength) for x in sc.sources)
    med("  of which grid_source (NumPy)", lambda: [grid_source(x, m, sc.design_wavelength) for x in sc.sources])
    med("  of which upload", lambda: s._source_buffer.upload(gs, m.shape[1]))
    def run(chunk):
        s.reset(); n=0
        while n<total:
            c=min(chunk,total-n); s.step(c); s.synchronize(); n+=c
    for chunk in (total, 1000, 300, 100, 30, 10): med(f"all steps, synchronize every {chunk}", lambda: run(chunk), 5)
    size=4*m.shape[0]*m.shape[1]; import ctypes
    a=ctypes.c_uint64(); t=T(); cm._check(cm._cuda().cuMemAlloc_v2(ctypes.byref(a), 3*size)); print(f"   GPU allocation for one Checkpoint {(T()-t)*1e3:.2f} ms")
    ad=[s._addresses[f] for f in (s._first_buffer,s._second_buffer,s._intensity)]
    med("Checkpoint kept on the GPU (3 copies)", lambda: ([cm.copy_on_gpu(a.value+i*size, ad[i], size) for i in range(3)], ti.sync()))
    med("get_state (driver, new host arrays)", s.get_state); st=s.get_state()
    med("set_state (driver)", lambda: (s.set_state(st), ti.sync()))
    cm._cuda().cuMemFree_v2(a); s.close()
