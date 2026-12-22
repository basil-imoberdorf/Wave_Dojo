import time, numpy as np, taichi as ti, ctypes
from pathlib import Path
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium
from wave_dojo.solver.taichi_solver import *
from wave_dojo.solver.taichi_solver import _pack_box
from wave_dojo.solver import cuda_memory as cm
T=time.perf_counter
initialize_taichi()
p=load_project(Path(__file__).parent.parent/"repo_taichi/examples/plano_convex_lens.json")
med=Medium.from_rasterized(rasterize(p.scene), p.scene.design_wavelength, p.scene.sources)
s=TaichiSolver(med); s.load_sources(p.scene.sources, p.scene.design_wavelength)
s.step(4); s.synchronize()
def rate(name, f, n=1500):
    f(); s.synchronize(); R=[]
    for _ in range(3):
        t=T()
        for _ in range(n): f()
        a=T()-t; s.synchronize(); b=T()-t; R.append((a/n*1e6,b/n*1e6))
    print(f"{name:48s} queue {min(r[0] for r in R):6.1f} us, with GPU {min(r[1] for r in R):6.1f} us")
small=_pack_box(CellBox(0,2,0,2)); full=_pack_box(CellBox(0,1104,0,1104))
L0=s._launcher(False); L1=s._launcher(True)
k=[0]
for label,box in (("small box",small),("full box",full)):
    cm.queue_int64(s._box_address, box); s.synchronize()
    rate(f"kernel without Sources, {label}", L0); rate(f"kernel with Sources, {label}", L1)
rate("one queued memset (4 byte)", lambda: cm.queue_int32(s._step_address, 5))
rate("make_launch_context alone", lambda: L0._make_context())
rate("advanced_box, full", lambda: advanced_box(CellBox(0,1104,0,1104),500,1,s._source_cells,s.shape,s._closed_axes))
rate("advanced_box, growing", lambda: advanced_box(CellBox(100,1000,100,1000),500,1,s._source_cells,s.shape,s._closed_axes))
rate("step(1)", lambda: s.step(1))
rate("step(100)/100", lambda: s.step(100), 20)
@ti.kernel
def empty(): pass
@ti.kernel
def one_task(f: ti.template()):
    for i in range(128): 
        if i < 0: f[0,0]=1.0
from wave_dojo.solver.taichi_solver import _KernelLauncher
rate("empty kernel", _KernelLauncher(empty)); rate("one tiny task", _KernelLauncher(one_task, s._first_buffer))
class Cached(_KernelLauncher):
    def __init__(self,*a):
        super().__init__(*a); self._context=self._make_context()
    def __call__(self): self._launch(self._code, self._context)
def cached(l): 
    c=object.__new__(Cached); c.__dict__.update(l.__dict__); c._context=l._make_context(); return c
print("--- context made once")
rate("empty kernel", cached(_KernelLauncher(empty)))
for label,box in (("small box",small),("full box",full)):
    cm.queue_int64(s._box_address, box); s.synchronize()
    rate(f"kernel without Sources, {label}", cached(L0)); rate(f"kernel with Sources, {label}", cached(L1))
