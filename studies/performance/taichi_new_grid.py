"""The first Precompute after a change of grid shape. usage: before|after"""
import sys, time, os
from dataclasses import replace
from pathlib import Path
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import prepare_rasterizer
import wave_dojo.solver.taichi_solver as new, wave_dojo.solver.taichi_solver_before as old
from wave_dojo.app.simulation import Simulation
from wave_dojo.app.calibration import load_calibration, default_calibration_path
EX = Path(__file__).parent.parent / "repo_taichi/examples"; T=time.perf_counter
label=sys.argv[1]; mod={"before":old,"after":new}[label]
arch=new.initialize_taichi(); prepare_rasterizer(); cal=load_calibration(default_calibration_path(), arch.name)
L={}
for m in ("__init__","load_medium","load_sources","get_state","set_state","step","synchronize","prepare_rendering"):
    f=getattr(mod.TaichiSolver,m)
    def g(self,*a,_f=f,_m=m):
        t=T(); r=_f(self,*a); L[_m]=L.get(_m,0)+(T()-t)*1e3; return r
    setattr(mod.TaichiSolver,m,g)
p=load_project(EX/"plano_convex_lens.json"); s=Simulation(cal, mod.TaichiSolver)
out=[]
for i,f in enumerate((1.0, 1.02, 1.05, 1.08)):
    q=replace(p, scene=replace(p.scene, cell_size=p.scene.cell_size*f))
    L.clear(); first=s.precompute(q).elapsed_time; parts={k:round(v) for k,v in L.items()}
    warm=min(s.precompute(q).elapsed_time for _ in range(3))
    print(f"{label} grid {i} {s.solver.shape}: first {first:.2f} s, warm {warm:.2f} s, extra {first-warm:.2f} s; first run's parts [ms] {parts}", flush=True)
s.close(); new.shutdown_taichi()
