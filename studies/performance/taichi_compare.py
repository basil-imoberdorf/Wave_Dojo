"""Whole Precomputes, solver before and after, alternated; same bits at every Checkpoint and at the end?"""
import sys, time, statistics, json
from pathlib import Path
import numpy as np
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize, prepare_rasterizer
from wave_dojo.solver import Medium
import wave_dojo.solver.taichi_solver as new, wave_dojo.solver.taichi_solver_before as old
from wave_dojo.app.simulation import Simulation
from wave_dojo.app.calibration import load_calibration, default_calibration_path
EX = Path(__file__).parent.parent / "repo_taichi/examples"; T=time.perf_counter
arch=new.initialize_taichi(); prepare_rasterizer(); cal=load_calibration(default_calibration_path(), arch.name)
names = sys.argv[1:] or ["plano_convex_lens","plano_convex_lens_2048"]
LAPS={}
def timed(cls):
    for m in ("load_medium","load_sources","get_state","set_state","step","synchronize"):
        f=getattr(cls,m)
        def g(self,*a,_f=f,_m=m):
            t=T(); r=_f(self,*a); LAPS[_m]=LAPS.get(_m,0)+(T()-t)*1e3; return r
        setattr(cls,m,g)
timed(new.TaichiSolver); timed(old.TaichiSolver)
for name in names:
    project=load_project(EX/f"{name}.json"); sims={}; firsts={}
    for label,mod in (("before",old),("after",new)):
        t=T(); s=Simulation(cal, mod.TaichiSolver); s.precompute(project); firsts[label]=T()-t; sims[label]=s
    times={"before":[],"after":[]}; laps={"before":[],"after":[]}
    for i in range(7):
        for label in times:
            LAPS.clear(); times[label].append(sims[label].precompute(project).elapsed_time); laps[label].append(dict(LAPS))
    a,b=(sims[l] for l in ("before","after"))
    same=all(x.is_identical_to(y) for x,y in zip(a._store._states,b._store._states,strict=True)) and a.solver.get_state().is_identical_to(b.solver.get_state())
    print(f"{name} {a.solver.shape}: same bits {same} ({a._store.count} Checkpoints + end)")
    for label in times:
        parts={k:round(statistics.median(l.get(k,0) for l in laps[label]),1) for k in laps[label][0]}
        print(f"   {label:6s} first run {firsts[label]:.2f} s, warm median {statistics.median(times[label])*1e3:.0f} ms ({min(times[label])*1e3:.0f}-{max(times[label])*1e3:.0f}); parts [ms] {parts}", flush=True)
    seeks={}
    for label,s in sims.items():
        L=[]
        for _ in range(9):
            t=T(); s.solver.set_state(s._store._states[-1]); s.solver.synchronize(); L.append((T()-t)*1e3)
        seeks[label]=round(statistics.median(L),1)
    print("   load a Checkpoint [ms]", seeks)
    for s in sims.values(): s.close()
