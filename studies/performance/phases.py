"""Where the time of a Precompute goes. Times each part of Simulation._precompute separately."""
import sys, time, json
from pathlib import Path
import numpy as np
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize, prepare_rasterizer
from wave_dojo.solver import Medium
from wave_dojo.solver.taichi_solver import initialize_taichi, TaichiSolver
from wave_dojo.app.simulation import Simulation
from wave_dojo.app.calibration import load_calibration, default_calibration_path, measure_machine
from wave_dojo.app.estimates import estimate_precompute
from wave_dojo.solver import Quantity
EX = Path(__file__).parent.parent / "repo/examples"
t=time.perf_counter; t0=t(); arch=initialize_taichi(); prepare_rasterizer(); print("start", round(t()-t0,3))
cal = load_calibration(default_calibration_path(), arch.name); print("calibration cached:", cal is not None)
if cal is None: cal = measure_machine(arch.name, None)
print(cal)
sim = Simulation(cal)
def run(project, label):
    P={}
    def lap(name, f, *a):
        s=t(); r=f(*a); P[name]=P.get(name,0)+t()-s; return r
    whole=t()
    est=lap("estimate", sim.estimate, project); plan=est.checkpoint_plan
    ras=lap("rasterize", rasterize, project.scene)
    med=lap("make Medium", lambda: Medium.from_rasterized(ras, project.scene.design_wavelength, project.scene.sources))
    if sim._solver is None: sim._solver=lap("new solver", TaichiSolver, med)
    else: lap("load Medium", sim._solver.load_medium, med)
    sol=sim._solver
    lap("load Sources", sol.load_sources, project.scene.sources, project.scene.design_wavelength)
    lap("sync", sol.synchronize)
    marks=set(plan.checkpoint_steps); states=[]; n=0
    while n<plan.total_steps:
        stop=min([m for m in marks if m>n] or [plan.total_steps]); 
        while n<stop:
            c=min(200, stop-n)
            def go(): sol.step(c); sol.synchronize()
            lap("step", go); n+=c
        if n in marks: states.append(lap("Checkpoints", sol.get_state))
    lap("load a Checkpoint (seek)", sol.set_state, states[-1])
    total=t()-whole
    print(label, med.shape, "steps", plan.total_steps, "checkpoints", len(states), "interval", plan.interval, "total %.3f"%total, {k: round(v*1000,1) for k,v in P.items()}, flush=True)
    return states
for name in ("plano_convex_lens.json","plano_convex_lens_2048.json"):
    p=load_project(EX/name)[0] if isinstance(load_project(EX/name), tuple) else load_project(EX/name)
    for i in range(4): run(p, f"{name} run {i}")
    # as the application does it
    r=[sim.precompute(p).elapsed_time for _ in range(5)]
    print("Simulation.precompute", [round(x,3) for x in r])
