"""Whole Precompute through the application's Simulation, with CudaSolver. Arguments: K SX SY RX"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import cuda_solver as cs
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import prepare_rasterizer
from wave_dojo.app.simulation import Simulation
from wave_dojo.app.calibration import load_calibration, default_calibration_path
tile = cs.Tile(*map(int, sys.argv[1:5])) if len(sys.argv) > 4 else cs.Tile()
R = Path(__file__).parent.parent; prepare_rasterizer()
sim = Simulation(load_calibration(default_calibration_path(), "cuda"), lambda m: cs.CudaSolver(m, tile))
for name in ("plano_convex_lens", "plano_convex_lens_2048"):
    p = load_project(R / f"repo/examples/{name}.json")
    r = [sim.precompute(p) for _ in range(8)]
    print(name, "Simulation.precompute, first on this grid %.3f, then" % r[0].elapsed_time, [round(x.elapsed_time, 3) for x in r[1:]], "Checkpoints", r[0].checkpoint_count)
    s = sim.solver; t0 = time.perf_counter(); s.reset(); s.step(r[0].total_steps); s.synchronize(); print("  stepping alone %.3f" % (time.perf_counter() - t0))
    t = []
    for _ in range(5): t0 = time.perf_counter(); st = s.get_state(); t.append(time.perf_counter() - t0)
    print("  get_state [ms]", [round(1000 * x, 1) for x in t], end="; "); t = []
    for _ in range(5): t0 = time.perf_counter(); s.set_state(st); s.synchronize(); t.append(time.perf_counter() - t0)
    print("set_state [ms]", [round(1000 * x, 1) for x in t], end="; "); t = []
    for _ in range(4): t0 = time.perf_counter(); g = s.checkpoint(); s.synchronize(); t.append(time.perf_counter() - t0)
    print("copy on the GPU [ms]", [round(1000 * x, 2) for x in t], flush=True)
import cuda_api as cuda, numpy as np
for name in ("plano_convex_lens", "plano_convex_lens_2048"):  # where the rest of the time goes
    from wave_dojo.raster import rasterize; from wave_dojo.solver import Medium
    p = load_project(R / f"repo/examples/{name}.json"); sc = p.scene; P = {}
    for _ in range(6):
        def lap(k, f, *a):
            t0 = time.perf_counter(); r = f(*a); sim.solver.synchronize(); P.setdefault(k, []).append(1000 * (time.perf_counter() - t0)); return r
        lap("estimate", sim.estimate, p); ras = lap("rasterize", rasterize, sc); med = lap("make Medium", Medium.from_rasterized, ras, sc.design_wavelength, sc.sources)
        lap("load Medium", sim.solver.load_medium, med); lap("load Sources", sim.solver.load_sources, sc.sources, sc.design_wavelength)
        lap("step", sim.solver.step, 2235 if "2048" not in name else 4470); c = lap("Checkpoint", sim.solver.checkpoint); lap("load Checkpoint", sim.solver.set_state, c)
    print(name, {k: round(float(np.median(v[1:])), 1) for k, v in P.items()})
