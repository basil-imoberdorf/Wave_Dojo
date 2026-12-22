"""Throughput of CudaSolver for many tile shapes, whole grid active."""
import sys, time, statistics
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import cuda_api as cuda, cuda_solver as cs
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium, SolverState
R = Path(__file__).parent.parent; cuda.start()
configs = [tuple(map(int, c.split(","))) for c in sys.argv[1:]]
meds = []
for name in ("plano_convex_lens", "plano_convex_lens_2048"):
    s = load_project(R / f"repo/examples/{name}.json").scene
    meds.append((s, Medium.from_rasterized(rasterize(s), s.design_wavelength, s.sources)))
for c in configs:
    line = f"K={c[0]:2d} tile {c[1]:3d}x{c[2]:3d} threads {c[3]*c[2]:4d}: "
    try:
        for s, med in meds:
            so = cs.CudaSolver(med, cs.Tile(*c)); so.load_sources(s.sources, s.design_wavelength)
            z = np.zeros(med.shape, np.float32); so.set_state(SolverState(step_number=0, field=z, previous_field=z, intensity=z + 1e-20))
            n = 960 if med.shape[0] > 2000 else 1920; so.step(48); so.synchronize(); rates = []
            for _ in range(4): t = time.perf_counter(); so.step(n); so.synchronize(); rates.append(z.size * n / (time.perf_counter() - t) / 1e9)
            regs = (cuda.attribute(so._step_function, 4), 'local bytes', cuda.attribute(so._step_function, 3)); so.close()
            line += f" {med.shape[0]}²: {statistics.median(rates):5.1f} G/s ({min(rates):.1f}-{max(rates):.1f})"
        print(line, "registers", regs, flush=True)
    except Exception as e: print(line, "failed:", str(e)[:100], flush=True)
