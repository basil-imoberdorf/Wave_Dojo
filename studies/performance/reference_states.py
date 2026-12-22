"""Save the present solver's states of the examples, to compare other solvers with."""
import sys, time
from pathlib import Path
import numpy as np
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium
from wave_dojo.solver.taichi_solver import initialize_taichi, TaichiSolver
R = Path(__file__).parent.parent; initialize_taichi()
for name in ("plano_convex_lens", "double_slit", "prism", "concave_mirror", "plano_convex_lens_2048"):
    s = load_project(R / f"repo/examples/{name}.json").scene
    old = TaichiSolver(Medium.from_rasterized(rasterize(s), s.design_wavelength, s.sources)); old.load_sources(s.sources, s.design_wavelength)
    for n in (1, 2, 50, 501, 2235):
        old.step(n - old.step_number); a = old.get_state()
        np.savez(R / f"states_{name}_{n}.npz", u=a.field, p=a.previous_field, i=a.intensity)
    if "2048" not in name or True:
        t = []
        for _ in range(4):
            old.reset(); old.synchronize(); t0 = time.perf_counter(); old.step(2235); old.synchronize(); t.append(round(1000 * (time.perf_counter() - t0), 1))
        print(name, old.shape, "Taichi 2235 steps [ms]", t, flush=True)
    old.close()
