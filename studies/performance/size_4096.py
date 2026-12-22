"""Native against Taichi at 4096²: argument native or taichi. The Lens example with its cells quartered."""
import sys, time
from dataclasses import replace
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium
R = Path(__file__).parent.parent
s = load_project(R / "repo/examples/plano_convex_lens_2048.json").scene; s = replace(s, cell_size=s.cell_size / 2)
med = Medium.from_rasterized(rasterize(s), s.design_wavelength, s.sources)
if sys.argv[1] == "native":
    import cuda_solver; so = cuda_solver.CudaSolver(med)
else:
    from wave_dojo.solver.taichi_solver import initialize_taichi, TaichiSolver; initialize_taichi(); so = TaichiSolver(med)
so.load_sources(s.sources, s.design_wavelength); so.step(60); so.synchronize(); t = []
for _ in range(2): so.reset(); so.synchronize(); a = time.perf_counter(); so.step(3000); so.synchronize(); t.append(time.perf_counter() - a)
print(sys.argv[1], med.shape, "3000 steps from rest", [round(x, 3) for x in t])
