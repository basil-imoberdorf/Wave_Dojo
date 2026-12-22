"""Compare CudaSolver with the saved states of TaichiSolver: fields and speed. Arguments: K SX SY RX"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import cuda_api as cuda, cuda_solver as cs
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium
R = Path(__file__).parent.parent; t = time.perf_counter
tile = cs.Tile(*map(int, sys.argv[1:5])) if len(sys.argv) > 4 else cs.Tile()
cuda.start(); names = sys.argv[5].split(",") if len(sys.argv) > 5 else ["plano_convex_lens"]
for name in names:
    s = load_project(R / f"repo/examples/{name}.json").scene
    med = Medium.from_rasterized(rasterize(s), s.design_wavelength, s.sources)
    t0 = t(); native = cs.CudaSolver(med, tile); print(name, med.shape, "first solver", round(t() - t0, 3), "s, palette", native.palette_size, "registers", cuda.attribute(native._step_function, 4), "max threads", cuda.attribute(native._step_function, 0), flush=True)
    for _ in range(3): t0 = t(); native.load_medium(med); native.synchronize(); a = t() - t0
    native.load_sources(s.sources, s.design_wavelength)
    for _ in range(3): t0 = t(); native.load_sources(s.sources, s.design_wavelength); b = t() - t0
    print(f"  load Medium {a * 1000:.1f} ms, Sources {b * 1000:.1f} ms")
    for n in (1, 2, 50, 501, 2235):
        native.step(n - native.step_number); b = native.get_state(); a = np.load(R / f"states_{name}_{n}.npz")
        print("  ", n, *(f"{k}: max {np.abs(a[k]).max():.4g}, largest difference {np.abs(a[k] - v).max():.2g};" for k, v in (("u", b.field), ("p", b.previous_field), ("i", b.intensity))))
    one = cs.CudaSolver(med, tile); one.load_sources(s.sources, s.design_wavelength)
    for _ in range(2235): one.step(1)
    print("  same bits with 1 step per launch and", tile.K, ":", one.get_state().is_identical_to(b)); one.close()
    times = []
    for _ in range(6):
        native.reset(); native.synchronize(); t0 = t(); native.step(2235); native.synchronize(); times.append(t() - t0)
    print("  native 2235 steps [ms]", [round(1000 * x, 1) for x in times], flush=True)
    native.close()
