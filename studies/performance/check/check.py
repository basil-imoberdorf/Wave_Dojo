"""Orchestrator's own check. Args: present|native  output folder. Time of whole Precomputes, and the state after all steps."""
import sys, time
from pathlib import Path
import numpy as np
import wave_dojo
kind, out = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, str(out.parent / "proto"))
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import prepare_rasterizer
from wave_dojo.app.simulation import Simulation
from wave_dojo.app.calibration import load_calibration, default_calibration_path
prepare_rasterizer()
calibration = load_calibration(default_calibration_path(), "cuda")
if kind == "native":
    import cuda_solver
    sim = Simulation(calibration, lambda medium: cuda_solver.CudaSolver(medium))
else:
    from wave_dojo.solver.taichi_solver import initialize_taichi
    initialize_taichi()
    sim = Simulation(calibration)
print(kind, "from", Path(wave_dojo.__file__).parents[2].name)
for name in ("plano_convex_lens", "plano_convex_lens_2048", "concave_mirror", "double_slit", "prism"):
    project = load_project(out.parent / f"repo/examples/{name}.json")
    times = []
    for _ in range(6 if "convex" in name else 2):
        start = time.perf_counter(); result = sim.precompute(project); sim.solver.synchronize()
        times.append(time.perf_counter() - start)
    state = sim.solver.get_state()
    np.savez(out / f"{kind}_{name}.npz", field=state.field, previous=state.previous_field, intensity=state.intensity, step=state.step_number)
    print(f"  {name:24s} steps {state.step_number}  first {times[0]:.3f} s, then {np.min(times[1:]):.3f} to {np.max(times[1:]):.3f} s", flush=True)
