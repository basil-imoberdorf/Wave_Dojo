"""A Precompute with previews gives the same Checkpoints and final state, bit for bit, as without."""
import time, sys
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import prepare_rasterizer
from wave_dojo.solver.taichi_solver import initialize_taichi
from wave_dojo.app.simulation import Simulation
initialize_taichi(); prepare_rasterizer()
for name in ("plano_convex_lens", "plano_convex_lens_2048"):
    project = load_project(f"C:/Users/basil/.claude/jobs/d45a75a6/tmp/perf/repo_app/examples/{name}.json")
    simulation = Simulation(); drawn = []
    simulation.precompute(project); a = [*simulation._store._states, simulation.solver.get_state()]
    result = simulation.precompute(project, preview=(result_step := round(0.9 * simulation.result.last_step), lambda solver: drawn.append(solver.step_number)))
    b = [*simulation._store._states, simulation.solver.get_state()]
    print(name, "states", len(a), len(b), "identical", all(x.is_identical_to(y) for x, y in zip(a, b, strict=True)), "previews", len(drawn), "last at", drawn[-1], "wanted", result_step, flush=True)
    simulation.close()
