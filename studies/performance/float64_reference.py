"""Which solver is closer to the exact arithmetic? Both against the same scheme in float64 (Numba), 501 steps."""
import sys, time
from pathlib import Path
import numba, numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import cuda_solver as cs
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium
R = Path(__file__).parent.parent
@numba.njit(parallel=True)
def step(u, p, c, dx, dy):
    X, Y = u.shape
    for i in numba.prange(X):
        for k in range(Y):
            e, w, n, s = (i + 1) % X, (i - 1) % X, (k + 1) % Y, (k - 1) % Y
            far = 0.0
            if c[e, k] > 0: far += u[(i + 2) % X, k]
            if c[w, k] > 0: far += u[(i - 2) % X, k]
            if c[i, n] > 0: far += u[i, (k + 2) % Y]
            if c[i, s] > 0: far += u[i, (k - 2) % Y]
            L = -5.0 * u[i, k] + 16 / 12 * (u[e, k] + u[w, k] + u[i, n] + u[i, s]) - far / 12
            d = dx[i] + dy[k]
            p[i, k] = (2 * u[i, k] - (1 - d) * p[i, k] + c[i, k] * L) / (1 + d)
for name in ("plano_convex_lens", "concave_mirror"):
    s = load_project(R / f"repo/examples/{name}.json").scene
    med = Medium.from_rasterized(rasterize(s), s.design_wavelength, s.sources)
    n = cs.CudaSolver(med); n.load_sources(s.sources, s.design_wavelength)
    c = med.step_coefficient().astype(float); dx, dy = (v.astype(float) for v in med.sponge_half_damping())
    u = np.zeros(med.shape); p = np.zeros(med.shape); t = time.perf_counter()
    for m in range(501):
        step(u, p, c, dx, dy); u, p = p, u
        for g in n.sources: np.add.at(u, (g.cell_x, g.cell_y), g.increment(m))
    n.step(501); b = n.get_state().field; a = np.load(R / f"states_{name}_501.npz")["u"]
    print(name, "after 501 steps, max |u| %.3g: largest error of Taichi %.2e, native %.2e; rms %.2e, %.2e" % (np.abs(u).max(), np.abs(a - u).max(), np.abs(b - u).max(), np.sqrt(np.mean((a - u) ** 2)), np.sqrt(np.mean((b - u) ** 2))), "%.1f s" % (time.perf_counter() - t), flush=True)
