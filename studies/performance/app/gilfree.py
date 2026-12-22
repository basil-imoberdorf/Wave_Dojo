
import ctypes, time, threading, sys
from wave_dojo.solver.taichi_solver import initialize_taichi, TaichiSolver
import taichi as ti, numpy as np
from wave_dojo.solver import Medium
initialize_taichi(); cuda = ctypes.WinDLL("nvcuda.dll")
m = Medium(coefficient=np.ones((2208,2208)), damping=np.zeros((2208,2208)), cell_size=5e-8, intensity_time_constant=1e-14)
s = TaichiSolver(m); st = s.get_state(); i = np.full((2208,2208),1e-20,np.float32); from wave_dojo.solver import SolverState
s.set_state(SolverState(step_number=0, field=i, previous_field=i, intensity=i)); s.step(10); s.synchronize()
c = ctypes.c_void_p(); print("get", cuda.cuCtxGetCurrent(ctypes.byref(c)), c.value)
longest = [0.0]; stop = False
def other():
    last = time.perf_counter()
    while not stop:
        time.sleep(0.0005); now = time.perf_counter(); longest[0] = max(longest[0], now - last); last = now
threading.Thread(target=other, daemon=True).start()
for mode in ("ti.sync", "cuCtxSynchronize", "ti.sync", "cuCtxSynchronize"):
    time.sleep(0.05); worst = []; t = []
    for _ in range(10):
        s.step(110); longest[0] = 0; a = time.perf_counter()
        if mode != "ti.sync": r = cuda.cuCtxSynchronize()
        b = time.perf_counter(); ti.sync(); t.append((round(1e3*(b-a),1), round(1e3*(time.perf_counter()-b),2))); worst.append(longest[0])
    print(mode, "return", r if mode != "ti.sync" else "", "longest wait of another thread during the sync [ms]", round(1e3*max(worst),1), t[:3], flush=True)
stop = True
