"""
2D linear wave equation  u_tt = c^2 (u_xx + u_yy)  with a leapfrog scheme in Taichi.

Optimisations compared to the original version:
  * Two fields instead of three: u^{n+1} overwrites u^{n-1} in place, roles swap each step
    (no extra copy kernel / memory pass).
  * Interior-only ndrange -> no boundary branches in the hot loop.
  * Rendering stays on the GPU: colormap computed in a kernel, displayed with GGUI (ti.ui).
  * Many solver steps per rendered frame, so the GPU is never blocked by drawing.
  * Race-free initialisation (two top-level loops, which Taichi runs one after the other).

Needs Taichi, which this project no longer installs. From the project's folder:
  uv run --with taichi==1.7.4 python reference/wave_taichi.py

Usage:
  python wave_taichi.py            # interactive window
  python wave_taichi.py --bench    # solver only, no window, prints timing
"""

import argparse
import time

import numpy as np
import taichi as ti

parser = argparse.ArgumentParser()
parser.add_argument("--bench", action="store_true", help="run solver only and time it")
parser.add_argument("--cpu", action="store_true", help="force CPU backend")
args = parser.parse_args()

ti.init(arch=ti.cpu if args.cpu else ti.gpu, default_fp=ti.f32)

# --------------------------------------------------
# Configuration
# --------------------------------------------------
L_x, L_y = 20.0, 10.0          # domain size
dx = dy = 0.01                 # grid spacing
c = 0.5                        # wave speed
dt = 0.01                      # time step
n_t = 2000                     # total number of time steps

PERIODIC_Y = True              # True: periodic in y (clean plane wave); False: u = 0 on y-edges

A = 1.0                        # amplitude
wavelength = 2.0
x_start = 2.0                  # left end of the initial packet
k = 2.0 * np.pi / wavelength   # wavenumber

STEPS_PER_FRAME = 10           # solver steps per rendered frame (must be even)
WINDOW_RES = (1400, 700)       # display size; the image is scaled to fit

n_x = int(round(L_x / dx)) + 1
# For periodic y the last point would duplicate the first, so drop it.
n_y = int(round(L_y / dy)) + (0 if PERIODIC_Y else 1)

C_x_sq = (c * dt / dx) ** 2
C_y_sq = (c * dt / dy) ** 2
courant = np.sqrt(C_x_sq + C_y_sq)
print(f"Grid {n_x} x {n_y} = {n_x * n_y / 1e6:.2f} M cells, Courant number = {courant:.3f}")
if courant > 1.0:
    print("WARNING: Courant number > 1, the scheme is unstable.")

assert STEPS_PER_FRAME % 2 == 0

# --------------------------------------------------
# Fields
# --------------------------------------------------
U = ti.field(ti.f32, shape=(n_x, n_y))       # u^n
U_prev = ti.field(ti.f32, shape=(n_x, n_y))  # u^{n-1}, overwritten with u^{n+1}
img = ti.Vector.field(3, ti.f32, shape=(n_x, n_y))
vmax = ti.field(ti.f32, shape=())

# "wildfire" colormap (slanCM), 65 anchors sampled from the reference bar, low -> high.
# Diverging with black at the centre (anchor 32), so u = 0 is black, troughs green, crests yellow.
WILDFIRE = np.array([
    [0.569, 0.992, 0.149], [0.498, 0.961, 0.247], [0.431, 0.929, 0.306],
    [0.373, 0.894, 0.353], [0.318, 0.859, 0.392], [0.275, 0.824, 0.424],
    [0.235, 0.788, 0.451], [0.204, 0.753, 0.471], [0.178, 0.719, 0.486],
    [0.157, 0.684, 0.498], [0.146, 0.648, 0.505], [0.134, 0.612, 0.509],
    [0.125, 0.577, 0.510], [0.114, 0.545, 0.510], [0.106, 0.513, 0.506],
    [0.094, 0.482, 0.502], [0.081, 0.450, 0.501], [0.069, 0.421, 0.497],
    [0.057, 0.389, 0.490], [0.051, 0.353, 0.486], [0.057, 0.323, 0.482],
    [0.075, 0.288, 0.478], [0.101, 0.252, 0.467], [0.125, 0.216, 0.443],
    [0.141, 0.184, 0.396], [0.137, 0.157, 0.337], [0.125, 0.133, 0.274],
    [0.106, 0.106, 0.215], [0.086, 0.082, 0.160], [0.059, 0.055, 0.110],
    [0.031, 0.031, 0.059], [0.012, 0.008, 0.016], [0.000, 0.000, 0.000],
    [0.008, 0.004, 0.008], [0.043, 0.020, 0.035], [0.086, 0.035, 0.075],
    [0.129, 0.051, 0.110], [0.176, 0.066, 0.149], [0.219, 0.078, 0.184],
    [0.271, 0.082, 0.216], [0.318, 0.082, 0.247], [0.369, 0.078, 0.275],
    [0.417, 0.071, 0.294], [0.468, 0.063, 0.302], [0.517, 0.063, 0.302],
    [0.563, 0.077, 0.296], [0.605, 0.104, 0.284], [0.643, 0.135, 0.272],
    [0.676, 0.171, 0.256], [0.709, 0.203, 0.240], [0.741, 0.242, 0.224],
    [0.769, 0.278, 0.208], [0.797, 0.314, 0.196], [0.825, 0.351, 0.180],
    [0.848, 0.393, 0.164], [0.872, 0.434, 0.144], [0.896, 0.476, 0.128],
    [0.916, 0.519, 0.108], [0.929, 0.561, 0.090], [0.945, 0.604, 0.075],
    [0.961, 0.651, 0.063], [0.973, 0.698, 0.059], [0.980, 0.749, 0.067],
    [0.984, 0.800, 0.086], [0.988, 0.847, 0.094],
], dtype=np.float32)

N_LUT = 256
_t = np.linspace(0.0, 1.0, N_LUT)
_a = np.linspace(0.0, 1.0, len(WILDFIRE))
lut_np = np.stack([np.interp(_t, _a, WILDFIRE[:, ch]) for ch in range(3)], axis=1).astype(np.float32)
lut = ti.Vector.field(3, ti.f32, shape=N_LUT)
lut.from_numpy(lut_np)

# y-range of updated nodes: all rows if periodic, interior only otherwise
J0 = 0 if PERIODIC_Y else 1
J1 = n_y if PERIODIC_Y else n_y - 1


@ti.func
def jp(j):
    r = j + 1
    if ti.static(PERIODIC_Y):
        r = (j + 1) % n_y
    return r


@ti.func
def jm(j):
    r = j - 1
    if ti.static(PERIODIC_Y):
        r = (j - 1 + n_y) % n_y
    return r


# --------------------------------------------------
# Initialisation
# --------------------------------------------------
@ti.kernel
def initialize():
    # Loop 1: displacement u^0, a single sine cycle with a sin^2 window
    for i, j in U:
        s = i * dx - x_start
        u = 0.0
        if 0.0 <= s <= wavelength:
            u = A * ti.sin(k * s) * ti.sin(0.5 * k * s) ** 2
        U[i, j] = u
        U_prev[i, j] = 0.0

    # Loop 2 (runs after loop 1 has finished): u^{-1} from a backward Taylor expansion
    #   u^{-1} = u^0 - dt * v + 0.5 dt^2 c^2 lap(u^0),   v = -c du/dx  (right-travelling)
    for i, j in ti.ndrange((1, n_x - 1), (J0, J1)):
        s = i * dx - x_start
        v = 0.0
        if 0.0 <= s <= wavelength:
            w = ti.sin(0.5 * k * s)
            du_dx = A * k * (ti.cos(k * s) * w * w + ti.sin(k * s) * w * ti.cos(0.5 * k * s))
            v = -c * du_dx
        u = U[i, j]
        lap = (U[i + 1, j] - 2.0 * u + U[i - 1, j]) / dx**2 \
            + (U[i, jp(j)] - 2.0 * u + U[i, jm(j)]) / dy**2
        U_prev[i, j] = u - dt * v + 0.5 * dt**2 * c**2 * lap


# --------------------------------------------------
# Leapfrog step: reads u (= u^n) and u_prev (= u^{n-1}), writes u^{n+1} into u_prev.
# This works in place because u^{n-1} is only read at the node being written.
# --------------------------------------------------
@ti.kernel
def step(u: ti.template(), u_prev: ti.template()):
    for i, j in ti.ndrange((1, n_x - 1), (J0, J1)):
        uc = u[i, j]
        u_prev[i, j] = (2.0 * uc - u_prev[i, j]
                        + C_x_sq * (u[i + 1, j] - 2.0 * uc + u[i - 1, j])
                        + C_y_sq * (u[i, jp(j)] - 2.0 * uc + u[i, jm(j)]))


def advance(n_pairs):
    """Run 2*n_pairs steps; afterwards U holds the latest state again."""
    for _ in range(n_pairs):
        step(U, U_prev)   # U_prev <- u^{n+1}
        step(U_prev, U)   # U      <- u^{n+2}


# --------------------------------------------------
# Colormap on the GPU
# --------------------------------------------------
@ti.kernel
def colorize():
    vmax[None] = 1e-6
    for i, j in U:
        ti.atomic_max(vmax[None], ti.abs(U[i, j]))
    for i, j in U:
        s = 0.5 + 0.5 * U[i, j] / vmax[None]       # [-max, max] -> [0, 1], u = 0 -> 0.5
        idx = ti.min(ti.cast(s * (N_LUT - 1) + 0.5, ti.i32), N_LUT - 1)
        img[i, j] = lut[idx]


# --------------------------------------------------
# Main
# --------------------------------------------------
initialize()

if args.bench:
    # warm-up: triggers JIT compilation of both template instantiations
    advance(1)
    initialize()
    ti.sync()

    t0 = time.perf_counter()
    advance(n_t // 2)
    ti.sync()
    t = time.perf_counter() - t0
    updates = (n_x - 2) * (J1 - J0) * (n_t // 2 * 2)
    print(f"{n_t} steps in {t:.3f} s  ->  {updates / t / 1e9:.2f} G cell-updates/s")
else:
    window = ti.ui.Window("2D Wave Simulation", WINDOW_RES, vsync=False)
    canvas = window.get_canvas()

    steps_done = 0
    t0 = time.perf_counter()
    while window.running and steps_done < n_t:
        advance(STEPS_PER_FRAME // 2)
        steps_done += STEPS_PER_FRAME
        colorize()
        canvas.set_image(img)
        window.show()
    ti.sync()
    print(f"{steps_done} steps in {time.perf_counter() - t0:.2f} s (including rendering)")