# Needs Taichi, which this project no longer installs. From the project's folder:
#   uv run --with taichi==1.7.4 python reference/Taichi_Test.py

import taichi as ti
import numpy as np

ti.init(arch=ti.gpu)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

L_x = 20.0
L_y = 10.0

dx = 0.01
dy = 0.01

n_x = int(round(L_x / dx)) + 1
n_y = int(round(L_y / dy)) + 1

c = 0.5
dt = 0.01
n_t = 2000

A = 1.0
wavelength = 2.0
x_start = 2.0

k = 2.0 * np.pi / wavelength

C_x_sq = (c * dt / dx)**2
C_y_sq = (c * dt / dy)**2

print("Courant number:", np.sqrt(C_x_sq + C_y_sq))


# --------------------------------------------------
# Taichi fields
# --------------------------------------------------

U = ti.field(dtype=ti.f32, shape=(n_x, n_y))
U_old = ti.field(dtype=ti.f32, shape=(n_x, n_y))
U_new = ti.field(dtype=ti.f32, shape=(n_x, n_y))


# --------------------------------------------------
# Initialization
# --------------------------------------------------

@ti.kernel
def initialize():

    for i, j in U:

        x = i * dx
        s = x - x_start

        u = 0.0
        v = 0.0

        # One smoothly windowed sinusoidal cycle
        if 0.0 <= s <= wavelength:

            phase = k * s

            window = ti.sin(0.5 * k * s)**2

            u = A * ti.sin(phase) * window

            # Analytical spatial derivative
            du_dx = A * (
                k * ti.cos(phase) * window
                + k * ti.sin(phase)
                * ti.sin(0.5 * k * s)
                * ti.cos(0.5 * k * s)
            )

            # Right-traveling wave
            v = -c * du_dx

        U[i, j] = u

        # Periodic boundary in y, fixed boundary in x.
        # The wave is independent of y.
        if i == 0 or i == n_x - 1:
            U_old[i, j] = 0.0
        else:

            # Discrete Laplacian
            jp = (j + 1) % n_y
            jm = (j - 1 + n_y) % n_y

            lap = (
                (U[i+1, j] - 2*u + U[i-1, j]) / dx**2
                + (U[i, jp] - 2*u + U[i, jm]) / dy**2
            )

            # Taylor expansion backwards in time
            U_old[i, j] = (
                u - dt*v + 0.5*dt**2*c**2*lap
            )


# --------------------------------------------------
# Wave propagation
# --------------------------------------------------

@ti.kernel
def advance_wave():

    for i, j in U:

        if i == 0 or i == n_x - 1:
            U_new[i, j] = 0.0
            
        elif j == 0 or j == n_y - 1:
            U_new[i, j] = 0.0
            
        else:

            #jp = (j + 1) % n_y
            #jm = (j - 1 + n_y) % n_y

            U_new[i, j] = (
                2.0 * U[i, j] - U_old[i, j]

                + C_x_sq * (
                    U[i+1, j] - 2.0*U[i, j] + U[i-1, j]
                )

                + C_y_sq * (
                    U[i, j+1] - 2.0*U[i, j] + U[i, j-1]
                )
            )


@ti.kernel
def update_fields():

    for i, j in U:
        U_old[i, j] = U[i, j]
        U[i, j] = U_new[i, j]


# --------------------------------------------------
# Visualization
# --------------------------------------------------
import time
initialize(); ti.sync()
t0 = time.perf_counter()
for _ in range(n_t):
    advance_wave(); update_fields()
ti.sync()
print(time.perf_counter() - t0)

initialize()

gui = ti.GUI(
    "2D Wave Simulation",
    res=(n_x, n_y),
    background_color=0x000000
)

for step in range(n_t):

    advance_wave()
    update_fields()

    if step % 5 == 0:

        #gui.set_image(U)
        gui.contour(U, normalize=True)
        gui.show()

