# Fourth-order Laplacian in space, leapfrog in time stays

The 5-point Laplacian (SPEC §3.3) makes waves too slow, and in glass the error comes mostly from space: at 20 cells per vacuum wavelength the worst phase-velocity error is 2.3·10⁻³ in vacuum and 7.4·10⁻³ in glass with n = 1.5, so glass acts like a slightly higher index and every Lens focuses short. We therefore replace it with the fourth-order Laplacian (weights −1, 16, −30, 16, −1 over 12 along each axis) and keep second-order leapfrog in time, at 95% of the new stability limit, c₀Δt/dx ≤ √(3/8). The study `studies/fourth_order_laplacian.py` (WP1.14; it needs Taichi, so it is only under the git tag `last-taichi` now) found:

- **V3 Lens focus**, distance of the intensity peak from the exact-physics peak, in % of f: the current scheme is 3.1% off at 20 cells/λ (the example Projects) and needs about 38 cells/λ for 1%. The fourth-order stencil is 3.4%, 1.6% and 0.9% off at 8, 10 and 12 cells/λ, and converges to the same −0.2% residual as the current scheme.
- **Speed at equal accuracy:** the same V3 error as today at 8.2 instead of 20 cells/λ, which is 12.5× fewer cell-updates (cells × steps ∝ N³/ν). The kernel stays bound by memory bandwidth: both move 28 bytes per cell-update, and the fourth-order one ran at 0.97× the speed of the current one at 2048² (13.2 against 13.5 G cell-updates/s). Net speed-up about 12×, and 30× for 1% of f.
- **Curved Mirrors** are staircased with either stencil, so a coarser grid makes them rougher. At 10 cells/λ the fourth-order focus is closer to the converged one than today's (0.9% against 1.6% of f) with 2% less peak amplitude. At 8 cells/λ the roughness starts to show (−4% amplitude).
- **The stencil reaches two cells**, so a reflective layer one cell thick leaks 1.5–8% of the amplitude (more at normal incidence and coarse grids). Two cells don't leak, measured down to rounding.

The new default is **10 cells per vacuum wavelength**: about half today's V3 error, mirrors as good as today, and about 6.7× faster than today's 20 cells/λ, with 4× less GPU and Checkpoint memory per Scene. The time saved can instead buy Scenes twice as large in each direction.

This partly reverses [ADR 0003](0003-qualitative-fidelity-target.md), which listed higher-order stencils as a deliberate omission. The qualitative fidelity target stands: the fourth-order stencil gives the same picture for much less work, and it is more honest, because its error is nearly isotropic (anisotropy 0.04·10⁻³ against 2.1·10⁻³ at 20 cells/λ), so it no longer imitates aberration.

**Added in WP4.3: the solver gets a corrected n.** What is left of the grid's error still makes glass look slightly denser, because the time error is larger than the spatial error in vacuum and the spatial one catches up in glass. For a single wavelength that shortened foci a little. For the splitting of colours, which depends on small differences of n, it was 18% too much (N-SF11 at 12 cells per 467 nm). A finer grid costs N³, so instead every glass gets an n′ slightly below n, with which its waves have the right length compared with those in vacuum, averaged over all directions (SPEC §3.2). It costs nothing in the kernel. V3 is now 2.1%, 1.0% and 0.6% of f off at 8, 10 and 12 cells/λ instead of 3.4%, 1.6% and 0.9%, and unchanged on fine grids (0.2%). What n′ can't remove is the anisotropy: waves along the axes of the grid are still a little too short in glass, and those along the diagonals too long.

## Considered Options

- **Keep the 5-point stencil, raise the resolution where needed:** simplest, but accuracy costs N³: 1% of f on V3 needs about 38 cells/λ, 7× the work of today's 20.
- **Isotropic compact 9-point stencil (diagonal neighbours):** reaches only one cell, so no leakage, and its error is isotropic. But it removes only the anisotropy, not the spatial error in glass: there its leading-order error is still 0.875× that of the 5-point stencil along the axes (estimate, not in the study).
- **Fourth order in time as well (modified equation or Runge-Kutta):** would remove the remaining error, which is the time error of leapfrog: 5.4·10⁻³ in vacuum at 10 cells/λ. But that error is nearly isotropic and about the same in glass and vacuum, so it mostly rescales the wavelength and barely bends light. Removing it would need more field levels or stages, so more bytes per cell-update.

## Consequences

- **A reflective layer must not leak.** The kernel drops the ±2 neighbour wherever the ±1 neighbour between them is reflective. The operator stays symmetric, so the discrete energy (V5) is still conserved, and one reflective row at the grid edges still suffices. (Making the rasterizer guarantee layers of two cells instead would thicken thin Curved Mirrors and still leave diagonal staircases to check.)
- The time step shrinks by 13% at a given cell size (√(3/8) instead of 1/√2), which the lower resolution more than repays.
- Sources need the new lattice factors (Line Source, Gaussian Beam) and far-field factor (Point Source). The Sponge Layer must be re-tuned with the five-point-wide operator, at fewer cells per wavelength.
- The resolution warning threshold, the example Projects, V1, V3 and V5, the estimates' calibration and the throughput target change with it.
- The active region of WP1.12 grows two cells per step instead of one.
- At 10 cells per vacuum wavelength, N-SF11 (n ≈ 1.79) has 5.6 cells per wavelength. The Field view shows its fringes coarser when zoomed in. Physically it is right, the picture is just less smooth.
