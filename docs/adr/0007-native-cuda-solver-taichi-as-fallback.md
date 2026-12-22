# A native CUDA solver, with Taichi as the fallback

The Taichi step kernel is at the limit of the GPU's memory bandwidth for one time step per pass over the memory: 19.5 G cell-updates/s at 2048² move about 390 GB/s, and a plain copy reaches 381 GB/s on the RTX 2070 SUPER. Going faster means several time steps per pass (temporal blocking): each block of GPU threads copies a tile into fast on-chip memory, computes six steps there and writes back the part that is still exact. A prototype in CUDA C (study of 2026-12-22, branch `study/performance`) computes a whole Precompute in 0.077 instead of 0.31 s at 1024², and in 0.50 instead of 1.26 s at 2048². Its grid shape is a run-time argument, so a new grid compiles nothing, where Taichi takes 2 to 3 s and stalls the window. We therefore make a native CUDA solver the main one, called through the CUDA driver with `ctypes`, behind the existing Solver interface. **`TaichiSolver` stays as the fallback and as the reference in the tests.** Decided with the user on 2026-12-22.

This replaces the part of [ADR 0004](0004-numba-for-cpu-hot-paths.md) that makes Taichi the only GPU runtime. The rest of it stands: Numba for hot paths on the CPU, and no `numba.cuda`.

**The results are the same within rounding, not bit for bit.** After the complete runs of all five examples, the fields differ by at most 8.5·10⁻⁵ at |u| up to 4.9. Against the same scheme in float64, both solvers are about equally far off (3·10⁻⁵ after 501 steps). Each is reproducible bit for bit within itself.

## Considered Options

- **Stay with Taichi and only tidy up** (material as one byte with a table, launches without arguments): the same bits as today, 0.19 s at 1024², but only 1.05 s at 2048².
- **Temporal blocking inside Taichi:** 33 G cell-updates/s at 2048² against 46 in CUDA C, without Sources. It compiles for 5.4 s per grid shape, unless the shape becomes a run-time value first.
- **Replace Taichi completely:** one solver less to maintain, but no readable reference for the CUDA code and nothing to fall back on.

## Consequences

- CUDA C is a second language in the project. The user doesn't write it, so its kernels need thorough comments, and every kernel is tested against `TaichiSolver`.
- The native solver needs an NVIDIA card, from Turing (2018) on as compiled in the prototype. Compiling the kernels needs NVIDIA's `nvidia-cuda-nvrtc-cu12` package. The compiled text file (PTX) can be shipped instead.
- A change of the physics has to be made in both solvers.
- Both solvers have a CUDA context of their own, which would compete for GPU memory if they ran in the same process.
- To be settled in M3: when the fallback is chosen and whether it can be switched while the program runs, a budget for Checkpoints in GPU memory, and the calibration.
