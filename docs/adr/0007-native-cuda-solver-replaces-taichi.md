# A native CUDA solver replaces Taichi

*Carried out: `TaichiSolver` was removed in WP3.6 (2026-12-23), and its last state is under the git tag `last-taichi`. The comparison that decided it is in the notes of WP3.6, and how far complete runs drift from float64 in SPEC §7.*

The Taichi step kernel is at the limit of the GPU's memory bandwidth for one time step per pass over the memory: 19.5 G cell-updates/s at 2048² move about 390 GB/s, and a plain copy reaches 381 GB/s on the RTX 2070 SUPER. Going faster means several time steps per pass (temporal blocking): each block of GPU threads copies a tile into fast on-chip memory, computes six steps there and writes back the part that is still exact. A prototype in CUDA C (study of 2026-12-22, branch `study/performance`) computes a whole Precompute in 0.077 instead of 0.31 s at 1024², and in 0.50 instead of 1.26 s at 2048². Its grid shape is a run-time argument, so a new grid compiles nothing, where Taichi takes 2 to 3 s and stalls the window. We therefore build a native CUDA solver, called through the CUDA driver with `ctypes`, behind the existing Solver interface. **Once it has proved faster and at least as good in every respect on the user's RTX 2070 SUPER, it is the only solver in the main code, and `TaichiSolver` is removed.** Its last state stays findable under a git tag. Until then both exist side by side, so that they can be compared. Decided with the user on 2026-12-22.

This replaces the part of [ADR 0004](0004-numba-for-cpu-hot-paths.md) that makes Taichi the only GPU runtime. The rest of it stands: Numba for hot paths on the CPU, and no `numba.cuda`.

**The results are the same within rounding, not bit for bit.** After the complete runs of all five examples, the fields differ by at most 8.5·10⁻⁵ at |u| up to 4.9. Against the same scheme in float64, both solvers are about equally far off (3·10⁻⁵ after 501 steps). Each is reproducible bit for bit within itself.

## Considered Options

- **Stay with Taichi and only tidy up** (material as one byte with a table, launches without arguments): the same bits as today, 0.19 s at 1024², but only 1.05 s at 2048².
- **Temporal blocking inside Taichi:** 33 G cell-updates/s at 2048² against 46 in CUDA C, without Sources. It compiles for 5.4 s per grid shape, unless the shape becomes a run-time value first.
- **Keep `TaichiSolver` for good, as a fallback that the program can choose:** it would run on other GPUs too, but every change of the physics would have to be made twice, for a program that its user runs on one machine.

## Consequences

- CUDA C is a second language in the project. The user doesn't write it, so its kernels need thorough comments.
- The native solver needs an NVIDIA card, from Turing (2018) on as compiled in the prototype. Without one the application says so at its start. There is no CPU fallback. **The compiled text file (PTX) is committed**, so the application needs no compiler. Compiling the kernels again needs NVIDIA's `nvidia-cuda-nvrtc-cu12` package, a development dependency, and a test notices when the PTX no longer matches its source.
- **The tests' reference when Taichi goes** is the float64 NumPy step in `solver/scheme.py` (`reference_step`, one step at a time, with the Sources' `source_increment`), which the tests already compare with Taichi, besides V1–V6 (SPEC §7).
- Removing Taichi also removes its workarounds, its cache on the disk, its start-up time and one reason for pinning Python 3.13. The pin stays for now, because Numba's narrow range of versions is the other one.
- While both exist, each has a CUDA context of its own, and they would compete for GPU memory in the same process.
- **Checkpoints stay in GPU memory, and only there.** Solver and Checkpoints may take what is free, except 1 GB (10⁹ byte), which stays free for other programs. Beyond that there are fewer Checkpoints, none in host RAM: at 4096², 5 GB hold about 19, and the longest recompute in the examples is then 0.2 to 0.28 s (calculated at 46 G cell-updates/s). A second place for Checkpoints would only help much longer runs at that size. The Checkpoint budget, which meant host RAM, is therefore no longer a setting. Decided with the user on 2026-12-22, with the work packages in `docs/PLAN.md`. A limit of 5 GB in addition was dropped with the user after WP3.3: it only kept more room for large programs started after a Precompute, and made seeking slower on large grids and in long runs. The 1 GB is needed, because Windows gives no error when the GPU is full (SPEC §4.1).
