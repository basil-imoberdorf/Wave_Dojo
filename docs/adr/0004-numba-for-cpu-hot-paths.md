# Numba for CPU hot paths, Taichi stays the only GPU runtime

*Partly replaced by [ADR 0007](0007-native-cuda-solver-replaces-taichi.md): a native CUDA solver has replaced Taichi (WP3.6). For what this decision says about Taichi, that means:*

- *GPU work stays in the CUDA C kernels of the `CudaSolver`. **Never use `numba.cuda`**: there must be no second CUDA context that competes with the solver for GPU memory.*
- *Numba stays pinned, and Python 3.13 with it, because each version of Numba supports only a narrow range of NumPy and Python versions.*
- *There is only one LLVM in the process now, so that risk is gone.*

*Everything else holds as it is written.*

Rasterizing a 2048² Scene with NumPy took 0.55–1.6 s (WP1.4), most of it in per-sample array operations that each make a separate pass over memory with float64 temporaries. Numba compiles such loops to machine code, fuses the operations and runs them on all CPU cores, which typically gains 10–50×. We therefore use Numba (`@njit`, `prange`) for CPU-side code wherever profiling shows a hot loop, starting with the rasterizer (WP1.11). Taichi remains the only GPU runtime: Numba's CUDA target is not used, so there is never a second CUDA context competing with the solver for GPU memory. Numba 0.68.1 resolves against the locked numpy 2.5.5 on Python 3.13 and runs in the same process as Taichi 1.7.4 on CUDA, in either import order (checked 2026-12-21).

## Considered Options

- **NumPy only, smarter algorithms:** no new dependency, but every hot loop pays for array temporaries, and some algorithms (per-cell loops with early exits) are awkward to vectorize.
- **Taichi on the CPU or GPU for rasterization:** fast, but it would tie the raster layer to Taichi, which the architecture keeps behind the solver interface (ADR 0001).
- **Cython or C extensions:** fast, but they need a compiler toolchain and a build step on Windows.

## Consequences

- Numba is used where a profile shows a CPU hot loop, not by default. The model stays pure Python (it does no number crunching), and the GPU work stays in Taichi.
- A Numba version supports only a narrow range of NumPy and Python versions. Numba gets pinned like Taichi, and upgrading NumPy needs a matching Numba.
- The first call of each compiled function costs about 0.5–1 s. Use `cache=True`, so later processes load the compiled code from disk, and report first-call times alongside warm times.
- Two bundled LLVMs (llvmlite and Taichi's) live in one process. This works today. If a future upgrade breaks it, the NumPy reference implementations are the fallback.
- Each compiled kernel keeps a plain NumPy (or Python) reference implementation, used in tests to check the compiled one.
- Results must stay deterministic: per-cell work is independent across threads, and no `prange` reductions over floating-point values where the result feeds the solver.
- Kernels that run on the worker thread use `nogil=True`: Numba code holds the GIL otherwise, and the GUI thread would stall for the kernel's whole run. Importing Numba and loading a cached kernel holds the GIL anyway (about 0.5 s), so the worker does it at start-up (WP1.11).
- Numba's threading layer here is `omp`, which is thread-safe. Its fallback `workqueue` is not: parallel kernels must then never run on two threads at once. Today only the worker thread calls them.
