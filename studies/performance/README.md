# Performance study, 2026-12-22

Prototypes and measurements from a one-hour search for ways to show the new waves sooner after an edit. **This branch is material for planning M3, not code to merge.** It starts from `78908f7`.

- `REPORT.md`: the results, with the method of each number. `BRIEF.md`: the task.
- **The proposal the user accepted (ADR 0007 on `main`):** `cuda_solver.py`, `wave_kernels.cu` and `cuda_api.py` (native solver, six steps per pass over the memory), together with `all_three_combined.patch` (Checkpoints in GPU memory, previews while the Precompute runs). The patch applies to `78908f7`. The scripts put `CudaSolver` in place of `TaichiSolver` from outside.
- `gpu_checkpoints.patch`, `app_progressive_display.patch`, `app_wait_without_gil.patch`: the same changes one by one.
- `taichi_1…4_*.patch`, `taichi_tiles.py`: faster while staying with Taichi. Not chosen, but useful for the fallback.
- `app/timeline.py` (Taichi) and `timeline_native.py`: time from an edit to the new waves in the real window. `native_precompute.py`: whole Precomputes.

**Checked a second time** by another session, with `check/check.py` and `check/compare.py`: whole Precomputes of 0.31 → 0.077 s (1024²) and 1.26 → 0.496 s (2048²). After the complete runs of all five examples, the fields differ by at most 8.5·10⁻⁵ at |u| up to 4.9, and the Intensity by at most 4.5·10⁻⁵ at up to 12.7. From edit to new waves, playhead at 5% / 90%: 839 / 870 → 90 / 154 ms (1024²), 1,919 / 1,977 → 130 / 572 ms (2048²).

**To run it again:** the scripts and `run*.sh` have the paths of the temporary folder in them, which no longer exists. They expect a clone of the repository in `repo/` (and `repo_app/`, `repo_both/` with the patches applied) next to `proto/` with these files, each with its own `.venv`. The first start compiles the kernels and needs `nvidia-cuda-nvrtc-cu12` (12.9.86 was used) in that environment.

**Known gaps:** 9 of 177 GUI tests fail with the previews, Checkpoints on the GPU have no memory limit, the calibration is still the one of the Taichi solver, and only one GPU was tried.
