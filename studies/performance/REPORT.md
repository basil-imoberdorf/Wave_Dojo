# Wave Dojo: where it can become faster (2026-12-22, 19:24 to 20:10)

RTX 2070 SUPER, Lens examples: "1024²" is 1104² cells and 2,235 steps, "2048²" is 2208² cells and 4,470 steps.
All prototypes are in `proto/`. The repository is unchanged. Each number is marked **[app]** (real EditorWindow
and worker, offscreen), **[precompute]** (`Simulation.precompute`), **[kernel]** (isolated) or **[estimate]**.

## 1. Where the time goes now

| Edit to new waves on screen [ms] | 1024² | 2048² |
|---|---|---|
| Waiting for `EDIT_DELAY` | 500 | 500 |
| Rasterize, Medium, load Medium and Sources, estimate | 38 | 125 |
| Stepping | 257 | 1,050 |
| 4 Checkpoints | 26 | 82 |
| Seek to the playhead and first Frame (playhead at 5% / 90%) | 20 / 53 | 35 / 128 |
| **Total [app], playhead at 5% / 90%** | **836 / 873** | **1,894 / 1,972** |

Rows 2 to 4 come from `proto/phases.py` (3 warm runs, spread about 3%), the others from `proto/app/timeline.py`
(median of 5 to 6 edits), so the rows don't add up exactly.
After a change of grid shape (cell size, Scene size, another Project) it is 3.4 to 5.6 s, because Taichi compiles again.

**What the GPU can do.** A plain copy moves 381 GB/s (measured; 448 on paper). The step kernel moves 20 bytes per
cell-update at 19.5 G/s = 390 GB/s, so it *is* at the limit, as WP1.13 says. That limit holds for one time step per
pass over the memory. Several steps per pass (temporal blocking) were never tried: WP1.12's "several steps per
launch" merged launches, but each step still went through the memory.

## 2. Findings, by gain against code change

| # | Change | Edit to the moment looked at, 1024² (5% / 90%) | 2048² | Code |
|---|---|---|---|---|
| – | Present | 836 / 873 ms | 1,894 / 1,972 ms | |
| 1 | `EDIT_DELAY` 0.5 → 0.05 s | 402 / 436 | 1,380 / 1,485 | 1 line |
| 2 | + native CUDA solver, Checkpoints in GPU memory | 151 / 167 | 568 / 603 | about 670 new lines instead of `taichi_solver.py` (1,099), 11 elsewhere |
| 3 | + previews during the Precompute | **90 / 148** | **128 / 523** | +93 −10 in 8 files |
| 4 | Alternative to 2 that keeps Taichi | not measured in the app | | +278 −83 |

All [app], medians of 5 to 6 edits; spread of rows 2 and 3 at most about ±12 ms (1024²) and ±15 ms (2048²).

### 1. Shorter delay (1 line)
Saves 0.43 to 0.51 s per edit. Ten edits 100 ms apart start 10 Precomputes instead of 1. No backlog, but with the present
solver the longest stall at 1024² rises from 24 to 80 ms (72 to 105). An undo within 0.5 s no longer brings the old run
back for free (reasoned, not measured). SPEC §4.1 and a tooltip name the half second.

### 2. Native CUDA solver with temporal blocking (`cuda_solver.py`, `wave_kernels.cu`, `cuda_api.py`)
Each block of GPU threads copies a tile of 64 × 96 cells into the fast on-chip memory, computes 6 steps there, and writes
back the inner 40 × 72 cells, which are still exact. The material is one 2-byte code per cell (exact values in a table).
The kernels are CUDA C, called through ctypes on the installed driver. The grid shape is an argument, so nothing compiles per grid.

| | Present | Native | Factor |
|---|---|---|---|
| Whole Precompute 1024² [precompute] | 0.32 s (0.30–0.35) | 0.077 s (0.076–0.089) | 4.1 |
| Whole Precompute 2048² [precompute] | 1.27 s (1.26–1.29) | 0.496 s (0.493–0.500) | 2.6 |
| Throughput, whole grid active, 1024² / 2048² [kernel] | 12.3 (WP1.16) / 19.5 G/s | 43 / 46 G/s | 3.5 / 2.4 |
| with an absorbing Material, 2048² [kernel] | 16.4 G/s | 48–49 G/s | 3.0 |
| 3,000 steps at 4096² (4416² cells) [kernel, 2 runs] | 2.06 s | 0.95 s | 2.2 |
| First Precompute after opening the window [app, 1 run each] | 2.12 / 3.10 s | 0.17 / 0.63 s | 12 / 5 |
| Edit that changes the grid shape, delay 0.05 s [app, 3–4 edits] | 3.4–3.7 / 3.1–3.6 s | 0.15–0.19 / 0.54–0.74 s | about 20 / 5 |
| Longest stall during the first Precompute [app, 1 run each] | 135 / 172 ms | 6 / 6 ms | |
| Slowest of 8 random scrubs [app] | 52 / 305 ms | 10 / 107 ms | |
| Loading the Medium | 20 / 78 ms | 2 / 9 ms | |
| One Checkpoint (now in GPU memory) | 6.5 / 20 ms | 0.8 / 2.4 ms | |

**Results:** equal to the present solver's within rounding, not bit for bit. After 2,235 steps the largest difference
anywhere is at most 5·10⁻⁵ (|u| up to 3) on all five examples. Against the same scheme in float64 (501 steps, 2 examples)
both are equally far off: 3.2·10⁻⁵ and 3.2·10⁻⁵ (Lens), 3.2·10⁻⁵ and 2.8·10⁻⁵ (mirror). Within itself it is bit-for-bit
reproducible: 1 step per launch gives the same bits as 6. The repository's own solver, validation (V1 to V6), rendering, Source and
Simulation tests run against it: 226 pass, 2 fail because they reach into private parts of `TaichiSolver`. The Frame rate stays 62.6 per second.

**Risks:**
- CUDA C is another language in the project, and it contradicts ADR 0004 (Taichi as the only GPU runtime, no second CUDA context).
- NVIDIA cards only, Turing (2018) or newer as compiled here.
- Compiling the kernels needs NVIDIA's `nvidia-cuda-nvrtc-cu12` package. The compiled text file (PTX) can be shipped; then the user doesn't need it.
- Checkpoints in GPU memory need a budget and a way back to host RAM (58 MB each at 2048², 234 MB at 4096²). The prototype has neither.
- Calibration and estimates must be fitted again. The prototype ran with the present ones.
- Above 4,096 different material values it switches to a 4-byte code (tested, speed not measured).

### 3. Previews during the Precompute (`app_progressive_display.patch`)
The Precompute draws a Frame about every 33 ms until it reaches the step the user was looking at. With the native solver it needs
no further fix. With the present one the window stutters (stalls of 154 to 550 ms) unless `app_wait_without_gil.patch` is
added too. The first preview (73 / 113 ms) is step 4, almost an empty picture: the table gives the moment looked at.
The Checkpoints keep their bits. **The GUI tests have not passed with this patch**: 9 of 177 failed in the first run, probably because
test doubles lack the new argument, and the rerun was stopped.

### 4. Staying with Taichi (`taichi_1…4_*.patch`, each contains the ones before)
Same bits as now (both Lens examples, all Checkpoints and the end state). [precompute, median of 7]

| Stage | 1024² | 2048² | Lines |
|---|---|---|---|
| Present | 0.316 s | 1.29 s | |
| 1 Material as 1 byte + table, copies through the CUDA driver | 0.290 | 1.07 | +183 −48 |
| 3 Launches without arguments, reused | **0.193** | **1.05** | +278 −83 |
| 4 Grid shape as a run-time value | 0.194 | 1.10 | +350 −126 |

Stage 4 brings the first run on a new grid near 1024² from 1.85 to 0.22 s. Its tests are incomplete (108 passed, 1 failed on a private field, then time ran out).

**Temporal blocking works in Taichi too** (`taichi_tiles.py`, 80 lines, without Sources, [kernel]): 23–26 G/s at 1024² and 33 at 2048²,
same waves within 2·10⁻⁵. That is about 70% of the native speed at 2048². But it compiles for 5.4 s per grid shape (1.2 s from the disk cache), so it needs stage 4.

## 3. Verdict on the architecture
Keep it. The Solver interface, the active region, the Checkpoint plan, the rasterizer and the scheme are sound: the native solver went in
behind the interface with 11 changed lines outside it. What I would change is the inside of the solver: Taichi can't be told cheaply to do the two things that matter here
(several steps per memory pass, one compiled kernel for all grids), and about half of `taichi_solver.py` exists to work around its launch cost, compile time and GIL.
**What is left after that:** at 2048² stepping is still 425 of 495 ms. It moves about 6.2 bytes per cell-update, about 285 GB/s, so at most about 1.3× more is in the kernel [estimate].
Rasterize + Medium + estimate are 40 ms, of which perhaps 15 to 25 can go [estimate].

## 4. What didn't work
- First version of the native kernel (all values in on-chip memory): 24–32 G/s. Keeping each thread's cells in registers gave 43–46.
- Tiles small enough for two blocks per GPU core: 13–25 G/s in the first version. 1,024 instead of 768 threads: registers spill, 28–43 G/s. 4 or 8 steps instead of 6: 38 and 43 G/s at 2048².
- Longer chunks between synchronizes: under 2%. Pinned host memory: 1.9× faster copies, pointless with Checkpoints on the GPU.
- In Taichi: 4 mask bits instead of reading the neighbours' material: slower (21.2 against 22.6 G/s). Run-time grid shape: 5 to 13% off the kernel.
- `EDIT_DELAY` = 0: at most 55 ms better than 0.05 s, with longer stalls.

## 5. What I would do first
1. `EDIT_DELAY` = 0.05 s (and SPEC). 2. Decide on ADR 0004, then the native solver, with a Checkpoint budget and a new calibration. 3. Previews, with the GUI tests.
If CUDA C is unwanted: Taichi stages 1 to 4, then temporal blocking in Taichi.

**Uncertain or not done:** the complete run (4,470 steps) at 2048² was not compared with the present solver, only 2,235 steps; no other GPU was tested; the complete
test suite was not run on any variant; bursts of edits were not measured with the native solver or with previews; memory use at 4096² with Checkpoints on the GPU was not measured;
removing Taichi altogether (start-up time) was not tried. Not prototyped: reusing the Checkpoints from before the light reaches the edited element, which I expect to save little in the examples [estimate].

## How to repeat
`sh run.sh proto/<script>` from this folder: `reference_states.py` then `test_native.py 6 64 96 8 plano_convex_lens`, `native_precompute.py`, `tune.py 6,64,96,8`, `size_4096.py native`,
`timeline_native.py repo/examples/plano_convex_lens.json --delay 0.05`, `gui_native.py --offscreen`, `float64_reference.py`, `extras.py`, `taichi_tiles.py 6 64 96 8`; the repository's tests with `pt.py`.
