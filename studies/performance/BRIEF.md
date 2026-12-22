# Brief: find where Wave Dojo can become faster

## The task, in the user's own words

> Hey claude, the code in this repo was largely written by Opus 5.5 but you seem to be more capable. So i want to put it to the test by letting you look at the codebase and find places where we can improve performance. Especially for the precomputation, it would be great if that would execute faster. Look at microoptimizations, Numba ports, parallelization, Python code reduction or even large architecture changes and all other approaches you deem them fruitfull. Do all this in a scratchpad and report your findings ordered by how much the change gains vs how much code changes it requires. Ideally we can keep the most part of the code but if you find that we started on a bad foot alltogheter dont be shy to propose radical changes. Put a number to your claims by running the code here on this RTX2070 GPU. The GPU is on idle for the next hour which is also your timelimit for this task. After 1h by the latest you must report. You can also use subagents if you want to explore more quickly. You have the entire remaining 5h budget at your disposal for this task.

## Where things are

- The repository: `C:\Users\basil\Documents\GitHub\Wave_Dojo`, branch `main`. **Read only for you.**
- Your scratchpad: `C:\Users\basil\.claude\jobs\d45a75a6\tmp\perf`. Make your copy there with `git clone C:/Users/basil/Documents/GitHub/Wave_Dojo <scratchpad>/repo` (no worktree, which would write into the repository). Change the copy as you like. Don't push from it.
- Your copy needs its own `.venv` (`uv sync` in the copy), so that you import the copy and not the original. Check once with `wave_dojo.__file__`. Extra packages may be installed there and only there.
- Set `TI_OFFLINE_CACHE_FILE_PATH` to a folder in the scratchpad, so that experiments don't fill the user's kernel cache. A kernel compiled for the first time distorts a timing: warm up first, and measure compile time separately, because the user feels it too.
- The machine: RTX 2070 SUPER (8 GB), 8 logical CPU cores, Windows 10, Python 3.13, Taichi 1.7.4 on CUDA.

## Read first (about 5 minutes)

`CLAUDE.md`, `docs/SPEC.md` §3 and §4, `docs/adr/0002` to `0005`, "Carried forward from M1" in `docs/PLAN.md`, and in `docs/plan/M1.md` the notes of WP1.11 to WP1.16. They hold what was already tried, with numbers: active region, several steps per launch, fewer bytes per cell-update, fourth-order Laplacian, block sizes on large grids. Don't repeat those studies, but doubt their conclusions where you have a reason to. Benchmarks are in `benchmarks/`, and `tests/gui_scenarios.py` measures the whole application.

## What makes a finding useful

- **What the user feels** is the time from an edit to the new waves, at 1024² and 2048² (the examples `plano_convex_lens.json` and `plano_convex_lens_2048.json`), and freezes of the window. Begin by measuring where that time goes, end to end: rasterizing, loading, compiling, stepping, Checkpoints, first Frame. A kernel made twice as fast is worth little if it is a tenth of the wait.
- **Same physics.** A faster variant must give the same waves: compare the fields with the present solver's, and say whether they agree bit for bit, to rounding, or only within an error that you state. If an idea trades accuracy for speed (a coarser grid with a better scheme, for example), show both sides.
- **Say how far a number holds:** measured in the full application, measured in an isolated kernel, or estimated. Give the baseline, the number of runs and the spread beside it. Report what did *not* work too, with its number: it saves the next person the attempt.
- The present throughput compared with what the GPU can do at all (memory bandwidth, about 448 GB/s on paper) tells how much is left to gain. State it.
- Radical proposals are welcome (another GPU framework, temporal blocking, another numerical method, another way to store or show results). Give each a small prototype with a number, or say plainly that it is an estimate.
- Look up the documentation of Taichi, CUDA or any alternative instead of relying on memory when a proposal depends on it. Don't put anything about the user or this project into searches.

## Rules

- **One GPU measurement at a time**, across you and all subagents. Parallel runs falsify each other. Subagents may read, think, write prototypes and measure CPU-only code in parallel, but never more CPU load than the 8 cores carry while a timing runs. Check that the GPU is idle before a series: `C:\Windows\System32\nvidia-smi.exe --query-gpu=utilization.gpu,clocks.sm,memory.used --format=csv,noheader`.
- Subagents get these rules too, and the same scratchpad.
- Nothing outside the scratchpad is changed: no commits, no pushes, no issues, no driver, power or system settings. Raw data files and the examples stay as they are.
- Stop only processes that you started, and leave none running at the end.
- Never move the real mouse or send real system input. Prefer offscreen windows.
- Note the time when you begin (`date`). **After 50 minutes stop experimenting and write the report. After 60 minutes at the latest it must be delivered**, also if something is unfinished: say what.

## The report

Write it to `REPORT.md` in the scratchpad, and send it as your final message in a shorter form:
1. Where the time goes now (one table, 1024² and 2048²).
2. The findings, **ordered by gain against code change**. For each: what, gain (measured where and how), how many lines or files change, effect on the results, risk, and where the prototype lies.
3. Your verdict on the architecture: keep it, or change what and why.
4. What you tried that didn't work.
5. What you would do first, and what is uncertain.
