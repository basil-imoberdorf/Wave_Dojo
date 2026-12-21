# Wave Dojo: Implementation Plan

Work packages per milestone. The design lives in `docs/SPEC.md` (section numbers below refer to it) and the domain terms in `GLOSSARY.md`. Only the current milestone is planned in detail. Later milestones are an outline and get detailed when their turn comes, using what the previous milestone taught us. **A finished milestone's work packages move unchanged to `docs/plan/M<n>.md`**, with their notes and measurements. This file keeps a one-line summary per package, the open items, and what later milestones must know.

**Working rules**
- **Each work package starts in a fresh Claude session.** The session begins by reading `CLAUDE.md`, this plan, the relevant `SPEC.md` sections, `GLOSSARY.md` and the ADRs. It works on that one package only. The archived packages in `docs/plan/` are read only where the package touches the same code.
- **Every work package ends with a handoff.** Tick the status, then add a short *Notes* entry under the package: what was built, any deviations from the spec, measured numbers, and anything the next package must know. Then commit. The next session has no memory of this one, so whatever isn't written down is lost.
- **Notes are for the next packages.** Lasting facts belong where they will be looked for: behaviour and measured targets in `SPEC.md`, decisions in an ADR, how and why the code works in its docstrings. The notes then point there instead of repeating it.
- Write tests first where a work package has acceptance criteria that can be tested. Validation tests V1–V6 (SPEC §7) are written together with the package that makes them possible.
- Tick a work package only when all its acceptance criteria pass and the code is committed.
- If a package reveals that the spec is wrong, update `SPEC.md` first (and add an ADR if the change meets the ADR criteria), then continue.

---

## M1: Solver and minimal viewer

Goal: a Project file can be loaded, Precomputed and played back in a minimal window, and the physics is validated. Everything except the viewer is usable from a Python script. **The work packages, with their notes and measurements, are in [docs/plan/M1.md](plan/M1.md).**

| Package | Status | Result |
|---|---|---|
| WP1.1 Project skeleton and tooling | done | uv, Python 3.13, Taichi 1.7.4 on CUDA, pytest and ruff. Bare stencil 29 G cell-updates/s at 2048² |
| WP1.2 Data model and Project JSON | done | Frozen dataclasses, strict JSON loading (SPEC §5) |
| WP1.3 Material Library | done | Sellmeier data from cited sources, n relative to air (SPEC §3.2) |
| WP1.4 Rasterization | done | Coefficient, reflective mask, damping, Sponge Layer padding, overlaps |
| WP1.5 Solver core | done | Taichi fields, one kernel launch per step, deterministic (ADR 0002) |
| WP1.6 Sources | done | Soft Sources normalized on the grid, phase in fixed point (SPEC §3.5) |
| WP1.7 Edges and Sponge Layer tuning | done | σ_max = ω, W = 4λ; V4 |
| WP1.8 Precompute, Checkpoints and estimates | done | Worker thread, chunked stepping, machine calibration (SPEC §4.1, §4.2) |
| WP1.9 Lens validation and example Projects | done | V3, four examples in `examples/` |
| WP1.10 Minimal viewer | done | PySide6 + pyqtgraph, 62 Frames/s at 2048², scrubbing < 0.3 s |
| WP1.11 Fast rasterization | done | Numba kernel, 0.04 s at 2048² (ADR 0004) |
| WP1.12 Active region, cheaper launches | done | Example Precomputes at 1024² 42–45% faster |
| WP1.13 Fewer bytes per cell-update | done | 17.7 G/s at 2048² (1.34×), no gain at 4096² |
| WP1.14 Study: fourth-order Laplacian | done | Go (ADR 0005), default 10 cells/λ |
| WP1.15 Fourth-order Laplacian | done | 3.1–3.8× faster example Precomputes, V3 twice as accurate |
| WP1.16 Study: throughput at 4096² | done | 19.6 instead of 11.1 G/s at 4096², two start settings for Taichi. Precompute estimates within 6% from 1024² to 4096² |

**M1 done 2026-12-22.** The plano-convex example at 2048² (20 cells/λ, now `examples/plano_convex_lens_2048.json`) plays back well (checked by the user). Feedback for M2: the time slider must jump to where it's clicked, the dark theme must cover the whole window, and a new Scene should be three times as wide as high (SPEC §5, §6).

### Carried forward from M1

What later packages must know, with the package whose notes in `docs/plan/M1.md` give the details.

**Threads, the GIL and stalls** (SPEC §4)
- Taichi is bound to the thread that initialized it. In the app that is the `SimulationWorker` thread. Tests that need the worker or the GUI run it in a fresh process (`tests/app_scenarios.py`, `tests/gui_scenarios.py`), because the pytest session initializes Taichi on its main thread (WP1.8).
- Taichi holds the GIL during its calls, so every worker call stalls the GUI: `ti.init` about 0.4 s, compiling about 115 ms per kernel (0.37 s once after a kernel's source changed, while Taichi's offline cache is empty), a Checkpoint copy about 35 ms at 2048², the first `load_sources` about 0.5 s. The GUI test allows 0.25 s. The window opens only after `worker.ready`, which also loads the Numba rasterizer (WP1.8, WP1.10, WP1.11, WP1.13).
- Keep one `TaichiSolver` alive and call `load_medium` after each rasterization: a grid of the same shape compiles nothing (WP1.5).
- **Qt prints an exception raised in a slot and carries on.** Watch stderr when trying GUI changes by hand. The GUI acceptance test fails on any `Traceback` (WP1.10).

**Hooks for the editor** (WP1.8, WP1.10)
- `worker.start_precompute` cancels a running Precompute, so a new edit needs no extra code. `PrecomputeResult.overlaps` carries the overlap warnings. `estimate_precompute(project, load_calibration(path, backend))` works without the worker, for the Properties panel.
- `ViewerWindow` is a `QMainWindow` with a vertical `QSplitter` of the two views above a transport row. After a Precompute: `pipeline.reset()` and a new `PlaybackClock` (`_on_precompute_finished`). The viewer requests no Frames during a Precompute, which is where greying out the old Frames fits. A hidden view costs nothing (`view_request` returns None).
- The `progress` callback runs on the worker thread: marshal it to Qt with a signal.

**Decisions left open for M2**
- One Gain for both views (`DisplaySettings.gain`) or one per view, as SPEC §6 lists it (WP1.10).
- The minimal viewer shows only wildfire, magma and the fixed scale (WP1.10). Linked zoom centred on the cursor is already in.
- The size of a new Scene (it is three times as wide as high, SPEC §5).

**For the in-app help and M3** (WP1.6, WP1.7, WP1.9)
- A focused Gaussian Beam peaks short of its focus distance, and the lensmaker's f overstates where a Lens focuses (3.8% at NA 0.25, 6.6% at NA 0.33, from physics alone). Show the expected peak, not d or f.
- Absorbing Edges reflect at grazing incidence (5% at 70°, 33% at 80°), visible at high Gain.
- A Wave Packet is broadband, so grid dispersion reshapes it as it travels. The fixed scale saturates in a focus (Lens about 4.9 A) and next to a Point Source.

**Performance and tests**
- **Timing tests and benchmarks are only valid on an idle GPU.** Another session running tests slows stepping by up to 40% (WP1.10, WP1.11), a browser animating a page by about 12%, also in a calibration, which is then cached (WP1.16). Rerun timing failures alone.
- At 4096² the Lens example plays at 58 Frames/s, scrubs take up to 0.6 s, and a Precompute stalls the GUI for up to 0.34 s (WP1.16).
- Taichi must be started with `initialize_taichi`: its two settings keep large grids fast and save 0.6 GB of GPU memory. Loops can't have more than 128 threads per block (WP1.16).
- `_KernelLauncher` relies on Taichi 1.7.4 internals: check it before any Taichi upgrade (WP1.12).
- Step kernel rules: own-cell loads in the kernel body, not in a `ti.func` (7%, WP1.15); loops as `for ix, iy in field` (WP1.12); each scalar kernel argument costs about 12 µs per launch (WP1.12).
- Any edit to `raster/sampling_kernel.py` invalidates Numba's cache: the next process compiles for about 4.3 s (WP1.11).
- Once Taichi runs in a process, the CPU flushes denormals to zero, also in NumPy (WP1.13).

---

## M2: Editor (outline)

- Full window layout: menu bar, the three sections, closable views that hand their space to the remaining one, dark theme for the whole window, not only the plots (SPEC §6).
- Time slider: a click jumps straight to that moment, while playing or paused (SPEC §6).
- Project tree and Properties panel, with derived values and warnings. The Scene's resolution is set there in cells per wavelength (stored as the cell size, SPEC §5), defaulting to 10 (ADR 0005).
- Builder palette with drag-and-drop onto the views.
- Command layer and undo/redo, which fills the Edit menu.
- File menu: New, Open, Save, Save As. A new Scene is three times as wide as high (SPEC §5).
- Automatic Precompute: 0.5 s delay, cancellable, old Frames greyed out while it runs, manual toggle.
- All colormaps, scale mode, and linked zoom centred on the cursor.
- Scene overlays: Edge and element outline colours.

## M3: Optical design convenience (outline)

- Lens and Curved Mirror editing (presets, numeric fields, handles in the views), with an estimated focal length from the lensmaker's equation.
- Optical Axis in the interface: attach and detach elements, edit Gaps, move or rotate the whole axis.
- Snap to grid and to elements, and overlap warning icons.
- Probes: placement, the Probe strip with profile plots.
- Memory and time estimates shown before a Precompute, with warnings.

## M4: Colour and accuracy upgrades (outline)

- Multiple wavelengths: one run per wavelength with n(λ) from the Material Library, composited into a colour image. The apochromat becomes possible.
- Revisit the open questions in SPEC §9 (one-direction Line Source, PML).
