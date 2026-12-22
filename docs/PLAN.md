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

**M1 done 2026-12-22.** The plano-convex example at 2048² (20 cells/λ, now `examples/plano_convex_lens_2048.json`) plays back well (checked by the user).

### Carried forward from M1

What later packages must know, with the package whose notes in `docs/plan/M1.md` give the details.

**Threads, the GIL and stalls** (SPEC §4)
- Taichi is bound to the thread that initialized it. In the app that is the `SimulationWorker` thread. Tests that need the worker or the GUI run it in a fresh process (`tests/app_scenarios.py`, `tests/gui_scenarios.py`), because the pytest session initializes Taichi on its main thread (WP1.8).
- Taichi holds the GIL during its calls, so every worker call stalls the GUI: `ti.init` about 0.4 s, compiling about 115 ms per kernel (0.37 s once after a kernel's source changed, while Taichi's offline cache is empty), a Checkpoint copy about 35 ms at 2048², the first `load_sources` about 0.5 s. The GUI test allows 0.25 s. The window opens only after `worker.ready`, which also loads the Numba rasterizer (WP1.8, WP1.10, WP1.11, WP1.13).
- Keep one `TaichiSolver` alive and call `load_medium` after each rasterization: a grid of the same shape compiles nothing (WP1.5).
- **Qt prints an exception raised in a slot and carries on.** Watch stderr when trying GUI changes by hand. The GUI acceptance test fails on any `Traceback` (WP1.10).

**Hooks for the editor** (WP1.8, WP1.10)
- `worker.start_precompute` cancels a running Precompute, so a new edit needs no extra code. `PrecomputeResult.overlaps` carries the overlap warnings. `estimate_precompute(project, load_calibration(path, backend))` works without the worker, for the Properties panel.
- The M1 viewer's window is gone: `EditorWindow` replaces it (WP2.2 notes). It requests no Frames during a Precompute. A hidden view costs nothing (`view_request` returns None).

**For the in-app help and M3** (WP1.6, WP1.7, WP1.9)
- A focused Gaussian Beam peaks short of its focus distance, and the lensmaker's f overstates where a Lens focuses (3.8% at NA 0.25, 6.6% at NA 0.33, from physics alone). Show the expected peak, not d or f.
- Absorbing Edges reflect at grazing incidence (5% at 70°, 33% at 80°), visible at high Gain.
- A Wave Packet is broadband, so grid dispersion reshapes it as it travels. The fixed scale saturates in a focus (Lens about 4.9 A) and next to a Point Source.

**Performance and tests**
- **Timing tests and benchmarks are only valid on an idle GPU.** Another session running tests slows stepping by up to 40% (WP1.10, WP1.11), a browser animating a page by about 12%, also in a calibration, which is then cached (WP1.16). Rerun timing failures alone.
- **The whole suite in under 5 minutes instead of 6.5:** run the tests not marked `performance` in parallel processes, then `pytest -m performance` alone. In three groups, (1) `test_examples`, `test_app_simulation`, `test_app_worker` and (3) everything else took 50 s each, but (2) `test_solver_validation`, `test_solver_taichi`, `test_solver_sources`, `test_solver_active_region` took 210 s, so split that one further (WP2.1). With `test_solver_validation` on its own, four groups took 173 s (WP2.2).
- At 4096² the Lens example plays at 58 Frames/s, scrubs take up to 0.6 s, and a Precompute stalls the GUI for up to 0.34 s (WP1.16).
- Taichi must be started with `initialize_taichi`: its two settings keep large grids fast and save 0.6 GB of GPU memory. Loops can't have more than 128 threads per block (WP1.16).
- `_KernelLauncher` relies on Taichi 1.7.4 internals: check it before any Taichi upgrade (WP1.12).
- Step kernel rules: own-cell loads in the kernel body, not in a `ti.func` (7%, WP1.15); loops as `for ix, iy in field` (WP1.12); each scalar kernel argument costs about 12 µs per launch (WP1.12).
- Any edit to `raster/sampling_kernel.py` invalidates Numba's cache: the next process compiles for about 4.3 s (WP1.11).
- Once Taichi runs in a process, the CPU flushes denormals to zero, also in NumPy (WP1.13).

---

## M2: Editor

Goal: build a complete optical setup from scratch in the window, change it, and see the waves follow, without touching a Project file or a script. **The work packages, with their notes and measurements, are in [docs/plan/M2.md](plan/M2.md).**

| Package | Status | Result |
|---|---|---|
| WP2.1 Editor core | done | Document with undo, edit operations, defaults, all without Qt (ADR 0006) |
| WP2.2 Window and files | done | `EditorWindow` with panels, New, Open, Save, recovery copy |
| WP2.3 Display controls | done | Eight colormaps, Gain and auto scale per view |
| WP2.4 Automatic Precompute | done | `PrecomputeController`: delay, limits, Cancel, Outdated Frames |
| WP2.5 Project tree and Properties panel | done | Fields from one table per type, Drafts, centre buttons, relative positions |
| WP2.5a One-sided Sources | done | Default for new Line Sources and Gaussian Beams |
| WP2.5b A wavelength per Source | done | The shortest one sets the grid. Glass keeps one n until M4 |
| WP2.6 Scene overlays and selection | done | True outlines, arrows, selection in both views |
| WP2.7 Mouse editing | done | Move, rotate, centre line, arrow keys, 62 Frames/s during a drag |
| WP2.8 Builder | done | 14 items, by dragging or double-click |
| WP2.9 Acceptance and polish | done | Scripted scenario, 45 unit checks, README, code review |
| WP2.10 Handles for rotation and shape | done | Right angles attract, sizes and radii by dragging |
| WP2.11 Focal points | done | Crosshair at the textbook focal point, dot at the Expected focus |

**M2 done 2026-12-22.** The user built and tried it by hand. All 1,814 normal and 22 performance tests passed on the final code.

### Carried forward from M2

The package in brackets has the details in `docs/plan/M2.md`.

**The editor's code**
- **The views and `NodeDragging` keep the Project they were last given** and make their Edits from it, so `_on_document_change` must hand them every change, of the Simulation settings too (WP2.9: a bug switched settings back).
- Every edit of a node goes through `app/edits.py`, which keeps the cells per wavelength (WP2.5b). Call `EditorWindow.finish_typing()` before an edit made with the mouse (WP2.5).
- A new Builder item needs its defaults in `app/defaults.py`, a picture in `builder_icons.py` and a text in `DESCRIPTIONS`. `add_node` and the outlines already know Optical Axes and Probes (WP2.8).
- A Probe needs one line in `_places` and its length in `_longer_side` to get handles. Elements on an Optical Axis have none: a size also moves the ones behind them (WP2.10).
- `MovingOutline.areas` must report every pixel that is drawn during a drag, or traces stay (WP2.10).
- `property_editor.py` and `properties.py` are the largest files of the interface (638 and 1,099 lines). Gaps and Probes will add to them (WP2.9).
- A ⚠ sign loads the colour emoji font, which stalls the GUI for 0.16 s once (WP2.5).

**Tests**
- `pytest.approx` allows an absolute 1e-12 by default: give `abs=0` when comparing times or lengths in SI units (WP2.9).
- **The whole suite takes 6 minutes:** seven parallel groups without `performance` (under 3 minutes), then `pytest -m performance` alone on an idle GPU. The groups: `test_examples`, `_app_simulation`, `_app_worker`, `_solver_focal_points` | `_solver_validation`, `_source_wavelengths` | `_solver_taichi`, `_solver_sources` | `_solver_one_sided_sources` | `_solver_active_region` | `test_gui_*` | everything else.
- The playback tests can miss their 0.25 s stall limit right after the kernels' source has changed, because they compile then. Run them again (WP2.9).

**Open, small**
- Two double-clicks on Builder items put the second on top of the first (WP2.8).
- A Source with a short wavelength makes the whole grid finer (half of it: 4 times the memory, 8 times as long). The limits are reported, but not which Source is the cause (WP2.5b).
- `with_wavelength` and `with_design_wavelength` in `app/conversions.py` are used by tests only (WP2.9).
- The Expected focus of a meniscus Lens lit from the rear is 1.6% of f off the simulation, not fully explained (WP2.11).
- A comment in `examples/make_examples.py` (lines 217–218) says that a mirror's marginal rays cross the axis further away. They cross closer to it (WP2.11).

---

## M3: Faster waves and optical design convenience (outline)

**First, speed** ([ADR 0007](adr/0007-native-cuda-solver-replaces-taichi.md)). The study with prototypes is on the branch `study/performance`, in `studies/performance/`. Start with its `README.md`. Goal: from an edit to the new waves in about 0.1 to 0.15 s at 1024² and 0.13 to 0.6 s at 2048², instead of 0.85 and 1.9 s.
- The native CUDA solver behind the Solver interface, with the grid shape at run time. While both exist, it must agree with `TaichiSolver` within rounding.
- Checkpoints in GPU memory (58 MB each at 2048², 234 MB at 4096²). **The user leaves the program 4 to 6 GB in all** and has only a browser beside it. Proposed: at most 5 GB, and always 1 GB left free. To decide: fewer Checkpoints or host RAM beyond that.
- **Taichi goes** once the new solver is faster and at least as good everywhere on this machine (decided with the user). Tag the last commit with it. Before that, the tests need another reference: a short, readable float64 solver in NumPy or Numba.
- Calibration and estimates for the new solver, and with them the 10 s limit of the automatic Precompute.
- **The waves follow an edit at once** (decided with the user): `EDIT_DELAY` from 0.5 to about 0.05 s. A drag computes only after the release, never on the way, as today. A lag after a drag would be fine too, but isn't needed with the fast solver. That an undo then computes again (0.1 to 0.6 s) is accepted.
- Previews while the Precompute runs. The prototype still fails 9 of 177 GUI tests.
- To update with it: SPEC §3, §4 and §8, and the *Speed* rule in `CLAUDE.md`.

**Then, optical design**

- Shape handles and focal points came with M2 (WP2.10, WP2.11). What is left of them: handles for elements on an Optical Axis, and for a Probe.
- Optical Axis in the interface: add one from the Builder, attach and detach elements, drag Gaps, move or rotate the whole axis. Reordering by dragging in the Project tree.
- Snap to grid and to other elements (the centre line is in M2), and overlap warning icons in the views.
- Probes: placement from the Builder, the Probe strip with profile plots. On a 1440 px high screen two views already fill the height, so decide what gives way.
- In-app help with the consequences listed in SPEC §1.
- Optional *Show grid cells* at deep zoom: the cell grid, with each cell shaded by its Material as the solver holds it (glass cells are area-weighted mixes, reflective and absorbing ones a staircase, SPEC §3.2).

## M4: Colour and accuracy upgrades (outline)

- Dispersion and colour: one run per wavelength with n(λ) from the Material Library, composited into a colour image (Sources have wavelengths of their own since WP2.5b). The apochromat becomes possible.
- Revisit the open questions in SPEC §9 (PML).
