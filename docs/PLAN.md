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

Goal: build a complete optical setup from scratch in the window, change it, and see the waves follow, without touching a Project file or a script. Planned with the user on 2026-12-22. **What was decided is in SPEC §3.2 (absorption length), §4.1 (automatic Precompute), §5 (names, linked display settings, new Project) and §6 (the whole interface), and in [ADR 0006](adr/0006-undo-by-keeping-whole-projects.md).** The packages point there and don't repeat it.

The packages build on each other: do them in order, one at a time.

| Package | Status | Depends on |
|---|---|---|
| WP2.1 Editor core | done | M1 |
| WP2.2 Window and files | done | WP2.1 |
| WP2.3 Display controls | done | WP2.2 |
| WP2.4 Automatic Precompute | done | WP2.2 |
| WP2.5 Project tree and Properties panel | done | WP2.4 |
| WP2.5a One-sided Sources | done | WP2.5 |
| WP2.5b A wavelength per Source | done | WP2.5a |
| WP2.6 Scene overlays and selection | done | WP2.5b |
| WP2.7 Mouse editing | done | WP2.6 |
| WP2.8 Builder | done | WP2.7 |
| WP2.9 Acceptance and polish | open | all |
| WP2.10 Handles for rotation and shape | done | WP2.8 |
| WP2.11 Focal points | done | WP2.10 |

**For every M2 package**
- Behaviour goes into Qt-free classes in `app/` where it can (SPEC §4), and the widgets stay thin. Those classes get ordinary tests.
- Widget tests run offscreen without a worker, as in `tests/test_gui_viewer.py`. Whatever needs the worker extends `tests/gui_scenarios.py`, which runs in a fresh process. No test may leave a `Traceback` in stderr.
- After every package the application starts, opens all examples and plays them. The user tries it by hand after WP2.5 and WP2.9.

### WP2.1: Editor core
- [x] **Status**: done 2026-12-22
- **Depends on:** M1. Pure Python: no Qt, no Taichi, no GPU.
- **Deliverables:**
  1. **Model and file** (SPEC §5): an optional `name` on every Optical Element, Optical Axis, Source and Probe; `intensity_gain` and `intensity_scale_mode` in `DisplaySettings`, both `None` or both set. `format_version` stays 1.
  2. **Document** in `app/`: the open Project, its undo history (ADR 0006), the selection, the saved state for "Save changes?", and a way for listeners to hear about changes. A change of the Display settings doesn't enter the history, and undo keeps the current ones. Consecutive arrow-key moves of the same node merge into one Edit.
  3. **Edit operations** as functions from Project to Project: replace, add, delete, duplicate, rename, move up or down. Nodes are addressed by their path in the Project tree, including elements attached to an Optical Axis. Every operation returns the path to select afterwards.
  4. **Defaults** (SPEC §5, §6): a new Project for a given plot width in pixels, and every Builder item for a given Scene. New items get the lowest free number in their name.
  5. **Helpers:** absorption length ↔ σ (SPEC §3.2), the tidy step, and `simulation_inputs(project)`, which is what a Precompute depends on (SPEC §4.1) and can be compared.
  6. Changing the Design Wavelength keeps the cells per wavelength.
- **Acceptance:**
  - All files in `examples/` load unchanged, and saving and loading keeps the new keys. One of the two `intensity_…` keys without the other is rejected with a clear message.
  - Property-style test: after any random sequence of edits, undoing all of them gives a Project equal to the first, and redoing all of them one equal to the last.
  - Undo after a Gain change keeps the Gain. Undoing back to the saved state clears "Save changes?".
  - 1800 px gives 99 × 33 µm and 1800 × 600 cells. Tiny and huge widths stay within the limits, always exactly 3:1.
  - Every Builder item is valid in Scenes from 34 to 133 λ high, and at a Design Wavelength outside N-BK7's range. Lens presets have a thin-lens focal length within 5% of ±H after rounding.
  - Absorption length → σ → absorption length agrees to rounding, and 1 λ gives σ = 0.322 ω.
  - Dimensional check of all new conversions, noted in the handoff.
- **Notes:**
  - **Built**, all in `app/` and exported from `wave_dojo.app`: `document.py` (`Document`, `Change`), `edits.py` (`NodePath`, `Edit`, the operations), `defaults.py` (`new_project`, `builder_node`, `BUILDER_GROUPS`), `conversions.py`, and `simulation_inputs` in `simulation.py`. The docstrings explain how they work.
  - **How to edit:** `document.apply(delete_node(document.project, path))`. An operation returns an `Edit` (Project, path to select, label for the Undo menu) and raises `ProjectError` with the model's message if the result is impossible, which is what a draft (WP2.5) needs. Arrow keys pass `merge_key`, any value that is the same for the same node. A display change goes through `set_display`, or through `apply` with an Edit of `DISPLAY_PATH`: neither enters the history.
  - **Listeners** get a `Change` flag. `OPENED` tells New and Open apart from an edit (start at t = 0, WP2.4). `Change.SCENE` is also set by a rename or a Probe: whether to Precompute is decided by comparing `simulation_inputs` (0.1 ms for 20 elements, comparing two of them 0.01 ms).
  - `node_at` gives an attached element without its Gap, `axis_entry_at` gives both, and `replace_node` takes either.
  - **Decided here, not in the spec before** (now in SPEC §4.1 and §6): nothing is selected after a delete, a duplicate is shifted along x, the elements behind stay in place when one is deleted from an Optical Axis or moved along it, and plano Lenses face the light with their curved side.
  - **Ends a merge of arrow-key moves:** another Edit, undo or redo, selecting another node, and saving (otherwise the saved state could no longer be reached by undo). Moves that cancel out leave no entry.
  - **Not done:** the Builder's Optical Axis and Probe have no defaults, as SPEC §6 gives none and they come in M3. The M1 viewer ignores `intensity_gain` and `intensity_scale_mode` until WP2.3. The document doesn't know its file's path: that belongs to WP2.2.
  - **The files in `examples/` are unchanged** and load as before. Running `make_examples.py` again would add the new keys (`name`, `intensity_…`) with their defaults.
  - **Dimensional check:** κ = λ/(2π L_a) [m/m = –], σ = 2ωκ√(1 + κ²) [1/s], and back L_a = λ/(2πκ) [m]. Scaling all lengths by 10⁶ scales σ by 10⁻⁶, and |exp(iNkL_a)| with the complex index N gives 1/e to 10⁻¹². σ = 0.3223 ω at L_a = λ. Tidy step [m] from λ/5 [m]. Cell size [m] = λ [m] / cells per wavelength [–]. Duration [s] = 1.5 × width/λ [–] × Period [s]. Lens radii [m] = (n − 1) [–] × H [m].
  - **Measured:** thin-lens focal lengths are within 0.9% of ±H for all Presets, 34–133 λ high, at five Design Wavelengths from 0.2 to 4 µm.
  - **Tests:** 658, all passed: 641 in three parallel groups, then the 17 marked `performance` alone. All five examples open and play in the viewer.

### WP2.2: Window and files
- [x] **Status**: done 2026-12-22
- **Depends on:** WP2.1
- **Deliverables:**
  1. **`EditorWindow`** replaces `ViewerWindow`, around the document of WP2.1. Move the existing playback and Frame loop into parts of their own instead of growing the 440-line class: this is the last cheap moment for it.
  2. **Layout** (SPEC §6): dock widgets for the Project tree, Properties and Builder (empty placeholders for now), closable and movable but not floating; the two views in a splitter in the middle. The View menu, F11, the remembered layout. The default panel widths leave plots 1800 px wide on a fullscreen 2560 × 1440 screen.
  3. **Dark theme for the whole window**, title bar and dialogs included. Try Qt's own first: the Fusion style with `QStyleHints.setColorScheme(Dark)`, which PySide6 6.12 has. No theme package.
  4. **Time slider** that jumps to where it is clicked.
  5. **File menu** with Open Recent, "Save changes?" and the recovery copy, and Edit → Undo and Redo. Starting without a file opens a new Project.
- **Watch out:**
  - Until WP2.4, opening a Project Precomputes it as today, and a Project without Sources isn't Precomputed at all.
  - The plot width of a new Project is in device pixels. The user's screen has 100% scaling, others don't.
  - Two running copies of the application must not offer each other's recovery copy as a crash.
  - Space must not play or pause while a text field has the focus.
- **Acceptance:**
  - A click at 25%, 50% and 75% of the slider shows that moment within one step's rounding, playing or paused, and keeps that state.
  - Closing any panel or view hands its space to the others, and the View menu brings it back. The last visible view can't be closed.
  - New → Save As → Open gives an equal Project. Cancel in "Save changes?" loses nothing. A file that can't be read shows the message and keeps the open Project.
  - A process killed after an edit leaves a recovery copy equal to the edited Project, and a normal exit leaves none.
  - F11 on 2560 × 1440 with the default panels gives plots of 1800 px (± 20).
  - `tests/gui_scenarios.py` still passes: 60 Frames per second at 2048², scrubs under 0.5 s.
- **Notes:**
  - **Built.** Without Qt, in `app/`: `project_files.py` (`ProjectFiles`: the file of the open Project, recent files, recovery copy), `recovery.py`, `user_settings.py`. In `gui/`: `editor_window.py` (`EditorWindow` only connects the parts), `views.py` (`LinkedViews`), `player.py` (`Player`: clock and Frame loop), `transport.py` (`TransportBar`, `TimeSlider`), `precompute_runner.py`, `file_menu.py`, `dialogs.py`, `theme.py`. `viewer.py` is gone.
  - **How a change travels:** controls change the document (`window.change_display(gain=2.0)`, `document.apply(…)`) and never each other. `EditorWindow._on_document_change` then updates the parts. New parts add a line there. Controls show the Display settings without writing their rounding back.
  - **User data in tests:** `EditorWindow` and `ProjectFiles` take the user folder as an argument, and `wave-dojo --user-folder FOLDER` does the same for a trial by hand. Always pass a temporary one. `tests/gui_fakes.py` has a fake worker, dialogs and clock.
  - **For WP2.3:** `LinkedViews` takes everything from the Project (`show_project`). Its `_supported` and `notes` stand in for the missing colormaps and auto scale: delete them. The Gain still sits in `TransportBar`. For the ×, call `EditorWindow.set_view_visible`, which refuses the last view. A header takes height: a fullscreen plot is now 603 px high, just enough for a new Scene to be limited by its width (0.96 px per cell, with the 2% margin around it). Every pixel less shrinks it, so let the header replace pyqtgraph's title row. If anything changes the width beside the plots, adjust `WIDTH_BESIDE_PLOTS`, which sets the size of a new Project.
  - **For WP2.4:** `EditorWindow._precompute` is the single place that starts a Precompute, and today only New, Open and `start` call it. An edit, undo or redo changes the Scene but **not** the Frames, which stay on screen ungreyed. Nothing in the interface can edit yet. `PrecomputeRunner` numbers its starts and drops the reports of older ones, also the result of a cancelled one, so cancelling by hand needs a way that keeps it. `Player.close_run` drops the Frames still under way. `_on_precompute_finished` assumes that the document still holds the Project that was Precomputed.
  - **For WP2.5 and WP2.8:** put the widgets into `tree_panel`, `properties_panel` and `builder_panel` with `setWidget`. Their minimum widths must stay under 400 and 280 px. The Edit menu lacks Duplicate and Delete. Text fields keep the Space key without any extra code (tested for four kinds).
  - **Decided here, not in the spec before** (now in SPEC §6): the first start is maximized, fullscreen is remembered, the zoom stays or the Scene stays fitted when a view changes size, a click at the very end of the slider stays there, and what happens to recovery copies (open, delete or ask again; Save goes to the original file). Saving or undoing to the saved state removes the copy.
  - **Dark theme:** `setColorScheme(Dark)` also darkens the title bar and the native file dialogs, if it is called before the first window is shown (a window already open keeps a light title bar). Qt's offscreen platform ignores it, so offscreen screenshots look light.
  - **Offscreen tests:** the default screen is 800 × 800 and clamps restored windows. `run_on_screen` in `test_gui_editor_window.py` sets another size and scaling. The offscreen fonts are wider than the real ones.
  - **Measured:** fullscreen plots 1806 px wide on the real 2560 × 1440 screen, and a new Project of 1800 × 600 cells. In that window the 2048² example plays at 62 Frames/s, with 8 random seeks in at most 0.14 s. The offscreen scenario at 2048²: 62 Frames/s, scrubs up to 0.35 s, longest stall 0.15 s. A click on the slider is within 0.5 steps of 25, 50 and 75% of the handle's travel. An Edit with its recovery copy takes 1.0 ms with 60 elements.
  - **Tests:** 739, all passed: 721 in four parallel groups, then the 18 marked `performance` alone. `gui_scenarios.py --application` runs the real command line without a file, opens and plays all five examples, and quits.

### WP2.3: Display controls
- [x] **Status**: done 2026-12-22
- **Depends on:** WP2.2
- **Deliverables:**
  1. **Header strip** for each view (SPEC §6): title, colormap, Gain, scale mode, link toggle, colour bar, ×. The Gain slider leaves the transport row. The header must still work in a view 600 px wide.
  2. **Colormaps:** Red-Black-Blue, Red-White-Blue, jet, viridis, inferno, plasma, with their source and licence in `colormaps.py`. pyqtgraph ships viridis, inferno and plasma under CC0. Jet is piecewise linear and can be computed.
  3. **Gain** as an amplitude multiplier, [0, A²/Gain²] in the Intensity view, linked or not. Unlinking starts from the shared value, and linking again takes the Field view's.
  4. **Auto scale:** an automatic range in `Solver.render`, returned with the image, also in `render_reference` (SPEC §4).
- **Watch out:**
  - Each scalar kernel argument costs about 12 µs per launch (WP1.12). A maximum over the image is a reduction, which is fine for the display but not in the time step (ADR 0002).
  - The Intensity view of `examples/double_slit.json` (Gain 4) gets 4 times brighter. Check that it still looks right, otherwise change its Gain in `make_examples.py`.
- **Acceptance:**
  - A steady plane wave of amplitude A/10 at Gain 10 fills the Field view's range and reaches half of the Intensity view's (its mean intensity is a²/2), within 5%.
  - Auto scale: the GPU returns the same range as `render_reference` to float32 rounding, and the brightest pixel shown maps to the end of the colormap at Gain 1. A Frame that is 0 everywhere shows the fixed scale and raises no error.
  - The Field view's three colormaps show u = 0 in their exact centre colour. In both red-and-blue maps crests are red.
  - The colour bar shows the range of the Frame on screen, not of the next one.
  - Display settings, linked and unlinked, survive saving and loading.
  - 60 Frames per second at 2048² with auto scale in both views.
- **Notes:**
  - **Built.** Without Qt: `app/display_scale.py` (every rule on Gain, scale mode, colormap and linking, as functions of the Display settings) and all colormaps in `app/colormaps.py`. In `gui/`: `view_header.py` (`ViewHeader`, `ColourBar`), connected in `EditorWindow._connect_header`. `Solver.render` now returns a `RenderedImage` (pixels and the range they were coloured with) and also takes an `AutomaticRange`. `Frame.images` are `RenderedImage`s, so a colour bar always gets the range of its own Frame.
  - **`WaveView` is now a plain widget** with `header` and `plot_widget` (the pyqtgraph part). The header replaces the plot title and is 28 px high; the fullscreen plots stay 1806 × 604 px.
  - **Decided here, not in the spec before** (now in SPEC §6): the scale mode is an Auto button instead of a dropdown. The Gain slider is logarithmic, 0.01 to 100. A click on a header control leaves the keyboard with the view, so Space keeps working. Without a Frame the colour bar has no numbers. Both red-and-blue maps are defined here, with red and blue equally light.
  - **Double slit:** at Gain 4 its central fringes were clipped in the Intensity view, so it now has Gain 3 (one line in the JSON file, through `make_examples.py`).
  - **Licences:** viridis, inferno and plasma are sampled from pyqtgraph's CC0 files, jet is computed. That of wildfire (slanCM) is still unchecked (SPEC §9).
  - **Dimensional check of the display ranges:** fixed, Field view ±A_max/Gain: [u]/[–] = [u]. Intensity view (A_max/Gain)²: [u²], the unit of I = mean of u². Auto: max|u|/Gain [u] and max I/Gain² [u²]. The colour bar divides by A_max [u] or A_max² [u²], so its numbers are [–].
  - **Auto scale shows whatever is there:** just ahead of a wavefront (about 1e-12) and after a Pulse has gone, it draws a meaningless pattern in full colour. That is as specified, and only the numbers at the colour bar tell.
  - **For WP2.4:** grey out in `FrameItem`, which knows nothing of headers. `LinkedViews.frame_request` takes the range from the document's **current** Project: after an edit of a Source's amplitude, A_max and the old Checkpoints no longer belong together, so request Outdated Frames with the Project they were Precomputed from (its Scene, with the current Display settings).
  - **For WP2.6:** overlays go into `view.view_box`, mouse and key events to `view.plot_widget`. The header must stay under 600 px wide (596 now), so there is no room for another control.
  - **Measured:** plane wave A/10 at Gain 10: the Field view reaches 97.7% of its range, the Intensity view's mean 0.499 to 0.500. Rendering a 1806 × 603 px view at 2048² takes 3.3 ms instead of 2.9, fixed or auto. Offscreen scenario at 2048² with auto scale in both views: 62.3 Frames/s, scrubs up to 0.31 s, longest stall 0.15 s (one earlier run had 0.30 s, which did not come back). Real fullscreen window, 7 runs of 3 s each: median 60.5 Frames/s with auto scale (55.8 to 61.4), 61.4 with the fixed scale (57.9 to 61.7). With all panels closed (plots 2003 px wide) it was 58 with either scale, in one run of 5 s each. **That is at the limit:** repainting the colour bar costs about 1 Frame/s, so anything more per Frame will show. 8 random seeks took at most 0.16 s.
  - **Tests:** 819, all passed: 800 in four parallel groups (under 2 minutes), then the 19 marked `performance` alone (78 s). `gui_scenarios.py --application` also in a real window, without a Traceback.

### WP2.4: Automatic Precompute
- [x] **Status**: done 2026-12-22
- **Depends on:** WP2.2
- **Deliverables:** everything in SPEC §4.1 under *What a Precompute depends on*, *Automatic Precompute* and *Limits*:
  1. A Qt-free controller in `app/` that decides, from document changes, results and the time, when to start, cancel, wait or refuse. Test it with a fake clock and a fake worker.
  2. Greyed-out Frames, also in manual mode, and their return when undo reaches the state the Checkpoints belong to.
  3. The kept moment, as simulated time in s. Δt changes with the cell size, so the step number changes too.
  4. A Cancel button next to the progress bar, a Precompute button and the automatic toggle.
  5. The free GPU memory, for the first limit. Find a way that doesn't stall the GUI and doesn't depend on Taichi's internals (candidates: `nvidia-smi`, or `cuMemGetInfo` from `nvcuda.dll` on the worker thread). Add the memory Taichi takes at its start (SPEC §4.2) if it isn't allocated yet, and count the solver's present fields as free, since a new grid replaces them.
- **Watch out:**
  - `Simulation.precompute` drops the old Checkpoints when it starts. Undo can only bring the old Frames back before that.
  - The result of a cancelled Precompute can arrive after the next one has been requested: compare the job, not only `completed`.
  - The 10 s limit needs the calibration. On a new machine, measure it first (`worker.calibrate(force=False)`, about 7 s) and say so in the status bar.
  - Another grid shape compiles kernels: about 1 s, with a GUI stall of up to 0.3 s. A change that keeps the shape costs neither.
- **Acceptance:**
  - Ten edits 0.1 s apart start one Precompute, 0.5 s after the last. An edit during a Precompute cancels it, and the next one starts.
  - Renaming, changing a Probe or the Gain starts none and greys out nothing.
  - No Frame of an old Scene is ever shown ungreyed beside the outline or properties of a new one (checked in the scenario by comparing each Frame's Project with the document's).
  - After an edit at t = 100 Periods the views show t = 100 Periods again, to within one step, in the same play or pause state, also when the cell size changed.
  - Cancelled by hand halfway, the first half plays, and the slider ends there.
  - A Scene of 99 × 33 µm at 200 cells per wavelength is refused with both numbers, and the application keeps working. One estimated above 10 s waits for the button.
  - At 99 × 33 µm and 10 cells per wavelength, an edit that keeps the grid shape shows new Frames within 2 s of the last change, the 0.5 s delay included.
- **Notes:**
  - **Built.** Without Qt: `app/precompute_controller.py` (`PrecomputeController`; its docstring has the table of phases and transitions), `app/gpu_memory.py`, and `Moment` in `app/playback.py`. In `gui/`: `precompute_bar.py` (the controls and every status sentence), `event_loop.py`, and the grey look in `views.py`. `Player.show_run` replaces `open_run`/`close_run`. `precompute_runner.py` is gone. Behaviour is in SPEC §4.1 and §6.
  - **Nothing remembers "Outdated".** A run keeps the `SimulationInputs` it was computed from and is current only while they equal the document's. Each view keeps the run its image came from and is grey unless that is the current one. So a late Frame, a hidden view or an undo needs no special case.
  - **Free GPU memory** comes from NVML (`nvml.dll`, which `nvidia-smi` uses too) through `ctypes`: about 20 ms once, on the worker thread, then 2 µs per reading on any thread. `cuMemGetInfo` reads 50 to 64 MiB more, but only works on Taichi's thread. The controller asks before it starts and the worker again before it touches anything. Taichi really does give the old grid's memory back: 1248 MiB at 8000² became 128 MiB at 1000².
  - **A failed Precompute** frees the solver, because it can have lost its fields halfway through a change of grid. The next one starts with a new solver.
  - **Decided here, not in the spec before** (now in SPEC §4.1, §6): the stripes, Automatic as a toggle button (an unticked box was filled blue in the real window and looked ticked), the orange button, no delay after New and Open, and what the button does after a refusal.
  - **For WP2.5:** `window.precomputes.estimate()` has every derived value for the open Project, computed once per Scene. It can raise `MemoryError` for an absurd duration, and its times are `None` until the machine is measured. It takes 1.4 to 3.1 ms for the examples, 11 ms at 40 cells per wavelength (99 × 33 µm), 27 ms at 100 and 53 ms at 200. Overlaps: `run.result.overlaps`, only for the **current** run. A draft must not reach the document, or it greys out the Frames. Show the Automatic toggle through `EditorWindow.set_automatic_precompute`. The status bar has only the pairs' number, not their names.
  - **For WP2.6:** overlays show the document's Scene, also over greyed-out Frames: that is intended. The stripes and the grey are painted in `FrameItem`, below the overlays. Check the outlines on the striped look too. A Frame costs the GUI thread nothing more than before. Greying takes 18 ms per fullscreen view, once per edit and per Frame zoomed in manual mode.
  - **For WP2.7:** the 0.5 s count from each Edit. Nothing starts during a drag as long as the Edit comes on release, but one that was already waiting does start, if the drag begins within 0.5 s of the last edit. The acceptance criterion there forbids that, so the controller needs a way to hold the delay.
  - **For WP2.8:** the hint in the empty view is still missing, only the status bar says it. The first Source starts playing from t = 0 (tested with the fake worker).
  - **Tests:** `tests/precompute_fakes.py` has a fake event loop and a worker that does one piece of work at a time. Random sequences check after every event that no Frame of another Scene is in colour: 60 × 150 events on the controller, 6000 on the window. `gui_scenarios.py --edits` goes through the acceptance list with the real worker and compares at every paint; `--new-machine` starts without a calibration. Widget tests now fail on an exception in a slot.
  - **Measured** (real window, 99 × 33 µm, 10 cells per wavelength): an edit shows its first new Frame after 1.18 to 1.20 s, longest GUI stall 29 ms. Ten edits 0.1 s apart start one Precompute, 0.49 s after the last (Qt's timer is good to 5%). The moment is kept to within 0.30 steps, over cell sizes of 10, 13 and 7.3 cells per wavelength. 200 cells per wavelength needs 9.6 GiB, 40 takes 21 s. First start on a new machine: 13 s to the first Frame (offscreen), longest stall 0.46 s. Playback at 2048² in a real fullscreen window, 10 runs of 3 s each: median 62.1 Frames/s (58.2 to 62.6), the same as before this package (58.6 to 62.7).
  - **Dimensional check:** step = round(t [s] / Δt [s]) [–]; Periods = step [–] / (T [s] / Δt [s]) [–]; fs = step × Δt [s] / 10⁻¹⁵; Qt's delay = 1000 [ms/s] × 0.5 [s]; memory = 5 fields × 4 byte × cells [–] = [byte], shown as byte / 2³⁰ = GiB, the need rounded up and the free part down.
  - **Tests run:** 920. The 900 in five parallel groups (2:40 min) all passed, then the 20 marked `performance` alone (2 min). There `test_the_gpu_memory_estimate_holds_at_2048` failed once (84 instead of 128 MiB, it reads the whole GPU), then passed three times alone and in a complete second run. The application and `--edits` also ran in a real window, without a Traceback.

### WP2.5: Project tree and Properties panel
- [x] **Status**
- **Depends on:** WP2.4. From here on, everything can be edited by typing.
- **Deliverables:** the left section of SPEC §6:
  1. **Project tree** over the document, with rename in place, a context menu (duplicate, delete, move up, move down), Ctrl+Up/Down, Delete and Ctrl+D, and the shared selection.
  2. **Properties panel** built from a table of fields per type (label, unit, conversion, allowed kinds), not from a hand-written form per type. It covers the Scene with its Edges, Simulation, Display, all Optical Elements with their Materials, Optical Axes with their Gaps, Sources with their shapes and time signals, and Probes. A flat surface and a collimated beam (both ∞) each need a clear way in and out. Polygon vertices are a small table.
  3. **Draft** behaviour for invalid combinations, with the model's own message.
  4. **Derived values and warnings:** cell size, grid cells, cells per wavelength in the densest Material, n at the Design Wavelength, GPU and Checkpoint memory, Precompute time, longest seek, all warnings of `estimate_precompute`, and overlapping elements by name.
- **Watch out:**
  - `estimate_precompute` takes 1.5–3 ms for the examples, so it can run on the GUI thread after every edit. It grows with the number of steps: measure it for a 4096² Scene.
  - A value shown rounded must not be written back rounded when the user only passes through the field.
  - Changing a Material's kind can be impossible for the element (a Lens must be transparent): offer only what is allowed.
- **Acceptance:**
  - Every field of every type can be changed in the panel, and gives the same Project as changing it in code (one test over the field table, so that a new model field without an entry fails).
  - Tabbing through all fields of every example changes nothing: the Project stays equal and no Edit appears.
  - From a Lens with R = 10 µm and aperture 15 µm to R = 5 µm and aperture 8 µm, radius first: the panel marks the draft, the Scene stays, and the aperture completes it as one Edit.
  - Moving an element down in the tree changes the winner of an overlap, seen in the rasterized Scene.
  - Changing the Design Wavelength keeps the cells per wavelength. One outside a used Material's range is a draft with the Material's message.
- **Then:** the user tries it. Collect the feedback in the notes before WP2.6 starts.
- **Notes:**
  - **User feedback after trying it (2026-12-22):** "already quite good", no bugs reported. Wishes:
    - *Centre buttons and relative positions:* built in this package (SPEC §6). `NumberField.extent` marks a position, `position_unit` converts it, `PreferenceField` is a switch of the panel itself (`PanelPreferences`), and `with_scaled_positions` in `edits.py` moves the nodes along. Relative: position [m] = fraction [1] × extent [m]. A position on an Optical Axis is still a Gap.
    - *One-sided Sources:* WP2.5a. *A wavelength for each Source:* WP2.5b. Both come before WP2.6, because they change the solver, the Project file and what the overlays draw.
    - *Is the duration in Periods, and in fs if "fs" is typed?* Yes, as intended.
  - **Built:** Qt-free in `app/`: `properties.py` (the table of fields `FIELDS`, with the units), `property_editor.py` (`PropertyEditor`: what each field shows, the Draft, the messages in the words of the panel), `number_text.py`, `project_tree.py` (entries and names), `derived_values.py`. In `gui/`: `text_fields.py`, `properties_panel.py`, `project_tree.py`. `EditorWindow` connects them. The behaviour decided here is in SPEC §6 and §4.2.
  - **A new model field** needs an entry in `FIELDS`, or `test_the_table_has_an_entry_for_every_attribute_of_the_model` fails. The widgets follow by themselves.
  - **For WP2.6:** the shared selection is `document.select` with `Change.SELECTION`, and `_on_document_change` updates tree and panel. Clicking a view must take the keyboard from a text field (`WaveView` focus), as that applies the typed value *before* the selection changes. Esc in a field is used up there, so deselecting with Esc is still to be made. `placed_element_paths` maps the rasterizer's element index to a `NodePath`, and `tree_names` gives the names for messages. A Draft never reaches the document, so overlays show the last valid Scene.
  - **For WP2.7:** Ctrl+Up/Down, Delete, Ctrl+D and F2 are window shortcuts (`EditorWindow.node_actions`). Plain arrow keys walk through the tree while it has the focus, so moving a node by them can only work with the focus in a view. `GuardedLineEdit` already keeps them in text fields: use it for every new text field. Call `EditorWindow.finish_typing()` before an edit made by the mouse. While a drag is only an outline, the panel shows the old position.
  - **For WP2.8:** dropped nodes appear in the tree and panel through the document. Call `finish_typing()` before a drop too. Starting values are shared with `app/defaults.py`.
  - **For whoever adds text:** a ⚠ sign loads the colour emoji font, which stalls the GUI 0.16 s once. Plain characters don't.
  - **When the Design Wavelength changes,** the damping σ and all times in seconds stay as stored (SPEC §6), so the absorption length and the Periods shown for them change.
  - **Dimensional check** of panel ↔ model (every one is tested against the value written in SI units): µm × 10⁻⁶ = m. Periods × λ/c₀, [m]/[m/s] = s, and fs × 10⁻¹⁵ = s. ° × π/180 = rad. Absorption length → σ by `damping_from_absorption_length`, [m] → [1/s]. Cells per wavelength: dx = λ/N, [m]/[1] = m. GiB × 2³⁰ = byte. Amplitude, n and Gain have no unit.
  - **Measured:** `estimate_precompute` for a 4096² Scene: 5.9 ms with 8,939 steps, 6.3 ms with 35,754. It grows with the steps (4.5 million: 56 ms), hence the limit of 20 million. Selecting a node takes 2 to 6 ms and is laid out within 25 ms. Playback at 2048² in a real fullscreen window with both panels filled (runs of 3 s, alternating with the commit before): median 61.1 Frames/s (58.5 to 62.7, 7 runs), and 62.0 (60.2 to 62.5) without this package. Eight earlier runs, not alternated and with either scale mode, had a median of 58.4 (56.4 to 62.3). Another program used the GPU at times that day, so a loss of about 1 Frame/s can't be excluded. The headroom WP2.6 needs is still to be gained. Nothing in tree or panel runs per Frame.
  - **Known:** the Precompute time shown leaves out compiling (SPEC §4.2), so right after opening a Project a run takes longer than shown (2048²: 2.7 to 3.8 s instead of 1.3 s). In panels narrower than about 330 px a Polygon's table scrolls sideways.
  - **Tests:** 1,159, all passed: 1,139 in four parallel groups, then the 20 marked `performance` alone. There `test_the_gpu_memory_estimate_holds_at_2048` failed 4 times in a row (51 to 253 instead of 128 MiB) while another program was using the GPU at up to 40%, then passed in a complete run and 5 times alone. `gui_scenarios.py --application` and a session with key and mouse events (open, type, Draft, wavelength, rename, duplicate, move, delete, undo everything, save, reopen) also ran in a real window, without a Traceback. The width of the panel can't be tested offscreen, where Qt's letters are much wider, so it was measured in a real window: at the default 400 px everything fits. `gui_scenarios.py` has a new `--fullscreen`, and fills the panel before it measures.
  - **Tests after the feedback:** 1,180. The 1,160 not marked `performance` passed in five parallel groups in 90 s (as in WP2.2, with `test_gui_*` on its own). **The 20 marked `performance` never all passed in one run with this change:** in the only complete run 18 did, while Chrome and other programs used a third of the GPU. `test_the_gpu_memory_estimate_holds_at_2048` read 57 instead of 128 MiB, then passed 3 times alone. The 2048² playback test (fixed scale) had a GUI stall of 0.32 s during the Precompute (limit 0.25 s), then passed 2 of 3 times alone (0.253 s once). It isn't this change: in 5 alternating runs the longest stall had a median of 0.149 s (0.133 to 0.226) without it and 0.156 s (0.137 to 0.263) with it, at 62 Frames/s both. Before the change, on an idle GPU, the 20 passed once, and once the 1024² playback test failed for a reason that wasn't recorded. **For WP2.9:** the limit of 0.25 s leaves little room when other programs use the GPU. Repeat the 20 on an idle one.

### WP2.5a: One-sided Sources
- [x] **Status**
- **Depends on:** WP2.5
- **Decided with the user (2026-12-22):** Line Sources and Gaussian Beams get a toggle between one-sided (local +x only) and two-sided. New ones are one-sided. Existing files stay two-sided, so the default of a missing key in the file is two-sided. A Point Source has no direction and no toggle.
- **Deliverables:** the model attribute, the file key, the entry in `FIELDS`, the new default in `app/defaults.py`, the injection in `solver/sources.py` and the kernel, and SPEC §3.5 and §9.
- **Physics (starting point, to be verified):** for u = A s(t − x/c) at x > 0 and 0 behind, the equation of §3.1 gives f = c A s′(t) δ(x) − c² A s(t) δ′(x), with x along the Source's normal. The first term is half of today's, the second is a dipole. Units: (m/s)(u/s)(1/m) = (m²/s²)(u)(1/m²) = u/s². The Source stays soft, so reflected light passes through it.
- **Watch out:**
  - The kernel only has ds/dθ now, and the dipole needs s(θ) as well. Keep V6 (determinism) and the active region (the dipole needs more cells).
  - The dipole needs its own grid correction, or the backward wave doesn't cancel at 10 cells per wavelength.
  - The cancellation is exact only along the normal. A plane-wave part at the angle θ leaves (1 − cos θ) / (2 cos θ) backwards, against (1 + cos θ) / (2 cos θ) forwards: 7% at 30°. For a focused beam, try a dipole along each point's own ray. The ends of a Line Source also radiate backwards. Say so in the tooltip.
  - It also assumes one medium around the Source: not across the surface of a Lens.
- **Acceptance:**
  - A wide collimated beam, at 0° and at 30°, in vacuum and in glass, for all three time signals: the forward amplitude is as accurate as today's, and the backward one is measured and below 1% (Continuous Wave) of it.
  - The backward part of a focused beam is measured and written into the SPEC.
  - Two-sided Sources give the same result as before, bit for bit. The examples load unchanged.
  - A wave reflected by a Curved Mirror passes back through the Source undisturbed.
  - The throughput of SPEC §8 holds.
- **Notes:**
  - The throughput criterion was met in the final run, see the notes of WP2.5b.
  - **Built.** `one_sided` on `LineSource` and `GaussianBeam` (model and file, default two-sided), `True` in `app/defaults.py`, a toggle in `FIELDS`. In `solver/sources.py`, `_with_dipole` adds the dipole. A `GridSource` has a second strength per cell, `value_strength`, which multiplies s(θ) as `strength` multiplies ds/dθ. The kernel skips it where it is 0. The physics is in SPEC §3.5 and the derivation in the docstring of `solver/sources.py`.
  - **The plan's equation is right,** checked in the float64 reference before the kernel was touched. **Its hint for focused beams isn't:** a phased line sends its unwanted wave backwards *mirrored* in the line, not back along the ray. So the dipole stays normal to the line and gets 1/cos φ stronger, instead of being tilted along each ray. For w₀ = 4 λ, d = 8 λ this leaves 0.7% of the focus instead of 2.6% without the correction.
  - **Backwards, measured:** see the table in SPEC §3.5. Continuous Wave, w₀ = 6 λ, at 10 cells per wavelength: 0.10%, 0.07%, 0.10% and 0.08% of the forward amplitude (0° in vacuum and glass, 30° in vacuum and glass; limit 1%). Pulse 0.07 to 0.22%, Wave Packet 0.8 to 3.6%. A plane wave: below 3·10⁻⁵ at 6, 10 and 20 cells per wavelength.
  - **Forwards, one-sided against two-sided:** Continuous Wave 0.9977 to 0.9981 A against 0.9978 to 0.9983 A. Largest error of the time signal 1 λ ahead, in vacuum / glass: Pulse 0.0025 / 0.0035 A against 0.0028 / 0.0052 A, Wave Packet 0.020 / 0.20 A against 0.030 / 0.24 A.
  - **Two-sided, bit for bit:** hashes of u^n, u^(n−1) and I at six steps up to 2,000, in the five examples and five test Scenes, equal to those of the commit before. Compared by hand; no test keeps it, because the bits depend on the GPU.
  - **A Curved Mirror's reflection** (up to 1.9 A behind the Source) comes through a one-sided Source with a difference of at most 0.0024 A, 0.13%.
  - **Decided here, not in the plan:** the difference is of fourth order (a Pulse leaves 0.07% instead of 0.35% in vacuum). The dipole never reaches past a reflective cell or around a closed axis. The correction for steep rays stops at 60°, as 1/cos φ has no limit. Changing the shape in the panel gives a new, one-sided shape.
  - **Dimensional check:** c A s′ δ: [m/s][u][1/s][1/m] = [u/s²]. c² A s δ′: [m²/s²][u][1/m²] = [u/s²]. On the grid, both strengths are increments of u^(n+1), Δt² f: [s²][u/s²] = [u]. `value_strength` = `strength` [u] / G [–], with G = Σ 2 w_j sin(j k dx) [–] and k dx [rad]. φ = atan(s/d), [m]/[m].
  - **For WP2.5b:** `_with_dipole` and `_dipole_symbol` take the Source's angular frequency as an argument, because G depends on it. Give them the Source's own, like `grid_wavenumber`. The cancellation is exact at that frequency only. A one-sided Source fills about 6 cells across the line instead of 2, which `estimates._source_cells` knows (`DIPOLE_REACH`), and beyond 16,384 cells for all Sources together the buffer grows and the kernels compile once more.
  - **For WP2.6:** SPEC §6 gives only the Gaussian Beam an arrow. With this package the arrow could say which way a Source emits, for Line Sources too, and a two-sided one needs its own look. **Decided with the user (2026-12-22):** one arrow for a one-sided Source, arrows both ways for a two-sided one, for Line Sources and Gaussian Beams (SPEC §6).
  - **For WP2.7 and WP2.8:** the arrow keys and drags need nothing new. A dropped Line Source or Gaussian Beam is one-sided toward +x.
  - **Timing, indicative only** (a browser used about 15 to 30% of the GPU; three alternating runs against the commit before, medians): 17.8 G cell-updates/s at 2048² with a two-sided or a one-sided beam, 17.7 before.
  - **Tests:** the 1,253 not marked `performance` passed in six parallel groups (4 minutes on a busy machine). `test_solver_one_sided_sources.py` is new and takes about 2 minutes: give it a group of its own. The slowest group was `test_solver_taichi`, `test_solver_sources`, `test_solver_active_region` (4 minutes), which now run with one-sided Sources too.

### WP2.5b: A wavelength per Source
- [x] **Status**
- **Depends on:** WP2.5a
- **Decided with the user (2026-12-22):**
  - Every Source can have its own vacuum wavelength. Without one it follows the Design Wavelength.
  - **Glass has one n for all of them, at the Design Wavelength,** until M4 (the grid holds one c² per cell). So there is no dispersion: prisms don't split colours. For N-BK7 between 450 and 650 nm this leaves out about 2% in focal length. The panel says so visibly wherever wavelengths differ.
  - The shortest wavelength in use sets the cell size, for the chosen cells per wavelength.
  - **Wavelength or frequency:** a switch chooses which of the two is typed, by default the wavelength. The other one is calculated, f = c₀/λ, and greyed out (550 nm = 545.1 THz). The wavelength is stored. For Sources and for the Design Wavelength.
  - **A Source's ramp time and envelope width count in Periods of its own wavelength,** so a Pulse has the same number of oscillations at any wavelength. The duration and the playback speed stay in Periods of the Design Wavelength.
- **Deliverables:** the above in model, file, solver, estimates and panel. SPEC §1, §2, §3.4 to §3.6, §4.2, §5, the glossary (*Design Wavelength* is no longer shared by every Source) and an ADR if it meets the criteria.
- **To settle at the start, with the user where it is a matter of taste:**
  - **The Intensity average** τ_I = 2 Periods doesn't average out the beat of two wavelengths, whose period is 1/|f₁ − f₂| (450 and 650 nm: 2.7 Periods at 550 nm), so the Intensity view will flicker. A longer τ_I follows changes more slowly, and nearly equal wavelengths beat too slowly for any τ_I.
- **Watch out:**
  - `GridSource` already has its own phase per step. `load_sources` takes one wavelength for all.
  - The Sponge Layer (width 4 λ, σ_max = ω) is tuned for the Design Wavelength. Measure it for the longest and the shortest one in use, and take its width from the longest if needed.
  - Half the shortest wavelength takes 4 times the memory and about 8 times as long. A typed wavelength can therefore run into the limits of SPEC §4.1: check that the reason is shown.
  - `with_design_wavelength`, `cells_per_vacuum_wavelength` and `PropertyEditor` compute the cell size from the Design Wavelength alone. Adding, deleting or duplicating a Source can now change the grid.
- **Acceptance:**
  - Two Sources of different wavelengths in one Scene each give the wave they give alone (superposition, up to rounding), with the right wavelength and amplitude.
  - A Project whose Sources all follow the Design Wavelength gives the same Frames as before, bit for bit.
  - Changing between wavelength and frequency changes nothing in the Project, and tabbing through the fields doesn't either.
- **Notes:**
  - **Final test run for WP2.5a and WP2.5b (2026-12-22, idle GPU):** all 1,310 tests not marked `performance` passed, in seven parallel groups in under 3 minutes. Of the 20 marked `performance`, 19 passed, among them the throughput tests, WP2.5a's last criterion. **One failed:** the 2048² playback test (fixed scale), with a GUI stall of 0.28 s during the Precompute (limit 0.25 s). It isn't new: in 5 alternating pairs of runs the longest stall had a median of 0.162 s and a maximum of 0.249 s with the code before WP2.5 (a1324a4), and 0.159 and 0.248 s now.
  - **Open, for WP2.6** (which profiles the GUI thread anyway): the stalls above 0.2 s come at the very end of the Precompute, in about every third run, also on an idle GPU. Find out what holds the GUI thread there, and fix that instead of raising the limit. **Done in WP2.6** (its notes).
  - **Built.** `Source.wavelength` (m, `None` follows the Design Wavelength; the key `wavelength` in the file, missing = `null`) and `Source.emitted_wavelength`. `Scene.shortest_wavelength` and `has_other_wavelengths`. `grid_source` takes the Source's own ω for everything, so the kernel didn't change. `Medium.from_rasterized` now also takes the Sources, for τ_I. `app/conversions.py` holds the rules for cell size and times. In the panel: wavelength, frequency, the switch *Type in* and the button *Design*. `DerivedValues.notes` is shown under *Please note*.
  - **Superposition, measured** (float64 reference, 450 nm at 1 A and 650 nm at 0.7 A, both one-sided, Design Wavelength 550 nm, 10 cells per 450 nm): the field of both together differs from the sum of the two alone by less than 10⁻¹² A. Amplitudes within 0.08% of the set ones in vacuum and 0.02% in glass (n = 1.5). Wavelengths 452.1 and 651.6 nm in vacuum: that is the grid's own error at this resolution, and matches its dispersion relation within 10⁻⁴. Backwards at most 0.08% of the Source's amplitude. The kernel agrees with the reference within 3·10⁻⁵ for four Sources of four wavelengths.
  - **Bit for bit:** hashes of u^n, u^(n−1) and I at four steps up to 2,001, in the five examples, equal to those of the commit before (eac8462). Compared by hand; no test keeps it, because the bits depend on the GPU.
  - **Decided: the Design Wavelength always counts as in use** for the cell size, also when every Source has a longer one. n, the Sponge Layer and the Periods refer to it, an empty Scene needs it anyway, and adding a Source that follows it never moves the grid. The price is a finer grid than necessary in that case.
  - **Decided: τ_I = 4 beat periods, between 2 and 10 Periods,** only for Continuous Waves of different wavelengths. Reasons, response times and the ripple that is left are in SPEC §3.6. 450 and 650 nm: ±5% instead of ±26%. Two nearly equal wavelengths keep pulsing.
  - **Decided: times.** Changing the wavelength a Source emits rescales its ramp time and envelope width, so the number of oscillations stays. That includes Sources that follow the Design Wavelength when it changes: before this package their times stayed in fs. **The start time counts in Periods of the Design Wavelength,** so that equal numbers start together.
  - **Decided: the Sponge Layer stays as it is.** Reflections are in SPEC §3.4, at most 0.9% for wavelengths a factor of 2 apart (V4 allows 2% and 5%). From 2.5 Design Wavelengths on it gets too weak, and the Scene warns. At 60° the 800 nm wave reflects 2.7% at a Design Wavelength of 550 nm.
  - **Existing Projects** keep their exact cell size on loading, and whenever an edit leaves the shortest wavelength as it is.
  - **No ADR:** the rules are easy to change, and one n for all wavelengths ends with M4. The SPEC holds them.
  - **Dimensional check:** f = c₀/λ: [m/s]/[m] = [1/s], 1 THz = 10¹² 1/s. Rescaled times t λ₂/λ₁: [s][m]/[m] = [s]. T_b = 1/|f₁ − f₂|: [s]. τ_I/T_b and dx/λ_shortest: [–].
  - **For WP2.6:** selecting is unchanged. A Source's own wavelength could be shown in its overlay, but nothing is planned. A Gaussian Beam's outline widens with its own wavelength (z_R = π w₀²/λ), so use `emitted_wavelength(design_wavelength)`, never `design_wavelength`.
  - **For WP2.7 and WP2.8:** go through `edits` (`add_node`, `replace_node`, `delete_node`, `duplicate_node`), which keep the cells per wavelength. An edit that puts a Source into the Scene by hand skips that. Dropped Sources follow the Design Wavelength. The tidy step keeps depending on the Design Wavelength.
  - **For WP2.9:** half the shortest wavelength takes 4 times the memory and 8 times as long. The status bar says so at both limits, but the panel doesn't point at the Source that causes it, except in *Shortest wavelength*.
  - **For M4:** `Material.refractive_index_at` can already take any wavelength. One n per cell sits in `Medium.coefficient`, so dispersion needs one run per wavelength. The notes about glass (`derived_values._dispersion_notes`) go then.
  - **Tests:** new `test_source_wavelengths.py` (6 s). Run and passed, without `performance`: `test_app_conversions`, `_property_editor`, `_edits`, `_document`, `_defaults`, `_estimates`, `_project_tree`, `_project_files`, `_precompute_controller`, `_simulation`, `_worker`, `test_gui_properties`, `_precompute`, `_editor_window`, `test_project_json`, `test_model_validation`, `test_model_imports`, `test_examples`, `test_sources`, `test_source_wavelengths`, `test_solver_interface`, `test_solver_sources`, `test_solver_one_sided_sources` (4 minutes on a busy GPU).
    - **Not run** (little or nothing in them depends on this package): `test_solver_taichi`, `_active_region`, `_validation`, `_rendering`, `test_gui_viewer`, `_transport`, `_view_header`, `test_app_checkpoints`, `_colormaps`, `_display_scale`, `_gpu_memory`, `_number_text`, `_playback`, `test_raster_*`, `test_material_library`, `test_optical_axis`, `test_smoke`, and everything marked `performance`.
    - The panel was looked at in offscreen screenshots only, not in the running program.

### WP2.6: Scene overlays and selection
- [x] **Status**
- **Depends on:** WP2.5b
- **Deliverables:**
  1. **Overlays** in both views (SPEC §6) for Edges, Optical Elements, Sources, Probes and Optical Axes, with halo, selected state and the View menu switch. Overlap icons follow in M3.
  2. **Hit testing** in Qt-free code: the topmost node at a point. Sources, Probes and Optical Axes lie above the Optical Elements and are hit within a few screen pixels of their line. Among Optical Elements, the last in tree order wins. `raster/geometry.py` has `contains`, `local_bounds` and `boundary_points`.
  3. **Click to select**, shared with the Project tree and the Properties panel. A click that turns into a drag pans and selects nothing.
- **Watch out:** the outline must show the same shape as the grid holds. Test it against the rasterizer, not only by eye. Every Frame repaints the view, so cache the outlines and rebuild them only when the Scene changes.
- **Watch out:** playback has almost no time to spare (WP2.3: 58–61 Frames per second in a real fullscreen window at 2048²). Profile what a Frame costs on the GUI thread first, and gain some headroom before adding the overlays.
- **Acceptance:**
  - For every element type, rotated and off centre: points just inside the drawn outline (half a cell) are in the element for the rasterizer, and points just outside are not.
  - Outlines are clearly visible on all colormaps. Screenshots of the double slit and the Lens on Red-White-Blue are checked by eye.
  - Outlines stay thin and sharp down to the deepest zoom (8 cells across), with no visible corners on curved surfaces, so that the border between two Materials can be seen there. They show the true, smooth shape, not the cells' staircase (user's wish, 2026-12-22).
  - Clicking selects the right node where a Source lies over a Lens and where two elements overlap.
  - An element attached to an Optical Axis is drawn where it is rasterized, and can be selected.
  - 60 Frames per second at 2048² with overlays, in both views.
- **Notes:**
  - **Built.** Qt-free in `app/overlays.py`: `scene_outlines`, `edge_outlines`, `node_outlines`, `node_at_point`, and `pieces_within` for clipping. `raster/geometry.py` has `outline_points`, made from the same formulas as `contains`. In the GUI: `gui/overlays.py` (`SceneOverlays`, one for both views; `OverlayImage`, the picture per view; `draw_outlines`) and `gui/scene_plot.py` (`ScenePlot`: painting and clicks). The View menu has *Scene overlays*. What was decided about looks and clicks is in SPEC §6.
  - **Caching.** Outlines are made again only for another Scene or zoom, and drawn again also after panning or selecting. A Frame only copies the finished picture, and only its tiles that aren't empty. `build_count` and `draw_count` prove it in the tests.
  - **The stall at the end of a Precompute: found and fixed.** The first Frames compiled the render kernel three times back to back (u^n in either buffer, and I), 0.12 s each, holding the GIL. `Solver.prepare_rendering` now does it when a new grid is allocated, with 10 ms pauses. Six alternating pairs of runs on an idle GPU (2048², offscreen), longest stall *at the end*: 0.10 to 0.16 s before, and 0 in five of six runs now (0.07 s in the other). The longest stall *anywhere* stays at 0.14 to 0.17 s: that is one compilation of the step kernel. The 0.28 s of the final test run didn't occur in the runs before the fix (at most 0.24 s), so that this was its cause is inferred, not shown. A Precompute on a new grid takes 0.15 to 0.2 s longer, and the first Frames come that much sooner.
  - **Frame cost on the GUI thread,** no GPU, real fullscreen window (two plots of 1806 × 605 px): 6.5 to 6.7 ms before, **3.8 to 4.0 ms now with overlays** for the square 2048² Lens example, of which the overlays are 0.2 to 0.4 ms. For a wide Scene that fills the views 6.5 to 7.4 before, 5.9 to 6.1 now. Gained by leaving out the background below the image, an opaque viewport, and repainting only the Scene's area for a Frame.
  - **60 Frames per second: met.** 2048², real fullscreen window, both views, overlays shown and a node selected, idle GPU, 4 to 6 runs per scale mode, alternating with the old code: 62.2 to 62.7 Frames/s with either scale mode, the same as without this package. The 16 ms tick limits it to 62.5. Panels were at their default sizes.
  - **Zooming** costs about 21 ms per wheel step in both views together in a fullscreen window (14 ms without overlays), panning or a changed selection about 10 ms.
  - **Looked at** (offscreen screenshots with the real solver): double slit and Lens on Red-White-Blue, all eight colormaps, the deepest zoom, rotated elements, one- and two-sided Sources, the Outdated look. On white areas of Red-White-Blue it is the halo that shows a light outline. The window itself was only on screen for the measurements.
  - **Dimensional check:** the plot counts in µm, the model and all outlines in m, sizes on screen in px. pixel size = view width [µm] · 10⁻⁶ [m/µm] / plot width [px] = [m/px]. Hit distance and arrows: [px] · [m/px] = [m]. Chord √(8 R s) for a deviation s: √([m][m]) = [m].
  - **No ADR:** nothing here is hard to change.
  - **For WP2.7:**
    - `node_outlines(node, path, pixel_size, scene)` gives the outline at any Pose, also for a node that isn't in the Scene; for an Optical Axis it includes the attached elements. Draw it with `draw_outlines` in a second, small layer. Changing the document's overlays per mouse move would cost about 10 ms each time. `Pose.to_local` turns a cursor position into the node's frame.
    - Handles belong above everything and are hit before `node_at_point`.
    - Clicks come from pyqtgraph's scene as `ScenePlot.clicked` (at the point where the button was pressed), drags still go to its `ViewBox`. `DRAG_DISTANCE` is the 5 px. `ScenePlot` switches off pyqtgraph's rule that a long press is a drag.
    - Esc is a window shortcut now (`EditorWindow._deselect`). A drag must accept Esc's `ShortcutOverride` event, or Esc deselects instead of cancelling the drag.
    - Whatever draws outside the Scene's area must call `viewport().update()` itself: a Frame no longer repaints it. The viewport is opaque, so `ScenePlot.drawBackground` has to fill whatever the image doesn't cover.
  - **For WP2.8:** `node_outlines` takes a node that isn't in the Scene yet, with any `NodePath`.
  - **For WP2.9:** the tests marked `performance` were not run, among them the playback test with its 0.25 s stall limit. Measure again with all panels open.
  - **Tests:** new `test_app_overlays.py` (2 s), `test_gui_overlays.py` (2 s), and one test in `test_solver_rendering.py`. Run and passed, without `performance`: these, and `test_gui_viewer`, `_editor_window`, `_properties`, `_precompute`, `_view_header`, `_transport`, `test_app_simulation`, `_worker`, `test_solver_interface`, `test_raster_shapes`, `test_model_imports`.
    - **Not run:** all other files, and everything marked `performance`.

### WP2.7: Mouse editing
- [x] **Status**
- **Depends on:** WP2.6
- **Deliverables:** the mouse and keyboard behaviour of SPEC §6: move, rotate handle, Shift, Alt, Esc, middle-drag, arrow keys, the tidy step, the centre line with its guide. The arithmetic (from cursor position and modifier keys to a Pose) is Qt-free and tested on its own.
- **Watch out:**
  - pyqtgraph's `ViewBox` already uses the left drag for panning and handles the wheel. Decide per drag, at its start, whether it moves or pans.
  - Rounding applies to the resulting position, not to the distance moved, so that a dragged node ends on a round number.
  - A node on an Optical Axis can't be dragged. The status bar says that its Gap can be changed in the Properties panel.
  - Moving nodes outside the Scene is allowed: they are clipped (SPEC §3.2) and stay reachable through the tree.
- **Acceptance:**
  - Simulated drags give the expected Pose for each modifier key, at two zoom levels, and in both views.
  - A drag is one Edit, however long, and Esc during it changes nothing. A drag on an unselected Lens pans.
  - A node released near the centre line sits exactly on it (y = height/2), and with Alt it doesn't.
  - No Precompute starts during a drag, and one starts after its end.
  - Dragging an outline over a playing 2048² Scene keeps 60 Frames per second.
- **Notes:**
  - **Built.** Without Qt, `app/node_dragging.py`: `grip_at` (what a press takes hold of), `rotation_handle`, `NodeDrag` (from cursor and modifier keys to a Pose), `resting_point` (tidy step and centre line). `place_node` and `shift_node` in `edits.py`. In the GUI: `gui/node_dragging.py` (`NodeDragging`, the drag under way, one for both views), `MovingOutline` in `gui/overlays.py` (its small layer), and mouse and keys in `gui/scene_plot.py`. All behaviour decided here is in SPEC §6.
  - **Move or pan is decided at the press.** A press on the selected node never reaches pyqtgraph, and everything until its release belongs to `ScenePlot`. pyqtgraph gets all other presses, as before.
  - **No drag can hang:** every end goes through `NodeDragging.drop` or `cancel`, and both emit `ended`, which releases the Precompute delay. During a drag the view claims every key, so shortcuts do nothing. Alt that is still held after a drag is claimed too, or Qt would open the menu bar when it is let go.
  - **The Precompute delay:** `PrecomputeController.hold` and `release`. What falls due in between starts at the release, unless the drag's Edit came first (call `release` after the Edit).
  - **Changed in the Properties panel:** a Draft now survives a move or rotation of its node, unless it concerns the Pose. And whenever another change of the same node drops a Draft, the status bar says so, which it did only for another selection.
  - **Beyond the deliverables, small:** the status bar shows the position or angle during a drag, and the mouse cursor shows what a drag would do.
  - **60 Frames per second: met.** 2048², both views, Lens example, a simulated drag across the centre line, idle GPU, one run of 3 s each. Real fullscreen window (plots 1806 × 605 px): 62.6 Frames/s with 125 mouse moves per second, 62.9 with about 350, and 62.3 without a drag. 95% of the Frames came within 18 ms of the one before (17 without a drag), the longest gap was 27 and 47 ms (18 without). At first the outline was painted at every mouse move: the same average rate, but gaps of up to 60 ms. Now it moves together with the Frames.
  - **Dimensional check:** cursor [px] → plot [µm] · 10⁻⁶ [m/µm] = [m]. New position = position [m] + (cursor − press) [m], rounded to a multiple of the tidy step [m]. Reach of the centre line, handle gap and margin: [px] · [m/px] = [m]. Angle = angle [rad] + difference of two atan2([m], [m]) [rad], rounded in ° (· 180/π and back). Text: [m] · 10⁶ = [µm].
  - **No ADR:** nothing here is hard to change.
  - **For WP2.8:**
    - A dropped node goes to `resting_point(scene, x, y, pixel_size, exact=Alt)`. To draw it under the cursor, give `MovingOutline.show` a `Placement` and a `NodePath` for it (the node needn't be in the Scene). Its `on_centre_line` shows the guide line. `ScenePlot` paints whatever `NodeDragging.outline` holds, and `repaint_moving_outline` repaints just that. Limit it to once per `REPAINT_INTERVAL_MS`, and take it along with the Frames (`follow_frame`). At present only `NodeDragging` does that, for a node that is in the Project.
    - Call `finish_typing()` before the drop, and `precomputes.hold` and `release` around the drag.
    - A drag from the Builder is a Qt drag and drop: the view gets `dragMoveEvent` instead of mouse moves, so nothing of `ScenePlot`'s mouse code applies. Leaving the view must clear the outline.
    - `tests/gui_mouse.py` has a Scene and a simulated mouse for the views.
  - **For WP2.9:**
    - New test marked `performance`, not run as a test: `test_dragging_a_node_over_a_playing_scene_keeps_60_frames_per_second` in `test_gui_viewer.py`. The same scenario (`gui_scenarios.py --drag 8`) was run by hand and met its limits.
    - Everything was tried with simulated events only. By hand, look at: Alt during and after a drag, Alt+Tab in the middle of one, and a real mouse released outside the window.
    - Esc while *panning* still deselects, as before: a pan can't be cancelled.
  - **Tests:** new `test_app_node_dragging.py` (1 s) and `test_gui_node_dragging.py` (9 s). Run and passed, without `performance`: these, and `test_app_precompute_controller` (its random sequences now hold and release too), `_property_editor`, `_edits`, `_document`, `_overlays`, `test_model_imports`, `test_gui_overlays`, `_editor_window`, `_properties`, `_precompute`, `_transport`, `_viewer`.
    - **Not run:** all other files, and everything marked `performance`.

### WP2.8: Builder
- [x] **Status**
- **Depends on:** WP2.7
- **Deliverables:** the right section of SPEC §6: the groups Optical Elements and Sources with a small icon per item, dragged onto either view, with the outline at real size under the cursor, the same rounding and centre line as in WP2.7, and the new node selected. A double-click adds the item at the centre of the view. The hint in an empty Scene. Optical Axis and Probes follow in M3 and are not shown yet.
- **Acceptance:**
  - Every item, dropped into the new Project and into every example, gives a valid Project with the node where it was dropped and with the defaults of WP2.1.
  - A drop outside the views adds nothing. Undo after a drop removes the node.
  - The first Source dropped into an empty Scene starts the Precompute, and playback begins.
  - Dropping an item doesn't change the zoom.
- **Notes:**
  - **Built.** Without Qt, in `app/node_dragging.py`: `NewNodeDrag` (a Builder item on its way, with the methods of `NodeDrag`) and `middle_of_view`. In the GUI: `gui/builder.py` (the panel, its texts, `scene_hint`), `gui/builder_icons.py` (the pictures), and small additions to `NodeDragging` (`begin_new`, `leave`, `added`), `ScenePlot` (`point_below`, `show_hint`) and `LinkedViews` (`begin_adding`, `carry_to`, `edit_to_add`). The defaults come from `builder_node` alone. What was decided about behaviour is in SPEC §6, *Right section*.
  - **Deviation: ordinary mouse events, not Qt's drag and drop** (`QDrag`), which the WP2.7 notes expected. Qt sends all mouse events to the item that was pressed until the release, also from outside the window. So there is no nested event loop during which playback, the worker's signals and the held Precompute would have to keep working, and Esc, Alt, focus loss and the Frames' rhythm are handled by the code of WP2.7. `QDrag` would only add drops into other programs.
  - **The view gets the keyboard** when an item sets off, so `ScenePlot` handles the keys of both kinds of drag.
  - **A new node is told apart** by `NodeDragging.added`, instead of `dropped`. The window then also shows hidden overlays.
  - **Tried with the real worker** in a real window (1900 × 1000, one run, simulated events): Line Source dropped at x = 8 µm into a new Project, plano-convex Lens at x = 25 µm, focus clearly visible in both views. The first Frame came 3.1 s after the first drop, playing from step 0. While the Lens was held over the playing Scene: 62.8 Frames/s, longest gap of a 5 ms timer 9 ms.
  - **Width:** measured in a real window, the longest name needs 120 px and an item has 133 px at the default 280. All items need a height of 682 px.
  - **Dimensional check:** screen [px] → plot [µm] · 10⁻⁶ [m/µm] = [m], then the arithmetic of WP2.7. Middle of a view: view range [µm] · 10⁻⁶ = [m]. The pictures have their own units and touch nothing in the model.
  - **No ADR:** both kinds of drag share `NodeDragging`, so changing to `QDrag` later would only touch `gui/builder.py`.
  - **For WP2.9:**
    - `tests/gui_mouse.py` has `add_item(window, item, view, x, y)` to drag an item to a point [m], and `carry_item` and `drop_item` for its two halves. **The point must be on the screen:** the item asks Qt which widget is under the cursor, and Qt's offscreen screen has only 800 × 800 px. Call `show_views_on_screen(window)` first, or give the offscreen platform a larger screen (`run_on_screen` in `test_gui_editor_window.py`).
    - A drop may be a rounding step beside the point asked for, and within 6 px of the centre line it goes onto the line. For exact values, type them afterwards.
    - By hand, look at: the mouse cursor during a drag (a copy sign over a view, a barred circle elsewhere) and Alt+Tab in the middle of one. Both were only simulated.
    - Two double-clicks put two items on top of each other, a Source even inside a Lens. The new one is selected, so it can be dragged away. Watch whether the user stumbles over it.
  - **For M3:** the Builder shows whatever is in `BUILDER_GROUPS`. A new item (Optical Axis, Probe) needs its defaults in `app/defaults.py`, a picture in `builder_icons.py` and a text in `DESCRIPTIONS`. `add_node` and the outline already know both types.
  - **Tests:** new `test_gui_builder.py` (9 s), and two tests in `test_app_node_dragging.py`. Run and passed, without `performance`: these, and `test_gui_node_dragging`, `_overlays`, `_editor_window`, `_properties`, `_precompute`, `_view_header`, `_viewer`, `_transport`, `test_model_imports`. `gui_scenarios.py --application --offscreen` opened and played all five examples, without a Traceback.
    - **Not run:** all other files, and everything marked `performance`.

### WP2.9: Acceptance and polish
- [ ] **Status**
- **Depends on:** all other M2 packages
- **Deliverables:**
  1. A scripted scenario that builds the plano-convex setup from an empty Project through the interface alone (drop, type, drag, undo, save, open), and compares its rasterized Scene with one built in code.
  2. The performance measurements of SPEC §8 repeated with the full editor, and the GUI's longest stall during an automatic Precompute.
  3. README: starting without a file, the main controls. New screenshots.
  4. A review of the whole M2 code: dead parts of the M1 viewer, duplicated conversions, module docstrings.
- **Acceptance:**
  - **The user builds a Lens with a Source from scratch, without help, and sees the focus.** What was awkward becomes fixes here or items for M3.
  - 60 Frames per second at 2048² with overlays, both views and all panels open. Seeks under 0.5 s.
  - The whole test suite passes, the performance tests on an idle GPU.
  - A dimensional check of every conversion between the interface and the model (µm, Periods, degrees, absorption length).
- **Remains open:** the user's final word on their own test (first point above), which went on with WP2.10 and WP2.11.
- **Last complete test run (2026-12-22, 19:18 to 19:24, idle GPU, 9687b6b, so with WP2.10 and WP2.11):** all 1,814 tests not marked `performance` passed, in seven parallel groups in under 3 minutes. All 22 marked `performance` passed, alone, in 2.5 minutes. The application opened and played all examples without a Traceback.
- **From the user's test, first round:**
  - **Bug, fixed:** switching the automatic Precompute off lasted only until the next drag. The views kept the Project from before a change of the Simulation settings and made the drag's Edit from it, which also brought back an earlier duration. `EditorWindow._on_document_change` now hands them every change. Test: `test_simulation_settings_survive_every_edit_in_the_views`.
  - Alt during a drag seemed to do nothing: it leaves out the tidy step (0.1 µm), which is less than a pixel at the usual zoom. It shows only near the centre line and in rotations.
  - Wishes: WP2.10 and WP2.11.
- **Notes:**
  - **Scripted scenario:** `tests/test_gui_scenario.py` (0.8 s, offscreen, fake worker). Empty Project → Scene size typed → Line Source and plano-convex Lens dropped → values typed → Lens dragged into place, dragged away, undone → saved, New, opened. The Scene equals the one built in code (the typed ramp time and the cell size to 12 digits), the rasterized fields are identical bit for bit, and the glass covers the area that the Lens formulas give within 3%. `Hands` (typing and clicking in the panels) moved from `test_gui_properties.py` to `gui_mouse.py`.
  - **Measured** 2026-12-22, 17:37 to 17:41, idle GPU (1%, 300 MHz), one run at a time. Real fullscreen window 2560 × 1440, 2048² Lens example, both views (1806 × 605 px), all three panels, overlays, Lens selected. Two runs:
    - **Playback:** 62.3 to 62.6 Frames/s in 8 × 3 s, fixed and auto scale. 95% of the intervals at most 17.3 ms. Longest gap 48 ms (once, auto scale), otherwise 18 to 36 ms.
    - **Longest seek:** 0.296 s in both runs, from the time slider to the new Frame (the last step before each of the 4 Checkpoints, the end, and 12 random steps). The estimate said 0.256 s.
    - **Longest GUI stall in an automatic Precompute:** 0.045 to 0.069 s when a Lens moved (first new Frame after 1.8 to 1.9 s). **On a new grid** (cells per wavelength 20 → 19 → 20 → 18 → 20) 0.22 to 0.38 s and 4.8 to 5.1 s until the Frame in the first run, 0.15 to 0.18 s and 3.1 to 3.5 s when the second run repeated the same steps.
    - Cause, inferred from comparing the runs and not looked up in Taichi: a grid changed within a session often gets kernels that Taichi's cache on the disk doesn't have, also when that shape was used before. Compiling them takes about 3 s instead of 1.5 s, and a single one holds the GIL for up to 0.38 s. SPEC §4, §4.2 and §8 are corrected.
  - **Final test run (2026-12-22, idle GPU, 70f16f0):** all 1,575 tests not marked `performance` passed, in seven parallel groups in 4 minutes. Of the 21 marked `performance`, 20 passed. The 1024² playback test failed with a GUI stall of 0.34 s (limit 0.25 s). After the fix below, the three playback tests passed. The others were not repeated, as the fix only changes a limit on disk.
  - **The cause of that stall: compiled kernels missing from Taichi's cache on disk.** With an empty cache the longest stall of that test's scenario was 0.21, 0.42 and 0.21 s, and 0.14 to 0.17 s in a second run with the same cache. Taichi deletes the oldest kernels when the cache is over 100 MiB. Every grid shape adds 36 files (1.6 MiB), so the many shapes of the test suite fill it, and normal use does so in time. **Fixed:** the limit is now 1 GiB (`KERNEL_CACHE_SIZE`). What remains is the first Precompute ever on a grid shape, which still stalls up to 0.4 s and takes about 2 s longer (list for M3). The tests' limit can be missed for the same reason right after the kernels' source has changed: run the test again then.
  - **The 0.28 s stall of the playback test looks gone.** The test's own scenario, 8 runs from 17:40 to 17:41 and one at 17:56 (5%, 300 MHz just before it): longest stall 0.13 to 0.17 s (limit 0.25 s), always while the step kernels compile and never at the end of the Precompute any more. A cache miss could still exceed the limit, for example right after a change of the kernels' source.
  - **No measurement is deferred.** The user needed the GPU again shortly after 17:56, when all of the above had been taken. What remains for an idle GPU is the final run, one command after the other:
    - `C:\Windows\System32\nvidia-smi.exe --query-gpu=utilization.gpu,clocks.sm,memory.used --format=csv,noheader` (idle is a few %)
    - `uv run pytest -m performance` (contains the playback test that had failed)
    - To see a single stall in detail: `uv run python tests/gui_scenarios.py --offscreen`, which prints when each one happened.
  - **Review of the M2 code.** Changed:
    - Removed, used by nothing but their tests: `FRAME_INTERVAL`, `PlaybackClock.restart`, `FramePipeline.request(force=…)`, `PrecomputeJob.cancel_requested`, `SimulationWorker.estimate`.
    - `MICROMETRE`, `FEMTOSECOND`, `MEBIBYTE` and `GIBIBYTE` were defined up to four times, or written as bare numbers. They are in `app/number_text.py` now.
    - **Bug:** an absorption length took only µm and nm, not um, μm (Greek) or mm like every other length.
    - Docstrings that no longer fitted: compile times (`taichi_solver`, `worker`, `simulation`, `estimates`), the example in `playback`, the parts of the window in `gui/__init__`. In `taichi_solver.py` nothing but the docstring changed (same syntax tree without docstrings).
    - **Tests that could not fail:** `pytest.approx` also allows an absolute 1e-12 by default, which is more than any simulated time here [s]. Eleven comparisons of times, among them those of Δt and τ_I, now have `abs=0`. All pass. **For later tests: give `abs=0` when comparing times in seconds.**
    - `test_absurd_input…` typed 1e-300, which failed after solver tests in the same process: Taichi rounds numbers below 1e-308 to 0 on the thread it starts on. In the application that is the worker's, so only the test was wrong. It types 1e-290 now.
    - Glossary: *Scene overlays*.
  - **Dimensional check**, `tests/test_interface_units.py`: 45 cases typed or shown, against values computed there from c₀ = 299 792 458 m/s in SI, to 12 digits (typed) and 9 digits (shown). All agree.
    - Lengths µm, nm, mm → [m]. Fraction and % of the Scene · [m] = [m]. ° · π/180 = [rad]. GiB · 2³⁰ = [byte].
    - Times: Periods · λ [m] / c₀ [m/s] = [s], with the Design Wavelength for the duration and a Source's start, and the Source's own for its ramp and envelope. fs · 10⁻¹⁵ = [s].
    - THz: c₀ [m/s] / (f · 10¹² [1/s]) = [m]. Cells per wavelength: shortest λ [m] / cells [-] = [m].
    - Absorption length [m] ↔ σ [1/s], against c² k² = ω² + iσω, solved with complex numbers: 1 / Im k = [m].
    - By hand, with a script: views (px ↔ µm ↔ m), click, drag, time slider, status bar and the calculated values (cell size, grid, τ_I, GPU memory, steps). All agree.
  - **README** for users, with two new pictures from a real window in `docs/images/` (there were none before).
  - **Tests** run and passed, without `performance`: `test_interface_units`, `test_gui_scenario`, `test_app_property_editor`, `_conversions`, `_defaults`, `_playback`, `_node_dragging`, `_estimates`, `_number_text`, `_precompute_controller`, `_worker`, `_simulation`, `test_model_validation`, `_model_imports`, `test_solver_interface`, `_solver_taichi`, `test_gui_precompute`, `_overlays`, `_viewer`, `_properties`, `_builder`, `_node_dragging`, `_transport`. In the first run of 870 two failed: the 1e-300 case above, and a tolerance I had just changed wrongly. `gui_scenarios.py --application --offscreen` opened and played all examples, without a Traceback.
    - **Not run:** all other files, and everything marked `performance`.
  - **For M3:**
    - Changing the grid (cells per wavelength, Scene size, Design Wavelength, or a Source with a shorter wavelength) compiles for up to 3 s, with short stalls. Worth finding out what Taichi's cache key contains, and whether the kernels can be made to hit it.
    - Two double-clicks on Builder items put the second on top of the first.
    - A Source with a short wavelength makes the whole grid finer (half of it: 4 times the memory, 8 times as long). The limits are reported, but not which Source is the cause.
    - `with_wavelength` and `with_design_wavelength` (`app/conversions.py`) are used by tests only. The Properties panel uses the functions below them, because of the Draft. Remove them, or use them in M3.
    - `property_editor.py` and `properties.py` are the largest files of the interface (638 and 1,099 lines). Not a problem yet, but handles, Gaps and Probes will add to them.
- **Then:** move the M2 packages to `docs/plan/M2.md` and plan M3 with the user.

### WP2.10 Handles for rotation and shape

- [x] **Status**: done 2026-12-22
- **Goal:** the main sizes of a selected node can be dragged in the views, and rotating it finds the right angles by itself. Asked for by the user on 2026-12-22, brought forward from M3.
- **Deliverables:**
  1. **Rotation:** the result snaps to 0°, 90°, 180° and −90° within ±3°. Otherwise 1° steps as before, Shift 15°, and Alt switches off rounding and snapping.
  2. **The rotation handle is a symbol:** an arrow bent into a circle, instead of the plain round one. As visible on every colormap as the overlays (dark halo).
  3. **Shape handles** on the selected node, clearly different from the rotation handle. The node's Pose stays, so sizes grow evenly to both sides:
     - Circle: radius. Rectangle: width and height. Ellipse: both semi-axes. Polygon: every vertex.
     - Lens: clear aperture (at the rim), centre thickness (at a vertex on the axis), and both radii.
     - Curved Mirror: clear aperture, thickness, radius. Line Source: length. Gaussian Beam: waist.
  4. **Radii by bending the surface:** the handle sits on the surface away from the axis, and dragging it along the local x bends the surface while its vertex stays. With the handle at height h and the sag s there, R = (s² + h²) / (2 s). Through s = 0 the surface is flat (R = ∞), and beyond it curves the other way, without a jump. Flat attracts within a few pixels, because it can't be hit otherwise.
  5. **Limits stop the drag instead of failing:** a size stays at the last valid value (|R| at least half the aperture, surfaces that don't cross, Polygon edges that don't cross, sizes above 0).
- **Rules like those of a move** (SPEC §6): only the outline moves, one Edit at the release, Esc cancels, sizes round to the tidy step unless Alt is down, no Precompute during the drag, the values in the status bar, and the panel shows them afterwards. A press on a handle doesn't make the size jump.
- **Handles must not get in the way:** a small node on the screen can still be moved. Handles that would lie on each other or cover the node aren't shown until the user zooms in.
- **Not here:** elements on an Optical Axis (M3), snapping sizes to other elements, handles for the Scene.
- **Acceptance:** every handle has a test of its arithmetic without Qt (also for a rotated node, with its limits, and for a Lens surface from convex through flat to concave), and each kind of node one through the window. 60 Frames per second while a Lens is reshaped. Screenshots of every kind of node with its handles, on a light and on a dark colormap. Dimensional check.
- **Notes:**
  - **Built.** Without Qt: `app/shape_handles.py` (where the shape handles are, which are shown, and what dragging one does) and the right angles in `app/node_dragging.py`. `handles` there gives everything a view shows. In the GUI: both kinds of handle are drawn in `gui/overlays.py`, and `gui/scene_plot.py` only got new cursors. Behaviour and numbers are in SPEC §6, *Mouse and keyboard* and *Editing*.
  - **One path for every drag.** `grip_at` returns a `Grip` or the `ShapeHandle` itself, and `NodeDrag` takes either. `drag.edit(placement)` replaces `edit(pose)`: it takes over the whole node, so moving, rotating, reshaping and adding use the same `drop`. Esc, focus loss, the Precompute delay and the rhythm of the Frames needed no new code.
  - **The model decides what is valid.** `shape_handles.py` has no copy of the model's rules: beyond a limit it searches (50 halvings) for the last value that the model accepts. For a vertex it looks at the places where an edge can meet another one. The result depends on the present cursor alone.
  - **Decided here** (suggestions in the task, tried on screenshots of all five Presets):
    - Radii at 0.7 of half the aperture instead of 0.5: the sag is twice as large there, so a pixel changes the radius half as much. For the biconvex Preset with the whole Scene in view that is still about 8% per pixel. Finer: zoom in, or type.
    - The thickness handle of a thin Lens, mirror or wall floats beside it. On the surface it would lie 5 to 10 px from the middle, where one takes hold of the node.
    - The waist handle is at w₀, so it shows what the number means.
    - Undo calls a drag what the panel calls the same change: "Change Front radius R₁ of Lens 1".
  - **Beyond the deliverables, small:** the opposite side as a second place, "(limit)" in the status bar, Shift for a vertex.
  - **Not obvious:** a dragged radius is rounded even if it comes back to where it was (34.2 → 34 µm), like a position off the tidy step.
  - **60 Frames per second: met.** 2048² Lens example, both views, all panels, offscreen window of 1800 × 1000, idle GPU (6 to 10%, 300 MHz just before), one run of 3 s, front surface bent through flat and up to both limits with 125 mouse moves per second: 62.3 Frames/s, 95% of the intervals at most 17.8 ms, the longest 19.5 ms. Not measured in a real fullscreen window. As a test: `test_dragging_a_node_over_a_playing_scene_keeps_60_frames_per_second`, now also with `--reshape radius_1` (marked `performance`, not run as a test).
  - **Cost of one mouse move:** 0.14 ms for a radius, 0.7 ms at a limit, 2 to 6 ms for a Polygon with 50 vertices. Looking for a grip below the cursor: 0.1 to 0.2 ms.
  - **Dimensional check:** cursor [px] → plot [µm] · 10⁻⁶ [m/µm] = [m]. Shift [m] · unit vector [–] · growth 1 or 2 [–] = change of a length [m]. Sag s = h² / (R (1 + √(1 − h²/R²))): [m²]/[m] = [m]. R = (s² + h²) / (2 s): [m²]/[m] = [m]. Rounding of R: |dR/ds| = |s² − h²| / (2 s²) [–] · pixel size [m/px] · 1 px = [m]. Reaches, gaps and distances: [px] · [m/px] = [m]. Fractions of a vertex's way: [m²]/[m²] = [–]. Angles: [rad] · 180/π = [°] for snapping, and back. Text: [m] · 10⁶ = [µm]. The tests compute the expected sizes by hand in µm.
  - **No ADR:** nothing here is hard to change.
  - **For WP2.11:**
    - While a node is dragged, `Placement.node` is the node as it would become, for a move, a rotation and a reshape alike, and `MovingOutline` draws it. Focal points that follow belong there: a function from a node to its marks, used by `MovingOutline.paint` and `SceneOverlays`. **`MovingOutline.areas` must report every pixel that is drawn**, or traces stay: `test_only_what_the_outline_covers_is_painted_again` checks it. A focus is far from the outline, so give it an area of its own.
    - The radius of a surface can now change its sign or become infinite in the middle of a drag, so the focal length passes through infinity.
    - Handles are drawn last and above everything. A mark must not look like a white square, a white dot, or a cyan one (Point Source), and it isn't hit by the mouse.
    - The calculated values of the panel only change at the drop, as the Project does.
    - The pictures in `docs/images/` still show the old round handle. Take new ones when the focal points are in, from a real window (offscreen has no letters).
  - **For M3:** a Probe needs one line in `_places` (like a Line Source) and its length in `_longer_side`. Elements on an Optical Axis have no handles: a size also moves the ones behind them.
  - **By hand, look at:** whether the bent arrow and the small handles are easy to hit, and whether bending feels right. Everything was tried with simulated events only.
  - **Tests:** new `test_app_shape_handles.py` (3 s), and new ones in `test_app_node_dragging.py` and `test_gui_node_dragging.py`. Run and passed, without `performance`: these, and `test_app_edits`, `_conversions`, `test_model_imports`, `test_gui_overlays`, `_builder`, `_scenario`, `_editor_window`, `_viewer` (which opens and plays all examples): 455.
    - **Changed expectations:** two rotations that ended 1° beside a right angle now snap to it, and a grab at the middle of a rectangle's side is its width handle.
    - **Not run:** all other files, and everything marked `performance`.

### WP2.11 Focal points

- [x] **Status**: done 2026-12-22
- **Goal:** one sees where a Lens should focus, and how far the real focus is from the textbook one. Asked for by the user on 2026-12-22, brought forward from M3.
- **Known from M1:** the brightest point lies short of the paraxial focus, by 3.8% of f at NA 0.25 and 6.6% at NA 0.33, from physics alone (diffraction and spherical aberration). The Presets have an NA near 0.3.
- **Decided by the user on 2026-12-22: both marks.** A small **crosshair at the paraxial (textbook) focal point**, and a **small dot where the brightest point is expected**.
- **Deliverables:**
  1. **Crosshairs** at the paraxial focal points on both sides of every Lens (thick-lens formula, n at the Design Wavelength), and at that of every Curved Mirror (|R|/2 in front of a concave one). Those of a diverging Lens or a convex mirror are virtual, and look different. None for a plate without power.
  2. **The dot:** the brightest point on the axis for a plane wave along the axis that fills the whole aperture, with the Design Wavelength. Calculated on the CPU from the exact path of the rays through the Lens and the interference of what leaves it (2D, no paraxial approximation), without the solver. On each side for light from the other one, because an asymmetric Lens has different aberrations in the two directions. No dot where there is no real focus.
  3. They follow while the node is moved, rotated or reshaped, and never hide the focus itself.
  4. **Calculated values in the Properties panel:** the focal length, and the distances of both marks from the Lens. In words: what the dot assumes, and that another Source (shorter than the aperture, tilted, a Point Source) focuses elsewhere.
- **Not here:** marks that take the actual Sources or other elements in the way into account; elements on an Optical Axis get marks if that costs nothing extra.
- **Acceptance:** the paraxial values agree with independently calculated numbers, for all five Presets in both directions. The dot agrees with the simulated brightest point on the axis (time-averaged Intensity) for at least three Lenses of different NA and form and one concave mirror. State the differences, and set the test's tolerance from the grid error known from V3, not from the result. 60 Frames per second while a Lens is reshaped. Dimensional check. New README pictures, which still show the old round handle.
- **Notes:**
  - **Built.** Without Qt: `app/expected_focus.py` (rays, interference, search for the brightest point) and `app/focal_points.py` (textbook values, `focal_marks` of a node, `scene_focal_marks`). Drawn in `gui/overlays.py`, by `SceneOverlays` and `MovingOutline`. Values and note of the panel: `app/derived_values.py`. Rules and looks are in SPEC §6, *Focal points*. New terms: Focal point, Expected focus.
  - **Textbook values** agree with ray transfer matrices to 10⁻⁹ for all five Presets in both directions, and with a Lens calculated by hand.
  - **The dot against the simulation.** Distances from the vertex in wavelengths, difference = (simulated − expected) / f:

    | Element | NA | a²/(λ f) | f | Focal point | Expected focus | Simulated at 12 / 18 / 24 cells/λ | Difference |
    |---|---|---|---|---|---|---|---|
    | Plano-convex, curved side first | 0.30 | 9.0 | 100 | 92.67 | 87.23 | 86.21 / 86.75 / 86.81 | −1.02 / −0.48 / −0.42% |
    | Plano-convex, flat side first | 0.30 | 9.0 | 100 | 100 | 82.17 | 81.94 / 82.17 / 82.52 | −0.23 / −0.01 / +0.35% |
    | Biconvex | 0.39 | 11.6 | 77.32 | 72.68 | 64.22 | 63.66 / 63.98 / 64.12 | −0.73 / −0.32 / −0.13% |
    | Meniscus | 0.20 | 8.6 | 204.9 | 189.81 | 165.27 | 163.82 / 164.86 / 164.93 | −0.70 / −0.20 / −0.16% |
    | Concave mirror | 0.40 | 12.0 | 75 | 75 | 74.07 | 73.72 / 74.03 / 74.09 | −0.46 / −0.04 / +0.03% |

    - The known error of the grid at 12 / 18 / 24 cells/λ is −0.87 / −0.33 / −0.23% (V3, WP1.14), and 0.75% for a mirror at 12. The test runs at 12 and allows twice that. The limit was set before the comparison.
    - At 24 cells/λ, the two plano-convex cases (−0.42%, +0.35%) are beyond the V3 error. With the finite Source and the rim (below) the calculation gives 87.01 and 82.51, so 0.2% or less remains.
  - **The Presets in a new Project lie further off,** because their Fresnel number is only around 3. Same units, at 10 / 20 cells/λ:

    | Preset | f | Focal point | Expected focus | Difference |
    |---|---|---|---|---|
    | Biconvex | 61.18 | 58.74 | 54.01 | −2.00 / −0.33% |
    | Plano-convex, light from the front | 59.96 | 54.81 | 51.19 | −2.23 / −1.03% |
    | Plano-convex, from the rear | 59.96 | 59.96 | 48.89 | −1.51 / −0.35% |
    | Meniscus, from the front | 57.93 | 50.88 | 45.66 | −2.00 / −0.70% |
    | Meniscus, from the rear | 57.93 | 59.54 | 44.59 | −2.71 / −1.57% |
    | Concave mirror | 60 | 60 | 58.60 | −1.51 / −0.46% |

    - **The grid explains 1.55% at 10 cells/λ and about 0.3% at 20. The rest is physics that the dot leaves out**, each checked with a calculation of its own: a Line Source as long as the aperture is weaker near its ends, and a wave is weaker along the rim of the glass, the more the thicker the rim. With both, the calculation gives 50.64 for the plano-convex Preset from the front (simulated 50.57) and 45.38 for the meniscus from the front (45.26).
    - **Not fully explained:** the meniscus from the rear. The simulation settles at 43.7 on ever finer grids, the calculation with both effects at 44.8. Its outer rays (beyond 92% of the aperture) are totally reflected, and those beside them leave almost along the surface, where rays are a poor description. With the aperture reduced to 16 wavelengths on either side of the axis, so that no ray is totally reflected, 0.25 wavelengths (0.4% of f) remain. That fits, but isn't a proof.
    - Both effects were left out on purpose: the plan defines the dot for a plane wave and by rays, and they would need the Source. Adding them later means a weight per ray in `axial_intensity`.
  - **Time for one Lens**, both directions: 0.6 to 1.6 ms for the Presets in a new Project, 2 ms at most while a surface is bent from limit to limit. In a Scene 2048 cells high 0.7 to 3 ms, at most 6.4 ms. At 4096 up to 12 ms. A move or a rotation costs 0.02 ms, as the result is kept. No Numba needed.
  - **60 Frames per second: met.** `gui_scenarios.py --project examples/plano_convex_lens_2048.json --drag 8 --reshape radius_1 --offscreen` on an idle GPU (3 to 5%, 300 MHz just before), one run of 3 s: 62.6 Frames/s, 95% of the intervals at most 17.4 ms, the longest 19.6 ms. Not measured in a real fullscreen window.
  - **Decided here:** pink, because cyan, white, green, yellow, orange and violet have a meaning already. No dot below 3.6 times the incident intensity: an empty slit alone makes 1.80, and a weak Lens hardly moves that maximum. Marks on an Optical Axis cost nothing extra, so they are there.
  - **Dimensional check:** 1/f = [–] · (1/[m] + [–] · [m]/[m²]) = [1/m]. Distances f · [–] = [m]. Phase k r = [rad/m] · [m] = [rad]. Amplitude √(T/cos θ · ds/dh) · dh / √r = [m]/[√m] = [√m], and |U|² = [m]/λ = [–]. Lag y² / (√(x² + y²) + x) = [m]. Panel: [m] · 10⁶ = [µm]. As a test: all lengths scaled by 550 · 10⁻⁹ give the same result, scaled.
  - **Tests:** new `test_app_expected_focus.py`, `test_app_focal_points.py`, `test_solver_focal_points.py` (14 s), and new ones in `test_gui_overlays.py` and `test_gui_node_dragging.py`. Run and passed, without `performance`: these, and `test_app_overlays`, `_project_tree`, `_property_editor`, `_shape_handles`, `test_interface_units`, `test_model_imports`, `test_gui_builder`, `_properties`, `_editor_window`, `_scenario`. On the way, `test_absurd_input_never_breaks_anything` found an overflow for sizes of 1e300, which is fixed.
    - **Changed expectation:** a Lens now always has a note in the panel, about what the dot assumes.
    - **Not run:** all other files, and everything marked `performance`.
  - **By hand, look at:** whether the marks are easy to see without disturbing, and whether the panel's four distances are clear.

## M3: Optical design convenience (outline)

- Shape handles and focal points came with M2 (WP2.10, WP2.11). What is left of them: handles for elements on an Optical Axis, and for a Probe.
- Optical Axis in the interface: add one from the Builder, attach and detach elements, drag Gaps, move or rotate the whole axis. Reordering by dragging in the Project tree.
- Snap to grid and to other elements (the centre line is in M2), and overlap warning icons in the views.
- Probes: placement from the Builder, the Probe strip with profile plots. On a 1440 px high screen two views already fill the height, so decide what gives way.
- In-app help with the consequences listed in SPEC §1.
- Optional *Show grid cells* at deep zoom: the cell grid, with each cell shaded by its Material as the solver holds it (glass cells are area-weighted mixes, reflective and absorbing ones a staircase, SPEC §3.2).

## M4: Colour and accuracy upgrades (outline)

- Dispersion and colour: one run per wavelength with n(λ) from the Material Library, composited into a colour image (Sources have wavelengths of their own since WP2.5b). The apochromat becomes possible.
- Revisit the open questions in SPEC §9 (PML).
