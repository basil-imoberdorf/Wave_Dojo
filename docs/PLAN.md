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
- Tests of the worker's start and of the whole window run in a fresh process (`tests/app_scenarios.py`, `tests/gui_scenarios.py`), as the application does, so that nothing loaded before hides what the start needs (WP1.8).
- No call of the solver holds the GIL while it waits for the GPU (WP3.2). Importing Numba and loading its functions does, so the worker does that when it starts, and the window opens only after `worker.ready` (WP1.11).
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
- Any edit to `raster/sampling_kernel.py` invalidates Numba's cache: the next process compiles for about 4.3 s (WP1.11).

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
- How to run the whole suite in parallel groups: see *Carried forward from M4*.

**Open, small**
- Two double-clicks on Builder items put the second on top of the first (WP2.8).
- A Source with a short wavelength makes the whole grid finer (half of it: 4 times the memory, 8 times as long). The limits are reported, but not which Source is the cause (WP2.5b).
- `with_wavelength` and `with_design_wavelength` in `app/conversions.py` are used by tests only (WP2.9).
- The Expected focus of a meniscus Lens lit from the rear is 1.6% of f off the simulation, not fully explained (WP2.11).

---

## M3: Faster waves and optical design convenience

Goal: the waves follow an edit at once, and a real optical instrument can be built with the mouse. **The work packages, with their notes and measurements, are in [docs/plan/M3.md](plan/M3.md).**

| Package | Status | Result |
|---|---|---|
| WP3.1 Tests that fit any solver | done | Fixture `solver_class`, comparison with a float64 reference |
| WP3.2 The CUDA solver | done | Native kernels (ADR 0007), 43 to 46 G cell-updates/s |
| WP3.3 Checkpoints in GPU memory | done | Longest seek 0.06 s at 2048². 1 GB of the GPU stays free |
| WP3.4 Calibration and estimates | done | Precompute times within 10%, calibration in 1.5 s |
| WP3.5 The waves follow at once | done | Previews: 0.08 to 0.15 s at 1024² from an edit to its waves |
| WP3.6 Taichi goes | done | One solver, the window opens in 1.6 s |
| WP3.7 Study: do the showcases convince? | done | Go for the Cooke triplet and the telescope, four more glasses |
| WP3.8 On and off | done | Eye, H, dashed outlines, Reverse |
| WP3.9 Conic surfaces | done | Parabolic Mirror and Aspheric Lens |
| WP3.10 Probes and the Scope | done | Live curves in a window of their own |
| WP3.11 The Optical Axis by mouse | done | Attach, slide, detach |
| WP3.12 The Optical Axis for optical design | done | Common focal points, "afocal", cementing |
| WP3.13 Snapping | done | To focal points and the positions of other nodes |
| WP3.14 Showcases and acceptance | done | *File → Examples*, F1. The user rebuilt the telescope by hand |
| WP3.15 Show grid cells | done | From 8 px per cell |
| WP3.16 Display | done | Raw values, header buttons, three new colormaps |
| WP3.17 Resizing the Scene with the mouse | done | Drag its Edges and corners |
| WP3.18 Docking signs and named focal marks | done | "=", "≠", "×". Cemented Lenses count as one |
| WP3.19 Snapping to where two axes cross | done | For folded setups |
| WP3.20 Reflected focal points | done | Flat mirrors turn the marks. Example: Newtonian telescope |

**M3 done 2026-12-23.** The user built the telescope and a Newtonian telescope by hand and is happy with it. The final run, on the finished code:
- 3,461 of 3,463 tests without `performance` passed in eight parallel groups (3:14 minutes). The two others, in `test_gui_scope.py`, didn't wait until the picture that they look at had arrived, up to 16 ms later. They do now, and the file passed 29 times out of 29, on an idle and on a busy PC. Nothing was wrong in the application.
- All 51 `performance` tests passed alone on the idle GPU (5:00 minutes).
- On the real screen, `--axis`, `--snapping`, `--docking`, `--edges` and `--scope` pass. One check of `--axis` was out of date since WP3.18 and is corrected.
- In fullscreen at 2560 × 1440: 62.4 Frames/s with the Lens at 2048², Scope and five Probes, and 62.6 to 62.7 while an element is dragged, also in both telescopes. 95% of the intervals are at most 20 ms, the longest is 33 ms.

### Carried forward from M3

The package in brackets has the details in `docs/plan/M3.md`.

**The solver**
- After a change of `wave_kernels.cu`, or of a constant that it uses: `uv run python -m wave_dojo.solver.compile_kernels`, and commit the PTX too. Comments count for the hash (WP3.2).
- At most 4,096 different pairs of 1/n² and σ in a Scene, about 250 glasses. More is a clear error (WP3.2).
- A saved state fits only the Medium object that it was saved with (WP3.3). `GpuArray` frees nothing by itself.
- **The first edit after a pause of 2 s or more is 0.2 to 0.4 s slower**, because the GPU lowers its clocks. Accepted by the user. If it ever bothers: give the GPU work when a drag starts, in `PrecomputeController.hold()` (WP3.4, WP3.5).
- Whoever implements or fakes `Solver.render` must take `interpolated` (WP3.16).

**The interface**
- `placed_elements()` and `Scene.enabled_sources` are the one place that knows what is on (WP3.8). `OpticalAxis.vertices` is the one that adds up Gaps and thicknesses (WP3.14).
- Whatever is new in a drag must be in `MovingOutline.areas` (WP3.18). An image can be displaced while Outdated waves show: use `frame_item.mapRectToScene` (WP3.17).
- **What attracts** is in the docstring of `app/snapping.py`, the light's way over flat mirrors in `app/flat_mirrors.py`, contacts in `app/contacts.py`, which only asks the rules of the model.
- **The header of a view is full** (589 of 600 px). Another button needs something to go (WP3.16).
- The reach of 6 px is three constants: `CENTRE_LINE_REACH`, `AXIS_REACH`, `REACH`. Change them together (WP3.14).
- A flat mirror that is dragged near an axis attaches and turns to its direction. At 45° it is placed with Alt (WP3.19).

**Tests and measuring**
- `gui_scenarios.py` tries the real window: `--axis`, `--snapping`, `--docking`, `--edges`, `--display`, `--scope` (its program must be in front), `--follow`, `--readme` for new README pictures. Tell the user before windows open on the screen.
- `projects/` holds the user's own Projects. Never change them for a package or a test.

**Open, small**
- "Afocal" and the magnification count only the Lenses on one axis, so the Newtonian telescope has none (WP3.20).
- A flat mirror that catches only a part of the light counts as if it caught all: only the axis decides (WP3.20).
- A flat cemented surface exactly on a column of samples can leave a film of vacuum a quarter of a cell thick, which nothing reports (WP3.7).
- The dot of a very strong Lens with circles is 2.7% of f off, on any grid (WP3.9).
- With a flat mirror added to a telescope of seven Lenses, the first move of a drag takes up to 18 ms, about one Frame (WP3.20).
- Nothing was tried on two monitors or with a screen scaling other than 100%.

---

## M4: Colour

Goal: **a white beam, made of red, green and blue, hits a grating and a prism side by side. Both split it into three coloured beams, in opposite order:** the grating bends red the most, because of λ itself, the prism blue, because of n(λ). Planned with the user on 2026-12-23. Whatever this picture doesn't need has to justify itself separately. **The work packages, with their notes and measurements, are in [docs/plan/M4.md](plan/M4.md).**

| Package | Status | Result |
|---|---|---|
| WP4.1 Study: do grating and prism convince? | done | Go: focused beams, a prism with V = 10, a reflective grating with d = 0.8 µm |
| WP4.2 The diffraction grating | done | A Basic Shape with any Material, rays of its orders, V7 |
| WP4.3 Glass for several wavelengths | done | Abbe number, ends of the valid range, n corrected for the grid |
| WP4.4a Several waves on one grid | done | Solvers that act as one, the sum of their waves on the GPU, ADR 0008, V8 |
| WP4.4b One run per wavelength | done | Every wavelength has its own n on screen. K wavelengths take K times the time and the memory, 62 Frames/s with three at 2048² |
| WP4.5 The Spectrum | done | The wavelengths of the Scene, their colours, the choice on the Source |
| WP4.6 Colours of light | done | Both views show each wavelength in its colour, preselected with several. 62 Frames/s with three at 2048² |
| WP4.7 Marks and Scope per wavelength | done | Rays, angles, crosshairs and Scope curves for each wavelength, the chromatic shift. Dragging a grating is even again: 95% under 17 ms |
| WP4.8 Examples and acceptance | done | The example with white light, 6.9 s, help and README. All six directions within 0.35° |

**M4 done 2026-12-25.** The user was asked to build the setup by hand and to judge it, and closed the milestone. The final run, on the finished code (2026-12-24):
- All 3,919 tests without `performance` passed: 3,918 in eight parallel groups (3:41 minutes), and one that came with the last fix. After it, all tests of the interface ran once more.
- All 81 `performance` tests passed alone on the idle GPU (8:15 minutes).
- The example with white light: all six directions within 0.35° of the calculated ones, Precomputed in 6.9 s, 62.4 Frames/s.

### Carried forward from M4

The package in brackets has the details in `docs/plan/M4.md`.

**Several wavelengths**
- **What computes waves never meets a Source with the Spectrum.** `Scene.single_wavelength_sources` has a copy of it for each entry that is on, and `sources_by_wavelength` sorts them into runs. Estimates, memory, Precompute and calibration follow from these two (WP4.4b, WP4.5).
- A `Simulation` always has a `SolverGroup`, also for a single wavelength: `waves` acts as one solver, `waves.solvers` are the single ones, the longest wavelength first (WP4.4a, WP4.4b).
- **The solver gets n′, the interface shows n.** A test that compares the solver's Medium with a grid of its own must call `rasterize` with `indices_on_grid(scene)` (WP4.3).
- Colours aren't part of `simulation_inputs`: a new one redraws the views without a Precompute (WP4.6).
- `FieldColormap.COLOURS_OF_LIGHT` and its twin for the Intensity are equal as texts, so in a dictionary they are one key (WP4.6).
- The CIE colour table is under CC BY-SA 4.0, unlike the colormaps. Keep that in mind before publishing the repository (WP4.5).

**Measuring directions**
- **The brightest point of a focused beam isn't its direction:** behind a prism or in an order of a grating it lies up to 1.4° aside (coma). Use a wide collimated beam, or the mean over plane waves as in `tests/test_examples.py` (WP4.1, WP4.7, WP4.8).
- The limit of 0.5° behind a prism needs 12 cells per shortest wavelength. At 10 it is 0.9° (WP4.1).

**Painting**
- Hundreds of small areas make Qt slow. With rays, the whole view is one area in `MovingOutline.areas` (WP4.2). The picture of a dragged outline is drawn once and copied into both views (WP4.7).
- `ScenePlot` must not let Qt cache its background, as pyqtgraph does by default: it leaves out what the waves cover (WP4.8).

**Tests and measuring**
- **The whole suite takes about 12 minutes** (WP4.8): eight parallel groups without `performance` (3:41), then `pytest -m performance` alone on an idle GPU (8:15). The groups: `test_examples`, `test_gui_viewer` | `test_solver_active_region`, `_group`, `_rendering` | `test_solver_validation`, `_reference`, `_focal_points` | `test_app_simulation`, `_worker`, `_precompute_controller` | one half of the other `test_gui_*` | their other half | the other `test_app_*` | everything else.
- **A calibration measured on a busy GPU corrects itself** (2026-12-25, SPEC §4.2): a Precompute in less than 85% of its estimate, without the set-up, disproves it (`calibration_is_disproved`). Then `worker.calibration` becomes None again, at any moment for the GUI's thread, and the next Precompute measures. Measured as a share of the estimate: 0.68 to 0.80 with the wrong calibration of WP4.8 (five examples), at least 0.98 with a right one (21 Scenes, from 100² to 4096² cells, also empty, with 64 Sources and in white light). Whoever makes the solver faster must raise `CALIBRATION_VERSION`, as before. A calibration that is less than about 15% too slow isn't noticed. Tests after the change: all 3,927 without `performance`, and the 50 with it that a Precompute, a Preview or an edit can affect. One of those (two wavelengths at 2048²) was 14% off in the first run, as something else used the GPU for a few seconds. Alone it passed twice, within 1%.
- Agreed with the user: a package runs only the `performance` tests that it can affect. All of them only if the solver or its kernels change, and at the end of a milestone (WP4.7).
- **A GUI test that waits for a timer of the application uses `wait_until`** (`tests/gui_mouse.py`), not a fixed time, which is too short now and then on a busy PC. And if it compares two pictures, no Outdated image may turn grey between them: set `OUTDATED_DELAY` to 0. Four tests were unreliable because of this and are corrected (2026-12-25).
- A script that opens an `EditorWindow` must not wait with `QTest.qWait`, or the worker hardly gets on. A `QEventLoop` works (WP4.7).

**Open, small**
- If the splitter makes the views differ in height by more than a few pixels, dragging a grating with many slits in white light may fall below 60 Frames/s. Not measured (WP4.7).
- If only the grating is tilted and not the light, its rays point beside the real beams. The panel and the help say so (WP4.2).
- A user who had 12 cells per wavelength before choosing the Spectrum gets 10 after leaving it. Undo gives 12 back (WP4.5).

---

## Next milestone

None is planned yet. What was left out of M4: PML and grazing incidence, anti-reflection coatings, an internal ramp for absorbers, decenter and tilt on an axis, pulses that spread in glass, curved or blazed gratings, weights per wavelength. SPEC §9 has the open questions, and *Open, small* above what each milestone left behind.
