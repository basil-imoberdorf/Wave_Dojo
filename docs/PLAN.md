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
- **The whole suite takes 7 to 8 minutes** (WP3.14): eight parallel groups without `performance` (under 3 minutes, the slowest being `test_gui_*`), then `pytest -m performance` alone on an idle GPU (4:24). The groups: `test_examples`, `_app_simulation`, `_app_worker`, `_solver_focal_points` | `_solver_validation`, `_source_wavelengths` | `_solver_reference` | `_solver_sources`, `_solver_cuda` | `_solver_one_sided_sources` | `_solver_active_region`, `_solver_stepping` | `test_gui_*` | everything else.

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

Goal: **a white beam, made of red, green and blue, hits a grating and a prism side by side. Both split it into three coloured beams, in opposite order:** the grating bends red the most, because of λ itself, the prism blue, because of n(λ). Planned with the user on 2026-12-23. Whatever this picture doesn't need has to justify itself separately.

| Package | Status | Content |
|---|---|---|
| WP4.1 Study: do grating and prism convince? | done | Go: focused beams, a prism with V = 10, a reflective grating with d = 0.8 µm |
| WP4.2 The diffraction grating | done | A Basic Shape with any Material, rays of its orders, V7 |
| WP4.3 Glass for several wavelengths | done | Abbe number, ends of the valid range, n corrected for the grid |
| WP4.4a Several waves on one grid | done | Solvers that act as one, the sum of their waves on the GPU, ADR 0008, V8 |
| WP4.4b One run per wavelength | done | Every wavelength has its own n on screen. K wavelengths take K times the time and the memory, 62 Frames/s with three at 2048² |
| WP4.5 The Spectrum | done | The wavelengths of the Scene, their colours, the choice on the Source. The views don't show the colours yet |
| WP4.6 Colours of light | done | Both views show each wavelength in its colour, preselected with several. 62 Frames/s with three at 2048² |
| WP4.7 Marks and Scope per wavelength | done | Rays, angles, crosshairs and Scope curves for each wavelength, the chromatic shift. Dragging a grating is even again: 95% under 17 ms |
| WP4.8 Examples and acceptance | built, trial by the user open | The example with white light, 6.9 s, help and README. All six directions within 0.35° |

**Decided with the user**
1. **Three colours, not a rainbow.** A Source emits the Design Wavelength, a wavelength of its own, or the **Spectrum**: a list of wavelengths that belongs to the Scene, so that all Sources share it. By default it has 630, 532 and 467 nm, the primaries of the screen standard Rec. 2020. Entries can be added, deleted and switched off. There is no fixed limit, only the warnings about time and memory that exist already. There is no colour mode of the program either: what a Source emits is physics and belongs in the Project.
2. **Every wavelength in use gets its own run with its own n**, also without a Spectrum. Sources with the same wavelength share a run, so they interfere. The special averaging for beats (SPEC §3.6) goes away. Existing Projects with two wavelengths take twice as long.
3. **One grid for all wavelengths**, set by the shortest one. A grid for each would save about 30% of the time, but their waves could no longer be added cell by cell.
4. **n is corrected for the grid, always**, also with a single wavelength: averaged over all directions, waves in glass then have the right length compared with those in vacuum. The interface shows the true n.
5. **Choosing the Spectrum raises the resolution** to 12 cells per shortest wavelength, if it is lower. The user accepts the longer Precompute.
6. **The views** get one more entry in their colormap dropdown, *Colours of light*. Intensity: each wavelength in its colour, added up. Field: each wavelength's crests in its colour, added up, troughs and zero black. It is preselected when more than one wavelength is in use. The other colormaps show the sum of all waves.
7. **Colours** follow the wavelength automatically, all equally bright, until the user picks one. Light beyond the visible range gets the colour at its end. Each wavelength of the Spectrum has the full amplitude of its Source.
8. ***Custom n* gets an optional Abbe number**, so that a prism can show in a Scene this small what a real one shows. Below 20 the panel says that no real glass spreads colours that much.
9. **A glass without data at a Source's wavelength** uses n at the nearest end of its range, with a note. The Design Wavelength must still lie within it. (The user's Newtonian telescope has beams of 150 nm. Its Lens now has a Custom n of 1.5, which is the same for every wavelength.)
10. **The grating** is a row of bars of any Material: reflective, absorbing or glass.
11. **Marks:** rays for the orders of a grating, a crosshair per wavelength for a selected Lens or axis. Everything else, also what attracts, stays with the Design Wavelength.
12. **The Scope** can split the selected Probe by wavelength.

**Not in M4:** PML and grazing incidence, anti-reflection coatings, an internal ramp for absorbers, decenter and tilt on an axis, pulses that spread in glass, curved or blazed gratings, weights per wavelength.

**What was calculated beforehand (2026-12-23)**

*How far the colours separate*, for 630 / 532 / 467 nm. The prism has 60° and is lit at the angle of minimum deviation for green, the grating at normal incidence. "Separation" is the distance between neighbours 100 µm behind it, divided by the sum of their 1/e² radii, for Gaussian Beams with w₀ = 8 µm: from about 0.5 on there are separate peaks, from 1 on separate beams. "Focused" means in that distance. It ignores that a tilted beam gets narrower, so take it as a rough guide.

| | Red to green / green to blue | Collimated | Focused |
|---|---|---|---|
| Prism, N-BK7 (V = 64) | 0.4° / 0.4° | 0.04 / 0.04 | 0.14 / 0.17 |
| Prism, N-SF11 (V = 26) | 2.0° / 2.4° | 0.21 / 0.26 | 0.75 / 1.07 |
| Prism, Custom n = 1.7, V = 10 | 3.9° / 4.5° | 0.41 / 0.48 | 1.5 / 2.0 |
| Prism, Custom n = 1.7, V = 5 | 7.6° / 10.1° | 0.79 / 1.07 | 2.9 / 4.4 |
| Grating, d = 2 µm | 2.9° / 1.9° | 0.31 / 0.20 | 1.1 / 0.84 |
| Grating, d = 1 µm (39.1°, 32.1°, 27.8°) | 6.9° / 4.3° | 0.72 / 0.46 | 2.6 / 1.9 |
| Grating, d = 0.8 µm (52.0°, 41.7°, 35.7°) | 10.3° / 6.0° | 1.08 / 0.63 | 3.9 / 2.6 |

- **So a collimated beam on a prism of real glass stays white with coloured rims.** N-SF11 needs a beam at least 23 µm wide and focused, and a prism whose sides are about 100 µm long, because the beam arrives at 64°. That is a Scene at the 10 s limit or beyond.
- **The colour error of a real Lens hardly shows either.** Its focus moves by 2.1% (N-BK7) to 5.4% (N-SF11) of f between 450 and 650 nm. That is as much as its depth of focus only at a Fresnel number of 48 to 19, and the telescope's objective has about 3. With an Abbe number of 10 it is about 10%.

*The grid's own dispersion* makes the splitting between 630 and 467 nm wrong by this much, along the axes / the diagonals of the grid:

| Cells per 467 nm | N-BK7 | N-BK7, n corrected | N-SF11 | N-SF11, n corrected |
|---|---|---|---|---|
| 10 | +43% / +11% | +16% / −16% | +30% / +8% | +11% / −11% |
| 12 | +21% / +5% | +8% / −8% | +15% / +4% | +5% / −5% |
| 16 | +7% / +2% | +3% / −3% | +5% / +1% | +2% / −2% |

*What it costs:* three wavelengths at 12 cells per 467 nm take 8.5 times as long as one of 550 nm at 10 cells, with 2.0 times the cells, and each run has its own copy of the waves. Estimated: about 0.7 s for the Lens at what is 1024² today, 4.6 s at 2048². There, a Checkpoint of all three waves takes 0.33 GB, which leaves room for about 16 and seeks of about 0.3 s. A Scene of 150 × 100 µm with a light path of 225 µm, enough for prism and grating side by side: 10.6 million cells, 9,900 steps, at most 7 s.

### WP4.1: Do grating and prism convince?
- [x] **Status**: done (2026-12-23)
- **Depends on:** –
- **Why first:** the table above comes from formulas for ideal beams. The solver adds the finite prism and grating, reflections, and the grid. If the picture doesn't convince, the setup changes before anything is built for it. No change of the program is needed.
- **Deliverables:**
  1. **`studies/white_light.py`:** runs a Scene once per wavelength on the same grid, with a Source of that wavelength and every glass as a Custom n of that wavelength. It adds the three Intensities (and the crests of the three Fields) up to a colour picture and saves it. The grating is made of rectangles.
  2. **Variants of the prism:** N-SF11 with a focused beam, and Custom n = 1.7 with V = 10 and V = 5, collimated and focused. **Of the grating:** d = 0.8 and 1 µm, reflective bars and glass bars (0.51 µm of N-BK7 delay 532 nm by half a wavelength), collimated and focused.
  3. **n corrected and not**, at 10 and 12 cells per 467 nm, for one prism with its light along the grid's axis and one with it at 45°.
  4. **The setup for WP4.8**, prism and grating in one Scene with a white beam each, with sizes, angles, duration and the estimated time.
  5. Pictures in `docs/images/white_light/` and the numbers for the user, who decides: which prism, which grating, collimated or focused.
- **The corrected n**, which WP4.3 builds into the program: n′ = (c₀Δt/dx) √(Σ(s + s²/3)) / sin(ωΔt/2), with s = sin²(k dx/2) for each axis (SPEC §3.3) and k = n k₀, where k₀ is the wavenumber that the same wave has on the grid in vacuum in this direction. Then the mean over the directions from 0° to 45°. It needs no search beyond k₀, and gives exactly 1 for n = 1. For N-SF11 at 12 cells: 1.7777, 1.7924 and 1.8085 instead of 1.7789, 1.7948 and 1.8127.
- **Watch out:**
  - Keep the Design Wavelength, the cell size and the duration the same in all three runs, so that the Sponge Layer and the time step are, too.
  - The colours can come from the fit of Wyman, Sloan and Shirley (2013) to the CIE curves here. It is wrong beyond about 680 nm, where red turns orange. WP4.5 needs the real table.
  - A focused beam behind a prism has its focus elsewhere than without it. Measure where the spots are smallest.
- **Acceptance:**
  - The orders of the grating leave within 0.5° of sin θ = m λ/d, and the prism deviates each wavelength by what Snell's law gives for the true n, within 0.5°, with the corrected n.
  - The measured error of the splitting agrees with the table above, or the notes explain why not.
  - **The user has seen the pictures and says go.**
- **Notes (2026-12-23)**
  - **Decided by the user, who has seen the pictures: go,** with focused beams, a prism of Custom n = 1.7 with V = 10, and a grating with d = 0.8 µm and reflective bars. These are the defaults for what M4 builds: the example of WP4.8, and spacing and Material of a new grating in WP4.2.
  - **Built:** `studies/white_light.py` with the parts `grid`, `prisms`, `gratings` and `setup`, and four pictures in `docs/images/white_light/`. How it measures and what it showed is in its docstring. The program is unchanged, so the test suite wasn't run.
  - **Pictures:** `setup_1.jpg` shows the chosen setup, `setup_2.jpg` the alternatives, V = 5 and glass bars. An absorbing wall separates the two halves, so either can be changed alone.

    | 100 µm behind the prism / 70 µm behind the grating | Separation red to green / green to blue | Estimated time, three wavelengths |
    |---|---|---|
    | N-SF11, focused (w₀ = 11.5 µm, sides of 100 µm) | 0.60 / 0.84 | 17.6 s |
    | V = 10, collimated / focused (w₀ = 8 µm, sides of 55 µm) | 0.41 / 0.53, 0.93 / 1.33 | 9.6 / 9.0 s |
    | V = 5, collimated / focused | 0.77 / 1.22, 1.77 / 2.59 | 10.7 / 9.9 s |
    | Grating 1 µm, collimated / focused (reflective, order +1) | 0.67 / 0.38, 1.77 / 1.23 | 3.7 s |
    | Grating 0.8 µm, collimated / focused (reflective, order +1) | 1.07 / 0.58, 2.23 / 1.52 | 3.7 s |

  - **The setup for WP4.8** (the first of `both_setups`): 208 × 80 µm, 12 cells per 467 nm, Design Wavelength 550 nm, 741 fs, 11.8 million cells, 9,817 steps, 0.81 GB for three waves without Checkpoints. **Estimated 8.4 s**, not measured, and without what WP4.4 adds. Prism: sides of 55 µm, middle at (54, 51) µm, base below and level. Its beam has w₀ = 8 µm, starts 30 µm in front of it, arrives at +28.7° and has the green focus 62 µm behind it. Grating: at (156, 40) µm, 50 slits of 0.4 µm, 0.55 µm thick, its beam starts 12 µm in front of it, green order ±1 has its focus 46 µm behind it. Wall: at x = 137 µm, 6 µm thick, absorption length 1.1 µm. Expected angles, red / green / blue: prism −24.8° / −28.7° / −33.2°, grating ±52.0° / ±41.7° / ±35.7°. If 8.4 s is too close to the limit: 607 fs take 6.9 s, but then light still goes round in the prism, and the beam reflected at its front changes its colour while one watches.
  - **Directions:** all orders of the collimated gratings within 0.18° of sin θ = m λ/d. All prisms within 0.48° of Snell's law for the true n, with the corrected n and the light along an axis. Blue has the largest error every time (0.45° for V = 5), so **the limit of 0.5° (V8) holds, but with little to spare, and at 10 cells per 467 nm it doesn't** (0.90°).
  - **The splitting on the grid** (N-SF11, 630 to 467 nm, light along the axis / at 45°): +38% / +6% at 10 cells and +18% / +3% at 12, with n corrected +15% / −14% and +7% / −7%. The table above says +30% / +8% and +15% / +4%, and ±11% and ±5%. It took only the glass into account. Around the prism the light runs at ±34° to it, and the grid treats vacuum differently there, too. A calculation with both agrees with the simulation within 1%. The corrected n of the plan is confirmed: 1.7777, 1.7924 and 1.8085.
  - **The separations are smaller than in the table above** for the focused prisms (V = 10: 0.93 / 1.33 instead of 1.5 / 2.0). The table put the focus 100 µm behind the Source. In the Scene it is 140 µm away, because the Source has to stand 34 µm in front of the slanted face, so the spots are larger.
  - **For WP4.2:** why the default is 0.8 and not 1 µm: with 467 nm, 1 µm has a second order at 69°, faint with reflective bars and bright with glass ones. At 0.9 µm a focused beam still has a part of it. Reflective bars send 12% of the light into each first order, and glass bars 27 to 44%.
  - **For WP4.7 and WP4.8, a trap:** the brightest point of a *focused* beam behind a prism or in an order of a grating lies up to 1.4° aside of the calculated direction, where the light is bent more. That is coma, not an error: an ideal grating without any solver gives 0.7° for red in the chosen setup. Their criteria of 0.5° for peaks need a collimated beam, or the mean over plane waves (`mean_direction`). Even that mean is up to 0.9° off for a focused beam on glass bars, because their strength depends on the angle.
  - **For WP4.6:** the conversion for the screen (sRGB) shows 1% of the light at 10% of the brightness. So weak light, for example reflections at the wall, is much easier to see than with the colormaps of today. A white beam at Gain 1.4 is saturated, which looks right.
  - **What the picture also shows,** for the help: a prism reflects 23% (n = 1.7) to 31% (N-SF11) at its front, so there are two more beams, one upwards and one through the base. The upper one is tinted, because it interferes with light that went round in the prism.

### WP4.2: The diffraction grating
- [x] **Status**: done (2026-12-23)
- **Depends on:** WP4.1 (spacing and Material of a new one)
- **Why now:** it needs neither colour nor dispersion, and is useful with a single wavelength at once.
- **Deliverables:**
  1. **A new geometry of the Basic Shape** (SPEC §5): spacing d, slit width, number of slits N, thickness. N slits have N + 1 bars, so it ends in a bar on both sides and is N d + (d − slit width) high. Any Material. In the rasterizer with its NumPy reference, and in the Project file.
  2. **Everything a Basic Shape can do:** Builder item with picture and text, outline, selection, Optical Axis, snapping, switching off, duplicating. *Suggestion for the shape handles:* the thickness, and the height, which adds and removes whole slits.
  3. **Default** (decided in WP4.1): reflective, d = 0.8 µm at 550 nm (1.45 λ, rounded to the tidy step), slits of d/2, about 0.6 H high and one wavelength thick.
  4. **Properties panel:** total height, and the angle of every order. A note says that they hold for light along the element's own axis, and in vacuum. Warnings: a slit or bar is less than 4 cells wide (*suggestion*), or d is smaller than the wavelength, so that light that arrives straight has no orders.
  5. **Rays of the orders** as overlays while it is selected, from its middle to the border of the Scene, for the Design Wavelength. *Suggestion:* behind it for every Material, and also in front of it for reflective bars. They follow a drag.
- **Watch out:**
  - What asks for rectangles must not take a grating for one: cementing (`app/contacts.py`), flat mirrors that reflect focal points (`app/flat_mirrors.py`), *Reverse* (greyed out, since it is symmetric).
  - Reflective cells are a staircase. With a spacing that isn't a whole number of cells, bars differ by a cell. The mean spacing stays right, so the orders do, too. Look at what this adds between the orders.
  - The rays are new in a drag, so they belong in `MovingOutline.areas`. The Builder's list and its number of items are tested.
  - `properties.py` and `property_editor.py` are the largest files of the interface.
- **Acceptance:**
  - **V7** (SPEC §7): the first orders leave within 0.5° of sin θ = m λ/d, at normal incidence and with the grating rotated.
  - The grid is the same, bit for bit, as that of the same bars built from rectangles. Numba kernel and NumPy reference agree.
  - A glass grating that delays the light by half a wavelength sends clearly less light straight on than one of half the thickness. (The 40% per first order of the textbook holds for thin and coarse gratings only.)
  - Rasterization stays within its target (SPEC §8) with a grating of 100 slits.
- **Notes (2026-12-23)**
  - **Built:** `DiffractionGrating` (model, Project file, kernel and reference), `app/diffraction_orders.py` (angles and rays, without Qt), everything else through the tables that the other Basic Shapes use. Behaviour is in SPEC §5 (geometry, bars on the grid), §6 (Presets, rays, warnings, shape handles) and §7 (V7).
  - **Measured:** the first orders are at most 0.32° off, for the default grating at 10 cells per wavelength, with the light along x, with both tilted by 20°, and with only the grating tilted by 12°. Of that, 0.27° is the grid's wavelength, which is 0.5% too long at 10 cells. Reflective default: 12% of the light in each first order, 30% straight on. Glass bars (n = 1.5): 51% straight on at a quarter wavelength of delay, 9.5% at half a wavelength, with 41% in each first order. With d = 2.2 µm it is 1.9%.
  - **Light between the orders:** 1% of what passes for the default, 5% for a spacing of 14⅓ cells (numbers in SPEC §5). A spacing of a whole number of cells has none. The program doesn't suggest one, which would be a small addition if it bothers someone.
  - **Suggestions that were taken:** both shape handles, 4 cells as the limit of the warning, rays also in front of reflective bars. Rays of order 0 are drawn, too.
  - **Beyond the plan:** at most 2,000 slits, so that a slip of the keyboard can't freeze the program. At most 10 orders on each side are listed and drawn. Bars closer than 8 px are drawn as one rectangle. A click in a slit hits the grating.
  - **For the user to judge:** the rays hold for light along the grating's own axis (decided in the plan). If only the grating is tilted, they point beside the real beams: the panel and the help say so.
  - **For WP4.7:** `order_rays` takes the wavelength from the Scene. It needs to take one instead, and `OrderRay.wavelength` is there already. `RAY_COLOUR` in `gui/overlays.py` becomes the colour of the light. Measure the Frame rate of a drag with the rays of three wavelengths (`test_dragging_a_grating_with_its_rays_keeps_60_frames_per_second`).
  - **For WP4.8:** the help has a section on Diffraction gratings.
  - `raster/geometry.py` has `outlines` (several closed lines) instead of `outline_points`, and `covers` for what the user can take hold of, next to `contains` for the grid.
  - **Timing, and what it changed** (idle GPU). The first version missed two targets:
    - *Rasterization:* 0.27 s at 2048² for a tilted grating of 100 slits as thick as the Scene. Most of it was marking the cells around a million boundary points. `_boundary_band` now has a second way for so many points, with the same result bit for bit, and takes 0.16 s in all (0.39 s at 4096²). A Lens takes the other way and is as fast as before.
    - *Dragging during playback:* 34 Frames per second with 100 slits, and 5 with 10 orders on each side. Three causes, all in `gui/overlays.py`: (1) the plan's advice to put the rays into `MovingOutline.areas` in pieces. Hundreds of small boxes make Qt slow, so with rays the whole view is one area. (2) Rays that cross, stroked as one path (24 ms). They are separate lines now. (3) Bars that were clipped, converted and joined one by one. Now all cases have 62 Frames per second, 18 ms between two at the 95th percentile, also at 2048² with many bars and with many orders.
  - **Tests:** all 3,574 tests without `performance` passed (eight parallel groups, 2:15 minutes with `test_gui_*` split into three), and all 53 with `performance` (5:04 minutes). After the changes for the drag, those of the interface and the rasterizer ran again: 20 passed, with two new ones that drag a grating.

### WP4.3: Glass for several wavelengths
- [x] **Status**: done (2026-12-23)
- **Depends on:** WP4.1 (the correction has proved itself)
- **Deliverables:**
  1. **Abbe number** of *Custom n*, optional, `null` in the file and by default: n(λ) = n_D + B (1/λ² − 1/λ_D²) with B = (n_D − 1) / (V (1/λ_F² − 1/λ_C²)), λ_F = 486.1 nm, λ_C = 656.3 nm, and n_D the typed n at the Design Wavelength λ_D. Units: [–]/[m⁻²] = [m²]. Without it, n is the same for every wavelength. If n is below 1 at a wavelength in use, the value is invalid (SPEC §3.2). The panel notes V below 20, and shows the Abbe number of the glasses in the Material Library.
  2. **n at any wavelength** for all Materials, with n at the nearest end of the valid range outside it, and a way to ask whether that happened. The Design Wavelength outside the range stays an error.
  3. **The corrected n** (formula in WP4.1) in every Precompute, for the Design Wavelength here, and for each wavelength from WP4.4 on. It depends on the wavelength and the cell size.
  4. **What was measured with the uncorrected n is checked again** and corrected in the spec: V1 to V3, the distance between dot and simulated focus (SPEC §6), V3 at 6 cells per wavelength (§3.3), and numbers in the help. One paragraph more in ADR 0005.
- **Watch out:**
  - The scheme belongs to the solver package, so the rasterizer must be handed the n to use, not calculate it.
  - Everything shown or calculated for the interface keeps the true n: focal points, Expected focus, cells per wavelength.
  - The amplitudes of Sources inside glass are normalized for the n on the grid (SPEC §3.5). They must get the same n′ as the cells.
  - On very coarse grids the wave in glass has no solution any more. Decide what happens there. A warning about the resolution exists already.
- **Acceptance:**
  - n′ = 1 exactly for n = 1, and the values of WP4.1 are reproduced.
  - V2 and V3 are at least as good as before, and simulated foci lie closer to the dots on average.
  - A Scene without glass gives the same bits as before.
- **Notes (2026-12-23)**
  - **Built:** `refractive_index_at(design_wavelength, wavelength)`, `has_data_at(wavelength)` and `abbe_number` of both transparent Materials. `index_on_grid` in `solver/scheme.py` calculates n′, `rasterize(scene, refractive_indices=…)` takes one n per element, and `app/glass_on_grid.py` (`indices_on_grid`) connects the two for the Precompute and the calibration. Without the argument, `rasterize` uses the true n. Behaviour is in SPEC §3.2, the reasons in ADR 0005. No kernel was changed.
  - **Acceptance:** n′ is exactly 1 for n = 1, and 1.7777 / 1.7924 / 1.8085 as in WP4.1. The states of the double slit and the concave mirror after 1,500 steps have the same hash as before.
  - **Measured,** difference to the exact peak (V3) or to the dot, in % of f, with the true n → with n′:

    | Cells per wavelength | 8 | 9 | 10 | 12 | 24 |
    |---|---|---|---|---|---|
    | V3 | −3.39 → −2.09 | −2.23 → −1.39 | −1.55 → −0.99 | −0.87 → −0.59 | −0.23 → −0.21 |
    | Four Lenses, mean size | | | 1.39 → 0.85 | 0.67 → 0.50 | 0.27 → 0.26 |
    | Aspheric Lens, f = 36 λ | | | −2.56 → −1.64 | −1.54 → −1.30 | −0.87 → −0.85 |

  - **V2 hardly shows it:** at its 16 cells per wavelength the correction is 0.01°. Energy 19.42° → 19.43° (Snell: 19.47°), wavevector 19.52° both times, because its spectrum has steps of about 0.3°. V1 tests the scheme for a given n and is unchanged.
  - **A number that changed a lot:** the tilted, unfocused spot of the single Lens in the Cooke triplet example is 3.95 µm wide instead of 4.65. That is closer to the truth: at 20 cells per wavelength it is 3.85 µm with n′ and 3.87 µm with the true n.
  - **The spec's numbers for the Presets were older than their present size** (f was 60 λ, now it is 34 λ). They were measured again, and the correction explains only a part of the change.
  - **Decided here:** V must be at least 1. n ≥ 1 is checked at every wavelength of the Scene, also of nodes that are off, so that switching on always works. On grids with less than 2 cells per wavelength in the glass, it gets the shortest wave that the grid can carry. Below 2.48 cells in vacuum, n stays as it is.
  - **Until WP4.4 the Abbe number has no effect on the waves.** The field's tooltip and the help say so. Typing one starts a Precompute, which gives the same picture.
  - **For WP4.4:**
    - (4.4a) Give `indices_on_grid` the wavelength. `index_on_grid` takes one already, and `has_data_at` tells whether the note about missing data is due.
    - (4.4b) Take the last line out of the tooltip of the Abbe number (`app/properties.py`), and out of the help and SPEC §3.2 what says that the waves don't use it yet. `_dispersion_notes` goes, too.
    - (4.4b) The cells per wavelength and the resolution warning still use n at the Design Wavelength. With an Abbe number of 10, n is clearly larger for blue.
    - A test that compares the solver's Medium with a grid of its own must call `rasterize` with `indices_on_grid(scene)`.
  - **A race in an old test:** `test_a_drag_shows_whether_it_docks_and_leaves_no_trace` failed twice on a busy computer. It takes two pictures and expects them to be alike, but an Outdated picture turns grey 0.2 s after the Edit. With a pause of 0.25 s in between, the last commit fails in the same way. Not fixed here.
  - **Dimensional check:** B = [–] / ([–] · [m⁻²]) = [m²], B / λ² = [–]. n k₀ dx/2 = [–] · [rad/m] · [m] = [rad]. n′ = ([m/s] · [s] / [m]) · [–] / [–] = [–].
  - **Tests:** the suite without `performance` passed, except for that race, which passes alone. All 55 with `performance` passed on an idle GPU (5:15 minutes), so every target of SPEC §8 that they test still holds.

### WP4.4a: Several waves on one grid
- [x] **Status**: done (2026-12-24)
- **Depends on:** WP4.3
- **Why WP4.4 is two packages** (decided 2026-12-23): it was the largest one, with the most risk. The cut lies below the `Simulation`, not between simulation and views as first suggested: then a Project with two wavelengths would have shown only one of its waves in between. Playback, Previews and Probes only use the methods of a `Solver` (`render`, `sample_line`, `step`, `step_number`, `medium`). Several solvers that offer the same methods as one leave that code as it is. *WP4.4* anywhere else means both packages.
- **Nothing changes for the user yet:** the program still computes one run. This package is tested without the `Simulation`.
- **Deliverables:**
  1. **The runs of a Scene:** for every distinct wavelength of the Sources that are on, these Sources and every n′ at this wavelength. Without any Source that is on, it is one run at the Design Wavelength, so that there is always a grid to show.
  2. **The rasterizer with several lists of n.** Overlaps, mirrors and damping are the same for all of them.
  3. **Several solvers that act as one,** in the solver package, on the same grid with the same time step: load, step, synchronize, reset, save and set the state of all of them, close. The `CudaSolver` itself stays as it is, apart from what 4 needs.
  4. **The sum of the waves** along a line and in an image, for Field and Intensity.
  5. **ADR 0008:** one run per wavelength on a common grid, and not a solver whose glass has a memory, or a grid for each.
  6. **V8** (SPEC §7): each wavelength leaves a prism in the right direction.
- **Watch out:**
  - The waves must be added before they are coloured, on the GPU, with one image copied to the host. The auto scale needs the largest value of the *sum*. That changes `wave_kernels.cu`, which must be compiled again, and its NumPy version in `rendering.py`. WP4.6 colours each wave before adding, so leave room for that.
  - A saved state fits only the Medium object that it was saved with, and `GpuArray` frees nothing by itself: when the number of runs changes, the old ones must be closed.
  - Rasterizing once per wavelength would cost up to three times 0.08 s. Only n differs, not which element a sample belongs to, so one pass can do all. Overlaps are reported once. Profile before optimizing.
  - `Medium.from_rasterized` still has the longer average for beats, which the program needs until WP4.4b. A run gets only its own Sources, so it doesn't take effect there.
  - V8 needs 12 cells per 467 nm, a collimated beam and light along an axis of the grid: 0.45° was measured with a limit of 0.5°, and 0.90° at 10 cells (WP4.1, `studies/white_light.py`).
- **Acceptance:**
  - With one wavelength, states, lines and images are the same bits as those of the solver alone, and no slower.
  - **Without glass**, the sum of the Fields of two wavelengths equals what one common run gives, within 5·10⁻⁵ of the largest value. With glass, each run equals, bit for bit, one that has only its Sources and its n.
  - The image of a sum equals the NumPy version, also with the auto scale and with raw values. Saving, stepping on and setting the state gives the same bits.
  - Going from three wavelengths to one gives the GPU memory back.
  - Measured and noted, on an idle GPU: rasterization with three lists of n, and the images of both views with three waves, at 2048². **If three waves can't be drawn and stepped within a Frame of 1/60 s, stop and tell the user** before WP4.4b builds on it.
- **Notes (2026-12-24)**
  - **Built:** `wavelength_runs(scene)` in `app/wavelength_runs.py` (which Sources and which n′ per wavelength, the longest first), `rasterize_several` (one pass for several lists of n), and `SolverGroup` in `solver/solver_group.py`. `render` and `sample_line` of a `Solver` got an argument `others`, the solvers whose waves are added on the GPU. ADR 0008 has the reasons, SPEC §4 the behaviour.
  - **The interface has two levels now:** `Waves` is what playback, Previews and Probes use (step, states, `render`, `sample_line`, `medium`), and `Solver(Waves)` adds loading, `get_state` and `others`. `SolverGroup` is a `Waves`.
  - **Decided here:** wavelengths that agree within 10⁻⁹ (relative) share a run. Otherwise a rounding error would silently keep two Sources from interfering: in Python, `467 * 1e-9` and `467e-9` differ in the last bit, and so do 160 of the 401 whole nanometres from 380 to 780.
  - **Acceptance:**
    - One wavelength: states, lines and images have the same bits as the solver alone. The compiled code of `tile_step` is unchanged. Drawing both views and five Probes takes 6.6 ms, before and after (three runs each, in turn, all between 6.4 and 6.7 ms).
    - Without glass, the sum of three Fields is within 1.9·10⁻⁶ of the largest value of one common run. With glass, each run has the same bits as one with only its Sources and its n.
    - The image of a sum is that of `render_reference`, with the fixed and the auto scale, interpolated and raw. States come back bit for bit. From three waves to one, all their memory is given back, apart from a list of 16 byte.
    - V8: red, green and blue are off by 0.07°, 0.15° and 0.32°. **That isn't the worst case:** the green light runs along an axis of the grid in the glass, and WP4.1 measured up to 0.48° elsewhere.
  - **Measured on an idle GPU at 2048² visible cells (2208² with the Sponge Layer):**

    | Per Frame, 3 steps, two views of 1280 × 1300 px, five Probes | 1 wave | 3 waves |
    |---|---|---|
    | Stepping | 0.6 ms | 1.7 ms |
    | Drawing | 6.7 ms | 8.3 ms |
    | Together (95% of the Frames under) | 7.3 (8.1) ms | 10.0 (11.5) ms |

    | Rasterizing, worst cases, two rounds | 1 list of n | 3 lists |
    |---|---|---|
    | 2048²: block | 37 / 37 ms | 45 / 54 ms |
    | 2048²: Lens | 49 / 53 ms | 55 / 53 ms |
    | 2048²: grating | 157 / 143 ms | 164 / 185 ms |
    | 4096²: block | 147 / 150 ms | 206 / 197 ms |
    | 4096²: Lens | 178 / 159 ms | 224 / 225 ms |
    | 4096²: grating | 379 / 406 ms | 443 / 456 ms |

    A second round of the Frames, within the whole test run, gave 10.3 (11.8) ms for three waves and 7.4 (8.7) ms for one.

  - **For WP4.4b:**
    - Three waves leave 6.7 ms of a Frame of 16.7 ms, where one leaves 9.4. The interface isn't in these numbers, so **60 Frames per second in the whole editor is likely, but not shown.** Most of the drawing time is copying images to the host, not adding waves.
    - Make each run's Medium with `Medium.from_rasterized(rasterized, design_wavelength)` **without** Sources. Then the average is exactly 2 Periods, also before the rule for beats is gone.
    - `SolverGroup.load` makes a `GroupState` of an earlier load useless, like a new Medium does for a `GpuState`. `set_state` refuses it before it touches any solver.
    - `SolverGroup.step(count)` steps one solver after the other. Give it chunks for all runs together, or cancelling takes longer.
    - The ripple of the Intensity with two waves is ±3.7%, against ±29.5% in a common run averaged over 2 Periods as well. The *Suggestion* of an average over the run's own Periods would lower it further.
  - **For WP4.6:** the kernel `render_values` takes the mean of each wave in a pixel (`mean_in_pixel`) before it adds. A colour per wave fits in there. The auto scale takes the largest value of the sum.
  - **For WP4.7:** `SolverGroup.solvers` gives the single solvers, to sample one wavelength alone.
  - **Repaired on the way:** `benchmarks/bench_raster.py` had stopped working with WP4.3, because its split into parts called the rasterizer with too few arguments.
  - **A limit that I had set myself was wrong:** the test for three waves first asked for half a Frame (8.3 ms), as a reserve for the interface. One wave already takes 7.3 ms. It now asks what the plan asks, 1/60 s, but of 95% of the Frames.
  - **Dimensional check:** the sums add [u] to [u] and [u²] to [u²]. V8's angles come from k_y dx/2 = [rad/m] · [m] = [rad] and n sin θ = [–]. The beat of 630 and 467 nm in ADR 0008: 1 / (c₀ (1/λ₁ − 1/λ₂)) = 1 / ([m/s] · [1/m]) = [s], 6 fs.
  - **Tests:** all 3,681 tests without `performance` passed in eight parallel groups (2:23 minutes), then all 62 with `performance` on an idle GPU (5:33 minutes), so every target of SPEC §8 that they test still holds.

### WP4.4b: One run per wavelength
- [x] **Status**: done 2026-12-24
- **Depends on:** WP4.4a
- **Deliverables:**
  1. **The Precompute** computes the runs of WP4.4a together, a chunk of each in turn, so that a Preview shows all of them at the same moment. A Checkpoint holds the state of all of them at one step. Cancel, seek and playback work as before.
  2. **Estimates and limits** (SPEC §4.1, §4.2) count the runs, for time, memory, Checkpoints and the longest seek.
  3. **The views show the sum** of all Fields and of all Intensities, with the colormaps, scales and Gain of today. The Scope, too.
  4. **The Intensity average** is 2 Periods in every run, and the rule for beats goes. *Suggestion:* Periods of the run's own wavelength, so that every colour ripples equally little.
  5. **Notes in the panel:** those about one n for all wavelengths and about the averaging go. A new one names a glass that has no data at a wavelength in use.
  6. **Cells per wavelength and the resolution warning** take every wavelength in use with its own n.
  7. **Texts:** `GLOSSARY.md` (*Precompute*, *Checkpoint*, *Design Wavelength* and *Intensity view* still speak of one run with one n), the help, the tooltip of the Abbe number, and the *(planned, WP4.4)* marks in the spec.
- **Watch out:**
  - *Grid cells* shade glass by its 1/n², which now differs between runs. Take one of them, always the same.
  - What is free on the GPU is read once per Precompute, for all runs together.
  - The step in chunks of about 25 ms is for all runs together, or cancelling takes longer.
  - Each run has its own active region, and the estimate follows it: a Source that starts late makes only its own run cheap at first.
- **Acceptance:**
  - A Project with one wavelength gives the same bits as before, and no Precompute, seek or Frame gets slower.
  - With several, each run is the same as in WP4.4a, also after seeking.
  - GPU memory as estimated within 1 MiB per run, and the Precompute time within 10%. Cancelling stops within 0.2 s.
  - 60 Frames per second with three wavelengths in a Scene of 2048² cells. The time from an edit to the first Preview is measured and noted.
- **Notes:**
  - **Built:** the `Simulation` holds a `SolverGroup` with one solver per wavelength, always, also for a single one. Its property `solver` is now `waves`, and the single solvers are `waves.solvers`, the longest wavelength first. `app/wavelength_runs.py` has what a Precompute, a calibration and a test need to set the runs up: `sources_by_wavelength`, `rasterize_runs` and `load_runs`. The estimates and `CheckpointPlan` have a `run_count`.
  - **Not as suggested: the Intensity is averaged over 2 Periods of the Design Wavelength in every run,** not of the run's own wavelength. Its own Periods would make every colour ripple equally (±4.0% instead of 4.6 / 3.9 / 3.4% for 630 / 532 / 467 nm). But blue would then answer faster than red: a white Pulse would get a blue head (peaks 0.93 : 1 : 1.05) and a red tail (1.75 : 1 : 0.60 after 10 Periods), which looks like dispersion and isn't. SPEC §3.6 has the table.
  - **The calibration measures what a further run adds to the Scene set-up** (version 9, so every machine is measured once more at the next start, 1.5 s). It is about half of the first run, because one pass of the rasterizer does all of them.
  - **Acceptance, one wavelength:**
    - The same bits: the tests against the solver alone and the reference are unchanged and pass.
    - Precompute and longest seek before / after (`bench_precompute.py`, medians of 7):

      | | Precompute 1024² | Precompute 2048² | Longest seek 2048² |
      |---|---|---|---|
      | calibration Scene | 0.111 / 0.110 s | 0.353 / 0.356 s | 0.039 / 0.040 s |
      | plano-convex Lens | 0.077 / 0.078 s | 0.513 / 0.514 s | 0.045 / 0.046 s |
      | double slit | 0.087 / 0.087 s | 0.556 / 0.560 s | 0.045 / 0.046 s |

      The differences are within the spread of the runs. At 1024² the longest seek went from 0.013 to 0.015 s. This is not the code: the interval between Checkpoints follows from the measured time to save one, which scatters from calibration to calibration. In eight calibrations each, in turn, the interval was 468 to 540 steps with the old code and 498 to 540 with the new.
  - **Acceptance, several wavelengths** (630, 532 and 467 nm on an idle GPU):
    - Each run has the same bits as a solver that gets only its Sources and its n, also after seeking and with Previews.
    - Precompute time: estimated between 1.5% too short and 4.8% too long, for three examples with two and three wavelengths, in two rounds. The Lens at 2048² takes 0.51 / 1.01 / 1.50 s with 1 / 2 / 3.
    - GPU memory: equal to the estimate within 1 MiB in all, at 1024² and 2048². **The first estimate was 4 MiB too high,** because it counted a block of 2 MiB for the small arrays of each solver. They share one. `solver_gpu_memory` now takes the number of runs.
    - Longest seek at 2048²: 0.13 s with three, 0.04 s with one. Cancelling took at most 28 ms.
    - The whole editor at 2048², both views, while the Lens is dragged: 62.6 Frames/s, 95% of the intervals under 17.7 ms, the longest 20 ms. That is offscreen, at 1800 × 1000.
    - From an edit to the first new waves: 0.23 s. To the moment on screen: 0.23 / 1.58 s, if it lies at 5% / 90% of the run.
  - **An estimate would have become slower with every wavelength** (telescope: 2.6 → 7.0 ms), and a drag asks for one. Sources in the same places have the same active region, so it is now calculated once for them, and three wavelengths take as long as one.
  - **The user's Projects** all have a single wavelength, so none of them gets slower. In `newtwon_telescope.json` the light has 150 nm and the Design Wavelength is 550 nm, but its glass is a Custom n without an Abbe number, so nothing changes there either.
  - **For WP4.5:**
    - `sources_by_wavelength` is the place where a Source with a Spectrum goes into several runs. The estimates, the memory, the Precompute and the calibration follow from it.
    - `_emitted_wavelengths` and `_missing_data_notes` in `app/derived_values.py` ask each Source for *the* wavelength.
    - The Precompute time grows with every entry of the Spectrum that is on, and 12 instead of 10 cells per wavelength add a factor of 1.2³ = 1.7 (cells × steps). So three wavelengths can take 5 times as long as one, and large Scenes pass the 10 s after which a Precompute waits for the button. Say so where a Spectrum is chosen.
  - **For WP4.6:** the views still add all waves into one colormap, so a white beam behind a prism shows as one broad beam that is brighter in the middle. The colours are there only in `waves.solvers`.
  - **For WP4.7:** the *Grid cells* shade glass by the n of the longest wavelength, which is always the first solver.
  - **Dimensional check:** memory: [–] runs · [byte/cell] · [cell] = [byte]. Set-up of a further run: [s] + [cell] / ([cell/s]) = [s]. Time of a launch, added up over the runs: [s]. Interval between Checkpoints: ([–] · [s]) / ([–] · [s]) = [–], the runs cancel out. τ_I = 2 λ_D / c₀ = [m] / ([m/s]) = [s], and its weight 2Δt / τ_I = [–].
  - **Tests:** all 3,691 tests without `performance` in eight parallel groups (2:05 minutes), then all 78 with `performance` on an idle GPU (7:14 minutes), so every target of SPEC §8 that they test still holds. Two cases of `test_a_drag_shows_whether_it_docks_and_leaves_no_trace` failed in the parallel run and passed alone, three times out of three. It is the race described in WP4.3, still not fixed.

### WP4.5: The Spectrum
- [x] **Status**: done 2026-12-24
- **Depends on:** WP4.4b
- **Deliverables:**
  1. **Project file** (SPEC §5): the Scene has a `spectrum`, a list of wavelengths, each on or off and with a colour or `null` (automatic). A Source's `wavelength` can also be `"spectrum"`. Without the key, the Spectrum is the default one, so `format_version` stays 1.
  2. **In the Scene's properties:** the list, with wavelength, colour and eye for each entry, *Add wavelength* and delete. At least one entry stays.
  3. **On the Source:** the choice between *Design Wavelength*, *Own* and *Spectrum*.
  4. **Colours:** the automatic one from the CIE 1931 curves, with negative parts cut off and the largest channel at 1, and constant beyond both ends of the visible range (from about 400 and 650 nm on). A click on it opens a colour dialog, and *Automatic* goes back.
  5. **A colour for a wavelength that only one Source has.** *Suggestion:* the Source has the same colour field for its *Own* wavelength. If several say something about the same wavelength, the Spectrum counts first, then the first Source in the tree. Otherwise two ultraviolet beams would both be violet, and nothing could be done about it.
  6. **Resolution:** choosing *Spectrum* sets 12 cells per shortest wavelength if there are fewer, in the same Edit. When the last Source leaves the Spectrum, exactly 12 becomes 10 again. The status bar says so.
- **Rules:**
  - The Spectrum counts for the shortest wavelength when a Source has it, also with entries or Sources that are off, so that the grid stays when they are switched (as in WP3.8).
  - An entry that is off isn't emitted and gets no run.
  - Ramp time and envelope width are the same in seconds for all wavelengths of a Source, so the colours of a Pulse arrive together in vacuum. *Suggestion:* the panel counts them in Periods of the Design Wavelength.
  - Colours aren't part of what a Precompute depends on: a new colour needs none.
- **Watch out:**
  - The colour table needs a primary source and its licence, as the colormaps do.
  - Every place that asks a Source for *the* wavelength: `emitted_wavelength`, *Expected peak*, the *Type in* switch, duplicating, the rescaling of time signals.
  - Edits go through `app/edits.py`, which keeps the cells per wavelength.
- **Acceptance:**
  - 630, 532 and 467 nm are exactly red, green and blue, and add up to white.
  - A Source with a Spectrum gives the same bits as three Sources with these wavelengths of their own.
  - Undo takes back wavelength and resolution together. All older files open unchanged, the user's `projects/` among them (read only).
- **Notes:**
  - **Built:** `Scene.spectrum` is a tuple of `SpectrumEntry`, and a Source's `wavelength` can be `SPECTRUM`. **What computes waves never meets such a Source:** `Scene.single_wavelength_sources` has a copy of it for each entry that is on, and the runs, estimates, notes and `simulation_inputs` use that. So the solver, the kernels and the Precompute are unchanged. `emitted_wavelength` raises an error for a Source with the Spectrum, so that a forgotten place is noticed. The colours are in `app/light_colours.py`, the resolution rule in `conversions.with_resolution_of`.
  - **The choice on the Source is called *Light*** (*Design Wavelength*, *Own wavelength*, *Spectrum*) and replaces the *Design* button. Its tooltip says that three wavelengths may take 5 times as long, and a note on the Source how many it emits.
  - **Both suggestions were taken:** a Source with its own wavelength has a colour field, and with the Spectrum the times count in Periods of the Design Wavelength. A new Design Wavelength leaves the times [s] of such a Source alone, because its light doesn't change.
  - **Decided here, beyond the text above:**
    - Only the *first* Source that gets the Spectrum raises the cells to 12, as only the last one lowers them. A number typed in between counts, also when a second Source gets the Spectrum. Below 12, the Scene shows a note.
    - The last entry that is *on* can neither be deleted nor switched off, not just the last entry. Otherwise a Source that is on could emit nothing.
    - No wavelength can be in the Spectrum twice: the two would interfere and give twice the amplitude.
    - A colour is stored as `"#rrggbb"` in sRGB. A Source loses its colour when it no longer has its own wavelength, and keeps it when the number changes. A Source whose colour doesn't count shows a note.
  - **Limit of the 12 → 10 rule:** a user who had 12 cells before choosing the Spectrum gets 10 after leaving it. Undo gives 12 back.
  - **The colour table** is the original file of the CIE (DOI 10.25039/CIE.DS.xvudnb9b), unchanged, under **CC BY-SA 4.0**. This licence differs from those of the colormaps: whoever changes the table and passes it on has to use the same licence. The source, the licence and the SHA-256 are in `app/CIE_xyz_1931_2deg_licence.txt`, and a test checks the hash.
  - **For WP4.6:** `light_colour(scene, wavelength)` gives the colour of a run (`WavelengthRun.wavelength`), and `linear_light` its red, green and blue as amounts of light. A colour isn't in `simulation_inputs`, so a new one must redraw the views without a Precompute. **The automatic colours change little from about 520 to 550 nm and above 610 nm:** all of these are pure green or pure red. Wavelengths that lie closer can't be told apart until the user picks a colour.
  - **For WP4.7:** the wavelengths in use are those of `wavelength_runs`. `Scene.source_wavelengths` has the entries that are off, too.
  - **Dimensional check:** times: [–] Periods · λ / c₀ = [m] / ([m/s]) = [s], with λ of `period_wavelength`. Cell size: λ_shortest / cells = [m] / [–] = [m]. Colour: λ / (1 nm) = [m] / [m] = [–], the number in the table's column in nm. The colour-matching functions, XYZ and red, green, blue are [–], and dividing by the largest cancels their scale. Middle of a gap: ([m] + [m]) / [–] = [m].
  - **Tests:** all 3,757 tests without `performance` pass in eight parallel groups (2:35 minutes). With `performance` on an idle GPU (7:16 minutes), 77 of 78 pass.
    - **One fails now and then:** `test_dragging_a_grating_with_its_rays_keeps_60_frames_per_second` with 100 slits. 95% of the intervals between Frames should be under 25 ms, and it had 26.0 ms, then 27.5 and 25.9 ms in two of three repetitions.
    - **It isn't from this package.** The code of WP4.4b and this one, eight runs each in turn: median 22.3 and 22.5 ms, and both are over the limit in 2 of 8 runs (old 33.5 and 62.1 ms, new 54.7 and 61.1 ms). The mean stays at 58 to 62 Frames/s. The cause of the uneven Frames is not known, and the limit was not changed. **For WP4.7,** which draws more rays while a grating is dragged: look into it first.

### WP4.6: Colours of light
- [x] **Status**: done 2026-12-24
- **Depends on:** WP4.5
- **Deliverables:**
  1. ***Colours of light* in both dropdowns.** Red, green and blue on the screen are the sum over the wavelengths of colour × value, with the value I in the Intensity view and max(u, 0) in the Field view. It is added up as light and only then converted for the screen (sRGB). If the colours of all wavelengths in use add up to more than 1 in a channel, everything is divided by that sum.
  2. **Preselected** as soon as more than one wavelength is in use. Each view remembers a choice for one wavelength and one for several, in the Project. It can also be chosen for a single wavelength.
  3. **Gain, fixed and auto scale, linking, raw values, Previews and greying out** work as with a colormap. The auto scale takes the largest channel. The colour bar runs from black to white with its range.
- **Watch out:**
  - The header is full (589 of 600 px). The name must fit in the dropdown.
  - The colormap is a lookup table for *one* value per pixel (SPEC §4). This needs a kernel of its own, so compile the PTX again and commit it.
  - Outlines and marks lie over a coloured picture now. Pink, cyan and green ones may be hard to see. Look at it.
- **Acceptance:**
  - Three equal waves give grey to white with equal channels, and a single one only its own colour. Images equal a NumPy reference within one step of 256.
  - 60 Frames per second with three wavelengths in a Scene of 2048² cells, both views in colour.
  - The user has looked at the views and likes them.
- **Notes:**
  - **Built:** `Waves.render` takes `LightColours`, one colour per wave, in the place of a colormap table. The algorithm is in `solver/rendering.py`, with its NumPy reference, and has three new kernels (values, raw values, colours). `colours_of_waves` in `app/light_colours.py` gives the colours in the order of the runs, and `ViewRequest.light_colours` carries them. Behaviour is in SPEC §6, the two new keys of the Project file in §5.
  - **Which waves there are comes from the Scene that was computed, their colours from the present one.** So a new colour shows with the next Frame, without a Precompute.
  - **Decided here:**
    - "In use" is what is emitted: with all but one entry of the Spectrum off, the colormap for one wavelength applies.
    - Crests are cut out *after* a pixel's samples are averaged, so a pixel has the same value as with the other colormaps. Zoomed far out, unresolved crests become black, not an even grey.
    - Older files with several wavelengths open in *Colours of light*. The Properties panel has both choices of each view.
  - **Acceptance:** three equal waves are grey to white with equal channels, a single one has only its own colour, and the images are within one step of 256 of the reference. The compiled code of `tile_step` and `sample_line` is unchanged. The user tried the application: it "works fine". The header still needs 589 px.
  - **Measured on an idle GPU at 2048² with three wavelengths:** in the whole editor, offscreen, both views in colour, while the Lens is dragged: 62.7 Frames/s, 95% of the intervals under 19.9 ms, the longest 27 ms (17.7 and 20 ms in WP4.4b, without colours, one run each). Without the interface, stepping and drawing take 10.2 ms with the colormaps and 10.2 ms in colour (95% under 12.0 and 12.9 ms), and 7.2 ms with one wave.
  - **For WP4.7:**
    - Outlines, pink marks and rays stay readable on the coloured picture, also on white, thanks to their dark halos. The thin cyan rays of a grating are the faintest. Rays in the colours of the light will lie on beams of the same colour: look at that.
    - The uneven Frames of WP4.5 while a grating is dragged didn't show this time: 95% under 17.0 ms with 100 slits. One run, so the cause is still open.
  - **For WP4.8:** pictures from an offscreen window have boxes instead of letters and a light theme. For README pictures use `gui_scenarios.py --readme` on the real screen.
  - **Traps:** `FieldColormap.COLOURS_OF_LIGHT` and its twin for the Intensity are equal as texts, so in a dictionary they are one key. The offscreen fonts make the longer dropdown 24 px wider. Two GUI tests depended on that by chance (ticks of the axes in a cell, a tie between two axes) and are corrected.
  - **Dimensional check:** light of a channel: Σ [–] · [u] = [u], or [u²]. Scaled: [u] · [1/u] = [–], and only then sRGB. High end: A_max / Gain = [u], squared [u²]. Auto scale: [u] / [–] = [u].
  - **Tests:** the 3,860 tests without `performance` ran in eight parallel groups (2:10 minutes), and five failed: a limit in a new test and the tie, both corrected, and two that depend on time, which failed only under full load (the race of WP4.3, and `test_the_cells_go_with_the_waves_they_belong_to`). All pass when repeated. Of the 78 with `performance` (7:20 minutes), 77 passed. `test_edits_in_quick_succession…` saw 25 MB *less* GPU memory in use afterwards, which counts all programs. Alone it passed three times out of three, with at most 0.7 MB.

### WP4.7: Marks and Scope per wavelength
- [x] **Status**: done 2026-12-24
- **Depends on:** WP4.2, WP4.6
- **Deliverables:**
  1. **Grating:** its rays and its list of angles for every wavelength in use, in the colours of the light.
  2. **Lens, cemented group, axis:** while it is selected, a small crosshair per wavelength at its Focal point, in the colour of the light, and in the panel the *Chromatic shift*, the distance between the outermost two. No dots, and nothing snaps to them.
  3. **Scope:** a button *By wavelength* draws one curve per wavelength for the selected Probe, in the colours of the light, with peak, position and width of each. Without it, or without a selected Probe, everything is as before. It is greyed out with a single wavelength.
- **Watch out:**
  - Marks with a meaning have colours already (pink, sky blue, lemon, salmon, olive). The coloured crosshairs must differ by more than their colour, for example by their size.
  - They use the true n, not the corrected one.
  - If M4 becomes too large, the crosshairs of the Lens are the first thing to drop (agreed with the user).
- **Acceptance:**
  - Behind a grating, the peaks in the Scope lie where sin θ = m λ/d puts them, within 0.5°, for all three wavelengths.
  - The chromatic shift equals the one calculated by hand from n(λ), within 10⁻¹² m.
  - No drag gets slower than 60 Frames per second.
- **Notes:**
  - **Built:** `app/chromatic_shift.py` has the Focal points of each wavelength (`light_foci`) and their crosshairs. `order_rays` gives rays for every wavelength in use, and `Waves.sample_line_of_each` samples each wave alone for the Scope. Behaviour is in SPEC §6, and the help has a paragraph on each of the three.
  - **Acceptance:**
    - Peaks in the Scope 40 µm behind the grating from the Builder (24 slits, d = 0.8 µm), against sin θ = λ/d: 51.78° (51.95°) for 630 nm, 41.77° (41.68°) for 532 nm, 35.70° (35.71°) for 467 nm. At most 0.17° off.
    - The Chromatic shift is within 10⁻¹² m of the lensmaker's equation, written out in the test, for N-BK7, N-SF11 and a Custom n with V = 10, for light from both sides.
    - Drags at 2048² with white light, both views in colour, offscreen on an idle GPU: 62.6 to 62.8 Frames/s with a grating of 100 slits (95% of the intervals under 16.9 to 17.2 ms), and 62.5 to 62.7 with a Lens and its crosshairs (under 18.1 ms).
  - **The acceptance needs a wide, collimated beam.** With a waist of 5 µm it holds at 30 and 40 µm behind the grating. At 20 µm the orders still overlap (up to 1.3° off). With a waist of 2.5 to 3 µm the peak of red lies 0.6 to 1.2° too low, as a narrow beam holds many directions.
  - **Uneven Frames while a grating is dragged (open since WP4.5): cause found.** The interface thread was full. The picture of a grating (its bars, one by one, and its rays) takes about 5 ms, and both views drew it anew for every Frame. With three wavelengths that left 55 Frames/s, in bursts 54 ms apart. Now it is drawn once and copied into both views (`MovingOutline.paint`). The views can show the Scene half a pixel apart, so in one of them the moving lines may be off by up to half a pixel, only during the drag. Joining the bars into longer paths, and a shorter switch interval of Python's threads, didn't help.
  - **Limit:** if the splitter makes the views differ in height by more than a few pixels, each has its own picture again, and a grating with many slits in white light may fall below 60 Frames/s. Not measured.
  - **Decided here, beyond the text above:**
    - The rays and angles of a grating are for the wavelengths *in use*, no longer always for the Design Wavelength. They differ if the only Source has a wavelength of its own.
    - Order 0 is one ray in the mixed colour, not three on top of each other.
    - A single wavelength in use that isn't the Design Wavelength has crosshairs, too. Without dispersion there are none, as all would lie in one place.
    - The Chromatic shift is that between the longest and the shortest wavelength (GLOSSARY), without a sign. If it differs for light from the front and the rear, the panel has a row for each.
    - Blue lines are made lighter on the dark ground (#0000ff becomes about #4c4cff). The button of the Scope isn't remembered.
  - **Seen in pictures from an offscreen window:** the rays can be told apart on beams of the same colour, thanks to their dark halos, and red, green and blue crosshairs from the pink one by their size. In the Scope, blue is readable. The user tried the application: "its good".
  - **For WP4.8:**
    - Behind the prism of the example, the peaks in the Scope belong to focused beams, so the trap of WP4.1 (up to 1.4° by coma) holds for *By wavelength*, too.
    - Scripts that open an `EditorWindow` must not wait with `QTest.qWait`: the worker then hardly gets on (1,400 of 6,560 steps in 12 s instead of all in 1.2 s). A `QEventLoop` works.
  - **Dimensional check:** Chromatic shift: |[m] − [m]| = [m]. Focal length: 1 / ([–] · (1/[m] + [–] · [m] / ([–] · [m] · [m]))) = [m]. Order: asin([–] · [m] / [m]) = [rad]. Crosshair: [m] in the Scene, its size [px]. Samples of one wave: [u] and [u²], and their sum is that of all waves.
  - **Tests:** 3,903 of the 3,904 tests without `performance` pass in eight parallel groups (2:15 minutes), and all 80 with `performance` on an idle GPU (7:32 minutes).
    - **The one that failed is corrected:** `newtonian_telescope.json` had been saved from the application by accident, with the scale mode *auto*, in the commit of WP4.6. It is what `make_examples.py` writes again.
    - **Agreed with the user for the next packages:** only the `performance` tests that a change can affect. All of them only if the solver or its kernels change, and at the end of the milestone (WP4.8).

### WP4.8: Examples and acceptance
- [ ] **Status**: built 2026-12-24, the trial by the user is open
- **Depends on:** all others
- **Deliverables:**
  1. **The example of the goal:** a white beam on the grating and one on the prism, with the setup that the user chose in WP4.1 (its notes have all sizes and angles), Probes behind both, and made by `examples/make_examples.py`. If the glass is a Custom one, title and help say that its dispersion is exaggerated.
  2. **Help and README:** how to use the Spectrum, what the colours mean and what they don't, that three wavelengths make no rainbow, a new picture. The sentence that a prism doesn't split colours goes.
  3. **All *(planned, WP4.n)* marks are gone** from the spec, and its performance targets have measured numbers.
  4. The complete test suite, and `performance` when the user says that the GPU is idle.
- **Acceptance:**
  - In the example, the order of the colours is opposite behind prism and grating, and all six directions are within 0.5° of the calculated ones.
  - It is Precomputed by itself: the estimate stays below 10 s.
  - **The user has built the setup by hand** and is happy with it.
- **Notes:**
  - **Built:** the example `white_light.json`, *White light: grating and prism (exaggerated)*, by `white_light()` in `examples/make_examples.py`. The help has a section *White light and colours* and one on the example, the README a paragraph and a picture. No *(planned)* mark is left, and SPEC §8 has the measured numbers.
  - **Acceptance:**
    - Directions from the mean over plane waves (measured / calculated). Prism: red −24.87° / −24.74°, green −28.84° / −28.64°, blue −33.50° / −33.16°. Grating, order +1: 51.74° / 51.95°, 41.56° / 41.68°, 35.58° / 35.71°, and order −1 the same within 0.04°. At most 0.34° off, in opposite order.
    - It is Precomputed by itself: estimated 7.1 s, measured 6.9 s on an idle GPU. It plays at 62.4 Frames/s.
    - The trial by the user: open.
  - **Deviation from the setup of WP4.1:** 204 × 77 µm and 370 Periods (679 fs) instead of 208 × 80 µm and 741 fs. The finished program estimated the original at 10.6 s instead of 8.4 s, above the limit (with the wrong calibration described below; with the right one it would be about 8 s). All parts, angles and distances between them are the same. Light that goes round in the prism once more changes the colours of the upper beam until about 680 fs, so it can't be much shorter.
  - **The peaks in the Scope aren't the directions.** Behind the prism they lie at 4.0, −0.7 and −6.0 µm for red, green and blue, behind the grating at 7.3, 0.2 and −4.1 µm. The beams are focused, so the trap of WP4.1 holds: a test checks only the order of the peaks.
  - **Corrected on the way:**
    - **A dark rectangle around the Scene** after a resize and a zoom, for example when another Project was opened. pyqtgraph lets Qt keep the background once it is painted, and ours leaves out what the waves cover (since WP2.6). `ScenePlot` no longer keeps it. Playback and drags are as fast as before.
    - **"5 times as long"** in the help and the tooltip of *Light* was wrong. In a default Scene, white light takes about 8 times as long as 550 nm (estimated 7.7, calculated 8.5), because the grid gets finer, too.
  - **Open, small:** a machine calibration measured on a busy GPU stays wrong for good. The one of this computer was from the night of WP4.4b and expected 0.78 s for the Lens at 2048² instead of 0.51 s. It was renewed with the user's consent (0.52 s now), by `SimulationWorker.calibrate()` in a script. The interface has no button for it, and the program doesn't notice.
  - **Seeks:** the longest takes 0.45 s. The limit for the warning is 0.5 s, so it appears if other programs use much GPU memory: by the estimate not with 6.4 GB free (0.49 s), but with 5 GB (0.62 s).
  - **Dimensional check:** half height of the prism: [m] · [–] = [m]. Arrival: asin([–]) = [rad]. First order: asin([m] / [m]) = [rad]. Duration: [–] · [s] = [s]. Damping of the wall, from an absorption length [m] and the Design Wavelength [m]: [1/s]. Wavelength of a Source in the tests: [–] · [m/s] · [s] / [–] = [m]. All values in SI units.
  - **Tests:** all 4,000 pass. Those without `performance` ran in eight parallel groups (3:41 minutes), and the 650 of the interface once more after the fix of the background, with a new test for it. All 81 with `performance` ran on an idle GPU after that (8:15 minutes).
