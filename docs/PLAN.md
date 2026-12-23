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

## M4: Colour and accuracy upgrades (outline)

**Not planned yet.** The next step is a session in which the user is questioned about it (`/grill-me`), and which ends with the decisions here and work packages in the form of those in `docs/plan/M3.md`. The first message for that session:

> /grill-me about milestone M4 of Wave Dojo. Read `docs/PLAN.md` (the section M4 and "Carried forward"), `docs/SPEC.md` §1, §3.2, §3.3, §3.6 and §9, and `GLOSSARY.md` first. Start with the goal and the order, then go through the open questions one at a time, with your recommendation for each. Write the decisions into the plan, and work packages only when I agree.

**Wished for so far**
- **Dispersion and colour:** one run per wavelength with n(λ) from the Material Library, put together into a colour image. Sources have wavelengths of their own since WP2.5b, but every glass has the n of the Design Wavelength for all of them.
- **A diffraction grating** as an Optical Element (the user, 2026-12-23): spacing d, slit width and number of slits, on an Optical Axis like the others. The orders leave at sin θ = m λ/d.
- **An example with prism and grating side by side:** the prism bends blue the most, because of n(λ), the grating red, because of λ itself. So the order of the colours is reversed.
- **The open questions of SPEC §9:** grazing incidence and PML, anti-reflection coatings, an internal ramp for absorbers, decenter and tilt on an axis.

**What was calculated beforehand (2026-12-23), for 450 and 650 nm**

| | n(450) − n(650) | the grid alone adds, at 10 / 16 cells per 450 nm | 60° prism splits by | waist needed to see it |
|---|---|---|---|---|
| N-BK7 | 0.0108 | 0.0040 / 0.0006 | 0.95° | 21 µm |
| F2 | 0.0234 | 0.0058 / 0.0009 | 2.3° | 8.7 µm |
| N-SF11 | 0.0425 | 0.0100 / 0.0016 | 5.7° | 3.5 µm |

- **The grid has a dispersion of its own, of the same sign.** At the default resolution it makes the splitting by these three glasses 24 to 37% too large along the grid's axes, and 6 to 9% along the diagonals (N-BK7: 0.0040 and 0.0010). So a rainbow would look right and be too wide. With one run per wavelength, n can be corrected in each run, so that waves along an axis have the right wavelength in glass. Otherwise 16 cells per wavelength, which costs 4 times the time.
- **The waist** is the w₀ of a Gaussian Beam whose own spread, λ/(π w₀) to each side, is half of the splitting. So N-SF11 makes a clear rainbow in a small Scene, and N-BK7 hardly any.
- **A grating is easier:** d = 2 µm sends 450, 550 and 650 nm to 13.0°, 16.0° and 19.0°, without any glass. It would work today with bars built by hand.
- **Lens colour errors will hardly show, against what this plan said until now.** The focus of a single Lens moves by 2.1% (N-BK7) to 5.4% (N-SF11) of f between 450 and 650 nm. That is as much as its depth of focus, λ f²/a², only at a Fresnel number a²/(λ f) of 48 to 19: with f = 100 µm an aperture of 103 to 64 µm. The telescope's objective has about 3. So its cemented triplet won't show what it is for, and an achromat or apochromat only convinces as a large, fast Lens, at the upper limit of what the GPU can hold.

**Open questions for the session**
1. **What is M4 for?** One picture that it must be able to show, as the telescope was for M3. A candidate: white light on a prism of N-SF11 and on a grating.
2. **Order and size.** The grating needs neither dispersion nor colour, so it could come first and be useful at once. Is colour one milestone and accuracy (PML, coatings) another?
3. **What is a colour?** A few single wavelengths (red, green, blue), any list of wavelengths, or white light as a kind of Source? Three make coloured beams, a continuous rainbow needs about 7 or more.
4. **What may it cost?** K wavelengths take K times the time, and K times the GPU memory for Checkpoints if all of them are to play. The waves now follow an edit in 0.1 s, and that was the point of the first half of M3. Is colour a mode that is switched on?
5. **What does the Field view show in colour?** The Intensities of different wavelengths add up and have an obvious colour. The Field has crests and troughs, whose colours are taken already. Perhaps colour belongs to the Intensity view only.
6. **How is a wavelength turned into a colour on the screen?** By how the eye sees it (CIE, blue and red are dark), or evenly bright? What about ultraviolet and infrared, as with the 150 nm beams of the user's Newtonian telescope?
7. **One grid for all wavelengths,** set by the shortest one, or one grid each? One grid is needed to add pictures cell by cell, and it gives red more cells than blue, which is what makes the error above.
8. **Pulses:** a run per wavelength can't show how a short pulse spreads in glass. Is that wanted? It needs another model of glass in the solver.
9. **Marks and numbers:** focal points hold for the Design Wavelength. Does a coloured setup need them per wavelength, or a chromatic shift in the panel?
10. **The grating:** transmission only, or reflection as well? Opaque bars, or a phase grating of glass, which loses less light? Marks for the directions of its orders?
11. **Accuracy:** did reflections at Edges or at glass ever disturb you in M3? If not, PML and coatings can wait.
