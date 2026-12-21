# Wave Dojo: Implementation Plan

Work packages per milestone. The design lives in `docs/SPEC.md` (section numbers below refer to it) and the domain terms in `GLOSSARY.md`. Only the current milestone is planned in detail. Later milestones are an outline and get detailed when their turn comes, using what the previous milestone taught us.

**Working rules**
- **Each work package starts in a fresh Claude session.** The session begins by reading `CLAUDE.md`, this plan, the relevant `SPEC.md` sections, `GLOSSARY.md` and the ADRs. It works on that one package only.
- **Every work package ends with a handoff.** Tick the status, then add a short *Notes* entry under the package: what was built, any deviations from the spec, measured numbers, and anything the next package must know. Then commit. The next session has no memory of this one, so whatever isn't written down is lost.
- Write tests first where a work package has acceptance criteria that can be tested. Validation tests V1–V6 (SPEC §7) are written together with the package that makes them possible.
- Tick a work package only when all its acceptance criteria pass and the code is committed.
- If a package reveals that the spec is wrong, update `SPEC.md` first (and add an ADR if the change meets the ADR criteria), then continue.

---

## M1: Solver and minimal viewer (detailed)

Goal: a Project file can be loaded, Precomputed and played back in a minimal window, and the physics is validated. Everything except the viewer is usable from a Python script.

### WP1.1: Project skeleton and tooling
- [x] **Status**: done 2026-12-21
- **Depends on:** nothing
- **Deliverables:**
  - `pyproject.toml` managed with uv, with Python 3.13 and taichi 1.7.4 pinned
  - `src/wave_dojo/` package layout and `tests/`
  - pytest and ruff configured
  - `.gitignore`
  - first commit
- **Acceptance:**
  - `uv run pytest` passes a smoke test that starts Taichi on the GPU.
  - `uv run ruff check` is clean.
  - The benchmark from the grilling session (bare stencil, about 29 G cell-updates/s at 2048²) is reproduced in `benchmarks/` as a baseline.
- **Notes:**
  - uv 0.14.0 was installed with pip into the system Python 3.13. `uv sync` creates `.venv/`.
  - Build backend: `uv_build`. Runtime dependencies are only numpy and taichi. PySide6 and pyqtgraph get added in WP1.10, not before.
  - Taichi runs on the **CUDA** backend.
  - `tests/conftest.py` provides the session fixture `taichi_gpu`, which starts Taichi once per test session. `test_smoke.py` checks that Taichi has not silently fallen back to the CPU.
  - pytest ignores two warnings raised inside Taichi 1.7.4 on Python 3.13 (a SyntaxWarning in a docstring and the `getdefaultlocale` deprecation). The SyntaxWarning filter is global: if our own code ever triggers a SyntaxWarning, pytest won't show it.
  - Baseline from `benchmarks/bench_stencil.py`, three runs, bare stencil, float32, RTX 2070 SUPER:

    | Grid | Steps/s | G cell-updates/s |
    |---|---|---|
    | 2048² | about 6,850 | 28.6–28.9 |
    | 4096² | about 1,500 | 25.1–25.2 |

    One earlier run measured 24.9 at 2048², most likely GPU clock variation. WP1.5 should compare against the median of several runs.
  - `reference/` keeps the original prototype scripts unchanged and is excluded from ruff.

### WP1.2: Data model and Project JSON
- [x] **Status**: done 2026-12-21
- **Depends on:** WP1.1
- **Deliverables:**
  - Classes for Project, Scene, Edges, Optical Elements (Lens, Curved Mirror, Basic Shape, Optical Axis with Gaps), Sources, Probes, and Simulation and Display settings (SPEC §5)
  - JSON load and save with `format_version`
  - validation with clear error messages
- **Acceptance:**
  - Saving then loading returns an identical Project.
  - Impossible states are rejected: a periodic axis with a per-Edge setting, a negative size, or an unknown Material.
  - Positions of elements on an Optical Axis are derived correctly from the Gaps, including rotated axes.
  - No imports of Taichi or Qt in the model.
- **Notes:**
  - Package `src/wave_dojo/model/`: `common.py` (Pose, ProjectError, validation rules, `SPEED_OF_LIGHT`), `materials.py`, `material_library.py`, `elements.py`, `sources.py`, `scene.py`, `project.py`, `project_json.py`. Everything public is re-exported from `wave_dojo.model`, except the JSON functions, which live in `wave_dojo.model.project_json`.
  - All model classes are **frozen, keyword-only stdlib dataclasses** (no new dependency). They validate themselves in `__post_init__`, so an impossible object can't be built in code either. Sequences are stored as tuples (lists are accepted and converted). Change an object with `dataclasses.replace`. This should suit the M2 command layer: an undo step can just keep the old object.
  - `type X = A | B` aliases can't be used with `isinstance`. Each union therefore also has a tuple such as `OPTICAL_ELEMENT_TYPES` or `MATERIAL_TYPES`.
  - Pure Python, with no NumPy either. `tests/test_model_imports.py` checks in a fresh interpreter that neither Taichi nor Qt gets imported.
  - **Spec gaps filled in SPEC §3.2 and §5** (not contradictions):
    - Curved Mirror frame: same as a Lens. The front surface is the reflecting one, and the rear is the front shifted by t.
    - Probe: segment along local y.
    - Basic Shape conventions.
    - Gaps ≥ 0.
    - Custom n ≥ 1, because the time step assumes nothing is faster than vacuum.
    - Lens needs a transparent Material, Curved Mirror a reflective one.
    - File encoding rules.
  - **Attached elements have `pose=None`.** Top-level elements must have a Pose, attached ones must not. `Scene.placed_optical_elements()` returns the flat tree-order list, with every Optical Axis expanded and every Pose set. **WP1.4 should rasterize from that list.**
  - Lens validation rejects |R| < clear_aperture/2 and negative edge thickness (surfaces crossing inside the aperture). `surface_sag(R, h)` and `Lens.edge_thickness` are there for WP1.4 to reuse. Infinite radii are normalized to `+inf`, because `-inf` would not survive the `null` round trip.
  - Time signal parameters are stored in **s**, as SPEC §2 requires. `ContinuousWave.with_default_ramp(λ)` and `Pulse.with_default_width(λ)` give the 3- and 2-Period defaults. Consequence: changing the Design Wavelength later doesn't rescale them. The M2 editor must decide whether to rescale them when λ changes.
  - `SimulationSettings.checkpoint_budget = None` means 25% of system RAM, resolved by app services (WP1.8), so a file doesn't carry one machine's RAM size.
  - Source amplitude may be negative (antiphase), so WP1.10's A_max must use `abs`.
  - **For WP1.3:** `material_library.py` currently holds only `MATERIAL_LIBRARY_NAMES = ("N-BK7", "N-SF11", "Fused silica", "CaF2")`. These strings are the keys stored in files. Add the Sellmeier data there and keep the names, or bump `FORMAT_VERSION`.
  - Not in the model, on purpose: Sponge Layer width (derived: 4 λ), element names (overlap warnings in WP1.4 can use the index in `placed_optical_elements()`), Optical Axis length.
  - `FORMAT_VERSION = 1`. A newer version is rejected with "written by a newer version of Wave Dojo". There are no migrations yet.
  - Tests: 81 new (84 in total), run in about 1.5 s.

### WP1.3: Material Library
- [x] **Status**: done 2026-12-21
- **Depends on:** WP1.2
- **Deliverables:**
  - Sellmeier entries for N-BK7, N-SF11, fused silica and CaF₂, each with a cited primary source
  - the "Custom n" entry
  - evaluation of n at the Design Wavelength
- **Acceptance:** n at 587.6 nm matches the cited datasheet's n_d to 5 decimals for every entry.
- **Notes:**
  - `material_library.py` now holds `SellmeierEntry` (B and C coefficients, valid range, published n_d, citation, conditions) and `MATERIAL_LIBRARY: dict[name, SellmeierEntry]`. The names, and with them the file keys, are unchanged, so `FORMAT_VERSION` stays 1.
  - C coefficients are stored in m². They are written with the source's digits unchanged plus an exponent (`0.00600069867e-12` for µm² → m², `0.0684043e-6**2` for Malitson's λᵢ in µm), so they can be checked against the source by eye.
  - Sources: N-BK7 and N-SF11 from the SCHOTT data sheets / Zemax catalogue 2017-01-20. Fused silica from Malitson, JOSA 55, 1205 (1965). CaF₂ from Malitson, Appl. Opt. 2, 1103 (1963). **The Schott PDFs could not be downloaded (HTTP 503).** All four coefficient sets were checked digit by digit against the refractiveindex.info database transcriptions of these sources, not against the original documents. The n_d values 1.45846 (silica) and 1.43385 (CaF₂) are the commonly quoted d-line values. They were not read from the Malitson papers, so for these two the acceptance test mainly checks the transcription.
  - **For WP1.4:** call `material.refractive_index_at(design_wavelength)` on any transparent Material. It works for both `LibraryMaterial` and `CustomIndexMaterial` (which already had a `refractive_index` field, hence the `_at`).
  - **Deviation:** the acceptance test uses the helium d-line, 587.5618 nm (`HELIUM_D_LINE_WAVELENGTH`), the wavelength n_d is defined at. At a literal 587.6 nm, N-SF11 gives 1.78471 and misses n_d = 1.78472 in the 5th decimal. Measured n − n_d at 587.5618 nm: BK7 +3.5e-8, SF11 −5.8e-8, silica +3.7e-6, CaF₂ −7.2e-7.
  - **Added validation (SPEC §3.2 updated):** each entry has the valid range of its source (BK7 0.3–2.5 µm, SF11 0.37–2.5 µm, silica 0.21–3.71 µm, CaF₂ 0.23–9.7 µm). Evaluating outside it raises ProjectError, and a Scene is rejected when its Design Wavelength is outside the range of a library Material that one of its placed elements uses. The error names the element by its index in `placed_optical_elements()`. Consequence for M2: changing the Design Wavelength can fail validation, and the editor must show that message.
  - Air or vacuum: the sources give n relative to air. It is used as is (SPEC §3.2): the ambient n = 1 stands for air. This makes n at most about 5e-4 lower than the absolute index.
  - Still pure Python, no NumPy. M4 (many wavelengths) can vectorize if needed, but the cost is a handful of evaluations per Precompute.
  - Tests: 28 new (112 in total), run in about 1.4 s.

### WP1.4: Rasterization (Scene → grid fields)
- [x] **Status**: done 2026-12-21
- **Depends on:** WP1.2, WP1.3
- **Deliverables:**
  - Geometry for Lens, Curved Mirror and Basic Shapes in their local frames, transformed by Pose
  - 4×4 sub-cell smoothing of 1/n² for transparent Materials, and the half-coverage staircase rule for reflective and absorbing ones
  - overlap resolution by tree order, plus a list of overlap warnings
  - Sponge Layer padding, with Material values copied outward at the Edges
  - output: the c² coefficient field, the reflective mask and the σ field, as NumPy float32
- **Acceptance:**
  - The total covered area of a circle, an ellipse and a Lens matches the analytic area within 0.5%.
  - A Lens rasterized at two sub-cell offsets gives the same total 1/n².
  - Overlap order is respected, and an overlap is reported.
  - The padded size matches the memory estimate.
- **Notes:**
  - Package `src/wave_dojo/raster/` (pure Python and NumPy, checked by `tests/test_model_imports.py`):
    - `geometry.py`: local bounding boxes and vectorized inside tests per shape.
    - `layout.py`: `GridLayout` and `grid_layout(scene)`, which give the grid size without rasterizing, plus the Sponge Layer σ_max default.
    - `rasterize.py`: `rasterize(scene, sponge_damping_max=None) -> RasterizedScene`, holding `coefficient`, `reflective_mask`, `damping`, `overlaps`, `layout` and `sponge_damping_max`.
  - **Arrays are indexed [ix, iy]** (x first, as Taichi fields are) and always cover the padded grid. `layout.visible_slices` cuts out the visible Scene. Padded cell (ix, iy) starts at Scene x = (ix − sponge_cells_left)·dx, and the same for y.
  - **For WP1.5: `coefficient` is the dimensionless c²/c₀² = 1/n²**, not c² in m²/s². Multiply it by the scalar (c₀Δt/dx)² = 0.95²/2 = 0.45125. `damping` is σ in 1/s, float32.
  - **Deviation:** `reflective_mask` is `bool`, not float32. The rasterizer guarantees `reflective_mask == (coefficient == 0)` (n ≥ 1 everywhere else) and σ = 0 in reflective cells. So the WP1.5 tip (coefficient 0, u starts at 0) works as it is, and the solver needs no mask field on the GPU. That matches the "5 float32 fields" memory estimate.
  - **For WP1.5: the walls are in the mask.** The outermost row on every non-periodic axis is reflective: the reflective Edge itself, or the outer end of a Sponge Layer. The step kernel can therefore wrap every neighbour index (`(i + 1) % n`) with no boundary branch, whether the axis is periodic or not. A periodic axis has neither padding nor wall rows. SPEC §3.4 was updated.
  - **For WP1.6:** a Source inside a reflective cell would break the "u stays 0" invariant. Either skip reflective cells when injecting, or reject such a Scene.
  - **For WP1.7:** `default_sponge_damping_max(λ)` = `SPONGE_DAMPING_MAX_PER_ANGULAR_FREQUENCY` × ω, provisionally 1.0 × ω. The round trip through the layer damps a wave by exp(−σ_max W/(3c₀)) ≈ 2e-4. Gradient reflection is not accounted for. Tune that constant, or pass `sponge_damping_max` explicitly while sweeping. In corners σ adds up along x and y (d is the Euclidean distance to the visible Scene), so it reaches up to 2σ_max.
  - **For WP1.8:** `grid_layout(scene).gpu_memory_estimate()` = 5 × 4 bytes × padded cells. `cell_count` and `padded_shape` are there for the Checkpoint and time estimates. The cells-per-wavelength warning can use n_max = 1/√(min coefficient over non-reflective cells), or evaluate the Materials directly.
  - **Spec gaps filled (SPEC §2, §3.2, §3.4):**
    - The visible grid is round(W/dx) × round(H/dx) cells.
    - The Sponge Layer is ceil(4λ/dx) cells wide.
    - Each sample belongs to the last element in tree order that contains it.
    - A cell's 1/n² is the mean over its non-reflective samples. A mirror covering under half a cell therefore leaves the glass beneath unchanged instead of mixing it with vacuum.
    - An absorbing Material is vacuum plus σ (n = 1), with σ the mean of the cell's absorbing samples.
    - Elements are clipped at the visible Scene, also on periodic axes (no wrap-around).
    - Edge rows are copied outward into the neighbouring Sponge Layers, like Material values.
  - **Overlaps:** `Overlap(lower_index, upper_index, area)`, with indices into `placed_optical_elements()` and the area in m² counted on the samples. Every geometrically overlapping pair is reported, even one hidden under a third element. Overlaps narrower than about dx/4 can go undetected. Two elements that only touch (a cemented doublet with coincident surfaces) are reported only if a sample falls exactly on the shared boundary.
  - **Measured accuracy** (100 nm cells, shapes 40–120 cells across):
    - Every area test is within 0.5%.
    - Over 30 random sub-cell offsets and angles, the Lens totals Σ(1 − 1/n²) spread by at most 0.18% (meniscus 0.12%, biconcave 0.18%). The bias against the analytic area is ≤ 6e-5.
    - The acceptance test therefore uses the same 0.5% as the area criterion.
  - **Measured speed** (best of 3, Scene with all Edges absorbing):

    | Grid | Typical Scene (Lens, mirror, prism) | Worst case (glass block over the whole Scene) |
    |---|---|---|
    | 2048² | 0.55 s | 1.6 s |
    | 4096² | 2.0 s | 6.2 s |

    The time goes into the per-sample inside tests and coordinates: 16 samples per covered cell. Uniform cells are reduced cheaply and only boundary cells sample by sample. **Warning for M2:** at 2048² this is comparable to a short Precompute. Planned as WP1.11 (Numba kernel and boundary-only supersampling, ADR 0004).
  - `geometry.surface_sag_array` uses the cancellation-free form y²/(R(1 + √(1 − y²/R²))), which also gives 0 for R = inf.
  - Tests: 41 new (153 in total), run in about 1.7 s.

### WP1.5: Solver core
- [ ] **Status**
- **Depends on:** WP1.1, WP1.4
- **Deliverables:**
  - the solver interface (SPEC §4)
  - `TaichiSolver`: the leapfrog step with c², σ and the reflective mask, periodic and reflective Edges, automatic Δt (SPEC §3.3), and the Intensity moving average (§3.6)
  - get and set state
  - `sample_line`
  - throughput benchmark
- **Tip:** a reflective cell can be encoded as a cell whose coefficient is 0 and whose u starts at 0. The step then keeps it at 0 with no branch in the kernel.
- **Acceptance:**
  - V1 (plane-wave speed) passes.
  - V5 (energy) passes.
  - V6 (determinism) passes.
  - At least 12 G cell-updates/s at 2048² with the full medium (SPEC §8).

### WP1.6: Sources
- [ ] **Status**
- **Depends on:** WP1.5
- **Deliverables:**
  - Point Source, Line Source and Gaussian Beam (including the focus delay)
  - Continuous Wave, Pulse and Wave Packet time signals, evaluated in float64 on the host
  - amplitude normalization (SPEC §3.5)
  - rotation by Pose
- **Acceptance:**
  - A Line Source produces a plane wave of amplitude A within 2%.
  - A Point Source gives amplitude A at one wavelength within 5%.
  - A focused Gaussian Beam's intensity peak is within 10% of the set focus distance.
  - V2 (Snell's law) passes.

### WP1.7: Edges and Sponge Layer tuning
- [ ] **Status**
- **Depends on:** WP1.5, WP1.6
- **Deliverables:**
  - the absorbing-Edge damping profile
  - σ_max tuned and documented
  - a short note in `SPEC.md` §3.4 with the chosen value and the reflection measured
- **Acceptance:** V4 (reflection < 2% at normal incidence, < 5% at 45°) passes for Pulses at the Design Wavelength.

### WP1.8: Precompute, Checkpoints and estimates
- [ ] **Status**
- **Depends on:** WP1.5, WP1.6
- **Deliverables:**
  - a Precompute runner on a dedicated worker thread, which can be cancelled
  - the Checkpoint store with a RAM budget and automatic interval (SPEC §4.1)
  - seek to any step
  - estimates of GPU memory, Checkpoint memory and Precompute time, and the cells-per-wavelength warning (SPEC §4.2, §3.3)
- **Acceptance:**
  - Seeking to step m gives the same state, bit for bit, as running straight to m.
  - Cancelling stops within 0.2 s.
  - Estimates are within 20% of measured values at 2048².
  - Seeking takes under 0.5 s at 2048² with the default budget.

### WP1.9: Lens validation and example Projects
- [ ] **Status**
- **Depends on:** WP1.4, WP1.6, WP1.7, WP1.8
- **Deliverables:**
  - V3 (Lens focus)
  - example Project files in `examples/`, used as demos and regression tests:
    - plane wave through a plano-convex Lens
    - double slit
    - prism
    - concave mirror focusing
- **Acceptance:**
  - V3 passes.
  - Every example loads, Precomputes and passes a smoke check (no NaN, energy bounded).

### WP1.10: Minimal viewer
- [ ] **Status**
- **Depends on:** WP1.8
- **Deliverables:**
  - a PySide6 window with the Field view and Intensity view (pyqtgraph)
  - GPU rendering: crop, resample, colormap and scale (SPEC §4), with wildfire and magma only
  - fixed scale with a Gain slider
  - play/pause, restart, time slider and speed
  - open a Project file from the command line
- **Do first:** measure the cost of copying a screen-sized RGBA image from Taichi to the host. The 110 ms measured for a full field during the grilling session is probably start-up overhead, but must be confirmed.
- **Acceptance:**
  - 60 Frames per second at 2048² at default speed.
  - Scrubbing the slider shows the correct Frame within 0.5 s.
  - The GUI never freezes during a Precompute.

### WP1.11: Fast rasterization (Numba, boundary-only supersampling)
- [ ] **Status**
- **Depends on:** WP1.4. Can run any time before M2. It must be done before M2's automatic Precompute.
- **Why:** WP1.4 measured 0.55–1.6 s at 2048² and 2.0–6.2 s at 4096². That is as long as a short Precompute, too slow for automatic re-Precomputes after every edit. Profile at 2048², one element covering the whole Scene (67 M samples):

  | Element | Rotate | Inside test | Paint | Reduce to cells | Total |
  |---|---|---|---|---|---|
  | rectangle | 20% | 32% | 3% | 45% | 1.8 s |
  | Lens | 6% | 79% | 1% | 14% | 5.6 s |

  The cost grows with covered area × 16 samples, although only boundary cells need sub-cell detail.
- **Deliverables:**
  1. Add Numba as a dependency, pinned (ADR 0004).
  2. Keep the current NumPy rasterizer as the reference implementation, used by tests.
  3. Write a Numba kernel (`@njit(parallel=True, cache=True)`) that fuses the per-sample work: rotate into the local frame, inside test, ownership in tree order, reduction to cells. Each cell is independent, so the result stays deterministic. Measure it first.
  4. If step 3 misses the target: supersample only the boundary band.
     - Place points along every element's boundary, at most one cell apart, and mark the cells they hit, widened by one cell.
     - Band cells get 4×4 samples. All other cells get one sample at the centre, which gives exactly what 16 samples would.
     - This stays robust for thin mirrors and sharp polygon corners.
  5. Overlap detection gives the same pairs as before.
  6. Add a benchmark script in `benchmarks/` (typical Scene and full-Scene block, 2048² and 4096²) that reports first-call (compile) and warm times.
- **Acceptance:**
  - On every WP1.4 test Scene and on randomized Scenes (all shapes, rotations, overlaps, all three Material kinds), the cell values and reflective mask match the reference exactly. Any differing cell must be traced to a sample lying on a boundary within rounding error, and the count of such cells is reported.
  - The overlap pairs match the reference.
  - Warm time is under 0.2 s at 2048² and under 1 s at 4096², worst case. The first call in a fresh process (cached compile) takes under 1 s extra.
  - All WP1.4 tests still pass.

**M1 done when:** all of WP1.1–WP1.11 are ticked, V1–V6 pass, and the plano-convex example plays back smoothly at 2048².

---

## M2: Editor (outline)

- Full window layout: menu bar, the three sections, closable views that hand their space to the remaining one, dark theme (SPEC §6).
- Project tree and Properties panel, with derived values and warnings.
- Builder palette with drag-and-drop onto the views.
- Command layer and undo/redo, which fills the Edit menu.
- File menu: New, Open, Save, Save As.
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
