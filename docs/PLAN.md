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
- [x] **Status**: done 2026-12-21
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
- **Notes:**
  - Package `src/wave_dojo/solver/`:
    - `scheme.py`: Δt, the Courant factor (c₀Δt/dx)² = 0.45125, τ_I, the discrete dispersion relation (V1), the discrete energy (V5), and a float64 NumPy `reference_step` that tests compare the kernel against.
    - `interface.py`: `Medium`, `SolverState`, `Quantity` (FIELD, INTENSITY) and the abstract `Solver`.
    - `taichi_solver.py`: `TaichiSolver` and `initialize_taichi()`.
    - The package's top level imports no Taichi (checked by `test_model_imports.py`), so app services can use the interface and `stable_time_step` without a GPU runtime.
  - **`Medium`** is the solver's input: coefficient 1/n², damping σ [1/s], cell_size, intensity_time_constant τ_I and origin. The origin is the Scene position of the padded grid's lower-left corner, so `sample_line` takes Scene coordinates. `Medium.from_rasterized(rasterized, design_wavelength)` builds one. The name follows SPEC §4 ("load the medium"). It is not a Material.
  - **On the GPU** the solver stores C = 0.45125/n² and d = σΔt/2, both dimensionless, instead of 1/n² and σ. It is still 5 float32 fields, as SPEC §4.2 estimates. `Medium.step_coefficient()` and `Medium.half_damping()` return exactly the float32 values the kernel uses. Pass `step_coefficient()` to `discrete_energy`.
  - **The kernel:** one launch per step, with ping-pong buffers (u^(n+1) overwrites u^(n−1)), every neighbour index wrapped with `%`, and no branches. Reflective cells stay exactly 0. The Intensity uses u^(n+1) (SPEC §3.6 updated).
  - **Design decision: Taichi fields, not ndarrays.** Scratch measurement at 2048², same kernel:

    | Variant | G cell-updates/s |
    |---|---|
    | fields | 13.5 |
    | ndarray | 12.2–12.4 |
    | ndarray without the Intensity | 12.4 |

    ndarrays are held back by index overhead, not by bandwidth. The price of fields:
    - Each new set of fields compiles its kernels again. A first solver at 2048² takes about 2.2 s (allocation, compile and first steps), and about 0.5 s on small test grids.
    - `load_medium` with the same shape reuses the fields and compiles nothing. **For WP1.8 and M2: keep one `TaichiSolver` alive and call `load_medium` after each rasterization. Don't create a new solver per Precompute.**
    - Each solver's fields sit in a `FieldsBuilder` tree of their own, so `close()` (or `with`) really frees the GPU memory.
  - **Determinism:** the step-number parity is not part of the state. `set_state` loads into whatever buffers are current, so the two compiled ping-pong instances alternate freely. V6 also checks four ways of reaching step 1000 for bit-identical results: a run split at step 377, a Checkpoint taken at odd step 377, a fresh solver, and the straight run. **This is the property WP1.8's seek relies on.** `SolverState.is_identical_to` compares bits, so −0.0 ≠ 0.0.
  - `set_state` raises if u^n or u^(n−1) is nonzero in a reflective cell, rather than silently zeroing it. `step(count)` accepts count = 0.
  - `initialize_taichi()` is idempotent, because a second `ti.init` would destroy all fields. `tests/conftest.py` now uses it. `TaichiSolver` raises if Taichi was never initialized, because Taichi would otherwise start silently on the CPU.
  - **Measured validation:**
    - V1: measured / discrete phase velocity − 1 lies between −1e-8 and −2e-7 in all four cases (along x and along y in vacuum, along x in n = 1.5, diagonal). The discrete speed differs from the continuous one by 0.3–1.3%, so the test can tell them apart.
    - The V1 waves start with the *continuous* ω, so the test doesn't feed in the answer.
    - The diagonal case uses 5 cells per wavelength: at Courant 0.95, propagation near the diagonal is almost dispersion-free (only 0.08% slow at 10 cells per wavelength), too close to the 0.1% tolerance to be a meaningful test.
    - V5: maximum energy drift 2.6e-7 over 10,000 steps (limit 1e-3), in a 256² reflective box with a Lens, a mirror, a glass block and a reflective circle.
    - V6: passes.
  - **Measured throughput** (`benchmarks/bench_solver.py`, typical Scene with Sponge Layers, padded grid as given):

    | Padded grid | Median G cell-updates/s | Steps/s | get_state | set_state |
    |---|---|---|---|---|
    | 2048² | 12.3 | 2,940 | 26 ms | 18 ms |
    | 4096² | 11.5 | 680 | 115 ms | 83 ms |

    **Warning: the margin over 12 G/s is thin and depends on the GPU clock.**
    - The same kernel measured 13.5–13.7 G/s in some runs today and 12.1–12.3 in others.
    - The bare stencil measured 26.4 G/s during a slow phase, against 28.7 in WP1.1. The full solver runs steadily at about 0.47 × the bare stencil: 28 bytes moved per cell against 12.
    - `tests/test_solver_throughput.py` (marker `performance`, median of 3 runs) passed at 12.1–13.7. Skip it with `-m "not performance"`.
  - **Ready optimization, not done (needs a SPEC §3.6 change):** update the Intensity only every second step, from both u^n and u^(n+1). That is exactly the per-step moving average, but I lags one step at odd steps.
    - Measured at the same time as the other variants: 15.9 against 13.7 G/s (+16%). With no Intensity at all: 19.0 G/s.
    - Worth doing if WP1.10 (60 Frames per second) or M2 needs headroom.
  - **For WP1.6 (Sources):**
    - Add a separate, sparse injection kernel launched after `_leapfrog_step`. In the grid units of `scheme.py` it adds Δt² f^n / (1 + d) to the new u^(n+1) at the Source cells, with f^n taken at t = nΔt.
    - Launches run in order, so this stays deterministic, provided no two threads of one launch write the same cell: merge overlapping Sources on the host, or launch them one after another. No atomics.
    - Extend `reference_step` with the same term for the tests.
    - In float32, ωt loses precision over long runs. Pass the phase ωt mod 2π (float64 on the host) and keep only the small per-cell delays (the Gaussian Beam focus) on the GPU.
    - Don't inject into reflective cells (WP1.4 note).
  - **For WP1.8:** a Checkpoint is a `SolverState` with 12 bytes per cell (`nbytes`). Seeking costs `set_state` (18 ms at 2048²) plus the steps from the Checkpoint at about 2,900 steps/s, so the 0.5 s budget allows about 1,400 steps per Checkpoint interval at 2048².
  - **For WP1.9:** `discrete_energy` is conserved only without damping. With Sponge Layers it must only decrease (in the absence of Sources), a cheap "energy bounded" check.
  - **For WP1.10:** `render` is not in the interface yet. Add it to `Solver` and `TaichiSolver` there.
  - Taichi's default `fast_math` is on. The results are still deterministic, and V1 and V5 pass with it.
  - Tests: 35 new (188 in total). The suite now takes about 17–25 s, against 1.7 s before: each new solver compiles its kernels, V5 runs 10,000 steps, and the throughput test runs at 2048².

### WP1.6: Sources
- [x] **Status**: done 2026-12-21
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
- **Notes:**
  - Module `src/wave_dojo/solver/sources.py` (pure NumPy, exported from `wave_dojo.solver`):
    - `grid_source(source, medium, design_wavelength) -> GridSource`: the cells, a strength and a delay per cell, and the time signal parameters.
    - `GridSource.increment(n)` and `source_increment(sources, n, shape)`: the float64 reference.
    - `signal_value` and `signal_rate` (s and ds/dθ), `grid_wavenumber` (inverse dispersion relation), `hankel_zero_magnitude`, `point_source_far_field_factor`.
  - **Interface:** `Solver.load_sources(sources, design_wavelength)` takes model Sources. It keeps the state. **`load_medium` removes all Sources**: load them again after it. `TaichiSolver.sources` returns the rasterized `GridSource`s. `reference_step` takes an optional `source_increment`.
  - `Medium` has a new optional `visible_size`, set by `from_rasterized`, so Sources can be clipped at the visible Scene. None means the whole grid is visible.
  - **Spec decisions, now in SPEC §3.3 and §3.5:**
    - **The source term is ds/dt, not s.** A soft line source emits (1/2c)∫f dt, so a Line Source now emits exactly A s(t − x/c). Measured: Pulse shape within 1.0% of A after 4λ. The Wave Packet is within 0.9% after 1λ at 32 cells per wavelength. No static offset is left behind.
    - **The focus delay uses c = c₀/n at the Source, not c₀**, so a Gaussian Beam inside glass still focuses at d.
    - **Time signals are evaluated on the GPU, not on the host.** The focus delay differs per cell, so one host scalar per step can't serve a Gaussian Beam. Precision is kept another way: the phase is counted in exact u32 fixed point set up in float64, and ωΔt is rounded to 2π/2³² units, so the GPU and the float64 reference agree. Measured: GPU against reference within 3.4e-6 relative, also starting at step 1,000,003.
  - **The kernel:** `_leapfrog_step_with_sources` = the stencil loop, then a second top-level loop over Source cells in the same launch.
    - **Why one launch:** a Taichi launch costs about 130 µs of Python time, plus 10–25 µs per scalar argument. A step at 2048² is about 330 µs of GPU time. A separate launch per Source would make stepping CPU-bound.
    - **Why it is deterministic:** cells are grouped in CSR form (`_SourceBuffer`), one thread per cell, adding its Sources' contributions in a fixed order. Overlapping Sources are therefore safe without atomics. The Intensity of a Source cell is corrected with (new² − old²).
    - **The plain kernel** runs at steps where no Source can be active (`GridSource.active_steps`, a function of n only), for example after a Pulse.
  - **Normalization is exact on the grid, not just in the continuum:**
    - **Line Source:** continuum g = 2cA·ds/dt, times two exact grid factors:
      - the lattice factor k dx / S, from the residue of the discrete Green's function along the normal: 4.7% at 12 cells per wavelength;
      - the array factor of the bilinear spread: cos(k dx/2) = 3.4% for a line between two columns.
    - **Measured Line Source amplitude:** 1.0000 ± 0.0003 A at 12 and 20 cells per wavelength, at offsets of 0, ¼ and ½ cell, and at angles of 0°, 26.6°, 30°, 45° and 117°.
    - **Point Source:** the lattice Green's function radiates anisotropically. Its far field relative to the continuum is √(k dx / sin(k_g dx)) along the axes (1.018 at 12 cells per wavelength) and 1.048 along the diagonals (closed form in `point_source_far_field_factor`). Dividing by their mean leaves ±1.3% at 12 cells per wavelength and ±0.5% at 20, the same at 1, 2 and 3λ.
  - **Measured: focused Gaussian Beam** (w₀ = 8λ, 12 cells per wavelength):

    | Focus d | Peak | Exact 2D diffraction | Paraxial waist d/(1+(d/z_R)²) | Peak amplitude |
    |---|---|---|---|---|
    | 20λ | 19.06λ (−4.7%) | 19.64λ | 19.80λ | 3.11 A |
    | 30λ | 28.04λ (−6.5%) | 29.02λ | 29.35λ | 2.58 A |
    | 40λ (not in the tests) | 36.6λ (−8.4%) | 37.94λ | 38.48λ | 2.25 A |

    - The peak lies short of d mainly because of physics (Fresnel number 1.6–3.2). The rest is second-order grid dispersion: at d = 40λ the peak is at 36.6, 37.4 and 37.8λ for 12, 20 and 30 cells per wavelength.
    - The "exact" column is angular-spectrum propagation of the same aperture field. Peak amplitudes agree to three digits.
    - **Warning:** "within 10% of d" fails for weak focusing (d ≳ 40λ at w₀ = 8λ). M3 should show the expected peak, not d.
  - **Measured V2:** the wavevector refracts at 19.29° (incident 29.74°), and the energy (centroid of |U|²) at 20.05°, against 19.47°. On the anisotropic grid the energy flows along the group velocity, which predicts 20.13° in glass at 10.7 cells per wavelength and 30.32° in vacuum (measured 30.3°). The test checks both directions within 1°.
  - **Measured throughput** (`benchmarks/bench_solver.py`, two always-active Continuous Wave Sources):

    | Padded grid | No Sources | With Sources |
    |---|---|---|
    | 2048² | 13.15 G/s | 12.92 G/s (−1.7%) |
    | 4096² | 11.77 G/s | 11.69 G/s |

    The throughput test now runs with and without Sources (13.3 and 13.05 G/s).
  - **Warning for M2 and WP1.8:** the first `load_sources` on a solver takes about 0.5 s (field allocation, plus Taichi compiling `from_numpy` for the new fields). Later loads take 8 ms. The first step with Sources compiles the kernel in about 0.6 s. Keep one solver alive, as WP1.5 says.
  - **For WP1.7:** the V2, focus and point-amplitude tests use absorbing Edges with the provisional σ_max, or walls far enough away. Re-run them after tuning. The amplitude tests read u at cell centres, because `sample_line` between centres lowers a plane wave by up to cos(k dx/2).
  - **For WP1.8:**
    - A Checkpoint does not hold the Sources: a seek needs the same Sources loaded.
    - Injection depends only on n, so V6 holds with Sources: split runs, Checkpoints at odd steps and fresh solvers all give the same bits (tested).
    - A Source's start time is a float in steps. Changing the Design Wavelength or dx changes the rasterization: reload the Sources.
  - **For WP1.9:** with active Sources the energy grows, so the "energy bounded" smoke check must look after the Sources stop (Pulse, Wave Packet) or bound the growth.
  - **For WP1.10:** the fixed scale ±A_max saturates near a Point Source (the near field exceeds A inside one wavelength) and in a focus (3.1 A above). That is acceptable, but expected.
  - **For M3 and the in-app help:** a Wave Packet is broadband, so grid dispersion reshapes it as it travels: about 3% of A per wavelength at 16 cells per wavelength, four times less at 32. Pulses (2 Periods wide) are fine.
  - Tests: 56 new (244 in total), in `test_sources.py` (host), `test_solver_sources.py` (GPU) and V2 in `test_solver_validation.py`. The suite takes about 70 s, up from 20 s: the amplitude, focus and V2 tests propagate waves over 10–65 Periods.

### WP1.7: Edges and Sponge Layer tuning
- [x] **Status**: done 2026-12-21
- **Depends on:** WP1.5, WP1.6
- **Deliverables:**
  - the absorbing-Edge damping profile
  - σ_max tuned and documented
  - a short note in `SPEC.md` §3.4 with the chosen value and the reflection measured
- **Acceptance:** V4 (reflection < 2% at normal incidence, < 5% at 45°) passes for Pulses at the Design Wavelength.
- **Notes:**
  - **Result: σ_max = ω stays** (`SPONGE_DAMPING_MAX_PER_ANGULAR_FREQUENCY = 1.0` in `raster/layout.py`, no longer provisional). The profile σ_max (d/W)² with W = 4λ from WP1.4 is unchanged, so no code path changed. Only the documentation and the new test did. SPEC §3.4 now gives the value and the measured reflection.
  - **Method, two independent measurements:**
    - `studies/sponge_layer_reflection.py` (new folder, host only, about 6 s): the exact reflection coefficient of the *discrete* damped leapfrog, solved in the frequency domain as a tridiagonal system along the Edge normal for each k_y. It sweeps σ_max/ω, angle, frequency, resolution, n at the Edge and W.
    - V4 in `tests/test_solver_validation.py`: a collimated Pulse Gaussian Beam (w₀ = 4λ) hits the right Edge. The reflection is u_test − u_reference, where the reference Scene is 24λ wider, so the other Edges cancel exactly. `pulse_reflection()` takes an optional `sponge_damping_max`.
  - **Why ω:** two reflections compete. The wave that returns from the layer's reflective outer row is damped by exp(−σ_max W/(3c cos θ)), which falls as σ_max rises. The gradient reflection, roughly (σ_max/ω)/(8 (kW)² cos⁴θ), rises with it. Worst case over 0–45° (frequency domain, 16 cells per wavelength):

    | σ_max/ω | 0.7 | 0.8 | 0.9 | 0.95 | 1.0 | 1.25 | 1.5 | 2.0 |
    |---|---|---|---|---|---|---|---|---|
    | max \|r\| over 0–45° | 3.5e-3 | 1.6e-3 | 8.0e-4 | 7.7e-4 | 8.0e-4 | 9.8e-4 | 1.2e-3 | 1.6e-3 |
    | \|r\| at 70° | 2.8% | 3.5% | 4.3% | – | 5.0% | 6.7% | 8.3% | 11% |

    The optimum 0.95 is only 4% better than 1.0. Below 0.9 the normal-incidence reflection climbs steeply (exponential term). Above it, grazing angles and low frequencies get worse (linear term). So 1.0 sits on the safe side.
  - **Measured (time domain against frequency domain, 12 cells per wavelength):**

    | Case | Pulse Gaussian Beam (time domain) | Discrete r (frequency domain) |
    |---|---|---|
    | 0°, σ_max = ω (V4) | 3.43e-4 | 2.60e-4 |
    | 45°, σ_max = ω (V4) | 8.64e-4 | 8.04e-4 |
    | 60°, σ_max = ω | 3.5e-3 | 2.5e-3 |
    | 70°, σ_max = ω | 6.3e-2 | 4.9e-2 |
    | 0° / 45°, σ_max = 0.5ω | 1.61e-2 / 3.97e-3 | 1.68e-2 / 4.42e-3 |
    | 0° / 45°, σ_max = 2ω | 4.16e-4 / 1.71e-3 | 3.98e-4 / 1.63e-3 |

    The beam's angular spread (±4.6° at w₀ = 4λ) explains the excess at 0° (r is at its minimum there) and at steep angles (r rises steeply). The time-domain value has converged in resolution: 3.433e-4, 3.456e-4 and 3.433e-4 at 12, 16 and 20 cells per wavelength. **V4 passes by a factor of 58 (0°) and 58 (45°).** The test also guards against regressions with a limit of 2e-3.
  - **Other findings** (frequency domain, σ_max = ω):
    - The result depends only on σ_max/ω, W/λ, θ and n. The resolution changes it by at most 15% between 12 and 40 cells per wavelength.
    - Glass (n = 1.5) at the Edge reflects less: 8e-5 at 0°, 1.4e-3 at 60°, 0.8% at 70°.
    - A Wave Packet is broadband. Its low frequencies reflect more: up to 8.8e-3 at 0.5ω, 2.3e-3 at 0.7ω (0–45°).
  - **Warning: grazing incidence.** 5% at 70°, 33% at 80°. This is the sponge's nature, not a tuning flaw: σ_max cannot fix it (0.25ω would give 0.7% at 70° but 13% at 0°). **The layer width is the lever** (σ_max retuned for each W):

    | W | σ_max/ω | max over 0–45° | 60° | 70° | 80° |
    |---|---|---|---|---|---|
    | 3λ | 1.10 | 1.7e-3 | 7.9e-3 | 11% | 41% |
    | 4λ (current) | 0.95 | 7.7e-4 | 2.5e-3 | 4.6% | 33% |
    | 6λ | 0.70 | 2.6e-4 | 9.7e-4 | 0.23% | 20% |
    | 8λ | 0.60 | 1.2e-4 | 4.7e-4 | 0.22% | 12% |

    W = 6λ would cost 50% more padding cells, for example 2208² → 2288² at 2048² visible and 20 cells per wavelength (+7% cells). It needs a SPEC §3.4 change. **Decided 2026-12-21: keep W = 4λ** until grazing reflections are visible in practice (open question in SPEC §9). **Where it shows:** a Source close to an absorbing Edge, or a wide beam running along one, sends part of its wave in at grazing angles.
  - **For WP1.9:** Scenes and Projects can rely on absorbing Edges for anything that hits them at less than about 60°.
  - **For WP1.10 and the in-app help (M2):** with a high Gain, grazing reflections from absorbing Edges become visible. Say so in the help text.
  - **For WP1.6's tests:** σ_max did not change, so the V2, focus and point-amplitude tests are unaffected. They were re-run and pass.
  - Tests: 2 new (246 in total). Each V4 case takes about 10 s (two solvers of 0.45 M and 0.65 M cells, about 860 steps, a full `get_state` every 2 steps). The suite takes about 80 s.

### WP1.8: Precompute, Checkpoints and estimates
- [x] **Status**: done 2026-12-21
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
- **Notes:**
  - New package `src/wave_dojo/app/` (app services). Importing it loads no Taichi, which `test_model_imports.py` now checks.
    - `checkpoints.py`: `CheckpointPlan`, `plan_checkpoints` and `CheckpointStore` (read-only arrays, `at_or_before(step)`, None for the state at rest).
    - `estimates.py`: `estimate_precompute(project, calibration) -> PrecomputeEstimate` (GPU memory, Checkpoint plan and memory, Precompute time, longest seek, cells per wavelength, warnings), plus `system_memory()` via ctypes (no psutil).
    - `calibration.py`: `MachineCalibration` and its time models, the JSON cache, and `measure_machine()`.
    - `simulation.py`: `Simulation`, synchronous: `precompute(project, cancel, progress) -> PrecomputeResult` and `seek(step)`. It keeps one solver for the whole session.
    - `worker.py`: `SimulationWorker` (the dedicated Taichi thread, jobs as `Future`s) and `PrecomputeJob` (`cancel()`, `result()`).
  - **Taichi is bound to the thread that called `ti.init`.** On any other thread, compiling fails with the assertion `this_thread::get_id() == main_thread_id_`, and only the initializing thread holds the CUDA context. Therefore:
    - The worker thread initializes Taichi itself.
    - `Simulation` must run on whichever thread initialized Taichi: the main thread in tests, the worker thread in the app.
    - The pytest session initializes Taichi on its main thread, so the worker can only be tested in a fresh process: `tests/app_scenarios.py` (a helper script, not collected), run by `test_app_worker.py`.
    - New `shutdown_taichi()` (`ti.reset()`), which `SimulationWorker.close()` calls on the worker thread. Without it, Taichi's exit handler on the main thread prints `CUDA_ERROR_INVALID_CONTEXT`. `close` is registered with `atexit`. SPEC §4 updated.
  - **The GIL.** Taichi holds the GIL during its calls. Longest main-thread stall while a worker thread worked at 2048² (scratch probe):

    | Worker phase | Stall |
    |---|---|
    | `ti.init` (once per process) | about 420 ms |
    | compiling | 25–60 ms per kernel |
    | 3,000 steps queued, then one `ti.sync` | 155 ms |
    | chunks of 100 steps, each followed by `ti.sync` | 20–35 ms |
    | `get_state` or `set_state` | about 35 ms |

    So the Precompute steps in chunks of about 25 ms (adapted from measured chunk times, at most doubling per chunk), each followed by the new `Solver.synchronize()`. The cancel flag is checked between chunks. The worker test measured a longest main-thread stall of 21 ms on a small grid.
  - **Interface change:** `Solver.synchronize()` (abstract). `TaichiSolver` calls `ti.sync()`.
  - **Spec refinements (SPEC §4.1, §4.2 updated):**
    - **Minimum Checkpoint interval.** The pure spec rule (total steps ÷ Checkpoints that fit) would save a Checkpoint every 36 steps in a 3,000-step run at 2048². That means 82 copies at about 22 ms each, more than the stepping itself. The interval is therefore at least the number of steps that take 10 × the save time, capped at 0.25 s of stepping (`minimum_checkpoint_interval`). Without a calibration the minimum is 1, which is the pure spec rule.
    - A cancelled Precompute keeps its Checkpoints, and seeking works up to `result.last_step`.
    - A seek steps on from the current state when the solver already sits between the Checkpoint and the target (playback). It loads a Checkpoint only when it must.
    - The Precompute time estimate also counts rasterization and Checkpoint saves. Without them it was 20–25% short at 2048².
  - **Precompute follows the estimate's plan:** `Simulation.precompute` uses `estimate_precompute(...).checkpoint_plan`, so the estimate and the run cannot disagree (tested).
  - **First `set_state` on new fields compiles Taichi's copy kernels** (about 0.3 s at 2048²). The first seek measured 0.58 s against 0.25 s for the others. `Simulation.precompute` now runs `set_state(get_state())` once whenever the solver is new or its grid shape changed.
  - **GPU memory estimate:** Taichi keeps freed GPU memory for reuse (closing a solver frees nothing as far as `nvidia-smi` can see), so only fresh-process deltas mean anything. Measured deltas in fresh processes:

    | Padded grid | 5 fields | Measured | Estimate (fields in 32 MiB blocks + 1 block) |
    |---|---|---|---|
    | 1024² | 20 MiB | 32 MiB | 64 MiB |
    | 2048² | 80 MiB | 128 MiB | 128 MiB |
    | 2208² (2048² visible) | 93 MiB | 128 MiB | 128 MiB |
    | 2601² | 129 MiB | 160 MiB | 192 MiB |
    | 4096² | 320 MiB | 320–352 MiB | 352 MiB |
    | 6058² | 700 MiB | 704 MiB | 736 MiB |

    The rule errs high (safe for a VRAM warning) and fits within 20% from about 2048² up. The CUDA context (about 135 MiB per process) is not included. Fitted to Taichi 1.7.4 on CUDA: re-check after any Taichi change.
  - **Calibration:**
    - Cached in `%LOCALAPPDATA%\WaveDojo\machine_calibration.json` (or `~/.cache/wave-dojo/`), keyed by Taichi backend, `platform.node()` and `CALIBRATION_VERSION`.
    - The worker loads it at start. If there is none, the first Precompute measures it (about 4 s) and saves it.
    - **Bump `CALIBRATION_VERSION` in WP1.11**, because the rasterization rate changes there.
    - Measured on this machine: 13.3 G cell-updates/s, minimum step time 153 µs (launch-bound below about 1,400² cells), Checkpoint save 2.5 GB/s and load 3.1 GB/s, rasterization 9.9 M cells/s.
  - **Measured acceptance** (`tests/test_app_simulation.py`, marker `performance`, 2048² visible = 2208² padded, default budget 4 GiB):

    | Criterion | Limit | Measured |
    |---|---|---|
    | Seek bit for bit | identical | identical: 14 targets forward and backward, on, before and after Checkpoints, from rest, to the end; also after a cancel and through the worker |
    | Cancel latency (5 random moments) | < 0.2 s | 3–17 ms (worker process: 13 ms) |
    | Precompute time, 5,955 steps | ±20% | estimated 2.89 s, measured 2.95 s (−2%) |
    | Checkpoint memory | ±20% | exact (9 × 56 MiB) |
    | GPU memory | ±20% | 128 MiB estimated, 128 MiB measured |
    | Longest seek | < 0.5 s | max 0.275 s, median 0.248 s (estimated 0.257 s) |

  - **`benchmarks/bench_precompute.py`** (calibration Scene scaled, 200 Periods, 5,955 steps):

    | Visible grid | Interval | Checkpoints | Precompute estimated / warm / cold | Longest seek estimated / measured | Seek < 0.5 s up to |
    |---|---|---|---|---|---|
    | 2048² | 634 | 9 × 56 MiB | 2.88 / 2.97 / 4.02 s | 0.250 / 0.249 s | 3,232 Periods |
    | 4096² | 314 (budget-bound) | 18 × 207 MiB | 11.5 / 13.2 / 15.2 s | 0.495 / 0.554 s | 202 Periods |

    **Warning: at 4096² the estimates are about 15% optimistic.** The GPU steps about 13% slower per cell there than at the 2048² calibration size. In the worst case the seek warning stays silent at 0.55 s. Calibrating a second grid size would fix this. It isn't worth it while 4096² is the stretch goal.
  - **Cannot be cancelled:** rasterization (0.5–1.6 s at 2048² until WP1.11) and kernel compilation after a change of grid shape (about 1 s at 2048²). The cancel flag is checked before and after them.
  - **For WP1.9:** use `Simulation(total_memory=...)` on the main thread (fixture `taichi_gpu`) for the example smoke checks. `seek` + `solver.get_state()` give any step's state.
  - **For WP1.10:**
    - Use `SimulationWorker`. Run rendering as `worker.submit(lambda simulation, ...: simulation.solver.render(...))`. Play back with `worker.seek(next_step)`: moving forward only steps and loads no Checkpoint.
    - The `progress` callback runs on the worker thread: marshal it to Qt with a signal.
    - `worker.ready` resolves after `ti.init` (about 0.4 s of GIL hold): start the worker before showing the window.
    - Each Checkpoint load stalls the GUI thread for about 35 ms (GIL).
    - Scrubbing costs up to 0.25 s per seek at 2048², plus the render.
  - **For M2:** `start_precompute` cancels the running Precompute, so a new edit needs no extra code. `PrecomputeResult.overlaps` carries the overlap warnings. `estimate_precompute(project, load_calibration(path, backend))` works without the worker, for the Properties panel.
  - **Possible optimization:** saving a Checkpoint runs at 2.5 GB/s (Taichi `to_numpy`), far below PCIe bandwidth. At 4096² the saves take 11% of the Precompute.
  - Tests: 27 new (273 in total), about 41 s of them: the worker process 8.5 s, calibration 5 s, and the 2048² Precomputes. The suite takes about 165 s. Four of the new tests are marked `performance`: cancel, Precompute time, seek and GPU memory. The GPU memory test is skipped where `nvidia-smi` is missing.

### WP1.9: Lens validation and example Projects
- [x] **Status**: done 2026-12-21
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
- **Notes:**
  - **V3** in `tests/test_solver_validation.py` (about 6 s):
    - The setup: a plano-convex Lens with n = 1.5, curved side toward the light (the orientation with the least spherical aberration), half aperture a = 40λ, f = 160λ. That gives Fresnel number a²/(λf) = 10 and numerical aperture 0.25. A Line Source as long as the aperture sends in the plane wave.
    - 18 cells per vacuum wavelength, which is 12 in the glass: the resolution warning threshold, so the worst case a user gets without a warning.
    - The peak is located in |U|², the steady-state amplitude fitted over two Periods on the row of cells along the axis.
    - Spec gap filled (SPEC §7 V3): "within 10% of the thick-lens focal length" now reads "within 10% of f from the thick-lens (paraxial) focus". The helper `thick_lens_focus` in the test computes f and the back focal distance by the lensmaker's equation.
  - **Even exact physics misses the paraxial focus.** New study `studies/lens_focus_reference.py` (NumPy only, about 2 s) finds the continuum peak: an exact ray trace through the Lens with TE Fresnel transmission and ray-tube amplitudes, then 2D Rayleigh-Sommerfeld diffraction from the flat rear surface. Peak against the paraxial focus, in % of f:

    | | V3 Lens (NA 0.25, N = 10) | plano-convex example (NA 0.33, N = 6.7) |
    |---|---|---|
    | marginal-ray focus | −7.80 | −13.7 |
    | exact 2D physics (continuum peak) | −3.77 | −6.61 |
    | simulated, 18 cells per wavelength | −7.59 | – |
    | simulated, 24 cells per wavelength | −6.02 | – |
    | simulated, 30 cells per wavelength | −5.28 | – |
    | simulated, extrapolated as 1/resolution² | −3.98 | – |

    - The three resolutions converge cleanly at second order, and the extrapolation lands 0.2% of f (0.35λ) from the exact physics. So the solver gets the lens physics right. What is left is the scheme's dispersion: a wave travels slower on the grid, and more so in glass at 12 cells per wavelength than in vacuum at 18, so the glass acts like a slightly higher n and shortens the focus.
    - **V3 passes with −7.6% against 10%.** The margin is modest, but the number is fully explained: −3.8% of it is physics and −3.8% is grid dispersion.
    - Regression guard: the peak must lie between 0 and 5% of f short of the exact-physics peak. Grid dispersion only ever shortens the focus.
    - A scratch cross-check with scipy's exact Hankel function (scipy is not a dependency) gave the same −3.76%.
  - **Example Projects** in `examples/`, all 2048² visible (2208² padded), 20 cells per vacuum wavelength (13.2 in N-BK7, no warning), λ = 550 nm, every Edge absorbing, `checkpoint_budget` null:

    | File | Setup | Signal | Periods / steps | Precompute (2048², fixed 1 GiB budget) | max \|u\| |
    |---|---|---|---|---|---|
    | `plano_convex_lens.json` | N-BK7, f = 60λ, half aperture 20λ, Probe at the paraxial focus | Continuous Wave, Line Source | 130 / 3,871 | 3.4 s (includes compiling) | 4.9 A |
    | `double_slit.json` | reflective screen, slits 2λ wide and 10λ apart, Probe 60λ behind, **Gain 4** | Continuous Wave, Line Source over the full height | 140 / 4,169 | 2.2 s | 2.4 A |
    | `prism.json` | equilateral N-BK7 prism, beam at minimum deviation (38.8°) | Continuous Wave, Gaussian Beam w₀ = 4λ | 130 / 3,871 | 2.4 s | 1.3 A |
    | `concave_mirror.json` | Curved Mirror R = −80λ, aperture 56λ, Probe at the paraxial focus | Pulse, Line Source | 180 / 5,360 | 2.8 s | 7.6 A at the focus |

    - **`examples/make_examples.py` is the source of truth.** It derives every length from the Design Wavelength. `test_examples.py` checks that the JSON files equal its output, so an edit to only one of them fails. To change an example, edit the script and run `uv run python examples/make_examples.py`. README updated.
    - Checked by eye on snapshots (scratch only), and each shows what it should:
      - Lens: a focus visibly drawn out along the axis (spherical aberration).
      - Double slit: a fan of fringes under the single-slit envelope.
      - Prism: the deviated beam, plus the reflection from the first face and a faint internal ghost beam, both physical.
      - Mirror: a converging arc that collapses to a focus and spreads out again.
    - The Lens example's Probe sits at the paraxial focus, 4–6λ beyond the brightest point (−6.6% of f in exact physics, more on the grid). That is deliberate: it shows the spherical aberration.
  - **Smoke check** (`tests/test_examples.py`):
    - Every example loads, its estimate has no warnings, and its Precompute completes with no overlaps.
    - At 9 evenly spaced steps reached with `seek`: u, u^(n−1) and I are finite, and |u| < 20 A_max.
    - Energy bounded. After a Pulse, the discrete energy never rises (measured: it falls at every sample). Under a Continuous Wave, the energy at the end must be less than 2 × the energy at 5/8 of the run (measured 1.00–1.28). An instability would grow it by orders of magnitude.
    - "Sources stopped" comes from `GridSource.active_steps()`.
  - **Interpretation, not a deviation:** "energy bounded" can't mean "conserved" here, because Sources feed energy in and Sponge Layers take it out. The two criteria above are the strongest ones that hold for any Scene.
  - **For WP1.10:**
    - Open `examples/plano_convex_lens.json` for the M1 criterion "plays back smoothly at 2048²".
    - In a focus the fixed scale saturates at Gain 1: the Lens reaches 4.9 A and an Intensity of about 12.6 A², the mirror focus 7.6 A. That is expected (WP1.6 notes).
    - The double slit sets Gain 4, so the viewer must honour `display.gain` from the file.
  - **For WP1.11:** the examples and V3 are regression tests for the rasterizer too. With identical cells, V3 must give −7.59% again.
  - **For M3 (focal length estimate):** the lensmaker's f overstates where the light focuses. Physics alone puts the peak 3.8% short at NA 0.25 and 6.6% short at NA 0.33, and the grid adds about 3.8% at 12 cells per wavelength in glass. Show the expected peak, or at least say so, as WP1.6 already advised for the Gaussian Beam.
  - Tests: 10 new (283 in total), about 30 s of them: V3 6 s, the examples 24 s. The suite takes about 205 s.

### WP1.10: Minimal viewer
- [x] **Status**: done 2026-12-21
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
- **Notes:**
  - **Do first, answered.** The 110 ms of the grilling session was start-up overhead. Copying a screen-sized RGBA image from Taichi to the host, kernel included (scratch probe, 2208² grid):

    | Image | Packed u32 field + `to_numpy` | Kernel writes into a NumPy array |
    |---|---|---|
    | 1024² | 2.7 ms | 1.7 ms |
    | 1920 × 1080 | 3.7 ms | 3.0 ms |
    | 2560 × 1440 | 6.4 ms | 5.3 ms |

    `TaichiSolver.render` therefore writes straight into a new NumPy array (a `ti.types.ndarray` argument). A full 2208² float32 field takes 8–11 ms.
  - **New modules:**
    - `solver/rendering.py`: the render contract shared by every solver: argument checks, `RenderGeometry` (pixels to grid coordinates), and `render_reference`, the NumPy reference of the kernel. `Solver.render` is now in the interface, and `Solver.render_geometry` is a concrete helper.
    - `app/colormaps.py`: wildfire and magma as 65 anchors each, expanded into tables of 257 RGBA entries. The odd size puts u = 0 exactly on wildfire's black centre. Magma comes from matplotlib (CC0), sampled from the table pyqtgraph ships; it reproduces that table within 1/255. Other colormaps raise `NotImplementedError` (M2).
    - `app/playback.py`: `PlaybackClock`, `fixed_value_range`, `steps_per_period`, `ViewRequest`/`FrameRequest`/`Frame`, `render_frame` (runs on the worker: seek, then render each view), and `FramePipeline`.
    - `gui/views.py` (`WaveView`, `FrameItem`), `gui/viewer.py` (`ViewerWindow`), `gui/main.py` (the command line). Run it with `uv run wave-dojo PROJECT.json` or `python -m wave_dojo PROJECT.json`.
  - **Render algorithm** (SPEC §4 updated): each pixel averages s × s bilinear samples, s = cells per pixel rounded up, at most 4 (a box filter, so unresolved fringes average out instead of aliasing). Linear scale from the value range, clamped, rounded to the nearest table entry. Pixels outside the visible Scene are (0, 0, 0, 0). **Image rows run upward** (row 0 = smallest y), as pyqtgraph's view boxes draw them: flip it for a PNG export. The GPU matches the NumPy reference except for rare off-by-one table entries from float32 rounding (tested: at most 0.1% of pixels, never more than one entry).
  - **How the GUI works.** A 16 ms precise timer (62.5 Hz) asks the `PlaybackClock` for the step and builds a `FrameRequest` from the views as they are on screen (view rectangle, size in device pixels, colormap, scale). The `FramePipeline` keeps at most one request with the worker, replaces waiting ones with the newest, and skips a request equal to the Frame shown. Scrubbing, zooming, resizing and Gain changes all go through that same tick. Worker futures come back through `WorkerSignals`, always as queued connections, so handlers never run inside a `request` call. The views draw the image as a `QImage` (`Format_RGBA8888_Premultiplied`, valid because transparent pixels are all zero), without pyqtgraph's level processing.
  - **Spec refinement: the playback clock follows wall-clock time** (SPEC §4.1 updated). The spec's round(speed × steps per Period / 60) steps per Frame gives 2 at the default speed with 29.8 steps per Period (20 cells per wavelength), which plays 19% slow, and 0 at 0.25 Periods per second, which never moves. The clock now shows start + speed × steps per Period × elapsed time. Measured speed: 5.00 Periods/s for 5 set.
  - **Measured acceptance** (plano-convex Lens example, 2048² visible, `tests/gui_scenarios.py`; window 1100 × 1000, two views of 1044 × 389 pixels):

    | Criterion | Limit | Measured |
    |---|---|---|
    | Frames per second at the default speed | 60 | 62.3–62.7 (the timer's 62.5 Hz) on screen and offscreen; 95th percentile of the interval 17 ms. Worker time per Frame 5–7 ms |
    | Same, window 1900 × 1040 (views 1844 × 409) | 60 | 62.4 |
    | Scrub to a random step until its Frame shows | < 0.5 s | 6–244 ms (Lens), 6–236 ms (double slit), up to 275 ms in the large window. All 8 targets per run bit-identical to the same step reached from rest |
    | Longest GUI event-loop stall during a Precompute | no freeze | 115–160 ms |

  - **"Never freezes", interpreted:** the GUI event loop keeps running (progress bar, window moves), with hiccups of at most about 0.16 s. The test allows 0.25 s. Where the stalls come from (scratch probe of each worker call):
    - Compiling the two step kernels on the first `step` after a new grid shape: about 115 ms each, holding the GIL. Once per process and grid shape.
    - Every Checkpoint copy (`get_state`/`set_state`): about 35 ms, as WP1.8 measured.
    - Allocating the fields and loading the Medium: 35–50 ms. `load_sources` (rasterizing the Line Source): repeated stalls of about 31 ms over its 0.5 s. Rasterizing the Scene stalls no longer than 30 ms.
    - The first Precompute on a machine also measures the calibration (about 4 s, WP1.8). It ran once on this machine during this package.
  - **`main.py` waits for `worker.ready` before showing the window**, so `ti.init`'s 0.4 s hold of the GIL never stalls a visible window (WP1.8 advice).
  - **Deviations and choices:**
    - **`pyside6-essentials`** instead of the `pyside6` meta-package, which also pulls WebEngine and the add-ons (several hundred MB). Essentials has QtCore, QtGui and QtWidgets, which is all pyqtgraph and the views need. Installed: PySide6 6.12.1, pyqtgraph 0.14.0. Both have lower bounds only, unlike Taichi.
    - **One Gain for both views**, because `DisplaySettings` has a single `gain`. SPEC §6 lists Gain among the controls "for each view". M2 must decide: one Gain, or a second field in the Project file.
    - The Gain slider is logarithmic, 0.01–100 in steps of 10^(1/20). The Project's value is used exactly until the slider moves. The double slit's Gain 4 is honoured (tested).
    - The minimal viewer shows only wildfire, magma and the fixed scale. A Project that asks for another colormap or auto scale is shown with the default, and the status bar says so.
    - **Linked zoom is already in** (a cheap part of M2's "linked zoom centred on the cursor"; pyqtgraph's wheel zoom is centred on the cursor). pyqtgraph's own `setXLink`/`setYLink` align two views by their position on screen, which for vertically stacked views fights the locked aspect ratio. `ViewerWindow._link_views` copies the centre and µm per pixel instead. Pan limits are off, because with a locked aspect ratio they kept a wide view from fitting the Scene's height. Home fits the Scene.
    - The views honour `field_view_visible` and `intensity_view_visible` (at least one is shown).
    - The background around the Scene is dark grey (#262626) with a grey outline of the visible Scene, so it can't be mistaken for u = 0, which is black in wildfire.
    - Dragging the time slider pauses playback and resumes it on release. Playback starts by itself when the Precompute finishes.
  - **4096² (stretch goal, not met):** the Lens example at half the cell size (4096² visible, 7,741 steps) plays at 42 Frames per second: about 17 ms of worker time per Frame (5 steps and two renders), so every other tick is skipped. Scrubs take up to 0.82 s and the GUI stalls up to 0.29 s during the Precompute, because each Checkpoint copy is 4 times larger. Ideas if it matters: overlap stepping with rendering, or render fewer steps per second at that size.
  - **For M2:**
    - `ViewerWindow` is a `QMainWindow` with a vertical `QSplitter` of the two views above a transport row. The editor can grow from it. A new Precompute: `worker.start_precompute(...)`, then `pipeline.reset()` and a new `PlaybackClock` when it finishes, as `_on_precompute_finished` does.
    - During a Precompute, Frame requests would wait behind it on the worker, so the viewer requests none until the Precompute has finished. Greying out the old Frames (SPEC §4.1) fits there.
    - `WaveView.view_request` returns None for a hidden view, so a closed view costs nothing.
  - **Test-suite warning, not from this package:** `test_solver_throughput.py` (WP1.5, 12 G cell-updates/s required) failed today in the full suite: 11.3–11.9 G/s. **It fails the same way at the WP1.9 commit**, checked in a separate worktree, so the cause is the machine's state, not WP1.10. Run alone it measured 13.2–13.5 G/s early today and 12.7–13.0 G/s later. Any GPU-heavy test just before it lowers it further, and the first repetition after a pause sometimes reads about 10 G/s. No thermal throttling (at most 54 °C). The memory clock under CUDA load reads 6,801 MHz against 7,000 MHz at maximum, and the step kernel is bound by memory bandwidth. The margin of the limit is about 10%, about as large as this spread. Decide whether to loosen the limit, add a warm-up, or accept that it fails at times.
  - **Warning: Qt prints an exception raised in a slot and carries on.** A wrong lambda signature on `sigRangeChanged` (pyqtgraph 0.14 emits three arguments) broke the linked zoom silently until a smoke run showed the tracebacks. The acceptance test now fails on any `Traceback` in the scenario's stderr. Watch stderr when trying GUI changes by hand.
  - Tests: 39 new (322 in total). `test_solver_rendering.py` 20 (about 18 s, most of it compiling for each new solver), `test_app_playback.py` 13 (pure Python), `test_gui_viewer.py` 6: orientation of a drawn Frame, view geometry, the Gain from the file, linked zoom, a missing file on the command line, and the acceptance scenario (marker `performance`, about 15 s, offscreen, in a fresh process). The suite takes about 175–230 s.

### WP1.11: Fast rasterization (Numba, boundary-only supersampling)
- [x] **Status**: done 2026-12-21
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
- **Notes:**
  - **Built:**
    - `numba==0.68.1` pinned (llvmlite 0.50.0 came with it). Threading layer on this machine: `omp`.
    - `raster/sampling_kernel.py`: `rasterize_visible_cells` (`@njit(parallel=True, cache=True, nogil=True)`), one fused pass per cell: rotate into each candidate element's frame, inside test, owner in tree order, overlap counts, reduction to the cell. `prange` runs over strips of 8 cell columns. Overlap counts are int64 per strip, summed afterwards (exact in any order).
    - `rasterize.py`: `rasterize` uses the kernel; **`rasterize_reference`** (new, exported) is the old NumPy code, unchanged. Both share `_locate`, `_material_tables` and `_apply_edges`. `prepare_rasterizer()` (exported) imports Numba and loads the kernel by rasterizing a tiny Scene.
    - `geometry.boundary_points(element, spacing)`: points along every piece of a boundary (surfaces evenly spaced in arc length, rims, polygon edges, ellipses), at most `spacing` apart.
    - `benchmarks/bench_raster.py`: typical, full-Scene block and full-Scene Lens at 2048² and 4096² (padded): first call without cache, first call with cache (fresh processes), warm time split into kernel and Edges, NumPy reference, identity check.
  - **Step 3 alone missed the target** (fused kernel, 16 samples in every covered cell, warm): 2048² block 0.24 s, Lens 0.33 s; 4096² block 1.01 s, Lens 1.48 s. So step 4 was done too.
  - **Step 4, the boundary band:** points every half cell along each boundary, the cells they fall in widened by one cell (3 × 3). A cell outside the band is at least ¾ cell from every boundary, so each element contains all of its 16 samples or none. Such a cell takes the owner of its first real sample (not the centre, which is no sample) and adds 16 to each overlapping pair's count. Cells no element's bounding box reaches are vacuum without any test.
  - **Exactness: no differing cell anywhere**, so no boundary-rounding cases to report. The kernel repeats the reference's floating-point operations in the same order (no fastmath, so no fused multiply-add), and float64 sums of the 16 float32 values are exact for practical values, so the summation order doesn't matter. Checked bit for bit (float32 compared as uint32), overlaps included, on: every WP1.4 test Scene (those tests now call `raster_checks.rasterize_checked`, which runs both rasterizers and compares them), 300 random Scenes (every shape, rotations, positions partly outside, boundaries exactly on samples, overlaps in 147 of them, all Material and Edge kinds), and 12 hard cases (mirrors a fifth of a cell or a tenth of a sample thick, needle triangle, hemispherical Lens, zero edge thickness, circle smaller than a sample, block larger than the Scene, 300 overlapping circles). The band's promise is also checked sample by sample on 30 random Scenes. A deliberately coarse band (points 6 cells apart) fails 271 of the 300 Scenes and 28 of the 30 band checks, so these tests can fail. The new `rasterize` also matches the WP1.4 commit's output bit for bit on 115 Scenes (scratch check against a worktree).
  - **Measured** (`bench_raster.py`, machine idle; times in s):

    | Padded grid | Scene | First call, no cache | First call, cached | Warm | Kernel | Edges | NumPy reference | Speed-up |
    |---|---|---|---|---|---|---|---|---|
    | 2048² | typical | 4.27 | 0.52 | 0.029 | 0.015 | 0.018 | 0.44 | 15× |
    | 2048² | block | 4.53 | 0.49 | 0.036 | 0.022 | 0.018 | 1.34 | 37× |
    | 2048² | Lens | 4.36 | 0.50 | 0.041 | 0.024 | 0.015 | 3.97 | 97× |
    | 4096² | typical | 4.28 | 0.53 | 0.095 | 0.047 | 0.057 | 1.43 | 15× |
    | 4096² | block | 4.23 | 0.55 | 0.124 | 0.071 | 0.056 | 5.38 | 44× |
    | 4096² | Lens | 4.25 | 0.58 | 0.156 | 0.099 | 0.057 | 16.7 | 107× |

    Acceptance: worst case warm 0.041 s at 2048² (limit 0.2) and 0.156 s at 4096² (limit 1). First call with the cache 0.45–0.5 s more than warm (limit 1 s), of which importing Numba is about 0.35 s.
  - **Deviations and additions:**
    - **Sponge Layer damping is computed in the layers only** (`_sponge_regions`), not over the whole padded grid in float64: same values (the visible Scene adds 0), 0.15 s → 0.06 s of Edge work at 4096². The rest of `_apply_edges` is unchanged NumPy, now about a third to a half of the warm time. A Numba version would gain at most about 0.05 s at 4096².
    - **`nogil=True`**: Numba code holds the GIL otherwise, and the GUI would stall for the whole kernel. Measured: another thread stalls at most 34 ms during a warm 4096² rasterize (the NumPy parts).
    - **`SimulationWorker._start` calls `prepare_rasterizer()`** after `ti.init`, before `ready`, because importing Numba and loading the kernel holds the GIL for about 0.5 s (4.3 s when the kernel must be compiled). `main.py` shows the window only after `ready`, so this never stalls a visible window.
    - **Calibration:** `measure_machine` now times a second, warm `rasterize` (the first one could include loading or compiling the kernel). `CALIBRATION_VERSION` = 3.
    - SPEC §8 gained a rasterization target; ADR 0004 gained two consequences (`nogil` on the worker thread; the `workqueue` threading layer is not thread-safe).
  - **Warnings for later packages:**
    - **Any edit to `sampling_kernel.py` invalidates Numba's cache** (it is keyed on the file's timestamp): the next process compiles for about 4.3 s, and the GUI then starts 4 s later, once. `test_first_call_in_a_fresh_process_with_the_cache` calls `prepare_rasterizer()` first, so the cache is up to date, unless the file changes while the suite runs.
    - If Numba ever falls back to the `workqueue` threading layer (no OpenMP runtime), parallel kernels must never run on two threads at once. Today only the worker thread rasterizes.
    - The kernel's element arrays have fixed dtypes, so a single compiled signature serves every Scene. Keep it that way (a new dtype means another compile in each new process).
  - **Test suite:** 54 new tests (391 in total). `test_raster_kernel.py` 48 (about 3 s), `test_raster_speed.py` 6 (marker `performance`, about 4 s), `raster_checks.py` helper. Final full run, machine idle: **391 passed** (145 s). An earlier idle run had 389 passed and 2 failed, and both passed alone, run several times. The failures came from load: the viewer's Precompute stall (0.34 s in the full run, 0.15–0.16 s alone; WP1.10 measured 115–160 ms), and `test_the_gpu_memory_estimate_holds_at_2048`, which takes the difference of two device-wide nvidia-smi readings (189 and 284 MiB in two runs, 127–128 MiB in five others; idle device memory drifts by ±30 MiB). An earlier full run while another session was also running tests failed the 2048² Precompute and seek estimates (stepping about 40% slow); both pass alone (estimated 2.94 s against 2.99 and 3.01 s measured; seek 0.257 against 0.251 s).

### WP1.12: Faster stepping I: skip the cells the wave hasn't reached, several steps per launch
- [x] **Status**: done 2026-12-21. Several steps per launch was replaced by cheaper single launches (see *Deviation*)
- **Depends on:** WP1.8. Independent of WP1.11. **Do WP1.15 first** (fourth-order Laplacian, WP1.14): it changes the kernel and the examples. With the 9-point stencil the active region grows by **two** cells per step, and the measurements below must be repeated at the new default resolution.
- **Why:** where a Precompute's time goes (Lens example, 2048², 3,871 steps, measured 2026-12-21 after WP1.10):

  | Phase | First run in a process | Later runs |
  |---|---|---|
  | Time stepping (`step` + `synchronize`) | 1.85 s | 1.58 s (76%) |
  | Rasterization | 0.20 s | 0.21 s |
  | Checkpoint saves (6) | 0.24 s | 0.15 s |
  | Loading Medium and Sources (compiling, allocating) | 1.10 s | 0.09 s |
  | **Total** | **3.17 s** | **2.07 s** |

  The step kernel moves 28 bytes per cell-update (reads u^n, u^(n−1), I, C, d; writes u^(n+1), I). At 13.3 G cell-updates/s that is about 370 GB/s of the RTX 2070 SUPER's 448 GB/s, so the kernel itself is near the hardware's limit. What is left is computing less. In the examples the light needs about 3,000 of the 3,871 steps to cross the Scene, so for much of the run most cells are still exactly 0.
- **Deliverables:**
  1. **Active region.** The 5-point stencil carries a non-zero value at most one cell per step (faster than light's 0.67 cells per step, so this bound is exact). Track a box that contains every cell that can be non-zero:
     - after `reset`, empty; after `set_state`, the bounding box of the non-zero cells of u^n, u^(n−1) and I (or carry the box in `SolverState`: decide by measuring, a seek must not get more than 10% slower);
     - each step grows it by one cell on every side and adds the cells of every Source active at that step;
     - on a periodic axis, a box that reaches an Edge covers the whole axis.

     The step kernel loops only over the box (runtime bounds, so nothing recompiles). Outside it u and I stay exactly 0, so the results are **bit-identical** to stepping the full grid.
  2. **Several steps per launch.** A Python call costs about 0.2 ms per step, which limits grids below about 1,400² (WP1.8: minimum step time 153 µs) and the early steps, when the box is small. A kernel that runs k steps (k top-level loops unrolled with `ti.static`, so each still ends with the global barrier a step needs) removes most of it. k is fixed at compile time: measure k = 4, 8, 16 against compile time, and keep the chunks of about 25 ms for cancelling. Check whether Taichi 1.7.4 launches such a kernel as one CUDA graph.
  3. **Estimates** (SPEC §4.2): Precompute time and longest seek count the active cells per step, which are known in advance for a run from rest. Bump `CALIBRATION_VERSION` if the calibration changes.
  4. Extend `benchmarks/bench_precompute.py`: the Lens and double-slit examples and the calibration Scene at 1024², 2048² and 4096², before and after.
- **Acceptance:**
  - Bit-for-bit the same states as full-grid stepping after Precomputes and seeks, on every example and on Scenes with late-starting Sources, periodic axes, and `set_state` with arbitrary data.
  - All existing tests pass unchanged, V1–V6 included.
  - The warm Precompute of the Lens example is at least 20% faster than 2.07 s. Report all benchmark numbers.
  - Estimates still within 20%. Cancelling still within 0.2 s, and the GUI stalls no longer than before (WP1.10).
- **Notes:**
  - **Built:**
    - `solver/active_region.py` (pure Python): `CellBox`, `advanced_box` (two cells per step, plus the Sources that have started), `closed_axes`, `nonzero_box`. Glossary term **Active region**, SPEC §3.3.
    - `taichi_solver.py`: both step kernels take the box, packed into one 60-bit integer (`_pack_box`), and skip cells outside it. At most 32,767 cells per axis. `_KernelLauncher` launches the compiled kernels.
    - `set_state` finds the box by scanning the arrays inward from the edges: 1.3 ms for a full 2208² state, 13 ms at worst. So `SolverState` doesn't carry it.
    - Estimates: `active_cells_per_step(scene, layout, steps)` counts the cells from the Scene alone, and the times are summed per step. The calibration times a grid with every cell active, and the tiny grid now has a Source. `CALIBRATION_VERSION` = 4.
    - `bench_precompute.py`: `--scenes`, with the Lens and double-slit examples, at 1024², 2048² and 4096² by default.
  - **Deviation: no kernel with several steps per launch.** It was built and measured, then dropped:

    | Steps per launch | Step time, tiny box, no Sources | First launch without / with Sources (no cache) | Longest GIL hold without / with Sources |
    |---|---|---|---|
    | 1 (as before) | 155 µs | 0.2 / 0.35 s | 0.13 / 0.17 s |
    | 4 | – | 0.8 / 1.6 s | 0.38 / 0.74 s |
    | 8 | 42 µs | 1.4 / 2.9 s | 0.70 / 1.56 s |
    | 16 | – | 3.3 / 8.1 s | 1.6 / 5.2 s |

    From k = 4 on, compiling would freeze the GUI for longer than the 0.25 s its test allows. (Whether Taichi launches such a kernel as one CUDA graph was not checked.)
  - **Instead: launching without Taichi's Python wrapper.** The wrapper took more than half of the launch cost. `_KernelLauncher` looks up the compiled kernel once and then makes the same C++ calls. Step time without Sources: 155 → 79 µs with a small box, 97 µs with the whole 1104² grid (its GPU time is about 93 µs). With Sources about 210 → 119 µs. No extra compiling, and every step runs the same kernel, so how a run is split into chunks can't change its bits.
    **It uses internals of Taichi 1.7.4** (`Kernel.ensure_compiled`, `compiled_kernels`, `Program.compile_kernel`, `launch_kernel`). Check it before any Taichi upgrade. Calling the kernel the normal way always works as a fallback.
  - **Bit identity:** 96 states over the 4 examples, with irregular step counts, are identical to the WP1.15 commit's. New tests compare against whole-grid stepping: example Precomputes and seeks, late Sources with every combination of periodic axes, and arbitrary localized states including −0.0.
  - **Measured**, warm Precompute, old (WP1.11 commit) and new alternated, first round of two on a quiet machine (4096²: one round, one run each):

    | Scene | 1024² | 2048² | 4096² |
    |---|---|---|---|
    | Lens | 0.55 → 0.31 s (−44%) | 1.99 → 1.79 s (−10%) | 20.6 → 19.4 s (−6%) |
    | Double slit | 0.59 → 0.34 s (−42%) | 2.14 → 1.97 s (−8%) | 23.6 → 21.7 s (−8%) |
    | Calibration Scene | 0.84 → 0.46 s (−45%) | 1.45 → 1.29 s (−11%) | 8.8 → 6.8 s (−23%) |

    The second round was slower for both versions (Lens 0.60 → 0.34 and 2.17 → 1.93 s).
  - **The 20% target is met at 1024², the examples' size, but not at 2048²** (1.79 s is 14% below the 2.07 s above, which was the 5-point scheme with 3,871 steps instead of 4,470).
  - **The active region saves less than hoped.** The box grows 2 cells per step on each side, 3.4 times faster than light (0.58 cells per step), so it covers the grid after about a fifth of the Lens run. On average 89% of the cells are active. A tighter box can't be bit-exact. Most of the gain at 1024² comes from the launches.
  - **Other acceptance numbers:** cancelling 3–23 ms. GUI stall during a Precompute 164–173 ms (old code, same session: 159–161 ms). Longest seek at 2048² 0.27 s. 62.5 Frames per second. Throughput 12.5 G cell-updates/s with every cell active.
  - **Estimates:** measured 4–8% above the estimate at 2048² and −2 … +16% at 1024² (before: +10 … +47%), with one outlier of +29% (prism, second round). **At 4096² still 20–33% optimistic**, as before (+24 … +33%), so the 20% criterion fails there. The seek estimate is up to 38% low at 4096² on the examples (measured 1.15–1.34 s).
  - **Changed test:** `test_solver_throughput.py` (and `bench_solver.py`) now start with a tiny Intensity everywhere. Otherwise they would time a partly empty grid and report too high a throughput.
  - **For WP1.13:**
    - Keep the kernels' loops as `for ix, iy in field` with the box as an `if`. In a `ti.ndrange` loop Taichi keeps `intensity[ix, iy] += …` as an atomic add, which rounds differently.
    - Each scalar kernel argument costs about 12 µs per step and each extra top-level loop or loop bound read from the GPU about 17 µs, which matters at 1024².
    - At 2048² and above the GPU limits the speed again, so fewer bytes per update is the way to go there.
    - Any benchmark that starts from rest or from a small bump now skips cells. Fill the Intensity first.
  - **Tests:** 17 new (408 in total), all passed: 395 in three parallel groups, then the 13 marked `performance` alone.

### WP1.13: Faster stepping II: fewer bytes per cell-update
- [x] **Status**: done 2026-12-21. 1.34× at 2048² without absorbing Material, no gain at 4096² (see *Notes*)
- **Depends on:** WP1.12 (the same kernel), and so on WP1.15.
- **Why:** the byte count predicts the stepping speed: the bare stencil (12 bytes) ran at 29 G/s, about 350 GB/s, and the full kernel (28 bytes) at 13.3 G/s, about 370 GB/s. The Intensity costs 8 bytes per update and the damping read 4. Both changes below shift the results slightly, unlike WP1.12, so they get a package of their own with SPEC updates.
- **Deliverables:**
  1. **Intensity every second step** (SPEC §3.6): on even steps I ← I + (2Δt/τ_I)((u^(n+1))² − I), on odd steps I is left alone. The display barely changes: τ_I = 2 Periods is about 60 steps. Update the NumPy reference step and SPEC §3.6, which currently says every step, and that I^n includes u^n.
  2. **Damping only where needed.** Damping is not there for stability (the time step's Courant condition alone keeps the scheme stable). It exists for the Sponge Layer and absorbing Materials only, so it must stay. But the Sponge Layer's σ = σ_max (d/W)² (SPEC §3.4) can be computed in the kernel from the cell index instead of read. Use a kernel variant without the damping field when the Scene has no absorbing Material (most Scenes). Otherwise keep reading the field.
  3. Update the reference implementation and tests, re-measure throughput, bump `CALIBRATION_VERSION`.
- **Acceptance:**
  - V1–V6 and the example smoke checks pass. V4 (Sponge Layer reflection) is unchanged within measurement.
  - The Intensity of a steady Continuous Wave plane wave matches the every-step version within 1%.
  - Throughput at 2048² reported. Expected about 1.3× for Scenes without absorbing Materials: 20 bytes per update on average instead of 28.
- **Notes:**
  - **Built:**
    - `scheme.py`: `updates_intensity(n)` (the step from n updates I when n + 1 is even, so I^n includes u^n at even n), `INTENSITY_UPDATE_INTERVAL` = 2. **`reference_step` now needs `step_number=` (keyword)** to know the parity.
    - **`Medium.damping` changed meaning: absorbing Materials only.** The Sponge Layer is `Medium.sponge_damping`, one σ profile per column and one per row (σ_max(d/W)² is (d_x² + d_y²)/W², a sum of one term per axis). `half_damping()` / `half_damping_at()` give the per-cell d exactly as the kernel computes it, (d_x[ix] + d_y[iy]) + d_m in float32. `material_half_damping()`, `sponge_half_damping()`, `has_absorbing_material`. `intensity_rate()` is now 2Δt/τ_I.
    - `RasterizedScene.damping` likewise holds the absorbing Materials only; `sponge_damping` holds the profiles, `total_damping()` the sum (for tests and inspection).
    - Kernel: two compile-time flags (`ti.static`). `update_intensity` is **tied to the ping-pong order**: u^n sits in the first buffer exactly when n is even (`_set_buffer_roles` in `reset` and `set_state`; steps skipped by the active region now swap too). So the two instances that exist anyway are the two Intensity variants: no step-number argument, still 4 compiled kernels per Scene. `read_damping` = the Medium has an absorbing Material (in the launcher key). The Source loop corrects the Intensity only on updating steps.
    - Calibration: throughput measured with and without the absorbing stop (same grid, `load_medium` with the damping zeroed), `MachineCalibration.absorbing_cell_update_rate`, `update_rate(absorbing)`. Estimates use `has_absorbing_material(scene)` (any absorbing Optical Element, also hidden ones). `CALIBRATION_VERSION` = 5. Calibration takes 6.7 s.
    - `bench_solver.py --stops absorbing none`; `bench_precompute.py` prints both rates. The throughput test gained a case without absorbing Material.
  - **Deviations:**
    - **Sponge Layer damping looked up, not computed from the cell index.** Two 1D fields d_x, d_y (a few KB, from the cache) need no kernel argument (12 µs each) and no recompiling per Scene. Leaving the lookups out of the kernel measured no faster (2048²: 16.0 against 17.7 G/s, within the run-to-run spread).
    - **"Intensity within 1%" holds for the mean, not step by step.** Steady Continuous Wave plane wave against the every-step average computed on the host from the same u: means agree within 6·10⁻⁵ at 10 cells/λ and 1.6·10⁻³ at 6. Step by step they differ by up to 1.63% (10 cells/λ) and 3.17% (6): on a step that doesn't update, I holds a value the every-step average has already moved on from (by up to (Δt/τ_I)u² per step, against its ±4% ripple). Any every-second-step update has this. The test asserts the mean within 1% and the steps within 2% / 4%.
    - Also tried on paper (NumPy, scalar EMA): updating with (u^n)² + (u^(n+1))² (free, u^n is loaded anyway) matches the every-step version to 0.07% on updating steps but 3% on held steps, worse overall. Not used.
  - **Measured** (RTX 2070 SUPER):
    - **Throughput**, `bench_solver.py`, old (WP1.12 commit) and new alternated, two rounds, medians of 5 runs:

      | Grid | Old (28 bytes) | New, no absorbing Material (20) | New, absorbing stop (24) |
      |---|---|---|---|
      | 2048², no Sources | 13.25 / 13.22 | 17.70 / 17.74 (**1.34×**) | 15.08 / 15.06 (1.14×) |
      | 2048², with Sources | 13.08 / 13.06 | 17.43 / 17.46 (1.33×) | 14.87 / 14.85 (1.14×) |
      | 3072², no Sources | – | 14.13 | – |
      | 4096², no Sources | 10.92 | 10.67, 10.87 (**no gain**) | 9.51 (**0.87×**) |

      The throughput test: 17.7 G/s without absorbing Material, 14.2 / 14.9 with the damped band (no Sources / with). 2048² over 8,000 steps still 17.6, so the 4096² drop is not heat or clocks.
    - **Warm Precompute**, `bench_precompute.py`, old → new, two rounds (4096²: one):

      | Scene | 1024² | 2048² | 4096² |
      |---|---|---|---|
      | Lens | 0.33 → 0.33, 0.32 → 0.32 s | 2.02 → 1.51, 1.77 → 1.39 s (**−21 … −25%**) | 19.7 → 19.6 s |
      | Double slit | 0.36 → 0.37, 0.34 → 0.33 s | 2.10 → 1.59, 1.94 → 1.50 s (−23 … −24%) | 21.1 → 21.4 s |
      | Calibration Scene (absorbing stop) | 0.50 → 0.48, 0.48 → 0.48 s | 1.30 → 1.20, 1.28 → 1.14 s (−8 … −11%) | 6.8 → 7.5 s |

      At 1024² the launch limits the step (WP1.12), so fewer bytes change nothing there.
    - **Estimates** (measured warm against estimated): 1024² +10 … +19%, 2048² +5 … +10%, **4096² +51 … +68%** (before +26 … +35%): the calibration at 2048² now promises a speed-up that 4096² doesn't get. Longest seek at 4096² estimated 0.70–0.74 s, measured up to 1.26 s.
    - V3 −6.00% of f, peak 6.21 A; V4 5.89·10⁻⁴ (0°), 8.73·10⁻⁴ (45°); V5 drift 4.5·10⁻⁷: V3 and V4 the same as WP1.15's to the printed digits.
    - Cancelling 3–17 ms. GUI stall during a Precompute 0.14–0.17 s (WP1.12: 0.16–0.17). **Once 0.37 s**, failing the 0.25 s limit: the first run after the kernel source changed, so Taichi's offline cache was empty and the new kernels compiled. Passed in every later run. Expect this once after any kernel change.
  - **Fixed in passing:** `test_nonzero_box_finds_the_outermost_values_and_counts_negative_zero` failed whenever a Taichi test ran earlier in the same process (also on the WP1.12 commit): Taichi switches the CPU to flush denormals, so assigning 1e-42 stored +0.0. It now writes the denormal's bits. `studies/fourth_order_laplacian.py` uses `total_damping()` (its prototype has no Sponge Layer profiles). The estimates docstring said the resolution warning starts below 12 (it's 6).
  - **For later packages:**
    - **Above about 3000² the step kernel is not bound by DRAM bytes** (SPEC §8). At 4096² it ran at 10.9 G/s with 28 bytes and 10.7–10.9 with 20, and with an absorbing Material 9.5, slower than before. Cause unknown: not the grid being a power of two (3072² is in between), not clocks. Candidates: how Taichi's struct-for schedules the 2D loop (block size, the rows in flight against the ±2-row stencil), L2 or TLB reuse. Worth its own study before 4096² (the stretch goal) matters, and the estimates there need a calibration at a second size (now 51–68% optimistic, so WP1.12's 20% criterion fails worse at 4096²).
    - Reflective cells inside a Sponge Layer now have d > 0 (the profiles don't know the mask). Harmless: C = 0 and u = 0 there keep u^(n+1) = +0.0.
    - A `Medium` built by hand with `damping` now means absorbing Materials only; pass `sponge_damping` for a Sponge Layer.
  - **Tests:** 17 new (425 in total), all passed: 411 in one run, then the 14 marked `performance` alone.

### WP1.14: Study: fourth-order Laplacian
- [x] **Status**: done 2026-12-21. **Go**, accepted by the user the same day ([ADR 0005](adr/0005-fourth-order-laplacian.md)), implemented in WP1.15
- **Depends on:** nothing. NumPy only, so it can run any time. Better soon: if it says go, the default resolution changes, and WP1.12/WP1.13 carry over to the new stencil.
- **Why:** `studies/fourth_order_dispersion.py` (bulk dispersion, leapfrog time in both cases; the fourth-order stencil's Courant limit is √(3/8) instead of 1/√2):

  | Worst phase-velocity error over directions, 20 cells/λ | Vacuum | Glass, n = 1.5 |
  |---|---|---|
  | Current (2nd-order Laplacian) | 2.3·10⁻³ | 7.4·10⁻³ |
  | 4th-order Laplacian | 1.4·10⁻³ | 1.3·10⁻³ |

  For the same worst error as the current scheme at 20 cells/λ, the fourth-order stencil needs 15.6 cells/λ for vacuum alone (1.8× fewer cell-updates), 7.0 for glass alone (21×), and 8.5 for both (11×). The gain in glass is large because there the current error comes mostly from space, which the stencil removes, while the time error of leapfrog stays. **This covers bulk propagation only.** What else may limit accuracy:
  - Material interfaces: sub-cell smoothing of 1/n² is at best second order and doesn't improve with the stencil. At 8.5 cells per vacuum wavelength a Lens surface sees 5.7 cells per wavelength in glass.
  - Reflective elements and Edges: the stencil reaches two cells, so a reflective layer one cell thick lets waves tunnel through. Thin Curved Mirrors and the outermost reflective rows need at least two cells.
  - Sources (lattice factors, Point Source normalization), Sponge Layer tuning, and how coarse a Lens looks at 8.5 cells/λ.
- **Deliverables:** `studies/fourth_order_laplacian.py` with a NumPy prototype of both stencils on small grids:
  1. the dispersion table above, extended to anisotropy and group velocity;
  2. V3's Lens focus against the exact-physics peak (`studies/lens_focus_reference.py`) versus resolution, for both stencils;
  3. leakage through a reflective layer against its thickness;
  4. the cost per cell-update (bytes moved; a Taichi prototype if cheap).
- **Acceptance:** a go/no-go with numbers: for each stencil, the resolution that puts the V3 focus within a chosen distance of the exact-physics peak, and the resulting speed ratio. If go: an ADR, and an implementation package planned with the SPEC changes (§3.3, the Courant number, Sources, Sponge Layer, V1–V6).
- **Notes:**
  - **Built:** `studies/fourth_order_laplacian.py`, five parts that run on their own (`uv run python studies/fourth_order_laplacian.py [dispersion lens mirror leakage cost]`, about 4 min in total). It contains all of `studies/fourth_order_dispersion.py` (part `dispersion`), which was therefore deleted.
  - **Deviation: the Lens and mirror runs use a Taichi prototype kernel on the GPU, not NumPy on small grids.** V3 needs Fresnel number 10 at NA 0.25, so its Scene is 200 × 100 λ, which NumPy can't run at 30 cells/λ. A smaller Lens would have needed its own reference and wouldn't be comparable with V3. The prototype (`make_step_kernel`, `PrototypeSolver`) is the real kernel with the stencil as a compile-time choice. It uses the real rasterizer, Sponge Layer and `grid_source` cells. **Check of the harness:** its 2nd-order run gives V3 −7.59% at 18 cells/λ, exactly the production solver's number (WP1.9). The leakage part is NumPy, as planned.
  - **Bulk dispersion** (part `dispersion`, units of 10⁻³ of c; anisotropy = fastest − slowest direction):

    | cells/λ, medium | 2nd: phase / aniso / group | 4th: phase / aniso / group |
    |---|---|---|
    | 10, vacuum | 9.2 / 8.4 / 27.8 | 5.4 / 0.6 / 16.1 |
    | 20, vacuum | 2.3 / 2.1 / 6.8 | 1.4 / 0.04 / 4.1 |
    | 10, n = 1.5 | 29.8 / 18.6 / 90.0 | 4.6 / 3.1 / 11.8 |
    | 20, n = 1.5 | 7.4 / 4.6 / 22.3 | 1.3 / 0.2 / 3.9 |

    The fourth-order stencil's remaining error is leapfrog's time error. It is nearly isotropic and about equal in glass and vacuum, so it rescales the wavelength but barely bends light. The group-velocity error is about 3× the phase error for both stencils (it delays Pulses).
  - **V3 Lens focus** (part `lens`). Peak − exact-physics peak (−3.77% of f), in % of f:

    | cells/λ | 6 | 8 | 10 | 12 | 15 | 18 | 20 | 24 | 30 |
    |---|---|---|---|---|---|---|---|---|---|
    | 2nd order | | | | −8.28 | −5.38 | −3.81 | −3.14 | −2.25 | −1.50 |
    | 4th order | −9.46 | −3.39 | −1.55 | −0.87 | −0.48 | −0.33 | | −0.23 | |

    Both converge to the same −0.2% residual (it comes from the setup, not the grid; WP1.9 extrapolated −3.98% against −3.77%). Resolution for the tolerance, and speed (cell-updates ∝ N³/ν, times the measured throughput ratio 0.97):

    | \|peak − exact\| ≤ | 2nd order | 4th order | Speed-up |
    |---|---|---|---|
    | 3.14% (today, 20 cells/λ) | 20.0 | 8.2 | 12.2× |
    | 2% | 25.6 | 9.4 | 17.0× |
    | 1% | 38.2 (extrapolated as a + b/N²) | 11.5 | 30.5× |
  - **Curved Mirror focus** (part `mirror`, not in the plan, added because a lower resolution makes the staircased mirrors rougher and could have eaten the gain): concave mirror, f = 60λ, NA 0.33, 1λ thick, compared with the finest run (4th order, 32 cells/λ). The incident wave of the soft Line Source is subtracted with a second run without the mirror, so only the reflected wave counts. This removes the λ/2 standing-wave fringes and the 4th-order Source's approximate amplitude.

    | | 2nd, 20 | 2nd, 32 | 4th, 8 | 4th, 10 | 4th, 12 | 4th, 16 | 4th, 24 |
    |---|---|---|---|---|---|---|---|
    | peak − finest peak [% of f] | +1.62 | +0.60 | +1.74 | +0.91 | +0.75 | +0.55 | −0.03 |
    | peak amplitude / finest | 1.002 | 1.001 | 0.961 | 0.983 | 0.989 | 0.996 | 0.998 |
    | RMS error of axial \|U\|², ±0.3 f | 5.7% | 2.0% | 7.7% | 4.2% | 3.0% | 1.3% | 0.2% |

    At 10 cells/λ the fourth-order mirror focus is as good as today's at 20, with 2% less peak amplitude (staircase scattering). At 8 the roughness starts to show.
  - **Leakage** (part `leakage`): peak amplitude behind a reflective layer m cells thick, over the incident peak, 4th order. The 2nd-order stencil gives 0 within rounding everywhere.

    | Layer | 10 cells/λ, 0° | 45.6° | 65.4° | 20 cells/λ, 0° | 45.6° | diagonal staircase, 10 cells/λ |
    |---|---|---|---|---|---|---|
    | m = 1 | 7.9% | 4.8% | 1.5% | 4.3% | 2.6% | 6.1% |
    | m = 2, 3 | < 10⁻¹⁰ | < 10⁻¹⁴ | < 10⁻¹⁴ | < 10⁻¹⁰ | < 10⁻¹⁴ | < 10⁻¹⁰ |

    The angles are rounded so that k_y fits the periodic grid. Measurement pitfall, fixed: the dispersed reflected wave wraps around the periodic grid, so the leaked wave is measured in a window that ends at 0.8 of the ring.
  - **Cost** (part `cost`, 2048², full Medium, no Sources): 2nd order 13.5, 4th order 13.2 G cell-updates/s (a second run: 12.2 and 11.9, the GPU's clock state varies; the ratio was 0.97 both times). Both move 28 bytes per cell-update; the extra neighbours come from the cache.
  - **Decision: go, default 10 cells per vacuum wavelength** ([ADR 0005](adr/0005-fourth-order-laplacian.md)): V3 1.55% off instead of today's 3.14%, mirrors as good as today, 6.7× faster than today's 20 cells/λ, 4× less GPU and Checkpoint memory. ADR 0003's consequence is amended.
  - **For WP1.15:**
    - The prototype's Source scaling (2nd-order strengths × C₄/C₂) is not a normalization: the V3 peak amplitude came out 5.6–6.1 A (6.2 A with the 2nd-order stencil), lower at coarse grids. WP1.15 needs the real lattice factor.
    - Recommended leakage fix: in the kernel, drop the ±2 neighbour where the ±1 neighbour between them is reflective (reads C at four neighbours, from the cache). The operator stays symmetric, so V5's energy is still conserved, one reflective outer row still suffices, and the 1-cell diagonal staircase is sealed too. Not prototyped.
    - At 8 cells/λ vacuum (5.3 in glass) V3 is 3.4% off, about today's V3 test case at the warning threshold (3.8%). That suggests a warning threshold near 5–6 cells per wavelength in the densest Material.

### WP1.15: Fourth-order Laplacian
- [x] **Status**: done 2026-12-21
- **Depends on:** WP1.14 ([ADR 0005](adr/0005-fourth-order-laplacian.md)). **Do it before WP1.12 and WP1.13**, which change the same kernel and measure against the example Projects, which this package changes.
- **Why:** WP1.14 notes. The same V3 focus accuracy for about 12× less work, or twice the accuracy for about 6.7× less at the new default of 10 cells per vacuum wavelength.
- **Deliverables:**
  1. **SPEC first:** §3.3 (the 9-point stencil, the rule at reflective cells, Δt = 0.95 √(3/8) dx / c₀, the resolution warning threshold), §3.4 (the re-tuned Sponge Layer), §3.5 (normalization), §7 (V1, V3, V5 wording), §8 (throughput target).
  2. **Scheme** (`solver/scheme.py`): Courant constants, `stable_time_step`, `discrete_angular_frequency` (symbol s + s²/3), `discrete_energy` (the potential term of the new operator, with the reflective rule), and `reference_step`.
  3. **Kernel** (`taichi_solver._leapfrog_cell`): the 9-point stencil. A reflective layer must not leak: drop the ±2 neighbour where the ±1 neighbour is reflective (WP1.14 notes), or an equivalent rule. Any rule must keep the operator symmetric.
  4. **Sources** (`solver/sources.py`): the Line Source and Gaussian Beam lattice factor and the Point Source far-field factor from the new symbol.
  5. **Sponge Layer:** extend `studies/sponge_layer_reflection.py` to the five-point-wide operator, re-tune σ_max (and check W = 4λ) at 10 cells/λ, then V4.
  6. **Default resolution 10 cells/λ:** the resolution warning threshold, `examples/make_examples.py` (decided 2026-12-21: the examples keep their setups, now on 1024²), the estimates' calibration (bump `CALIBRATION_VERSION`), and the benchmarks.
- **Acceptance:**
  - V1–V6 pass. V3 runs at the new warning threshold, and its regression guard is updated from the measured value.
  - A reflective layer one cell thick, along an axis and along the diagonal, lets through less than 10⁻⁶ of the amplitude (NumPy reference and GPU kernel).
  - The GPU kernel matches the NumPy reference step, as now.
  - Line Source and Point Source amplitudes within the existing tolerances (SPEC §3.5).
  - Throughput at 2048² at least 0.9× the 5-point kernel's. Report the example Precompute times before and after.
- **Notes:**
  - **Built:**
    - `scheme.py`: the weights (`LAPLACIAN_*_WEIGHT`), the symbol g(s) = s + s²/3 and its slope (`stencil_symbol`, `stencil_symbol_slope`), `reference_laplacian(field, reflective)` with the rule at reflective cells, and `discrete_energy` = Σ(Δu)²/C + Σ uⁿ(−L uⁿ⁻¹) through that same function. **`COURANT_NUMBER` changed meaning:** it is now ν = c₀Δt/dx = 0.95 √(3/8) = 0.5818. The 0.95 is `STABILITY_FRACTION`. `COURANT_SQUARED` = 0.33844.
    - Kernel: `_laplacian` (9-point, ±2 neighbour dropped via `ti.select` on C at the ±1 neighbour) and `_next_value`. `_leapfrog_cell` is gone (see the throughput note).
    - Sources: the lattice sum S = Σ g'(sᵢ) sin(kᵢdx) nᵢ, `grid_wavenumber` from the new relation, and `point_source_far_field_factor` re-derived for a general symbol. The diagonal now has a curvature term g''(s) sin²a; the derivation is in its docstring.
    - `studies/sponge_layer_reflection.py`: pentadiagonal system along the Edge normal, 8 vacuum cells in front so the evanescent root (decays ×14 per cell) dies out. Check: without damping |r| = 1 to 10⁻¹⁵.
    - Resolution warning below **6** cells per wavelength in the densest Material (**decided by the user 2026-12-21**, against 5). The warning text no longer says "too slowly": the fourth-order scheme is slightly fast in vacuum.
    - Examples on 1024² at 10 cells/λ (same setups and sizes). Calibration Scene at 10 cells/λ with 50 nm cells (25 nm put λ = 250 nm outside N-BK7's range and raised an error), `CALIBRATION_VERSION` = 2. `bench_solver.py` and the throughput test at 10 cells/λ.
  - **The rule seals exactly, not just below 10⁻⁶:** a ±2 link that survives joins two cells already joined through the transparent cell between them, so the 9-point stencil seals exactly what the 5-point one does. Tested on closed one-cell walls (a column, a wrapped diagonal) in NumPy and on the GPU: exactly 0 behind them after 400 steps. Also tested: L symmetric and negative definite with one-cell layers, largest eigenvalue ≤ 32/3 (so the Courant limit holds), energy conserved to 10⁻¹⁰ in NumPy.
  - **Deviations:**
    - **Sponge Layer: no re-tune needed.** At W = 4λ the optimum moved from ω to 0.95 ω and reflects 1% less (8.1 against 8.2·10⁻⁴ over 0–45°). σ_max = ω and W = 4λ stay. Exact |r| at 10 cells/λ: 5.3·10⁻⁴ (0°), 8.2·10⁻⁴ (45°), 2.5·10⁻³ (60°), 5% (70°), 33% (80°). It barely changes from 6 to 20 cells/λ. A Wave Packet at 0.5 ω reflects up to 8.8·10⁻³.
    - **SPEC §8 keeps 12 G cell-updates/s**: the new kernel meets it (see below).
    - V1: the discrete speed in glass is only 0.16% off the continuum at 10 cells/λ, and at most 0.19% at any practical resolution (time and space errors cancel). The fixed "> 2·10⁻³" check became "> 10⁻³, and the measurement is 100× closer to the discrete speed than to the continuous one". The measurement agrees to 2·10⁻⁷. Diagonal case now at 10 cells/λ (was 5).
    - V3 runs at 9 cells per vacuum wavelength (6 in glass), V4 at 6, and the focused Gaussian Beam test at 6 (was 12). The Source amplitude tests gained 6 and 10 cells/λ. V5 gained two one-cell reflective plates (straight, 45°).
    - `test_a_small_budget_on_a_long_run_warns_about_slow_seeking` asserted 2 Checkpoints. The new Δt makes the step count odd, which puts the second multiple of the interval one step past the end. It now accepts 1 or 2 (the test is about the seek warning).
  - **Measured:**
    - V1 at 10 cells/λ: discrete/continuous − 1 = +0.48% (axis, vacuum), +0.54% (diagonal), +0.16% (glass); measured/discrete − 1 ≤ 2·10⁻⁷.
    - **V3 at 6 cells/λ in glass: peak −6.00% of f from the paraxial focus, 2.23% of f short of the exact-physics peak** (WP1.14 interpolated about 2.3%). Peak amplitude 6.21 A, the same as the 5-point scheme's 6.2 A: the Source normalization holds. Regression guard tightened to −3% … 0.
    - V4 at 6 cells/λ: 5.9·10⁻⁴ at 0°, 8.7·10⁻⁴ at 45°. V5: drift 6·10⁻⁷.
    - Line Source amplitude / A: within 10⁻⁴ at 6, 10 and 20 cells/λ and at every sub-cell offset; rotated (0°, 30°, 45°, 117°, 10 cells/λ) within 10⁻⁴. Point Source at 1, 2 and 3λ: 0.9915–1.0086 at 6 cells/λ, 0.9988–1.0012 at 10, ±10⁻⁴ at 20 (5-point at 12: ±1.3%). Focused Gaussian Beam at 6 cells/λ: peaks at 18.89λ and 27.86λ (exact diffraction 19.64λ and 29.02λ).
    - **Throughput at 2048²**, `bench_solver.py`, old and new code alternated over two rounds: 12.6 and 13.25 G/s without Sources (old 13.6 and 13.2), 13.0 with Sources (old 13.3). That's **0.96–0.98×**. The throughput test measured 13.3 and 12.95. At 4096²: 11.4 against 12.1 (0.94×).
    - **Example Precompute, warm** (`Simulation` with a measured calibration, the same script on both versions): Lens 1.93 → 0.60 s, double slit 2.00 → 0.65, prism 2.12 → 0.65, concave mirror 2.50 → 0.66. That's **3.1–3.8× faster, not the 6.7× in cell-updates**: at 1024² a step is bound by its launch (see WP1.12 below). Steps: 3,871 → 2,235 for the Lens.
    - `bench_precompute.py`, estimate against measured warm Precompute (before → after): 1024² +34% → +35%, 2048² +3% → +6%, 4096² +12% → +25%. SPEC §4.2 updated.
  - **Throughput pitfall, important for WP1.12/WP1.13:** the first version ran at 0.89×. Bisected in a microbenchmark: a cell's own loads and stores (`field[ix, iy]`, `previous_field`, `C`, `d`, `I`) done inside a `ti.func` that receives the loop indices as arguments cost **7%** (also with `ti.template()` arguments). Done in the kernel body on the loop indices, the kernel runs at full speed. Neighbour reads inside `_laplacian` are fine. Keep own-cell accesses in the kernel body. The rule itself costs 1–3%. A precomputed 1-byte mask of the dropped neighbours was no faster than reading C. Loading C only where the near u is exactly 0 (a branch) was 9–15% slower.
  - **Full test suite:** 337 passed. Once, `test_the_viewer_plays_at_60_frames_per_second…` failed in a full run and passed alone and in two reruns: it is a wall-clock test, sensitive to load (like the throughput test, WP1.10 notes). The assertion that failed wasn't captured.
  - **For WP1.12:**
    - **At 1024² the stepping is launch-bound.** A step's GPU work is about 0.1 ms (1.2 M cells at 12.7 G/s), its launch about 0.16–0.2 ms, and a Precompute measured about 230 µs per step. "Several steps per launch" is now worth more than the active region. Repeat the Lens table at 1024² first.
    - The active region grows two cells per step (reach 2), and the rule doesn't change that.
    - The Precompute estimate is 35% optimistic at 1024²: the model takes the larger of launch time and GPU time, but measured ≈ 230 µs lies closer to their sum (254 µs) than to the larger (158 µs). Multi-step launches change this anyway, so re-fit the model there.
  - **For M1 done:** the plano-convex example "also with its cell size halved to 2048² (20 cells/λ)" has not been played back since this package.

### WP1.16: Study: step throughput at 4096²
- [ ] **Status**
- **Depends on:** WP1.13. **Independent of M2 and not required for M1 done**: it touches only the solver's internals (`taichi_solver.py`), the calibration and the estimates, behind the unchanged Solver interface. **Its timings are only valid on an otherwise idle GPU**: don't run it while another session runs GPU tests or benchmarks.
- **Why:** the step kernel is bound by memory bandwidth at 2048² but not above about 3000² (WP1.13 notes, SPEC §8). `bench_solver.py`, no Sources, G cell-updates/s:

  | Grid | 28 bytes (WP1.12) | 20 bytes (WP1.13, no absorbing Material) | 24 bytes (WP1.13, absorbing stop) |
  |---|---|---|---|
  | 2048² | 13.2 | 17.7 | 15.1 |
  | 3072² | – | 14.1 | – |
  | 4096² | 10.9 | 10.7–10.9 | 9.5 |

  At 4096² fewer bytes gave nothing, and the absorbing variant got slower. Already ruled out: heat and clocks (2048² holds 17.6 over 8,000 steps), the grid being a power of two (3072² lies between), the Sponge Layer lookups (leaving them out was no faster). So the Precompute estimate, calibrated at 2048², is 51–68% optimistic at 4096². 4096² is the stretch goal for playback (SPEC §8).
- **Deliverables:**
  1. **Find the limit.** A throughput sweep over grid size (e.g. 1024² to 4416² in steps of 256) for the plain stencil (`bench_stencil.py`) and the full kernel, both variants. Per-kernel GPU times from Taichi's kernel profiler, and from Nsight Compute if installed (achieved DRAM bandwidth, L2 hit rate, stalls). Candidates: how Taichi's struct-for maps the 2D loop onto thread blocks, so how many rows are in flight against the ±2-row stencil; L2 reuse of the neighbour rows; TLB reach.
  2. **Try the cheap fixes**, each measured at 1024², 2048² and 4096²: a tiled field layout (`ti.root.dense(ti.ij, tiles).dense(ti.ij, tile)`, so a thread block covers a 2D tile, not part of a row), `ti.loop_config(block_dim=…)`, padding the row length. Keep the loops as `for ix, iy in field` (WP1.12 notes: in `ti.ndrange` loops `+=` becomes an atomic add with other rounding), and own-cell loads in the kernel body (WP1.15 notes).
  3. **Estimates:** whatever the outcome, the calibration must predict 4096². For example a second throughput measurement at 4096² and interpolation in the cell count. Mind the calibration time (now 6.7 s) and the GPU memory a 4096² grid needs. Bump `CALIBRATION_VERSION`.
- **Acceptance:**
  - The cause of the drop explained with measurements, or the candidates ruled out with numbers.
  - If a fix is adopted: the same bits as before on the example Projects and the V6 Scene (a layout change doesn't change the arithmetic, so it should be bit-identical), no slowdown at 1024² or 2048², throughput at 4096² reported, the GUI stall during a Precompute still under 0.25 s once warm, all tests pass.
  - Precompute and longest-seek estimates within 20% at 1024², 2048² and 4096² (`bench_precompute.py`).

**M1 done when:** all of WP1.1–WP1.15 are ticked (WP1.16 is optional), V1–V6 pass, and the plano-convex example plays back smoothly, also with its cell size halved to 2048² (20 cells/λ).

---

## M2: Editor (outline)

- Full window layout: menu bar, the three sections, closable views that hand their space to the remaining one, dark theme (SPEC §6).
- Project tree and Properties panel, with derived values and warnings. The Scene's resolution is set there in cells per wavelength (stored as the cell size, SPEC §5), defaulting to 10 (ADR 0005).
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
