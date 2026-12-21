# Wave Dojo: Specification

What Wave Dojo is and how it behaves. This document changes rarely. Work packages and progress live in `docs/PLAN.md`, and the packages of finished milestones, with the notes and measurements that references like "(WP1.12)" point to, in `docs/plan/`. Domain terms (capitalised) are defined in `GLOSSARY.md`, and the reasoning behind major decisions is in `docs/adr/`.

## 1. Purpose and scope

Wave Dojo lets a user build a 2D optical setup (Lenses, Curved Mirrors, prisms, stops and Sources) and watch how waves travel through it. It is a tool for **physically honest, qualitative visualization**: the picture must show the right physics, but numbers read off it are indicative only ([ADR 0003](adr/0003-qualitative-fidelity-target.md)).

Consequences the user must understand, stated in the in-app help:

- **Scaled-down optics.** A 4096² grid holds about 100–400 wavelengths. Every setup is a miniature of a real instrument, where diffraction is far stronger than in the real thing.
- **2D means cylindrical.** Every shape is the cross-section of an infinitely long cylinder, so a circular Lens behaves as a cylindrical lens. A Point Source in 2D fades as 1/√r and leaves a trailing wake behind its wavefront.
- **One polarization.** The scalar field u corresponds to the out-of-plane electric field (TE polarization).

### Non-goals

- Changing the Scene while a simulation is running. Every Scene change triggers a new Precompute.
- Quantitative lens design, vector electromagnetics, 3D, and nonlinear or time-varying materials.
- Multiple wavelengths and colour rendering before milestone M4.
- Any issue tracker or pull-request workflow. This is a solo project.

## 2. Units and coordinates

- All stored quantities are SI: lengths in m, time in s, damping in 1/s. The interface shows lengths in µm, and time in Periods with fs in brackets.
- The origin is the bottom-left corner of the visible Scene, with x to the right and y upward. Angles are counter-clockwise from +x, stored in rad and shown in degrees.
- Cells are square: one cell size dx (m) for both axes.
- The visible Scene has round(width / dx) × round(height / dx) cells (at least one each way). Grid arrays are indexed [ix, iy], x first.

## 3. Physics model

### 3.1 Governing equation

$$u_{tt} = c(\mathbf{x})^2 \, \nabla^2 u \;-\; \sigma(\mathbf{x})\, u_t \;+\; f(\mathbf{x}, t), \qquad c = c_0 / n$$

| Symbol | Meaning | Unit |
|---|---|---|
| u | scalar wave field | [u] (arbitrary, set by Source amplitude) |
| c₀ | speed of light in vacuum, 299 792 458 | m/s |
| n | refractive index at the Design Wavelength | – |
| σ | damping coefficient | 1/s |
| f | Source term | [u]/s² |

### 3.2 Materials

| Kind | Effect on the grid | Rasterization |
|---|---|---|
| Transparent | sets c² = c₀²/n² | sub-cell smoothing: 4×4 samples per cell, cell value = area-weighted average of 1/n² (equivalently of c²) |
| Reflective | u = 0 in the cell (Dirichlet condition) | staircase: a cell counts as inside when at least half of it is covered |
| Absorbing | sets σ (user parameter, 1/s) | staircase, same rule |

Rasterization details:

- Each of the 4×4 samples in a cell belongs to the last Optical Element in tree order that contains it (points on the boundary count as inside), or to vacuum.
- A cell is reflective when at least half of its samples are. Otherwise it is absorbing when at least half of its samples are, with σ the mean over those samples.
- The cell's 1/n² is the mean over its samples that are not reflective. Vacuum and absorbing samples count as n = 1, so an absorbing Material is vacuum with damping. A reflective cell gets 1/n² = 0 and σ = 0.
- Optical Elements are clipped at the visible Scene, also on a periodic axis: they don't wrap around to the opposite Edge.

The space outside all Optical Elements is vacuum (n = 1). When Optical Elements overlap, the one **lower in the Project tree** wins. Overlaps are allowed (cemented doublets, cutting holes with an "air" element), but the Scene marks each overlap with a warning icon. Two elements overlap when at least one sample lies inside both. Every such pair is reported, even where a third element covers both.

The **Material Library** holds named transparent Materials with Sellmeier coefficients (initially N-BK7, N-SF11, fused silica, CaF₂) and a "Custom n" entry. Custom n must be at least 1: a smaller n makes waves faster than in vacuum, and the automatic time step (§3.3) is only stable up to the vacuum speed of light. Until M4, n is evaluated only at the Design Wavelength. The coefficients must come from a cited primary source (manufacturer datasheet or the original measurement paper), recorded next to the data together with the formula's valid wavelength range. A Scene whose Design Wavelength lies outside the range of a Material Library entry it uses is invalid, because a Sellmeier formula outside its range can give nonsense or pass through a pole. The sources give n relative to air at the wavelength in air. Wave Dojo evaluates the formula at the Design Wavelength without converting: the ambient n = 1 plays the part of air, so a Lens bends light as it does in air. The difference from absolute indices at vacuum wavelengths is at most about 5·10⁻⁴ in n, well inside the qualitative fidelity target (ADR 0003).

### 3.3 Discretization

- **Scheme:** second-order leapfrog in time with the fourth-order 9-point Laplacian in space ([ADR 0005](adr/0005-fourth-order-laplacian.md)). With damping:
  $$u^{n+1}\left(1 + \tfrac{\sigma\Delta t}{2}\right) = 2u^n - \left(1 - \tfrac{\sigma\Delta t}{2}\right)u^{n-1} + \Delta t^2\left(c^2 L u^n + f^n\right)$$
  Along each axis L takes the weights (−1, 16, −30, 16, −1) / (12 dx²) over the cells at offsets −2 … +2. Its symbol along one axis is −(4/dx²)(s + s²/3), s = sin²(k dx/2), so the dispersion relation is sin²(ωΔt/2) = (cΔt/dx)² Σ_axes (s + s²/3).
- **Reflective cells and the stencil's reach:** a ±2 neighbour is left out wherever the ±1 neighbour between them is reflective. Otherwise a reflective layer one cell thick would let waves through (1.5–8% of the amplitude, WP1.14). The rule keeps L symmetric, so the discrete energy (V5) is still conserved, and it changes nothing behind reflective layers two or more cells thick. One reflective row at the grid edges still suffices.
- **Time step:** set automatically and not user-editable: Δt = 0.95 · √(3/8) · dx / c₀, which is 95% of the stability limit for the fastest wave (vacuum). Left-out neighbours cannot lower the limit: each of them has weight −1/12.
- **Precision:** fields are stored in float32 on the GPU. Source time signals must not be computed from a large time in float32, which would lose precision over long runs. The kernel evaluates them from the step number: the oscillation phase is counted in exact unsigned 32-bit fixed point (units of 2π/2³², increment and offset set up in float64 on the host), and envelopes use the time since the Source started, which is small wherever an envelope is not flat. ωΔt is rounded to a whole number of phase units, which changes ω by less than 10⁻⁸ relative.
- **Determinism:** the time step must give exactly the same result every time it runs from the same state ([ADR 0002](adr/0002-checkpoints-and-recompute-instead-of-stored-frames.md)). No atomics or unordered reductions in the step kernel.
- **Active region:** a step computes only the cells in a box outside which u^n, u^(n−1) and I are still exactly 0. The stencil carries a value at most two cells per step, so each step widens the box by two cells on every side and adds the cells of every Source that has started. On a periodic axis, a box that reaches past an Edge covers the whole axis. The results are the same, bit for bit, as computing the whole grid (WP1.12).
- **Resolution:** the default is 10 cells per vacuum Design Wavelength (ADR 0005). The Scene shows cells per wavelength in the densest Material, λ / (n_max · dx), and warns below 6. At 6 cells per wavelength in glass, V3's focus lies about 2.3% of f from the exact-physics peak (WP1.14).

### 3.4 Edges and the Sponge Layer

- **Periodic** is set per axis (x and/or y). Both Edges of a periodic axis connect to each other.
- On a non-periodic axis, each Edge is **reflective** (u = 0 on the outermost row of cells) or **absorbing**.
- An absorbing Edge gets a **Sponge Layer** outside the visible Scene: a damping profile σ(d) = σ_max (d / W)², where d is the distance from the cell centre to the visible Scene (in a corner, d² is the sum of the squared depths along x and y) and the width W is 4 vacuum Design Wavelengths, rounded up to whole cells. Material values at the Edge are copied outward into the layer, so an element touching the Edge doesn't end abruptly in vacuum.
- The damping σ_max (d/W)² is a sum of one term per axis, (d_x² + d_y²)/W². The solver therefore takes it as one profile per column and one per row and adds them per cell, instead of reading a 2D field (WP1.13). Only absorbing Materials need a 2D damping field, and the step kernel reads it only when the Scene has one.
- **σ_max = ω** (the Design Wavelength's angular frequency), tuned in WP1.7 with `studies/sponge_layer_reflection.py` and confirmed for the fourth-order Laplacian in WP1.15 (its optimum moved to 0.95 ω, which reflects 1% less). Two reflections compete: the wave that crosses the layer and returns from its reflective outer row (weaker as σ_max rises), and the reflection from the damping gradient itself (stronger as σ_max rises). σ_max = ω minimizes the worst case over 0–45°. Reflected amplitude at the Design Wavelength, at the default 10 cells per wavelength (it barely changes from 6 to 20):

  | Angle of incidence | 0° | 45° | 60° | 70° | 80° |
  |---|---|---|---|---|---|
  | Exact discrete reflection coefficient | 5.3·10⁻⁴ | 8.2·10⁻⁴ | 2.5·10⁻³ | 5% | 33% |
  | Pulse Gaussian Beam, measured at 6 cells per wavelength (V4) | 5.9·10⁻⁴ | 8.7·10⁻⁴ | – | – | – |

  §7 V4 allows 2% and 5%. **Grazing incidence is the weak spot** of any sponge: a wave running nearly parallel to an absorbing Edge is partly reflected (the in-app help should say so). A broadband Wave Packet also carries other frequencies, which reflect more: up to 9·10⁻³ at half the design frequency (0–45°). Glass at the Edge reflects less than vacuum.
- The Sponge Layer is hidden in the views and counts toward the memory estimate.
- **Grid edges:** the outermost row of cells on every non-periodic axis is reflective: at a reflective Edge it is the Edge itself, and at an absorbing Edge it is the outer end of the Sponge Layer. These rows are part of the reflective mask, so the solver can wrap every neighbour index periodically and needs no boundary branches. A reflective Edge row continues into a neighbouring Sponge Layer, because Edge values are copied outward like Material values.

### 3.5 Sources

All Sources are **soft**: their term f is *added* to the field, so waves pass back through them. A Source has a Pose, an amplitude A, a shape and a time signal. Every Source in a Scene uses the Design Wavelength λ, with angular frequency ω = 2π c₀ / λ.

**The source term is the derivative of the time signal**, f ∝ ds/dt. A soft line source with f = g(t) δ(x) emits u = (1/(2c)) ∫ g dt each way, so f ∝ ds/dt makes the emitted wave the time signal itself, A s(t − |x|/c): no 90° phase shift, and no static offset left behind (∫ ds/dt dt returns to 0). The time signals below are therefore the waves the Sources emit.

**Shapes** (in the Source's local frame, which emits along local ±x):

| Shape | Geometry | Amplitude normalization |
|---|---|---|
| Point Source | the single cell containing its position | field amplitude A at a distance of one (local) wavelength (from the 2D Green's function, using the Hankel function H₀) |
| Line Source | segment of length ℓ along local y, uniform | plane wave of amplitude A in its centre region |
| Gaussian Beam | Line Source with amplitude profile exp(−s²/w₀²), length 4w₀ | peak amplitude A on the beam axis |

The Gaussian Beam has an optional focus distance d along local +x (∞ means collimated). The focus is produced by delaying the time signal along the line by τ(s) = (d − √(d² + s²)) / c + constant, with c = c₀/n the speed in the medium at the Source's position, so it also works for Pulses and inside glass. The constant makes the line's ends fire first. The intensity peak lies short of d when the Fresnel number w₀²/(λd) is small: a Gaussian beam's new waist sits at about d / (1 + (d/z_R)²) with z_R = π w₀²/λ, and exact 2D diffraction agrees (WP1.6 notes). The interface should show that estimate (M3).

Rasterization and normalization (in the medium at the Source's position):

- A line is sampled at 4 points per cell length, and each sample is spread bilinearly onto the four nearest cell centres. A cell's delay is the weighted mean of its samples' delays.
- Sources are clipped at the visible Scene like Optical Elements, and never inject into reflective cells.
- The amplitudes include the grid's own response, so they hold at any resolution: for a line, the lattice factor of the discrete Green's function along the line's normal and the array factor of the bilinear spread (exact at any angle and sub-cell position); for a Point Source, the grid's far-field factor averaged over directions. Both come from the Laplacian's symbol (§3.3). A single cell radiates slightly anisotropically on the grid (WP1.15 notes give the spread).

A Line Source emits in **both** directions (±x). Emission in one direction only is listed in §9.

**Time signals** (t measured from when the Source starts, T = one Period):

| Signal | s(t) | Parameters (in Periods) |
|---|---|---|
| Continuous Wave | A sin(ωt) · r(t), with r(t) = sin²(πt / (2T_r)) for t < T_r, otherwise 1 | ramp time T_r, default 3 |
| Pulse | A sin(ω(t − t₀)) · exp(−(t − t₀)² / (2τ²)), with t₀ = 4τ | envelope width τ, default 2 |
| Wave Packet | A sin(ωt) · sin²(ωt/2) for 0 ≤ t ≤ T, otherwise 0 | none |

### 3.6 Intensity

The Intensity view shows the exponential moving average of u², updated **every second step**: the step from n to n + 1 updates it when n + 1 is even, I ← I + (2Δt / τ_I) ((u^(n+1))² − I), with τ_I = 2 Periods. Other steps leave I alone. So I^n includes u^n at every even n. I is part of the solver state and of every Checkpoint.

Updating every second step saves 8 of the step kernel's 28 bytes per cell-update on every other step (WP1.13). τ_I spans about 34 steps at the default resolution, so the average barely changes: on a steady Continuous Wave its mean agrees with the every-step version within 6·10⁻⁵ (2·10⁻³ at 6 cells per wavelength). Step by step the two differ by up to 1.6% of the mean (3.2% at 6 cells per wavelength), because a held value can't follow the every-step version's ±4% ripple at twice the wave frequency.

## 4. Architecture

```
gui (PySide6 + pyqtgraph)          M1: minimal viewer   M2+: full editor
  │
app services                        Precompute, playback clock, estimates, command layer (M2)
  │
  ├── model   (pure Python)         Project / Scene / elements / Material Library, JSON I/O
  ├── raster  (Python+NumPy+Numba)  Scene → grid fields (c²/c₀² = 1/n², reflective mask, σ)
  └── solver  (interface)           ← TaichiSolver implements it; no Qt, no Scene knowledge
```

- **The model knows nothing about Taichi or Qt.** It can be tested on its own.
- **CPU hot paths use Numba** where a profile shows they need it, and keep a NumPy reference implementation for tests. Taichi stays the only GPU runtime ([ADR 0004](adr/0004-numba-for-cpu-hot-paths.md)).
- **The solver interface** ([ADR 0001](adr/0001-pyside6-pyqtgraph-gui-with-headless-taichi-solver.md)) takes rasterized fields plus Source descriptions and provides:
  - allocate and load the medium
  - load the Sources (model Source descriptions plus the Design Wavelength), rasterized and normalized by the solver package
  - set and get state (Checkpoint). Setting a state with u ≠ 0 in a reflective cell is an error.
  - step n times
  - `render(view rectangle, output size, field or intensity, colormap, range)`, returning an RGBA uint8 image the size of the screen view. The view rectangle is in Scene coordinates and the colormap is a lookup table, so the solver knows nothing of Qt. Image rows run upward like the Scene's y axis (row 0 at the bottom). Pixels outside the visible Scene are transparent, which keeps the Sponge Layer hidden. Each pixel averages s × s bilinear samples, with s = cells per pixel rounded up and at most 4, so a zoomed-out view averages unresolved fringes instead of aliasing them. Values are scaled linearly from the range and clamped.
  - `sample_line(start, end, sample_count, field or intensity)` for Probes: points in Scene coordinates, interpolated bilinearly between cell centres. Between the outermost cell centres and the grid edge, the nearest centre's value is used. Points outside the grid are an error.

  It must stay small enough to reimplement with CuPy or Warp.
- **Threading:** all Taichi calls happen on one dedicated worker thread. The GUI talks to it through a queue and never blocks on it. The worker thread also initializes Taichi, because Taichi is bound to the thread that initialized it: it compiles kernels only there, and only that thread holds the CUDA context. Taichi holds the GIL during its calls (about 35 ms per Checkpoint copy at 2048², and while it waits for the GPU), so the worker steps in chunks of about 25 ms.
- **Rendering:** crop, resample, colormap and scale on the GPU. Only the screen-sized image crosses to the host: 1.7 ms for 1024² pixels and 3 ms for 1920 × 1080, kernel included. Full-field copies are only for tests and export.
- **Frames:** the GUI keeps at most one Frame request with the worker. Newer requests replace a waiting one, so playback, scrubbing and zooming always show the newest state and never queue up.

### 4.1 Precompute, Checkpoints and playback

- **Precompute:** after a Scene change, the whole simulation runs once from t = 0, saving a Checkpoint at regular intervals. A Checkpoint holds u^n, u^(n−1), I^n (float32) and the step number n.
- **Checkpoint budget:** host RAM, default 25% of system RAM and user-adjustable. The interval is the total number of steps divided by the number of Checkpoints that fit, rounded up. It is never shorter than a machine-dependent minimum: the number of steps that take 10 times as long as saving one Checkpoint, capped at 0.25 s of stepping. Saving a Checkpoint copies the whole state from the GPU (about 22 ms at 2048², as long as about 75 steps). Without the minimum, a short run would save a Checkpoint every few dozen steps and spend most of its time copying. With it, saving costs at most about 10% of a Precompute, and short runs leave most of the budget unused. Checkpoints are saved at whole multiples of the interval. Step 0 is the state at rest and is not stored. If the time to recompute from the nearest Checkpoint would exceed 0.5 s, the Scene shows a warning suggesting a larger budget or a shorter run.
- **Cancelling** takes effect after the current chunk of steps (well under 0.2 s). A cancelled Precompute keeps the Checkpoints it saved, and seeking works up to its last step. Rasterizing and compiling kernels cannot be interrupted.
- **Seek to step m:** load the nearest Checkpoint at or before m, then step forward. If the solver already sits between that Checkpoint and m (as in playback), it steps on from there instead. The result is the same, bit for bit.
- **Playback:** the shown step follows wall-clock time: step = start step + speed × steps per Period × elapsed seconds, where speed is in Periods per second of wall-clock time (0.25–20, default 5). At the target of 60 Frames per second this is speed × steps per Period / 60 steps per Frame on average, and the speed holds exactly even when Frames are dropped. (A fixed, rounded number of steps per Frame would play 30% slow at the default speed with 17.2 steps per Period at 10 cells per wavelength, and not at all at 0.25 Periods per second.) Playback stops at the last step. Play from there starts again at step 0.
- **Automatic Precompute** (M2): starts 0.5 s after the last edit, can be cancelled, and a new edit cancels a running one. While it runs, playback is disabled and the views show the last Frames greyed out. A toggle switches to a manual **Precompute** button.

### 4.2 Estimates shown before a Precompute

- GPU memory ≈ 5 float32 fields per cell, including the Sponge Layer. Taichi 1.7.4 allocates in 32 MiB blocks and takes one extra block, so the estimate is the fields rounded up to whole blocks, plus one (measured: 128 MiB at 2048², where the bare fields take 80 MiB). What Taichi takes at its start is not included: about 220 MiB per process, of which 80 MiB are random number state that Taichi reserves for every thread it may launch (§8, WP1.16).
- Checkpoint memory = 12 bytes per cell per Checkpoint.
- Precompute time = Scene set-up (rasterizing it and loading its Medium onto the GPU) + the sum of the times per step + Checkpoints × time to save one. The time of a step is the larger of active cells (§3.3) / measured throughput (with or without an absorbing Material, §3.4) and the measured launch cost of one step (which limits small grids and small active regions). The active cells per step are known in advance, from the positions and start times of the Sources. Kernel compilation after a change of grid shape (about 1 s at 2048²) is not included.
- Longest seek = time to load a Checkpoint + the longest recompute between two Checkpoints, with the same times per step. This is an upper bound: after loading a Checkpoint the solver takes the box of non-zero cells as the active region, which is smaller than the one counted here while the light hasn't crossed the Scene yet.
- The speeds are measured once per machine (a 2048² grid with Sources, with and without an absorbing Material, a tiny grid, Checkpoint save and load, and setting up a typical Scene; about 7 s) and cached in the user's local cache folder. One large grid is enough, because the throughput doesn't depend on the grid size (§8). Measured on a quiet GPU (WP1.16), a Precompute takes between 0.3% less and 6% more than the estimate, at 1024², 2048² and 4096².

## 5. Data model and Project file

A Project is saved as **JSON**, with a top-level `format_version` integer. It stores only the description, never simulation results.

```
Project
├── format_version
├── scene
│   ├── extent (width, height)              [m]
│   ├── cell_size dx                        [m]
│   ├── design_wavelength                   [m]   vacuum
│   ├── edges: periodic_x, periodic_y; left/right/bottom/top ∈ {reflective, absorbing}
│   ├── optical_elements  (ordered = tree order; later wins in overlaps)
│   │     ├── Lens:          pose, R1, R2 [m, ±∞ allowed], centre_thickness [m], clear_aperture [m], material
│   │     ├── Curved Mirror: pose, R [m], clear_aperture [m], thickness [m], material (reflective)
│   │     ├── Basic Shape:   pose, rectangle | circle | ellipse | polygon (local vertices), material
│   │     └── Optical Axis:  pose, [ (gap [m], element), … ]
│   ├── sources: pose, amplitude, shape (+ parameters), time signal (+ parameters), start time
│   └── probes:  pose, length [m]
├── simulation: duration [s], checkpoint_budget [bytes], auto_precompute (bool)
└── display:    field/intensity colormap, gain, scale mode (fixed | auto), playback speed, visible views
```

Geometry conventions:

- **Lens:** the local origin is midway between the two vertices on the axis, local +x is the direction light travels, and the vertices sit at ∓t/2. The radius sign follows optics convention: R > 0 when the centre of curvature lies on the +x side. A biconvex lens has R₁ > 0 and R₂ < 0, and a flat surface has R = ∞.
- **Curved Mirror:** the same frame as a Lens. The front surface (vertex at −t/2, radius R) is the reflecting one, and the rear surface is the front surface shifted by t along x, so the axial thickness is t everywhere. A mirror that is concave toward light arriving from −x has R < 0.
- **Basic Shape:** rectangle (width along local x, height along local y), circle and ellipse (semi-axes along local x and y) are centred on the local origin. Polygon vertices are given in the local frame and must not cross themselves.
- **Probe:** a segment of the given length along local y, centred on the Probe's position, like a Line Source.
- **Optical Axis:** each attached element's position is the axis origin plus the running sum, along the axis, of Gaps and element thicknesses. Its rotation is the axis angle. A Gap is measured from the rear vertex of the previous element to the front vertex of this one, and the first Gap is measured from the axis origin. Gaps are ≥ 0. For a Basic Shape, its local x-extent counts as its thickness, and its smallest local x is placed at the front. Attached elements store no Pose of their own: it is derived from the axis.
- **Material:** a reference to a Material Library entry. Custom n and absorbing σ are stored inline. A Lens needs a transparent Material and a Curved Mirror a reflective one. A Basic Shape takes any Material.

File encoding:

- Strict JSON. An infinite radius or focus distance is stored as `null`. Choices between kinds (element, geometry, Material, Source shape, time signal) are objects with a `"type"` key.
- Time signal parameters (ramp time, envelope width) and the start time are stored in s like everything else. The defaults of 3 and 2 Periods are converted when a Source is created, so changing the Design Wavelength later does not rescale them.
- `checkpoint_budget` may be `null`, meaning the default of 25% of the system RAM of the machine running the Precompute.

A new Project (File → New, M2) has a Scene **three times as wide as it is high**, which suits optical setups laid out along x and the two views stacked above each other. Its size is decided when M2 is planned.
- Loading is strict: unknown keys, missing required keys, wrong types and invalid values are rejected with a message naming the place in the file. Keys with a default may be omitted.

## 6. User interface (M2 onward)

Dark theme throughout: the window background, panels, menus, dialogs and controls, not only the plots. (The M1 viewer darkens only the plots.)

**Menu bar.** File: New, Open, Save, Save As, Quit. Edit: Undo, Redo. View: show or hide each panel and view.

**Left section.**
- **Project tree.** The root is the Project. Its fixed children are Scene, Simulation and Display. The groups Sources, Optical Elements (including Optical Axes and their attached elements) and Probes appear once they have entries.
- **Properties panel**, below the tree, edits the selected node. It shows the derived values and warnings from §3.3 and §4.2.

**Middle section.**
- **Views.** The Field view is on top and the Intensity view below. Each has a close button (×), and when one is closed the other fills the space. When the left and right sections are both closed, the middle section fills the window.
- **Probe strip** below the views. For each Probe it shows u and intensity along its line at the current moment, coloured to match the Probe drawn in the views.
- **Transport:** play/pause, restart from the beginning, a time slider in Periods (fs in brackets), and a speed control. **Clicking anywhere on the time slider jumps straight to that moment**, while playing or paused: playing continues from there, paused stays paused. Dragging the handle scrubs. (The M1 viewer's slider only moves by a page step on a click, Qt's default.)
- **Display controls** for each view: colormap dropdown, Gain, and scale mode.
  - Field view: wildfire (default), Red-Black-Blue, Red-White-Blue. The wildfire anchors come from slanCM and are already sampled in `reference/wave_taichi.py`. The original slanCM data is in `C:\Users\basil\Documents\MATLAB\Colormaps\slanCM`.
  - Intensity view: magma (default), jet, viridis, inferno, plasma. Magma is the default because its brightness rises evenly; jet's uneven brightness bands can create fringes that aren't in the data.
- **Fixed scale** (default): the Field view spans ±A_max / Gain and the Intensity view spans [0, A_max² / Gain], where A_max is the largest Source amplitude. The optional auto mode scales each Frame to its own maximum.
- **Zoom** with the mouse wheel, centred on the cursor. The two views are linked: zooming or panning one does the same to the other.

**Right section: the Builder**, with three groups whose items are dragged onto a view:
1. **Optical Elements:** Lens presets (biconvex, plano-convex, biconcave, plano-concave, meniscus), Curved Mirror (concave, convex), and Basic Shapes (rectangle, circle, ellipse, polygon), plus an Optical Axis.
2. **Sources:** Point Source, Line Source, Gaussian Beam.
3. **Probes.**

**Scene overlays.**
- Edges: reflective white, absorbing violet, periodic yellow.
- Optical Element outlines: reflective white, absorbing violet, transparent light grey.
- Overlaps get a warning icon.

**Editing.**
- Every Scene change goes through a command layer (`QUndoStack`), which provides undo and redo.
- Elements can snap to the grid and to other elements.
- Elements on an Optical Axis are moved by changing their Gap, not their Pose.

## 7. Validation

These automated tests must pass before M1 is complete. Scenes are built in code, and tolerances reflect the qualitative fidelity target.

| # | Test | Pass criterion |
|---|---|---|
| V1 | Plane-wave speed | Measured phase velocity matches the scheme's own predicted (discrete) speed within 0.1% |
| V2 | Snell's law | Gaussian Beam at 30° onto a flat n = 1.5 half-space: refraction angle within 1° of 19.47°, for both the wavevector and the direction the energy flows (they differ slightly on the anisotropic grid) |
| V3 | Lens focus | Plano-convex lens, n = 1.5, curved side toward a plane wave, Fresnel number ≥ 10, at the resolution warning threshold (§3.3): the intensity peak on the axis lies within 10% of f from the thick-lens (paraxial) focus. Exact 2D physics already puts it 3.8% of f short at numerical aperture 0.25 (spherical aberration, diffraction focal shift; `studies/lens_focus_reference.py`) |
| V4 | Sponge Layer | Reflected amplitude of a Pulse < 2% at normal incidence and < 5% at 45° |
| V5 | Energy | Closed reflective box with reflective elements, some one cell thick, no damping: the scheme's discrete energy (with L as the kernel applies it, §3.3) drifts < 10⁻³ (relative) over 10,000 steps |
| V6 | Determinism | Two runs from the same Checkpoint are bit-for-bit identical after 1,000 steps |

## 8. Performance targets (RTX 2070 SUPER, 8 GB VRAM, 16 GB RAM)

- **Solver:** at least 12 G cell-updates/s at 2048² and at 4096² with the full medium. The step kernel is bound by memory bandwidth, so its speed follows the bytes it moves per cell-update: 16 for u^n, u^(n−1), C and u^(n+1), plus 8 for the Intensity on every second step (§3.6), plus 4 for the damping field in Scenes with an absorbing Material (§3.4). Measured (WP1.16), the same from 2048² to 4416²: 19.5 G/s without an absorbing Material (20 bytes on average), 16.3 G/s with one (24 bytes), and 32 G/s for the bare 5-point stencil (12 bytes). Each is about 390 GB/s, 87% of the memory's 448 GB/s. The neighbour and reflectivity reads of the fourth-order stencil come from the cache (WP1.15). **That needs enough blocks per launch:** with Taichi's default limit of 1280 blocks, threads jump across large grids and the neighbour rows are read from memory again, which cost 11% at 2048² and 43% at 4096². `initialize_taichi` raises the limit to 32,768 (WP1.16).
- **Playback:** 60 Frames per second at 2048² and default speed. 4096² is the stretch goal.
- **Rasterization:** under 0.2 s at 2048² and under 1 s at 4096² for any Scene, warm (WP1.11). The first call in a process takes about 0.5 s more (importing Numba, loading its cached kernel), which the worker does when it starts.
- **Seeking:** under 0.5 s with the default Checkpoint budget.

## 9. Open questions

Decide these when they become relevant, not before:

- **One-direction Line Sources.** A soft Line Source also emits backwards, toward the setup's rear. A total-field/scattered-field style injection would emit forward only. Revisit after M1 shows whether the backward wave is a nuisance.
- **Sponge Layer at grazing incidence.** With W = 4λ the reflection is 5% at 70° and 33% at 80° (§3.4). A wider layer helps most: W = 6λ with σ_max = 0.75ω reflects 0.3% at 70° and 21% at 80° (WP1.15), for 50% more padding cells. A PML would remove the problem but is a deliberate omission (ADR 0003). Decided 2026-12-21: keep W = 4λ for now. Revisit if reflections from Edges are visible in practice.
- **Absorbing Optical Elements.** A sharp jump in σ partly reflects waves. Consider an optional internal ramp if this looks wrong.
- **Lateral offset (decenter) on an Optical Axis.** Currently not supported. Every attached element sits exactly on the axis.
- **slanCM licence.** Check before publishing the code, and credit the source.
