# Wave Dojo: Specification

What Wave Dojo is and how it behaves. This document changes rarely. Work packages and progress live in `docs/PLAN.md`, and the packages of finished milestones, with the notes and measurements that references like "(WP1.12)" point to, in `docs/plan/`. Domain terms (capitalised) are defined in `GLOSSARY.md`, and the reasoning behind major decisions is in `docs/adr/`.

**What isn't built yet is marked *(planned, WPm.n)*,** with the number of its work package. The mark covers the sentence, bullet or table row it stands in. The work package that builds it corrects the text to what was built and removes the mark. Since the end of M4, nothing is marked.

## 1. Purpose and scope

Wave Dojo lets a user build a 2D optical setup (Lenses, Curved Mirrors, prisms, stops and Sources) and watch how waves travel through it. It is a tool for **physically honest, qualitative visualization**: the picture must show the right physics, but numbers read off it are indicative only ([ADR 0003](adr/0003-qualitative-fidelity-target.md)).

Consequences the user must understand, stated in the help window (F1), in plainer words (`gui/help.md`):

- **Scaled-down optics.** A 4096² grid holds about 100–400 wavelengths. Every setup is a miniature of a real instrument, where diffraction is far stronger than in the real thing.
- **2D means cylindrical.** Every shape is the cross-section of an infinitely long cylinder, so a circular Lens behaves as a cylindrical lens. A Point Source in 2D fades as 1/√r and leaves a trailing wake behind its wavefront.
- **One polarization.** The scalar field u corresponds to the out-of-plane electric field (TE polarization).
- **Real lens errors hardly show.** They shrink with the setup, but the wavelength doesn't. At F/7 a single Lens focuses as well as the corrected objective of a telescope. Only large apertures and steep angles show what a correction is for. 2D also has no astigmatism, which is a difference between two planes, only a curved or flat field.
- **Glass has no anti-reflection coating.** Every surface between glass and air reflects 4 to 6% of the light, which gives ghost images and fringes in setups of several Lenses.
- **White light is three wavelengths.** A prism makes three beams of it, not a rainbow. In a Scene this small, those of a prism of real glass still overlap, so the example with white light (WP4.8) has a glass with an Abbe number of 10, and says so in its title.

### Non-goals

- Changing the Scene while a simulation is running. Every Scene change triggers a new Precompute.
- Quantitative lens design, vector electromagnetics, 3D, and nonlinear or time-varying materials.
- Continuous spectra and pulses that spread in glass. Colour comes from a few single wavelengths, each with a run of its own (ADR 0008), so there is no rainbow without gaps.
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
| n | refractive index at the wavelength of the run (§3.2, *One n per wavelength*) | – |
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

**Absorption length.** The interface shows an absorbing Material's strength as its absorption length L_a, the distance over which the amplitude of a wave at the Design Wavelength λ falls to 1/e. The stored value stays σ. In the continuous equation the absorbing Material has the complex index √(1 + iσ/ω), whose imaginary part is κ = λ / (2π L_a), so the conversion is exact both ways: σ = 2ωκ √(1 + κ²). The default is L_a = λ (σ = 0.32 ω): a block 5 λ thick then passes 0.7% of the amplitude, and its sharp surface reflects 8% at normal incidence. A shorter length absorbs in less space but reflects more (22% at σ = ω).

The space outside all Optical Elements is vacuum (n = 1). When Optical Elements overlap, the one **lower in the Project tree** wins. Overlaps are allowed (for example to cut holes with an "air" element), but the Scene marks each overlap with a warning icon. Two elements overlap when at least one sample lies inside both. Every such pair is reported, even where a third element covers both.

**One n per wavelength** (WP4.4b). Every wavelength that a Source emits has a run of its own (§4.1), with n at this wavelength. Outside the valid range of a Material Library entry, a Source's wavelength gets n at the nearest end of the range, and a note says so. The Design Wavelength must still lie within it.

**Abbe number** (WP4.3). A Custom n is the same for all wavelengths, unless it has an Abbe number V. Then n(λ) = n_D + B (1/λ² − 1/λ_D²), with n_D at the Design Wavelength λ_D and B = (n_D − 1) / (V (1/λ_F² − 1/λ_C²)) in m², λ_F = 486.13 nm and λ_C = 656.27 nm. V must be at least 1, and n at least 1 at every wavelength in use, also at those of nodes that are switched off. The number holds for n_D at the Design Wavelength, while data sheets take n at 587.6 nm. For N-BK7 at 550 nm that changes n by less than 1.5·10⁻⁴ between 450 and 650 nm. Real glasses have V from about 20 to 95. Smaller ones exaggerate, so that a prism in a Scene of a few hundred wavelengths splits a beam as a real one does over a longer way.

**n on the grid** (WP4.3). Waves in glass are a little too short on the grid, blue ones more than red ones, which makes the splitting of colours too large: behind a prism of N-SF11, between 630 and 467 nm and at 12 cells per 467 nm, by 18% if the light in the glass runs along an axis of the grid and by 3% at 45° (measured, WP4.1). The solver therefore gets a corrected n′, with which the ratio of the wavelengths in vacuum and in glass is n on average over all directions. +7% and −7% are left. For a wave in one direction, n′ = (c₀Δt/dx) √(Σ(s + s²/3)) / sin(ωΔt/2), with s = sin²(n k₀ dx/2) for each axis and k₀ the wavenumber of the same frequency on the grid in vacuum (§3.3). A cell gets the mean over the directions from 0° to 45°. n′ depends on the wavelength and the cell size: for n = 1.5 it is 1.4955, 1.4970 and 1.4985 at 9, 10 and 12 cells per wavelength. It is exactly 1 for n = 1, so nothing changes without glass. Sources inside glass are normalized for n′, too (§3.5). **On grids that are too coarse**, with less than 2 cells per wavelength in the glass, there is no wave as short as it should be. The glass then gets the shortest one that the grid can carry, so n′ still rises with n. Below 2.48 cells per wavelength there is none in vacuum either, and n stays as it is. The interface warns long before (§3.3). It shows and uses the true n everywhere.

**Cemented elements.** Two neighbours on an Optical Axis are cemented if the rear surface of one and the front surface of the next are nowhere further apart than 1/500 of the Design Wavelength (1.1 nm at 550 nm), as far as both reach from the axis. That much vacuum reflects 3·10⁻⁵ of the light, and the grid can't show it. They have one common surface, for which the front element's shape decides. So each sample there belongs to exactly one of them: there is no overlap, and no vacuum in between, whatever the angle of the axis. This holds for Lenses, Curved Mirrors and rectangles, but not for elements that touch without a common Optical Axis.

The **Material Library** holds named transparent Materials with Sellmeier coefficients (N-BK7, N-ZK7, N-SK16, F2 and N-SF11 from SCHOTT, S-FPL53 from OHARA, fused silica, CaF₂) and a "Custom n" entry. Custom n must be at least 1: a smaller n makes waves faster than in vacuum, and the automatic time step (§3.3) is only stable up to the vacuum speed of light. The coefficients must come from a cited primary source (manufacturer datasheet or the original measurement paper), recorded next to the data together with the formula's valid wavelength range. A Scene whose Design Wavelength lies outside the range of a Material Library entry it uses is invalid, because a Sellmeier formula outside its range can give nonsense or pass through a pole. The sources give n relative to air at the wavelength in air. Wave Dojo evaluates the formula at the Design Wavelength without converting: the ambient n = 1 plays the part of air, so a Lens bends light as it does in air. The difference from absolute indices at vacuum wavelengths is at most about 5·10⁻⁴ in n, well inside the qualitative fidelity target (ADR 0003).

### 3.3 Discretization

- **Scheme:** second-order leapfrog in time with the fourth-order 9-point Laplacian in space ([ADR 0005](adr/0005-fourth-order-laplacian.md)). With damping:
  $$u^{n+1}\left(1 + \tfrac{\sigma\Delta t}{2}\right) = 2u^n - \left(1 - \tfrac{\sigma\Delta t}{2}\right)u^{n-1} + \Delta t^2\left(c^2 L u^n + f^n\right)$$
  Along each axis L takes the weights (−1, 16, −30, 16, −1) / (12 dx²) over the cells at offsets −2 … +2. Its symbol along one axis is −(4/dx²)(s + s²/3), s = sin²(k dx/2), so the dispersion relation is sin²(ωΔt/2) = (cΔt/dx)² Σ_axes (s + s²/3).
- **Reflective cells and the stencil's reach:** a ±2 neighbour is left out wherever the ±1 neighbour between them is reflective. Otherwise a reflective layer one cell thick would let waves through (1.5–8% of the amplitude, WP1.14). The rule keeps L symmetric, so the discrete energy (V5) is still conserved, and it changes nothing behind reflective layers two or more cells thick. One reflective row at the grid edges still suffices.
- **Time step:** set automatically and not user-editable: Δt = 0.95 · √(3/8) · dx / c₀, which is 95% of the stability limit for the fastest wave (vacuum). Left-out neighbours cannot lower the limit: each of them has weight −1/12.
- **Precision:** fields are stored in float32 on the GPU. Rounding still adds up over a long run (measured in §7). Source time signals must not be computed from a large time in float32, which would lose precision over long runs. The kernel evaluates them from the step number: the oscillation phase is counted in exact unsigned 32-bit fixed point (units of 2π/2³², increment and offset set up in float64 on the host), and envelopes use the time since the Source started, which is small wherever an envelope is not flat. ωΔt is rounded to a whole number of phase units, which changes ω by less than 10⁻⁸ relative.
- **Determinism:** the time step must give exactly the same result every time it runs from the same state ([ADR 0002](adr/0002-checkpoints-and-recompute-instead-of-stored-frames.md)). No atomics or unordered reductions in the step kernel.
- **Material values:** the `CudaSolver` stores one 2-byte code per cell and the exact values in a table, for at most 4,096 different pairs of 1/n² and σ in a Scene. That is enough for roughly 250 different glasses, because each counts at least 16 times: once for every mixture with vacuum along its outline. More is an error that says so.
- **Active region:** a step computes only the cells in a box outside which u^n, u^(n−1) and I are still exactly 0. The stencil carries a value at most two cells per step, so each step widens the box by two cells on every side and adds the cells of every Source that has started. On a periodic axis, a box that reaches past an Edge covers the whole axis. The results are the same, bit for bit, as computing the whole grid (WP1.12).
- **Resolution:** the default is 10 cells per vacuum wavelength (ADR 0005), counted at the **shortest wavelength in use**: the smallest of the Design Wavelength and all Sources' own ones. The Design Wavelength always counts, also when no Source emits it, because n, the Sponge Layer and the Periods refer to it. A Source that is switched off counts too, so that the grid stays the same when it is switched. The grid is then finer than necessary if all Sources have longer wavelengths; a longer Design Wavelength is the remedy. The Scene shows cells per wavelength in the densest Material, λ / (n_max · dx) at the shortest wavelength, and warns below 6. At 6 cells per wavelength in glass, V3's focus lies about 1.4% of f from the exact-physics peak (WP4.3; 2.2% with the true n in the cells).
- **With a Spectrum** (WP4.5), there are at least 12 cells per shortest wavelength: the first Source that gets it raises a lower number in the same Edit. All its wavelengths count, also those that are off, and also if the Source is off. When the last Source leaves it, exactly 12 becomes 10 again. The status bar says both. A number typed in between counts, and a note says if it is below 12.

### 3.4 Edges and the Sponge Layer

- **Periodic** is set per axis (x and/or y). Both Edges of a periodic axis connect to each other.
- On a non-periodic axis, each Edge is **reflective** (u = 0 on the outermost row of cells) or **absorbing**.
- An absorbing Edge gets a **Sponge Layer** outside the visible Scene: a damping profile σ(d) = σ_max (d / W)², where d is the distance from the cell centre to the visible Scene (in a corner, d² is the sum of the squared depths along x and y) and the width W is 4 vacuum Design Wavelengths, rounded up to whole cells. Material values at the Edge are copied outward into the layer, so an element touching the Edge doesn't end abruptly in vacuum.
- The damping σ_max (d/W)² is a sum of one term per axis, (d_x² + d_y²)/W². The solver therefore takes it as one profile per column and one per row and adds them per cell, instead of reading a 2D field (WP1.13). Only absorbing Materials have a σ of their own per cell, which is part of the cell's material code (§3.3).
- **σ_max = ω** (the Design Wavelength's angular frequency), tuned in WP1.7 with `studies/sponge_layer_reflection.py` and confirmed for the fourth-order Laplacian in WP1.15 (its optimum moved to 0.95 ω, which reflects 1% less). Two reflections compete: the wave that crosses the layer and returns from its reflective outer row (weaker as σ_max rises), and the reflection from the damping gradient itself (stronger as σ_max rises). σ_max = ω minimizes the worst case over 0–45°. Reflected amplitude at the Design Wavelength, at the default 10 cells per wavelength (it barely changes from 6 to 20):

  | Angle of incidence | 0° | 45° | 60° | 70° | 80° |
  |---|---|---|---|---|---|
  | Exact discrete reflection coefficient | 5.3·10⁻⁴ | 8.2·10⁻⁴ | 2.5·10⁻³ | 5% | 33% |
  | Pulse Gaussian Beam, measured at 6 cells per wavelength (V4) | 5.9·10⁻⁴ | 8.7·10⁻⁴ | – | – | – |

  §7 V4 allows 2% and 5%. **Grazing incidence is the weak spot** of any sponge: a wave running nearly parallel to an absorbing Edge is partly reflected (the help window says so). A broadband Wave Packet also carries other frequencies, which reflect more: up to 9·10⁻³ at half the design frequency (0–45°). Glass at the Edge reflects less than vacuum.
- **Other wavelengths** than the Design Wavelength λ_D meet the same layer (WP2.5b). Exact discrete reflection coefficient, worst angle from 0° to 45°, 10 cells per shortest wavelength:

  | Source's wavelength | 450 nm | 650 nm | 400 nm | 800 nm | 800 nm |
  |---|---|---|---|---|---|
  | Design Wavelength | 550 nm | 550 nm | 550 nm | 550 nm | 400 nm |
  | Reflected amplitude | 5.3·10⁻⁴ | 1.3·10⁻³ | 4.4·10⁻⁴ | 2.4·10⁻³ | 8.9·10⁻³ |

  Shorter waves reflect less, longer ones more. At 2.5 λ_D it is 0.24% at 0° and 4.1% at 45°, just within V4's limits, and at 3 λ_D 8% at 45°. So the layer stays as it is, and the Scene warns when a Source's wavelength is longer than 2.5 λ_D and an Edge absorbs.
- The Sponge Layer is hidden in the views and counts toward the memory estimate.
- **Grid edges:** the outermost row of cells on every non-periodic axis is reflective: at a reflective Edge it is the Edge itself, and at an absorbing Edge it is the outer end of the Sponge Layer. These rows are part of the reflective mask, so the solver can wrap every neighbour index periodically and needs no boundary branches. A reflective Edge row continues into a neighbouring Sponge Layer, because Edge values are copied outward like Material values.

### 3.5 Sources

All Sources are **soft**: their term f is *added* to the field, so waves pass back through them. A Source has a Pose, an amplitude A, a shape and a time signal. A Source has its own vacuum wavelength λ or follows the Design Wavelength (WP2.5b), with angular frequency ω = 2π c₀ / λ. Or it emits the Spectrum of the Scene (WP4.5): it is then computed as one Source for each wavelength of the Spectrum that is on, all with the full amplitude. Everything below (normalization, focus, dipole, phase per step) uses the Source's own ω. The equation is linear, so waves of different wavelengths pass through each other and simply add up.

**The source term is the derivative of the time signal**, f ∝ ds/dt. A soft line source with f = g(t) δ(x) emits u = (1/(2c)) ∫ g dt each way, so f ∝ ds/dt makes the emitted wave the time signal itself, A s(t − |x|/c): no 90° phase shift, and no static offset left behind (∫ ds/dt dt returns to 0). The time signals below are therefore the waves the Sources emit.

**Shapes** (in the Source's local frame, which emits along local ±x, or along +x only when one-sided, see below):

| Shape | Geometry | Amplitude normalization |
|---|---|---|
| Point Source | the single cell containing its position | field amplitude A at a distance of one (local) wavelength (from the 2D Green's function, using the Hankel function H₀) |
| Line Source | segment of length ℓ along local y, uniform | plane wave of amplitude A in its centre region |
| Gaussian Beam | Line Source with amplitude profile exp(−s²/w₀²), length 4w₀ | peak amplitude A on the beam axis |

The Gaussian Beam has an optional focus distance d along local +x (∞ means collimated). The focus is produced by delaying the time signal along the line by τ(s) = (d − √(d² + s²)) / c + constant, with c = c₀/n the speed in the medium at the Source's position, so it also works for Pulses and inside glass. The constant makes the line's ends fire first. The intensity peak lies short of d when the Fresnel number w₀²/(λd) is small: a Gaussian beam's new waist sits at about d / (1 + (d/z_R)²) with z_R = π w₀²/λ, and exact 2D diffraction agrees (WP1.6 notes). The Properties panel shows that estimate as *Expected peak*, for the wavelength that the Source emits. It is meant for empty space: neither the medium at the Source nor what lies in the beam's way counts.

Rasterization and normalization (in the medium at the Source's position):

- A line is sampled at 4 points per cell length, and each sample is spread bilinearly onto the four nearest cell centres. A cell's delay is the weighted mean of its samples' delays.
- Sources are clipped at the visible Scene like Optical Elements, and never inject into reflective cells.
- The amplitudes include the grid's own response, so they hold at any resolution: for a line, the lattice factor of the discrete Green's function along the line's normal and the array factor of the bilinear spread (exact at any angle and sub-cell position); for a Point Source, the grid's far-field factor averaged over directions. Both come from the Laplacian's symbol (§3.3). A single cell radiates slightly anisotropically on the grid (WP1.15 notes give the spread).

**One-sided Sources.** A Line Source or Gaussian Beam emits either to both sides (±x) or, when it is *one-sided*, along local +x only (WP2.5a). New ones from the interface are one-sided. Forwards, both kinds emit the same wave. A Point Source has no direction.

- **Source term.** For u = A s(t − x/c) in front of the line and 0 behind it, §3.1 gives f = c A s′(t) δ(x) − c² A s(t) δ′(x): half of the two-sided term, plus a dipole that follows the signal s itself. Units: (m/s)([u]/s)(1/m) = (m²/s²)[u](1/m²) = [u]/s². It is still *added* to the field, so waves that come back pass through.
- **On the grid** the dipole is minus the fourth-order central difference, along the normal, of the line's own cells. The grid's response to such a difference is purely imaginary, so with its strength divided by that response the backward plane wave cancels exactly at the Source's wavelength, at any angle, resolution and sub-cell position (measured: below 3·10⁻⁵ A). The dipole reaches two cells beyond the line's, but never past a reflective cell.
- **Focused beams.** The delays give each point s of the line a wave at the angle φ = atan(s/d) to the normal, and its backward wave is that wave mirrored in the line. It cancels when the dipole there is 1/cos φ stronger (up to φ = 60°). A dipole tilted along each ray would be worse than no correction: it leaves sin²φ / cos φ instead of (1 − cos φ) / (2 cos φ).
- **What still leaves backwards**, largest amplitude from 2λ behind the line on, at 10 cells per wavelength (`tests/test_solver_one_sided_sources.py`). Diffraction adds waves at an angle θ to the wave of each point, and they cancel only to (1 − cos θ) / (2 cos θ).

  | Source | Backward amplitude |
  |---|---|
  | Collimated beam, w₀ = 6λ, Continuous Wave, 0° and 30°, n = 1 and 1.5 | 0.10% of the forward one |
  | The same, Pulse / Wave Packet: they hold other frequencies too | ≤ 0.22% / ≤ 3.6% |
  | Collimated beam, w₀ = 3λ / 1λ | 0.2% / 0.9% of A |
  | Focused beam, w₀ = 4λ, d = 16λ (1/e ray at 14°) | 0.3% of the focus (0.6% of A), 2·10⁻⁵ of the power |
  | Focused beam, w₀ = 4λ, d = 8λ (1/e ray at 27°), 0° and 30° | 0.7% of the focus (1.8% of A), 8·10⁻⁵ of the power |
  | Line Source, 20λ long: its two ends emit round waves | 4% of A, 3·10⁻⁴ of the power |

- **One medium.** The dipole is normalized for the medium at the Source's position, like the amplitude. A one-sided Source lying across the surface of a Lens emits some light backwards.

**Time signals** (t measured from when the Source starts, T = λ / c₀ = one Period of the Source's own wavelength, or of the Design Wavelength if it emits the Spectrum):

| Signal | s(t) | Parameters (in Periods) |
|---|---|---|
| Continuous Wave | A sin(ωt) · r(t), with r(t) = sin²(πt / (2T_r)) for t < T_r, otherwise 1 | ramp time T_r, default 3 |
| Pulse | A sin(ω(t − t₀)) · exp(−(t − t₀)² / (2τ²)), with t₀ = 4τ | envelope width τ, default 2 |
| Wave Packet | A sin(ωt) · sin²(ωt/2) for 0 ≤ t ≤ T, otherwise 0 | none |

### 3.6 Intensity

The Intensity view shows the exponential moving average of u², updated **every second step**: the step from n to n + 1 updates it when n + 1 is even, I ← I + (2Δt / τ_I) ((u^(n+1))² − I), with τ_I = 2 Periods of the Design Wavelength. Other steps leave I alone. So I^n includes u^n at every even n. I is part of the solver state and of every Checkpoint.

Updating every second step saves work (WP1.13). τ_I spans about 34 steps at the default resolution, so the average barely changes: on a steady Continuous Wave its mean agrees with the every-step version within 6·10⁻⁵ (2·10⁻³ at 6 cells per wavelength). Step by step the two differ by up to 1.6% of the mean (3.2% at 6 cells per wavelength), because a held value can't follow the every-step version's ±4% ripple at twice the wave frequency.

**Different wavelengths** (WP4.4b) don't beat in the Intensity view. Each run averages only its own wave, and the Intensities are added up, as the eye or a camera does it, whose exposure is far longer than a beat. In a common run, 630 and 467 nm would swing by ±30% around their mean, and the sum of two runs swings by ±4% (WP4.4a). The Field view shows the sum of the waves at one moment, and there they still beat. Waves of the same wavelength share a run, so they interfere in both views.

**τ_I is 2 Periods of the Design Wavelength in every run**, not of the run's own wavelength. So all colours answer equally fast, and a Pulse of white light stays white. For 630, 532 and 467 nm at a Design Wavelength of 550 nm and the default envelope of 2 Periods (calculated, WP4.4b):

| τ_I | Peaks of the Intensity, relative to 532 nm | 10 Periods after the peak, relative to 532 nm | Ripple of a Continuous Wave, ± % of its mean |
|---|---|---|---|
| 2 Periods of the Design Wavelength | 1.01, 1, 1.00 | 1.00, 1, 1.00 | 4.6, 3.9, 3.4 |
| 2 oscillations of its own | 0.93, 1, 1.05 | 1.75, 1, 0.60 | 4.0, 4.0, 4.0 |

The second would give every Pulse a blue head and a red tail, which looks like dispersion and isn't.

## 4. Architecture

```
gui (PySide6 + pyqtgraph)          the editor window: views, panels, dialogs
  │
app services                        Precompute, playback clock, estimates, document and undo
  │
  ├── model   (pure Python)         Project / Scene / elements / Material Library, JSON I/O
  ├── raster  (Python+NumPy+Numba)  Scene → grid fields (c²/c₀² = 1/n², reflective mask, σ)
  └── solver  (interface)           ← CudaSolver implements it; no Qt, no Scene knowledge
```

- **The model knows nothing about the GPU or Qt.** It can be tested on its own.
- **The app services know nothing about Qt.** That includes the open document with its undo history ([ADR 0006](adr/0006-undo-by-keeping-whole-projects.md)), the edit operations and the defaults of new items, so all editing can be tested without a window. The gui turns mouse and keyboard input into calls to them.
- **CPU hot paths use Numba** where a profile shows they need it, and keep a NumPy reference implementation for tests ([ADR 0004](adr/0004-numba-for-cpu-hot-paths.md)).
- **There is one solver**, the `CudaSolver` below ([ADR 0007](adr/0007-native-cuda-solver-replaces-taichi.md)). It sits behind the interface below, and so do the tests that aren't about it alone, so it can be exchanged again.
- **The solver interface** ([ADR 0001](adr/0001-pyside6-pyqtgraph-gui-with-headless-taichi-solver.md)) takes rasterized fields plus Source descriptions and provides:
  - allocate and load the medium
  - load the Sources (model Source descriptions plus the Design Wavelength, for those without their own), rasterized and normalized by the solver package, and list them in that form
  - get and set the state as arrays, to read or to make one up. Setting a state with u ≠ 0 in a reflective cell is an error.
  - save the state in the form that the solver takes back fastest (Checkpoint). It fits only the Medium it was saved with, and has to be freed explicitly.
  - step n times
  - `render(view rectangle, output size, field or intensity, colormap, range, interpolated)`, returning an RGBA uint8 image the size of the screen view. The view rectangle is in Scene coordinates and the colormap is a lookup table, or a colour for each wave (*Colours of light*, §6), so the solver knows nothing of Qt. Image rows run upward like the Scene's y axis (row 0 at the bottom). Pixels outside the visible Scene are transparent, which keeps the Sponge Layer hidden. Each pixel averages s × s bilinear samples, with s = cells per pixel rounded up and at most 4, so a zoomed-out view averages unresolved fringes instead of aliasing them. With `interpolated` off (raw values, §6), a pixel takes the value of the one cell in which its centre lies, by a kernel of its own. Values are scaled linearly from the range and clamped. For the auto scale (§6) the range may instead be automatic: the largest |u| or I among the image's own pixels, divided by a given number, with a fixed range to fall back on where they are all 0. The range used is returned with the image. Only the display uses it, so it doesn't touch the determinism of the time step.
  - `sample_line(start, end, sample_count, field or intensity)` for Probes: points in Scene coordinates, interpolated bilinearly between cell centres. Between the outermost cell centres and the grid edge, the nearest centre's value is used. Points outside the grid are an error.

  - `sample_line` and `render` can add the waves of other solvers on the same grid and at the same step (`others`). The values are added on the GPU, in the order given, before they are scaled and coloured: each wave gets its own mean per pixel first, and an automatic range is that of the sum. A single wave takes the same way as without this, with the same bits. `sample_line_of_each` gives the values of each wave alone, for *By wavelength* in the Scope.

  It must stay small enough to be implemented again.
- **Several solvers act as one in a `SolverGroup`** (WP4.4a, `solver/solver_group.py`, [ADR 0008](adr/0008-one-run-per-wavelength-on-a-common-grid.md)): one solver per wavelength, all on the same grid. It steps them together, saves and sets their states together, and reads the sum of their waves. Both a solver and a group are `Waves`, the part of the interface that playback, Previews and Probes use, so these don't know how many solvers there are. When fewer are needed, the surplus ones are closed first, which gives their memory back. If loading fails, the whole group is closed. Which Sources and which n belong to each wavelength comes from `wavelength_runs` in the app services.
- **The `CudaSolver`** (WP3.2) advances up to 6 time steps per launch. Each block of GPU threads copies a tile of 64 × 96 cells into the fast on-chip memory, computes the steps there, and writes back the inner 40 × 72 cells. With every step the tile goes wrong two cells further inwards, so after 6 steps exactly the inner part is still right. The memory is then read and written once instead of six times.
  - **The bits don't depend on how a run is cut into launches**: 1 step at a time, 6 at a time or any mixture give the same. All operations are written out, the compiler may not fuse a multiplication and an addition by itself, and very small numbers are not flushed to 0.
  - **The grid shape is an argument**, so a new grid compiles nothing. Loading a Medium takes 8 ms at 2048².
  - **The kernels are CUDA C**, in `solver/wave_kernels.cu`. The application loads the compiled `wave_kernels.ptx`, which is committed, through NVIDIA's driver. After a change of the source or of a constant it uses, run `uv run python -m wave_dojo.solver.compile_kernels` and commit both. A test compares a hash of source and constants with the one in the compiled file.
  - **It needs an NVIDIA card from 2018 (Turing) or later.** Without one, without a driver, or with one that is too old, the error says which. A failed call of the driver is named.
  - Every call sets its own CUDA context and restores the previous one, so it doesn't matter which thread calls, or whether another library uses CUDA there. No call holds the GIL while it waits for the GPU.
  - **Starting** takes about 0.6 s, once per process. The worker thread does it before the window opens.
- **Threading:** all calls of the solver happen on one dedicated worker thread. The GUI talks to it through a queue and never blocks on it. The solver releases the GIL while it waits for the GPU. The worker steps in chunks of about 25 ms, so that a cancel takes effect soon and the progress is up to date. When it starts, it also loads everything that holds the GIL for long (Numba, for the rasterizer and the solver), and the window opens after that.
- **Rendering:** crop, resample, colormap and scale on the GPU. Only the screen-sized image crosses to the host: 1.7 ms for 1024² pixels and 3 ms for 1920 × 1080, kernel included (about 0.3 ms more since the auto scale, WP2.3). Full-field copies are only for tests and export.
- **Frames:** the GUI keeps at most one Frame request with the worker. Newer requests replace a waiting one, so playback, scrubbing and zooming always show the newest state and never queue up.

### 4.1 Precompute, Checkpoints and playback

- **Precompute:** after a Scene change, the whole simulation runs once from t = 0, saving a Checkpoint at regular intervals. A Checkpoint holds u^n, u^(n−1), I^n (float32) and the step number n.
- **Where Checkpoints are:** in GPU memory, and only there (WP3.3, [ADR 0007](adr/0007-native-cuda-solver-replaces-taichi.md)). There they are saved and loaded in a few milliseconds, where a copy to host RAM and back took ten times as long.
- **The memory limit:** the solvers of all runs and their Checkpoints may take what is free on the GPU, except 1 GB (10⁹ byte), which stays free for other programs. So the more those use, the fewer Checkpoints there are. What is free is read from the NVIDIA driver (NVML) once per Precompute, after the old Checkpoints are freed. The plan made with it is the one that is followed and reported. If there is little memory there are fewer Checkpoints, never any in host RAM. The limit is checked before anything is allocated, because the driver gives no error when the GPU is full: with 0.4 GB free, 1 GB more was allocated without one (WP3.3, driver 616.92, Windows 10). Windows makes room, presumably by moving memory that isn't in use to host RAM, and that would make this program or another one slow. It is not a setting.
- **The interval between Checkpoints** is the shortest one that keeps to the memory: with N steps in total and room for K Checkpoints it is floor(N / (K + 1)) + 1 steps, so they cut the run into K + 1 parts, and room for one puts it in the middle. It is never shorter than the number of steps that take 20 times as long as saving one Checkpoint, capped at 0.25 s of stepping, so that saving costs at most about 5% of a Precompute. Then it is rounded up to whole launches of 6 steps, because a shorter launch takes about as long as a full one. Checkpoints are saved at whole multiples of the interval. Step 0 is the state at rest and is not stored. If the time to recompute from the nearest Checkpoint would exceed 0.5 s, the Scene shows a warning suggesting a shorter run.
- **One run per wavelength** (WP4.4b, [ADR 0008](adr/0008-one-run-per-wavelength-on-a-common-grid.md)): Sources of different wavelengths are computed separately, each wavelength with its own n (§3.2), on the same grid and with the same time step. Those with the same wavelength share a run, and wavelengths that agree within 10⁻⁹ (relative) count as the same. A Source that is switched off gets none. The equation is linear, so the sum of the runs is the whole wave. All runs advance together: a chunk of about 25 ms is one for all of them, so that cancelling stays quick, and a Checkpoint holds the states of all of them at one step. Views, Previews and the Scope show the sum of their waves, apart from *By wavelength* in the Scope (§6). K wavelengths take about K times the time and the memory, and the estimates (§4.2) and limits count them.
- **Cancelling** takes effect after the current chunk of steps (well under 0.2 s). A cancelled Precompute keeps the Checkpoints it saved, and seeking works up to its last step. Rasterizing cannot be interrupted, and neither can going back to the moment for a changed view (see Previews), which takes at most as long as the longest seek. A Precompute that is cancelled before the worker gets to it does no work at all. So quick edits don't pile up.
- **Seek to step m:** load the nearest Checkpoint at or before m, then step forward. If the solver already sits between that Checkpoint and m (as in playback), it steps on from there instead. The result is the same, bit for bit.
- **Playback:** the shown step follows wall-clock time: step = start step + speed × steps per Period × elapsed seconds, where speed is in Periods per second of wall-clock time (0.25–20, default 5). At the target of 60 Frames per second this is speed × steps per Period / 60 steps per Frame on average, and the speed holds exactly even when Frames are dropped. (A fixed, rounded number of steps per Frame would play 30% slow at the default speed with 17.2 steps per Period at 10 cells per wavelength, and not at all at 0.25 Periods per second.) Playback stops at the last step. Play from there starts again at step 0.
- **What a Precompute depends on:** the Scene without its Probes and names, and the simulated duration. Any other change (names, Probes, display) leaves the Precompute valid. An Optical Axis counts only through the elements it places, so adding an empty one changes nothing. A node that is switched off doesn't count at all, so moving it starts no Precompute.
- **Automatic Precompute** (M2): starts 0.05 s after the last edit that changes what it depends on (0.5 s until WP3.5). A new edit cancels a running one. A toggle switches to a manual **Precompute** button. While a node or an Edge is dragged (§6), none starts, also not one that an earlier edit is waiting for: it follows after the release. One that already runs goes on. The toggle is a Simulation setting, so it is saved and can be undone. Switching it on starts a waiting Precompute at once. New and Open don't wait the 0.05 s, but they do obey the toggle and the limits below.
  - **Previews** (WP3.5): the new waves show before the Precompute has finished. As soon as it reaches the moment on screen, the views show that moment, and it looks exactly like the Frame of the finished run. If that takes longer than 0.2 s after the edit (or the button, or the end of a drag that held everything), the views show the waves on their way from then on, about every 33 ms. Then the Precompute runs to its end, and playback goes on from the same moment if it was playing.
    - The moment is a time, so the step follows from the new run's Δt. If it lies beyond the end of the new run, the Preview shows the end, as the finished run does.
    - Previews change nothing in the Checkpoints or in any bit of the result. Stopping exactly at the moment costs at most one launch (6 steps).
    - Zoom, size, Gain, scale mode and colormap reach the running Precompute. Once the moment has passed, a changed view is drawn again right after the next Checkpoint: the solver goes back to the moment, and then takes up that Checkpoint again. Until then the last image is stretched. If the view changes all the time, the Precompute takes at most about twice as long.
    - With the auto scale, the waves on their way are coloured with the largest value of the last Frame, relative to the Source amplitude. Otherwise the scale would jump with every Preview. At the moment itself it follows the image again.
    - A Preview belongs to one Precompute and is dropped when that is no longer the one the views wait for: after an edit, a failure, Cancel, or New and Open, however late it arrives.
  - **Outdated Frames** are greyed out, also in manual mode: old waves around a moved Lens would be a false picture. If new waves are on their way, an image may stay in colour for 0.2 s after the edit that made it Outdated, so that a quick Precompute replaces it without a flash of grey. More edits don't prolong this time. Where no new waves will come by themselves (manual mode, above 10 s, not enough memory, after a failure or Cancel), it is greyed out at once. Playback is disabled from the moment of the edit until the new Precompute has finished. If undo returns to exactly what the kept Checkpoints were computed from, they count again, without a new Precompute. They are kept until the next Precompute starts, so an undo later than 0.05 s usually computes again.
    They lose their colours and most of their contrast, and get wide diagonal stripes, because grey alone hardly shows where a colormap is black or white anyway. Until the next Precompute starts, their Checkpoints still exist, so they follow zoom, Gain and colormap. After that the last image is only stretched, until a Preview replaces it.
  - **The moment is kept.** After an edit the views show the same simulated time as before (or the end, if the new run is shorter), playing or paused as before. Only New and Open start at t = 0 and play.
  - **Cancelling by hand** leaves the part already computed playable, up to its last step, and the status bar says so. **Precompute** then computes all of it. A Precompute cancelled by an edit leaves nothing, unless it had already finished.
  - **Without a Source** nothing is Precomputed. The views show the Scene, without any waves, with a hint to drag in a Source. If there are Sources, but all are switched off, the hint says so, and how to switch one on.
  - **After a failure** the status bar says why. The next edit or the button tries again.
- **Limits** (M2), from the estimates of §4.2:
  - A Scene whose solvers alone need more GPU memory than the memory limit above is not Precomputed. The interface says how much it needs and how much it can have. Editing goes on as usual. The button can't override this limit, but it looks again, in case another program has freed memory. What the present grid and its Checkpoints take counts as free, since the new ones replace them. Where the driver can't be asked, 5 GB are assumed.
  - Above an estimated 10 s, the automatic Precompute does not start by itself. The status bar shows the estimated time, and the user presses **Precompute**. On a new machine the speeds (§4.2) are measured first, at the first start.

### 4.2 Estimates shown before a Precompute

- GPU memory of the solver of one wavelength = 22 bytes per cell, including the Sponge Layer: u^n and u^(n−1) twice and I as float32, and a material code of 2 bytes. To this come the lists of the Sources and other small arrays, together one block of 2 MiB. CUDA hands out memory in such blocks, so each array is rounded up to whole ones: 36 MiB at 1104² cells and 112 MiB at 2208².
- Checkpoint memory = 12 bytes per cell per Checkpoint, also in GPU memory and in whole blocks.
- **What is shown** as GPU memory is what the program takes in all: the solver, its Checkpoints and the CUDA context with the compiled kernels (93 MiB, once per process). The context never counts against the memory limit (§4.1), because it exists before the free memory is read. The images of the Frames are not included: they take 4 bytes per screen pixel, about 6 MiB, and 16 instead of 4 with *Colours of light*. Measured with NVML at 1024², 2048² and 4096², the estimate is right to 1 MiB (WP3.4), also with three wavelengths (WP4.4b).
- Precompute time = Scene set-up (rasterizing it, and loading its Medium and Sources onto the GPU) + the sum of the times per launch + Checkpoints × time to save one. A launch advances the waves by up to 6 steps and works on whole tiles of 40 × 72 cells, those that the active region (§3.3) touches. Its time is a fixed part + tiles × time per tile, and at least that of a launch on a tiny grid, where the CPU sets the pace. A shorter launch counts as a full one. The tiles per launch are known in advance, from the positions and start times of the Sources. Materials make no difference.
- Longest seek = time to load a Checkpoint + the longest recompute between two Checkpoints, with the same times per launch. A Checkpoint keeps the active region it was saved with, so the recompute works on the same tiles as the Precompute did.
- **Several wavelengths** (WP4.4b): the memory of the solver and of a Checkpoint, and the times of the launches, of saving and of loading count once for every run. Each run has its own active region, so a Source that starts late makes its own run cheap until then. The small arrays of all solvers share blocks. Only the Scene is set up for all at once: a further run adds about half the time of the first, because one pass of the rasterizer does all of them. The calibration measures this, too.
- Beyond 20 million time steps or 2³² cells there is no estimate, and no Precompute: the interface asks for a shorter duration or fewer cells.
- The speeds are measured once per machine and cached in the user's local cache folder: setting up a typical Scene, launches, and saving and loading Checkpoints, all at 1024² and 2048² visible cells, which separates the fixed parts from those that grow with the grid. A tiny grid gives the shortest launch. It takes 1.5 s.
- **Speeds measured while another program used the GPU correct themselves.** Then all estimates are too long, by up to 50% in one case. Nothing can make a Precompute faster than the machine allows, so one that is clearly faster than estimated shows it: less than 85% of the estimate, not counting the set-up, and only if at least 0.07 s were expected. The program then forgets the speeds and measures them again before the next Precompute, or at the next start, at most once per start. A Precompute that is slower than estimated shows nothing, because other programs, low clocks and Previews slow it down, too.
- **How good the time is** (WP3.4, medians of 5 runs one after another, nothing else on the GPU): the estimate for the examples is 1% below to 4% above the measured time at 1024², 0 to 2% below it at 2048², and 3% below it for the Lens at 4096². With two and three wavelengths it is between 1.5% below and 5% above (WP4.4b). The tests allow 10%.
- **After a pause the GPU is slower than estimated.** When it has had no work for 2 s, its driver lowers the clocks, and they rise again only after 0.2 to 0.5 s of load. So a single edit after a pause takes longer: the Lens at 1024² 0.24 to 0.34 instead of 0.08 s, at 2048² 0.7 to 0.76 instead of 0.51 s. Playback is too little work to prevent it (`studies/precompute_timing.py`). The estimate leaves this out, because it depends on what the GPU did before, and near the 10 s limit it makes little difference.

## 5. Data model and Project file

A Project is saved as **JSON**, with a top-level `format_version` integer. It stores only the description, never simulation results.

```
Project
├── format_version
├── scene
│   ├── extent (width, height)              [m]
│   ├── cell_size dx                        [m]
│   ├── design_wavelength                   [m]   vacuum; for n, the Sponge Layer and the Periods, and for Sources without their own
│   ├── edges: periodic_x, periodic_y; left/right/bottom/top ∈ {reflective, absorbing}
│   ├── optical_elements  (ordered = tree order; later wins in overlaps; each with an optional name, and enabled (bool))
│   │     ├── Lens:          pose, R1, R2 [m, ±∞ allowed], K1, K2 [–] (`conic_1`, `conic_2`), centre_thickness [m], clear_aperture [m], material
│   │     ├── Curved Mirror: pose, R [m], K [–] (`conic`), clear_aperture [m], thickness [m], material (reflective)
│   │     ├── Basic Shape:   pose, rectangle | circle | ellipse | polygon (local vertices) |
│   │     │                  diffraction grating (spacing, slit width, number of slits, thickness), material
│   │     └── Optical Axis:  pose, [ (gap [m], element), … ]
│   ├── sources: name, enabled, pose, amplitude, wavelength [m] (null = Design Wavelength),
│   │            shape (+ parameters, one_sided), time signal (+ parameters), start time
│   └── probes:  name, enabled, pose, length [m]
├── simulation: duration [s], auto_precompute (bool)
└── display:    field/intensity colormap, both also for several wavelengths, gain, scale mode (fixed | auto),
                intensity_gain and intensity_scale_mode (null = linked), playback speed, visible views
```

Geometry conventions:

- **Lens:** the local origin is midway between the two vertices on the axis, local +x is the direction light travels, and the vertices sit at ∓t/2. The radius sign follows optics convention: R > 0 when the centre of curvature lies on the +x side. A biconvex lens has R₁ > 0 and R₂ < 0, and a flat surface has R = ∞.
- **Curved Mirror:** the same frame as a Lens. The front surface (vertex at −t/2, radius R) is the reflecting one, and the rear surface is the front surface shifted by t along x, so the axial thickness is t everywhere. A mirror that is concave toward light arriving from −x has R < 0.
- **Conic constant K** (WP3.9): every surface of a Lens or Curved Mirror has one, 0 by default. At the height h above the axis the surface lies s(h) = h² / (R (1 + √(1 − (1 + K) h²/R²))) behind its vertex, [m²]/[m] = [m]. R is the radius of curvature at the vertex. K = 0 is a circle, −1 < K < 0 is an ellipse stretched along the axis, K > 0 one stretched across it, K = −1 is a parabola, and K < −1 a hyperbola. The surface must span the aperture: (1 + K) h² ≤ R² at the rim, which is always so for K ≤ −1. A flat surface ignores K, but keeps it. Polynomial terms are a deliberate omission.
- **Switched off:** `enabled` is `false`. On an Optical Axis the element keeps its Gap and its thickness, so the ones behind it stay in place. What is on a switched-off axis is off, whatever its own setting, which stays as it is. An element that is off must still suit the Design Wavelength (§3.2), so that it can be switched on at any time.
- **Basic Shape:** rectangle (width along local x, height along local y), circle and ellipse (semi-axes along local x and y) are centred on the local origin. Polygon vertices are given in the local frame and must not cross themselves.
- **Probe:** a segment of the given length along local y, centred on the Probe's position, like a Line Source.
- **Optical Axis:** each attached element's position is the axis origin plus the running sum, along the axis, of Gaps and element thicknesses. Its rotation is the axis angle. A Gap is measured from the rear vertex of the previous element to the front vertex of this one, and the first Gap is measured from the axis origin. Gaps are ≥ 0. For a Basic Shape, its local x-extent counts as its thickness, and its smallest local x is placed at the front. Attached elements store no Pose of their own: it is derived from the axis.
- **Material:** a reference to a Material Library entry. Custom n and absorbing σ are stored inline. A Lens needs a transparent Material and a Curved Mirror a reflective one. A Basic Shape takes any Material.

File encoding:

- Strict JSON. An infinite radius or focus distance is stored as `null`. Choices between kinds (element, geometry, Material, Source shape, time signal) are objects with a `"type"` key.
- Time signal parameters (ramp time, envelope width) and the start time are stored in s like everything else. The defaults of 3 and 2 Periods are converted when a Source is created. **An edit that changes the wavelength a Source emits rescales its ramp time and envelope width,** so that it keeps its number of oscillations: a new wavelength of its own, or a new Design Wavelength if it follows that. With the Spectrum, Periods of the Design Wavelength count when it is chosen or left, but a new Design Wavelength changes nothing. Start times and the duration stay as they are.
- A Source's `wavelength` is `null` if it follows the Design Wavelength, which is also the default of a missing key. The frequency is never stored. The cell size is read as it is written, whatever the wavelengths.
- `checkpoint_budget`, in `simulation`, was a setting until WP3.3. Older files still open: the key is read and ignored, and saving drops it. `format_version` stays 1.
- **`wildfire`**, as `field_colormap`, was the default until WP3.16 and is removed. Older files open with Red-Black-Blue, and saving writes that.
- Loading is strict: unknown keys, missing required keys, wrong types and invalid values are rejected with a message naming the place in the file. Keys with a default may be omitted.
- **Names** (M2) are optional text, not necessarily unique, and may be empty. They only label an entry in the Project tree. An attached element has its own name.
- **Linked display settings** (M2): `intensity_gain` and `intensity_scale_mode` are either both `null`, and the Intensity view uses `gain` and `scale_mode`, or both set, and `gain` and `scale_mode` belong to the Field view alone (§6).
- **`field_colormap_several`** and **`intensity_colormap_several`** (WP4.6), in `display`: the colormaps while more than one wavelength is in use. Missing, they are `"colours_of_light"`, so an older file with two wavelengths opens in colour.
- **`one_sided`** (WP2.5a), in the `shape` of a Line Source or Gaussian Beam: `true` or `false`. Without the key, the Source is two-sided, so older files keep their picture.
- **Missing keys of M3:** without `enabled` a node is on, and without a conic constant it is 0 (a circle).
- These keys all have defaults, so `format_version` stays 1 and files from M1 still load.
- **`spectrum`** (WP4.5), in `scene`: a list of objects with a `wavelength` [m], `enabled` and a `colour`, which is `"#rrggbb"` in sRGB, or `null` if it follows the wavelength. Missing, it is 630, 532 and 467 nm. At least one entry is on, and no wavelength is there twice. A Source's `wavelength` can be `"spectrum"`: it then emits all that are on, each with its full amplitude, and with the same ramp time or envelope width in s. A Source with a number as its `wavelength` can have a `colour` too.
- **`abbe_number`** (WP4.3), of a Custom n: `null` or missing if n is the same for all wavelengths.
- **Diffraction grating** (WP4.2), a Basic Shape: N slits of a given width with the spacing d along local y, between N + 1 bars, centred on the local origin. It is as long along local x as its thickness, and N d + (d − slit width) high. The slit width is less than d, and N is a whole number from 1 to 2,000. Only the bars are filled, exactly as if each were a rectangle: the slits keep what is beneath them. Nothing can be cemented to it, and it reflects no focal points.
  - **Bars on the grid.** Reflective bars are staircases, so with a spacing that isn't a whole number of cells some are a cell wider than others. The mean spacing stays right, and so do the orders. The pattern repeats after a few spacings, which sends a little light in between: 1% of what passes with d = 0.8 µm and 55 nm cells (14.5 cells), next to nothing with 14 or 15 cells, and 5% with 14⅓ cells, where the strongest direction in between has 3% of the brightest order. A tilt of 20° spreads it out (0.2%). Glass bars have smoothed sides.

**A new Project** (File → New, M2):

- **Scene:** no Optical Elements, Sources or Probes, all Edges absorbing, Design Wavelength 550 nm, 10 cells per wavelength (ADR 0005). It is exactly **three times as wide as it is high**, which suits optical setups laid out along x and the two views stacked above each other.
- **Size:** one cell per screen pixel in a fullscreen window with the default panels, so it depends on the screen, not on the current window size. The height is (plot width in device pixels) / 30 wavelengths, rounded to a whole number and kept within 34–133, and the width is three times that. A plot 1800 pixels wide gives 180 × 60 λ = 99 × 33 µm, 1800 × 600 cells. This is only a starting value: a saved Project opens the same on every computer.
- **Duration:** 1.5 times the time light takes to cross the Scene's width (270 Periods for 180 λ).
- **Playback speed:** 10 Periods/s. (The default for a file that doesn't state it stays 5.)

## 6. User interface (M2 onward)

The milestone that brings each part is in `docs/PLAN.md`.

Dark theme throughout: the window background, panels, menus, dialogs and controls, not only the plots. The system's own light or dark setting makes no difference.

**Menu bar.**
- **File:** New, Open, Open Recent (the last 8 files opened or saved), Save, Save As, Quit. New, Open and Quit first ask "Save changes?" when the Scene or the Simulation settings differ from the saved file. Starting the application without a file opens a new Project.
  - **Examples:** the Projects in `examples/`, by their titles. The tooltip of each says what it shows. They open without a file, so Save asks for a name and can't overwrite them. Like New, opening one doesn't count as an unsaved change, and it isn't listed under Open Recent. `uv sync` installs Wave Dojo from the repository itself, so the folder is there in every clone.
- **Edit:** Undo, Redo, Rename (F2), Duplicate, Delete, Move up, Move down, Switch off or Switch on (H), Reverse, Detach from axis, and Remove axis, keep elements. All but the first two act on the selected node and are also the context menu of the Project tree.
- **View:** show or hide each panel and view, fit the Scene, show or hide the Scene overlays, show or hide the grid cells, raw values, fullscreen (F11).
- **Help:** one window (F1) with the controls, the known limits (§1) and what the examples show. It is a window of its own that can stay open beside the editor, and Esc or F1 closes it. Its text is in `gui/help.md` and nowhere else: the README links to it, and the tooltips of the examples are taken from it.
- **Recovery copy:** after every edit the Project is also written to the user's local application folder. A normal exit removes the copy, and so does saving or undoing back to the saved state, as there is nothing to recover then. If one is left over from a crash, the next start offers to open it, to delete it, or to ask again next time. (A crash in the GPU driver ends the whole process.) An opened copy has unsaved changes, and Save writes to the file it came from. Every running copy of the application has its own recovery copy, and only those whose process has ended are offered.

**Layout.** Three sections: the Project tree above the Properties panel on the left, the views and the transport in the middle, the Builder on the right.
- The Project tree, the Properties panel and the Builder are Qt dock widgets. Every border between them, and between the two views, can be dragged. Each can be closed on its own and moved between left and right, but not floated as a separate window. The others take over the space of a closed one, and the View menu brings it back.
- When the left and right sections are both closed, the middle section fills the window.
- By default the left section is 400 px wide and the right one 280 px, which leaves plots about 1800 px wide on a fullscreen 2560 × 1440 screen.
- The layout is remembered per computer, not in the Project file: the panels, the split between the views, and the window's size and state (maximized, fullscreen). The first start is maximized. Which views are visible is part of the Project (§5).

**Left section.**
- **Project tree.** The root is the Project. Its fixed children are Scene, Simulation and Display. The groups Sources, Optical Elements (including Optical Axes and their attached elements) and Probes appear once they have entries. Entries can be renamed, duplicated, deleted, and moved up or down (context menu, Ctrl+Up/Down), which decides who wins in an overlap (§3.2).
  - Names need not be unique. Entries that would read the same are numbered in the tree ("Lens #1", "Lens #2"), and so are the names in messages. The number is not part of the name. A node without a name shows its type.
  - F2 or a double-click renames in place: Enter or Tab applies, Esc cancels.
  - **An eye** at the end of every line whose node can be switched off, crossed out if it is off. A click on it switches and leaves the selection alone. The names of all that the waves ignore are grey. An element on a switched-off axis is one of them, but its eye goes on showing its own setting, only paler.
  - Letters don't jump to the entry that begins with them, because H switches the selected node.
  - **Dragging an entry** changes the order, within its group or along its Optical Axis, as one undo step. The result is that of moving it up or down several times. A line shows where it would go. Beyond the ends of its list it goes to the end, so it never attaches or detaches. Esc cancels. A drag can't begin on an eye.
- **Properties panel** edits every property of the selected node and shows the derived values and warnings from §3.3 and §4.2.
  - Lengths are in µm, times in Periods (fs in brackets), angles in degrees, and an absorbing Material has its absorption length (§3.2).
  - A Source's ramp time and envelope width count in Periods of its own wavelength, or of the Design Wavelength if it emits the Spectrum. Its start time counts in Periods of the Design Wavelength, like the time slider and the duration, so that Sources with the same number start together.
  - The Scene's resolution is entered in cells per vacuum wavelength (the shortest in use, §3.3) and stored as the cell size. Any edit that changes the shortest wavelength (the Design Wavelength, a Source's wavelength, the Spectrum while a Source emits it, adding, duplicating or deleting a Source) keeps the cells per wavelength, so the cell size follows in the same edit. Only a Source that gets or leaves the Spectrum may change them (§3.3). If the shortest wavelength stays, so does the cell size, bit for bit. All other lengths stay as they are, and the times follow §5.
  - **Wavelength or frequency.** The Design Wavelength and every Source show both, f = c₀/λ in THz. The switch *Type in* chooses which one can be typed, by default the wavelength. The other is greyed out. The wavelength is stored, and switching changes nothing in the Project. The switch is a setting like *Relative position* below.
  - *Light* says what a Source emits: the Design Wavelength, its own wavelength, or the Spectrum. Typing a wavelength or frequency gives it its own. With the Spectrum, both fields are gone.
  - Where wavelengths differ, the Scene shows the shortest one with its Source, or says that it is from the Spectrum. Its cells per wavelength, and those inside an element, are those of the shortest wavelength with n at this wavelength: n falls with the wavelength in every glass, so that is where waves are shortest. A tooltip says that each wavelength is computed on its own.
  - If a glass has no data at the wavelength of a Source, the Scene, the element and the Source show a note with the range of the data and the n it has there (§3.2). Nodes that are switched off don't count.
  - **The Spectrum** (WP4.5) is a list in the Scene's properties: wavelength, colour and an eye for each entry, which can be added and deleted. The last one that is on can neither be deleted nor switched off, so a Source that is on always emits. *Add wavelength* takes the middle of the widest gap between 400 and 650 nm.
  - **Colours** (WP4.5) follow the wavelength until the user picks another one, and *Auto* goes back. The automatic one comes from the CIE 1931 colour-matching functions, turned into sRGB: negative parts are cut off and the largest is scaled to 1, so all are equally bright. Below 400 and above 650 nm it is the colour at this end. 630, 532 and 467 nm are exactly red, green and blue. A Source with its own wavelength has the same field. A wavelength has one colour in the whole Scene: what was picked in the Spectrum counts first, then the first Source in the tree. Colours change nothing in the waves, so a new one needs no Precompute. The views show them with the colormap *Colours of light* (§6). The source and licence of the table are in `app/CIE_xyz_1931_2deg_licence.txt`.
  - **Positions.** A button beside x and y puts the node at the middle of the Scene's width or height. *Relative position* shows and takes both as fractions of the Scene's width and height (0.2 is at 20%), with the µm in brackets. "20%" and "10 µm" can be typed either way. Metres are stored in both cases.
  - **Resizing the Scene**, by typing or with the mouse (see *The Edges of the Scene* below), leaves everything where it is. With *Scale positions* on, all Sources, Optical Elements and Probes keep their fraction of the width and height instead. Sizes and Gaps stay. The resize and the moves are one edit.
  - *Relative position*, *Scale positions* and *Type in* are the same for all nodes. They are remembered per computer, not in the Project, and can't be undone, as they change nothing by themselves.
  - **Invalid values.** The typed values are a Draft. While their combination is invalid (for example a clear aperture wider than twice a radius), the fields are marked red with the reason, and the Scene keeps its last valid state. Once the combination is valid, it is applied as one edit. Selecting another node drops an invalid Draft, and the status bar names the lost fields. Moving or rotating the node with the mouse or the arrow keys keeps it, unless the Draft is about the position, rotation or Gap itself. Dragging a shape handle, attaching and detaching drop it, and the status bar names the lost fields.
  - **When a typed value applies:** on Enter, on Tab, and when the user clicks elsewhere, never at a keystroke. Enter also leaves the field, unless something is to be corrected. Save, New, Open, Quit, the Precompute button and the actions on a node first apply what is being typed. Switching to another program doesn't.
  - **Esc** restores the text from before typing, then discards the Draft, then leaves the field. **Undo** takes back typing in the field, then discards the Draft, and only then takes back an edit.
  - **Numbers** may have a decimal comma or point, an exponent, spaces around them, and another unit of the same kind ("550 nm", "20 fs"). They arrive in the Project exactly as typed. Up to 10 digits are shown, and a value that was only looked at keeps all of its digits.
  - **One-sided** (§3.5) is a toggle of a Line Source and a Gaussian Beam. Its tooltip says what still leaves backwards. Changing a Source's shape makes a new one, which is one-sided.
  - **Infinite values:** a button beside the number, *Flat* for a surface and *Collimated* for a beam, switches it on and off. "∞" can also be typed.
  - No shortcut acts on the selected node or on playback while a text field has the keyboard. The mouse wheel scrolls the panel and never changes a dropdown.
  - Changing the kind of a Material, geometry, Source shape or time signal brings valid starting values for the Scene. Only the Materials that the element allows are offered.

**Middle section.**
- **Views.** The Field view is on top and the Intensity view below. Each has a header strip with its title, display controls, colour bar and close button (×). When one is closed the other fills the space. The last visible view can't be closed: in place of its × it has a button that brings the other one back.
- **Transport:** play/pause, restart from the beginning, a time slider in Periods (fs in brackets), and a speed control. **Clicking anywhere on the time slider jumps straight to that moment**, while playing or paused: playing continues from there, paused stays paused. Dragging scrubs, and holds playback until the release. At the very end there is nothing left to play, so it stays there.
- **Status bar:** what the Precompute does or waits for, in one sentence. On its right a progress bar and **Cancel** while one runs, the **Precompute** button (orange while everything waits for it), and the **Automatic** toggle (§4.1).
- **Display controls** for each view: colormap dropdown, Gain (a logarithmic slider from 0.01 to 100), an Auto button for the scale mode, the toggle that links the two views, and buttons for *Grid cells* and *Raw values* (below), which act on both views. The header needs at most 600 px of width. Below about 660 px the colour bar leaves out its unit, which its tooltip still gives. A click on one of its controls leaves the keyboard with the view.
  - Field view: Red-Black-Blue (default), Red-White-Blue, Icefire, Managua, Vanimo. All are exactly black or white at u = 0 and get steadily lighter, or darker, on both sides of it. A Project file keeps the colormap that it names. The largest difference in lightness between a crest and a trough of the same height, on the scale from 0 (black) to 100 (white):

    | Colormap | Crests, u = 0, troughs | Difference |
    |---|---|---|
    | Red-Black-Blue | red, black, blue | 0.6 |
    | Red-White-Blue | red, white, blue | 2.5 |
    | Icefire | red to pale orange, black, blue to pale green | 3.5 |
    | Managua | orange, black, light blue | 1.5. The easiest to tell apart with colour blindness |
    | Vanimo | pink, black, green | 5.4 |

    The last three are published colormaps, moved to exact black at the centre.
  - Intensity view: magma (default), jet, viridis, inferno, plasma. Magma is the default because its brightness rises evenly; jet's uneven brightness bands can create fringes that aren't in the data.
  - **Colours of light** (WP4.6), in both views: every wavelength in its colour, added up as light. All other colormaps show the sum of all waves.
    - *What is shown:* the Intensity view shows I, the Field view only the crests, max(u, 0), so that troughs and zero are black. The value of each wave in a pixel is the same as for the other colormaps, so where a zoomed-out view can't resolve the crests, they average to black.
    - *Adding up:* red, green and blue are each the sum over the wavelengths of the colour's share (as light, not as the number in sRGB) times the value. If the colours of all wavelengths together have more than 1 in a channel, all are divided by the largest such sum. The range goes from 0 to the same high end as for the other colormaps. Each channel is clamped there, so light that is too bright turns towards white, or yellow. Then it is converted to sRGB, which shows 1% of the light at 10% of the brightness: weak light is seen more easily than with the other colormaps.
    - *Auto scale:* it takes the largest of the three channels in the image.
    - *Choice:* each view remembers one colormap for a single wavelength in use, and one for several, which is *Colours of light* until the user picks another. In use is what is emitted: Sources and entries of the Spectrum that are off don't count. The dropdown shows and sets the one that applies now, and the Display settings in the Properties panel have both.
    - *The colour bar* goes from black over grey to white.
  - The sources and licences of all colormaps are recorded in `app/colormaps.py`, and the licence texts of the last three in `app/colormap_licences.txt`.
- **Gain** multiplies the amplitude. With A_max the largest Source amplitude, the **fixed scale** (default) spans ±A_max / Gain in the Field view and [0, A_max² / Gain²] in the Intensity view. The square makes a wave equally visible in both views at any Gain, because intensity goes with the amplitude squared.
- **Auto scale** sets the range from each Frame's own maximum over the part of the Scene shown in that view: ±max|u| / Gain and [0, max I / Gain²]. Where everything shown is 0, it falls back to the fixed scale. It hides that a wave fades, so it is not the default: after a Pulse has left, it shows the faint remains (reflections, in the end rounding errors) in full colour. Only the numbers at the colour bar tell.
- **Linked Gain and scale mode.** By default both views share one Gain and one scale mode. The toggle, shown in both headers, unlinks them, and each view then has its own, starting from the shared values. Linking them again takes those of the Field view. Under auto scale each view always uses its own maximum.
- **Colour bar:** a small horizontal bar in each view's header with the range now shown, in units of A_max (Field view) and A_max² (Intensity view). It belongs to the Frame on screen, not to the controls. Without a Frame it shows the colormap without numbers.
- **Zoom** with the mouse wheel, centred on the cursor. The two views are linked: zooming or panning one does the same to the other. When a view changes size, it keeps its centre and zoom, or keeps the whole Scene fitted if the user hasn't zoomed or panned since the last *Fit Scene*. The same holds when the Scene gets another size.

**The Scope**: a small window of its own that plots all Probes at the current moment.
- **Window.** It stays in front of the main window, can be moved anywhere, also to another monitor, and resized at its borders. Its size and place are remembered per computer. A place where its title bar can't be reached on any screen isn't used. The first place is the lower right corner of the views. The minimise button, or a double-click on the title bar, rolls it up to its title bar.
- **It opens** when there is a Probe more than before: from the Builder, a duplicate, an undo, or a file with Probes. A click on a Probe in the tree or a view brings it back, also when that Probe is selected already. Without Probes it closes. If all of them are switched off, it stays open and says so.
- **It never takes the keyboard**, not even when it is clicked. All keys stay with the main window, so every shortcut works while the Scope is used.
- **What it shows follows the views:** u above and intensity below, or only the one whose view is open. Every Probe that is on is a curve in both, in the colour of its line in the views. The horizontal axis is the position along the Probe in µm, 0 at its middle and positive toward its local +y, so widths can be compared. It is as long as the longest Probe. Where a curve has more than two samples per pixel, each pixel column shows the smallest and the largest one, so no false slow waves appear. Long Probes are drawn below short ones.
- **Scale:** in units of A_max and A_max², like the colour bars. It grows to a round number above the largest value seen, at least 0.001, and never shrinks by itself. The first waves of a new Precompute and a double-click reset it. The end of a Precompute whose Previews were shown doesn't, as its waves are the same. Gain and scale mode of the views don't matter.
- **Numbers** for the intensity of each Probe, while the Intensity view is open: its peak, the peak's position, and the width at half the peak, if it falls that far on both sides. The width reaches from the peak to the nearest place on each side where the curve falls to half. Pointing at a curve shows the value there. All are indicative only (ADR 0003).
- **By wavelength** (WP4.7): a button in the title bar splits the curve of the selected Probe into one for every wavelength, in the colours of the light and with peak, position and width for each. The other Probes, and all of them while no Probe is selected, show the sum of all waves. The button is greyed out with a single wavelength, and up whenever the program starts. A dark colour such as blue is made lighter, so that it can be seen on the dark ground.
- **Live:** the curves belong to the Frame or Preview on screen, come from the same step, and are greyed out with it. While a Probe is dragged they follow it, playing or paused, because a Probe doesn't change the waves. The Edit happens at the release, as always.
- **A Probe is sampled only inside the visible Scene**, at two points per cell. Its curve ends at the Edge.

**Right section: the Builder**, with three groups whose items are dragged onto a view:
1. **Optical Elements:** Lens presets (biconvex, plano-convex, biconcave, plano-concave, meniscus, aspheric), Curved Mirror (concave, convex, parabolic), and Basic Shapes (rectangle, circle, ellipse, polygon, Diffraction grating), plus an Optical Axis.
2. **Sources:** Point Source, Line Source, Gaussian Beam.
3. **Probes:** Probe.

An item's outline follows the cursor at its real size. Dropping adds and selects it.

- **Each item** has its name, a picture and a tooltip in plain words. The pictures of Lenses and Curved Mirrors show what they do to parallel light from the left, and are far more curved than the real ones. The panel scrolls when it is too short.
- **A drop** follows the rules for moving a node (see *Mouse and keyboard* and *Editing*): tidy step, centre line with its guide, Alt. The cursor holds the item at its Pose's position. Shift has no meaning here.
- **Only over a view:** the outline shows, in both views, while the cursor is over the plot of one, also over the empty space around the Scene. Anywhere else, or where another window covers the view, there is no outline and a drop adds nothing.
- **What ends a drag** is the same as for a node that is moved. Esc, losing the keyboard and a change of the Scene add nothing, and the selection stays.
- **A double-click** adds the item in the middle of what the views show, by the same rules. If that is beside the Scene, it goes to the middle of the part of the Scene in view. A single click only says in the status bar what to do.
- **A new node must be seen:** adding one shows the overlays again if they were hidden. The zoom stays. The views have the keyboard afterwards, so the arrow keys move the new node.
- **Typed values** are applied when the mouse is pressed on an item. An invalid Draft stays during the drag, and is dropped only when the new node is added and selected.
- **The hint** (§4.1): without a Source, both views say in words what to drag where, whether the waves then start by themselves or need the Precompute button, and how to open the Builder if it is closed.

The defaults follow the Scene height H and are rounded to the tidy step (see *Editing*):

| Item | Default |
|---|---|
| Lens presets | clear aperture 0.6 H, thin-lens focal length ±H from f = 1 / ((n − 1)(1/R₁ − 1/R₂)), which puts the numerical aperture near 0.3. Meniscus: R₁ = 0.4 H. Plano Lenses have their curved side toward −x, where the light comes from. The thinnest place (rim or centre) is 2 λ thick |
| Curved Mirrors | clear aperture 0.6 H, focal length H (radius 2 H), 2 λ thick |
| Aspheric Lens | flat front, clear aperture 0.6 H, focal length f = 0.6 H, R₂ = −(n − 1) f and K₂ = −n² (rounded to 4 decimals), which focuses parallel light that arrives on the flat side in one point, at f behind the rear vertex. Strongly curved, because a weak one can't be told from a circle. K₂ belongs to this n: it stays as it is when the glass or the Design Wavelength changes |
| Parabolic Mirror | clear aperture 0.8 H, focal length 0.35 H, K = −1. A circle would be about one wavelength off at the rim |
| Probe | length 0.6 H, upright |
| Optical Axis | horizontal, from the left Edge. Dropping it sets only the height, a double-click puts it on the centre line |
| Rectangle, circle, ellipse, polygon | rectangle 0.2 × 0.6 H, circle of radius 0.15 H, ellipse with semi-axes 0.1 and 0.2 H, equilateral triangle (a prism) with side 0.5 H |
| Line Source, Gaussian Beam | length 0.6 H, or waist 0.1 H and collimated. One-sided (§3.5) |
| Diffraction grating | spacing 1.45 λ (0.8 µm at 550 nm), slits half as wide, about 0.6 H high, exactly one wavelength thick, reflective. So there is one order on each side, at 43°, also for blue light |
| Material | N-BK7, or Custom n = 1.5 if the Design Wavelength is outside its valid range. Curved Mirrors are reflective |
| All Sources | Continuous Wave with the default ramp, amplitude 1, emitting toward +x, starting at t = 0 |

A new item is named after its type with the lowest free number ("Lens 1").

**Scene overlays**, drawn over the waves in both views. Every line has a thin dark halo, so it stays visible on any colormap (white outlines would vanish on Red-White-Blue).

| What | Drawn as |
|---|---|
| Edges | reflective white, absorbing violet, periodic yellow |
| Optical Element outlines | reflective white, absorbing violet, transparent light grey |
| Sources | cyan: a dot (Point Source), or a line with arrows in the emitting directions (Line Source and Gaussian Beam): one arrow toward local +x if it is one-sided, one each way if it is two-sided |
| Probes | a line in the Probe's own colour, that of its curve in the Scope: orange, blue, red, sea green, plum, then orange again. The colour follows from its place in the tree. What is switched off counts |
| Switched off | a paler, dashed outline, below all that is on. No focal points, and what is filled otherwise is hollow |
| Optical Axis | thin dashed grey line |
| Focal point | pink crosshair, open in the middle. A virtual one is paler and has broken arms. With an Optical Axis selected, each single Lens, cemented group and Curved Mirror on it has a colour of its own instead: sky blue, lemon, salmon, olive, then from the start again |
| Docking sign | where two neighbours on an Optical Axis touch: "=" if they are cemented, "≠" if their surfaces don't match. Light grey, and during a drag green or red on a dark disc, with "×" for a collision |
| Expected focus | small pink dot |
| Selected node | thicker outline and its handles |
| Overlaps | an amber warning triangle in the overlap, whose tooltip names both elements and says which one wins. It belongs to the present Scene, also before a Precompute, and the mouse goes through it |

- **Always the present Scene:** also over Outdated Frames. A Draft never shows.
- **Outlines show the true shape**, not the cells' staircase, and all of it, also where it reaches beyond the Scene. Curves deviate from it by at most 0.05 screen pixels at any zoom.
- **Sizes on screen don't change with the zoom:** line widths, a Point Source's dot, and the arrows, which start at the middle of a Source's line.
- An **Optical Axis** runs from its origin, where the first Gap begins, to the border of the Scene, or to the end of its last element if that is further.
- With the Scene selected in the tree, its Edges are the thicker lines.
- The overlays are shown whenever the program starts: the switch in the View menu isn't remembered.

**Focal points** (WP2.11, WP3.18). Every Lens and Curved Mirror with some power shows them. One on an Optical Axis shows them while it is selected, or while its axis is (below). With anything else selected, an axis shows none. Those of the selected one are a little larger.
- **The Focal point** (crosshair) is the textbook one, for rays close to the axis: 1/f = (n − 1) (1/R₁ − 1/R₂ + (n − 1) t / (n R₁ R₂)), at the distance f (1 − (n − 1) t / (n R₁)) behind the rear vertex, with n at the Design Wavelength. For light from the other side, −R₂ and −R₁ take the places of R₁ and R₂. A mirror has one, R/2 from its front surface. It is virtual where the light only seems to come from it: at a diverging Lens or a convex mirror, or inside the glass.
- **The Expected focus** (dot) is the brightest point on the axis for a plane wave along the axis that fills the whole aperture, at the Design Wavelength. It is calculated without the solver, from exact rays through both surfaces and the interference of what leaves the glass (`app/expected_focus.py`). Conic constants change it, but not the Focal point. A Lens has one on each side, for light from the other. They differ for an asymmetric Lens.
- **No dot** where the light spreads, where the brightest point is within a wavelength of the glass, or where it is less than 3.6 times as bright as the incident wave. That is twice what an empty slit reaches by diffraction alone. A half aperture above 1000 wavelengths isn't calculated.
- **Flat mirrors reflect them** (WP3.20, `app/flat_mirrors.py`). Where light on its way along an axis to a focal point meets a flat reflective side, the mark is the mirror image at that *surface*, and the light goes on in the reflected direction. This replaces the mark that the light never reaches. It holds for the Focal point and the Expected focus, for single elements, cemented groups and whole axes, and for up to 10 reflections in a row.
  - Flat sides are those of a reflective rectangle or polygon, and the front and back of a Curved Mirror with R = ∞, also when they are on an Optical Axis. They reflect only from outside. What is switched off, or beside the axis, does nothing. Virtual focal points aren't reflected, and Edges of the Scene don't count.
  - The name beside a crosshair says "reflected", its tooltip and a note in the Properties panel say by what.
  - While a flat mirror is selected, the focal points on Optical Axes that it reflects are shown, too. While it is dragged, turned or reshaped, all marks follow.
- **They ignore everything else in the Scene**, also the Sources that are there, and Lenses, curved mirrors or absorbers in the way. The Properties panel says so. Its calculated values are the focal length and the distance of each mark from the vertex on its side.
- **Of a whole Optical Axis**: while an axis is selected, crosshairs show the focal points of all its Lenses together, for rays close to the axis and at the Design Wavelength. The Properties panel gives the focal length and the distances from the outer vertices, or "afocal" with the magnification when parallel light leaves parallel (below). There is no Expected focus for them. The crosshairs of an afocal axis are infinitely far away, so there are none. Lenses that are switched off don't count. If anything else than a Lens is on the axis, there is no value, and the panel says why.
- **A cemented group counts as one Lens** (`app/contacts.py`): each of its members shows the crosshairs of the whole group, with its name ("Lens 1–3") beside them, and not its own. Alone in air they would be somewhere else, where no light goes. There is no dot for a group, because the Expected focus is only calculated for a single Lens. The Properties panel gives the focal length and the focal points of the group, and also the focal length of the Lens alone.
- **Whose they are:** with the axis selected, the common crosshairs are pink ("all 7 Lenses"). Those of every part, which is a single Lens, a cemented group or a Curved Mirror, are in the colour of the part, and the outlines of its elements have the same colour. The name stands beside each crosshair, with "virtual" where that is so. The dots are left out there. If there is only one part, its marks are the common ones. Names don't cover each other, and one without room is left out. The tooltip of every mark says whose it is, and what a virtual one means.
- **Afocal** (`app/ray_matrices.py`): rounded Gaps never make a telescope exactly afocal. It counts as afocal under two conditions. First, its focus is at least 2a²/λ away, with a the half width of the outgoing beam when the widest parallel beam enters that passes all clear apertures. Up to there, diffraction hides the focus (at most λ/4 of defocus, Rayleigh's limit). Second, angles grow by the same factor by which beams get narrower, within 10%, so that there is one magnification. The telescope of WP3.7 is afocal for Gaps from 324 to 335 µm. The magnification is that of angles, for light from the front, and negative if the image is upside down. A single Lens or cemented group always shows its own values.
- **Accuracy of the dot**, in % of f: for four Lenses (NA 0.2 to 0.4) and a mirror with Fresnel numbers a²/(λ f) of 8 or more (a: half aperture), the simulated focus is within 0.4% at 24 cells per wavelength, and 0.9% at 12 (WP4.3). The four Lenses are 0.5% off on average at 12 and 0.85% at 10, against 0.7% and 1.4% with the true n in the cells. The Presets in a new Project have Fresnel numbers around 3. The simulated focus of the Lenses with circles lies 0.4 to 2.7% closer than the dot at 20 cells per wavelength, and 0.8 to 3.0% (about 0.6 µm at most) at the usual 10. For the Concave Mirror it is 0.1% and 1.5%. Part of that is the grid. The rest is real and left out of the dot: the wave is weaker near the ends of a Line Source and along the rim of the glass. The brightness changes little over such a distance. **The Presets with conic surfaces** (WP3.9), both with an aperture angle far beyond that: for an Aspheric Lens (NA 0.5, f = 36 λ) the simulated focus lies 1.6% closer than the dot at 10 cells per wavelength, 1.3% at 12 and 0.9% at 24. The Preset in a new Project is smaller (f = 20 λ): 2.9% at 10 and 1.9% at 20. For the Parabolic Mirror (60° at the rim) it is 0.35%, 0.24% and 0.05%. A Lens as strong as that with circles is 3.4% off at 10 and still 2.7% at 32, so there the dot itself is wrong by that much.
- **For several wavelengths** (WP4.7, `app/chromatic_shift.py`): a Lens, cemented group or axis that is selected also shows a small crosshair at the Focal point of every wavelength in use, in the colour of the light and half as large as the pink ones. It is calculated with the true n(λ) of the glass, not the one corrected for the grid, and follows a drag. A flat mirror reflects it like the others. The panel gives the *Chromatic shift*, the distance between the Focal points of the longest and the shortest wavelength, for light from each side if they differ. All other marks, "afocal", the magnification and what attracts belong to the Design Wavelength.
  - A single wavelength that isn't the Design Wavelength has its crosshair, too, but there is no shift. There are no crosshairs if n is the same for every wavelength, for Curved Mirrors, and where there is no Focal point at the Design Wavelength.
- **The orders of a Diffraction grating** (WP4.2, WP4.7, `app/diffraction_orders.py`): while it is selected, thin rays in the colours of the light go from its middle to the border of the Scene at the angles sin θ = m λ/d, for every wavelength in use, or the Design Wavelength without a Source. Order 0 goes straight on for all of them, so it is one ray in their mixed colour, which is white for red, green and blue. They go on behind it, and with reflective bars also back in front of it. They hold for light that arrives along its own axis, and in vacuum, and ignore everything else in the Scene, also the direction of the Sources. The Properties panel lists the total height and the angles, and says so. A tooltip names the order. More than 10 orders on each side are neither listed nor drawn, and orders with |m| λ ≥ d don't exist.
  - The panel warns if d ≤ λ for a wavelength, because then there is only order 0, and if slits or bars are less than 4 cells wide.
  - Its outline has a line around every bar. Where a spacing is less than 8 px on the screen, it is one rectangle.
- The mouse goes through the marks. While a node is dragged, they follow its outline.

**Raw values.** A switch in the View menu and in both headers shows the values as the solver holds them, without interpolation: each cell has one colour. It acts on both views, is off whenever the program starts, and isn't saved in the Project.
- Zoomed out there is no averaging either. Each pixel shows one cell and skips others, which makes patterns that aren't in the waves (aliasing). The tooltip says so.
- The auto scale then takes the largest value among the cells that are shown, which is usually larger than that of the smoothed picture. The curves of the Scope are always interpolated.
- With the grid cells on, every colour ends exactly at the lines.

**Grid cells** (`app/grid_cells.py`). A switch in the View menu and in both headers shows the cells that the solver computes on, in both views, as lines between them and a shading over the waves.
- **They are the solver's own.** They are cut out of the Medium that the solver has loaded (§3.2), when a Frame is drawn, and nothing is rasterized for them. A cell (ix, iy) is drawn where it lies, from (ix, iy) dx to (ix + 1, iy + 1) dx. The waves on screen are interpolated between the cells' centres, unless raw values are on.
- **From 8 logical pixels per cell on.** Below that, a note in the lower left corner of the view says how much further to zoom in ("Grid cells: zoom in 14.4×").
- **The shading:**

  | Cell | Drawn as |
  |---|---|
  | vacuum | only its lines |
  | glass | grey, with an opacity of 0.7 (1 − 1/n²): 0.39 for n = 1.5. At a rim it is proportional to the area that is glass, because 1/n² is averaged by area. So a single grey can mean a weak glass or the rim of a strong one. With several wavelengths it is the n of the longest one |
  | reflective | opaque light and dark chequers, because u = 0 there. The outermost cells at a reflective Edge are reflective, too |
  | absorbing | violet, however strong it is, over the grey of the glass that a part of it may be |

- **The Sponge Layer isn't shown**, as in the images of the waves (§3.4).
- **They belong to the waves on screen**, not to the present Scene. While a node is dragged, they stay as they are, like the waves. Once the waves are greyed out, the cells are gone, and the note says that they come with the new waves. Previews have them already. Without waves there are none.
- The switch is off whenever the program starts: it isn't remembered, like that of the overlays. While it is off, no Frame asks for cells. It doesn't depend on the switch of the overlays: without the outlines, a rim can be seen better.

**Mouse and keyboard**, the same in both views:
- A click selects the topmost node: Sources, then Probes, then Optical Axes, each within 6 px of what is drawn, then the last Optical Element in tree order that contains the point (a Diffraction grating also with its slits). If there is none, an Optical Element whose outline is within 6 px, so that thin ones can be hit too. Edges are not hit.
  - What is switched off is hit only where nothing that is on can be, not even an outline nearby. Of two elements in the same place, the one that is off is selected in the tree. After that it can be dragged like any other.
- A press that moves by 5 px or more is a drag, however long it takes, and selects nothing. While the overlays are hidden, clicks don't change the selection.
- A click into a view first applies a value that is still being typed. In a text field, Esc works on the field (see *Properties panel*) and keeps the selection.
- A click on empty space or Esc deselects. One node is selected at a time, and the views, the Project tree and the Properties panel share the selection.
- Dragging the selected node moves it, and dragging an Edge resizes the Scene. Dragging anywhere else pans, so panning never moves an element by accident. Middle-drag always pans. Esc during a drag cancels it.
  - **The selected node counts, also where another one covers it:** a drag that begins anywhere on it moves it, whatever lies above. It was selected on purpose, maybe in the tree because it can't be clicked. A *click* there still selects the topmost node. "On it" is what a click could hit: inside an Optical Element, or within 6 px of what is drawn.
  - **Optical Axis:** when it is selected, a drag of its line or of any element on it moves the axis with everything on it.
  - **An attached element** that is selected itself:
    - A drag moves it along its axis. The others stay: one Gap grows and the other shrinks. With Shift, the ones behind move along and keep their Gaps. It stops where it touches its neighbour, with a Gap of exactly 0, "(limit)". The status bar shows the Gaps in front and behind, and the one in front is rounded to the tidy step.
    - **Docking** (WP3.18): a sign on the common edge says what letting go would do: green "=" cements both, red "≠" makes them touch with surfaces that don't match, red "×" makes them collide, also if only the rims do. The status bar says the same in words. The signs are what the grid makes of it (§3.2): a collision is an overlap of its Regions. Without a sign there is a Gap, however small it looks. What is switched off touches nothing and has no sign.
    - **Focal points during the drag:** what is dragged shows its focal points in pink, with Shift those of all dragged Lenses together. The Lenses in front and those behind show theirs, each together and in another colour. So one sees the two meet that the green ring is about.
    - Dragged more than 40 px away from the line, it detaches, and the others stay. For the rest of that drag it is free, and can be attached again anywhere: that is how it gets past its neighbour. With Shift it never detaches.
    - It has shape handles, but no rotation handle. The front vertex stays and a size keeps the Gaps, so a thicker element pushes the ones behind it back. All that moves is drawn during the drag.
    - The arrow keys move it along its axis like a drag without Shift, by one tidy step. Of the two pairs, only the one closer to the axis does something (both at 45°). They never detach it.
  - **Attaching:** an Optical Element that is moved or dropped within 6 px of an axis, measured from its Pose's position, jumps onto the line and turns to its direction, forwards or backwards, whichever is nearer. Backwards means that it is reversed (see *Editing*). Its outline shows this before the release. It goes where it is dropped, between the elements whose middles are in front of and behind its own. If there is too little room, it touches the one in front, and the ones behind move back just enough, with their Gaps unchanged.
    - The nearest axis wins, and an axis comes before the centre line. It attracts only from its origin on, also when it is switched off. An axis doesn't attract another one.
    - With Shift, an element slides on horizontally or vertically until it is on the line. An axis less than about 14° from that direction doesn't attract it.
  - **Sources and Probes** snap onto the line of an axis in the same way, but don't belong to it, and don't turn. New ones from the Builder take its direction.
- **The rotation handle**, an arrow bent into a circle on a dark disc, rotates the selected node about its Pose's position.
  - It lies 24 px beyond the outline, above the node in its own frame (local +y). Where that is outside the view, it goes below, in front (+x) or behind instead. If none of the four is in the view, because the node is larger than the view or mostly outside it, the handle sits at the border of the view. So it never covers a small node, and can be reached whenever a part of the node is in view. The two views can have it at different places.
  - A Point Source and a Circle have none, because a rotation makes no difference to them. Their angle can still be typed.
  - The node turns by the angle that the cursor goes around the Pose's position, so the distance only decides how finely.
- **Shape handles** (WP2.10) on the selected node change one size each. The Pose stays, so sizes grow evenly to both sides. They are white with a dark border: a small square for a length or a vertex, a small round one for a surface radius.

  | Node | Shape handles |
  |---|---|
  | Rectangle, circle, ellipse | width and height, radius, both semi-axes, each in the middle of its side |
  | Polygon | every vertex |
  | Diffraction grating | thickness, and the height, which adds and removes whole slits. The status bar says how many, and how high the grating is |
  | Lens | clear aperture in the middle of the rim, centre thickness at the rear vertex, R₁ and R₂ on their surfaces |
  | Curved Mirror | clear aperture, thickness and R, as on a Lens |
  | Line Source, Probe, Gaussian Beam | length at the end of the line. Waist at w₀ from the middle, where the amplitude is 1/e, not at the end of the line |

  - The size changes by what the cursor has moved since the press, so nothing jumps. A centred length grows twice as fast, and its handle stays under the cursor. Movement across a handle's direction does nothing.
  - **A radius is changed by bending its surface.** The handle sits at h = 0.7 of half the aperture (R₁ above the axis, R₂ below it) and moves along the node's x axis, while the vertex and the conic constant stay: R = (h² + (1 + K) s²) / (2 s) with the sag s at the handle. The conic constant has no handle. Within 3 px of s = 0 the surface becomes flat (R = ∞), and beyond that it curves the other way.
  - **Limits stop the drag:** a size stays at its last valid value, and the status bar adds "(limit)". Lengths are at least one tidy step, |R| at least √(1 + K) times half the aperture (half the aperture for a circle, one tidy step for K ≤ −1), and the surfaces of a Lens don't cross. A vertex stops before an edge would cross another one, but may be dragged past it to where nothing crosses.
  - **They don't get in the way.** A node whose longer side is under 40 px has none. Every other one can be moved by its middle: handles keep 16 px away from it, so that of a thinner node floats beside it with a short line. Handles keep 20 px away from each other. Where that is impossible at the first place, or this is outside the view, the opposite side of the node is used, and otherwise the handle is missing until the user zooms in. R₁ and R₂ are left out together. The handle that bends a surface doesn't float: where a deep mirror passes too close by its own middle, it is missing until the user zooms in. Both views can differ in this.
  - A click on a handle does nothing. Optical Axes and Point Sources have none. An attached element has its thickness handle only at the rear.
- **The Edges of the Scene** (WP3.17, `app/edge_dragging.py`) can be dragged to resize it, and a corner moves both of its Edges. The Scene needn't be selected for it.
  - **Where:** within 5 px of an Edge on both sides, and along it within 12 px of its end for the corner. A double arrow as the cursor shows the direction. What belongs to the selected node comes first, so a node, a handle or an Optical Axis at an Edge can still be dragged: select it first. A click on an Edge is a click like any other.
  - **The opposite Edge stays where it is on the screen.** The right and the top Edge do what a typed width or height does.
  - **The left and the bottom Edge:** the Scene always starts at (0, 0), so all nodes get another x or y by the same length, Optical Axes with everything on them. They stay where they are among each other and on the screen, and the numbers on the axes of the views move instead. Outdated waves stay with the nodes, too.
  - **Rounding:** with the right or top Edge, the size is a multiple of the tidy step. With the left or bottom Edge, the way is one, so that coordinates stay round. Out of the five tidy steps on either side it takes the one nearest to a whole number of cells: every 1.1 µm at 550 nm with 10 cells per wavelength. Otherwise the nodes would lie differently on the cells, and the waves would change a little. Alt switches rounding off, and Shift does nothing.
  - ***Scale positions*** counts for all Edges: every node keeps its fraction of the size, and it makes no difference to the Project which Edge was dragged. The nodes' outlines move along.
  - **During the drag** both views show the new Edges. The status bar shows the size, the cells, how long a Precompute will take, its GPU memory, and whether it will wait for the button or is too large. That is said, not forbidden, as for a typed size.
  - **Limits:** the Scene is at least one cell wide and high, "(limit)". What ends up outside stays in the Project.
  - **To make it much larger,** drag out of the view, or turn the mouse wheel during the drag.
- Shift keeps a move horizontal or vertical, and a rotation at multiples of 15°. In a move, the other coordinate stays exactly as it was, also off the tidy step. The same holds for a vertex, along the node's own axes. Other shape handles ignore Shift. Shift, Alt and Esc can be pressed at any time during the drag.
- Delete deletes, Ctrl+D duplicates, and the arrow keys move the selected node by one tidy step. The arrow keys do so only while a view has the keyboard: in the tree they walk through the entries, and in a text field they belong to the text. They add a step to the present position without rounding it.
- While dragging, only the outline moves. The edit happens on release. The node stays visible as a thin outline where the waves still see it, and the status bar shows the new position, angle or size, a size with its name from the Properties panel.
- **What ends a drag.** The release of the left button, also outside the window: the node or the Edge goes there, a node even beyond the Scene. Losing the keyboard (another program or a dialog comes to the front) cancels it, and so does a change of the Scene. Other mouse buttons and all other keys, Undo and Delete among them, do nothing until it is over.
- Over the selected node and over an Edge the cursor changes: arrows where a drag moves it, a hand on the rotation handle, a double arrow along the way of a shape handle (a cross on a vertex) or an Edge.

**Editing.**
- **Undo and redo** cover the Scene and the Simulation settings ([ADR 0006](adr/0006-undo-by-keeping-whole-projects.md)). Display settings are saved with the Project, but they are not undone and don't ask "Save changes?". Undo also restores the selection. Repeated arrow-key moves of the same node count as one edit.
- **Tidy step:** dragged positions are rounded to the tidy step, the number 1, 2 or 5 × 10ⁿ nearest to λ/5 (0.1 µm at 550 nm), and dragged rotations to 1° (shown from −180° to 180°). Dragged sizes and vertices are rounded to the tidy step too. A dragged radius goes to the largest step of 1, 2 or 5 × 10ⁿ that is no more than one screen pixel at its handle, but not below the tidy step: 34 µm or 150 µm with the whole Scene in view, and finer after zooming in. Alt switches rounding off. Typed values are never rounded.
- **Snapping:** the Scene's horizontal centre line attracts a node dragged or dropped within a few pixels of it (6 px, measured from the Pose's position), and shows as a green guide line while the node is on it. So does an Optical Axis (see *Attaching* above). Both come before other nodes (below) and the tidy step. A rotation snaps to 0°, 90°, 180° and −90° within ±3°, and a surface to flat within 3 px. Alt switches all of this off too, but it detaches nothing.
- **Delete** leaves nothing selected, so pressing it twice doesn't delete a second node.
- **Snapping to other nodes** (`app/snapping.py`), within 6 px. What snaps keeps its exact value and is not rounded. The status bar says what was found.
  - *Focal points:* a Point Source snaps to a Focal point or an Expected focus, and a Lens or Curved Mirror to where one of its own marks meets a Point Source. Two elements snap to where their Focal points meet, if the light of both comes from opposite sides: then one makes parallel what the other has focused. A Probe snaps with its middle to a Focal point or an Expected focus, also a virtual one, and keeps its direction and length. Nothing snaps to a Probe in this way. A green ring shows the place.
  - *On an Optical Axis* the Lenses act together: what is dragged snaps to where its front focal point meets the rear focal point of all Lenses in front of it. With Shift, what is dragged is the element with all those behind it. Without Shift, its rear focal point also meets the front focal point of all Lenses behind it, so the front one of two can be dragged too. A Point Source or Probe on the line sees all Lenses in front of it together, and all behind it. Where that is a single one, its Expected focus counts as well. The marks that a Lens among others would have on its own don't attract.
  - *Crossings* (WP3.19): where two Optical Axes cross, an element on one of them snaps with one of its Focal points, with Shift with a common one of all that are dragged, whatever way the light goes: a flat mirror there turns it. A Source or Probe on the line snaps there with its position. A flat mirror doesn't, because near an axis it attaches and turns to the axis's direction (see *Attaching*): it is put there with Alt. Both axes must be on and cross behind their origins, at more than about 1°, with no other element in between. A green ring shows the place.
  - *Reflected focal points* (WP3.20): where a flat mirror turns the light (see *Focal points* above), the reflected focal point attracts, and the other one doesn't. So elements on two different axes, or on none, snap to where their Focal points meet, if the light goes from one to the other. What is dragged may have its own light turned, too: a main mirror snaps to where its reflected focal point meets that of the eyepiece. A Point Source and a Probe snap to a reflected Focal point or Expected focus. A flat mirror between two elements on the same axis cuts them off from each other. A flat mirror that is dragged itself doesn't snap to put a focal point somewhere.
  - *Contact:* on an Optical Axis, an element snaps to a Gap of exactly 0 to its neighbour in front or behind, also when it is dropped or attached. With Shift, the front one of those that are dragged docks. It attracts also where the surfaces don't match, and the sign says so.
  - *Positions:* the x and the y of other nodes, each on its own. A green line leads to the other node. On an axis it is the place beside the other node, measured across the axis. An Optical Axis that is dragged itself snaps to positions only across its line, and only if it is horizontal or vertical. At any angle, it also snaps across its line to where it goes through a Focal point of something that isn't on it.
  - *Order:* an Optical Axis or the centre line decides the place across. Along it, or with Shift along the way that is left, contact and focal points come first, then positions, then the tidy step. Among equals the nearest wins. So a focal point a few pixels beside the centre line is reached only after zooming in.
  - *What doesn't attract:* what is switched off, what is outside the view with the cursor, what moves along with the node, the positions of elements on the same axis, and a place where the element doesn't fit between its neighbours. A double-click on a Builder item doesn't snap to other nodes, because nothing would show it beforehand.
  - There is no snapping to a grid, because the tidy step does that, nor to rims or equal distances.
- **Switched off:** a node can be switched off and on again, to see what it does. The waves ignore it, and so do the estimates, the warnings and the overlaps. The grid and the colour scale stay as if it were on, so that both pictures can be compared. It is an Edit like any other. A Draft in the Properties panel stays open.
  - The eye in the Project tree switches its own node. The menus and H switch the selected one. H works while a view or the tree has the keyboard, but not during a drag.
- **Reverse** turns an Optical Element front to back, as if it were rotated by 180°, but its Pose stays. A Lens gets R₁ = −R₂ and R₂ = −R₁ and exchanges its conic constants, a Curved Mirror gets −R and keeps its own, and a Polygon (−x, −y) for every vertex. Elements on an Optical Axis can't be rotated, so this is the way to turn them. The entry is greyed out for what would look the same afterwards: a symmetric Lens, a rectangle, a circle, an ellipse, a Diffraction grating.
- **Cementing**: a drag docks two Lenses, but never changes a surface. Where two attached Lenses touch (Gap 0, or one that counts as none, §3.2), a button beside the radius copies the neighbour's surface with its conic constant. Afterwards the two are independent. The button is grey where both have the same surface already. If the Lens is too thin or too high for the copied surface, the values wait in the Draft with the reason, like typed ones.
- **Duplicate** puts the copy right after the original in the tree, shifted by 0.05 H along +x (rounded to the tidy step) so that it doesn't hide behind it, at the same height. It gets the lowest free number in its name ("Lens 1" → "Lens 2", "Collimator" → "Collimator 2").
- Elements on an Optical Axis are moved by changing their Gap, not their Pose. Deleting or detaching one adds its Gap and thickness to the next Gap, and moving one up or down swaps two elements but not the Gaps, so in both cases the elements behind stay where they are. A duplicate takes the same Gap as its original and pushes the elements behind it back.
- **Detach from axis** gives the element a Pose where it is, right after the axis in the tree. **Remove axis, keep elements** does it for all, in the same order and in the place of the axis, and leaves nothing selected. Both change the order in the tree, and so maybe who wins in an overlap (§3.2). An element has its own on or off setting again, so one from a switched-off axis may be on.

## 7. Validation

These automated tests must pass before M1 is complete. Scenes are built in code, and tolerances reflect the qualitative fidelity target.

| # | Test | Pass criterion |
|---|---|---|
| V1 | Plane-wave speed | Measured phase velocity matches the scheme's own predicted (discrete) speed within 0.1% |
| V2 | Snell's law | Gaussian Beam at 30° onto a flat n = 1.5 half-space: refraction angle within 1° of 19.47°, for both the wavevector and the direction the energy flows (they differ slightly on the anisotropic grid). Measured at 16 cells per wavelength: 19.52° and 19.43° (WP4.3) |
| V3 | Lens focus | Plano-convex lens, n = 1.5, curved side toward a plane wave, Fresnel number ≥ 10, at the resolution warning threshold (§3.3): the intensity peak on the axis lies within 10% of f from the thick-lens (paraxial) focus. Exact 2D physics already puts it 3.8% of f short at numerical aperture 0.25 (spherical aberration, diffraction focal shift; `studies/lens_focus_reference.py`). Measured: 5.2% short (WP4.3) |
| V4 | Sponge Layer | Reflected amplitude of a Pulse < 2% at normal incidence and < 5% at 45° |
| V5 | Energy | Closed reflective box with reflective elements, some one cell thick, no damping: the scheme's discrete energy (with L as the kernel applies it, §3.3) drifts < 10⁻³ (relative) over 10,000 steps |
| V6 | Determinism | Two runs from the same Checkpoint are bit-for-bit identical after 1,000 steps |
| V7 | Grating | The first orders leave within 0.5° of sin θ = m λ/d, at normal incidence and with the grating rotated, where sin θ_in is added (WP4.2). Measured: 0.32° at most at 10 cells per wavelength. A wave on the grid is 0.5% too long there, which makes 0.27° at 43° |
| V8 | Prism | Each of 630, 532 and 467 nm is deviated within 0.5° of what Snell's law gives for its true n, with all three computed together, one run each. Measured (WP4.4a): 0.07°, 0.15° and 0.32° at 12 cells per 467 nm, in a glass with n = 1.7 and an Abbe number of 10, with the green light along the x axis in the glass |

**Against the float64 reference** (WP3.1, `tests/test_solver_reference.py`). A whole Scene with every kind of Material, Edge, Source shape and time signal runs for 500 steps on a solver and with a plain NumPy version of the same scheme in float64. Field and Intensity stay within 5·10⁻⁵ of their largest value. Measured: at most 8·10⁻⁶ on all six grid shapes. V1–V6 check the physics, this one the arithmetic: every solver has to pass both.

**A complete run against float64** (WP3.6, same file). The concave mirror at 1024² runs from start to end. The Field may drift by up to 3·10⁻⁴ of its largest value from the same scheme in float64, and the Intensity by up to 5·10⁻⁵. Measured: 1.9·10⁻⁴ and 3.2·10⁻⁵. A solver whose 1/n² is wrong by 2·10⁻⁶ fails.

**Known limit: float32 rounding adds up.** The drift grows about linearly with the number of steps, and it is about four times larger at 2048² than at 1024² for the same Scene: 8.1·10⁻⁴ (Field) and 1.3·10⁻⁴ (Intensity) at the end of the concave mirror's run. That is measured up to 2048². Expect more at 4096². It belongs to the number format, not to this solver: an independent float32 solver (git tag `last-taichi`) drifted equally far (Field: 1.9·10⁻⁴ at 1024² and 8.0·10⁻⁴ at 2048²), and at 2048² the two were only 0.6·10⁻⁴ apart. Both runs use the same float32 coefficients, so the rounding of those is not included. On screen the drift can't be seen at Gain 1, where one of 256 colour steps is 4·10⁻³ of the range.

## 8. Performance targets (RTX 2070 SUPER, 8 GB VRAM, 16 GB RAM)

- **Solver:** at least 40 G cell-updates/s on the Lens examples at 1024² and 2048², with the whole grid active. Measured (WP3.6): 43 and 45 G/s, and 46 G/s for a typical Scene at 4096² (WP3.2). It moves only about 6 bytes per cell-update, and the card runs at its power limit of 215 W. With one time step per pass over the memory, the memory's bandwidth would limit it to about 20 G/s (ADR 0007).
  - **Worst case:** at least 30 G cell-updates/s at 2048² and at 4096² (12 until WP3.6), with a random 1/n² in every cell, with and without an absorbing Material and Sources. Each cell then reads another entry of the table. Measured (WP3.6): 39 to 42 G/s at 2048² and 40 to 44 at 4096².
- **From an edit to the new waves** at the moment on screen (WP3.5), with that moment at 5% / 90% of the run: under 0.12 / 0.2 s at 1024² and under 0.17 / 0.65 s at 2048². Measured with the Lens, for edits in quick succession: 0.08 / 0.15 s and 0.12 / 0.55 s. **Not met after a pause of 10 s,** because of the GPU's clocks (§4.2): 0.11 / 0.40 s and 0.26 / 0.94 s.
- **Playback:** 60 Frames per second at 2048² and default speed, with the Scene overlays shown. 4096² is the stretch goal. Measured (WP2.9) with the whole editor fullscreen on 2560 × 1440, both views, all panels and a selected Lens: 62 Frames/s with the fixed and the auto scale, 95% of the intervals below 17.3 ms, the longest 48 ms. While a Lens with its focal points is reshaped (WP2.11, offscreen window of 1800 × 1000): 62 Frames/s. The interface may stand still for at most 0.05 s during a Precompute at 2048² (0.1 s until WP3.5). Measured (WP3.5): 9 ms after opening a Project, and 25 ms from an edit until the Precompute has ended. Nothing compiles any more, also not on a new grid.
- **Rasterization:** under 0.2 s at 2048² and under 1 s at 4096² for any Scene, warm (WP1.11). Measured with conic surfaces (WP3.14): at most 0.04 and 0.18 s. A Diffraction grating of 100 slits takes 0.03 and 0.13 s, and 0.16 and 0.39 s if it is tilted and as thick as the Scene (WP4.2). The first call in a process takes about 0.5 s more (importing Numba, loading its cached kernel), which the worker does when it starts. Three wavelengths at once keep the same limits: at most 0.04 s more than one at 2048², and 0.07 s at 4096² (WP4.4a).
- **Several wavelengths:** three waves at 2048² are stepped and drawn within a Frame of 1/60 s, with both views and five Probes at the default speed. Measured (WP4.4a), without the interface: 10.0 to 10.3 ms, 95% of the Frames under 11.8 ms, and 7.3 to 7.4 ms with one wave. **In the whole editor** (WP4.4b, offscreen at 1800 × 1000, both views, while the Lens is dragged): 62.6 Frames/s, 95% of the intervals under 17.7 ms, the longest 20 ms. With both views in *Colours of light* (WP4.6): 62.7 Frames/s, 95% under 19.9 ms, the longest 27 ms. Drawing takes as long as with the other colormaps. **K wavelengths take K times as long to compute.** The Lens at 2048² in light of 1 / 2 / 3 wavelengths: 0.51 / 1.01 / 1.50 s, and the longest seek 0.04 s for one and 0.13 s for three. After an edit with three, the first new waves are on screen after 0.23 s, and the moment itself after 0.23 / 1.58 s if it lies at 5% / 90% of the run. **Dragged in white light** (WP4.7, the same way): 62.6 to 62.8 Frames/s with a grating of 100 slits, 95% of the intervals under 17.2 ms, and 62.5 to 62.7 with a Lens and its crosshairs, under 18.1 ms.
- **The example with white light** (WP4.8, 5242 × 1979 cells, 8,989 steps, three wavelengths) is Precomputed by itself, so its estimate must stay below 10 s. Measured: 6.9 s, estimated 7.1 s. The longest seek takes 0.45 s, or by the estimate 0.6 s with only 5 GB of GPU memory free. It plays at 62.4 Frames/s, 95% of the intervals under 17.6 ms (offscreen at 1800 × 1000).
- **Scope:** playback stays at 60 Frames per second at 2048² with both views, the Scope and four Probes, also while a Probe is dragged. Measured (WP3.14) offscreen at 2560 × 1440 with five Probes, one along the whole beam and one across the whole Scene: 62.4 Frames/s, and 62.7 while one is dragged, 95% of the intervals under 18 and 19 ms. On the real screen only a shorter check in an 1800 × 1000 px window exists (WP3.10): 62.6 Frames/s in both cases.
- **Drags on an Optical Axis:** 60 Frames per second, too. Measured (WP3.14, offscreen at 2560 × 1440) on the telescope of 8400 × 1091 cells, with Shift, so that all Lenses behind move along: 62.3 to 62.6 Frames/s, also on a tilted axis.
- **Grid cells** have no target. Measured (WP3.14, the same way) at 8 px per cell in both views: 60.3 Frames/s.
- **Raw values** cost nothing: 62.3 Frames/s at 1024² in a window of 1800 × 1000, as without them (WP3.16).
- **Precompute:** the Lens example under 0.1 s at 1024² and under 0.55 s at 2048². Measured (WP3.3): 0.078 s, and 0.54 s (median of 30 runs, 0.51 to 0.59 s). That is with the GPU at work: after a pause of 2 s or more it takes 0.2 to 0.4 s longer (§4.2). At 4096² the examples take 3.8 to 5.6 s.
- **Seeking:** the longest under 0.1 s at 1024² and 2048², and under 0.35 s for the examples at 4096². Measured (WP3.3): 0.016 s, 0.058 s and 0.23 s (concave mirror), and at most 0.06 s from the time slider to the new Frame at 2048². With little GPU memory free there are fewer Checkpoints and seeks take longer: 0.58 s for the Lens at 4096² beside a program that takes 4 GB.

## 9. Open questions

Decide these when they become relevant, not before:

- **Sponge Layer at grazing incidence.** With W = 4λ the reflection is 5% at 70° and 33% at 80° (§3.4). A wider layer helps most: W = 6λ with σ_max = 0.75ω reflects 0.3% at 70° and 21% at 80° (WP1.15), for 50% more padding cells. A PML would remove the problem but is a deliberate omission (ADR 0003). Decided 2026-12-21: keep W = 4λ for now. Revisit if reflections from Edges are visible in practice. Decided 2026-12-23: not in M4.
- **Absorbing Optical Elements.** A sharp jump in σ partly reflects waves. Consider an optional internal ramp if this looks wrong. Decided 2026-12-23: not in M4.
- **Lateral offset (decenter) and tilt on an Optical Axis.** Not supported. Every attached element sits exactly on the axis, at its angle. Decided 2026-12-23: not in M3 and not in M4. A folded setup uses a free mirror and a second axis.
- **Anti-reflection coatings.** Glass reflects 4 to 6% at every surface (§1). A real coating is a quarter wavelength thick, about 2 cells at the default resolution. Decided 2026-12-23: not in M3 and not in M4. In the two showcases (WP3.7) the reflections cost light, a third on the axis of the Cooke triplet and about 30% in the telescope, and change the peaks of the triplet's foci by up to 9%. They don't hide what the showcases are about.
- **Licence of the colormap Wildfire.** The application no longer has it, but the prototype `reference/wave_taichi.py` still contains its data, taken from slanCM. Before publishing the repository, check the licence of the original (slanCM lists it under CMasher and scicomap), or take the data out there too.
