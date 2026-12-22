"""Sources on the grid: rasterize a Source and evaluate its time signal (SPEC §3.5; WP1.6, WP2.5a).

Pure Python and NumPy, with no Taichi. ``grid_source(source, medium, design_wavelength)`` turns a
model Source into a ``GridSource``: the cells it injects into, a strength and a delay per cell,
and its time signal. A GridSource also evaluates its own injection in float64, which is the
reference the GPU kernel is tested against.

**The source term is the derivative of the time signal.** A soft line source with
f = g(t) δ(x) emits u = (1/(2c)) ∫ g dt in each direction (1D Green's function). Feeding
g ∝ ds/dt therefore makes the emitted wave the time signal s itself, A s(t − |x|/c): no 90°
phase shift, and no static offset left behind, since ∫ ds/dt dt = s returns to 0. In 2D a
Point Source with a zero-mean source term also leaves no slowly fading wake of a net charge.

**Phase variable.** Time is measured as the local phase θ = ω (t − t_start) [rad], so one Period
is 2π. ds/dt = ω ds/dθ. A cell with delay δ [rad] sees the signal at θ − δ.

**Amplitude normalization** (SPEC §3.5), per Source, in the medium at the Source's position:

Both use the Laplacian's symbol Λ(k) = (4/dx²) Σ_axes g(s_i), s_i = sin²(k_i dx/2), with
g(s) = s + s²/3 for the fourth-order stencil (``scheme.stencil_symbol``), and the grid
wavevector k at which Λ(k) matches the frequency through the scheme's dispersion relation.

- Line Source and Gaussian Beam: the far-field plane wave of a long line has amplitude A. The
  continuum value g = 2 c A ds/dt is corrected for the grid by two exact factors, so the amplitude
  is right at any resolution, angle and sub-cell position:
  - the lattice factor k dx / S with S = (dx/2) ∂Λ/∂k along the normal at angle α
    = g'(s_x) sin(k_x dx) cos α + g'(s_y) sin(k_y dx) sin α (residue of the discrete Green's
    function at the grid wavevector k). Along an axis it is 1.0% at 10 cells per wavelength in
    vacuum and 2.6% in glass (n = 1.5), mostly from leapfrog's time error, which shifts k.
  - the array factor AF = |Σ W e^(−i k·x)| / Σ W of the deposited cell weights W. It accounts
    for the bilinear spreading of a line that does not run through cell centres:
    cos(k dx / 2) for a line exactly between two columns, 3.4% at 12 cells per wavelength.
- Point Source: amplitude A at one (local) wavelength, from the 2D Green's function
  (i/(4c²)) H₀⁽¹⁾(kr): g = 4 c² A / (ω |H₀⁽¹⁾(2π)|) ds/dt, divided by the grid's far-field
  factor (``point_source_far_field_factor``). A single-cell source radiates slightly
  anisotropically on the grid (``point_source_far_field_factor``).

**Geometry.** A Point Source injects into the single cell containing its position. A line is
sampled at 4 points per cell length, and each sample is spread bilinearly onto the four nearest
cell centres (cloud-in-cell). Samples outside the visible Scene are dropped (Sources are clipped
like Optical Elements), and so are reflective cells, which must stay at u = 0.

**Focus.** A Gaussian Beam with focus distance d delays each point of the line by
δ(s) = k (√(d² + s_end²) − √(d² + s²)) [rad], with k = n ω / c₀ the wavenumber in the medium at
the Source, so the line's ends fire first and every wavelet reaches the focus in phase.

**One-sided Sources** (WP2.5a). For u = A s(t − x/c) in front of the line and 0 behind it, the wave
equation needs f = c A s'(t) δ(x) − c² A s(t) δ'(x): half of the two-sided term above (the
monopole, which emits A/2 both ways) plus a dipole, which emits +A/2 forwards and −A/2 backwards.
[m/s · u/s · 1/m] = [m²/s² · u · 1/m²] = [u/s²]. Hence a GridSource has two strengths per cell, one
per unit of ds/dθ and one per unit of s.

On the grid, with M the monopole per cell and D a difference along the normal, the dipole is
−D M / G. An antisymmetric difference multiplies a plane wave exp(±i k·x) by ±i G with G real
(``_dipole_symbol``), and ds/dθ is i times s. So for a steady wave the two parts are exactly equal
in front and exactly opposite behind, whatever the angle, the resolution, the medium and the
sub-cell position of the line, and the normalization above holds unchanged. At other frequencies
G is off by the error of the difference, which is why it is of fourth order: a Pulse leaves 0.07%
backwards in vacuum at 10 cells per wavelength, against 0.35% with the second-order one.

A focused beam's delays tilt the wave of each part of the line by an angle φ, and G then holds the
component of k along the normal: G ≈ k dx cos φ. SPEC §3.5 lists what leaves backwards anyway.
"""

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from wave_dojo.model import (
    SPEED_OF_LIGHT,
    ContinuousWave,
    GaussianBeam,
    LineSource,
    PointSource,
    Pulse,
    Source,
    WavePacket,
)
from wave_dojo.solver.active_region import CellBox, SourceCells, closed_axes
from wave_dojo.solver.interface import Medium
from wave_dojo.solver.scheme import (
    COURANT_SQUARED,
    stable_time_step,
    stencil_symbol,
    stencil_symbol_slope,
)

LINE_SAMPLES_PER_CELL = 4  # [-] samples per cell length along a line Source
PULSE_CUTOFF_IN_WIDTHS = 8.0  # [-] a Pulse ends at t₀ + 8τ, where its envelope is below e^-32
PHASE_FIXED_POINT_STEPS = 2**32  # [-] the GPU counts the oscillation phase in 2π / 2^32 units
EULER_GAMMA = 0.5772156649015329  # [-] Euler–Mascheroni constant
# (offset in cells, weight) of the fourth-order central difference
# u'(x) dx ≈ Σ w_j (u(x + j dx) − u(x − j dx)), which makes a one-sided Source's dipole
DIFFERENCE_WEIGHTS = ((1, 8.0 / 12.0), (2, -1.0 / 12.0))  # [-]
DIPOLE_REACH = 2  # [-] cells per axis by which the dipole reaches beyond a line's own cells
STEEPEST_CANCELLED_RAY = math.radians(60.0)  # [rad] from the normal, see ``_with_dipole``
_RAY_ANGLES = 33  # [-] table size for the grid wavenumber over a focused beam's rays


class SignalKind(IntEnum):
    """The time signal of a GridSource. The values are the kind codes the GPU kernel uses."""

    CONTINUOUS_WAVE = 0
    PULSE = 1
    WAVE_PACKET = 2


# ============================================
# TIME SIGNALS (float64 reference)
# s(θ) for unit amplitude, θ = ω (t − t_start) [rad]; s = 0 for θ < 0 (SPEC §3.5).
# ============================================


def signal_value(
    kind: SignalKind, theta: np.ndarray, ramp_phase: float = 0.0, envelope_width: float = 0.0
) -> np.ndarray:
    """The time signal s(θ) [-] for unit amplitude.

    Args:
        kind: the time signal.
        theta: local phase θ = ω (t − t_start) [rad].
        ramp_phase: ω T_r [rad], Continuous Wave only.
        envelope_width: ω τ [rad], Pulse only. The Pulse is centred at θ₀ = 4 ω τ.
    """
    theta = np.asarray(theta, dtype=np.float64)
    started = theta >= 0.0
    if kind is SignalKind.CONTINUOUS_WAVE:
        ramp = np.where(
            theta < ramp_phase, np.sin(np.pi * theta / (2.0 * ramp_phase)) ** 2, 1.0
        )  # [-] r(θ)
        return np.where(started, np.sin(theta) * ramp, 0.0)
    if kind is SignalKind.PULSE:
        offset = theta - 4.0 * envelope_width  # [rad] θ − θ₀
        envelope = np.exp(-(offset**2) / (2.0 * envelope_width**2))  # [-]
        active = started & (offset <= PULSE_CUTOFF_IN_WIDTHS * envelope_width)
        return np.where(active, np.sin(offset) * envelope, 0.0)
    if kind is SignalKind.WAVE_PACKET:
        active = started & (theta <= 2.0 * np.pi)
        return np.where(active, np.sin(theta) * np.sin(theta / 2.0) ** 2, 0.0)
    raise ValueError(f"unknown signal kind {kind!r}")


def signal_rate(
    kind: SignalKind, theta: np.ndarray, ramp_phase: float = 0.0, envelope_width: float = 0.0
) -> np.ndarray:
    """ds/dθ [-], the derivative of ``signal_value`` with the same arguments. The source term
    is proportional to it."""
    theta = np.asarray(theta, dtype=np.float64)
    started = theta >= 0.0
    if kind is SignalKind.CONTINUOUS_WAVE:
        in_ramp = theta < ramp_phase
        ramp_angle = np.pi / (2.0 * ramp_phase)  # [1/rad]
        ramp = np.where(in_ramp, np.sin(ramp_angle * theta) ** 2, 1.0)  # [-] r
        ramp_rate = np.where(
            in_ramp, ramp_angle * np.sin(2.0 * ramp_angle * theta), 0.0
        )  # [1/rad] dr/dθ
        return np.where(started, np.cos(theta) * ramp + np.sin(theta) * ramp_rate, 0.0)
    if kind is SignalKind.PULSE:
        offset = theta - 4.0 * envelope_width  # [rad]
        envelope = np.exp(-(offset**2) / (2.0 * envelope_width**2))  # [-]
        active = started & (offset <= PULSE_CUTOFF_IN_WIDTHS * envelope_width)
        rate = (np.cos(offset) - offset / envelope_width**2 * np.sin(offset)) * envelope
        return np.where(active, rate, 0.0)
    if kind is SignalKind.WAVE_PACKET:
        # d/dθ [sin θ sin²(θ/2)] = d/dθ [(sin θ − sin θ cos θ)/2] = (cos θ − cos 2θ)/2
        active = started & (theta <= 2.0 * np.pi)
        return np.where(active, (np.cos(theta) - np.cos(2.0 * theta)) / 2.0, 0.0)
    raise ValueError(f"unknown signal kind {kind!r}")


def signal_duration(kind: SignalKind, ramp_phase: float = 0.0, envelope_width: float = 0.0):
    """Local phase θ [rad] after which the signal stays exactly 0, or None if it never ends."""
    if kind is SignalKind.CONTINUOUS_WAVE:
        return None
    if kind is SignalKind.PULSE:
        return (4.0 + PULSE_CUTOFF_IN_WIDTHS) * envelope_width
    return 2.0 * math.pi


# ============================================
# GRID SOURCE
# ============================================


@dataclass(frozen=True, kw_only=True, eq=False)
class GridSource:
    """A Source rasterized onto a Medium's grid: what a solver injects.

    At the step from n to n + 1 the solver adds, to u^(n+1) in each of its cells,

        strength · ds/dθ (θ(n) − delay) + value_strength · s(θ(n) − delay),
        θ(n) = ω Δt (n − start_steps),

    which is SPEC §3.3's Δt² f^n / (1 + σΔt/2). Cells are unique and never reflective.
    """

    cell_x: np.ndarray  # [-] int32 cell index ix
    cell_y: np.ndarray  # [-] int32 cell index iy
    strength: np.ndarray  # [u] float64, added to u^(n+1) per unit of ds/dθ
    value_strength: np.ndarray  # [u] float64, the same per unit of s: 0 unless one-sided
    delay: np.ndarray  # [rad] float64 phase delay ≥ 0 (Gaussian Beam focus), else 0
    signal_kind: SignalKind
    phase_per_step: float  # [rad] ω Δt, a whole number of 2π / 2^32 units
    start_steps: float  # [-] t_start / Δt
    ramp_phase: float = 0.0  # [rad] ω T_r (Continuous Wave)
    envelope_width: float = 0.0  # [rad] ω τ (Pulse)

    @property
    def cell_count(self) -> int:
        """Number of cells [-] the Source injects into (0 if it lies wholly outside the visible
        Scene or inside reflective cells)."""
        return int(self.cell_x.size)

    @property
    def envelope_centre(self) -> float:
        """θ₀ [rad] about which the oscillation phase is measured: 4 ω τ for a Pulse, else 0."""
        return 4.0 * self.envelope_width if self.signal_kind is SignalKind.PULSE else 0.0

    def local_phase(self, step_number: int) -> float:
        """θ(n) = ω (nΔt − t_start) [rad] in float64."""
        return self.phase_per_step * (step_number - self.start_steps)

    def increment(self, step_number: int) -> np.ndarray:
        """The float64 values [u] added to u^(n+1) in each cell at the step from n to n + 1."""
        theta = self.local_phase(step_number) - self.delay  # [rad] per cell
        rate = signal_rate(self.signal_kind, theta, self.ramp_phase, self.envelope_width)
        value = signal_value(self.signal_kind, theta, self.ramp_phase, self.envelope_width)
        return self.strength * rate + self.value_strength * value

    def active_steps(self) -> tuple[int, int | None] | None:
        """The steps n whose increment may be nonzero, (first, last), with last None for a
        Continuous Wave and one step of margin each way. None if the Source has no cells."""
        if self.cell_count == 0:
            return None
        first = math.ceil(self.start_steps) - 1  # θ(n) ≥ 0 from here on, minus a margin
        duration = signal_duration(self.signal_kind, self.ramp_phase, self.envelope_width)
        if duration is None:
            return max(first, 0), None
        last_theta = duration + float(self.delay.max())  # [rad]
        last = math.floor(self.start_steps + last_theta / self.phase_per_step) + 1
        return max(first, 0), last

    def phase_fixed_point(self) -> tuple[int, int]:
        """(increment, offset) of the oscillation phase θ(n) − θ₀ in units of 2π / 2^32, so that
        phase(n) = (n · increment + offset) mod 2^32 in exact unsigned 32-bit arithmetic.

        Set up in float64 here, so the GPU never handles a large time in float32 (SPEC §3.3).
        ``phase_per_step`` is already a whole number of these units (``grid_source``), so the
        increment is exact and the GPU phase never drifts from the float64 one.
        """
        periods_per_step = self.phase_per_step / (2.0 * math.pi)  # [-]
        increment = round(periods_per_step * PHASE_FIXED_POINT_STEPS) % PHASE_FIXED_POINT_STEPS
        offset_periods = (-self.phase_per_step * self.start_steps - self.envelope_centre) / (
            2.0 * math.pi
        )  # [-]
        offset_fraction = offset_periods - math.floor(offset_periods)  # [-] in [0, 1)
        offset = round(offset_fraction * PHASE_FIXED_POINT_STEPS) % PHASE_FIXED_POINT_STEPS
        return increment, offset


def quantized_phase_per_step(phase_per_step: float) -> float:
    """ω Δt [rad] rounded to a whole number of 2π / 2^32 units, the frequency every solver
    uses. It differs from the exact ω Δt by at most 2^-33 Periods per step, a relative
    frequency change below 1e-8 at any usable resolution."""
    unit = 2.0 * math.pi / PHASE_FIXED_POINT_STEPS  # [rad]
    return round(phase_per_step / unit) * unit


def source_increment(grid_sources, step_number: int, shape: tuple[int, int]) -> np.ndarray:
    """The dense float64 array [u] all Sources add to u^(n+1) at the step from n to n + 1."""
    increment = np.zeros(shape, dtype=np.float64)
    for grid_source_ in grid_sources:
        np.add.at(
            increment,
            (grid_source_.cell_x, grid_source_.cell_y),
            grid_source_.increment(step_number),
        )
    return increment


def active_source_cells(grid_sources) -> tuple[SourceCells, ...]:
    """Where the Sources write and from which step on, for the active region. Sources without
    cells are left out."""
    return tuple(
        SourceCells(
            CellBox(
                int(grid_source_.cell_x.min()),
                int(grid_source_.cell_x.max()) + 1,
                int(grid_source_.cell_y.min()),
                int(grid_source_.cell_y.max()) + 1,
            ),
            window[0],
        )
        for grid_source_ in grid_sources
        if (window := grid_source_.active_steps()) is not None
    )


# ============================================
# NORMALIZATION HELPERS
# ============================================


def hankel_zero_magnitude(argument: float) -> float:
    """|H₀⁽¹⁾(x)| = √(J₀(x)² + Y₀(x)²) [-] from the power series, for 0 < x ≤ 20.

    The series lose about two digits to cancellation at x = 2π, leaving ~1e-14 accuracy.
    """
    if not 0.0 < argument <= 20.0:
        raise ValueError(f"argument must lie in (0, 20], got {argument!r}")
    quarter_square = argument**2 / 4.0  # [-]
    bessel_j = 0.0
    neumann_sum = 0.0
    term = 1.0  # (−1)^k (x²/4)^k / (k!)²
    harmonic = 0.0  # H_k = 1 + 1/2 + … + 1/k
    for k in range(200):
        if k > 0:
            term *= -quarter_square / (k * k)
            harmonic += 1.0 / k
        bessel_j += term
        neumann_sum -= harmonic * term  # (−1)^(k+1) H_k (x²/4)^k / (k!)²
        if k > quarter_square and abs(term) < 1e-17:
            break
    bessel_y = 2.0 / math.pi * ((math.log(argument / 2.0) + EULER_GAMMA) * bessel_j + neumann_sum)
    return math.hypot(bessel_j, bessel_y)


POINT_SOURCE_HANKEL = hankel_zero_magnitude(2.0 * math.pi)  # [-] |H₀⁽¹⁾(k λ)|, kλ = 2π


def grid_wavenumber(
    angular_frequency: float, direction_angle: float, cell_size: float, refractive_index: float
) -> float:
    """The wavenumber k [rad/m] of a grid plane wave of angular frequency ω travelling at
    direction_angle [rad], from the scheme's dispersion relation
    sin²(ωΔt/2) = (cΔt/dx)² (g(s_x) + g(s_y)), s_i = sin²(k_i dx/2) (SPEC §3.3).

    Raises ValueError if the grid is too coarse to carry the frequency in that direction.
    """
    time_step = stable_time_step(cell_size)  # [s]
    target = math.sin(angular_frequency * time_step / 2.0) ** 2  # [-]
    courant_squared = COURANT_SQUARED / refractive_index**2  # [-]
    direction_x = abs(math.cos(direction_angle))  # [-]
    direction_y = abs(math.sin(direction_angle))  # [-]

    def residual(wavenumber: float) -> float:
        half_x = wavenumber * direction_x * cell_size / 2.0  # [rad]
        half_y = wavenumber * direction_y * cell_size / 2.0  # [rad]
        return (
            courant_squared
            * (stencil_symbol(math.sin(half_x) ** 2) + stencil_symbol(math.sin(half_y) ** 2))
            - target
        )

    # g rises with s, so the residual rises until the larger component reaches π per cell
    upper = math.pi / (cell_size * max(direction_x, direction_y))  # [rad/m]
    if residual(upper) < 0.0:
        raise ValueError(
            "the grid is too coarse for the wavelength of a Source: no plane wave of "
            f"ω = {angular_frequency:.6g} rad/s exists at dx = {cell_size:.6g} m, n = "
            f"{refractive_index:.6g}"
        )
    lower = 0.0
    for _ in range(200):  # bisection to the float64 resolution
        middle = 0.5 * (lower + upper)
        if middle in (lower, upper):
            break
        if residual(middle) < 0.0:
            lower = middle
        else:
            upper = middle
    return 0.5 * (lower + upper)


def point_source_far_field_factor(
    angular_frequency: float, cell_size: float, refractive_index: float
) -> float:
    """The grid's far-field amplitude of a single-cell source relative to the continuum
    Green's function, averaged over directions [-].

    In direction φ the far field of a 2D Green's function is 1 / (|∇Λ| √(2π r κ)) at the point
    of the dispersion contour Λ(k) = Ω²/c² whose normal points along φ, with Λ the Laplacian's
    symbol and κ the contour's curvature. Against the continuum (|∇Λ| = 2k, κ = 1/k) the
    amplitude ratio is √(4k / (|∇Λ|² κ)). In grid units (lengths in dx), with g the stencil's
    symbol (``scheme.stencil_symbol``), Λ_i = ∂Λ/∂k_i = 2 g'(s_i) sin k_i and
    Λ_ii = g''(s_i) sin² k_i + 2 g'(s_i) cos k_i:

    - along an axis (k_y = 0, so Λ_y = 0 and Λ_yy = 2): √(k dx / (g'(s) sin(k_g dx)));
    - along a diagonal (k_x = k_y = a = k_g dx/√2): √(√2 k dx / (g'(s) sin a · Λ_aa)) with
      Λ_aa = g''(s) sin² a + 2 g'(s) cos a and s = sin²(a/2).

    The two bound the anisotropy. Their mean is returned. At 10 cells per vacuum wavelength they
    are 1.0048 and 1.0064 in vacuum (±0.08% about the mean) and 1.013 and 1.021 in glass with
    n = 1.5 (±0.4%), against ±1.3% at 12 cells per wavelength with the 5-point stencil.
    """
    wavenumber_dx = refractive_index * angular_frequency / SPEED_OF_LIGHT * cell_size  # [-] k dx
    axis_dx = grid_wavenumber(angular_frequency, 0.0, cell_size, refractive_index) * cell_size
    axis_slope = stencil_symbol_slope(math.sin(axis_dx / 2.0) ** 2)  # [-] g'(s)
    axis_factor = math.sqrt(wavenumber_dx / (axis_slope * math.sin(axis_dx)))  # [-]
    diagonal_component = (
        grid_wavenumber(angular_frequency, math.pi / 4, cell_size, refractive_index)
        * cell_size
        / math.sqrt(2.0)
    )  # [-] a = k_x dx = k_y dx
    diagonal_slope = stencil_symbol_slope(math.sin(diagonal_component / 2.0) ** 2)  # [-] g'(s)
    diagonal_curvature_slope = 2.0 / 3.0  # [-] g''(s) of the fourth-order symbol s + s²/3
    second_derivative = diagonal_curvature_slope * math.sin(
        diagonal_component
    ) ** 2 + 2.0 * diagonal_slope * math.cos(diagonal_component)  # [-] Λ_aa in grid units
    diagonal_factor = math.sqrt(
        math.sqrt(2.0)
        * wavenumber_dx
        / (diagonal_slope * math.sin(diagonal_component) * second_derivative)
    )  # [-]
    return 0.5 * (axis_factor + diagonal_factor)


# ============================================
# RASTERIZATION
# ============================================


def _visible_region(medium: Medium) -> tuple[float, float, float, float]:
    """(x_min, x_max, y_min, y_max) [m] of the visible Scene in Scene coordinates."""
    if medium.visible_size is None:
        cells_x, cells_y = medium.shape
        return (
            medium.origin[0],
            medium.origin[0] + cells_x * medium.cell_size,
            medium.origin[1],
            medium.origin[1] + cells_y * medium.cell_size,
        )
    return 0.0, medium.visible_size[0], 0.0, medium.visible_size[1]


def _deposit_bilinear(medium: Medium, points_x, points_y, weights, delays):
    """Spread weighted points onto the four nearest cell centres (cloud-in-cell).

    Points outside the visible Scene are dropped. Indices wrap around, which is correct on a
    periodic axis and only ever reaches a reflective wall row on a non-periodic one.

    Returns unique (cell_x, cell_y, weight, delay) with weights summed and delays averaged by
    weight, cells sorted by linear index.
    """
    x_min, x_max, y_min, y_max = _visible_region(medium)
    inside = (points_x >= x_min) & (points_x <= x_max) & (points_y >= y_min) & (points_y <= y_max)
    points_x = points_x[inside]
    points_y = points_y[inside]
    weights = weights[inside]
    delays = delays[inside]
    cells_x, cells_y = medium.shape
    centre_x = (points_x - medium.origin[0]) / medium.cell_size - 0.5  # [-] cell-centre coords
    centre_y = (points_y - medium.origin[1]) / medium.cell_size - 0.5  # [-]
    lower_x = np.floor(centre_x).astype(np.int64)
    lower_y = np.floor(centre_y).astype(np.int64)
    fraction_x = centre_x - lower_x  # [-]
    fraction_y = centre_y - lower_y  # [-]
    all_index = []
    all_weight = []
    all_delay = []
    for shift_x, weight_x in ((0, 1.0 - fraction_x), (1, fraction_x)):
        for shift_y, weight_y in ((0, 1.0 - fraction_y), (1, fraction_y)):
            index_x = (lower_x + shift_x) % cells_x
            index_y = (lower_y + shift_y) % cells_y
            all_index.append(index_x * cells_y + index_y)
            all_weight.append(weights * weight_x * weight_y)
            all_delay.append(delays)
    linear_index = np.concatenate(all_index)
    weight = np.concatenate(all_weight)
    delay = np.concatenate(all_delay)
    keep = weight > 0.0
    linear_index = linear_index[keep]
    weight = weight[keep]
    delay = delay[keep]
    unique_index, inverse = np.unique(linear_index, return_inverse=True)
    cell_weight = np.bincount(inverse, weights=weight, minlength=unique_index.size)
    cell_delay = np.bincount(inverse, weights=weight * delay, minlength=unique_index.size)
    cell_delay = cell_delay / np.where(cell_weight > 0.0, cell_weight, 1.0)
    return unique_index // cells_y, unique_index % cells_y, cell_weight, cell_delay


def _cell_of(medium: Medium, point_x: float, point_y: float) -> tuple[int, int] | None:
    """The cell (ix, iy) containing a Scene point, or None outside the visible Scene."""
    x_min, x_max, y_min, y_max = _visible_region(medium)
    if not (x_min <= point_x <= x_max and y_min <= point_y <= y_max):
        return None
    cells_x, cells_y = medium.shape
    # cells of the visible Scene, so a point on its far boundary stays inside it
    first_x = round((x_min - medium.origin[0]) / medium.cell_size)
    first_y = round((y_min - medium.origin[1]) / medium.cell_size)
    last_x = round((x_max - medium.origin[0]) / medium.cell_size) - 1
    last_y = round((y_max - medium.origin[1]) / medium.cell_size) - 1
    index_x = math.floor((point_x - medium.origin[0]) / medium.cell_size)
    index_y = math.floor((point_y - medium.origin[1]) / medium.cell_size)
    index_x = min(max(index_x, first_x), last_x) % cells_x
    index_y = min(max(index_y, first_y), last_y) % cells_y
    return index_x, index_y


def _signal_parameters(source: Source, angular_frequency: float):
    """(kind, ramp_phase [rad], envelope_width [rad]) of a Source's time signal."""
    signal = source.time_signal
    if isinstance(signal, ContinuousWave):
        return SignalKind.CONTINUOUS_WAVE, angular_frequency * signal.ramp_time, 0.0
    if isinstance(signal, Pulse):
        return SignalKind.PULSE, 0.0, angular_frequency * signal.envelope_width
    if isinstance(signal, WavePacket):
        return SignalKind.WAVE_PACKET, 0.0, 0.0
    raise TypeError(f"unknown time signal {type(signal).__name__}")


def grid_source(source: Source, medium: Medium, design_wavelength: float) -> GridSource:
    """Rasterize a Source onto a Medium's grid, with its amplitude normalized (SPEC §3.5).

    Args:
        source: the model Source (Pose, amplitude, shape, time signal, start time).
        medium: the grid it is injected into.
        design_wavelength: [m] in vacuum. The Source emits it unless it has a wavelength λ of its
            own. Everything below uses the Source's ω = 2π c₀ / λ, so the amplitude is right and
            a one-sided Source cancels backwards at each Source's own wavelength.
    """
    if not isinstance(source, Source):
        raise TypeError(f"expected a Source, got {type(source).__name__}")
    wavelength = source.emitted_wavelength(design_wavelength)  # [m]
    angular_frequency = 2.0 * math.pi * SPEED_OF_LIGHT / wavelength  # [rad/s]
    time_step = medium.time_step  # [s]
    pose = source.pose
    kind, ramp_phase, envelope_width = _signal_parameters(source, angular_frequency)

    # the medium at the Source's position sets c and k for the normalization and the focus
    centre_cell = _cell_of(medium, pose.x, pose.y)
    centre_coefficient = (
        float(medium.coefficient[centre_cell]) if centre_cell is not None else 1.0
    )  # [-] 1/n²
    if centre_coefficient <= 0.0:
        centre_coefficient = 1.0  # a Source centred in a mirror: its cells are dropped anyway
    refractive_index = 1.0 / math.sqrt(centre_coefficient)  # [-]
    step_coefficient = COURANT_SQUARED * centre_coefficient  # [-] C = c²Δt²/dx² at the Source
    wavenumber = refractive_index * angular_frequency / SPEED_OF_LIGHT  # [rad/m] k = n ω / c₀

    shape = source.shape
    if isinstance(shape, PointSource):
        if centre_cell is None:
            cell_x = np.zeros(0, dtype=np.int64)
            cell_y = np.zeros(0, dtype=np.int64)
        else:
            cell_x = np.array([centre_cell[0]])
            cell_y = np.array([centre_cell[1]])
        delay = np.zeros(cell_x.size)  # [rad]
        value_strength = np.zeros(cell_x.size)  # [u]
        # Δt² f = Δt² (4c² A / (ω |H₀|)) ω ds/dθ / dx² = 4 C A / |H₀| · ds/dθ, divided by the
        # grid's mean far-field factor
        far_field_factor = point_source_far_field_factor(
            angular_frequency, medium.cell_size, refractive_index
        )  # [-]
        strength = np.full(
            cell_x.size,
            4.0 * step_coefficient * source.amplitude / (far_field_factor * POINT_SOURCE_HANKEL),
        )  # [u]
    elif isinstance(shape, LineSource | GaussianBeam):
        cell_x, cell_y, strength, delay = _line_cells(
            source, medium, step_coefficient, wavenumber, angular_frequency, refractive_index
        )
        value_strength = np.zeros(cell_x.size)  # [u]
        if shape.one_sided and cell_x.size > 0:
            cell_x, cell_y, strength, value_strength, delay = _with_dipole(
                source,
                medium,
                (cell_x, cell_y, strength, delay),
                angular_frequency,
                refractive_index,
            )
    else:
        raise TypeError(f"unknown Source shape {type(shape).__name__}")

    # drop reflective cells (u must stay 0 there) and divide by (1 + σΔt/2) per cell
    sponge_x, sponge_y = medium.sponge_damping
    damping = (
        medium.damping[cell_x, cell_y].astype(np.float64)
        + sponge_x[cell_x].astype(np.float64)
        + sponge_y[cell_y].astype(np.float64)
    )  # [1/s] absorbing Materials plus Sponge Layer (Sources are clipped at the visible Scene)
    half_damping = damping * (time_step / 2.0)  # [-]
    transparent = medium.coefficient[cell_x, cell_y] > 0.0
    strength = strength / (1.0 + half_damping)
    value_strength = value_strength / (1.0 + half_damping)
    return GridSource(
        cell_x=cell_x[transparent].astype(np.int32),
        cell_y=cell_y[transparent].astype(np.int32),
        strength=strength[transparent],
        value_strength=value_strength[transparent],
        delay=delay[transparent],
        signal_kind=kind,
        phase_per_step=quantized_phase_per_step(angular_frequency * time_step),
        start_steps=source.start_time / time_step,
        ramp_phase=ramp_phase,
        envelope_width=envelope_width,
    )


def _line_cells(
    source: Source,
    medium: Medium,
    step_coefficient: float,
    wavenumber: float,
    angular_frequency: float,
    refractive_index: float,
):
    """Cells, strengths [u] and delays [rad] of a Line Source or Gaussian Beam."""
    shape = source.shape
    pose = source.pose
    cell_size = medium.cell_size  # [m]
    length = shape.length  # [m]
    sample_count = max(1, math.ceil(length / cell_size * LINE_SAMPLES_PER_CELL))
    sample_spacing = length / sample_count  # [m]
    along = -length / 2.0 + (np.arange(sample_count) + 0.5) * sample_spacing  # [m] local y = s
    tangent_x = -math.sin(pose.angle)  # [-] the line runs along local y
    tangent_y = math.cos(pose.angle)  # [-]
    points_x = pose.x + along * tangent_x  # [m]
    points_y = pose.y + along * tangent_y  # [m]
    if isinstance(shape, GaussianBeam):
        profile = np.exp(-(along**2) / shape.waist**2)  # [-]
        focus = shape.focus_distance  # [m]
    else:
        profile = np.ones(sample_count)
        focus = math.inf
    if math.isinf(focus):
        sample_delay = np.zeros(sample_count)  # [rad]
    else:
        half_length = length / 2.0  # [m]
        sample_delay = wavenumber * (
            math.hypot(focus, half_length) - np.hypot(focus, along)
        )  # [rad] ≥ 0: the ends fire first
    # line density deposited per unit area: W [1/m] = Σ (sample length × bilinear weight) / dx²
    sample_weight = sample_spacing * profile / cell_size**2  # [1/m]
    cell_x, cell_y, cell_weight, cell_delay = _deposit_bilinear(
        medium, points_x, points_y, sample_weight, sample_delay
    )
    if cell_x.size == 0:
        return cell_x, cell_y, np.zeros(0), np.zeros(0)

    # lattice factor and array factor along the normal (local +x), SPEC §3.5 normalization
    normal_angle = pose.angle  # [rad]
    grid_k = grid_wavenumber(angular_frequency, normal_angle, cell_size, refractive_index)
    grid_k_x = grid_k * math.cos(normal_angle)  # [rad/m]
    grid_k_y = grid_k * math.sin(normal_angle)  # [rad/m]
    slope_x = stencil_symbol_slope(math.sin(grid_k_x * cell_size / 2.0) ** 2)  # [-] g'(s_x)
    slope_y = stencil_symbol_slope(math.sin(grid_k_y * cell_size / 2.0) ** 2)  # [-] g'(s_y)
    lattice_sum = slope_x * math.sin(grid_k_x * cell_size) * math.cos(
        normal_angle
    ) + slope_y * math.sin(grid_k_y * cell_size) * math.sin(
        normal_angle
    )  # [-] S = (dx/2) ∂Λ/∂k along the normal
    centre_x = medium.origin[0] + (cell_x + 0.5) * cell_size  # [m] (wrapped cells: the phase
    centre_y = medium.origin[1] + (cell_y + 0.5) * cell_size  # [m]  only matters locally)
    phase = grid_k_x * (centre_x - pose.x) + grid_k_y * (centre_y - pose.y)  # [rad]
    array_factor = abs(np.sum(cell_weight * np.exp(-1j * phase))) / np.sum(cell_weight)  # [-]
    # Δt² f = 2 C S (dx W) A / AF · ds/dθ  (see the module docstring)
    strength = (
        2.0
        * step_coefficient
        * lattice_sum
        * (cell_size * cell_weight)
        * source.amplitude
        / array_factor
    )  # [u]
    return cell_x, cell_y, strength, cell_delay


def _antisymmetric_symbol(phase_per_cell: np.ndarray) -> np.ndarray:
    """D(k dx) [-] = Σ 2 w_j sin(j k dx) of ``DIFFERENCE_WEIGHTS``: the difference along one axis
    multiplies a plane wave exp(i k x) by i D. D → k dx on a fine grid."""
    return sum(
        2.0 * weight * np.sin(offset * phase_per_cell) for offset, weight in DIFFERENCE_WEIGHTS
    )


def _dipole_symbol(
    source: Source,
    medium: Medium,
    cell_x: np.ndarray,
    cell_y: np.ndarray,
    angular_frequency: float,
    refractive_index: float,
) -> np.ndarray:
    """G [-] per cell of the line: the dipole's response to the backward wave of that part of the
    line, G = |cos α D(k_x dx) + sin α D(k_y dx)| with k its grid wavevector.

    The delays of a focused beam give each part of the line a wave along its own ray, at the angle
    φ from the normal, and a backward one *mirrored* in the line, at 180° − φ: both keep the
    component of k along the line. So G ≈ k dx cos φ, and a collimated beam has φ = 0.
    """
    pose = source.pose
    cell_size = medium.cell_size  # [m]
    focus = getattr(source.shape, "focus_distance", math.inf)  # [m]
    if math.isinf(focus):
        ray_angle = np.zeros(cell_x.size)  # [rad] φ
        wavenumber = np.full(
            cell_x.size,
            grid_wavenumber(angular_frequency, pose.angle, cell_size, refractive_index),
        )  # [rad/m]
    else:
        centre_x = medium.origin[0] + (cell_x + 0.5) * cell_size  # [m]
        centre_y = medium.origin[1] + (cell_y + 0.5) * cell_size  # [m]
        along = (centre_y - pose.y) * math.cos(pose.angle) - (centre_x - pose.x) * math.sin(
            pose.angle
        )  # [m] local y
        ray_angle = np.clip(
            -np.arctan2(along, focus), -STEEPEST_CANCELLED_RAY, STEEPEST_CANCELLED_RAY
        )  # [rad] φ
        # the grid's wavenumber hardly depends on the direction, so a small table is enough
        table_angle = np.linspace(ray_angle.min(), ray_angle.max(), _RAY_ANGLES)  # [rad]
        table = [
            grid_wavenumber(
                angular_frequency, pose.angle + math.pi - angle, cell_size, refractive_index
            )
            for angle in table_angle
        ]  # [rad/m]
        wavenumber = np.interp(ray_angle, table_angle, table)  # [rad/m]
    backward_angle = pose.angle + math.pi - ray_angle  # [rad]
    phase_x = wavenumber * np.cos(backward_angle) * cell_size  # [rad] per cell
    phase_y = wavenumber * np.sin(backward_angle) * cell_size  # [rad] per cell
    return np.abs(
        math.cos(pose.angle) * _antisymmetric_symbol(phase_x)
        + math.sin(pose.angle) * _antisymmetric_symbol(phase_y)
    )


def _with_dipole(
    source: Source,
    medium: Medium,
    line: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    angular_frequency: float,
    refractive_index: float,
):
    """Make a line's Source term one-sided (module docstring): halve it and add the dipole.

    Rays steeper than ``STEEPEST_CANCELLED_RAY`` are cancelled as if they had that angle, because
    1/cos φ would grow without limit for a focus very close to the line.

    The dipole of a cell reaches ``DIPOLE_REACH`` cells along each axis, but like the stencil never
    past a reflective cell, nor around the grid on an axis that is closed.

    Args:
        line: (cell_x, cell_y, strength [u], delay [rad]) of the two-sided line.

    Returns (cell_x, cell_y, strength [u], value_strength [u], delay [rad]) with unique cells.
    """
    cell_x, cell_y, strength, delay = line
    transparent = medium.coefficient[cell_x, cell_y] > 0.0
    cell_x = cell_x[transparent]
    cell_y = cell_y[transparent]
    monopole = 0.5 * strength[transparent]  # [u] per unit of ds/dθ
    delay = delay[transparent]
    if cell_x.size == 0:
        return cell_x, cell_y, monopole, monopole, delay
    dipole = monopole / _dipole_symbol(
        source, medium, cell_x, cell_y, angular_frequency, refractive_index
    )  # [u] per unit of s

    # every contribution is a phasor: real part per unit of s, imaginary part per unit of ds/dθ
    # (for s = sin θ = Im e^(iθ), ds/dθ = Im i e^(iθ))
    cells_x, cells_y = medium.shape
    closed = closed_axes(medium.reflective_mask)
    all_index = [cell_x * cells_y + cell_y]
    all_phasor = [1j * monopole]  # [u]
    all_delay = [delay]
    normal = (math.cos(source.pose.angle), math.sin(source.pose.angle))  # [-]
    for axis, normal_component in enumerate(normal):
        if abs(normal_component) < 1e-12:  # a line along an axis: cos 90° is not quite 0
            continue
        for direction in (1, -1):
            reached = np.ones(cell_x.size, dtype=bool)
            for offset, weight in DIFFERENCE_WEIGHTS:
                target = [cell_x, cell_y]
                shifted = target[axis] + direction * offset
                if closed[axis]:
                    reached = reached & (shifted >= 0) & (shifted < medium.shape[axis])
                target[axis] = shifted % medium.shape[axis]
                # minus the derivative of the line's profile: + in front, − behind
                contribution = direction * weight * normal_component * dipole  # [u]
                all_index.append((target[0] * cells_y + target[1])[reached])
                all_phasor.append(contribution[reached].astype(complex))
                all_delay.append(delay[reached])
                reached = reached & (medium.coefficient[target[0], target[1]] > 0.0)
    phasor = np.concatenate(all_phasor)  # [u]
    contribution_delay = np.concatenate(all_delay)  # [rad]
    unique_index, inverse = np.unique(np.concatenate(all_index), return_inverse=True)

    def per_cell(values: np.ndarray) -> np.ndarray:
        return np.bincount(inverse, weights=values, minlength=unique_index.size)

    # one delay per cell, the weighted mean, and each contribution turned to it by the difference
    # (exact at the Source's frequency, and the differences are below k dx)
    magnitude = np.abs(phasor)  # [u]
    cell_delay = per_cell(magnitude * contribution_delay) / per_cell(magnitude)  # [rad]
    phasor = phasor * np.exp(1j * (cell_delay[inverse] - contribution_delay))
    return (
        unique_index // cells_y,
        unique_index % cells_y,
        per_cell(phasor.imag),
        per_cell(phasor.real),
        cell_delay,
    )
