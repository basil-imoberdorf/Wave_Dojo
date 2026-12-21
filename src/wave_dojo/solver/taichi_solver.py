"""TaichiSolver: the wave solver on the GPU with Taichi (SPEC §3.3, §3.6, §4; WP1.5).

Five float32 fields per cell live on the GPU (SPEC §4.2): u^n, u^(n−1), I, the step coefficient
C = c²Δt²/dx² and the half damping d = σΔt/2. One kernel launch per time step computes, for
every cell independently,

    u^(n+1) = (2 u^n − (1 − d) u^(n−1) + C L u^n) / (1 + d),   L = 5-point stencil, wrapped
    I^(n+1) = I^n + (Δt/τ_I) ((u^(n+1))² − I^n)

and writes u^(n+1) over u^(n−1), so the two field buffers swap roles each step (ping-pong).
No atomics and no reductions: every cell is written by exactly one thread, from values no thread
writes during the launch, so a run is bit-for-bit reproducible (SPEC §3.3, ADR 0002).

Reflective cells have C = 0, d = 0 and u = 0, so the update keeps them at 0 without a branch.
Every neighbour index wraps around: on a non-periodic axis the outermost rows are reflective
(SPEC §3.4), so wrapping there only ever reads zeros.

Taichi fields rather than ndarrays: fields measured 13.5 G cell-updates/s at 2048², ndarrays
12.3 (WP1.5 notes). The price is that each new set of fields compiles its kernels again (about
1 s). Loading a Medium of the same shape therefore reuses the fields.

Taichi must be initialized once per process before a solver is created: ``initialize_taichi()``.
"""

import numpy as np
import taichi as ti
from taichi.lang import impl

from wave_dojo.solver.interface import Medium, Quantity, Solver, SolverState

GPU_ARCHS = (ti.cuda, ti.vulkan, ti.opengl, ti.dx11, ti.metal)
_EDGE_TOLERANCE_CELLS = 1e-6  # [-] sample points this close outside the grid still count as inside


def initialize_taichi(require_gpu: bool = True):
    """Start Taichi on the GPU with float32 as default (SPEC §3.3), once per process.

    Does nothing if Taichi is already running, because ``ti.init`` again would destroy every
    existing field. Returns the active arch. Raises RuntimeError if ``require_gpu`` and Taichi
    fell back to the CPU, which ``ti.gpu`` does silently.
    """
    if impl.get_runtime().prog is None:
        ti.init(arch=ti.gpu, default_fp=ti.f32, log_level=ti.WARN)
    arch = impl.current_cfg().arch
    if require_gpu and arch not in GPU_ARCHS:
        raise RuntimeError(f"Taichi is running on {arch}, expected a GPU backend")
    return arch


# ============================================
# KERNELS
# Template arguments: Taichi compiles one instance per combination of fields, with the grid
# shape as a compile-time constant (cheap modulo).
# ============================================


@ti.kernel
def _leapfrog_step(
    field: ti.template(),
    previous_field: ti.template(),
    intensity: ti.template(),
    step_coefficient: ti.template(),
    half_damping: ti.template(),
    intensity_rate: ti.f32,
):
    """One time step: reads u^n from field and u^(n−1) from previous_field, writes u^(n+1) into
    previous_field and updates the Intensity in place."""
    cells_x, cells_y = field.shape
    for ix, iy in field:
        centre = field[ix, iy]  # [u] u^n
        laplacian = (
            field[(ix + 1) % cells_x, iy]
            + field[(ix + cells_x - 1) % cells_x, iy]
            + field[ix, (iy + 1) % cells_y]
            + field[ix, (iy + cells_y - 1) % cells_y]
            - 4.0 * centre
        )  # [u] grid units, no 1/dx²
        damping = half_damping[ix, iy]  # [-] σΔt/2
        next_value = (
            2.0 * centre
            - (1.0 - damping) * previous_field[ix, iy]
            + step_coefficient[ix, iy] * laplacian
        ) / (1.0 + damping)  # [u] u^(n+1), SPEC §3.3 divided by (1 + σΔt/2)
        previous_field[ix, iy] = next_value  # only this thread reads or writes this cell
        intensity[ix, iy] += intensity_rate * (next_value * next_value - intensity[ix, iy])


@ti.kernel
def _sample_bilinear(
    source: ti.template(),
    grid_x: ti.types.ndarray(ti.f32, ndim=1),
    grid_y: ti.types.ndarray(ti.f32, ndim=1),
    output: ti.types.ndarray(ti.f32, ndim=1),
):
    """Bilinear interpolation between cell centres at grid coordinates already clamped to
    [0, cells − 1] (cell centre (ix, iy) sits at grid coordinate (ix, iy))."""
    cells_x, cells_y = source.shape
    for sample in range(output.shape[0]):
        position_x = grid_x[sample]
        position_y = grid_y[sample]
        ix = ti.min(ti.cast(ti.floor(position_x), ti.i32), cells_x - 1)
        iy = ti.min(ti.cast(ti.floor(position_y), ti.i32), cells_y - 1)
        next_ix = ti.min(ix + 1, cells_x - 1)
        next_iy = ti.min(iy + 1, cells_y - 1)
        weight_x = position_x - ix  # [-]
        weight_y = position_y - iy  # [-]
        output[sample] = (1.0 - weight_x) * (
            (1.0 - weight_y) * source[ix, iy] + weight_y * source[ix, next_iy]
        ) + weight_x * (
            (1.0 - weight_y) * source[next_ix, iy] + weight_y * source[next_ix, next_iy]
        )


# ============================================
# SOLVER
# ============================================


class TaichiSolver(Solver):
    """The Solver interface on the GPU with Taichi. Call ``initialize_taichi()`` first."""

    def __init__(self, medium: Medium) -> None:
        if impl.get_runtime().prog is None:
            raise RuntimeError("Taichi is not initialized: call initialize_taichi() first")
        self._snode_tree = None
        self._medium: Medium | None = None
        self._step_number = 0
        self.load_medium(medium)

    # --------------------------------------------
    # Medium and memory
    # --------------------------------------------

    def _allocate(self, shape: tuple[int, int]) -> None:
        """Five float32 fields of the grid shape in a tree of their own, so close() frees them."""
        builder = ti.FieldsBuilder()
        fields = [ti.field(ti.f32) for _ in range(5)]
        for grid_field in fields:
            builder.dense(ti.ij, shape).place(grid_field)  # one dense block per field (SoA)
        self._snode_tree = builder.finalize()
        (
            self._field,  # u^n
            self._previous_field,  # u^(n−1), receives u^(n+1)
            self._intensity,
            self._step_coefficient,
            self._half_damping,
        ) = fields

    def _free(self) -> None:
        if self._snode_tree is not None:
            self._snode_tree.destroy()
            self._snode_tree = None

    def load_medium(self, medium: Medium) -> None:
        if not isinstance(medium, Medium):
            raise TypeError(f"expected a Medium, got {type(medium).__name__}")
        if self._medium is None or medium.shape != self._medium.shape:
            self._free()
            self._allocate(medium.shape)
        self._step_coefficient.from_numpy(medium.step_coefficient())
        self._half_damping.from_numpy(medium.half_damping())
        self._medium = medium
        self._reflective_mask = medium.reflective_mask
        self._intensity_rate = medium.intensity_rate()  # [-]
        self.reset()

    def close(self) -> None:
        self._free()
        self._medium = None

    def _check_open(self) -> None:
        if self._snode_tree is None:
            raise RuntimeError("this TaichiSolver is closed")

    @property
    def medium(self) -> Medium:
        self._check_open()
        return self._medium

    @property
    def step_number(self) -> int:
        return self._step_number

    # --------------------------------------------
    # State
    # --------------------------------------------

    def reset(self) -> None:
        self._check_open()
        self._field.fill(0.0)
        self._previous_field.fill(0.0)
        self._intensity.fill(0.0)
        self._step_number = 0

    def get_state(self) -> SolverState:
        self._check_open()
        return SolverState(
            step_number=self._step_number,
            field=self._field.to_numpy(),
            previous_field=self._previous_field.to_numpy(),
            intensity=self._intensity.to_numpy(),
        )

    def set_state(self, state: SolverState) -> None:
        self._check_open()
        if state.shape != self.shape:
            raise ValueError(f"state has shape {state.shape}, the solver's grid is {self.shape}")
        reflective = self._reflective_mask
        if np.any(state.field[reflective] != 0.0) or np.any(
            state.previous_field[reflective] != 0.0
        ):
            raise ValueError("u must be 0 in reflective cells (coefficient 0), in both time levels")
        self._field.from_numpy(state.field)
        self._previous_field.from_numpy(state.previous_field)
        self._intensity.from_numpy(state.intensity)
        self._step_number = state.step_number

    # --------------------------------------------
    # Time stepping
    # --------------------------------------------

    def step(self, count: int = 1) -> None:
        self._check_open()
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"step count must be an integer ≥ 0, got {count!r}")
        for _ in range(count):
            _leapfrog_step(
                self._field,
                self._previous_field,
                self._intensity,
                self._step_coefficient,
                self._half_damping,
                self._intensity_rate,
            )
            # u^(n+1) now sits in the previous-field buffer: swap the roles
            self._field, self._previous_field = self._previous_field, self._field
        self._step_number += count

    # --------------------------------------------
    # Probes
    # --------------------------------------------

    def sample_line(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        sample_count: int,
        quantity: Quantity = Quantity.FIELD,
    ) -> np.ndarray:
        self._check_open()
        if not isinstance(sample_count, int) or sample_count < 1:
            raise ValueError(f"sample_count must be an integer ≥ 1, got {sample_count!r}")
        medium = self._medium
        cells_x, cells_y = medium.shape
        scene_x = np.linspace(start[0], end[0], sample_count)  # [m]
        scene_y = np.linspace(start[1], end[1], sample_count)  # [m]
        grid_x = (scene_x - medium.origin[0]) / medium.cell_size  # [-] 0 at the grid's left edge
        grid_y = (scene_y - medium.origin[1]) / medium.cell_size  # [-]
        tolerance = _EDGE_TOLERANCE_CELLS
        if (
            grid_x.min() < -tolerance
            or grid_x.max() > cells_x + tolerance
            or grid_y.min() < -tolerance
            or grid_y.max() > cells_y + tolerance
        ):
            raise ValueError(
                f"sample_line from {start} to {end} m reaches outside the grid, which spans x in "
                f"[{medium.origin[0]}, {medium.origin[0] + cells_x * medium.cell_size}] m and "
                f"y in [{medium.origin[1]}, {medium.origin[1] + cells_y * medium.cell_size}] m"
            )
        # shift to cell-centre coordinates and clamp: nearest centre beyond the outermost ones
        centre_x = np.clip(grid_x - 0.5, 0.0, cells_x - 1).astype(np.float32)  # [-]
        centre_y = np.clip(grid_y - 0.5, 0.0, cells_y - 1).astype(np.float32)  # [-]
        source = self._field if Quantity(quantity) is Quantity.FIELD else self._intensity
        output = np.empty(sample_count, dtype=np.float32)
        _sample_bilinear(source, centre_x, centre_y, output)
        return output
