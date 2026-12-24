"""The solver interface (SPEC §4, ADR 0001): what goes in, what comes out, and what a solver does.

Pure Python and NumPy, and nothing here touches the GPU, so app services can use it without one, and
there can be several solvers behind the same interface.

- ``Medium``: the rasterized grid fields a solver loads (1/n² and the absorbing Materials' σ per
  cell, the Sponge Layer's σ per row and column), plus the grid's cell size, position and
  Intensity time constant. It knows nothing of the Scene.
- ``SolverState``: the complete solver state u^n, u^(n−1), I^n and the step number n, as NumPy
  arrays, to read, compare or make up.
- ``SavedState``: the same in whatever form and place suits the solver best. A Checkpoint is one of
  these.
- ``Waves``: what is done with waves once they are set up: step, save and set their state, wait for
  queued work, sample along a line, and render a Frame (``rendering.py``). Playback, Previews and
  Probes need nothing else.
- ``Solver``: the Waves of one run. Allocates and loads a Medium and Sources, and can add the waves
  of other solvers when it samples or renders.

Several solvers, one per wavelength, are Waves too: the ``SolverGroup`` (``solver_group.py``).
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol, Self

import numpy as np

from wave_dojo.model import Source
from wave_dojo.raster import RasterizedScene
from wave_dojo.solver.rendering import (
    Colouring,
    RenderedImage,
    RenderGeometry,
    ValueRange,
    ViewRectangle,
    render_geometry,
)
from wave_dojo.solver.scheme import (
    COURANT_SQUARED,
    INTENSITY_UPDATE_INTERVAL,
    intensity_time_constant,
    stable_time_step,
)

if TYPE_CHECKING:  # ``sources`` imports this module
    from wave_dojo.solver.sources import GridSource


class Quantity(StrEnum):
    """What a Probe or a view reads from the solver: the wave field u or the Intensity I."""

    FIELD = "field"
    INTENSITY = "intensity"


def _read_only_float32(name: str, values: object, shape: tuple[int, ...] | None) -> np.ndarray:
    """A read-only float32 copy of a 2D array (1D if shape has one entry), checked for shape and
    finite values."""
    array = np.array(values, dtype=np.float32)  # copy, so the caller can't change it later
    dimensions = 2 if shape is None else len(shape)
    if array.ndim != dimensions or min(array.shape, default=0) < 1:
        raise ValueError(f"{name} must be a non-empty {dimensions}D array, got shape {array.shape}")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, kw_only=True, eq=False)
class Medium:
    """The grid fields a solver loads, indexed [ix, iy] (the padded grid of a RasterizedScene).

    Every index wraps around periodically in the solver. On a non-periodic axis the outermost
    rows must therefore be reflective (coefficient 0), which the rasterizer guarantees.

    The damping σ of a cell is the sum of the absorbing Materials' σ (``damping``) and the
    Sponge Layer's σ_max (d/W)², which is a sum of one term per axis (SPEC §3.4) and so is
    stored as two profiles, one value per column and one per row (``sponge_damping``). Only a few
    different pairs of 1/n² and the Materials' σ are left then, so a solver can keep them in a table
    (``material_codes.py``).

    The arrays are copied into read-only float32 arrays on construction.
    """

    coefficient: np.ndarray  # [-] c²/c₀² = 1/n² in [0, 1]; 0 marks a reflective cell
    damping: np.ndarray  # [1/s] σ ≥ 0 of the absorbing Materials, Sponge Layer excluded
    cell_size: float  # [m] dx
    intensity_time_constant: float  # [s] τ_I of the Intensity moving average
    origin: tuple[float, float] = (0.0, 0.0)  # [m] Scene coordinates of cell (0, 0)'s lower left
    # [m] the visible Scene spans [0, width] × [0, height]. None: the whole grid is visible
    visible_size: tuple[float, float] | None = None
    # [1/s] the Sponge Layer's σ along x (one per column ix) and along y (one per row iy), ≥ 0;
    # cell (ix, iy) gets their sum. None: no Sponge Layer
    sponge_damping: tuple[np.ndarray, np.ndarray] | None = None

    def __post_init__(self) -> None:
        coefficient = _read_only_float32("Medium.coefficient", self.coefficient, None)
        damping = _read_only_float32("Medium.damping", self.damping, coefficient.shape)
        cells_x, cells_y = coefficient.shape
        if self.sponge_damping is None:
            sponge_damping = (np.zeros(cells_x), np.zeros(cells_y))
        else:
            sponge_damping = tuple(self.sponge_damping)
            if len(sponge_damping) != 2:
                raise ValueError("Medium.sponge_damping must be two 1D arrays (along x, along y)")
        sponge_damping = (
            _read_only_float32("Medium.sponge_damping[0]", sponge_damping[0], (cells_x,)),
            _read_only_float32("Medium.sponge_damping[1]", sponge_damping[1], (cells_y,)),
        )
        if min(profile.min() for profile in sponge_damping) < 0.0:
            raise ValueError("Medium.sponge_damping must be ≥ 0 1/s")
        if coefficient.min() < 0.0 or coefficient.max() > 1.0:
            raise ValueError(
                "Medium.coefficient (1/n²) must lie in [0, 1]: n < 1 would make waves faster "
                "than in vacuum, and the time step is only stable up to the vacuum speed. Got "
                f"[{coefficient.min()}, {coefficient.max()}]"
            )
        if damping.min() < 0.0:
            raise ValueError(f"Medium.damping must be ≥ 0 1/s, got minimum {damping.min()}")
        for name in ("cell_size", "intensity_time_constant"):
            value = getattr(self, name)
            if not (isinstance(value, int | float) and np.isfinite(value) and value > 0):
                raise ValueError(f"Medium.{name} must be a positive number, got {value!r}")
        origin = tuple(float(value) for value in self.origin)
        if len(origin) != 2 or not all(np.isfinite(origin)):
            raise ValueError(f"Medium.origin must be two finite numbers [m], got {self.origin!r}")
        if self.visible_size is not None:
            visible_size = tuple(float(value) for value in self.visible_size)
            if len(visible_size) != 2 or not all(
                np.isfinite(value) and value > 0 for value in visible_size
            ):
                raise ValueError(
                    "Medium.visible_size must be two positive numbers [m], got "
                    f"{self.visible_size!r}"
                )
            object.__setattr__(self, "visible_size", visible_size)
        object.__setattr__(self, "coefficient", coefficient)
        object.__setattr__(self, "damping", damping)
        object.__setattr__(self, "sponge_damping", sponge_damping)
        object.__setattr__(self, "origin", origin)

    @classmethod
    def from_rasterized(cls, rasterized: RasterizedScene, design_wavelength: float) -> Self:
        """The Medium of a rasterized Scene, with the τ_I that suits its Design Wavelength [m]
        (``intensity_time_constant``)."""
        layout = rasterized.layout
        return cls(
            coefficient=rasterized.coefficient,
            damping=rasterized.damping,
            sponge_damping=rasterized.sponge_damping,
            cell_size=layout.cell_size,
            intensity_time_constant=intensity_time_constant(design_wavelength),
            origin=(
                -layout.sponge_cells_left * layout.cell_size,
                -layout.sponge_cells_bottom * layout.cell_size,
            ),
            visible_size=(
                layout.visible_cells_x * layout.cell_size,
                layout.visible_cells_y * layout.cell_size,
            ),
        )

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape [-] (cells along x, cells along y)."""
        return self.coefficient.shape

    def has_same_grid_as(self, other: "Medium") -> bool:
        """Whether both have the same cells in the same places, and so the same time step. Waves can
        only be added cell by cell if they do."""
        return (self.shape, self.cell_size, self.origin, self.visible_size) == (
            other.shape,
            other.cell_size,
            other.origin,
            other.visible_size,
        )

    @property
    def time_step(self) -> float:
        """The automatic time step Δt [s] (SPEC §3.3)."""
        return stable_time_step(self.cell_size)

    @property
    def reflective_mask(self) -> np.ndarray:
        """True where u is held at 0 (coefficient 0)."""
        return self.coefficient == 0.0

    def step_coefficient(self) -> np.ndarray:
        """C = c²Δt²/dx² = 0.33844 / n² [-] per cell, float32, exactly as the solver uses it."""
        return (COURANT_SQUARED * self.coefficient.astype(np.float64)).astype(np.float32)

    @property
    def has_absorbing_material(self) -> bool:
        """Whether any cell has an absorbing Material's damping (the Sponge Layer aside)."""
        return bool(self.damping.any())

    def material_half_damping(self) -> np.ndarray:
        """The absorbing Materials' part of d = σΔt/2 [-] per cell, float32, as the solver
        loads it."""
        return (self.damping.astype(np.float64) * (self.time_step / 2.0)).astype(np.float32)

    def sponge_half_damping(self) -> tuple[np.ndarray, np.ndarray]:
        """The Sponge Layer's part of d = σΔt/2 [-], one float32 array per axis (per column ix,
        per row iy), as the solver loads it."""
        return tuple(
            (profile.astype(np.float64) * (self.time_step / 2.0)).astype(np.float32)
            for profile in self.sponge_damping
        )

    def half_damping_at(self, cell_x: np.ndarray, cell_y: np.ndarray) -> np.ndarray:
        """d = σΔt/2 [-] at the cells (cell_x[i], cell_y[i]), float32, exactly as the solver
        computes it: (d_x[ix] + d_y[iy]) + d_material[ix, iy], rounded to float32 at each sum."""
        sponge_x, sponge_y = self.sponge_half_damping()
        material = self.material_half_damping()
        return (sponge_x[cell_x] + sponge_y[cell_y]) + material[cell_x, cell_y]

    def half_damping(self) -> np.ndarray:
        """d = σΔt/2 [-] for every cell, float32, exactly as the solver computes it
        (``half_damping_at``)."""
        sponge_x, sponge_y = self.sponge_half_damping()
        return (sponge_x[:, None] + sponge_y[None, :]) + self.material_half_damping()

    def intensity_rate(self) -> float:
        """2Δt/τ_I [-], the weight of each new u² in the Intensity moving average, which is
        updated every second step (SPEC §3.6, ``scheme.updates_intensity``)."""
        return INTENSITY_UPDATE_INTERVAL * self.time_step / self.intensity_time_constant


@dataclass(frozen=True, kw_only=True, eq=False)
class SolverState:
    """The complete solver state at step n: everything the time step reads (SPEC §4.1). Arrays are
    float32 and indexed [ix, iy]."""

    step_number: int  # [-] n
    field: np.ndarray  # [u] u^n
    previous_field: np.ndarray  # [u] u^(n−1)
    intensity: np.ndarray  # [u²] I^n

    def __post_init__(self) -> None:
        if not isinstance(self.step_number, int) or self.step_number < 0:
            raise ValueError(f"step_number must be an integer ≥ 0, got {self.step_number!r}")
        shape = np.shape(self.field)
        for name in ("field", "previous_field", "intensity"):
            array = np.asarray(getattr(self, name), dtype=np.float32)
            if array.ndim != 2 or array.shape != shape:
                raise ValueError(f"SolverState.{name} has shape {array.shape}, expected {shape}")
            object.__setattr__(self, name, array)

    @classmethod
    def zeros(cls, shape: tuple[int, int]) -> Self:
        """The state at rest: u = 0 and I = 0 everywhere, at step 0."""
        return cls(
            step_number=0,
            field=np.zeros(shape, dtype=np.float32),
            previous_field=np.zeros(shape, dtype=np.float32),
            intensity=np.zeros(shape, dtype=np.float32),
        )

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape [-]."""
        return self.field.shape

    @property
    def nbytes(self) -> int:
        """Memory [byte] of the three arrays: 12 bytes per cell (SPEC §4.2)."""
        return self.field.nbytes + self.previous_field.nbytes + self.intensity.nbytes

    def is_identical_to(self, other: "SolverState") -> bool:
        """Bit-for-bit equality of the step number and all three arrays (SPEC §3.3)."""
        return self.step_number == other.step_number and all(
            np.array_equal(mine.view(np.uint32), theirs.view(np.uint32))
            for mine, theirs in (
                (self.field, other.field),
                (self.previous_field, other.previous_field),
                (self.intensity, other.intensity),
            )
        )


class SavedState(Protocol):
    """A solver's complete state in the form that this solver takes back fastest
    (``Solver.save_state``). A Checkpoint is one (SPEC §4.1).

    Only the solver that saved it can load it, and only while it has the same Medium. It stays
    valid while the solver steps on. It may lie in GPU memory, which Python doesn't give back by
    itself: call ``free``.
    """

    @property
    def step_number(self) -> int:
        """The step n [-] it was saved at."""

    @property
    def nbytes(self) -> int:
        """Memory [byte] it takes: 12 bytes per cell (SPEC §4.2)."""

    def free(self) -> None:
        """Give the memory back. It can't be loaded afterwards. Doing it again does nothing."""


_EDGE_TOLERANCE_CELLS = 1e-6  # [-] sample points this close outside the grid still count as inside


class Waves(ABC):
    """Waves on a grid, ready to run: one ``Solver``, or several that act as one (``SolverGroup``).

    All calls must come from one thread (SPEC §4). Call ``close`` to free the memory, or use it as a
    context manager.
    """

    @property
    @abstractmethod
    def medium(self) -> Medium:
        """The loaded Medium."""

    @property
    @abstractmethod
    def step_number(self) -> int:
        """The current step n [-]."""

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape [-]."""
        return self.medium.shape

    @property
    def time_step(self) -> float:
        """Δt [s]."""
        return self.medium.time_step

    @property
    def time(self) -> float:
        """Simulated time t = n Δt [s], in float64."""
        return self.step_number * self.time_step

    @property
    @abstractmethod
    def sources(self) -> "tuple[GridSource, ...]":
        """The loaded Sources as rasterized onto the grid, in the order they were given."""

    @abstractmethod
    def reset(self) -> None:
        """Set u = 0 and I = 0 everywhere, at step 0."""

    @abstractmethod
    def save_state(self) -> SavedState:
        """A copy of the complete state for ``set_state``, made and loaded as fast as possible (a
        Checkpoint). ``free`` it when it is no longer needed."""

    @abstractmethod
    def set_state(self, state: SavedState) -> None:
        """Go back to a saved state."""

    @abstractmethod
    def step(self, count: int = 1) -> None:
        """Advance count time steps. The result depends only on the state (and the loaded
        Medium and Sources), bit for bit. The Sources act at absolute time t = nΔt."""

    @abstractmethod
    def synchronize(self) -> None:
        """Wait until all queued work has finished. A GPU solver may return from ``step`` before
        the steps have run. Timing and prompt cancellation need this. Results never do: every
        read waits by itself."""

    @abstractmethod
    def sample_line(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        sample_count: int,
        quantity: Quantity = Quantity.FIELD,
    ) -> np.ndarray:
        """Values of u [u] or I [u²] at sample_count points evenly spaced from start to end
        (both included), as float32.

        Points are in Scene coordinates [m] (``Medium.origin`` is the grid's lower-left corner).
        Values are interpolated bilinearly between cell centres. Between the outermost cell
        centres and the grid edge the nearest centre's value is used. Points outside the grid
        raise ValueError.
        """

    def sample_line_of_each(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        sample_count: int,
        quantity: Quantity = Quantity.FIELD,
    ) -> tuple[np.ndarray, ...]:
        """``sample_line`` for each of the waves that act as one here, in their order. Its values
        are the sum of these. A single solver has only one."""
        return (self.sample_line(start, end, sample_count, quantity),)

    def sample_positions(
        self, start: tuple[float, float], end: tuple[float, float], sample_count: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Where the points of a ``sample_line`` lie on the grid: x and y [cells] from the centre of
        cell (0, 0), as float32, moved to the outermost cell centres where they lie beyond. Raises
        ValueError for points outside the grid."""
        if not isinstance(sample_count, int) or sample_count < 1:
            raise ValueError(f"sample_count must be an integer ≥ 1, got {sample_count!r}")
        medium = self.medium
        positions = []
        for axis in (0, 1):
            cells = medium.shape[axis]  # [-]
            scene_position = np.linspace(start[axis], end[axis], sample_count)  # [m]
            # [cells] 0 at the grid's left or lower edge
            position = (scene_position - medium.origin[axis]) / medium.cell_size
            if (
                position.min() < -_EDGE_TOLERANCE_CELLS
                or position.max() > cells + _EDGE_TOLERANCE_CELLS
            ):
                x_min, y_min = medium.origin  # [m]
                x_max = x_min + medium.shape[0] * medium.cell_size  # [m]
                y_max = y_min + medium.shape[1] * medium.cell_size  # [m]
                raise ValueError(
                    f"sample_line from {start} to {end} m reaches outside the grid, which spans x "
                    f"in [{x_min}, {x_max}] m and y in [{y_min}, {y_max}] m"
                )
            positions.append(np.clip(position - 0.5, 0.0, cells - 1).astype(np.float32))
        return positions[0], positions[1]

    @abstractmethod
    def render(
        self,
        view: ViewRectangle,
        output_size: tuple[int, int],
        quantity: Quantity,
        colormap: Colouring,
        value_range: ValueRange,
        interpolated: bool = True,
    ) -> RenderedImage:
        """An RGBA image of u or I over a rectangle of the Scene (SPEC §4), computed where the
        field lives so that only the screen-sized image crosses to the host.

        Args:
            view: (x_min, y_min, x_max, y_max) [m] in Scene coordinates.
            output_size: (width, height) [px].
            quantity: u [u] or I [u²].
            colormap: (N, 4) uint8 RGBA table, entry 0 for low and entry N − 1 for high. Or
                ``LightColours``, with a colour for each wave. Then the range must begin at 0.
            value_range: (low, high) in the quantity's unit; values beyond are clamped. An
                ``AutomaticRange`` takes it from the largest value in the image instead.
            interpolated: False gives every pixel the value of the one cell in which its centre
                lies, without interpolation or averaging.

        Returns: the (height, width, 4) uint8 pixels, row 0 at the bottom of the view, and the
        range they were coloured with. Pixels outside the visible Scene are transparent. The
        algorithm is in ``rendering.py``.
        """

    def render_geometry(self, view: ViewRectangle, output_size: tuple[int, int]) -> RenderGeometry:
        """Where the pixels of a render lie on the grid (``rendering.py``)."""
        medium = self.medium
        return render_geometry(
            view, output_size, medium.shape, medium.cell_size, medium.origin, medium.visible_size
        )

    @abstractmethod
    def close(self) -> None:
        """Free the memory. Nothing can be stepped or read afterwards. Doing it again does
        nothing."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception_info: object) -> None:
        self.close()


class Solver(Waves):
    """A wave solver for SPEC §3.3 on one grid. The application's is the ``CudaSolver``
    (ADR 0007).

    A solver is made from a Medium, ``SomeSolver(medium)``, and is then at rest at step 0. It holds
    one Medium and one state. It knows nothing of Scenes, Optical Elements or Qt.

    **The sum of several waves** (ADR 0008): ``sample_line`` and ``render`` take ``others``, solvers
    of the same class on the same grid and at the same step. Their u or I is added to this one's, in
    the order given, before anything is coloured. So only one image has to reach the host, and an
    ``AutomaticRange`` is that of the sum.

    Every implementation has to pass the tests that use the fixture ``solver_class``
    (``tests/conftest.py``).
    """

    @abstractmethod
    def load_medium(self, medium: Medium) -> None:
        """Load a new Medium and reset the state to rest at step 0. A Medium of the same shape
        reuses the allocated memory."""

    @abstractmethod
    def load_sources(self, sources: Sequence[Source], design_wavelength: float) -> None:
        """Replace the Sources (SPEC §3.5) with these model Sources, for the loaded Medium. Those
        without a wavelength of their own emit the vacuum Design Wavelength [m]. The state is kept.
        ``load_medium`` removes all Sources, because their normalization depends on the Medium:
        load them again afterwards."""

    @abstractmethod
    def get_state(self) -> SolverState:
        """A copy of the complete state, to read."""

    @abstractmethod
    def set_state(self, state: SolverState | SavedState) -> None:
        """Replace the state. In a SolverState, u^n and u^(n−1) must be 0 in reflective cells."""

    @abstractmethod
    def sample_line(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        sample_count: int,
        quantity: Quantity = Quantity.FIELD,
        others: Sequence["Solver"] = (),
    ) -> np.ndarray:
        """See ``Waves.sample_line``. The values of ``others`` are added (class docstring)."""

    @abstractmethod
    def render(
        self,
        view: ViewRectangle,
        output_size: tuple[int, int],
        quantity: Quantity,
        colormap: Colouring,
        value_range: ValueRange,
        interpolated: bool = True,
        others: Sequence["Solver"] = (),
    ) -> RenderedImage:
        """See ``Waves.render``. The values of ``others`` are added (class docstring)."""

    def check_addable(self, others: Sequence["Solver"]) -> None:
        """Raise ValueError unless the waves of ``others`` can be added to this solver's."""
        for other in others:
            if not isinstance(other, type(self)):
                raise ValueError(f"can't add the waves of a {type(other).__name__}")
            if not other.medium.has_same_grid_as(self.medium):
                raise ValueError("only waves on the same grid can be added")
            if other.step_number != self.step_number:
                raise ValueError(
                    f"only waves of the same step can be added, not {other.step_number} to "
                    f"{self.step_number}"
                )
