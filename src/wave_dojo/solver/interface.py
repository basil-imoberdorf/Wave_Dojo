"""The solver interface (SPEC §4, ADR 0001): what goes in, what comes out, and what a solver does.

Pure Python and NumPy, with no Taichi, so app services can use it without a GPU runtime and the
solver can be reimplemented (CuPy, Warp) behind the same interface.

- ``Medium``: the rasterized grid fields a solver loads (1/n² and σ per cell), plus the grid's
  cell size, position and Intensity time constant. It knows nothing of the Scene.
- ``SolverState``: the complete solver state u^n, u^(n−1), I^n and the step number n. A
  Checkpoint stores exactly this.
- ``Solver``: allocate and load a Medium, load Sources, get and set the state, step, wait for
  queued work, sample along a line, and render a Frame (``rendering.py``).
"""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Self

import numpy as np

from wave_dojo.model import Source
from wave_dojo.raster import RasterizedScene
from wave_dojo.solver.rendering import RenderGeometry, ViewRectangle, render_geometry
from wave_dojo.solver.scheme import (
    COURANT_SQUARED,
    intensity_time_constant,
    stable_time_step,
)


class Quantity(StrEnum):
    """What a Probe or a view reads from the solver: the wave field u or the Intensity I."""

    FIELD = "field"
    INTENSITY = "intensity"


def _read_only_float32(name: str, values: object, shape: tuple[int, int] | None) -> np.ndarray:
    """A read-only float32 copy of a 2D array, checked for shape and finite values."""
    array = np.array(values, dtype=np.float32)  # copy, so the caller can't change it later
    if array.ndim != 2 or min(array.shape) < 1:
        raise ValueError(f"{name} must be a non-empty 2D array, got shape {array.shape}")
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

    The arrays are copied into read-only float32 arrays on construction.
    """

    coefficient: np.ndarray  # [-] c²/c₀² = 1/n² in [0, 1]; 0 marks a reflective cell
    damping: np.ndarray  # [1/s] σ ≥ 0
    cell_size: float  # [m] dx
    intensity_time_constant: float  # [s] τ_I of the Intensity moving average
    origin: tuple[float, float] = (0.0, 0.0)  # [m] Scene coordinates of cell (0, 0)'s lower left
    # [m] the visible Scene spans [0, width] × [0, height]. None: the whole grid is visible
    visible_size: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        coefficient = _read_only_float32("Medium.coefficient", self.coefficient, None)
        damping = _read_only_float32("Medium.damping", self.damping, coefficient.shape)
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
        object.__setattr__(self, "origin", origin)

    @classmethod
    def from_rasterized(cls, rasterized: RasterizedScene, design_wavelength: float) -> Self:
        """The Medium of a rasterized Scene, with τ_I = 2 Periods at the Design Wavelength [m]."""
        layout = rasterized.layout
        return cls(
            coefficient=rasterized.coefficient,
            damping=rasterized.damping,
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

    def half_damping(self) -> np.ndarray:
        """d = σΔt/2 [-] per cell, float32, exactly as the solver uses it."""
        return (self.damping.astype(np.float64) * (self.time_step / 2.0)).astype(np.float32)

    def intensity_rate(self) -> float:
        """Δt/τ_I [-], the weight of each new u² in the Intensity moving average."""
        return self.time_step / self.intensity_time_constant


@dataclass(frozen=True, kw_only=True, eq=False)
class SolverState:
    """The complete solver state at step n: everything the time step reads. A Checkpoint holds
    exactly this (SPEC §4.1). Arrays are float32 and indexed [ix, iy]."""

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


class Solver(ABC):
    """A wave solver for SPEC §3.3 on one grid. Implementations: ``TaichiSolver``.

    A solver holds one Medium and one state. It knows nothing of Scenes, Optical Elements or Qt.
    All calls must come from one thread (SPEC §4). Call ``close`` to free its memory, or use it
    as a context manager.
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

    @abstractmethod
    def load_medium(self, medium: Medium) -> None:
        """Load a new Medium and reset the state to rest at step 0. A Medium of the same shape
        reuses the allocated memory."""

    @abstractmethod
    def load_sources(self, sources: Sequence[Source], design_wavelength: float) -> None:
        """Replace the Sources (SPEC §3.5) with these model Sources, for the loaded Medium and
        a vacuum Design Wavelength [m]. The state is kept. ``load_medium`` removes all Sources,
        because their normalization depends on the Medium: load them again afterwards."""

    @abstractmethod
    def reset(self) -> None:
        """Set u = 0 and I = 0 everywhere, at step 0."""

    @abstractmethod
    def get_state(self) -> SolverState:
        """A copy of the complete state (for a Checkpoint)."""

    @abstractmethod
    def set_state(self, state: SolverState) -> None:
        """Replace the state. u^n and u^(n−1) must be 0 in reflective cells."""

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

    @abstractmethod
    def render(
        self,
        view: ViewRectangle,
        output_size: tuple[int, int],
        quantity: Quantity,
        colormap: np.ndarray,
        value_range: tuple[float, float],
    ) -> np.ndarray:
        """An RGBA image of u or I over a rectangle of the Scene (SPEC §4), computed where the
        field lives so that only the screen-sized image crosses to the host.

        Args:
            view: (x_min, y_min, x_max, y_max) [m] in Scene coordinates.
            output_size: (width, height) [px].
            quantity: u [u] or I [u²].
            colormap: (N, 4) uint8 RGBA table, entry 0 for low and entry N − 1 for high.
            value_range: (low, high) in the quantity's unit; values beyond are clamped.

        Returns: (height, width, 4) uint8, row 0 at the bottom of the view. Pixels outside the
        visible Scene are transparent. The algorithm is in ``rendering.py``.
        """

    def render_geometry(self, view: ViewRectangle, output_size: tuple[int, int]) -> RenderGeometry:
        """Where the pixels of a render lie on this solver's grid (``rendering.py``)."""
        medium = self.medium
        return render_geometry(
            view, output_size, medium.shape, medium.cell_size, medium.origin, medium.visible_size
        )

    @abstractmethod
    def close(self) -> None:
        """Free the solver's memory. The solver can't be used afterwards."""

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exception_info: object) -> None:
        self.close()
