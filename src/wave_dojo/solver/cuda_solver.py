"""CudaSolver: the wave solver on the GPU with CUDA C kernels (SPEC §3.3, §3.6, §4; ADR 0007).

The kernels are in ``wave_kernels.cu``, which explains how the time step works and why it is fast.
In short: one launch advances the grid by up to 6 steps, in overlapping tiles that fit into the
GPU's fast on-chip memory, so the slow memory is read and written once instead of six times.

This module decides what is launched, and keeps the arrays. The parts it is made of:

- ``cuda_driver.py``: the calls of NVIDIA's driver.
- ``cuda_kernels.py``: the constants and argument layouts shared with the kernels.
- ``material_codes.py``, ``tile_sources.py``: the Medium and the Sources in the kernels' form.

**On the GPU** are, per cell, u^n and u^(n−1) twice, I (float32) and the material code (uint16): 22
bytes. Tiles overlap, so a launch can't write where another tile still reads. It reads u^n and
u^(n−1) from one pair of arrays and writes the new ones to the other pair, and then the pairs swap
roles.

**Several steps per launch change no bit.** A run may be cut into launches in any way, because every
cell's value comes from the same operations in the same order (``wave_kernels.cu``).

**The active region** (``active_region.py``): only the tiles that touch the box are launched.
Outside it everything is +0.0, in both pairs. That holds because the box never shrinks between two
calls of ``set_state`` or ``reset``, which clear the pair they don't fill. Very small numbers aren't
flushed to zero. The box doesn't depend on that, only on how far the stencil reaches.

**A Checkpoint stays in GPU memory** (``GpuState``): 12 bytes per cell, copied there and back within
the GPU. It remembers its active region, because finding that needs the values on the CPU.

**Adding waves** (ADR 0008): ``sample_line`` and ``render`` can add the arrays of other solvers. The
kernel gets a list of their addresses and adds up on the GPU, so one image is copied to the host,
however many there are. A single solver has no list, and its launches are the same as ever.

**Nothing is compiled when the grid changes:** its shape is an argument of the kernels.
``prepare_cuda_solver`` does everything that is slow the first time in a process.

**Threads:** every call makes the module's CUDA context current for its duration
(``cuda_driver``), so another library may use CUDA on the same thread. Waiting for the GPU
releases the GIL.
"""

import functools
from collections.abc import Callable, Sequence

import numpy as np

from wave_dojo.model import Source
from wave_dojo.solver.active_region import CellBox, advanced_box, closed_axes, nonzero_box
from wave_dojo.solver.cuda_driver import CudaError, GpuArray, cuda_context, synchronize
from wave_dojo.solver.cuda_kernels import (
    STEPS_PER_LAUNCH,
    RenderArguments,
    SampleArguments,
    StepArguments,
    wave_kernels,
)
from wave_dojo.solver.interface import Medium, Quantity, SavedState, Solver, SolverState
from wave_dojo.solver.material_codes import encode_materials
from wave_dojo.solver.rendering import (
    SMALLEST_AUTOMATIC_RANGE,
    AutomaticRange,
    Colouring,
    LightColours,
    RenderedImage,
    ValueRange,
    ViewRectangle,
    check_starts_at_zero,
    check_value_range,
    pack_colormap,
)
from wave_dojo.solver.sources import GridSource, active_source_cells, grid_source
from wave_dojo.solver.tile_sources import pack_sources, tile_counts, touched_tiles


def _in_context(method: Callable) -> Callable:
    """Decorator: the method runs with the module's CUDA context (module docstring)."""

    @functools.wraps(method)
    def in_context(*arguments, **named_arguments):
        with cuda_context():
            return method(*arguments, **named_arguments)

    return in_context


class GpuState:
    """A CudaSolver's complete state in GPU memory (``SavedState``): u^n, u^(n−1) and I one after
    the other, in one piece of memory, because each allocation takes time.

    Args:
        step_number: n [-].
        medium: the solver's Medium, the only one that the state fits.
        active_box: the active region, None if everything is 0.
        arrays: the solver's u^n, u^(n−1) and I, each of 4 bytes per cell. They are copied.
    """

    def __init__(
        self,
        step_number: int,
        medium: Medium,
        active_box: CellBox | None,
        arrays: Sequence[GpuArray],
    ) -> None:
        self.step_number = step_number  # [-]
        self.medium = medium
        self.active_box = active_box
        self.nbytes = sum(array.byte_count for array in arrays)  # [byte]
        self._values: GpuArray | None = None
        with cuda_context():
            values = GpuArray(self.nbytes)
            try:
                start = 0  # [byte]
                for array in arrays:
                    values.copy_from(array, array.byte_count, start=start)
                    start += array.byte_count
            except CudaError:
                values.free()
                raise
        self._values = values

    def copy_to(self, arrays: Sequence[GpuArray]) -> None:
        """Copy the values back into u^n, u^(n−1) and I."""
        if self._values is None:
            raise RuntimeError("this saved state was freed")
        with cuda_context():
            start = 0  # [byte]
            for array in arrays:
                array.copy_from(self._values, array.byte_count, source_start=start)
                start += array.byte_count

    def free(self) -> None:
        """See ``SavedState.free``."""
        if self._values is not None:
            with cuda_context():
                self._values.free()
            self._values = None


class CudaSolver(Solver):
    """The Solver interface on an NVIDIA GPU. Raises CudaUnavailableError without a suitable one."""

    @_in_context
    def __init__(self, medium: Medium) -> None:
        self._kernels = wave_kernels()
        self._medium: Medium | None = None
        self._step_number = 0  # [-] n
        self._field_arrays: list[GpuArray] = []  # the four arrays of the two pairs
        # Two pairs (u^n, u^(n−1)). The first one holds the state, the other one is written next
        self._field_pairs: list[tuple[GpuArray, GpuArray]] = []
        self._grid_arrays: dict[str, GpuArray] = {}  # the other arrays of the grid's shape
        self._materials: GpuArray | None = None  # the table (C, d_m)
        self._source_arrays: dict[str, GpuArray] = {}
        self._frame_arrays: dict[str, GpuArray] = {}
        self._clear_sources()
        self._active_box: CellBox | None = None  # outside it u^n, u^(n−1) and I are all +0.0
        self.load_medium(medium)

    # --------------------------------------------
    # Medium and memory
    # --------------------------------------------

    @_in_context
    def load_medium(self, medium: Medium) -> None:
        """See ``Solver.load_medium``. If it fails, the solver is either unchanged (too many
        materials) or closed (not enough memory)."""
        if not isinstance(medium, Medium):
            raise TypeError(f"expected a Medium, got {type(medium).__name__}")
        materials = encode_materials(medium)
        try:
            if self._medium is None or medium.shape != self._medium.shape:
                self.close()
                self._allocate(medium.shape)
            self._grid_arrays["material_codes"].upload(materials.codes)
            sponge_x, sponge_y = medium.sponge_half_damping()  # [-]
            self._grid_arrays["sponge_half_damping_x"].upload(sponge_x)
            self._grid_arrays["sponge_half_damping_y"].upload(sponge_y)
            if self._materials is not None:
                self._materials.free()
            self._materials = GpuArray.holding(materials.table)
        except BaseException:
            self.close()
            raise
        self._medium = medium
        self._closed_axes = closed_axes(medium.reflective_mask)
        self._clear_sources()
        self.reset()

    def _allocate(self, shape: tuple[int, int]) -> None:
        """The arrays whose size depends on the grid: 22 bytes per cell. Each is stored as soon as
        it exists, so that ``close`` finds it if there is no memory for the next one."""
        cells_x, cells_y = shape
        cell_count = cells_x * cells_y
        for _ in range(4):
            self._field_arrays.append(GpuArray(4 * cell_count))
        first, second, third, fourth = self._field_arrays
        self._field_pairs = [(first, second), (third, fourth)]
        for name, byte_count in (
            ("intensity", 4 * cell_count),
            ("material_codes", 2 * cell_count),
            ("sponge_half_damping_x", 4 * cells_x),
            ("sponge_half_damping_y", 4 * cells_y),
        ):
            self._grid_arrays[name] = GpuArray(byte_count)

    @_in_context
    def close(self) -> None:
        for array in (
            *self._field_arrays,
            *self._grid_arrays.values(),
            *self._source_arrays.values(),
            *self._frame_arrays.values(),
            *(() if self._materials is None else (self._materials,)),
        ):
            array.free()
        self._field_arrays = []
        self._field_pairs = []
        self._grid_arrays = {}
        self._source_arrays = {}
        self._frame_arrays = {}
        self._materials = None
        self._clear_sources()
        self._medium = None

    def _check_open(self) -> None:
        if self._medium is None:
            raise RuntimeError("this CudaSolver is closed")

    @property
    def medium(self) -> Medium:
        self._check_open()
        return self._medium

    @property
    def step_number(self) -> int:
        return self._step_number

    # --------------------------------------------
    # Sources
    # --------------------------------------------

    def _clear_sources(self) -> None:
        self._grid_sources: tuple[GridSource, ...] = ()
        self._source_windows = ()  # per Source the steps (first, last) at which it may inject
        self._source_cells = ()

    @_in_context
    def load_sources(self, sources: Sequence[Source], design_wavelength: float) -> None:
        self._check_open()
        grid_sources = tuple(
            grid_source(source, self._medium, design_wavelength) for source in sources
        )
        packed = pack_sources(grid_sources, self.shape)
        self._clear_sources()
        for array in self._source_arrays.values():
            array.free()
        self._source_arrays = {}
        for name, values in (
            ("source_signals", packed.signals),
            ("source_entries", packed.entries),
            ("tile_source_cells", packed.tile_cells),
            ("tile_source_starts", packed.tile_starts),
        ):
            self._source_arrays[name] = GpuArray.holding(values)
        self._grid_sources = grid_sources
        self._source_windows = tuple(
            window for source in grid_sources if (window := source.active_steps()) is not None
        )
        self._source_cells = active_source_cells(grid_sources)

    @property
    def sources(self) -> tuple[GridSource, ...]:
        """The loaded Sources as rasterized onto the grid."""
        return self._grid_sources

    def _sources_active(self, step_number: int, count: int) -> bool:
        """Whether any Source may inject during so many steps from step_number."""
        return any(
            step_number + count > first and (last is None or step_number <= last)
            for first, last in self._source_windows
        )

    # --------------------------------------------
    # State
    # --------------------------------------------

    @_in_context
    def reset(self) -> None:
        self._check_open()
        for array in self._field_arrays:
            array.clear()
        self._grid_arrays["intensity"].clear()
        self._step_number = 0
        self._active_box = None

    @_in_context
    def get_state(self) -> SolverState:
        self._check_open()
        field, previous_field = self._field_pairs[0]
        return SolverState(
            step_number=self._step_number,
            field=field.download(self.shape),
            previous_field=previous_field.download(self.shape),
            intensity=self._grid_arrays["intensity"].download(self.shape),
        )

    def _state_arrays(self) -> tuple[GpuArray, GpuArray, GpuArray]:
        """Where u^n, u^(n−1) and I are now."""
        return (*self._field_pairs[0], self._grid_arrays["intensity"])

    def save_state(self) -> GpuState:
        self._check_open()
        return GpuState(self._step_number, self._medium, self._active_box, self._state_arrays())

    @_in_context
    def set_state(self, state: SolverState | SavedState) -> None:
        self._check_open()
        if isinstance(state, GpuState):
            if state.medium is not self._medium:
                raise ValueError("this state was saved with another Medium")
            state.copy_to(self._state_arrays())
            active_box = state.active_box
        else:
            active_box = self._upload_state(state)
        for array in self._field_pairs[1]:
            array.clear()  # outside the active region it has to be 0 (module docstring)
        self._step_number = state.step_number
        self._active_box = active_box

    def _upload_state(self, state: SolverState) -> CellBox | None:
        """Copy a state from the CPU to the GPU. Returns its active region."""
        if state.shape != self.shape:
            raise ValueError(f"state has shape {state.shape}, the solver's grid is {self.shape}")
        reflective = self._medium.reflective_mask
        if np.any(reflective & ((state.field != 0.0) | (state.previous_field != 0.0))):
            raise ValueError("u must be 0 in reflective cells (coefficient 0), in both time levels")
        values = (state.field, state.previous_field, state.intensity)
        for array, array_values in zip(self._state_arrays(), values, strict=True):
            array.upload(array_values)
        return nonzero_box(values)

    # --------------------------------------------
    # Time stepping
    # --------------------------------------------

    @_in_context
    def step(self, count: int = 1) -> None:
        self._check_open()
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"step count must be an integer ≥ 0, got {count!r}")
        arguments = StepArguments(
            cells_x=self.shape[0],
            cells_y=self.shape[1],
            tiles_y=tile_counts(self.shape)[1],
            intensity_rate=self._medium.intensity_rate(),  # [-]
            materials=self._materials.address,
            **{name: array.address for name, array in self._grid_arrays.items()},
            **{name: array.address for name, array in self._source_arrays.items()},
        )
        while count > 0:
            launch_steps = min(count, STEPS_PER_LAUNCH)  # [-]
            self._launch_steps(arguments, launch_steps)
            count -= launch_steps

    def _launch_steps(self, arguments: StepArguments, count: int) -> None:
        """Advance count ≤ STEPS_PER_LAUNCH steps with one launch. arguments holds everything that
        stays the same from launch to launch."""
        box = advanced_box(
            self._active_box,
            self._step_number,
            count,
            self._source_cells,
            self.shape,
            self._closed_axes,
        )
        if box is not None:  # None: everything is and stays +0.0
            (field, previous_field), (next_field, next_previous_field) = self._field_pairs
            arguments.field = field.address
            arguments.previous_field = previous_field.address
            arguments.next_field = next_field.address
            arguments.next_previous_field = next_previous_field.address
            # without its list of Source cells the kernel skips the Sources
            arguments.tile_source_starts = (
                self._source_arrays["tile_source_starts"].address
                if self._sources_active(self._step_number, count)
                else 0
            )
            first_x, first_y, tiles_x, tiles_y = touched_tiles(box)
            arguments.first_tile_x, arguments.first_tile_y = first_x, first_y
            arguments.step_number = self._step_number
            arguments.step_count = count
            self._kernels.tile_step.launch((tiles_y, tiles_x), arguments)
            self._field_pairs.reverse()
        self._active_box = box
        self._step_number += count

    @_in_context
    def synchronize(self) -> None:
        self._check_open()
        synchronize()

    # --------------------------------------------
    # Reading
    # --------------------------------------------

    def _values(self, quantity: Quantity) -> GpuArray:
        """The array of u^n [u] or I [u²]."""
        if Quantity(quantity) is Quantity.FIELD:
            return self._field_pairs[0][0]
        return self._grid_arrays["intensity"]

    def _values_of(self, others: Sequence["CudaSolver"], quantity: Quantity) -> np.ndarray:
        """The addresses of the other solvers' arrays, which a kernel adds to this one's."""
        self.check_addable(others)
        return np.array([other._values(quantity).address for other in others], dtype=np.uint64)

    @_in_context
    def sample_line(
        self,
        start: tuple[float, float],
        end: tuple[float, float],
        sample_count: int,
        quantity: Quantity = Quantity.FIELD,
        others: Sequence["CudaSolver"] = (),
    ) -> np.ndarray:
        self._check_open()
        x, y = self.sample_positions(start, end, sample_count)  # [cells]
        other_values = self._values_of(others, quantity)
        arrays: list[GpuArray] = []
        try:
            for values in (x, y):
                arrays.append(GpuArray.holding(values))
            arrays.append(GpuArray(x.nbytes))
            x_array, y_array, output = arrays
            if others:
                arrays.append(GpuArray.holding(other_values))
            arguments = SampleArguments(
                values=self._values(quantity).address,
                other_values=arrays[-1].address if others else 0,
                x=x_array.address,
                y=y_array.address,
                output=output.address,
                cells_x=self.shape[0],
                cells_y=self.shape[1],
                sample_count=sample_count,
                other_count=len(others),
            )
            self._kernels.sample_line.launch_over((sample_count, 1), arguments)
            return output.download((sample_count,))
        finally:
            for array in arrays:
                array.free()

    def _frame_array(self, name: str, byte_count: int) -> GpuArray:
        """An array for ``render`` of at least a size, kept from Frame to Frame."""
        array = self._frame_arrays.get(name)
        if array is None or array.byte_count < byte_count:
            if array is not None:
                array.free()
                del self._frame_arrays[name]
            array = self._frame_arrays[name] = GpuArray(byte_count)
        return array

    def _frame_input(self, name: str, values: np.ndarray) -> GpuArray:
        """An array with these values for ``render``, in the same memory from Frame to Frame unless
        their number changes."""
        array = self._frame_arrays.get(name)
        if array is None or array.byte_count != values.nbytes:
            if array is not None:
                array.free()
                del self._frame_arrays[name]
            array = self._frame_arrays[name] = GpuArray(values.nbytes)
        array.upload(values)
        return array

    @_in_context
    def render(
        self,
        view: ViewRectangle,
        output_size: tuple[int, int],
        quantity: Quantity,
        colormap: Colouring,
        value_range: ValueRange,
        interpolated: bool = True,
        others: Sequence["CudaSolver"] = (),
    ) -> RenderedImage:
        """See ``Solver.render``. Two launches: the pixels' values with the largest of them, then
        their colours (``wave_kernels.cu``). Light of several colours has its own kernels, and
        12 bytes more per pixel in GPU memory."""
        self._check_open()
        geometry = self.render_geometry(view, output_size)
        automatic = isinstance(value_range, AutomaticRange)
        low, high = check_value_range(value_range.fallback if automatic else value_range)
        of_light = isinstance(colormap, LightColours)
        if of_light:
            check_starts_at_zero(low)
            shares = colormap.shares(1 + len(others))
        else:
            table = pack_colormap(colormap)
        other_values = self._values_of(others, quantity)
        pixel_count = geometry.width * geometry.height
        image = self._frame_array("image", 4 * pixel_count)
        largest = self._frame_array("largest", 4)
        largest.clear()
        arguments = RenderArguments(
            values=self._values(quantity).address,
            other_values=self._frame_input("other_values", other_values).address if others else 0,
            image=image.address,
            colormap=0 if of_light else self._frame_input("colormap", table).address,
            wave_light=self._frame_input("wave_light", shares).address if of_light else 0,
            light=self._frame_array("light", 12 * pixel_count).address if of_light else 0,
            largest=largest.address,
            cells_x=geometry.cells_x,
            cells_y=geometry.cells_y,
            width=geometry.width,
            height=geometry.height,
            samples_per_pixel=geometry.samples_per_pixel,
            colormap_size=0 if of_light else table.size,
            other_count=len(others),
            first_visible_x=geometry.visible_cells_x[0],
            first_visible_y=geometry.visible_cells_y[0],
            last_visible_x=geometry.visible_cells_x[1],
            last_visible_y=geometry.visible_cells_y[1],
            grid_left=geometry.grid_left,
            grid_bottom=geometry.grid_bottom,
            cells_per_pixel_x=geometry.cells_per_pixel_x,
            cells_per_pixel_y=geometry.cells_per_pixel_y,
            visible_left=geometry.visible_left,
            visible_bottom=geometry.visible_bottom,
            visible_right=geometry.visible_right,
            visible_top=geometry.visible_top,
            low=low,
            scale=1.0 / (high - low),
            automatic_divisor=value_range.divisor if automatic else 0.0,
        )
        kernels = self._kernels
        if of_light:
            values_kernel = kernels.render_light if interpolated else kernels.render_raw_light
            colours_kernel = kernels.render_light_colours
        else:
            values_kernel = kernels.render_values if interpolated else kernels.render_raw_values
            colours_kernel = kernels.render_colours
        values_kernel.launch_over((geometry.width, geometry.height), arguments)
        colours_kernel.launch_over((pixel_count, 1), arguments)
        pixels = image.download((geometry.height, geometry.width, 4), np.uint8)
        if automatic:  # the same division as in the kernel
            high = float(largest.download((1,))[0] / np.float32(value_range.divisor))
            low, high = value_range.range_up_to(high if high >= SMALLEST_AUTOMATIC_RANGE else 0.0)
        return RenderedImage(pixels=pixels, value_range=(low, high))


def prepare_cuda_solver() -> None:
    """Do now what the first CudaSolver of a process takes extra time for, about 0.6 s in all:
    the CUDA context, loading the kernels, and Numba loading the material encoder. Raises
    CudaUnavailableError if this computer can't run the solver."""
    shape = (4, 4)
    medium = Medium(
        coefficient=np.pad(np.ones((2, 2)), 1),
        damping=np.zeros(shape),
        cell_size=1e-6,  # [m] this and the next number make no difference
        intensity_time_constant=1e-14,  # [s]
    )
    with CudaSolver(medium) as solver:
        solver.synchronize()
