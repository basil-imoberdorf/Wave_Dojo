"""Rendering a Frame on the GPU (SPEC §4, WP1.10): crop, resample, scale and colormap.

The colormap in most tests is an index code: entry i has red = i mod 256 and green = i // 256,
so each pixel tells which table entry it got. The GPU kernel is compared with the NumPy
reference ``render_reference`` and with cases whose answer is known exactly.
"""

import numpy as np
import pytest

from wave_dojo.solver import Medium, Quantity, SolverState
from wave_dojo.solver.rendering import (
    MAXIMUM_SAMPLES_PER_PIXEL,
    pack_colormap,
    render_geometry,
    render_reference,
)

CELL_SIZE = 1e-6  # [m]
TABLE_SIZE = 257  # [-]


def index_table(size: int = TABLE_SIZE) -> np.ndarray:
    """A colormap whose entry i encodes i in red (low byte) and green (high byte)."""
    index = np.arange(size)
    table = np.zeros((size, 4), dtype=np.uint8)
    table[:, 0] = index % 256
    table[:, 1] = index // 256
    table[:, 2] = 7
    table[:, 3] = 255
    return table


def decode(image: np.ndarray) -> np.ndarray:
    """Table index per pixel [-], −1 where transparent."""
    index = image[..., 0].astype(np.int64) + 256 * image[..., 1].astype(np.int64)
    return np.where(image[..., 3] == 0, -1, index)


def open_medium(shape, sponge_cells: int = 0) -> Medium:
    """A grid of vacuum with no reflective cells. With sponge_cells, the visible Scene is the
    grid minus that many cells on every side, like a Sponge Layer."""
    cells_x, cells_y = shape
    return Medium(
        coefficient=np.ones(shape),
        damping=np.zeros(shape),
        cell_size=CELL_SIZE,
        intensity_time_constant=1e-14,
        origin=(-sponge_cells * CELL_SIZE, -sponge_cells * CELL_SIZE),
        visible_size=(
            (cells_x - 2 * sponge_cells) * CELL_SIZE,
            (cells_y - 2 * sponge_cells) * CELL_SIZE,
        ),
    )


@pytest.fixture(scope="module")
def make_solver(taichi_gpu):
    from wave_dojo.solver.taichi_solver import TaichiSolver

    solvers = []

    def make(medium: Medium, field: np.ndarray, intensity: np.ndarray | None = None):
        solver = TaichiSolver(medium)
        solver.set_state(
            SolverState(
                step_number=0,
                field=field,
                previous_field=np.zeros(medium.shape, dtype=np.float32),
                intensity=np.zeros(medium.shape) if intensity is None else intensity,
            )
        )
        solvers.append(solver)
        return solver

    yield make
    for solver in solvers:
        solver.close()


def whole_view(medium: Medium) -> tuple[float, float, float, float]:
    width, height = medium.visible_size
    return (0.0, 0.0, width, height)


def test_a_uniform_field_maps_to_the_table_entry_of_its_value(make_solver):
    medium = open_medium((64, 48))
    for value, expected in ((0.0, 128), (-1.0, 0), (1.0, 256), (0.5, 192), (5.0, 256)):
        solver = make_solver(medium, np.full(medium.shape, value, dtype=np.float32))
        image = solver.render(whole_view(medium), (40, 30), Quantity.FIELD, index_table(), (-1, 1))
        assert image.shape == (30, 40, 4)
        assert image.dtype == np.uint8
        assert np.all(decode(image) == expected), value


def test_row_zero_is_the_bottom_and_column_zero_the_left_of_the_view(make_solver):
    medium = open_medium((64, 64))
    field = np.zeros(medium.shape, dtype=np.float32)
    field[:32, :32] = -1.0  # lower left, grid index [ix, iy]
    field[32:, 32:] = 1.0  # upper right
    solver = make_solver(medium, field)
    index = decode(
        solver.render(whole_view(medium), (8, 8), Quantity.FIELD, index_table(), (-1, 1))
    )
    assert index[0, 0] == 0  # bottom-left pixel: u = −1
    assert index[-1, -1] == 256  # top-right pixel: u = +1
    assert index[0, -1] == 128 and index[-1, 0] == 128


def test_pixels_outside_the_visible_scene_are_transparent_so_the_sponge_layer_stays_hidden(
    make_solver,
):
    medium = open_medium((40, 40), sponge_cells=10)  # visible Scene: 20 × 20 cells
    field = np.full(medium.shape, 1.0, dtype=np.float32)
    field[10:30, 10:30] = -1.0  # the visible part differs from the sponge
    solver = make_solver(medium, field)
    # a view of 40 × 40 µm centred on the visible Scene, one pixel per cell
    view = (-10e-6, -10e-6, 30e-6, 30e-6)
    index = decode(solver.render(view, (40, 40), Quantity.FIELD, index_table(), (-1, 1)))
    assert np.all(index[10:30, 10:30] == 0)
    outside = np.ones((40, 40), dtype=bool)
    outside[10:30, 10:30] = False
    assert np.all(index[outside] == -1)


def test_zoomed_out_pixels_average_their_cells_rather_than_alias(make_solver):
    medium = open_medium((128, 16))
    field = np.zeros(medium.shape, dtype=np.float32)
    field[0::2, :] = 1.0
    field[1::2, :] = -1.0  # alternates every cell: unresolved at 2 cells per pixel
    solver = make_solver(medium, field)
    geometry = solver.render_geometry(whole_view(medium), (64, 8))
    assert geometry.samples_per_pixel == 2
    index = decode(
        solver.render(whole_view(medium), (64, 8), Quantity.FIELD, index_table(), (-1, 1))
    )
    assert np.all(index == 128)  # the mean, u = 0, not a fake pattern


def test_samples_per_pixel_follow_the_zoom_and_are_capped():
    for cells_per_pixel, expected in ((0.25, 1), (1.0, 1), (1.5, 2), (2.0, 2), (3.2, 4), (9, 4)):
        geometry = render_geometry(
            (0.0, 0.0, 100 * cells_per_pixel * CELL_SIZE, 10 * CELL_SIZE),
            (100, 10),
            (2000, 2000),
            CELL_SIZE,
            (0.0, 0.0),
            None,
        )
        assert geometry.samples_per_pixel == min(expected, MAXIMUM_SAMPLES_PER_PIXEL)


def test_the_intensity_view_reads_the_intensity(make_solver):
    medium = open_medium((32, 32))
    solver = make_solver(
        medium, np.zeros(medium.shape, dtype=np.float32), np.full(medium.shape, 0.25)
    )
    index = decode(
        solver.render(whole_view(medium), (16, 16), Quantity.INTENSITY, index_table(), (0, 1))
    )
    assert np.all(index == 64)


@pytest.mark.parametrize(
    ("view_cells", "output_size"),
    [
        ((0, 0, 200, 150), (200, 150)),  # one cell per pixel
        ((0, 0, 200, 150), (77, 61)),  # zoomed out, 2.6 cells per pixel → 3 × 3 samples
        ((0, 0, 200, 150), (40, 30)),  # 5 cells per pixel → capped at 4 × 4
        ((31.3, 17.9, 52.1, 33.3), (301, 223)),  # zoomed in on a corner of a cell
        ((-25, -10, 230, 170), (190, 133)),  # beyond the visible Scene on every side
    ],
)
def test_the_gpu_matches_the_numpy_reference(make_solver, view_cells, output_size):
    medium = open_medium((220, 170), sponge_cells=10)
    rng = np.random.default_rng(7)
    ix, iy = np.meshgrid(np.arange(220), np.arange(170), indexing="ij")
    field = (
        np.sin(2 * np.pi * (ix / 13.7 + iy / 29.1)) + 0.3 * rng.standard_normal(medium.shape)
    ).astype(np.float32)
    solver = make_solver(medium, field)
    view = tuple(value * CELL_SIZE for value in view_cells)
    image = solver.render(view, output_size, Quantity.FIELD, index_table(), (-1.2, 1.2))
    reference = render_reference(
        field, solver.render_geometry(view, output_size), index_table(), (-1.2, 1.2)
    )
    gpu_index, reference_index = decode(image), decode(reference)
    assert np.array_equal(gpu_index == -1, reference_index == -1)  # same transparent pixels
    difference = np.abs(gpu_index - reference_index)
    # float32 rounding (fused multiply-add, summation order) may tip a value across the boundary
    # between two table entries, never further
    assert difference.max() <= 1
    assert np.count_nonzero(difference) <= 0.001 * difference.size


def test_colormap_packing_reads_rgba_byte_by_byte():
    table = np.array([[1, 2, 3, 4], [250, 251, 252, 253]], dtype=np.uint8)
    packed = pack_colormap(table)
    assert packed.dtype == np.uint32
    assert np.array_equal(packed.view(np.uint8).reshape(2, 4), table)


@pytest.mark.parametrize(
    ("view", "output_size", "colormap", "value_range"),
    [
        ((0, 0, 0, 1e-5), (10, 10), index_table(), (-1, 1)),  # empty view
        ((0, 0, 1e-5, np.nan), (10, 10), index_table(), (-1, 1)),
        ((0, 0, 1e-5, 1e-5), (0, 10), index_table(), (-1, 1)),
        ((0, 0, 1e-5, 1e-5), (10.0, 10), index_table(), (-1, 1)),
        ((0, 0, 1e-5, 1e-5), (10, 10), index_table()[:, :3], (-1, 1)),
        ((0, 0, 1e-5, 1e-5), (10, 10), index_table().astype(np.float32), (-1, 1)),
        ((0, 0, 1e-5, 1e-5), (10, 10), index_table(), (1, 1)),
        ((0, 0, 1e-5, 1e-5), (10, 10), index_table(), (0, np.inf)),
    ],
)
def test_render_rejects_invalid_arguments(make_solver, view, output_size, colormap, value_range):
    medium = open_medium((16, 16))
    solver = make_solver(medium, np.zeros(medium.shape, dtype=np.float32))
    with pytest.raises(ValueError):
        solver.render(view, output_size, Quantity.FIELD, colormap, value_range)
