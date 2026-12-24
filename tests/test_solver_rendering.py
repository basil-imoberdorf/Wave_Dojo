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
    AutomaticRange,
    LightColours,
    RenderedImage,
    pack_colormap,
    render_geometry,
    render_reference,
    srgb_encoded,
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


def decode(rendered: RenderedImage) -> np.ndarray:
    """Table index per pixel [-], −1 where transparent."""
    image = rendered.pixels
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
def make_solver(solver_class):
    solvers = []

    def make(medium: Medium, field: np.ndarray, intensity: np.ndarray | None = None):
        solver = solver_class(medium)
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
        rendered = solver.render(
            whole_view(medium), (40, 30), Quantity.FIELD, index_table(), (-1, 1)
        )
        assert rendered.pixels.shape == (30, 40, 4)
        assert rendered.pixels.dtype == np.uint8
        assert rendered.value_range == (-1.0, 1.0)
        assert np.all(decode(rendered) == expected), value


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


VIEWS_AND_SIZES = [
    ((0, 0, 200, 150), (200, 150)),  # one cell per pixel
    ((0, 0, 200, 150), (77, 61)),  # zoomed out, 2.6 cells per pixel → 3 × 3 samples
    ((0, 0, 200, 150), (40, 30)),  # 5 cells per pixel → capped at 4 × 4
    ((31.3, 17.9, 52.1, 33.3), (301, 223)),  # zoomed in on a corner of a cell
    ((-25, -10, 230, 170), (190, 133)),  # beyond the visible Scene on every side
]


def noisy_wave(medium: Medium) -> np.ndarray:
    """A plane wave with noise, |u| up to about 2, as float32 [ix, iy]."""
    rng = np.random.default_rng(7)
    ix, iy = np.meshgrid(*(np.arange(cells) for cells in medium.shape), indexing="ij")
    return (
        np.sin(2 * np.pi * (ix / 13.7 + iy / 29.1)) + 0.3 * rng.standard_normal(medium.shape)
    ).astype(np.float32)


def assert_same_image(image: RenderedImage, reference: RenderedImage) -> None:
    gpu_index, reference_index = decode(image), decode(reference)
    assert np.array_equal(gpu_index == -1, reference_index == -1)  # same transparent pixels
    difference = np.abs(gpu_index - reference_index)
    # float32 rounding (fused multiply-add, summation order) may tip a value across the boundary
    # between two table entries, never further
    assert difference.max() <= 1
    assert np.count_nonzero(difference) <= 0.001 * difference.size


@pytest.mark.parametrize(("view_cells", "output_size"), VIEWS_AND_SIZES)
def test_the_gpu_matches_the_numpy_reference(make_solver, view_cells, output_size):
    medium = open_medium((220, 170), sponge_cells=10)
    field = noisy_wave(medium)
    solver = make_solver(medium, field)
    view = tuple(value * CELL_SIZE for value in view_cells)
    image = solver.render(view, output_size, Quantity.FIELD, index_table(), (-1.2, 1.2))
    geometry = solver.render_geometry(view, output_size)
    assert_same_image(image, render_reference(field, geometry, index_table(), (-1.2, 1.2)))


# ============================================
# THE AUTOMATIC RANGE (WP2.3)
# ============================================

FIELD_FALLBACK = (-2.0, 2.0)  # [u]
INTENSITY_FALLBACK = (0.0, 4.0)  # [u²]


@pytest.fixture(scope="module")
def wave_and_solver(make_solver):
    """A noisy wave [u] with a far larger value in the Sponge Layer, loaded with its square as
    the Intensity."""
    medium = open_medium((220, 170), sponge_cells=10)
    field = noisy_wave(medium)
    field[3, 3] = 50.0  # [u] no view may show it
    return field, make_solver(medium, field, field**2)


@pytest.mark.parametrize("divisor", [1.0, 3.7])
@pytest.mark.parametrize("quantity", list(Quantity))
@pytest.mark.parametrize(("view_cells", "output_size"), VIEWS_AND_SIZES)
def test_the_automatic_range_of_the_gpu_is_that_of_the_reference(
    wave_and_solver, view_cells, output_size, quantity, divisor
):
    field, solver = wave_and_solver
    view = tuple(value * CELL_SIZE for value in view_cells)
    values, fallback = (
        (field, FIELD_FALLBACK) if quantity is Quantity.FIELD else (field**2, INTENSITY_FALLBACK)
    )
    automatic = AutomaticRange(fallback=fallback, divisor=divisor)
    image = solver.render(view, output_size, quantity, index_table(), automatic)
    geometry = solver.render_geometry(view, output_size)
    reference = render_reference(values, geometry, index_table(), automatic)
    # A position near cell 200 is rounded to 1.5e-5 cells in float32, and in this noise the value
    # changes by its own size from cell to cell.
    assert image.value_range == pytest.approx(reference.value_range, rel=1.5e-5)
    assert_same_image(image, reference)
    low, high = image.value_range
    assert low == (-high if quantity is Quantity.FIELD else 0.0)
    assert 0.0 < high < 10.0 / divisor  # not the 50 (or 2,500) of the Sponge Layer
    # at Gain 1 exactly the brightest pixels reach the end of the colormap
    index = decode(image)
    shown = index[index >= 0]
    extreme = max(shown.max() - 128, 128 - shown.min()) + 128 if low < 0 else shown.max()
    assert extreme == 256
    if divisor > 1.0:
        assert np.count_nonzero(shown == 256) > 1  # the Gain drives more of them there


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_the_brightest_pixel_maps_to_the_end_of_the_colormap(make_solver, sign):
    medium = open_medium((64, 64))
    field = np.zeros(medium.shape, dtype=np.float32)
    field[10:12, 20:22] = sign * 0.03  # [u]
    field[40:42, 20:22] = -sign * 0.015  # [u]
    intensity = field**2  # [u²]
    solver = make_solver(medium, field, intensity)
    arguments = (whole_view(medium), (64, 64))
    image = solver.render(
        *arguments, Quantity.FIELD, index_table(), AutomaticRange(fallback=FIELD_FALLBACK)
    )
    assert image.value_range == pytest.approx((-0.03, 0.03), rel=1e-6)
    index = decode(image)  # [row, column] = [iy, ix]
    assert index[20, 10] == (256 if sign > 0 else 0)
    assert index[20, 40] == (64 if sign > 0 else 192)
    assert index[50, 50] == 128  # u = 0 stays at the centre
    image = solver.render(
        *arguments, Quantity.INTENSITY, index_table(), AutomaticRange(fallback=INTENSITY_FALLBACK)
    )
    assert image.value_range == pytest.approx((0.0, 0.0009), rel=1e-6)
    index = decode(image)
    assert (index[20, 10], index[20, 40], index[50, 50]) == (256, 64, 0)


@pytest.mark.parametrize("value", [0.0, 1e-42])  # [u] at rest, and a denormal number
def test_an_image_without_waves_falls_back_to_the_fixed_scale(make_solver, value):
    medium = open_medium((40, 40), sponge_cells=10)
    field = np.full(medium.shape, value, dtype=np.float32)
    field[0, 0] = 1.0  # hidden in the Sponge Layer
    solver = make_solver(medium, field)
    for quantity, fallback, expected in (
        (Quantity.FIELD, FIELD_FALLBACK, 128),
        (Quantity.INTENSITY, INTENSITY_FALLBACK, 0),
    ):
        automatic = AutomaticRange(fallback=fallback, divisor=5.0)
        image = solver.render(whole_view(medium), (20, 20), quantity, index_table(), automatic)
        assert image.value_range == fallback
        assert np.all(decode(image) == expected)
    reference = render_reference(
        field,
        solver.render_geometry(whole_view(medium), (20, 20)),
        index_table(),
        AutomaticRange(fallback=FIELD_FALLBACK, divisor=5.0),
    )
    assert reference.value_range == FIELD_FALLBACK and np.all(decode(reference) == 128)


def test_a_view_beside_the_scene_falls_back_to_the_fixed_scale(make_solver):
    medium = open_medium((16, 16))
    solver = make_solver(medium, np.ones(medium.shape, dtype=np.float32))
    beside = (20e-6, 0.0, 30e-6, 10e-6)  # [m]
    automatic = AutomaticRange(fallback=FIELD_FALLBACK)
    image = solver.render(beside, (8, 8), Quantity.FIELD, index_table(), automatic)
    assert image.value_range == FIELD_FALLBACK and np.all(decode(image) == -1)


@pytest.mark.parametrize(
    ("fallback", "divisor"),
    [((-1.0, 2.0), 1.0), ((0.5, 1.0), 1.0), ((0.0, 0.0), 1.0), ((-1.0, 1.0), 0.0)],
)
def test_an_impossible_automatic_range_is_rejected(fallback, divisor):
    with pytest.raises(ValueError):
        AutomaticRange(fallback=fallback, divisor=divisor)


# ============================================
# RAW VALUES (WP3.16)
# ============================================


@pytest.mark.parametrize("value_range", ["fixed", "automatic"])
@pytest.mark.parametrize("quantity", list(Quantity))
@pytest.mark.parametrize(("view_cells", "output_size"), VIEWS_AND_SIZES)
def test_raw_values_of_the_gpu_are_those_of_the_reference(
    wave_and_solver, view_cells, output_size, quantity, value_range
):
    field, solver = wave_and_solver
    view = tuple(value * CELL_SIZE for value in view_cells)
    values, fallback = (
        (field, FIELD_FALLBACK) if quantity is Quantity.FIELD else (field**2, INTENSITY_FALLBACK)
    )
    if value_range == "automatic":
        fallback = AutomaticRange(fallback=fallback, divisor=1.3)
    image = solver.render(view, output_size, quantity, index_table(), fallback, False)
    geometry = solver.render_geometry(view, output_size)
    reference = render_reference(values, geometry, index_table(), fallback, False)
    assert image.value_range == reference.value_range  # one cell's own value, so without rounding
    assert_same_image(image, reference)


# ============================================
# THE SUM OF SEVERAL WAVES (WP4.4a)
# ============================================


@pytest.fixture(scope="module")
def three_waves(make_solver):
    """Three waves [u] of different size and their solvers, with the squares as Intensities."""
    medium = open_medium((220, 170), sponge_cells=10)
    wave = noisy_wave(medium)
    fields = [wave, 0.6 * wave[::-1], np.float32(-0.8) * wave[:, ::-1]]
    fields[1][3, 3] = 50.0  # [u] in the Sponge Layer, no view may show it
    return fields, [make_solver(medium, field, field**2) for field in fields]


@pytest.mark.parametrize("interpolated", [True, False], ids=["interpolated", "raw"])
@pytest.mark.parametrize("value_range", ["fixed", "automatic"])
@pytest.mark.parametrize("quantity", list(Quantity))
@pytest.mark.parametrize(("view_cells", "output_size"), VIEWS_AND_SIZES)
def test_the_image_of_a_sum_is_that_of_the_reference(
    three_waves, view_cells, output_size, quantity, value_range, interpolated
):
    fields, (solver, *others) = three_waves
    view = tuple(value * CELL_SIZE for value in view_cells)
    values, scale = (
        (fields, FIELD_FALLBACK)
        if quantity is Quantity.FIELD
        else ([field**2 for field in fields], INTENSITY_FALLBACK)
    )
    if value_range == "automatic":
        scale = AutomaticRange(fallback=scale, divisor=1.3)
    image = solver.render(
        view, output_size, quantity, index_table(), scale, interpolated, others=others
    )
    geometry = solver.render_geometry(view, output_size)
    reference = render_reference(
        values[0], geometry, index_table(), scale, interpolated, others=values[1:]
    )
    if interpolated:  # positions are rounded, as for one wave
        assert image.value_range == pytest.approx(reference.value_range, rel=1.5e-5)
    else:
        assert image.value_range == reference.value_range
    assert_same_image(image, reference)
    alone = solver.render(view, output_size, quantity, index_table(), scale, interpolated)
    assert np.count_nonzero(decode(alone) != decode(image)) > 0.5 * np.count_nonzero(
        decode(image) >= 0
    )


def test_the_automatic_range_is_that_of_the_sum_and_not_of_the_waves(make_solver):
    """Two waves that cancel out except in one place."""
    medium = open_medium((40, 40))
    field = np.full(medium.shape, 0.75, dtype=np.float32)  # [u]
    opposite = -field
    opposite[20:24, 20:24] = -0.5  # [u]
    solver, other = make_solver(medium, field), make_solver(medium, opposite)
    image = solver.render(
        whole_view(medium),
        (40, 40),
        Quantity.FIELD,
        index_table(),
        AutomaticRange(fallback=FIELD_FALLBACK),
        others=[other],
    )
    assert image.value_range == (-0.25, 0.25)
    index = decode(image)
    assert (index[21, 21], index[5, 5]) == (256, 128)


# ============================================
# LIGHT OF SEVERAL COLOURS (WP4.6)
# ============================================

RED, GREEN, BLUE = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)  # [-]
ORANGE = (1.0, 0.35, 0.0)  # [-]


@pytest.mark.parametrize("colours", [(RED, GREEN, BLUE), (ORANGE, GREEN, (0.4, 0.1, 1.0))])
@pytest.mark.parametrize("interpolated", [True, False], ids=["interpolated", "raw"])
@pytest.mark.parametrize("value_range", ["fixed", "automatic"])
@pytest.mark.parametrize("quantity", list(Quantity))
@pytest.mark.parametrize(("view_cells", "output_size"), VIEWS_AND_SIZES)
def test_coloured_light_is_that_of_the_reference(
    three_waves, view_cells, output_size, quantity, value_range, interpolated, colours
):
    fields, (solver, *others) = three_waves
    view = tuple(value * CELL_SIZE for value in view_cells)
    values = fields if quantity is Quantity.FIELD else [field**2 for field in fields]
    scale = (0.0, 1.5)  # [u] or [u²]
    if value_range == "automatic":
        scale = AutomaticRange(fallback=scale, divisor=1.3)
    arguments = (LightColours(colours), scale, interpolated)
    image = solver.render(view, output_size, quantity, *arguments, others=others)
    geometry = solver.render_geometry(view, output_size)
    reference = render_reference(values[0], geometry, *arguments, others=values[1:])
    assert image.value_range == pytest.approx(reference.value_range, rel=1.5e-5)
    assert np.array_equal(image.pixels[..., 3], reference.pixels[..., 3])
    difference = np.abs(image.pixels.astype(int) - reference.pixels.astype(int))
    assert difference.max() <= 1
    assert np.count_nonzero(difference) <= 0.002 * difference.size
    inside = image.pixels[..., 3] == 255
    assert np.all(image.pixels[~inside] == 0)
    if value_range == "automatic":  # the brightest pixel is at the end
        assert image.pixels[inside][:, :3].max() == 255


@pytest.fixture(scope="module")
def equal_waves(make_solver):
    """Three solvers with the same wave: u rises from −1 to 1 along x, and I = u²."""
    medium = open_medium((65, 20))
    field = np.repeat(np.linspace(-1.0, 1.0, 65, dtype=np.float32)[:, None], 20, axis=1)  # [u]
    return field[:, 0], [make_solver(medium, field, field**2) for _ in range(3)]


def one_row(solver, quantity, colours, value_range=(0.0, 1.0), others=()) -> np.ndarray:
    """The colours along x [column, channel], one pixel per cell."""
    view = whole_view(solver.medium)
    image = solver.render(
        view, (65, 20), quantity, LightColours(colours), value_range, others=others
    )
    assert np.all(image.pixels == image.pixels[:1])
    return image.pixels[0, :, :3].astype(int)


@pytest.mark.parametrize("quantity", list(Quantity))
def test_equal_waves_of_the_three_primaries_are_grey_to_white(equal_waves, quantity):
    field, (solver, *others) = equal_waves
    row = one_row(solver, quantity, (RED, GREEN, BLUE), others=others)
    assert np.all(row == row[:, :1])
    assert row[-1].tolist() == [255, 255, 255] and row[32].tolist() == [0, 0, 0]
    if quantity is Quantity.FIELD:
        assert not row[:33].any()  # troughs give no light
        assert np.all(np.diff(row[32:, 0]) > 0)
        assert row[48, 0] == 188  # half of the light, u = 0.5, in sRGB
    else:
        assert np.array_equal(row, row[::-1])


def test_a_single_wave_has_only_its_own_colour(equal_waves):
    _, (solver, *_) = equal_waves
    row = one_row(solver, Quantity.FIELD, (GREEN,))
    assert row[-1].tolist() == [0, 255, 0] and not row[:, [0, 2]].any()
    row = one_row(solver, Quantity.FIELD, (ORANGE,))
    assert row[-1].tolist() == [255, round(255 * float(srgb_encoded(0.35))), 0]


def test_colours_that_add_up_to_more_than_the_screen_can_show_are_divided(equal_waves):
    """Two red waves and one that is orange: all together they are at the end of the range, and
    the picture still has the mixture's own colour."""
    _, (solver, *others) = equal_waves
    row = one_row(solver, Quantity.INTENSITY, (RED, RED, ORANGE), others=others)
    assert row[-1].tolist() == [255, round(255 * float(srgb_encoded(0.35 / 3))), 0]
    # below 1 nothing is divided
    dark = (0.25, 0.0, 0.0)  # [-]
    row = one_row(solver, Quantity.INTENSITY, (dark, dark, dark), others=others)
    assert row[-1].tolist() == [round(255 * float(srgb_encoded(0.75))), 0, 0]


def test_the_automatic_range_of_light_is_its_largest_channel(equal_waves):
    _, (solver, *others) = equal_waves
    view = whole_view(solver.medium)
    automatic = AutomaticRange(fallback=(0.0, 7.0), divisor=2.0)
    for colours, expected in (((RED, RED, GREEN), 0.5), (((0.2, 0.1, 0.0),) * 3, 0.3)):
        image = solver.render(
            view, (65, 20), Quantity.FIELD, LightColours(colours), automatic, others=others
        )
        assert image.value_range == (0.0, pytest.approx(expected, rel=1e-6))
    # only troughs: there is no light, so it falls back to the fixed scale
    left = (0.0, 0.0, 0.4 * view[2], view[3])
    image = solver.render(left, (9, 9), Quantity.FIELD, LightColours((RED,)), automatic)
    assert image.value_range == (0.0, 7.0) and not image.pixels[..., :3].any()


def test_light_colours_that_dont_fit_are_rejected(equal_waves):
    _, (solver, *others) = equal_waves
    arguments = (whole_view(solver.medium), (8, 8), Quantity.FIELD)
    with pytest.raises(ValueError, match="1 waves, but colours for 2"):
        solver.render(*arguments, LightColours((RED, GREEN)), (0.0, 1.0))
    with pytest.raises(ValueError, match="3 waves, but colours for 1"):
        solver.render(*arguments, LightColours((RED,)), (0.0, 1.0), others=others)
    for value_range in ((-1.0, 1.0), AutomaticRange(fallback=(-1.0, 1.0))):
        with pytest.raises(ValueError, match="begin at 0"):
            solver.render(*arguments, LightColours((RED,)), value_range)
    for colours in ((), ((1.0, 0.0),), ((1.1, 0.0, 0.0),), ((-0.1, 0.0, 0.0),)):
        with pytest.raises(ValueError, match="red, green and blue"):
            LightColours(colours)


def test_every_pixel_of_a_cell_has_the_colour_of_its_own_value(make_solver):
    """Compared with the solver's state, without the reference. The view cuts cells on all sides,
    and reaches beyond the Scene at the right, where a cell of the Sponge Layer follows."""
    medium = open_medium((60, 50), sponge_cells=10)  # visible: cells 0 to 39 and 0 to 29
    rng = np.random.default_rng(3)
    field = rng.uniform(-1.0, 1.0, medium.shape).astype(np.float32)
    solver = make_solver(medium, field)
    state = solver.get_state().field
    pixels_per_cell = 20
    left, bottom, width, height = 33.35, 11.85, 8, 5  # [cells]
    view = tuple(value * CELL_SIZE for value in (left, bottom, left + width, bottom + height))
    size = (width * pixels_per_cell, height * pixels_per_cell)
    index = decode(solver.render(view, size, Quantity.FIELD, index_table(), (-1, 1), False))
    for row in range(size[1]):
        iy = int(np.floor(bottom + (row + 0.5) / pixels_per_cell))
        for column in range(size[0]):
            ix = int(np.floor(left + (column + 0.5) / pixels_per_cell))
            expected = -1
            if ix < 40:
                expected = int((state[10 + ix, 10 + iy] + 1.0) / 2.0 * 256 + 0.5)
            assert index[row, column] == expected, (ix, iy)


def test_raw_values_stay_inside_the_scene_on_its_very_edge(make_solver):
    """A pixel whose centre lies exactly on the Edge shows the last cell of the Scene, not the first
    one of the Sponge Layer."""
    medium = open_medium((40, 40), sponge_cells=10)  # visible Scene: 20 × 20 cells
    field = np.full(medium.shape, 1.0, dtype=np.float32)
    field[10:30, 10:30] = -1.0
    solver = make_solver(medium, field)
    # 1 pixel per cell, shifted by half a cell: the centres lie on 0, 1, ... 20
    view = tuple(value * CELL_SIZE for value in (-0.5, -0.5, 20.5, 20.5))
    index = decode(solver.render(view, (21, 21), Quantity.FIELD, index_table(), (-1, 1), False))
    assert set(np.unique(index)) <= {0, -1}  # rounding may put a centre beyond the Edge
    assert np.all(index[1:-1, 1:-1] == 0)


def test_zoomed_out_raw_values_are_not_averaged(make_solver):
    medium = open_medium((128, 16))
    field = np.where(np.arange(128) % 2 == 0, 1.0, -1.0)[:, None] * np.ones((1, 16))
    solver = make_solver(medium, field.astype(np.float32))
    view = (0.0, 0.0, 128 * CELL_SIZE, 16 * CELL_SIZE)
    # 3.2 cells per pixel: every value is that of a cell, and never their mean
    index = decode(solver.render(view, (40, 5), Quantity.FIELD, index_table(), (-1, 1), False))
    assert set(np.unique(index)) == {0, 256}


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
