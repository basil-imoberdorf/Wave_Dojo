"""Rendering a Frame: crop, resample, scale and colormap one grid field (SPEC §4, WP1.10).

``Solver.render`` turns u or I into an RGBA image of the screen view's size, a ``RenderedImage``.
This module holds what every implementation shares, in NumPy only: the checks of its arguments,
the mapping from image pixels to grid coordinates (``RenderGeometry``), the ``AutomaticRange``,
and ``render_reference``, the NumPy reference that the tests compare the GPU kernel with.

The algorithm, per pixel:

1. Its centre is mapped to the grid. Outside the visible Scene the pixel is transparent
   (0, 0, 0, 0), so the Sponge Layer stays hidden (SPEC §3.4).
2. Zoomed out, a pixel covers several cells, and a single sample would alias the wave fringes.
   The pixel therefore takes s × s samples on a regular sub-pixel grid, with s = the number of
   cells per pixel rounded up, at most ``MAXIMUM_SAMPLES_PER_PIXEL``. Zoomed in, s = 1.
3. Each sample is interpolated bilinearly between cell centres (as ``sample_line``), after
   clamping it into the visible Scene. The pixel value is the mean of its samples: a box filter,
   which averages unresolved fringes toward 0 rather than inventing a pattern.
4. The value is scaled linearly from value_range = (low, high) to [0, 1], clamped, and rounded
   to the nearest entry of the colormap table.

With an ``AutomaticRange`` the range follows from the pixel values of step 3 (WP2.3), and is
returned with the image. The maximum is taken over the image's own pixels, not over the cells: it
is what the view shows, after averaging, so the brightest pixel gets the end of the colormap.

**Raw values** (``interpolated=False``, WP3.16) replace steps 2 and 3: a pixel takes the value of
the one cell in which its centre lies. Zoomed in, a cell is an even square of its own value. Zoomed
out, most cells are left out, so fringes can alias to patterns that aren't in the waves.

**The sum of several waves** (ADR 0008): each grid field gets its own pixel values by steps 2 and 3,
or as raw values. They are added in the order given, and the sum is scaled and coloured. An
``AutomaticRange`` is therefore that of the sum.

**Light of several colours** (``LightColours`` instead of a colormap, WP4.6): every wave has a
colour, and a pixel gets three values, its amounts of red, green and blue light. Each is the sum
over the waves of the colour's share × the wave's pixel value. What is negative, the troughs of u,
counts as 0, so a Field shows its crests alone. The range begins at 0. Each of the three is scaled
by it, clamped to [0, 1], and only then encoded for the screen (``srgb_encoded``), because amounts
of light can be added up and bytes of an image can't. An ``AutomaticRange`` ends at the largest of
the three in the whole image.

Image layout: ``(height, width, 4)`` uint8 RGBA, **row 0 at the bottom of the view** (the
smallest y), like the Scene's y axis and pyqtgraph's view boxes. Flip it (``np.flipud``) for a
conventional top-down image file.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

MAXIMUM_SAMPLES_PER_PIXEL = 4  # [-] per axis, so at most 16 samples per pixel
MAXIMUM_OUTPUT_SIZE = 16_384  # [px] per axis
SMALLEST_AUTOMATIC_RANGE = float(np.finfo(np.float32).tiny)  # [u] or [u²] 1.2e-38
_CELLS_PER_PIXEL_TOLERANCE = 1e-6  # [-] 2.0000001 cells per pixel still counts as 2
_CELL_TOLERANCE = 1e-6  # [cells] of a cell, less than this is a rounding error

# [-] below this amount of light, sRGB is proportional to it (IEC 61966-2-1)
_LARGEST_PROPORTIONAL_LIGHT = 0.0031308

type ViewRectangle = tuple[float, float, float, float]  # [m] (x_min, y_min, x_max, y_max)


@dataclass(frozen=True, kw_only=True)
class RenderGeometry:
    """Where each output pixel lies on the grid.

    Grid coordinates are in cells, with 0 at the grid's lower-left corner, so cell (ix, iy)
    spans [ix, ix + 1] × [iy, iy + 1] and its centre sits at (ix + 0.5, iy + 0.5).
    """

    width: int  # [px]
    height: int  # [px]
    grid_left: float  # [cells] grid x of the view's left edge
    grid_bottom: float  # [cells] grid y of the view's bottom edge
    cells_per_pixel_x: float  # [cells/px]
    cells_per_pixel_y: float  # [cells/px]
    samples_per_pixel: int  # [-] s, per axis
    visible_left: float  # [cells] the visible Scene in grid coordinates
    visible_bottom: float  # [cells]
    visible_right: float  # [cells]
    visible_top: float  # [cells]
    cells_x: int  # [-] grid shape
    cells_y: int  # [-]
    visible_cells_x: tuple[int, int]  # [-] first and last ix of the visible Scene
    visible_cells_y: tuple[int, int]  # [-] first and last iy


def render_geometry(
    view: ViewRectangle,
    output_size: tuple[int, int],
    shape: tuple[int, int],
    cell_size: float,
    origin: tuple[float, float],
    visible_size: tuple[float, float] | None,
) -> RenderGeometry:
    """Check the view and output size, and map them onto a grid.

    Args:
        view: (x_min, y_min, x_max, y_max) [m] in Scene coordinates, the area the image shows.
        output_size: (width, height) [px] of the image.
        shape: grid shape (cells along x, cells along y) [-].
        cell_size: dx [m].
        origin: Scene coordinates [m] of the grid's lower-left corner (``Medium.origin``).
        visible_size: (width, height) [m] of the visible Scene, which starts at the Scene origin.
            None: the whole grid is visible.
    """
    if len(view) != 4 or not all(math.isfinite(value) for value in view):
        raise ValueError(
            f"view must be four finite numbers (x_min, y_min, x_max, y_max) [m], got {view}"
        )
    x_min, y_min, x_max, y_max = (float(value) for value in view)
    if not (x_max > x_min and y_max > y_min):
        raise ValueError(f"view must have x_max > x_min and y_max > y_min, got {view}")
    if len(output_size) != 2 or not all(
        isinstance(size, int | np.integer) and 1 <= size <= MAXIMUM_OUTPUT_SIZE
        for size in output_size
    ):
        raise ValueError(
            f"output_size must be two integers in [1, {MAXIMUM_OUTPUT_SIZE}] px, got {output_size}"
        )
    width, height = (int(size) for size in output_size)
    cells_x, cells_y = shape
    if visible_size is None:
        visible = (0.0, 0.0, float(cells_x), float(cells_y))
    else:
        visible_left = -origin[0] / cell_size  # [cells]
        visible_bottom = -origin[1] / cell_size  # [cells]
        visible = (
            visible_left,
            visible_bottom,
            visible_left + visible_size[0] / cell_size,
            visible_bottom + visible_size[1] / cell_size,
        )
    cells_per_pixel_x = (x_max - x_min) / cell_size / width  # [cells/px]
    cells_per_pixel_y = (y_max - y_min) / cell_size / height  # [cells/px]
    samples = math.ceil(max(cells_per_pixel_x, cells_per_pixel_y) - _CELLS_PER_PIXEL_TOLERANCE)
    return RenderGeometry(
        width=width,
        height=height,
        grid_left=(x_min - origin[0]) / cell_size,
        grid_bottom=(y_min - origin[1]) / cell_size,
        cells_per_pixel_x=cells_per_pixel_x,
        cells_per_pixel_y=cells_per_pixel_y,
        samples_per_pixel=min(max(samples, 1), MAXIMUM_SAMPLES_PER_PIXEL),
        visible_left=visible[0],
        visible_bottom=visible[1],
        visible_right=visible[2],
        visible_top=visible[3],
        cells_x=cells_x,
        cells_y=cells_y,
        visible_cells_x=_cells_between(visible[0], visible[2], cells_x),
        visible_cells_y=_cells_between(visible[1], visible[3], cells_y),
    )


def _cells_between(low: float, high: float, cell_count: int) -> tuple[int, int]:
    """The first and the last cell [-] of which more than a rounding error lies between two grid
    coordinates [cells]."""
    first = math.floor(low + _CELL_TOLERANCE)
    last = math.ceil(high - _CELL_TOLERANCE) - 1
    return max(first, 0), min(max(last, first), cell_count - 1)


def check_value_range(value_range: tuple[float, float]) -> tuple[float, float]:
    """(low, high) as floats, finite with low < high."""
    if len(value_range) != 2:
        raise ValueError(f"value_range must be (low, high), got {value_range!r}")
    low, high = (float(value) for value in value_range)
    if not (math.isfinite(low) and math.isfinite(high) and high > low):
        raise ValueError(f"value_range must be finite with high > low, got {value_range!r}")
    return low, high


@dataclass(frozen=True, kw_only=True)
class AutomaticRange:
    """A value range taken from the image itself, for the auto scale (SPEC §6).

    With m the largest |value| [u] or [u²] among the image's pixels, the range is
    (−m / divisor, m / divisor) or (0, m / divisor). It has the form of the ``fallback``, which
    is also the range used where the image is 0 everywhere, or so close to it that m / divisor
    is below the smallest normal float32 number.
    """

    fallback: tuple[float, float]  # [u] or [u²] (−high, high) or (0, high)
    divisor: float = 1.0  # [-]

    def __post_init__(self) -> None:
        low, high = check_value_range(self.fallback)
        if low not in (0.0, -high):
            raise ValueError(f"fallback must be (0, high) or (-high, high), got {self.fallback}")
        if not (math.isfinite(self.divisor) and self.divisor > 0):
            raise ValueError(f"divisor must be a positive number, got {self.divisor!r}")

    @property
    def symmetric(self) -> bool:
        """Whether the range spans both signs."""
        return self.fallback[0] < 0.0

    def range_up_to(self, high: float) -> tuple[float, float]:
        """The range whose high end is m / divisor. 0 stands for an image without any value."""
        if high == 0.0:
            return self.fallback
        return (-high if self.symmetric else 0.0, high)


type ValueRange = tuple[float, float] | AutomaticRange  # [u] or [u²]


@dataclass(frozen=True, eq=False)
class RenderedImage:
    """What ``Solver.render`` returns."""

    pixels: np.ndarray  # (height, width, 4) uint8 RGBA, row 0 at the bottom of the view
    value_range: tuple[float, float]  # [u] or [u²] the values at the two ends of the colormap


@dataclass(frozen=True)
class LightColours:
    """Colours for light of several wavelengths, in the place of a colormap (module docstring).

    Args:
        of_waves: for every wave its red, green and blue light [-], each from 0 to 1. First the
            solver's own, then those of the ``others``.
    """

    of_waves: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        if not self.of_waves or not all(
            len(light) == 3 and all(0.0 <= part <= 1.0 for part in light) for light in self.of_waves
        ):
            raise ValueError(
                f"each wave needs red, green and blue light from 0 to 1, got {self.of_waves}"
            )

    def shares(self, wave_count: int) -> np.ndarray:
        """What each of so many waves [-] adds to red, green and blue per value: a float32 array
        [wave, channel] [-]. If the colours add up to more than 1 in a channel, all are divided by
        the largest such sum. So waves that are all at the end of the range give no more than the
        screen can show, and keep their common colour."""
        if wave_count != len(self.of_waves):
            raise ValueError(f"{wave_count} waves, but colours for {len(self.of_waves)}")
        light = np.array(self.of_waves, dtype=np.float64)  # [-]
        return (light / max(1.0, light.sum(axis=0).max())).astype(np.float32)


type Colouring = np.ndarray | LightColours  # a colormap table, or a colour for every wave


def srgb_encoded(light: np.ndarray | float) -> np.ndarray:
    """Amounts of light [-], 0 to 1, as the numbers from 0 to 1 that make an sRGB screen emit them
    (IEC 61966-2-1). Keeps float32."""
    light = np.asarray(light)
    curved = 1.055 * np.maximum(light, _LARGEST_PROPORTIONAL_LIGHT) ** (1 / 2.4) - 0.055
    return np.where(light <= _LARGEST_PROPORTIONAL_LIGHT, 12.92 * light, curved)


def check_starts_at_zero(low: float) -> None:
    """Raise ValueError unless a range fits ``LightColours``: it begins at 0, which is black."""
    if low != 0.0:
        raise ValueError(f"with LightColours the range must begin at 0, got {low!r}")


def check_colormap(colormap: np.ndarray) -> np.ndarray:
    """The colormap as a (N, 4) uint8 RGBA table with N ≥ 2."""
    table = np.asarray(colormap)
    if table.dtype != np.uint8 or table.ndim != 2 or table.shape[1] != 4 or table.shape[0] < 2:
        raise ValueError(
            f"colormap must be a (N, 4) uint8 RGBA table with N ≥ 2, got {table.dtype} "
            f"{table.shape}"
        )
    return table


def pack_colormap(table: np.ndarray) -> np.ndarray:
    """RGBA uint8 rows packed into uint32, so that the packed values laid out in memory read
    R, G, B, A byte by byte (little-endian)."""
    return np.ascontiguousarray(check_colormap(table)).view("<u4").reshape(-1).astype(np.uint32)


def _interpolated_pixels(values: np.ndarray, geometry: RenderGeometry) -> np.ndarray:
    """The value of every pixel [height, width]: the mean of its interpolated samples (steps 2 and
    3 of the module docstring). The arguments are those of ``render_reference``."""
    g = geometry
    f32 = np.float32
    samples = g.samples_per_pixel
    columns = np.arange(g.width, dtype=f32)
    rows = np.arange(g.height, dtype=f32)
    offsets = (np.arange(samples, dtype=f32) + f32(0.5)) / f32(samples)  # [px] in the pixel
    sample_x = f32(g.grid_left) + (columns[:, None] + offsets[None, :]) * f32(g.cells_per_pixel_x)
    sample_y = f32(g.grid_bottom) + (rows[:, None] + offsets[None, :]) * f32(g.cells_per_pixel_y)
    sample_x = np.clip(sample_x, f32(g.visible_left), f32(g.visible_right))  # [width, s]
    sample_y = np.clip(sample_y, f32(g.visible_bottom), f32(g.visible_top))  # [height, s]
    # to cell-centre coordinates, the nearest centre beyond the outermost ones
    centre_index_x = np.clip(sample_x - f32(0.5), f32(0.0), f32(g.cells_x - 1))
    centre_index_y = np.clip(sample_y - f32(0.5), f32(0.0), f32(g.cells_y - 1))
    ix = np.minimum(np.floor(centre_index_x).astype(np.int64), g.cells_x - 1)  # [width, s]
    iy = np.minimum(np.floor(centre_index_y).astype(np.int64), g.cells_y - 1)  # [height, s]
    weight_x = centre_index_x - ix.astype(f32)
    weight_y = centre_index_y - iy.astype(f32)
    next_ix = np.minimum(ix + 1, g.cells_x - 1)
    next_iy = np.minimum(iy + 1, g.cells_y - 1)
    # [height, s_y, width, s_x]
    ix_, next_ix_ = ix[None, None, :, :], next_ix[None, None, :, :]
    iy_, next_iy_ = iy[:, :, None, None], next_iy[:, :, None, None]
    wx = weight_x[None, None, :, :]
    wy = weight_y[:, :, None, None]
    sampled = (f32(1.0) - wx) * (
        (f32(1.0) - wy) * values[ix_, iy_] + wy * values[ix_, next_iy_]
    ) + wx * ((f32(1.0) - wy) * values[next_ix_, iy_] + wy * values[next_ix_, next_iy_])
    return sampled.sum(axis=(1, 3), dtype=f32) / f32(samples * samples)  # [height, width]


def render_reference(
    values: np.ndarray,
    geometry: RenderGeometry,
    colormap: Colouring,
    value_range: ValueRange,
    interpolated: bool = True,
    others: Sequence[np.ndarray] = (),
) -> RenderedImage:
    """The NumPy reference of ``Solver.render``, in float32 like the GPU (see module docstring).

    Args:
        values: the grid field [u] or [u²], indexed [ix, iy].
        geometry: from ``render_geometry`` for this grid.
        colormap: (N, 4) uint8 RGBA table, or LightColours for the field and its ``others``.
        value_range: (low, high), mapped to the first and last table entry, or an
            AutomaticRange. With LightColours, low must be 0.
        interpolated: False: every pixel takes the value of the cell in which its centre lies.
        others: grid fields of the same shape and unit that are added to it.
    """
    g = geometry
    f32 = np.float32
    columns = np.arange(g.width, dtype=f32)
    rows = np.arange(g.height, dtype=f32)
    centre_x = f32(g.grid_left) + (columns + f32(0.5)) * f32(g.cells_per_pixel_x)  # [cells]
    centre_y = f32(g.grid_bottom) + (rows + f32(0.5)) * f32(g.cells_per_pixel_y)  # [cells]
    inside = (
        (centre_y[:, None] >= f32(g.visible_bottom))
        & (centre_y[:, None] <= f32(g.visible_top))
        & (centre_x[None, :] >= f32(g.visible_left))
        & (centre_x[None, :] <= f32(g.visible_right))
    )  # [height, width]
    ix = np.clip(np.floor(centre_x).astype(np.int64), *g.visible_cells_x)  # [width]
    iy = np.clip(np.floor(centre_y).astype(np.int64), *g.visible_cells_y)  # [height]

    def pixels_of(values: np.ndarray) -> np.ndarray:
        """One field's value in every pixel [height, width]."""
        values = np.asarray(values, dtype=np.float32)
        return _interpolated_pixels(values, g) if interpolated else values[ix[None, :], iy[:, None]]

    if isinstance(colormap, LightColours):
        shares = colormap.shares(1 + len(others))  # [wave, channel]
        pixels = np.zeros((g.height, g.width, 3), dtype=f32)  # [u] or [u²] red, green, blue
        for wave, share in zip((values, *others), shares, strict=True):
            pixels += np.maximum(pixels_of(wave), f32(0.0))[..., None] * share
        counts = inside[..., None]
    else:
        pixels = pixels_of(values)
        for other in others:
            pixels = pixels + pixels_of(other)
        counts = inside
    if isinstance(value_range, AutomaticRange):
        largest = np.max(np.abs(pixels), where=counts, initial=f32(0.0))
        automatic_high = largest / f32(value_range.divisor)
        if automatic_high < SMALLEST_AUTOMATIC_RANGE:
            automatic_high = f32(0.0)
        value_range = value_range.range_up_to(float(automatic_high))
    low, high = check_value_range(value_range)
    scaled = np.clip((pixels - f32(low)) * f32(1.0 / (high - low)), f32(0.0), f32(1.0))
    if isinstance(colormap, LightColours):
        check_starts_at_zero(low)
        image = np.full((g.height, g.width, 4), 255, dtype=np.uint8)
        image[..., :3] = (f32(255.0) * srgb_encoded(scaled) + f32(0.5)).astype(np.uint8)
        image[~inside] = 0
        return RenderedImage(image, (low, high))
    table = check_colormap(colormap)
    index = np.clip(
        (scaled * f32(table.shape[0] - 1) + f32(0.5)).astype(np.int64), 0, table.shape[0] - 1
    )
    image = table[index]
    image[~inside] = 0
    return RenderedImage(image, (low, high))
