"""The grid cells under a view, as the solver holds them (SPEC §6, *Grid cells*). No Qt.

**The solver's own numbers.** ``cells_in_view`` cuts the part a view shows out of the ``Medium``
that the solver has loaded, on the worker's thread, while it draws a Frame
(``playback.draw_frame``). Nothing is rasterized a second time. So the cells belong to the waves in
the same Frame, also when the Scene has changed since.

**What it costs.** The Medium's arrays are in host memory anyway, so no GPU memory is needed and the
GPU isn't asked. The part is copied, so that a Frame doesn't keep the arrays of a whole grid alive.
It is small, because a view only asks for cells of at least ``MINIMUM_CELL_WIDTH``: at most 60,000
cells on a screen of 2560 × 1440 pixels. A view that doesn't ask costs nothing.

**Where a cell is.** Cell (ix, iy) covers [ix, ix + 1] × [iy, iy + 1] in units of dx from the grid's
lower-left corner. The solver's u and I belong to its centre, half a cell further. The arrays are
indexed [ix, iy]. The image has the rows and columns exchanged, and its row 0 is the lowest one, as
in the images of the waves.

**The shading** (``shaded_image``) lies over the waves:

- glass is a grey whose opacity grows with 1 − 1/n², which is 0 for vacuum. The solver holds the
  area-weighted mean of 1/n², so the opacity of a cell at the rim is proportional to how much of it
  is glass. With several wavelengths it is always the n of the longest one
  (``SolverGroup.medium``): the others differ too little to see.
- a reflective cell is opaque, because u = 0 there, and chequered: a plain grey could be glass over
  a white that means u = 0.
- an absorbing cell is violet, however strong it is, over the grey of the glass it may also have.
"""

import math
from dataclasses import dataclass

import numpy as np

from wave_dojo.solver import Medium
from wave_dojo.solver.rendering import ViewRectangle

MINIMUM_CELL_WIDTH = 8.0  # [px] logical. Smaller cells aren't shown
GLASS_COLOUR = (150, 150, 150)  # seen on black and on white, which are u = 0 in the colormaps
GLASS_OPACITY = 0.7  # [-] where 1/n² = 0. For n = 1.5 it is 0.39
REFLECTIVE_COLOURS = ((215, 215, 215), (150, 150, 150))  # the two of its chequers
PIXELS_PER_CELL = 2  # [px] of the shaded image, along x and y: one chequer each
ABSORBING_COLOUR = (160, 90, 235)  # near the violet of the outlines, but darker
ABSORBING_OPACITY = 0.5  # [-]


def cell_width_on_screen(cell_size: float, pixel_size: float) -> float:
    """How wide a cell is on the screen [px], from dx [m] and the zoom [m per logical pixel]."""
    return cell_size / pixel_size


def cells_are_large_enough(cell_size: float, pixel_size: float) -> bool:
    """Whether the cells are shown at a zoom. The arguments are those of
    ``cell_width_on_screen``."""
    return cell_width_on_screen(cell_size, pixel_size) >= MINIMUM_CELL_WIDTH


@dataclass(frozen=True, kw_only=True, eq=False)
class GridCells:
    """A rectangular part of the grid that a solver has loaded, indexed [ix, iy]."""

    left: float  # [m] Scene coordinates of the lower-left corner of its first cell
    bottom: float  # [m]
    cell_size: float  # [m] dx
    coefficient: np.ndarray  # [-] float32, 1/n². 0 in a reflective cell (``Medium.coefficient``)
    damping: np.ndarray  # [1/s] float32, σ of the absorbing Materials (``Medium.damping``)

    @property
    def shape(self) -> tuple[int, int]:
        """Cells [-] along x and y."""
        return self.coefficient.shape

    def is_same_as(self, other: "GridCells | None") -> bool:
        """Whether both look the same, so that nothing has to be drawn again."""
        return (
            other is not None
            and (self.left, self.bottom, self.cell_size)
            == (other.left, other.bottom, other.cell_size)
            and np.array_equal(self.coefficient, other.coefficient)
            and np.array_equal(self.damping, other.damping)
        )


def cells_in_view(medium: Medium, view: ViewRectangle) -> GridCells | None:
    """The cells of the visible Scene that a view shows at least a part of. None if there are none.
    The Sponge Layer is left out, as in the images of the waves.

    Args:
        medium: what the solver has loaded.
        view: (x_min, y_min, x_max, y_max) [m] in Scene coordinates.
    """
    cell_size = medium.cell_size  # [m]
    slices = []
    for axis in (0, 1):
        # the visible Scene is a whole number of cells, up to rounding errors
        visible_first, visible_end = 0, medium.shape[axis]  # [-]
        if medium.visible_size is not None:
            visible_first = round(-medium.origin[axis] / cell_size)
            visible_end = visible_first + round(medium.visible_size[axis] / cell_size)
        low, high = (  # [cells] from the grid's lower-left corner
            (edge - medium.origin[axis]) / cell_size for edge in (view[axis], view[axis + 2])
        )
        first = max(math.floor(low), visible_first)
        end = min(math.ceil(high), visible_end)
        if first >= end:
            return None
        slices.append(slice(first, end))
    part = tuple(slices)
    return GridCells(
        left=medium.origin[0] + part[0].start * cell_size,
        bottom=medium.origin[1] + part[1].start * cell_size,
        cell_size=cell_size,
        coefficient=medium.coefficient[part].copy(),
        damping=medium.damping[part].copy(),
    )


def shaded_image(cells: GridCells) -> np.ndarray:
    """The shading with 2 × 2 pixels per cell: (2 · cells along y, 2 · cells along x, 4) uint8,
    premultiplied RGBA, row 0 at the bottom. Vacuum is transparent. The module docstring says what
    the colours mean."""
    coefficient, damping = cells.coefficient.T, cells.damping.T  # [iy, ix]

    def tint(colour: tuple[int, int, int], opacity: float) -> np.ndarray:
        """Premultiplied RGBA, 0 to 1."""
        return np.array([*(part / 255 for part in colour), 1.0], dtype=np.float32) * opacity

    glass = GLASS_OPACITY * (1.0 - coefficient)  # [-] opacity
    image = tint(GLASS_COLOUR, 1.0) * glass[..., np.newaxis]
    absorbing = damping > 0.0
    image[absorbing] *= 1.0 - ABSORBING_OPACITY
    image[absorbing] += tint(ABSORBING_COLOUR, ABSORBING_OPACITY)
    image = image.repeat(PIXELS_PER_CELL, axis=0).repeat(PIXELS_PER_CELL, axis=1)
    for part_x, part_y in np.ndindex(PIXELS_PER_CELL, PIXELS_PER_CELL):
        chequer = image[part_y::PIXELS_PER_CELL, part_x::PIXELS_PER_CELL]  # one pixel of each cell
        colour = REFLECTIVE_COLOURS[(part_x + part_y) % 2]
        chequer[coefficient == 0.0] = tint(colour, 1.0)
    return np.rint(255.0 * image).astype(np.uint8)
