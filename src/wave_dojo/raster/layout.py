"""The simulation grid: visible cells, Sponge Layer padding and their sizes (SPEC §2, §3.4).

The grid size is known from the Scene alone, without rasterizing anything, so memory estimates
(SPEC §4.2) and the rasterizer use the same numbers.

Arrays are indexed [ix, iy] with ix along x and iy along y, as Taichi fields are. Padded cell
(ix, iy) covers the Scene region
    x in [(ix − sponge_cells_left) dx, (ix − sponge_cells_left + 1) dx],
    y in [(iy − sponge_cells_bottom) dx, (iy − sponge_cells_bottom + 1) dx].
"""

import math
from dataclasses import dataclass

from wave_dojo.model import SPEED_OF_LIGHT, EdgeKind, Scene

SPONGE_WIDTH_IN_WAVELENGTHS = 4.0  # [-] Sponge Layer width W in vacuum Design Wavelengths
SPONGE_DAMPING_MAX_PER_ANGULAR_FREQUENCY = 1.0  # [-] σ_max / ω, tuned in WP1.7, WP1.15 (SPEC §3.4)
GPU_FIELDS_PER_CELL = 5  # u^n, u^(n−1), I, c², σ (SPEC §4.2)
BYTES_PER_FLOAT32 = 4  # [byte]

_ROUNDING_TOLERANCE = 1e-9  # [-] relative, so 2048.0000000001 cells count as 2048


def default_sponge_damping_max(design_wavelength: float) -> float:
    """Peak damping σ_max [1/s] of the Sponge Layer for a Design Wavelength [m].

    σ_max = ω, tuned in WP1.7 and confirmed for the fourth-order Laplacian in WP1.15
    (``studies/sponge_layer_reflection.py``). Two reflections compete:
    the wave that crosses the layer, hits its reflective outer row and comes back is damped by
    exp(−σ_max W / (3 c cos θ)), about 2e-4 at normal incidence for W = 4 λ, and falls as σ_max
    rises. The damping gradient itself reflects about (σ_max/ω) / (8 (kW)² cos⁴θ), which rises
    with σ_max. σ_max = ω lies at the minimum of the worst case over 0–45°: the reflected
    amplitude is 5.3e-4 at 0° and 8.2e-4 at 45° at 10 cells per wavelength (SPEC §7 V4 allows
    2% and 5%), and barely depends on the resolution. It grows steeply at grazing incidence:
    2.5e-3 at 60°, 5% at 70°, 33% at 80°.
    """
    angular_frequency = 2.0 * math.pi * SPEED_OF_LIGHT / design_wavelength  # [rad/s]
    return SPONGE_DAMPING_MAX_PER_ANGULAR_FREQUENCY * angular_frequency


def _cells_in(length: float, cell_size: float) -> int:
    """Number of cells [-] that fit a length [m], rounded to the nearest whole cell."""
    return max(1, round(length / cell_size))


@dataclass(frozen=True, kw_only=True)
class GridLayout:
    """Size of the visible grid and of the Sponge Layer padding at each Edge, in cells."""

    cell_size: float  # [m] dx
    visible_cells_x: int  # [-]
    visible_cells_y: int  # [-]
    sponge_cells_left: int  # [-] 0 unless the left Edge is absorbing
    sponge_cells_right: int  # [-]
    sponge_cells_bottom: int  # [-]
    sponge_cells_top: int  # [-]
    periodic_x: bool
    periodic_y: bool

    @property
    def padded_shape(self) -> tuple[int, int]:
        """Shape [-] of every grid array, Sponge Layer included, indexed [ix, iy]."""
        return (
            self.sponge_cells_left + self.visible_cells_x + self.sponge_cells_right,
            self.sponge_cells_bottom + self.visible_cells_y + self.sponge_cells_top,
        )

    @property
    def visible_slices(self) -> tuple[slice, slice]:
        """Index of the visible Scene within a padded array: ``array[layout.visible_slices]``."""
        return (
            slice(self.sponge_cells_left, self.sponge_cells_left + self.visible_cells_x),
            slice(self.sponge_cells_bottom, self.sponge_cells_bottom + self.visible_cells_y),
        )

    @property
    def cell_count(self) -> int:
        """Number of cells [-] in the padded grid."""
        cells_x, cells_y = self.padded_shape
        return cells_x * cells_y

    def gpu_memory_estimate(self) -> int:
        """Estimated GPU memory [byte] of the solver fields (SPEC §4.2): 5 float32 per cell."""
        return GPU_FIELDS_PER_CELL * BYTES_PER_FLOAT32 * self.cell_count


def grid_layout(scene: Scene) -> GridLayout:
    """The grid for a Scene.

    The visible Scene has round(width / dx) × round(height / dx) cells, at least one each way.
    Every absorbing Edge gets a Sponge Layer of ceil(4 λ / dx) cells, λ being the Design
    Wavelength. Reflective Edges and periodic axes get no padding.
    """
    cell_size = scene.cell_size  # [m]
    sponge_cells = math.ceil(
        SPONGE_WIDTH_IN_WAVELENGTHS * scene.design_wavelength / cell_size - _ROUNDING_TOLERANCE
    )  # [-]
    edges = scene.edges

    def padding(kind: EdgeKind | None) -> int:
        return sponge_cells if kind is EdgeKind.ABSORBING else 0

    return GridLayout(
        cell_size=cell_size,
        visible_cells_x=_cells_in(scene.width, cell_size),
        visible_cells_y=_cells_in(scene.height, cell_size),
        sponge_cells_left=padding(edges.left),
        sponge_cells_right=padding(edges.right),
        sponge_cells_bottom=padding(edges.bottom),
        sponge_cells_top=padding(edges.top),
        periodic_x=edges.periodic_x,
        periodic_y=edges.periodic_y,
    )
