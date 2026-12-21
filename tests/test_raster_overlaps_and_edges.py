"""Overlap order and warnings, Edges, Sponge Layer padding and the grid size (WP1.4, SPEC §3.4)."""

import math

import numpy as np
import pytest
from raster_checks import rasterize_checked as rasterize

from wave_dojo.model import (
    AxisEntry,
    BasicShape,
    Circle,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    Lens,
    OpticalAxis,
    Pose,
    Rectangle,
    ReflectiveMaterial,
    Scene,
)
from wave_dojo.raster import grid_layout

CELL_SIZE = 100e-9  # [m]
DESIGN_WAVELENGTH = 1e-6  # [m] 10 cells: a Sponge Layer is 40 cells wide
SPONGE_CELLS = 40  # [-]
GLASS = CustomIndexMaterial(refractive_index=1.5)
DENSE_GLASS = CustomIndexMaterial(refractive_index=2.0)
PERIODIC = Edges(periodic_x=True, periodic_y=True)


def make_scene(cells_x=200, cells_y=120, edges=PERIODIC, elements=()) -> Scene:
    return Scene(
        width=cells_x * CELL_SIZE,
        height=cells_y * CELL_SIZE,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=edges,
        optical_elements=list(elements),
    )


def circle(x_cells: float, y_cells: float, radius_cells: float, material) -> BasicShape:
    return BasicShape(
        pose=Pose(x=x_cells * CELL_SIZE, y=y_cells * CELL_SIZE),
        geometry=Circle(radius=radius_cells * CELL_SIZE),
        material=material,
    )


# ============================================
# Overlaps (acceptance)
# ============================================


def circle_intersection_area(radius: float, distance: float) -> float:
    """Area [m²] shared by two circles of the same radius whose centres are a distance apart."""
    return 2 * radius**2 * math.acos(distance / (2 * radius)) - distance / 2 * math.sqrt(
        4 * radius**2 - distance**2
    )


@pytest.mark.parametrize(
    ("first", "second", "expected_index"),
    [(GLASS, DENSE_GLASS, 2.0), (DENSE_GLASS, GLASS, 1.5)],
    ids=["dense-last", "dense-first"],
)
def test_later_element_wins_where_two_overlap(first, second, expected_index):
    scene = make_scene(elements=[circle(80, 60, 30, first), circle(120, 60, 30, second)])
    fields = rasterize(scene)
    assert fields.coefficient[100, 60] == pytest.approx(1 / expected_index**2)
    assert fields.coefficient[60, 60] == pytest.approx(1 / first.refractive_index**2)
    assert fields.coefficient[140, 60] == pytest.approx(1 / second.refractive_index**2)


def test_overlap_is_reported_with_its_area():
    scene = make_scene(elements=[circle(80, 60, 30, GLASS), circle(120, 60, 30, DENSE_GLASS)])
    (overlap,) = rasterize(scene).overlaps
    assert (overlap.lower_index, overlap.upper_index) == (0, 1)
    expected_area = circle_intersection_area(30 * CELL_SIZE, 40 * CELL_SIZE)  # [m²]
    assert overlap.area == pytest.approx(expected_area, rel=0.01)


def test_reflective_element_wins_over_earlier_glass_and_loses_to_later_glass():
    glass_first = make_scene(
        elements=[circle(80, 60, 30, GLASS), circle(120, 60, 30, ReflectiveMaterial())]
    )
    assert rasterize(glass_first).reflective_mask[100, 60]
    mirror_first = make_scene(
        elements=[circle(80, 60, 30, ReflectiveMaterial()), circle(120, 60, 30, GLASS)]
    )
    fields = rasterize(mirror_first)
    assert not fields.reflective_mask[100, 60]
    assert fields.coefficient[100, 60] == pytest.approx(1 / 1.5**2)


def test_separate_elements_report_no_overlap():
    scene = make_scene(elements=[circle(50, 60, 20, GLASS), circle(150, 60, 20, GLASS)])
    assert rasterize(scene).overlaps == ()


def test_every_overlapping_pair_is_reported_even_when_hidden():
    """The middle circle is completely covered by the last one where it meets the first, but
    the first and second still overlap geometrically and are reported."""
    scene = make_scene(
        elements=[
            circle(90, 60, 20, GLASS),
            circle(110, 60, 20, GLASS),
            circle(100, 60, 40, DENSE_GLASS),
        ]
    )
    pairs = [(overlap.lower_index, overlap.upper_index) for overlap in rasterize(scene).overlaps]
    assert pairs == [(0, 1), (0, 2), (1, 2)]


def test_overlap_indices_follow_placed_optical_elements_order():
    """Elements on an Optical Axis are numbered in tree order after expansion."""
    lens = Lens(
        radius_1=3e-6,
        radius_2=-3e-6,
        centre_thickness=2e-6,
        clear_aperture=4e-6,
        material=GLASS,
    )
    axis = OpticalAxis(
        pose=Pose(x=20 * CELL_SIZE, y=60 * CELL_SIZE),
        entries=[AxisEntry(gap=0.0, element=lens), AxisEntry(gap=4e-6, element=lens)],
    )
    # the Lenses span x from 2 to 4 µm and from 8 to 10 µm: the blocker covers the second only
    blocker = circle(90, 60, 5, ReflectiveMaterial())
    scene = make_scene(elements=[circle(150, 60, 10, GLASS), axis, blocker])
    (overlap,) = rasterize(scene).overlaps
    assert (overlap.lower_index, overlap.upper_index) == (2, 3)


# ============================================
# Edges and the Sponge Layer
# ============================================


MIXED_EDGES = Edges(
    left=EdgeKind.REFLECTIVE,
    right=EdgeKind.ABSORBING,
    bottom=EdgeKind.ABSORBING,
    top=EdgeKind.ABSORBING,
)


def test_padding_only_at_absorbing_edges():
    layout = grid_layout(make_scene(edges=MIXED_EDGES))
    assert layout.sponge_cells_left == 0
    assert layout.sponge_cells_right == SPONGE_CELLS
    assert layout.sponge_cells_bottom == SPONGE_CELLS
    assert layout.sponge_cells_top == SPONGE_CELLS
    assert layout.padded_shape == (200 + SPONGE_CELLS, 120 + 2 * SPONGE_CELLS)


def test_periodic_axis_gets_no_padding_and_no_edge_rows():
    edges = Edges(periodic_x=True, bottom=EdgeKind.ABSORBING, top=EdgeKind.REFLECTIVE)
    fields = rasterize(make_scene(edges=edges))
    assert fields.coefficient.shape == (200, 120 + SPONGE_CELLS)
    mask = fields.reflective_mask
    assert mask[:, 0].all()  # outer end of the bottom Sponge Layer
    assert mask[:, -1].all()  # the reflective top Edge
    assert not mask[:, 1:-1].any()  # nothing along x: it wraps


def test_edge_rows_are_reflective():
    fields = rasterize(make_scene(edges=MIXED_EDGES))
    mask = fields.reflective_mask
    for row in (mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]):
        assert row.all()
    inner = mask[1:-1, 1:-1]
    assert not inner.any()
    assert ((fields.coefficient == 0.0) == mask).all()
    assert not fields.damping[mask].any()


def test_sponge_damping_profile():
    """σ = σ_max (d/W)², d measured from the visible Scene to the cell centre."""
    fields = rasterize(make_scene(edges=MIXED_EDGES), sponge_damping_max=1e15)
    layout = fields.layout
    total_damping = fields.total_damping()
    first_visible_x = layout.visible_slices[0].start
    first_visible_y = layout.visible_slices[1].start
    middle_y = first_visible_y + 60
    right_sponge = total_damping[first_visible_x + 200 :, middle_y].astype(np.float64)
    depth = np.arange(SPONGE_CELLS) + 0.5  # [cells]
    expected = 1e15 * (depth / SPONGE_CELLS) ** 2
    expected[-1] = 0.0  # the outermost row is reflective
    np.testing.assert_allclose(right_sponge, expected, rtol=1e-6)
    assert not total_damping[layout.visible_slices].any()
    corner = total_damping[first_visible_x + 200 + 9, first_visible_y - 1 - 19]
    assert corner == pytest.approx(1e15 * (9.5**2 + 19.5**2) / SPONGE_CELLS**2, rel=1e-6)


def test_sponge_damping_is_one_profile_per_axis_and_not_in_the_damping_array():
    """WP1.13: the solver adds σ_x[ix] + σ_y[iy] itself, so the 2D array holds Materials only."""
    fields = rasterize(make_scene(edges=MIXED_EDGES), sponge_damping_max=1e15)
    layout = fields.layout
    sponge_x, sponge_y = fields.sponge_damping
    assert sponge_x.dtype == sponge_y.dtype == np.float32
    assert (sponge_x.size, sponge_y.size) == layout.padded_shape
    assert not fields.damping.any()  # no absorbing Material in this Scene
    visible_x, visible_y = layout.visible_slices
    assert not sponge_x[visible_x].any() and not sponge_y[visible_y].any()
    assert not sponge_x[: visible_x.start].any()  # the left Edge is reflective (MIXED_EDGES)
    assert sponge_x[visible_x.stop :].min() > 0
    depth = np.arange(SPONGE_CELLS) + 0.5  # [cells]
    np.testing.assert_allclose(
        sponge_y[: visible_y.start], 1e15 * (depth[::-1] / SPONGE_CELLS) ** 2, rtol=1e-6
    )


def test_material_values_are_copied_into_the_sponge_layer():
    """A glass slab touching the right Edge continues into the Sponge Layer, and the left
    reflective Edge row continues down into the bottom Sponge Layer."""
    slab = BasicShape(
        pose=Pose(x=180 * CELL_SIZE, y=60 * CELL_SIZE),
        geometry=Rectangle(width=40 * CELL_SIZE, height=20 * CELL_SIZE),
        material=GLASS,
    )
    fields = rasterize(make_scene(edges=MIXED_EDGES, elements=[slab]))
    first_visible_y = fields.layout.visible_slices[1].start
    row = fields.coefficient[:, first_visible_y + 60]
    assert row[200 + SPONGE_CELLS - 2] == pytest.approx(1 / 1.5**2)
    assert row[150] == 1.0
    assert fields.reflective_mask[0, :].all()


def test_gpu_memory_estimate_matches_the_rasterized_size():
    """The layout, computed without rasterizing, predicts the arrays' size (acceptance)."""
    scene = make_scene(cells_x=512, cells_y=300, edges=MIXED_EDGES)
    layout = grid_layout(scene)
    fields = rasterize(scene)
    assert fields.coefficient.shape == layout.padded_shape
    assert fields.reflective_mask.shape == layout.padded_shape
    assert fields.damping.shape == layout.padded_shape
    assert layout.padded_shape == (512 + SPONGE_CELLS, 300 + 2 * SPONGE_CELLS)
    assert layout.gpu_memory_estimate() == 5 * 4 * fields.coefficient.size


def test_scene_size_is_rounded_to_whole_cells():
    scene = Scene(
        width=2048.4 * CELL_SIZE,
        height=1023.6 * CELL_SIZE,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=PERIODIC,
    )
    layout = grid_layout(scene)
    assert (layout.visible_cells_x, layout.visible_cells_y) == (2048, 1024)


def test_sponge_width_rounds_up_to_whole_cells():
    scene = Scene(
        width=100 * CELL_SIZE,
        height=100 * CELL_SIZE,
        cell_size=CELL_SIZE,
        design_wavelength=1.01e-6,
    )
    assert grid_layout(scene).sponge_cells_left == math.ceil(4 * 10.1)
