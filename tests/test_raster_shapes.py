"""Rasterized shapes cover the right area, at any sub-cell offset (WP1.4, SPEC §3.2).

Scenes here are periodic on both axes, so there are no Sponge Layers or Edge rows and the arrays
are exactly the visible Scene. Shapes are kept well inside the Scene.
"""

import math

import numpy as np
import pytest
from raster_checks import rasterize_checked as rasterize

from wave_dojo.model import (
    AbsorbingMaterial,
    BasicShape,
    Circle,
    CurvedMirror,
    CustomIndexMaterial,
    Edges,
    Ellipse,
    Lens,
    LibraryMaterial,
    Polygon,
    Pose,
    Rectangle,
    ReflectiveMaterial,
    Scene,
)

CELL_SIZE = 100e-9  # [m]
CELLS = 256  # [-] per axis
SCENE_SIZE = CELLS * CELL_SIZE  # [m]
DESIGN_WAVELENGTH = 1e-6  # [m]
GLASS_INDEX = 1.5  # [-]
GLASS = CustomIndexMaterial(refractive_index=GLASS_INDEX)
AREA_TOLERANCE = 0.005  # [-] relative, WP1.4 acceptance
CENTRE = Pose(x=SCENE_SIZE / 2 + 0.31 * CELL_SIZE, y=SCENE_SIZE / 2 - 0.17 * CELL_SIZE, angle=0.4)


def periodic_scene(*elements) -> Scene:
    return Scene(
        width=SCENE_SIZE,
        height=SCENE_SIZE,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=Edges(periodic_x=True, periodic_y=True),
        optical_elements=list(elements),
    )


def transparent_area(scene: Scene, refractive_index: float) -> float:
    """Covered area [m²] recovered from the smoothed 1/n²: coverage = (1 − c²) / (1 − 1/n²)."""
    coefficient = rasterize(scene).coefficient.astype(np.float64)
    coverage = (1.0 - coefficient) / (1.0 - 1.0 / refractive_index**2)  # [-] per cell
    return coverage.sum() * CELL_SIZE**2


def lens_area(radius_1: float, radius_2: float, thickness: float, aperture: float) -> float:
    """Analytic area [m²] of a Lens: ∫ (t + sag₂(y) − sag₁(y)) dy over the aperture."""

    def sag_integral(radius: float) -> float:
        # ∫_{−h}^{h} (R − sign(R) √(R² − y²)) dy
        if math.isinf(radius):
            return 0.0
        half = aperture / 2
        chord_integral = half * math.sqrt(radius**2 - half**2) + radius**2 * math.asin(
            half / abs(radius)
        )
        return 2 * half * radius - math.copysign(chord_integral, radius)

    return thickness * aperture + sag_integral(radius_2) - sag_integral(radius_1)


LENSES = {
    "biconvex": dict(radius_1=8e-6, radius_2=-6e-6, centre_thickness=4e-6, clear_aperture=9e-6),
    "plano-convex": dict(
        radius_1=10e-6, radius_2=math.inf, centre_thickness=3e-6, clear_aperture=12e-6
    ),
    "biconcave": dict(radius_1=-9e-6, radius_2=9e-6, centre_thickness=1e-6, clear_aperture=10e-6),
    "meniscus": dict(radius_1=6e-6, radius_2=12e-6, centre_thickness=2e-6, clear_aperture=8e-6),
}


# ============================================
# Covered area (acceptance)
# ============================================


@pytest.mark.parametrize(
    ("geometry", "expected_area"),
    [
        (Circle(radius=4e-6), math.pi * 4e-6**2),
        (Ellipse(semi_axis_x=6e-6, semi_axis_y=2.5e-6), math.pi * 6e-6 * 2.5e-6),
        (
            Polygon(vertices=[(-4e-6, -3e-6), (5e-6, -3e-6), (0.0, 5e-6)]),
            0.5 * 9e-6 * 8e-6,
        ),
    ],
    ids=["circle", "ellipse", "triangle"],
)
def test_transparent_basic_shape_area(geometry, expected_area):
    scene = periodic_scene(BasicShape(pose=CENTRE, geometry=geometry, material=GLASS))
    area = transparent_area(scene, GLASS_INDEX)
    assert area == pytest.approx(expected_area, rel=AREA_TOLERANCE)


@pytest.mark.parametrize("name", LENSES)
def test_lens_area(name):
    shape = LENSES[name]
    scene = periodic_scene(Lens(pose=CENTRE, material=GLASS, **shape))
    area = transparent_area(scene, GLASS_INDEX)
    expected = lens_area(
        shape["radius_1"], shape["radius_2"], shape["centre_thickness"], shape["clear_aperture"]
    )
    assert area == pytest.approx(expected, rel=AREA_TOLERANCE)


@pytest.mark.parametrize(
    ("material", "field"),
    [(ReflectiveMaterial(), "reflective_mask"), (AbsorbingMaterial(damping=1e14), "damping")],
    ids=["reflective", "absorbing"],
)
@pytest.mark.parametrize(
    ("geometry", "expected_area"),
    [
        (Circle(radius=5e-6), math.pi * 5e-6**2),
        (Ellipse(semi_axis_x=7e-6, semi_axis_y=3e-6), math.pi * 7e-6 * 3e-6),
    ],
    ids=["circle", "ellipse"],
)
def test_staircase_area(geometry, expected_area, material, field):
    scene = periodic_scene(BasicShape(pose=CENTRE, geometry=geometry, material=material))
    inside_cells = np.count_nonzero(getattr(rasterize(scene), field))
    assert inside_cells * CELL_SIZE**2 == pytest.approx(expected_area, rel=AREA_TOLERANCE)


def test_curved_mirror_area():
    """The rear surface is the front shifted by t, so the area is t × aperture exactly."""
    mirror = CurvedMirror(pose=CENTRE, radius=-9e-6, clear_aperture=12e-6, thickness=2e-6)
    inside_cells = np.count_nonzero(rasterize(periodic_scene(mirror)).reflective_mask)
    assert inside_cells * CELL_SIZE**2 == pytest.approx(2e-6 * 12e-6, rel=AREA_TOLERANCE)


# ============================================
# Sub-cell offsets (acceptance)
# ============================================


@pytest.mark.parametrize("name", LENSES)
def test_lens_total_inverse_index_squared_does_not_depend_on_sub_cell_offset(name):
    """Σ (1 − 1/n²) over all cells, the Lens's total contribution, is the same at two offsets.

    "The same" within the area tolerance: 4 × 4 sampling is unbiased but noisy. Over 30 random
    offsets and angles these Lenses spread by at most 0.18 % (WP1.4 notes)."""
    totals = []
    for offset_x, offset_y in [(0.0, 0.0), (0.37, 0.61)]:
        pose = Pose(
            x=SCENE_SIZE / 2 + offset_x * CELL_SIZE,
            y=SCENE_SIZE / 2 + offset_y * CELL_SIZE,
            angle=0.2,
        )
        fields = rasterize(periodic_scene(Lens(pose=pose, material=GLASS, **LENSES[name])))
        totals.append((1.0 - fields.coefficient.astype(np.float64)).sum())
    assert totals[1] == pytest.approx(totals[0], rel=AREA_TOLERANCE)


# ============================================
# Cell values
# ============================================


def test_cell_values_inside_and_outside():
    """Inside: 1/n², outside: vacuum, in float32."""
    shape = BasicShape(pose=CENTRE, geometry=Circle(radius=4e-6), material=GLASS)
    fields = rasterize(periodic_scene(shape))
    assert fields.coefficient.dtype == np.float32
    assert fields.damping.dtype == np.float32
    assert fields.reflective_mask.dtype == np.bool_
    centre_cell = (int(CENTRE.x / CELL_SIZE), int(CENTRE.y / CELL_SIZE))
    assert fields.coefficient[centre_cell] == pytest.approx(1 / GLASS_INDEX**2)
    assert fields.coefficient[0, 0] == 1.0
    assert set(np.unique(fields.coefficient)) >= {np.float32(1.0)}
    assert fields.coefficient.min() == pytest.approx(1 / GLASS_INDEX**2)
    assert not fields.reflective_mask.any()
    assert not fields.damping.any()


def test_library_material_uses_index_at_design_wavelength():
    material = LibraryMaterial(name="N-BK7")
    shape = BasicShape(pose=CENTRE, geometry=Circle(radius=4e-6), material=material)
    fields = rasterize(periodic_scene(shape))
    expected = 1 / material.refractive_index_at(DESIGN_WAVELENGTH) ** 2
    assert fields.coefficient.min() == pytest.approx(expected, rel=1e-6)


def test_absorbing_cells_get_the_material_damping_and_vacuum_speed():
    damping = 3e14  # [1/s]
    shape = BasicShape(
        pose=CENTRE, geometry=Circle(radius=4e-6), material=AbsorbingMaterial(damping=damping)
    )
    fields = rasterize(periodic_scene(shape))
    assert set(np.unique(fields.damping)) == {np.float32(0.0), np.float32(damping)}
    assert (fields.coefficient == 1.0).all()


def rectangle_cells(first_cell: float, last_edge: float, material) -> BasicShape:
    """A rectangle spanning x from first_cell to last_edge [cells] and y over 20 cells."""
    width = (last_edge - first_cell) * CELL_SIZE  # [m]
    return BasicShape(
        pose=Pose(x=(first_cell * CELL_SIZE + width / 2), y=60.0 * CELL_SIZE),
        geometry=Rectangle(width=width, height=20 * CELL_SIZE),
        material=material,
    )


@pytest.mark.parametrize(
    ("last_edge", "cell_20_inside"), [(20.5, True), (20.4, True), (20.3, False), (20.1, False)]
)
def test_staircase_counts_a_cell_when_at_least_half_is_covered(last_edge, cell_20_inside):
    """Cell 20 spans x in [20, 21] cells. Its 4 sample columns sit at 20.125, 20.375, 20.625
    and 20.875, so an edge at 20.4 or 20.5 covers 8 of 16 samples (half), one at 20.3 covers 4."""
    fields = rasterize(periodic_scene(rectangle_cells(10.0, last_edge, ReflectiveMaterial())))
    assert fields.reflective_mask[19, 60]
    assert fields.reflective_mask[20, 60] == cell_20_inside
    assert not fields.reflective_mask[21, 60]


def test_open_part_of_a_partly_reflective_cell_keeps_the_medium_beneath():
    """A mirror covering a quarter of a cell leaves it open, and its 1/n² is the glass's, not
    a mix with vacuum: the mean is taken over the open samples only."""
    glass = rectangle_cells(0.0, 100.0, GLASS)
    mirror = rectangle_cells(30.0, 50.5 - 0.25, ReflectiveMaterial())  # cell 50: 4/16 covered
    fields = rasterize(periodic_scene(glass, mirror))
    assert fields.reflective_mask[49, 60]
    assert not fields.reflective_mask[50, 60]
    assert fields.coefficient[50, 60] == pytest.approx(1 / GLASS_INDEX**2)


def test_reflective_cells_have_zero_coefficient_and_damping():
    mirror = CurvedMirror(pose=CENTRE, radius=-9e-6, clear_aperture=12e-6, thickness=2e-6)
    fields = rasterize(periodic_scene(mirror))
    assert ((fields.coefficient == 0.0) == fields.reflective_mask).all()
    assert not fields.damping[fields.reflective_mask].any()


def test_element_partly_outside_the_scene_is_clipped():
    shape = BasicShape(pose=Pose(x=0.0, y=0.0), geometry=Circle(radius=4e-6), material=GLASS)
    far_away = BasicShape(pose=Pose(x=-1e-3, y=5e-3), geometry=Circle(radius=4e-6), material=GLASS)
    area = transparent_area(periodic_scene(shape, far_away), GLASS_INDEX)
    assert area == pytest.approx(math.pi * 4e-6**2 / 4, rel=AREA_TOLERANCE)
