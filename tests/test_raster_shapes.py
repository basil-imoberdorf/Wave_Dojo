"""Rasterized shapes cover the right area, at any sub-cell offset (WP1.4, SPEC §3.2).

Scenes here are periodic on both axes, so there are no Sponge Layers or Edge rows and the arrays
are exactly the visible Scene. Shapes are kept well inside the Scene.
"""

import math

import numpy as np
import pytest
from raster_checks import assert_identical
from raster_checks import rasterize_checked as rasterize

from wave_dojo.model import (
    AbsorbingMaterial,
    BasicShape,
    Circle,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    Edges,
    Ellipse,
    Lens,
    LibraryMaterial,
    Polygon,
    Pose,
    Rectangle,
    ReflectiveMaterial,
    Scene,
    surface_sag,
)
from wave_dojo.raster.geometry import boundary_points, contains, outlines, surface_sag_array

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
        (
            DiffractionGrating(spacing=1.6e-6, slit_width=0.9e-6, slit_count=5, thickness=4e-6),
            6 * 0.7e-6 * 4e-6,  # the bars alone
        ),
    ],
    ids=["circle", "ellipse", "triangle", "grating"],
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


CONIC_LENSES = {  # two conic constants [-], for the radii 6 µm and −8 µm and an aperture of 9 µm
    "circles": (0.0, 0.0),
    "parabolas": (-1.0, -1.0),
    "hyperbolas": (-2.25, -5.0),
    "ellipses along the axis": (-0.5, -0.2),
    "ellipses across the axis": (0.7, 2.0),
}


@pytest.mark.parametrize("name", CONIC_LENSES)
def test_the_area_of_a_lens_with_conic_surfaces(name):
    """Against the area up to the curve, whose points follow from h² = 2 R s − (1 + K) s² alone."""
    conics = CONIC_LENSES[name]
    half, thickness = 4.5e-6, 5e-6  # [m]
    expected = 2 * half * thickness  # [m²]
    for radius, conic in zip((6e-6, 8e-6), conics, strict=True):
        depths = np.linspace(0.0, 6e-6, 200001)  # [m] s, further than to the rim
        squares = 2 * radius * depths - (1 + conic) * depths**2  # [m²] h²
        top = np.argmax(squares) if conic > -1 else len(depths)
        heights = np.sqrt(squares[:top])
        # the glass that the bend takes away, on both sides of the axis: ∫ s dh
        fine = np.linspace(0.0, half, 20001)  # [m]
        expected -= 2 * np.trapezoid(np.interp(fine, heights, depths[:top]), fine)
    lens = Lens(
        pose=CENTRE,
        radius_1=6e-6,
        radius_2=-8e-6,
        conic_1=conics[0],
        conic_2=conics[1],
        centre_thickness=thickness,
        clear_aperture=2 * half,
        material=GLASS,
    )
    area = transparent_area(periodic_scene(lens), GLASS_INDEX)
    assert area == pytest.approx(expected, rel=AREA_TOLERANCE)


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


# ============================================
# Conic surfaces (WP3.9)
# ============================================


SURFACES = [  # radius [µm], conic constant [-], half the aperture [µm]
    (10.0, 0.0, 10.0),
    (-10.0, 0.0, 6.0),
    (10.0, -1.0, 25.0),
    (-3.0, -2.25, 25.0),
    (0.02, -1.5, 25.0),  # nearly a wedge
    (5.0, -0.75, 10.0),  # half an ellipse, twice as deep as wide
    (-20.0, 3.0, 10.0),  # half an ellipse, half as deep as wide
    (1e6, -40.0, 25.0),  # nearly flat
]


@pytest.mark.parametrize(("radius", "conic", "half"), SURFACES)
def test_a_surface_follows_the_equation_of_its_conic(radius, conic, half):
    """h² = 2 R s − (1 + K) s², solved for nothing. The scalar function and the one for arrays agree
    to rounding, and the surface always bends toward the side of its radius."""
    heights = np.linspace(-half, half, 401) * 1e-6  # [m]
    radius *= 1e-6  # [m]
    sags = surface_sag_array(radius, heights, conic)  # [m]
    right = 2 * radius * sags - (1 + conic) * sags**2  # [m²]
    assert np.allclose(right, heights**2, rtol=1e-12, atol=1e-13 * (half * 1e-6) ** 2)
    assert np.all(sags * math.copysign(1, radius) >= 0) and sags[200] == 0
    assert np.all(np.diff(np.abs(sags[200:])) > 0)
    single = [surface_sag(radius, height, conic) for height in heights]
    assert np.allclose(single, sags, rtol=1e-9 if conic else 1e-3, atol=1e-21)


def test_a_circle_has_the_sag_it_had_before_there_were_conic_constants():
    """Bit for bit, so that no grid of an older Project changes."""
    generator = np.random.default_rng(3)
    for _ in range(200):
        radius = float(generator.uniform(-50e-6, 50e-6))  # [m]
        heights = generator.uniform(-1, 1, 50) * abs(radius)  # [m]
        old = heights * heights / (radius * (1 + np.sqrt(1 - heights * heights / radius**2)))
        assert np.allclose(surface_sag_array(radius, heights, 0.0), old, rtol=1e-12, atol=0)
        height = float(heights[0])
        circle = radius - math.copysign(math.sqrt(radius**2 - height**2), radius)  # [m]
        assert surface_sag(radius, height) == surface_sag(radius, height, 0.0) == circle


@pytest.mark.parametrize(("radius", "conic", "half"), SURFACES)
@pytest.mark.parametrize("tolerance", [20e-9, 1e-9])  # [m]
def test_the_outline_stays_close_to_the_surface(radius, conic, half, tolerance):
    """The middle of every chord, on the front of a mirror, is within the tolerance: its distance
    from the curve F = 0 is |F| / |∇F|, with F = h² − 2 R s + (1 + K) s²."""
    radius, half, thickness = radius * 1e-6, half * 1e-6, 1e-6  # [m]
    mirror = CurvedMirror(
        pose=CENTRE, radius=radius, conic=conic, clear_aperture=2 * half, thickness=thickness
    )
    ((x, y),) = outlines(mirror, tolerance)  # [m]
    sag = x + thickness / 2  # [m] on the front
    on_front = np.abs(sag - surface_sag_array(radius, y, conic)) < 1e-9 * thickness
    assert np.ptp(y[on_front]) == pytest.approx(2 * half)
    chords = on_front[:-1] & on_front[1:]
    middle, height = (((each[:-1] + each[1:]) / 2)[chords] for each in (sag, y))  # [m]
    value = height**2 - 2 * radius * middle + (1 + conic) * middle**2  # [m²]
    gradient = 2 * np.hypot(radius - (1 + conic) * middle, height)  # [m]
    assert (np.abs(value) / gradient).max() < 1.1 * tolerance


@pytest.mark.parametrize(("radius", "conic", "half"), SURFACES)
def test_the_points_on_a_boundary_separate_inside_from_outside(radius, conic, half):
    radius, half = radius * 1e-6, half * 1e-6  # [m]
    mirror = CurvedMirror(
        pose=CENTRE, radius=radius, conic=conic, clear_aperture=2 * half, thickness=2e-6
    )
    x, y = boundary_points(mirror, 50e-9)  # [m]
    inner = np.abs(y) < half * (1 - 1e-9)
    x, y = x[inner], y[inner]
    front = np.abs(x - surface_sag_array(radius, y, conic) + 1e-6) < 1e-6  # and not the rear
    step = np.where(front, 1e-9, -1e-9)  # [m]
    assert contains(mirror, x + step, y).all() and not contains(mirror, x - step, y).any()


# ============================================
# The refractive indices are the caller's (WP4.3)
# ============================================


def test_the_rasterizer_uses_the_indices_that_it_is_given():
    """One per element in tree order, also of those that aren't transparent, whose number doesn't
    count. The scene is the same as with Materials of these indices."""

    def scene(first: float, second: float) -> Scene:
        discs = [
            BasicShape(
                pose=Pose(x=x * SCENE_SIZE, y=0.41 * SCENE_SIZE),
                geometry=Circle(radius=20.3 * CELL_SIZE),
                material=material,
            )
            for x, material in (
                (0.2, CustomIndexMaterial(refractive_index=first)),
                (0.4, ReflectiveMaterial()),
                (0.6, AbsorbingMaterial(damping=1e14)),
                (0.7, CustomIndexMaterial(refractive_index=second)),
            )
        ]
        return periodic_scene(*discs)

    given = rasterize(scene(1.5, 1.8), refractive_indices=(1.49, 7.0, 7.0, 1.77))
    assert_identical(given, rasterize(scene(1.49, 1.77)))
    assert given.coefficient.min() == 0.0 and np.float32(1 / 1.77**2) in given.coefficient
    true = rasterize(scene(1.5, 1.8), refractive_indices=(1.5, 1.0, 1.0, 1.8))
    assert_identical(true, rasterize(scene(1.5, 1.8)))
    with pytest.raises(ValueError, match="3 refractive indices for 4 Optical Elements"):
        rasterize(scene(1.5, 1.8), refractive_indices=(1.5, 1.0, 1.8))
