"""Cemented surfaces, and where elements overlap (WP3.12, SPEC §3.2).

Two Lenses on an Optical Axis with a common surface share no sample, and leave none between them to
the vacuum, wherever the surface is on the grid. ``overlap_places`` finds the same overlaps as both
rasterizers.
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from raster_checks import rasterize_checked
from test_raster_kernel import random_scene

from wave_dojo.model import (
    AxisEntry,
    BasicShape,
    CurvedMirror,
    CustomIndexMaterial,
    Lens,
    OpticalAxis,
    Pose,
    Rectangle,
    ReflectiveMaterial,
    Scene,
)
from wave_dojo.raster import SAMPLES_PER_CELL_AXIS, overlap_places, rasterize
from wave_dojo.raster.geometry import contains

sys.path.insert(0, str(Path(__file__).parents[1] / "studies"))
import showcases  # noqa: E402

WAVELENGTH = 0.55e-6  # [m]
CELL_SIZE = WAVELENGTH / 10  # [m]
SAMPLE_SPACING = CELL_SIZE / SAMPLES_PER_CELL_AXIS  # [m]
FRONT_THICKNESS = 3e-6  # [m]
GLASS = CustomIndexMaterial(refractive_index=1.5)


def lens(radius_1, radius_2, conic_1=0.0, conic_2=0.0, thickness=2.5e-6, aperture=8e-6) -> Lens:
    """Lengths in m."""
    return Lens(
        radius_1=radius_1,
        radius_2=radius_2,
        conic_1=conic_1,
        conic_2=conic_2,
        centre_thickness=thickness,
        clear_aperture=aperture,
        material=GLASS,
    )


def pair(front, rear, gap, vertex=(8e-6, 6e-6), angle=0.0) -> Scene:
    """Two elements on an axis, the rear vertex of the first one at a point [m] of the Scene."""
    first_gap = 1e-6  # [m]
    front_vertex, rear_vertex = front.axial_extent()  # [m]
    distance = first_gap + rear_vertex - front_vertex  # [m] from the origin of the axis
    pose = Pose(
        vertex[0] - distance * math.cos(angle), vertex[1] - distance * math.sin(angle), angle
    )
    entries = (AxisEntry(gap=first_gap, element=front), AxisEntry(gap=gap, element=rear))
    return Scene(
        width=20e-6,
        height=12e-6,
        cell_size=CELL_SIZE,
        design_wavelength=WAVELENGTH,
        optical_elements=(OpticalAxis(pose=pose, entries=entries),),
    )


def film_cells(scene: Scene) -> int:
    """How many cells around the common surface hold some vacuum. Both elements are of the same
    glass, so there should be none."""
    fields = rasterize(scene)
    coefficient = fields.coefficient[fields.layout.visible_slices]  # [-] 1/n²
    x, y = ((index + 0.5) * scene.cell_size for index in np.indices(coefficient.shape))  # [m]
    front, _ = scene.placed_optical_elements()
    along, across = front.pose.to_local(x, y)  # [m]
    middle = front.axial_extent()[1]  # [m] of the common surface
    near = (np.abs(across) < 3e-6) & (np.abs(along - middle) < 1e-6)
    return int(np.count_nonzero(coefficient[near] > 1 / 1.5**2 + 1e-6))


@pytest.mark.parametrize("angle", [0.0, 0.35, math.pi / 4, math.pi / 2, 3.0])  # [rad]
@pytest.mark.parametrize("gap", [0.0, 1e-21, 1e-13, 0.5e-9])  # [m]
@pytest.mark.parametrize(
    ("radius", "conic"), [(math.inf, 0.0), (20e-6, 0.0), (-20e-6, -2.0)]
)  # [m], [-]
def test_cemented_lenses_have_neither_an_overlap_nor_a_film(radius, conic, gap, angle):
    """The vertex lies on a sample, where rounding decides on which side whole columns are."""
    rng = np.random.default_rng(3)
    front = lens(math.inf, radius, 0.0, conic, FRONT_THICKNESS)
    rear = lens(radius, math.inf, conic, 0.0)
    for _ in range(12):
        column, row = rng.integers(500, 800), rng.integers(400, 460)
        vertex = ((column + 0.5) * SAMPLE_SPACING, (row + 0.5) * SAMPLE_SPACING)  # [m]
        scene = pair(front, rear, gap, vertex, angle)
        assert scene.cemented_pairs() == ((0, 1),)
        assert rasterize(scene).overlaps == ()
        assert overlap_places(scene) == ()
        assert film_cells(scene) == 0
    rasterize_checked(scene)


def test_both_rasterizers_agree_on_cemented_elements_of_every_kind():
    """Also where one reaches further from the axis than the other."""
    mirror = CurvedMirror(radius=30e-6, clear_aperture=6e-6, thickness=1e-6)
    plate = BasicShape(geometry=Rectangle(width=2e-6, height=9e-6), material=GLASS)
    for front, rear in (
        (lens(math.inf, 30e-6, thickness=3e-6), mirror),
        (mirror, lens(30e-6, math.inf)),
        (plate, lens(math.inf, -20e-6)),
        (lens(20e-6, math.inf, aperture=5e-6), plate),
        (plate, replace(plate, material=ReflectiveMaterial())),
        (lens(math.inf, 12e-6, aperture=4e-6), lens(12e-6, 30e-6, aperture=9e-6)),
    ):
        for angle in (0.0, 0.7):
            scene = pair(front, rear, 0.0, angle=angle)
            assert scene.cemented_pairs() == ((0, 1),)
            assert rasterize_checked(scene).overlaps == ()


def test_beyond_the_smaller_one_each_keeps_its_own_surface():
    """The rear Lens is larger. What sticks out isn't cut off."""
    front, rear = lens(math.inf, 12e-6, aperture=4e-6), lens(12e-6, 30e-6, aperture=9e-6)
    scene = pair(front, rear, 0.0)
    _, placed = scene.placed_optical_elements()
    fields = rasterize(scene)
    coefficient = fields.coefficient[fields.layout.visible_slices]
    x, y = ((index + 0.5) * CELL_SIZE for index in np.indices(coefficient.shape))  # [m]
    along, across = placed.pose.to_local(x, y)  # [m]
    outside = (np.abs(across) > 2.2e-6) & (np.abs(across) < 4.2e-6)
    deep_inside = contains(placed, along - 2 * CELL_SIZE, across) & contains(
        placed, along + 2 * CELL_SIZE, across
    )
    assert np.allclose(coefficient[outside & deep_inside], 1 / 1.5**2)


@pytest.mark.parametrize(
    "scene",
    [
        pair(lens(math.inf, 20e-6), lens(15e-6, math.inf), 0.0),  # the rims overlap
        pair(lens(math.inf, 20e-6), lens(20e-6, math.inf, conic_1=4.0), 0.0),
        pair(lens(math.inf, 20e-6), lens(25e-6, math.inf), 0.0),  # vacuum between the rims
        pair(lens(math.inf, math.inf), lens(math.inf, math.inf), 20e-9),
    ],
    ids=["steeper", "another conic", "flatter", "a real Gap"],
)
def test_surfaces_that_only_touch_are_not_cemented(scene):
    assert scene.cemented_pairs() == ()


def test_the_rims_of_lenses_that_touch_at_their_vertices_overlap():
    scene = pair(lens(math.inf, 20e-6), lens(15e-6, math.inf), 0.0)
    turned = pair(lens(math.inf, 15e-6), lens(20e-6, math.inf), 0.0)
    found = [len(rasterize_checked(each).overlaps) for each in (scene, turned)]
    assert sorted(found) == [0, 1]
    assert [len(overlap_places(each)) for each in (scene, turned)] == found


def test_only_neighbours_that_are_on_are_cemented():
    front, rear = lens(math.inf, 20e-6), lens(20e-6, math.inf)
    scene = pair(front, rear, 0.0)
    (axis,) = scene.optical_elements
    for changed in (
        replace(axis, enabled=False),
        replace(axis, entries=(axis.entries[0], replace(axis.entries[1], element=off(rear)))),
    ):
        assert replace(scene, optical_elements=(changed,)).cemented_pairs() == ()


def off(element):
    return replace(element, enabled=False)


def test_the_showcases_have_no_warning():
    for project in (
        showcases.triplet_project("triplet", (), 10),
        showcases.telescope_project("gaussian", (), 10),
    ):
        assert rasterize(project.scene).overlaps == ()
        assert overlap_places(project.scene) == ()
    pairs = project.scene.cemented_pairs()
    assert pairs == ((0, 1), (1, 2), (3, 4), (5, 6))  # not across the Gap of 1 µm


# ============================================
# Where elements overlap
# ============================================


def test_the_places_are_those_of_the_rasterizer():
    """300 random Scenes: the same pairs in the same order, and each place lies inside both."""
    count = 0
    for seed in range(300):
        scene = random_scene(seed)
        placed = scene.placed_optical_elements()
        places = overlap_places(scene)
        pairs = [(place.lower_index, place.upper_index) for place in places]
        expected = [(each.lower_index, each.upper_index) for each in rasterize(scene).overlaps]
        assert pairs == expected, seed
        for place in places:
            for index in (place.lower_index, place.upper_index):
                local = placed[index].pose.to_local(np.array([place.x]), np.array([place.y]))
                assert contains(placed[index], *local).all()
        count += len(places)
    assert count > 100


def test_a_thin_overlap_is_found():
    """Two plates that share one column of samples, much narrower than the first look."""
    width = 4e-6  # [m]
    plates = [
        BasicShape(
            pose=Pose(x, 6e-6),
            geometry=Rectangle(width=width, height=9e-6),
            material=GLASS,
        )
        for x in (5e-6, 5e-6 + width - 1.2 * SAMPLE_SPACING)
    ]
    empty = pair(lens(math.inf, 20e-6), lens(15e-6, math.inf), 0.0)
    scene = replace(empty, optical_elements=tuple(plates))
    (overlap,) = rasterize_checked(scene).overlaps
    assert overlap.area < 2 * SAMPLE_SPACING * 9.1e-6  # [m²]
    (place,) = overlap_places(scene)
    assert place.x == pytest.approx(7e-6, abs=2 * SAMPLE_SPACING)
    assert place.y == pytest.approx(6e-6, abs=0.3e-6)  # near the middle


def test_a_grid_too_large_to_exist_has_no_places():
    scene = pair(lens(math.inf, 20e-6), lens(15e-6, math.inf), 0.0)
    assert overlap_places(replace(scene, cell_size=1e-300)) == ()
