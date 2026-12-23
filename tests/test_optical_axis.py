"""Poses of elements on an Optical Axis are derived correctly from the Gaps (WP1.2, SPEC §5)."""

import math
from dataclasses import replace

import pytest

from wave_dojo.model import (
    AxisEntry,
    BasicShape,
    Circle,
    CurvedMirror,
    CustomIndexMaterial,
    Lens,
    OpticalAxis,
    Polygon,
    Pose,
    ReflectiveMaterial,
    Scene,
)

GLASS = CustomIndexMaterial(refractive_index=1.5)

LENS_THICKNESS = 2e-6  # [m]
CIRCLE_RADIUS = 1.5e-6  # [m]
GAP_1 = 3e-6  # [m] axis origin -> front vertex of the Lens
GAP_2 = 4e-6  # [m] rear vertex of the Lens -> front of the circle
GAP_3 = 0.5e-6  # [m] rear of the circle -> front of the polygon
GAP_4 = 0.0  # [m] polygon -> mirror, touching


def build_axis(pose: Pose) -> OpticalAxis:
    lens = Lens(
        radius_1=10e-6,
        radius_2=-10e-6,
        centre_thickness=LENS_THICKNESS,
        clear_aperture=6e-6,
        material=GLASS,
    )
    circle = BasicShape(geometry=Circle(radius=CIRCLE_RADIUS), material=GLASS)
    # local x-extent from -1 µm to +3 µm: the origin is not in the middle
    polygon = BasicShape(
        geometry=Polygon(vertices=[(-1e-6, -1e-6), (3e-6, -1e-6), (3e-6, 1e-6), (-1e-6, 1e-6)]),
        material=GLASS,
    )
    mirror = CurvedMirror(radius=-20e-6, clear_aperture=5e-6, thickness=1e-6)
    return OpticalAxis(
        pose=pose,
        entries=[
            AxisEntry(gap=GAP_1, element=lens),
            AxisEntry(gap=GAP_2, element=circle),
            AxisEntry(gap=GAP_3, element=polygon),
            AxisEntry(gap=GAP_4, element=mirror),
        ],
    )


# Distance along the axis from its origin to each element's local origin [m], worked out by hand.
EXPECTED_DISTANCES = [
    GAP_1 + LENS_THICKNESS / 2,
    GAP_1 + LENS_THICKNESS + GAP_2 + CIRCLE_RADIUS,
    GAP_1 + LENS_THICKNESS + GAP_2 + 2 * CIRCLE_RADIUS + GAP_3 + 1e-6,
    GAP_1 + LENS_THICKNESS + GAP_2 + 2 * CIRCLE_RADIUS + GAP_3 + 4e-6 + GAP_4 + 0.5e-6,
]


@pytest.mark.parametrize("angle", [0.0, math.pi / 2, math.radians(30.0), math.radians(-135.0)])
def test_positions_follow_from_gaps_and_thicknesses(angle):
    axis_x = 2e-6  # [m]
    axis_y = 7e-6  # [m]
    axis = build_axis(Pose(axis_x, axis_y, angle))
    placed = axis.placed_elements()
    assert len(placed) == 4
    for element, distance in zip(placed, EXPECTED_DISTANCES, strict=True):
        assert element.pose.x == pytest.approx(axis_x + distance * math.cos(angle), abs=1e-15)
        assert element.pose.y == pytest.approx(axis_y + distance * math.sin(angle), abs=1e-15)
        assert element.pose.angle == angle


def test_placed_elements_keep_everything_but_the_pose():
    axis = build_axis(Pose(0.0, 0.0, 0.3))
    for entry, element in zip(axis.entries, axis.placed_elements(), strict=True):
        assert entry.element.pose is None
        assert type(element) is type(entry.element)
        assert element.material == entry.element.material


def test_an_element_that_is_off_keeps_its_place_and_those_behind_it_theirs():
    axis = build_axis(Pose(2e-6, 1e-6, 0.3))
    lens_off = replace(axis.entries[0], element=replace(axis.entries[0].element, enabled=False))
    changed = replace(axis, entries=(lens_off, *axis.entries[1:]))
    placed = changed.placed_elements()
    assert [element.enabled for element in placed] == [False, True, True, True]
    assert [element.pose for element in placed] == [
        element.pose for element in axis.placed_elements()
    ]


def test_scene_flattens_elements_in_tree_order():
    blocker = BasicShape(
        pose=Pose(1e-6, 1e-6), geometry=Circle(radius=1e-6), material=ReflectiveMaterial()
    )
    stop = BasicShape(
        pose=Pose(18e-6, 1e-6), geometry=Circle(radius=1e-6), material=ReflectiveMaterial()
    )
    axis = build_axis(Pose(0.0, 5e-6, 0.0))
    scene = Scene(
        width=20e-6,
        height=10e-6,
        cell_size=25e-9,
        design_wavelength=500e-9,
        optical_elements=[blocker, axis, stop],
    )
    placed = scene.placed_optical_elements()
    assert placed[0] == blocker
    assert placed[1:5] == axis.placed_elements()
    assert placed[5] == stop
    assert all(element.pose is not None for element in placed)
