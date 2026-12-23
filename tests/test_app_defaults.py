"""A new Project and the Builder's items (WP2.1, SPEC §5 and §6)."""

import math

import pytest

from wave_dojo.app import (
    BUILDER_GROUPS,
    BuilderItem,
    add_node,
    builder_node,
    default_glass,
    new_project,
    tidy_step,
)
from wave_dojo.app.defaults import CURVED_MIRRORS, LENS_PRESETS, SOURCES
from wave_dojo.model import (
    ContinuousWave,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    Lens,
    LibraryMaterial,
    Pose,
    Probe,
    ReflectiveMaterial,
    Scene,
    period,
)
from wave_dojo.model.project_json import project_from_json, project_to_json
from wave_dojo.raster import grid_layout

WAVELENGTH = 550e-9  # [m]
# inside N-BK7's range (0.3 to 2.5 µm), at both its ends, and outside on both sides
WAVELENGTHS = (550e-9, 0.3e-6, 2.5e-6, 0.2e-6, 4e-6)  # [m]


def scene_of_height(height_in_wavelengths: float, wavelength: float = WAVELENGTH) -> Scene:
    height = height_in_wavelengths * wavelength  # [m]
    return Scene(
        width=3 * height, height=height, cell_size=wavelength / 10, design_wavelength=wavelength
    )


# ============================================
# New Project
# ============================================


def test_new_project_for_a_plot_1800_pixels_wide():
    project = new_project(1800)
    scene = project.scene
    assert scene.width == pytest.approx(99e-6, rel=1e-14)
    assert scene.height == pytest.approx(33e-6, rel=1e-14)
    layout = grid_layout(scene)
    assert (layout.visible_cells_x, layout.visible_cells_y) == (1800, 600)
    assert scene.edges == Edges.uniform(EdgeKind.ABSORBING)
    assert scene.optical_elements == scene.sources == scene.probes == ()
    assert project.simulation.duration == pytest.approx(270 * period(WAVELENGTH), rel=1e-14, abs=0)
    assert project.display.playback_speed == 10.0


@pytest.mark.parametrize("plot_width", [0, 1, 600, 1019, 1020, 1337, 1800, 2560, 3990, 10**6])
def test_new_scene_stays_within_the_limits_and_exactly_three_to_one(plot_width):
    scene = new_project(plot_width).scene
    height_in_wavelengths = scene.height / WAVELENGTH  # [-]
    assert height_in_wavelengths == pytest.approx(round(height_in_wavelengths), rel=1e-12)
    assert 34 <= round(height_in_wavelengths) <= 133
    assert scene.width == 3 * scene.height
    layout = grid_layout(scene)
    assert layout.visible_cells_x == 3 * layout.visible_cells_y


# ============================================
# Builder items
# ============================================


def test_the_builder_groups_hold_every_item_once():
    grouped = [item for items in BUILDER_GROUPS.values() for item in items]
    assert sorted(grouped) == sorted(BuilderItem)


@pytest.mark.parametrize("wavelength", WAVELENGTHS)
@pytest.mark.parametrize("item", BuilderItem)
def test_every_item_is_valid_in_every_scene_height(item, wavelength):
    # the model checks itself on construction. 34 to 133 λ are the heights of new Scenes
    for height in (1, 2, 5, 10, *range(34, 134), 400):
        scene = scene_of_height(height, wavelength)
        node = builder_node(item, scene, scene.width / 2, scene.height / 2)
        x = 0.0 if item is BuilderItem.OPTICAL_AXIS else scene.width / 2  # it begins at the Edge
        assert node.pose == Pose(x, scene.height / 2)
        project = new_project(1800)
        project = type(project)(scene=scene, simulation=project.simulation)
        project = add_node(project, node).project
        assert project_from_json(project_to_json(project)) == project


@pytest.mark.parametrize("wavelength", WAVELENGTHS)
@pytest.mark.parametrize("item", LENS_PRESETS)
def test_lens_presets_have_the_scene_height_as_focal_length(item, wavelength):
    """Only the Aspheric Lens is stronger: 0.6 H."""
    strength = 0.6 if item is BuilderItem.ASPHERIC_LENS else 1.0  # [-]
    diverging = item in (BuilderItem.BICONCAVE_LENS, BuilderItem.PLANO_CONCAVE_LENS)
    for height in range(34, 134):
        scene = scene_of_height(height, wavelength)
        lens = builder_node(item, scene, 0.0, 0.0)
        assert isinstance(lens, Lens)
        index = lens.material.refractive_index_at(wavelength)  # [-]
        power = (index - 1) * (1 / lens.radius_1 - 1 / lens.radius_2)  # [1/m]
        expected = -scene.height if diverging else scene.height  # [m]
        assert 1 / power == pytest.approx(strength * expected, rel=0.05)
        thinnest = min(lens.centre_thickness, lens.edge_thickness)  # [m]
        assert thinnest == pytest.approx(2 * wavelength, abs=0.51 * tidy_step(wavelength))
        aperture = lens.clear_aperture / scene.height  # [-]
        assert aperture == pytest.approx(0.6, abs=0.005)


def test_a_new_grating_splits_green_and_blue_light_into_two_orders():
    for height in range(34, 134):
        scene = scene_of_height(height)
        shape = builder_node(BuilderItem.DIFFRACTION_GRATING, scene, 0.0, 0.0)
        grating = shape.geometry
        assert shape.material == ReflectiveMaterial()
        assert grating.spacing == 0.8e-6 and grating.slit_width == 0.4e-6
        assert grating.thickness == WAVELENGTH
        assert grating.height == pytest.approx(0.6 * scene.height, abs=0.4001e-6)  # half a slit
    for wavelength in WAVELENGTHS:
        scene = scene_of_height(60, wavelength)
        spacing = builder_node(BuilderItem.DIFFRACTION_GRATING, scene, 0.0, 0.0).geometry.spacing
        for color in (0.85 * wavelength, wavelength):  # [m]
            assert color < spacing < 2 * color


def test_lens_presets_have_their_shapes():
    scene = scene_of_height(60)
    signs = {
        item: tuple(
            0 if math.isinf(radius) else math.copysign(1, radius)
            for radius in (lens.radius_1, lens.radius_2)
        )
        for item in LENS_PRESETS
        for lens in [builder_node(item, scene, 0.0, 0.0)]
    }
    assert signs == {
        BuilderItem.BICONVEX_LENS: (1, -1),
        BuilderItem.PLANO_CONVEX_LENS: (1, 0),
        BuilderItem.BICONCAVE_LENS: (-1, 1),
        BuilderItem.PLANO_CONCAVE_LENS: (-1, 0),
        BuilderItem.MENISCUS_LENS: (1, 1),
        BuilderItem.ASPHERIC_LENS: (0, -1),
    }


def test_only_two_items_have_conic_surfaces():
    """A hyperbola with K = −n² at the Design Wavelength, and a parabola."""
    scene = scene_of_height(60)
    for item in LENS_PRESETS:
        lens = builder_node(item, scene, 0.0, 0.0)
        index = lens.material.refractive_index_at(WAVELENGTH)  # [-]
        rear = pytest.approx(-(index**2), abs=5.1e-5) if item is BuilderItem.ASPHERIC_LENS else 0
        assert (lens.conic_1, lens.conic_2) == (0, rear)
    conics = [builder_node(item, scene, 0.0, 0.0).conic for item in CURVED_MIRRORS]
    assert conics == [0.0, 0.0, -1.0]


def test_sizes_are_whole_tidy_steps():
    scene = scene_of_height(60)  # H = 33 µm, tidy step 0.1 µm
    lens = builder_node(BuilderItem.BICONVEX_LENS, scene, 0.0, 0.0)
    assert lens.clear_aperture == 19.8e-6
    assert lens.radius_1 == -lens.radius_2 == 34.2e-6  # 2 (n − 1) H, n = 1.5185
    rectangle = builder_node(BuilderItem.RECTANGLE, scene, 0.0, 0.0)
    assert (rectangle.geometry.width, rectangle.geometry.height) == (6.6e-6, 19.8e-6)
    beam = builder_node(BuilderItem.GAUSSIAN_BEAM, scene, 0.0, 0.0)
    assert (beam.shape.waist, beam.shape.focus_distance) == (3.3e-6, math.inf)


def test_curved_mirrors_are_reflective_and_concave_toward_the_light():
    scene = scene_of_height(60)
    concave, convex, parabolic = (builder_node(item, scene, 0.0, 0.0) for item in CURVED_MIRRORS)
    assert concave.radius == -66e-6
    assert convex.radius == 66e-6
    assert concave.thickness == parabolic.thickness == 1.1e-6
    assert (parabolic.radius, parabolic.clear_aperture) == (-23.1e-6, 26.4e-6)  # 0.7 H, 0.8 H


def test_the_polygon_is_an_equilateral_prism_around_its_centroid():
    scene = scene_of_height(60)
    vertices = builder_node(BuilderItem.POLYGON, scene, 0.0, 0.0).geometry.vertices
    step = tidy_step(WAVELENGTH)  # [m]
    for start, end in zip(vertices, vertices[1:] + vertices[:1], strict=True):
        assert math.dist(start, end) == pytest.approx(0.5 * scene.height, abs=1.5 * step)
    assert sum(y for _, y in vertices) == pytest.approx(0.0, abs=1.5 * step)
    assert vertices[2][1] > 0  # apex up


@pytest.mark.parametrize("item", SOURCES)
def test_sources_start_as_a_continuous_wave_toward_plus_x(item):
    source = builder_node(item, scene_of_height(60), 1e-6, 2e-6)
    assert source.pose == Pose(1e-6, 2e-6, 0.0)
    assert source.amplitude == 1.0
    assert source.start_time == 0.0
    assert source.time_signal == ContinuousWave.with_default_ramp(WAVELENGTH)
    if item is not BuilderItem.POINT_SOURCE:
        assert source.shape.one_sided  # unlike the default of the model and of a file (SPEC §5)


def test_glass_falls_back_to_a_custom_index_outside_its_range():
    assert default_glass(WAVELENGTH) == LibraryMaterial(name="N-BK7")
    assert default_glass(4e-6) == CustomIndexMaterial(refractive_index=1.5)
    assert default_glass(0.2e-6) == CustomIndexMaterial(refractive_index=1.5)


def test_new_items_get_the_lowest_free_number():
    project = new_project(1800)

    def add(item):
        nonlocal project
        node = builder_node(item, project.scene, 1e-5, 1e-5)
        project = add_node(project, node).project
        return node.name

    assert add(BuilderItem.BICONVEX_LENS) == "Lens 1"
    assert add(BuilderItem.MENISCUS_LENS) == "Lens 2"  # Presets are all Lenses
    assert add(BuilderItem.ASPHERIC_LENS) == "Lens 3"
    assert add(BuilderItem.CONCAVE_MIRROR) == "Curved Mirror 1"
    assert add(BuilderItem.PARABOLIC_MIRROR) == "Curved Mirror 2"
    assert add(BuilderItem.CIRCLE) == "Circle 1"
    assert add(BuilderItem.GAUSSIAN_BEAM) == "Gaussian Beam 1"


def test_a_new_probe_is_upright_and_0_6_of_the_scene_long():
    for height in (34, 60, 133):
        scene = scene_of_height(height)
        probe = builder_node(BuilderItem.PROBE, scene, 1e-6, 2e-6)
        assert isinstance(probe, Probe) and probe.enabled
        assert probe.pose == Pose(1e-6, 2e-6, 0.0)
        assert probe.length / scene.height == pytest.approx(0.6, abs=0.005)
