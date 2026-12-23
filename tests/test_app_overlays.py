"""The Scene overlays without Qt (SPEC §6, WP2.6): outlines against the rasterizer, their smoothness
at the deepest zoom, what is drawn for Sources and Optical Axes, clipping, and hit testing.

No GPU: the rasterizer runs on the CPU.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from wave_dojo.app import (
    Line,
    NodeGroup,
    NodePath,
    OverlayStyle,
    edge_outlines,
    node_at_point,
    node_outlines,
    pieces_within,
    scene_outlines,
)
from wave_dojo.app.overlays import ARROW_LENGTH, CURVE_TOLERANCE, HIT_DISTANCE
from wave_dojo.model import (
    AbsorbingMaterial,
    AxisEntry,
    BasicShape,
    Circle,
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    EdgeKind,
    Edges,
    Ellipse,
    GaussianBeam,
    Lens,
    LineSource,
    OpticalAxis,
    PointSource,
    Polygon,
    Pose,
    Probe,
    Project,
    Rectangle,
    ReflectiveMaterial,
    Scene,
    SimulationSettings,
    Source,
)
from wave_dojo.raster import rasterize
from wave_dojo.raster.geometry import boundary_points, contains

WAVELENGTH = 0.5e-6  # [m]
CELL = 50e-9  # [m]
SIZE = 12e-6  # [m] of the square Scene
PIXEL = 20e-9  # [m per px] a usual zoom
GLASS = CustomIndexMaterial(refractive_index=1.5)
MIRROR = ReflectiveMaterial()
OFF_CENTRE = Pose(x=5.63e-6, y=6.71e-6, angle=0.5)
L_SHAPE = (
    (-2e-6, -2e-6),
    (2e-6, -2e-6),
    (2e-6, -0.5e-6),
    (0.0, -0.5e-6),
    (0.0, 2e-6),
    (-2e-6, 2e-6),
)

ELEMENTS = {
    "biconvex": Lens(
        radius_1=4e-6, radius_2=-5e-6, centre_thickness=2.5e-6, clear_aperture=5e-6, material=GLASS
    ),
    "meniscus": Lens(
        radius_1=3e-6, radius_2=6e-6, centre_thickness=2e-6, clear_aperture=5e-6, material=GLASS
    ),
    "plano-concave": Lens(
        radius_1=math.inf,
        radius_2=4e-6,
        centre_thickness=1e-6,
        clear_aperture=5e-6,
        material=GLASS,
    ),
    "half circles": Lens(
        radius_1=2e-6, radius_2=-2e-6, centre_thickness=4e-6, clear_aperture=4e-6, material=GLASS
    ),
    "concave mirror": CurvedMirror(radius=-5e-6, clear_aperture=6e-6, thickness=0.8e-6),
    "convex mirror": CurvedMirror(radius=4e-6, clear_aperture=6e-6, thickness=0.8e-6),
    "rectangle": BasicShape(geometry=Rectangle(width=2e-6, height=5e-6), material=MIRROR),
    "circle": BasicShape(geometry=Circle(radius=2.2e-6), material=GLASS),
    "ellipse": BasicShape(geometry=Ellipse(semi_axis_x=1e-6, semi_axis_y=3e-6), material=MIRROR),
    "polygon": BasicShape(geometry=Polygon(vertices=L_SHAPE), material=MIRROR),
}


def scene_of(*elements, sources=(), probes=(), edges=None) -> Scene:
    return Scene(
        width=SIZE,
        height=SIZE,
        cell_size=CELL,
        design_wavelength=WAVELENGTH,
        optical_elements=elements,
        sources=sources,
        probes=probes,
        edges=edges or Edges(periodic_x=True, periodic_y=True),  # adds no cells to the grid
    )


def project_of(scene: Scene) -> Project:
    return Project(scene=scene, simulation=SimulationSettings(duration=1e-13))


def source_of(shape, pose) -> Source:
    time_signal = ContinuousWave.with_default_ramp(WAVELENGTH)
    return Source(pose=pose, amplitude=1.0, shape=shape, time_signal=time_signal)


def drawn_line(element, pixel_size=PIXEL) -> Line:
    """The outline of an element as the views draw it."""
    path = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
    (outline,) = node_outlines(element, path, pixel_size, scene_of())
    (line,) = outline.lines
    assert line.closed
    return line


def signed_distance(line: Line, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance [m] from points to a closed line, positive inside. Independent of the geometry
    module: from the drawn corners alone."""
    nearest = np.full(x.shape, np.inf)
    inside = np.zeros(x.shape, dtype=bool)
    ends = np.roll(line.points, -1, axis=0)
    for (x_1, y_1), (x_2, y_2) in zip(line.points, ends, strict=True):
        along_x, along_y = x_2 - x_1, y_2 - y_1
        length_squared = max(along_x**2 + along_y**2, 1e-60)
        t = np.clip(((x - x_1) * along_x + (y - y_1) * along_y) / length_squared, 0, 1)
        nearest = np.minimum(nearest, np.hypot(x - x_1 - t * along_x, y - y_1 - t * along_y))
        if y_1 != y_2:
            crosses = (y_1 > y) != (y_2 > y)
            inside ^= crosses & (x < x_1 + (y - y_1) * along_x / (y_2 - y_1))
    return np.where(inside, nearest, -nearest)


# ============================================
# THE SAME SHAPE AS THE GRID HOLDS
# ============================================


@pytest.mark.parametrize("name", ELEMENTS)
def test_the_outline_separates_the_cells_that_the_rasterizer_fills_from_the_others(name):
    """Every cell whose centre is half a cell or more inside the drawn outline is the element's,
    and none that is half a cell or more outside."""
    element = replace(ELEMENTS[name], pose=OFF_CENTRE)
    rasterized = rasterize(scene_of(element))
    coefficient = rasterized.coefficient  # [-] 1/n², 0 where reflective
    of_the_element = 0.0 if element.material is MIRROR or "mirror" in name else 1 / 1.5**2
    filled = coefficient < (1 + of_the_element) / 2  # by more than half
    centres = (np.arange(coefficient.shape[0]) + 0.5) * CELL  # [m]
    x, y = np.meshgrid(centres, centres, indexing="ij")
    distance = signed_distance(drawn_line(element), x, y) / CELL  # [cells]
    assert np.count_nonzero(distance >= 0.5) > 500
    assert np.all(filled[distance >= 0.5])
    assert not np.any(filled[distance <= -0.5])


@pytest.mark.parametrize("name", ELEMENTS)
def test_points_half_a_cell_beside_the_outline_are_inside_and_outside(name):
    element = replace(ELEMENTS[name], pose=OFF_CENTRE)
    line = drawn_line(element)
    ends = np.roll(line.points, -1, axis=0)
    along = ends - line.points
    length = np.hypot(*along.T)
    # the middle of every piece; next to a corner the other piece could be nearer
    long_enough = length > 1e-12
    middle = ((line.points + ends) / 2)[long_enough]
    normal = np.column_stack([-along[:, 1], along[:, 0]])[long_enough] / length[long_enough, None]
    for side in (1, -1):
        points = middle + side * CELL / 2 * normal
        distance = signed_distance(line, *points.T)
        clear = np.abs(distance) > 0.49 * CELL
        assert np.count_nonzero(clear) >= len(clear) / 2
        inside = contains(element, *element.pose.to_local(*points[clear].T))
        assert np.array_equal(inside, distance[clear] > 0)


GRATING = DiffractionGrating(spacing=1.1e-6, slit_width=0.4e-6, slit_count=6, thickness=1.3e-6)


def test_a_grating_has_an_outline_for_every_bar():
    """Of the same cells as the rasterizer fills."""
    element = BasicShape(pose=OFF_CENTRE, geometry=GRATING, material=MIRROR)
    (outline,) = node_outlines(element, NodePath(NodeGroup.OPTICAL_ELEMENTS, 0), PIXEL, scene_of())
    assert len(outline.lines) == 7 and all(line.closed for line in outline.lines)
    filled = rasterize(scene_of(element)).reflective_mask
    centres = (np.arange(filled.shape[0]) + 0.5) * CELL  # [m]
    x, y = np.meshgrid(centres, centres, indexing="ij")
    distances = [signed_distance(line, x, y) for line in outline.lines]
    distance = np.max(distances, axis=0) / CELL  # [cells]
    assert np.count_nonzero(distance >= 0.5) > 500
    assert np.all(filled[distance >= 0.5])
    assert not np.any(filled[distance <= -0.5])


def test_the_bars_of_a_grating_become_one_rectangle_when_they_are_too_small_to_see():
    element = BasicShape(pose=OFF_CENTRE, geometry=GRATING, material=MIRROR)
    path = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
    for pixels, line_count in ((8.1, 7), (7.9, 1)):  # [px] a spacing on the screen
        (outline,) = node_outlines(element, path, GRATING.spacing / pixels, scene_of())
        assert len(outline.lines) == line_count
        points = np.concatenate([line.points for line in outline.lines])  # [m]
        _, local_y = element.pose.to_local(*points.T)
        assert np.ptp(local_y) == pytest.approx(GRATING.height, rel=1e-9)


def test_an_attached_element_is_outlined_where_it_is_rasterized():
    axis = OpticalAxis(
        pose=Pose(x=1.3e-6, y=2.9e-6, angle=0.6),
        entries=(
            AxisEntry(gap=1.1e-6, element=ELEMENTS["biconvex"]),
            AxisEntry(gap=0.7e-6, element=replace(ELEMENTS["circle"], material=MIRROR)),
        ),
    )
    scene = scene_of(axis)
    outlines = {outline.path: outline for outline in scene_outlines(scene, PIXEL)}
    circle = outlines[NodePath(NodeGroup.OPTICAL_ELEMENTS, 0, 1)]
    reflective = rasterize(scene).reflective_mask
    centres = (np.arange(reflective.shape[0]) + 0.5) * CELL
    x, y = np.meshgrid(centres, centres, indexing="ij")
    distance = signed_distance(circle.lines[0], x, y) / CELL  # [cells]
    assert np.all(reflective[distance >= 0.5]) and not np.any(reflective[distance <= -0.5])
    assert circle.style is OverlayStyle.REFLECTIVE


@pytest.mark.parametrize("name", ELEMENTS)
@pytest.mark.parametrize("cells_across", [8, 200])
def test_no_curve_shows_corners_at_any_zoom(name, cells_across):
    """The true boundary is nowhere further than the tolerance from what is drawn, also when 8
    cells fill the 600 px height of a view."""
    element = replace(ELEMENTS[name], pose=Pose())
    pixel_size = cells_across * CELL / 600  # [m]
    line = drawn_line(element, pixel_size)
    assert len(line.points) < 5000
    x, y = boundary_points(element, 0.1e-6)
    distance = np.abs(signed_distance(line, x, y))  # [m]
    assert distance.max() <= 1.001 * CURVE_TOLERANCE * pixel_size


def test_outlines_of_enormous_shapes_stay_small_enough_to_draw():
    circle = BasicShape(pose=Pose(), geometry=Circle(radius=100.0), material=GLASS)  # [m]
    assert len(drawn_line(circle, 1e-9).points) <= 100_001


# ============================================
# WHAT IS DRAWN
# ============================================


def test_edges_and_materials_have_their_styles():
    edges = Edges(left=EdgeKind.REFLECTIVE, right=EdgeKind.ABSORBING, periodic_y=True)
    absorber = BasicShape(
        pose=OFF_CENTRE, geometry=Circle(radius=1e-6), material=AbsorbingMaterial(damping=1e15)
    )
    scene = scene_of(replace(ELEMENTS["biconvex"], pose=OFF_CENTRE), absorber, edges=edges)
    left, right, bottom, top = edge_outlines(scene)
    assert left.style is OverlayStyle.REFLECTIVE and not left.lines[0].points[:, 0].any()
    assert right.style is OverlayStyle.ABSORBING
    assert bottom.style is top.style is OverlayStyle.PERIODIC
    assert np.all(top.lines[0].points[:, 1] == SIZE)
    styles = [outline.style for outline in scene_outlines(scene, PIXEL)]
    assert styles == [OverlayStyle.TRANSPARENT, OverlayStyle.ABSORBING]


@pytest.mark.parametrize("shape", [LineSource(length=4e-6), GaussianBeam(waist=1e-6)])
@pytest.mark.parametrize("one_sided", [True, False])
def test_a_source_has_an_arrow_in_every_direction_it_emits_to(shape, one_sided):
    pose = Pose(x=3e-6, y=4e-6, angle=2.1)
    source = source_of(replace(shape, one_sided=one_sided), pose)
    path = NodePath(NodeGroup.SOURCES, 0)
    (outline,) = node_outlines(source, path, PIXEL, scene_of())
    emitting, *arrows = outline.lines
    ends = [pose.to_local(*point) for point in emitting.points]
    assert np.allclose(ends, [(0, -2e-6), (0, 2e-6)], atol=1e-15)
    heads = [line for line in arrows if line.filled]
    tips = [max((pose.to_local(*point)[0] for point in head.points), key=abs) for head in heads]
    reach = ARROW_LENGTH * PIXEL  # [m] the same on the screen at any zoom
    assert np.allclose(tips, [reach] if one_sided else [reach, -reach])


def test_sources_and_probes_lie_above_optical_axes_and_those_above_the_elements():
    axis = OpticalAxis(pose=Pose(), entries=(AxisEntry(gap=0.0, element=ELEMENTS["circle"]),))
    scene = scene_of(
        axis,
        replace(ELEMENTS["rectangle"], pose=OFF_CENTRE),
        sources=(source_of(PointSource(), Pose()),),
        probes=(Probe(pose=Pose(), length=1e-6),),
    )
    paths = [outline.path for outline in scene_outlines(scene, PIXEL)]
    elements = NodeGroup.OPTICAL_ELEMENTS
    assert paths == [
        NodePath(elements, 0, 0),
        NodePath(elements, 1),
        NodePath(elements, 0),
        NodePath(NodeGroup.PROBES, 0),
        NodePath(NodeGroup.SOURCES, 0),
    ]


def test_what_is_off_is_marked_and_lies_below_everything_that_is_on():
    """Also an element on an axis that is off, whatever its own setting."""
    entries = (AxisEntry(gap=0.0, element=ELEMENTS["circle"]),)
    scene = scene_of(
        replace(ELEMENTS["rectangle"], pose=OFF_CENTRE),
        OpticalAxis(pose=Pose(), entries=entries, enabled=False),
        replace(ELEMENTS["circle"], pose=OFF_CENTRE, enabled=False),
        sources=(replace(source_of(PointSource(), Pose()), enabled=False),),
        probes=(Probe(pose=Pose(), length=1e-6), Probe(pose=Pose(), length=1e-6, enabled=False)),
    )
    outlines = scene_outlines(scene, PIXEL)
    elements = NodeGroup.OPTICAL_ELEMENTS
    assert [outline.path for outline in outlines if outline.switched_off] == [
        NodePath(elements, 1, 0),
        NodePath(elements, 2),
        NodePath(elements, 1),
        NodePath(NodeGroup.PROBES, 1),
        NodePath(NodeGroup.SOURCES, 0),
    ]
    assert [outline.path for outline in outlines[5:]] == [
        NodePath(elements, 0),
        NodePath(NodeGroup.PROBES, 0),
    ]


@pytest.mark.parametrize(
    ("pose", "end"),
    [
        (Pose(x=2e-6, y=3e-6), (SIZE, 3e-6)),  # to the border of the Scene
        (Pose(x=2e-6, y=3e-6, angle=math.pi / 2), (2e-6, SIZE)),
        (Pose(x=2e-6, y=3e-6, angle=-3 * math.pi / 4), (0.0, 1e-6)),
        (Pose(x=SIZE + 1e-6, y=3e-6), (SIZE + 1e-6 + 40 * PIXEL, 3e-6)),  # leads away from it
    ],
)
def test_an_optical_axis_is_drawn_from_its_origin_through_the_scene(pose, end):
    (outline,) = scene_outlines(scene_of(OpticalAxis(pose=pose)), PIXEL)
    ((start, stop),) = [line.points for line in outline.lines]
    assert start == pytest.approx((pose.x, pose.y)) and stop == pytest.approx(end, abs=1e-15)


# ============================================
# CLIPPING
# ============================================


def test_clipping_keeps_exactly_what_lies_in_the_rectangle():
    rng = np.random.default_rng(1)
    rectangle = (-1.0, -0.5, 1.5, 1.0)  # [m]
    low, high = np.array(rectangle[:2]), np.array(rectangle[2:])
    for _ in range(200):
        points = rng.uniform(-3, 3, (rng.integers(2, 9), 2))
        line = Line(points, closed=bool(rng.integers(2)))
        pieces = [Line(piece.points, piece.closed) for piece in pieces_within(line, rectangle)]
        for piece in pieces:
            assert np.all(piece.points >= low - 1e-9) and np.all(piece.points <= high + 1e-9)
            assert max(line.distance_to(*point) for point in piece.points) < 1e-9
        corners = np.concatenate([points, points[:1]]) if line.closed else points
        for start, end in zip(corners[:-1], corners[1:], strict=True):
            for fraction in np.linspace(0, 1, 21):
                x, y = start + fraction * (end - start)
                if low[0] < x < high[0] and low[1] < y < high[1]:
                    assert min(piece.distance_to(x, y) for piece in pieces) < 1e-9


def test_clipping_knows_where_a_piece_begins_and_leaves_a_whole_line_alone():
    line = Line(np.array([(0.0, 0.0), (10.0, 0.0)]))
    (piece,) = pieces_within(line, (4.0, -1.0, 6.0, 1.0))
    assert piece.start == pytest.approx(4.0) and np.allclose(piece.points, [(4, 0), (6, 0)])
    square = Line(np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]), closed=True)
    (piece,) = pieces_within(square, (-1.0, -1.0, 2.0, 2.0))
    assert piece.closed and piece.points is square.points
    assert not list(pieces_within(square, (5.0, 5.0, 6.0, 6.0)))


# ============================================
# HIT TESTING
# ============================================


def test_a_source_over_a_lens_is_hit_near_its_line_and_the_lens_elsewhere():
    lens = replace(ELEMENTS["biconvex"], pose=Pose(x=6e-6, y=6e-6))
    source = source_of(LineSource(length=4e-6, one_sided=True), Pose(x=6e-6, y=6e-6))
    project = project_of(scene_of(lens, sources=(source,)))
    source_path, lens_path = NodePath(NodeGroup.SOURCES, 0), NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
    for pixel_size in (PIXEL, PIXEL / 10):  # the same distance on the screen at any zoom
        reach = HIT_DISTANCE * pixel_size  # [m]
        y = 7.5e-6  # [m] beside the arrow
        assert node_at_point(project, 6e-6 - 0.9 * reach, y, pixel_size) == source_path
        assert node_at_point(project, 6e-6 - 1.1 * reach, y, pixel_size) == lens_path
        arrow = 6e-6 + 0.8 * ARROW_LENGTH * pixel_size  # [m]
        assert node_at_point(project, arrow, 6e-6, pixel_size) == source_path
    assert node_at_point(project, 1e-6, 1e-6, PIXEL) is None


def test_a_grating_is_hit_in_its_slits_too():
    grating = BasicShape(pose=Pose(x=6e-6, y=6e-6, angle=0.4), geometry=GRATING, material=MIRROR)
    project = project_of(scene_of(grating))
    path = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
    pixel_size = PIXEL / 100
    for local_y in np.linspace(-0.49, 0.49, 41) * GRATING.height:
        assert node_at_point(project, *grating.pose.to_scene(0.0, local_y), pixel_size) == path
    beyond = GRATING.height / 2 + 1.1 * HIT_DISTANCE * pixel_size  # [m]
    assert node_at_point(project, *grating.pose.to_scene(0.0, beyond), pixel_size) is None


def test_the_lower_one_in_the_tree_is_hit_where_two_elements_overlap():
    first = replace(ELEMENTS["circle"], pose=Pose(x=5e-6, y=6e-6))
    second = replace(ELEMENTS["rectangle"], pose=Pose(x=7e-6, y=6e-6, angle=0.3))
    for elements in ((first, second), (second, first)):
        project = project_of(scene_of(*elements))
        assert node_at_point(project, 6.5e-6, 6e-6, PIXEL) == NodePath(
            NodeGroup.OPTICAL_ELEMENTS, 1
        )


def test_an_attached_element_is_hit_beside_the_axis_and_the_axis_on_its_line():
    axis = OpticalAxis(
        pose=Pose(x=1e-6, y=6e-6), entries=(AxisEntry(gap=2e-6, element=ELEMENTS["biconvex"]),)
    )
    project = project_of(scene_of(replace(ELEMENTS["circle"], pose=Pose()), axis))
    centre = 1e-6 + 2e-6 + 1.25e-6  # [m]
    elements = NodeGroup.OPTICAL_ELEMENTS
    assert node_at_point(project, centre, 7e-6, PIXEL) == NodePath(elements, 1, 0)
    assert node_at_point(project, centre, 6e-6, PIXEL) == NodePath(elements, 1)


def test_a_thin_element_is_hit_from_a_few_pixels_away():
    wall = BasicShape(
        pose=Pose(x=6e-6, y=6e-6), geometry=Rectangle(width=1e-9, height=5e-6), material=MIRROR
    )
    project = project_of(scene_of(wall))
    path = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
    assert node_at_point(project, 6e-6 + 4 * PIXEL, 6e-6, PIXEL) == path
    assert node_at_point(project, 6e-6 + 8 * PIXEL, 6e-6, PIXEL) is None


def test_the_nearer_of_two_probes_is_hit():
    probes = tuple(Probe(pose=Pose(x=x, y=6e-6), length=4e-6) for x in (6e-6, 6e-6 + 5 * PIXEL))
    project = project_of(scene_of(probes=probes))
    assert node_at_point(project, 6e-6 + PIXEL, 6e-6, PIXEL) == NodePath(NodeGroup.PROBES, 0)
    assert node_at_point(project, 6e-6 + 4 * PIXEL, 6e-6, PIXEL) == NodePath(NodeGroup.PROBES, 1)


def test_what_is_off_is_hit_only_where_nothing_that_is_on_can_be():
    """Even a Source that is off comes after the inside of an element that is on, and one of two
    elements in the same place is hit whatever their order in the tree."""
    centre = Pose(x=6e-6, y=6e-6)
    elements = NodeGroup.OPTICAL_ELEMENTS
    large = replace(ELEMENTS["circle"], pose=centre)  # radius 2.2 µm
    large_off = replace(large, enabled=False)
    small = replace(large, geometry=Circle(radius=1e-6))
    source_off = replace(source_of(PointSource(), centre), enabled=False)
    for on, off in ((0, 1), (1, 0)):
        pair = [large, large]
        pair[off] = large_off
        project = project_of(scene_of(*pair))
        assert node_at_point(project, 6e-6, 6e-6, PIXEL) == NodePath(elements, on)
    beside = 6e-6 + 1.5e-6  # [m] outside the small circle, inside the large one
    project = project_of(scene_of(small, large_off, sources=(source_off,)))
    assert node_at_point(project, 6e-6, 6e-6, PIXEL) == NodePath(elements, 0)
    assert node_at_point(project, beside, 6e-6, PIXEL) == NodePath(elements, 1)
    # with nothing on, the usual order holds
    small_off = replace(small, enabled=False)
    project = project_of(scene_of(small_off, large_off, sources=(source_off,)))
    assert node_at_point(project, 6e-6, 6e-6, PIXEL) == NodePath(NodeGroup.SOURCES, 0)
    assert node_at_point(project, 6.5e-6, 6e-6, PIXEL) == NodePath(elements, 1)
    assert node_at_point(project, 1e-6, 1e-6, PIXEL) is None


def test_a_pose_converts_back_to_its_local_frame():
    assert OFF_CENTRE.to_local(*OFF_CENTRE.to_scene(1.2e-6, -3.4e-6)) == pytest.approx(
        (1.2e-6, -3.4e-6)
    )
