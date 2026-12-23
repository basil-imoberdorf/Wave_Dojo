"""The Numba rasterizer gives exactly the NumPy reference's result (WP1.11, SPEC §3.2).

The WP1.4 tests already compare both on their Scenes (``raster_checks.rasterize_checked``).
Here: randomized Scenes with every shape, rotation, overlaps, all three Material kinds and all
Edge kinds, plus hand-made hard cases (thin mirrors, needle-sharp corners, elements smaller than
a sample, boundaries exactly on samples). Then the boundary band itself: every cell whose
samples are not all inside or all outside an element must lie in the band.
"""

import math
import sys

import numpy as np
import pytest
from raster_checks import assert_identical, differing_cells

from wave_dojo.model import (
    AbsorbingMaterial,
    BasicShape,
    Circle,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    EdgeKind,
    Edges,
    Ellipse,
    Lens,
    LibraryMaterial,
    Polygon,
    Pose,
    ProjectError,
    Rectangle,
    ReflectiveMaterial,
    Scene,
    surface_sag,
)
from wave_dojo.raster import (
    SAMPLES_PER_CELL_AXIS,
    grid_layout,
    rasterize,
    rasterize_reference,
    rasterize_several,
)
from wave_dojo.raster.geometry import boundary_points, contains
from wave_dojo.raster.rasterize import _mark_by_shifting, _mark_by_widening

CELL_SIZE = 100e-9  # [m]
SAMPLE_SPACING = CELL_SIZE / SAMPLES_PER_CELL_AXIS  # [m]
DESIGN_WAVELENGTH = 0.8e-6  # [m] 8 cells per wavelength, Sponge Layers of 32 cells
RANDOM_SCENES = 300  # [-]


# ============================================
# Random Scenes
# ============================================


def random_material(rng: np.random.Generator):
    kind = rng.integers(3)
    if kind == 0:
        if rng.random() < 0.2:
            return LibraryMaterial(name="N-BK7")
        return CustomIndexMaterial(refractive_index=float(rng.uniform(1.0, 2.5)))
    if kind == 1:
        return ReflectiveMaterial()
    return AbsorbingMaterial(damping=float(10 ** rng.uniform(12, 15)))


def random_pose(rng: np.random.Generator, width: float, height: float) -> Pose:
    """Anywhere, partly outside the Scene; often near the centre, so that elements overlap;
    sometimes on the sample grid, unrotated, so that boundaries fall exactly on samples."""
    choice = rng.random()
    if choice < 0.25:
        return Pose(
            x=float(rng.integers(0, round(width / SAMPLE_SPACING)) * SAMPLE_SPACING),
            y=float(rng.integers(0, round(height / SAMPLE_SPACING)) * SAMPLE_SPACING),
            angle=float(rng.choice([0.0, math.pi / 2, math.pi])),
        )
    spread = 0.15 if choice < 0.6 else 0.7  # [-] fraction of the Scene around its centre
    return Pose(
        x=float(rng.uniform(0.5 - spread, 0.5 + spread) * width),
        y=float(rng.uniform(0.5 - spread, 0.5 + spread) * height),
        angle=float(rng.uniform(0.0, 2 * math.pi)),
    )


def random_length(rng: np.random.Generator, shortest_cells: float, longest_cells: float) -> float:
    """A length [m], log-uniform between the bounds in cells, sometimes whole samples."""
    cells = math.exp(rng.uniform(math.log(shortest_cells), math.log(longest_cells)))  # [-]
    if rng.random() < 0.25:
        cells = max(1, round(cells * SAMPLES_PER_CELL_AXIS)) / SAMPLES_PER_CELL_AXIS
    return cells * CELL_SIZE


def random_radius(rng: np.random.Generator, aperture: float) -> float:
    """inf (flat), exactly a hemisphere, or |R| between h and 6 h, either sign [m]."""
    choice = rng.random()
    if choice < 0.2:
        return math.inf
    sign = float(rng.choice([-1.0, 1.0]))
    if choice < 0.3:
        return sign * aperture / 2
    return sign * aperture / 2 * float(rng.uniform(1.0, 6.0))


def random_conic(rng: np.random.Generator, radius: float, aperture: float) -> float:
    """0 (a circle), −1 (a parabola), the largest that this surface can have, or anything between
    a hyperbola and that one [-]."""
    choice = rng.random()
    if choice < 0.4:
        return 0.0
    if choice < 0.5:
        return -1.0
    half = aperture / 2  # [m]
    largest = min(radius * radius / (half * half) - 1.0, 20.0)
    while (1.0 + largest) * (half * half) / (radius * radius) > 1.0:  # by rounding
        largest = math.nextafter(largest, -math.inf)
    return largest if choice < 0.6 else float(rng.uniform(-6.0, largest))


def random_element(rng: np.random.Generator, width: float, height: float):
    pose = random_pose(rng, width, height)
    kind = rng.integers(8)
    if kind == 0:
        aperture = random_length(rng, 1.0, 50.0)  # [m]
        radius_1 = random_radius(rng, aperture)  # [m]
        radius_2 = random_radius(rng, aperture)  # [m]
        conic_1 = random_conic(rng, radius_1, aperture)  # [-]
        conic_2 = random_conic(rng, radius_2, aperture)  # [-]
        half = aperture / 2  # [m]
        sag_difference = surface_sag(radius_1, half, conic_1)  # [m]
        sag_difference -= surface_sag(radius_2, half, conic_2)
        extra = 0.0 if rng.random() < 0.1 else random_length(rng, 0.1, 10.0)  # [m]
        return Lens(
            pose=pose,
            radius_1=radius_1,
            radius_2=radius_2,
            conic_1=conic_1,
            conic_2=conic_2,
            centre_thickness=max(sag_difference, 0.0) + max(extra, 1e-3 * CELL_SIZE),
            clear_aperture=aperture,
            material=CustomIndexMaterial(refractive_index=float(rng.uniform(1.2, 2.0))),
        )
    if kind == 1:
        aperture = random_length(rng, 1.0, 50.0)  # [m]
        radius = random_radius(rng, aperture)  # [m]
        return CurvedMirror(
            pose=pose,
            radius=radius,
            conic=random_conic(rng, radius, aperture),
            clear_aperture=aperture,
            thickness=random_length(rng, 0.05, 3.0),  # down to a fifth of a sample
        )
    material = random_material(rng)
    if kind == 2:
        geometry = Rectangle(
            width=random_length(rng, 0.05, 60.0), height=random_length(rng, 0.05, 60.0)
        )
    elif kind == 3:
        geometry = Circle(radius=random_length(rng, 0.03, 30.0))
    elif kind == 4:
        geometry = Ellipse(
            semi_axis_x=random_length(rng, 0.05, 30.0), semi_axis_y=random_length(rng, 0.05, 30.0)
        )
    elif kind == 5:
        spacing = random_length(rng, 0.2, 20.0)  # [m]
        whole_samples = max(1, round(spacing / SAMPLE_SPACING / 2)) * SAMPLE_SPACING  # [m]
        slit_width = whole_samples if rng.random() < 0.25 else float(rng.uniform(0, 1)) * spacing
        geometry = DiffractionGrating(  # some slits are wider than the spacing: no grating
            spacing=spacing,
            slit_width=slit_width,
            slit_count=int(rng.integers(1, 40)),
            thickness=random_length(rng, 0.05, 20.0),
        )
    else:  # a star-shaped polygon (simple), from a triangle to a needle-sharp one
        vertex_count = int(rng.integers(3, 9))
        angles = np.sort(rng.uniform(0.0, 2 * math.pi, vertex_count))  # [rad]
        radii = [random_length(rng, 0.2, 30.0) for _ in range(vertex_count)]  # [m]
        geometry = Polygon(
            vertices=[
                (float(r * math.cos(a)), float(r * math.sin(a)))
                for r, a in zip(radii, angles, strict=True)
            ]
        )
    return BasicShape(pose=pose, geometry=geometry, material=material)


def random_edges(rng: np.random.Generator) -> Edges:
    kinds = [EdgeKind.ABSORBING, EdgeKind.REFLECTIVE]
    periodic_x = bool(rng.random() < 0.3)
    periodic_y = bool(rng.random() < 0.3)

    def edge():
        return kinds[rng.integers(2)]

    return Edges(
        periodic_x=periodic_x,
        periodic_y=periodic_y,
        left=None if periodic_x else edge(),
        right=None if periodic_x else edge(),
        bottom=None if periodic_y else edge(),
        top=None if periodic_y else edge(),
    )


def random_scene(seed: int) -> Scene:
    rng = np.random.default_rng(seed)
    width = int(rng.integers(20, 120)) * CELL_SIZE  # [m]
    height = int(rng.integers(20, 120)) * CELL_SIZE  # [m]
    element_count = int(rng.integers(1, 13))
    elements = []
    while len(elements) < element_count:
        try:
            elements.append(random_element(rng, width, height))
        except ProjectError:
            continue  # e.g. a polygon whose vertices are collinear
    return Scene(
        width=width,
        height=height,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=random_edges(rng),
        optical_elements=elements,
    )


def test_random_scenes_match_the_reference_exactly():
    """300 random Scenes: every cell bit for bit, every overlap pair and area."""
    failures = []
    for seed in range(RANDOM_SCENES):
        scene = random_scene(seed)
        fast = rasterize(scene)
        reference = rasterize_reference(scene)
        cells = differing_cells(fast, reference)
        if cells or fast.overlaps != reference.overlaps:
            failures.append((seed, cells, fast.overlaps, reference.overlaps))
    assert failures == []


def test_several_lists_of_n_give_what_each_gives_alone():
    """In one pass, bit for bit, on 60 random Scenes. What n doesn't change exists only once."""
    rng = np.random.default_rng(4)
    for seed in range(60):
        scene = random_scene(seed)
        count = len(scene.placed_optical_elements())
        index_lists = [tuple(rng.uniform(1.0, 2.5, count)) for _ in range(3)] + [None]  # [-]
        together = rasterize_several(scene, index_lists)
        assert len(together) == 4
        for indices, one in zip(index_lists, together, strict=True):
            assert_identical(one, rasterize_reference(scene, refractive_indices=indices))
            for name in ("reflective_mask", "damping", "sponge_damping", "overlaps"):
                assert getattr(one, name) is getattr(together[0], name)


def test_rasterizing_for_no_list_of_n_is_refused():
    with pytest.raises(ValueError, match="at least one list"):
        rasterize_several(random_scene(0), ())


def test_random_scenes_cover_overlaps_and_all_material_kinds():
    """The random Scenes do exercise what they claim to."""
    overlapping = 0
    gratings = 0
    conics = []  # [-]
    reflective = 0
    absorbing = 0
    for seed in range(RANDOM_SCENES):
        scene = random_scene(seed)
        for element in scene.optical_elements:
            conics += [getattr(element, name, 0.0) for name in ("conic_1", "conic_2", "conic")]
        fields = rasterize(scene)
        visible = fields.layout.visible_slices
        overlapping += bool(fields.overlaps)
        gratings += any(
            isinstance(getattr(element, "geometry", None), DiffractionGrating)
            for element in scene.optical_elements
        )
        reflective += bool(fields.reflective_mask[visible][1:-1, 1:-1].any())
        absorbing += bool(fields.damping[visible].any())
    assert min(overlapping, reflective, absorbing, gratings) > RANDOM_SCENES // 3
    conics = np.array(conics)
    for kind in (conics < -1, conics == -1, (conics > -1) & (conics < 0), conics > 0):
        assert np.count_nonzero(kind) > 20


# ============================================
# Hard cases
# ============================================


def scene_of(*elements, cells_x: int = 64, cells_y: int = 48, edges=None) -> Scene:
    return Scene(
        width=cells_x * CELL_SIZE,
        height=cells_y * CELL_SIZE,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=edges if edges is not None else Edges(periodic_x=True, periodic_y=True),
        optical_elements=list(elements),
    )


CENTRE = Pose(x=32.3 * CELL_SIZE, y=23.9 * CELL_SIZE, angle=0.7)
GLASS = CustomIndexMaterial(refractive_index=1.5)

HARD_CASES = {
    "empty": scene_of(),
    "mirror thinner than a sample": scene_of(
        CurvedMirror(pose=CENTRE, radius=-20 * CELL_SIZE, clear_aperture=30 * CELL_SIZE,
                     thickness=0.1 * CELL_SIZE)
    ),
    "flat mirror at 45 degrees, a fifth of a cell thick": scene_of(
        CurvedMirror(pose=Pose(x=32 * CELL_SIZE, y=24 * CELL_SIZE, angle=math.pi / 4),
                     radius=math.inf, clear_aperture=40 * CELL_SIZE, thickness=0.2 * CELL_SIZE)
    ),
    "hemispherical lens": scene_of(
        Lens(pose=CENTRE, radius_1=10 * CELL_SIZE, radius_2=-10 * CELL_SIZE,
             centre_thickness=20 * CELL_SIZE, clear_aperture=20 * CELL_SIZE, material=GLASS)
    ),
    "lens with zero edge thickness": scene_of(
        Lens(pose=CENTRE, radius_1=15 * CELL_SIZE, radius_2=-15 * CELL_SIZE,
             centre_thickness=2 * surface_sag(15 * CELL_SIZE, 10 * CELL_SIZE),
             clear_aperture=20 * CELL_SIZE, material=GLASS)
    ),
    "half an ellipse along the axis": scene_of(
        Lens(pose=CENTRE, radius_1=5 * CELL_SIZE, conic_1=-0.75, radius_2=math.inf,
             centre_thickness=20 * CELL_SIZE, clear_aperture=20 * CELL_SIZE, material=GLASS)
    ),
    "half an ellipse across the axis": scene_of(
        Lens(pose=CENTRE, radius_1=20 * CELL_SIZE, conic_1=3.0, radius_2=math.inf,
             centre_thickness=6 * CELL_SIZE, clear_aperture=20 * CELL_SIZE, material=GLASS)
    ),
    "hyperbola as sharp as a wedge": scene_of(
        Lens(pose=CENTRE, radius_1=math.inf, radius_2=-0.1 * CELL_SIZE, conic_2=-1.3,
             centre_thickness=30 * CELL_SIZE, clear_aperture=20 * CELL_SIZE, material=GLASS)
    ),
    "deep parabolic mirror": scene_of(
        CurvedMirror(pose=CENTRE, radius=-2 * CELL_SIZE, conic=-1.0, clear_aperture=20 * CELL_SIZE,
                     thickness=1.5 * CELL_SIZE)
    ),
    "needle triangle": scene_of(
        BasicShape(pose=CENTRE, material=ReflectiveMaterial(), geometry=Polygon(
            vertices=[(-25 * CELL_SIZE, 0.0), (25 * CELL_SIZE, -0.3 * CELL_SIZE),
                      (25 * CELL_SIZE, 0.3 * CELL_SIZE)]))
    ),
    "circle smaller than a sample": scene_of(
        BasicShape(pose=CENTRE, geometry=Circle(radius=0.05 * CELL_SIZE), material=GLASS)
    ),
    "rectangle edges on samples": scene_of(
        BasicShape(pose=Pose(x=30 * CELL_SIZE, y=20 * CELL_SIZE),
                   geometry=Rectangle(width=10.25 * CELL_SIZE, height=6.5 * CELL_SIZE),
                   material=AbsorbingMaterial(damping=1e14))
    ),
    "grating with its sides on samples": scene_of(
        BasicShape(pose=Pose(x=30 * CELL_SIZE, y=20 * CELL_SIZE), material=GLASS,
                   geometry=DiffractionGrating(spacing=2.5 * CELL_SIZE, slit_width=1.25 * CELL_SIZE,
                                               slit_count=9, thickness=5.25 * CELL_SIZE))
    ),
    "grating finer than the samples": scene_of(
        BasicShape(pose=CENTRE, material=ReflectiveMaterial(),
                   geometry=DiffractionGrating(spacing=0.13 * CELL_SIZE, slit_count=200,
                                               slit_width=0.05 * CELL_SIZE,
                                               thickness=5 * CELL_SIZE))
    ),
    "grating with one slit, larger than the Scene": scene_of(
        BasicShape(pose=CENTRE, material=AbsorbingMaterial(damping=1e14),
                   geometry=DiffractionGrating(spacing=90 * CELL_SIZE, slit_width=3 * CELL_SIZE,
                                               slit_count=1, thickness=2 * CELL_SIZE))
    ),
    "block larger than the Scene": scene_of(
        BasicShape(pose=Pose(x=30 * CELL_SIZE, y=20 * CELL_SIZE, angle=0.3),
                   geometry=Rectangle(width=200 * CELL_SIZE, height=200 * CELL_SIZE),
                   material=GLASS),
        edges=Edges.uniform(EdgeKind.ABSORBING),
    ),
    "element outside the Scene": scene_of(
        BasicShape(pose=Pose(x=-1e-3, y=2e-3), geometry=Circle(radius=5 * CELL_SIZE),
                   material=GLASS)
    ),
    "hole cut in glass by a later vacuum element, inside a mirror ring": scene_of(
        BasicShape(pose=CENTRE, geometry=Circle(radius=20 * CELL_SIZE),
                   material=ReflectiveMaterial()),
        BasicShape(pose=CENTRE, geometry=Circle(radius=18 * CELL_SIZE), material=GLASS),
        BasicShape(pose=CENTRE,
                   geometry=Ellipse(semi_axis_x=8 * CELL_SIZE, semi_axis_y=3 * CELL_SIZE),
                   material=CustomIndexMaterial(refractive_index=1.0)),
    ),
    "300 overlapping small circles": scene_of(
        *[
            BasicShape(
                pose=Pose(x=(5 + 0.19 * index) * CELL_SIZE, y=(10 + 0.09 * index) * CELL_SIZE),
                geometry=Circle(radius=(0.5 + (index % 7)) * CELL_SIZE),
                material=[GLASS, ReflectiveMaterial(), AbsorbingMaterial(damping=1e13)][index % 3],
            )
            for index in range(300)
        ]
    ),
}  # fmt: skip


@pytest.mark.parametrize("name", HARD_CASES)
def test_hard_cases_match_the_reference_exactly(name):
    scene = HARD_CASES[name]
    assert_identical(rasterize(scene), rasterize_reference(scene))


# ============================================
# A grating is the same as its bars
# ============================================


def as_rectangles(grating: BasicShape) -> list[BasicShape]:
    """The bars of a Diffraction grating, each as a rectangle with its own Pose."""
    geometry = grating.geometry
    bar = Rectangle(width=geometry.thickness, height=geometry.bar_width)
    poses = [
        Pose(*grating.pose.to_scene(0.0, position), grating.pose.angle)
        for position in geometry.bar_positions()
    ]
    return [BasicShape(pose=pose, geometry=bar, material=grating.material) for pose in poses]


@pytest.mark.parametrize(
    "material",
    [GLASS, ReflectiveMaterial(), AbsorbingMaterial(damping=1e14)],
    ids=["glass", "reflective", "absorbing"],
)
@pytest.mark.parametrize("angle", [0.0, math.pi / 2, 0.3, -2.1])
def test_a_grating_gives_the_grid_of_its_bars_as_rectangles(material, angle):
    """Bit for bit, at 10 random places and sizes. None has a side exactly on a sample, where
    rounding decides."""
    rng = np.random.default_rng(round(1000 * angle) % 1000)
    for _ in range(10):
        spacing = float(rng.uniform(1.0, 9.0)) * CELL_SIZE  # [m]
        grating = BasicShape(
            pose=Pose(
                x=float(rng.uniform(25, 39)) * CELL_SIZE,
                y=float(rng.uniform(17, 31)) * CELL_SIZE,
                angle=angle,
            ),
            geometry=DiffractionGrating(
                spacing=spacing,
                slit_width=float(rng.uniform(0.2, 0.8)) * spacing,
                slit_count=int(rng.integers(1, 12)),
                thickness=float(rng.uniform(0.5, 12.0)) * CELL_SIZE,
            ),
            material=material,
        )
        edges = Edges.uniform(EdgeKind.ABSORBING)
        whole = rasterize(scene_of(grating, edges=edges))
        bars = rasterize(scene_of(*as_rectangles(grating), edges=edges))
        assert_identical(whole, bars)
        assert (whole.coefficient != 1.0).any() or whole.damping.any()


# ============================================
# The boundary band
# ============================================


def mixed_cells(scene: Scene) -> np.ndarray:
    """Cells where some element contains some of the cell's 16 samples but not all of them,
    within the element's bounding box, as the rasterizer tests them. bool (cells_x, cells_y)."""
    layout = grid_layout(scene)
    cells_x = layout.visible_cells_x
    cells_y = layout.visible_cells_y
    per_axis = SAMPLES_PER_CELL_AXIS
    sample_x = (np.arange(cells_x * per_axis) + 0.5) * SAMPLE_SPACING  # [m]
    sample_y = (np.arange(cells_y * per_axis) + 0.5) * SAMPLE_SPACING  # [m]
    mixed = np.zeros((cells_x, cells_y), dtype=bool)
    for element in scene.placed_optical_elements():
        pose = element.pose
        offset_x = sample_x[:, None] - pose.x  # [m]
        offset_y = sample_y[None, :] - pose.y  # [m]
        cos_angle = math.cos(pose.angle)
        sin_angle = math.sin(pose.angle)
        inside = contains(
            element,
            cos_angle * offset_x + sin_angle * offset_y,
            -sin_angle * offset_x + cos_angle * offset_y,
        )
        cells = inside.reshape(cells_x, per_axis, cells_y, per_axis)
        mixed |= cells.any(axis=(1, 3)) & ~cells.all(axis=(1, 3))
    return mixed


@pytest.mark.parametrize("seed", range(0, RANDOM_SCENES, 10))
def test_every_mixed_cell_is_in_the_boundary_band(seed):
    """The band's promise: outside it, each element contains all 16 samples of a cell or none.
    Checked on every sample, not only through the cell values (which could agree by chance)."""
    raster_module = sys.modules["wave_dojo.raster.rasterize"]
    scene = random_scene(seed)
    layout = grid_layout(scene)
    band = raster_module._boundary_band(raster_module._located_elements(scene, layout), layout)
    mixed = mixed_cells(scene)
    assert not (mixed & ~band).any()


@pytest.mark.parametrize(
    "element",
    [
        Lens(pose=CENTRE, radius_1=10e-6, radius_2=-10e-6, centre_thickness=21e-6,
             clear_aperture=20e-6, material=GLASS),
        CurvedMirror(pose=CENTRE, radius=-5e-6, clear_aperture=10e-6, thickness=1e-6),
        Lens(pose=CENTRE, radius_1=20e-6, conic_1=3.0, radius_2=-5e-6, conic_2=-0.75,
             centre_thickness=31e-6, clear_aperture=20e-6, material=GLASS),
        CurvedMirror(pose=CENTRE, radius=-0.2e-6, conic=-1.0, clear_aperture=6e-6, thickness=1e-6),
        CurvedMirror(pose=CENTRE, radius=0.01e-6, conic=-1.2, clear_aperture=9e-6, thickness=1e-6),
        BasicShape(pose=CENTRE, geometry=Ellipse(semi_axis_x=9e-6, semi_axis_y=1e-6),
                   material=GLASS),
        BasicShape(pose=CENTRE, geometry=Polygon(vertices=[(0.0, 0.0), (5e-6, 0.0), (0.0, 7e-6)]),
                   material=GLASS),
        BasicShape(pose=CENTRE, material=GLASS,
                   geometry=DiffractionGrating(spacing=1.7e-6, slit_width=0.5e-6, slit_count=3,
                                               thickness=2.3e-6)),
    ],
    ids=["hemispherical lens", "hemispherical mirror", "two half ellipses", "deep parabola",
         "hyperbola like a wedge", "flat ellipse", "triangle", "grating"],
)  # fmt: skip
def test_boundary_points_are_at_most_the_spacing_apart(element):
    """Consecutive points are no further apart than asked, except where one piece of the
    boundary ends and the next begins. (That they lie on the boundary is what the band test
    above checks, sample by sample.)"""
    spacing = 0.1e-6  # [m]
    local_x, local_y = boundary_points(element, spacing)
    steps = np.hypot(np.diff(local_x), np.diff(local_y))  # [m]
    within = steps <= spacing * (1 + 1e-9)
    # pieces: a Lens or mirror has 4, a polygon one per edge, an ellipse 1, a grating 4 per bar
    match element:
        case Lens() | CurvedMirror():
            pieces = 4
        case BasicShape(geometry=Polygon(vertices=vertices)):
            pieces = len(vertices)
        case BasicShape(geometry=DiffractionGrating(slit_count=slit_count)):
            pieces = 4 * (slit_count + 1)
        case _:
            pieces = 1
    assert np.count_nonzero(~within) <= pieces - 1


@pytest.mark.parametrize("seed", range(20))
def test_both_ways_of_marking_the_band_give_the_same(seed):
    """At random cells, some of them up to two beside the Scene, as clipping leaves them. Which one
    is used depends on the number of points alone."""
    rng = np.random.default_rng(seed)
    shape = tuple(int(size) for size in rng.integers(1, 60, 2))
    count = int(rng.integers(1, 200))
    low = rng.integers(-2, np.array(shape) + 1)  # so that some boxes are small or outside
    cell_x, cell_y = (
        rng.integers(start, size + 2, count) for start, size in zip(low, shape, strict=True)
    )
    band = rng.random(shape) < 0.05  # what other elements have marked stays
    bands = band.copy(), band.copy()
    _mark_by_shifting(bands[0], cell_x, cell_y)
    _mark_by_widening(bands[1], cell_x, cell_y)
    np.testing.assert_array_equal(*bands)
    expected = band.copy()
    for x, y in zip(cell_x, cell_y, strict=True):
        expected[max(x - 1, 0) : max(x + 2, 0), max(y - 1, 0) : max(y + 2, 0)] = True
    np.testing.assert_array_equal(bands[0], expected)
