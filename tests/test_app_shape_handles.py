"""Shape handles without Qt (SPEC §6, WP2.10): where they are, when they are shown, and which size
follows from the cursor and the modifier keys. The expected sizes are worked out here by hand, not
with the functions under test.
"""

import math
import random
from dataclasses import replace

import numpy as np
import pytest

from wave_dojo.app import (
    BuilderItem,
    Grip,
    NodeDrag,
    NodeGroup,
    NodePath,
    ShapeHandle,
    add_node,
    builder_node,
    grip_at,
    handles,
    new_project,
    node_at,
    node_outlines,
)
from wave_dojo.app.conversions import round_number_below
from wave_dojo.app.shape_handles import CLEAR_CENTRE, HANDLE_DISTANCE, SMALLEST_NODE
from wave_dojo.model import (
    AxisEntry,
    BasicShape,
    CurvedMirror,
    CustomIndexMaterial,
    GaussianBeam,
    Lens,
    LineSource,
    OpticalAxis,
    Polygon,
    Pose,
    ProjectError,
    Rectangle,
)

UM = 1e-6  # [m]
FAR, NEAR = 0.055e-6, 0.005e-6  # [m per px] the whole Scene in the view, and 11 times closer
ELEMENT = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
SOURCE = NodePath(NodeGroup.SOURCES, 0)
PROBE = NodePath(NodeGroup.PROBES, 0)
GLASS = CustomIndexMaterial(refractive_index=1.5)
EVERYTHING = (-1.0, -1.0, 1.0, 1.0)  # [m] a view that hides nothing
X, Y = 49.5 * UM, 16.5 * UM
ANGLES = (0.0, 0.7, -2.5)  # [rad]


def project_with(node):
    return add_node(new_project(1800), node).project


def path_in(project):
    if project.scene.probes:
        return PROBE
    return ELEMENT if project.scene.optical_elements else SOURCE


def item(kind, angle=0.0):
    """A Builder item with its defaults: the Scene is 33 µm high."""
    return replace(builder_node(kind, new_project(1800).scene, X, Y), pose=Pose(X, Y, angle))


def typed(micrometres):
    """In m, as if it had been typed in µm: 2e-05, while 20 * 1e-6 is 1.9999999999999998e-05."""
    return math.inf if micrometres == math.inf else float(f"{float(micrometres):.12f}e-6")


def lens(radius_1=20.0, radius_2=-20.0, thickness=6.0, aperture=20.0, angle=0.0, **conics):
    """All in µm. Infinity stays infinity."""
    return Lens(
        pose=Pose(X, Y, angle),
        radius_1=typed(radius_1),
        radius_2=typed(radius_2),
        centre_thickness=typed(thickness),
        clear_aperture=typed(aperture),
        material=GLASS,
        **conics,
    )


def polygon(*vertices, angle=0.0):
    """Vertices in µm."""
    points = tuple((typed(x), typed(y)) for x, y in vertices)
    return BasicShape(pose=Pose(X, Y, angle), geometry=Polygon(vertices=points), material=GLASS)


def shown_handles(node, pixel_size=FAR, view=EVERYTHING):
    project = project_with(node)
    return handles(project, path_in(project), view, pixel_size)[1]


def handle_of(node, quantity, index=None, pixel_size=NEAR):
    found = [handle for handle in shown_handles(node, pixel_size) if handle.quantity == quantity]
    return found[0] if index is None else next(each for each in found if each.place == index)


def pull(node, quantity, shift, pixel_size=NEAR, index=None, **modifiers):
    """The Placement after a handle was dragged by a shift [µm] in the node's own frame."""
    project = project_with(node)
    handle = handle_of(node, quantity, index, pixel_size)
    turn = Pose(0.0, 0.0, node.pose.angle)
    shift_x, shift_y = turn.to_scene(shift[0] * UM, shift[1] * UM)
    # taken hold of a little beside its middle, which must make no difference
    x, y = handle.x + 0.02 * UM, handle.y - 0.01 * UM
    drag = NodeDrag(project, path_in(project), handle, x, y)
    return drag.placed_at(x + shift_x, y + shift_y, pixel_size, **modifiers)


def part_of(node):
    return getattr(node, "geometry", None) or getattr(node, "shape", None) or node


def size(node, quantity):
    """In µm."""
    return getattr(part_of(node), quantity) / UM


# ============================================
# SIZES
# ============================================

# item, attribute, outward direction in its own frame, its default [µm], its growth per µm, label
SIZES = [
    (BuilderItem.RECTANGLE, "width", (1, 0), 6.6, 2, "Width"),
    (BuilderItem.RECTANGLE, "height", (0, 1), 19.8, 2, "Height"),
    (BuilderItem.CIRCLE, "radius", (1, 0), 5.0, 1, "Radius"),
    (BuilderItem.ELLIPSE, "semi_axis_x", (1, 0), 3.3, 1, "Semi-axis x"),
    (BuilderItem.ELLIPSE, "semi_axis_y", (0, 1), 6.6, 1, "Semi-axis y"),
    (BuilderItem.BICONVEX_LENS, "clear_aperture", (0, 1), 19.8, 2, "Clear aperture"),
    (BuilderItem.BICONVEX_LENS, "centre_thickness", (1, 0), 4.0, 2, "Centre thickness"),
    (BuilderItem.CONCAVE_MIRROR, "clear_aperture", (0, 1), 19.8, 2, "Clear aperture"),
    (BuilderItem.CONCAVE_MIRROR, "thickness", (1, 0), 1.1, 2, "Thickness"),
    (BuilderItem.LINE_SOURCE, "length", (0, 1), 19.8, 2, "Length"),
    (BuilderItem.PROBE, "length", (0, 1), 19.8, 2, "Length"),
    (BuilderItem.GAUSSIAN_BEAM, "waist", (0, 1), 3.3, 1, "Waist radius w₀"),
]


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize(("kind", "quantity", "outwards", "default", "rate", "label"), SIZES)
def test_a_size_follows_the_cursor(kind, quantity, outwards, default, rate, label, angle):
    node = item(kind, angle)
    default = size(node, quantity) if quantity in ("centre_thickness", "radius") else default
    assert size(node, quantity) == pytest.approx(default, rel=1e-9)
    sign = {(1, 0): (1, 0.6), (0, 1): (0.6, 1)}[outwards]  # what is across changes nothing

    def pulled(distance, **modifiers):
        shift = tuple(distance * component for component in sign)
        return pull(node, quantity, shift, **modifiers)

    for distance in (0.733, 0.21, 0.0):
        exact = pulled(distance, exact=True)
        assert size(exact.node, quantity) == pytest.approx(default + rate * distance, rel=1e-9)
        placed = pulled(distance)
        # as if it had been typed: a multiple of 0.1 µm, the tidy step
        value = typed(f"{size(placed.node, quantity):.1f}")
        assert getattr(part_of(placed.node), quantity) == value
        assert value == pytest.approx((default + rate * distance) * UM, abs=0.0501 * UM)
        assert placed.text == f"{label} = {value / UM:.10g} µm"
        assert placed.shape_handle is not None and not placed.on_centre_line
        # everything else stays
        same = {quantity: getattr(part_of(node), quantity)}
        part = replace(part_of(placed.node), **same)
        assert part == part_of(node) and placed.node.pose == node.pose
        assert placed.node.name == node.name


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize(("kind", "quantity", "outwards", "default", "rate", "label"), SIZES)
def test_the_handle_stays_under_the_cursor(kind, quantity, outwards, default, rate, label, angle):
    """Also one that floats beside a thin node."""
    node = item(kind, angle)
    for pixel_size in (FAR, NEAR):
        before = handle_of(node, quantity, pixel_size=pixel_size)
        shift = tuple(0.8 * component for component in outwards)
        after = pull(node, quantity, shift, pixel_size, exact=True).shape_handle
        shift_x, shift_y = Pose(0.0, 0.0, angle).to_scene(*shift)
        moved = ((after.x - before.x) / UM, (after.y - before.y) / UM)
        along = moved[0] * shift_x + moved[1] * shift_y
        assert along == pytest.approx(0.8**2, rel=1e-9)
        # its foot is on the node's outline
        if quantity != "waist":
            outline = node_outlines(node, ELEMENT, NEAR, new_project(1800).scene)[0]
            assert outline.lines[0].distance_to(*before.foot) < 0.06 * NEAR


@pytest.mark.parametrize(("kind", "quantity", "outwards", "default", "rate", "label"), SIZES)
def test_a_size_stays_above_zero(kind, quantity, outwards, default, rate, label):
    node = item(kind)
    if quantity == "centre_thickness":
        node = lens(math.inf, math.inf)  # nothing else limits it
    if quantity == "clear_aperture":
        node = lens(math.inf, math.inf, 3.0) if kind is BuilderItem.BICONVEX_LENS else node
    inwards = tuple(-40 * component for component in outwards)
    placed = pull(node, quantity, inwards)
    assert size(placed.node, quantity) == pytest.approx(0.1, rel=1e-12)  # a tidy step
    assert placed.text == f"{label} = 0.1 µm (limit)"
    exact = pull(node, quantity, inwards, exact=True)
    assert getattr(part_of(exact.node), quantity) == NEAR  # a pixel


def test_every_size_of_every_item_has_a_handle():
    expected = {}
    for kind, quantity, *_ in SIZES:
        expected.setdefault(kind, set()).add(quantity)
    expected[BuilderItem.BICONVEX_LENS] |= {"radius_1", "radius_2"}
    expected[BuilderItem.CONCAVE_MIRROR] |= {"radius"}
    expected[BuilderItem.POLYGON] = {"vertices"}
    expected[BuilderItem.DIFFRACTION_GRATING] = {"slit_count", "thickness"}
    expected[BuilderItem.POINT_SOURCE] = expected[BuilderItem.OPTICAL_AXIS] = set()
    for kind in BuilderItem:
        like = kind
        if kind.endswith("Lens"):
            like = BuilderItem.BICONVEX_LENS
        elif kind.endswith("Mirror"):
            like = BuilderItem.CONCAVE_MIRROR
        for pixel_size in (FAR, NEAR):
            found = shown_handles(item(kind), pixel_size)
            assert {handle.quantity for handle in found} == expected[like], kind
            assert len(found) == (3 if kind is BuilderItem.POLYGON else len(expected[like]))


# ============================================
# THE SLITS OF A DIFFRACTION GRATING
# ============================================


@pytest.mark.parametrize("angle", ANGLES)
def test_the_height_of_a_grating_changes_by_whole_slits(angle):
    """Its middle stays, so a slit more at the top handle is half a spacing. Alt changes nothing."""
    node = item(BuilderItem.DIFFRACTION_GRATING, angle)
    assert node.geometry.spacing == 0.8e-6 and node.geometry.slit_count == 24
    for distance, slits in ((0.0, 24), (0.19, 24), (0.21, 25), (0.79, 26), (-0.41, 23), (4, 34)):
        for exact in (False, True):
            placed = pull(node, "slit_count", (0.3, distance), exact=exact)
            expected = replace(node.geometry, slit_count=slits)
            assert placed.node == replace(node, geometry=expected)
            height = slits * 0.8 + 0.4  # [µm]
            assert placed.text == f"Number of slits = {slits}, {height:.10g} µm high"
            assert placed.shape_handle.quantity == "slit_count"


def test_a_grating_has_between_one_and_2000_slits():
    node = item(BuilderItem.DIFFRACTION_GRATING)
    few, many = (pull(node, "slit_count", (0, distance)) for distance in (-50, 5000))
    assert few.node.geometry.slit_count == 1 and few.text.endswith("1.2 µm high (limit)")
    assert many.node.geometry.slit_count == 2000 and many.text.endswith("(limit)")


def test_the_thickness_of_a_grating_keeps_its_slits():
    node = item(BuilderItem.DIFFRACTION_GRATING)
    placed = pull(node, "thickness", (0.52, 0))
    assert placed.node.geometry == replace(node.geometry, thickness=1.6e-6)  # 0.55 + 2 × 0.52
    assert placed.text == "Thickness = 1.6 µm"


# ============================================
# RADII
# ============================================


def bent(node, quantity, shift, **options):
    placed = pull(node, quantity, (shift, 3.0), **options)
    return getattr(placed.node, quantity) / UM, placed


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("kind", ["front", "rear", "mirror"])
def test_bending_a_surface_through_flat(kind, angle):
    """From convex to concave. The new surface goes through the handle, which has moved with the
    cursor, and through the vertex, which hasn't: that is a circle through three points."""
    if kind == "mirror":
        node = CurvedMirror(
            pose=Pose(X, Y, angle), radius=30 * UM, clear_aperture=20 * UM, thickness=2 * UM
        )
        quantity, vertex_x, start = "radius", -1.0, 30.0
    elif kind == "front":
        node = lens(30.0, 40.0, 12.0, angle=angle)
        quantity, vertex_x, start = "radius_1", -6.0, 30.0
    else:
        node = lens(-30.0, 30.0, 12.0, angle=angle)
        quantity, vertex_x, start = "radius_2", 6.0, 30.0
    handle = handle_of(node, quantity)
    x, y = (value / UM for value in node.pose.to_local(handle.x, handle.y))
    assert abs(y) == pytest.approx(7.0)  # [µm] 0.7 of half the aperture
    sag = start - math.sqrt(start**2 - y**2)
    assert x - vertex_x == pytest.approx(sag, rel=1e-9)

    curvatures = []
    for step in range(33):
        shift = -step / 32 * 2 * sag  # [µm] to the mirror image
        radius, placed = bent(node, quantity, shift, exact=True)
        new_x = x + shift
        if step == 16:
            assert radius == math.inf and placed.text.endswith("= ∞ (flat)")
        else:
            # the centre (vertex_x + R, 0) is as far from the vertex as from the handle
            assert abs(radius) == pytest.approx(math.hypot(new_x - vertex_x - radius, y), rel=1e-9)
        curvatures.append(1 / radius)
        assert replace(placed.node, **{quantity: getattr(node, quantity)}) == node
    assert curvatures[0] == pytest.approx(1 / start) and curvatures[-1] == pytest.approx(-1 / start)
    steps = np.diff(curvatures)
    assert np.all(steps < 0) and steps.min() / steps.max() < 1.1  # evenly, without a jump


@pytest.mark.parametrize("conic", [-1.0, -2.25, -6.0, -0.5, 0.8])
@pytest.mark.parametrize("kind", ["front", "rear", "mirror"])
def test_bending_a_conic_surface_keeps_its_conic_constant(kind, conic):
    """The new surface h² = 2 R s − (1 + K) s² goes through the handle, which has moved with the
    cursor."""
    if kind == "mirror":
        node = CurvedMirror(
            pose=Pose(X, Y, 0.7),
            radius=30 * UM,
            conic=conic,
            clear_aperture=20 * UM,
            thickness=2 * UM,
        )
        quantity, vertex_x = "radius", -1.0
    elif kind == "front":  # the other surface has another conic constant
        node = lens(30.0, 40.0, 12.0, angle=0.7, conic_1=conic, conic_2=0.3)
        quantity, vertex_x = "radius_1", -6.0
    else:
        node = lens(-30.0, 30.0, 12.0, angle=0.7, conic_1=0.3, conic_2=conic)
        quantity, vertex_x = "radius_2", 6.0
    handle = handle_of(node, quantity)
    x, y = (value / UM for value in node.pose.to_local(handle.x, handle.y))
    sag = x - vertex_x
    assert abs(y) == pytest.approx(7.0)
    assert 60 * sag - (1 + conic) * sag**2 == pytest.approx(49.0)  # it is on the surface
    for shift in (0.6, 0.1, -0.7, -1.3, -2.1):  # [µm], through flat
        radius, placed = bent(node, quantity, shift, exact=True)
        new = sag + shift
        assert 2 * radius * new - (1 + conic) * new**2 == pytest.approx(49.0)
        assert "(limit)" not in placed.text
        assert replace(placed.node, **{quantity: getattr(node, quantity)}) == node
        # rounded, it stays below the cursor within half a pixel, or half a tidy step of the radius
        rounded, placed = bent(node, quantity, shift)
        follows = placed.shape_handle
        local_x, _ = (value / UM for value in node.pose.to_local(follows.x, follows.y))
        assert abs(local_x - vertex_x - new) < max(0.55 * NEAR / UM, 0.06 * new**2 * 2 / 49)
        assert abs(rounded - radius) < 0.051 * max(abs(radius), 1.0)


@pytest.mark.parametrize("pixel_size", [FAR, NEAR])
def test_flat_attracts_from_a_few_pixels_away(pixel_size):
    node = lens(math.inf, math.inf)
    for quantity in ("radius_1", "radius_2"):
        for pixels in (-2.9, 0.0, 1.0, 2.9):
            shift = pixels * pixel_size / UM
            radius, placed = bent(node, quantity, shift, pixel_size=pixel_size)
            assert radius == math.inf and "(limit)" not in placed.text
            radius, _ = bent(node, quantity, shift, pixel_size=pixel_size, exact=True)
            # R = (s² + h²) / 2s
            expected = (shift**2 + 49) / (2 * shift) if pixels else math.inf
            assert radius == pytest.approx(expected, rel=1e-9)
        for pixels in (-3.5, 3.5):
            radius, _ = bent(node, quantity, pixels * pixel_size / UM, pixel_size=pixel_size)
            assert math.isfinite(radius) and math.copysign(1, radius) == math.copysign(1, pixels)


def test_a_radius_is_as_round_as_the_zoom_allows():
    """The rounding moves the surface by less than half a pixel, at its handle."""
    node = lens(math.inf, math.inf)
    for pixel_size in (FAR, NEAR, 0.5e-9):
        for shift in (0.2, 0.35, 0.72, 1.1, 1.71):  # [µm]
            true, _ = bent(node, "radius_1", shift, pixel_size=pixel_size, exact=True)
            radius, placed = bent(node, "radius_1", shift, pixel_size=pixel_size)
            sag = radius - math.sqrt(radius**2 - 49)
            assert abs(sag - shift) <= max(0.55 * pixel_size / UM, 0.05 * 2 * shift**2 / 49)
            assert abs(true - radius) <= max(0.05 * true, 0.05)
            # not more digits than a typed number
            assert placed.node.radius_1 == float(f"{radius:.1f}e-6")
    # 1 px from flat to R = 122.6 µm is 2 px: round numbers all the way
    values = {
        round(bent(node, "radius_1", 0.2 + 0.01 * i, pixel_size=FAR)[0], 6) for i in range(60)
    }
    assert values <= {5.0 * i for i in range(40)} | {2.0 * i for i in range(40)}
    assert [round_number_below(value) for value in (1.0, 1.99, 2.0, 4.9, 7e-7, 0.03)] == (
        [1.0, 1.0, 2.0, 2.0, 5e-7, 0.02]
    )


# ============================================
# LIMITS
# ============================================


def test_a_surface_can_be_bent_to_a_half_circle():
    node = lens(100.0, -100.0, 40.0)
    for quantity, shift in (("radius_1", 1), ("radius_2", -1), ("radius_1", -1)):
        thick = node if shift * (1 if quantity == "radius_1" else -1) > 0 else lens(-90, 90, 40)
        for far in (3, 6, 8, 50, 1e6):
            radius, placed = bent(thick, quantity, shift * far)
            assert radius == pytest.approx(shift * 10.0, rel=1e-12)
            assert placed.text.endswith("(limit)")


def test_a_conic_surface_can_be_bent_as_far_as_its_curve_goes():
    """An ellipse spans the aperture of 20 µm down to |R| = √(1 + K) · 10 µm. A parabola and a
    hyperbola end nowhere, and stop at the smallest size, a tidy step."""
    for conic, smallest in ((3.0, 20.0), (0.44, 12.0), (-0.75, 5.0), (-1.0, 0.1), (-2.0, 0.1)):
        for sign in (1, -1):
            node = lens(100.0, 100.0, 9000.0, conic_1=conic, conic_2=conic)
            if smallest == 0.1:
                node = replace(node, clear_aperture=typed(20))
            for quantity in ("radius_1", "radius_2"):
                for far in (800, 1e6):
                    radius, placed = bent(node, quantity, sign * far)
                    assert radius == pytest.approx(sign * smallest, rel=1e-9), (conic, far)
                    assert placed.text.endswith("(limit)")
    # like a circle, it follows the cursor back from there without a jump
    node = lens(100.0, math.inf, 40.0, conic_1=-0.75)
    radii = [
        bent(node, "radius_1", shift, exact=True)[0] for shift in np.arange(0, 60, 0.25).tolist()
    ]
    assert all(later <= earlier + 1e-9 for earlier, later in zip(radii, radii[1:], strict=False))
    assert radii[-1] == pytest.approx(5.0, rel=1e-9)


@pytest.mark.parametrize("conic", [0.0, 0.7, -0.4])
def test_a_surface_that_is_bent_to_its_limit_can_be_dragged_again(conic):
    """There, rounding could make the present radius too small for the aperture, also of a half
    circle."""
    generator = np.random.default_rng(5)
    for _ in range(60):
        aperture = float(generator.uniform(3, 30))
        thick = lens(400.0, math.inf, 90.0, aperture, conic_1=conic)
        node = bent(thick, "radius_1", 500.0, exact=True)[1].node
        limit = math.sqrt(1 + conic) * aperture / 2
        assert node.radius_1 / UM == pytest.approx(limit, rel=1e-9)
        for shift in (0.0, 1e-9, 0.3, 40.0):
            for exact in (False, True):
                again, _ = bent(node, "radius_1", shift, exact=exact)
                assert again == pytest.approx(limit, abs=0.11)


def test_surfaces_do_not_cross():
    """20 µm aperture and 3 µm thick: the front surface may reach a sag of 3 µm at the rim, where
    R = (3² + 10²) / 6 = 18.17 µm."""
    node = lens(100.0, math.inf, 3.0)
    limit = (9 + 100) / 6
    for shift in (1.5, 2.0, 60.0):
        exact, placed = bent(node, "radius_1", shift, exact=True)
        assert exact == pytest.approx(limit, rel=1e-9) and placed.text.endswith("(limit)")
        rounded, _ = bent(node, "radius_1", shift)
        assert limit <= rounded <= limit + 0.2
    # the other way: thinner than the sag of both surfaces together
    curved = lens(20.0, -20.0, 6.0)
    sags = 2 * (20 - math.sqrt(300))
    placed = pull(curved, "centre_thickness", (-9, 0), exact=True)
    assert size(placed.node, "centre_thickness") == pytest.approx(sags, rel=1e-9)
    rounded = size(pull(curved, "centre_thickness", (-9, 0)).node, "centre_thickness")
    assert rounded == pytest.approx(5.4, rel=1e-12)  # sags = 5.36
    # both surfaces hollow to the same side: the limit is on the far side of flat
    meniscus = lens(-20.0, -20.0, 1.0)
    rear_sag = -(20 - math.sqrt(300))
    radius, _ = bent(meniscus, "radius_1", 5.0, exact=True)
    sag = 1.0 + rear_sag  # [µm] at the rim
    assert radius == pytest.approx((sag**2 + 100) / (2 * sag), rel=1e-9)


def test_the_aperture_ends_where_the_surfaces_do():
    node = lens(20.0, -20.0, 60.0)
    for shift in (11, 200):
        placed = pull(node, "clear_aperture", (0, shift))
        assert size(placed.node, "clear_aperture") == pytest.approx(40.0, rel=1e-12)
        assert placed.text == "Clear aperture = 40 µm (limit)"
    thin = pull(lens(20.0, -20.0, 6.0), "clear_aperture", (0, 200), exact=True).node
    assert thin.edge_thickness == pytest.approx(0.0, abs=1e-12)
    mirror = CurvedMirror(
        pose=Pose(X, Y), radius=typed(-30), clear_aperture=typed(20), thickness=typed(2)
    )
    placed = pull(mirror, "clear_aperture", (0, 200))
    assert size(placed.node, "clear_aperture") == pytest.approx(60.0, rel=1e-12)


@pytest.mark.parametrize("exact", [False, True])
def test_coming_back_from_beyond_a_limit_is_as_if_one_had_not_been_there(exact):
    for node, quantity, far, back in (
        (lens(), "radius_1", (90, 0), (-0.4, 0.2)),
        (lens(), "centre_thickness", (-90, 0), (0.7, 0.2)),
        (lens(), "clear_aperture", (3, 90), (0.1, -1.3)),
        (item(BuilderItem.LINE_SOURCE, 0.7), "length", (0, -90), (0.1, 0.8)),
        (item(BuilderItem.POLYGON, 0.7), "vertices", (3, -80), (0.4, 0.8)),
    ):
        project = project_with(node)
        handle = handle_of(node, quantity)
        turn = Pose(0.0, 0.0, node.pose.angle)
        points = []
        for shift in (far, back):
            shift_x, shift_y = turn.to_scene(*(value * UM for value in shift))
            points.append((handle.x + shift_x, handle.y + shift_y))
        drag = NodeDrag(project, path_in(project), handle, handle.x, handle.y)
        straight_there = drag.placed_at(*points[1], NEAR, exact=exact)
        drag.placed_at(*points[0], NEAR, exact=exact)
        assert drag.placed_at(*points[1], NEAR, exact=exact) == straight_there


@pytest.mark.parametrize("seed", range(8))
def test_no_drag_of_any_handle_can_fail(seed):
    """Anywhere, at any zoom and with any modifier key: always a valid node with the same Pose."""
    chance = random.Random(seed)
    kinds = [kind for kind in BuilderItem if kind is not BuilderItem.POINT_SOURCE]
    for _ in range(60):
        node = item(chance.choice(kinds), chance.uniform(-3, 3))
        pixel_size = 10 ** chance.uniform(-9.5, -7)
        project = project_with(node)
        path = path_in(project)
        for _ in range(4):  # one drag after the other
            shapes = handles(project, path, EVERYTHING, pixel_size)[1]
            if not shapes:
                break
            handle = chance.choice(shapes)
            reach = 10 ** chance.uniform(-8, -4)  # [m]
            drag = NodeDrag(project, path, handle, handle.x, handle.y)
            placed = drag.placed_at(
                handle.x + chance.uniform(-reach, reach),
                handle.y + chance.uniform(-reach, reach),
                pixel_size,
                straight=chance.random() < 0.3,
                exact=chance.random() < 0.3,
            )
            assert placed.node.pose == node.pose
            assert placed.shape_handle.quantity == handle.quantity
            project = drag.edit(placed).project
            assert node_at(project, path) == placed.node


# ============================================
# POLYGONS
# ============================================

SQUARE = ((-5, -5), (5, -5), (5, 5), (-5, 5))


@pytest.mark.parametrize("angle", ANGLES)
def test_a_vertex_goes_where_the_cursor_takes_it(angle):
    node = polygon(*SQUARE, angle=angle)
    placed = pull(node, "vertices", (2.04, 1.37), index=2)
    assert placed.node.geometry.vertices[2] == (7e-6, 6.4e-6)
    assert placed.text == "Vertex 3: x = 7 µm, y = 6.4 µm"
    others = [placed.node.geometry.vertices[index] for index in (0, 1, 3)]
    assert others == [node.geometry.vertices[index] for index in (0, 1, 3)]
    exact = pull(node, "vertices", (2.04, 1.37), index=2, exact=True).node.geometry.vertices[2]
    assert exact == pytest.approx((7.04e-6, 6.37e-6), rel=1e-9, abs=0)


def test_shift_keeps_one_coordinate_of_a_vertex():
    node = polygon((-5.03, -5), (5, -5), (5, 5.01), angle=0.7)
    placed = pull(node, "vertices", (2.04, 1.37), index=2, straight=True)
    assert placed.node.geometry.vertices[2] == (7e-6, 5.01e-6)
    placed = pull(node, "vertices", (0.3, 1.37), index=0, straight=True)
    assert placed.node.geometry.vertices[0] == (-5.03e-6, -3.6e-6)


def test_the_edges_of_a_polygon_do_not_cross():
    node = polygon(*SQUARE)
    # the upper right corner straight down through the lower edge
    placed = pull(node, "vertices", (0, -30), index=2)
    assert placed.node.geometry.vertices[2] == pytest.approx((5e-6, -4.9e-6), rel=1e-9, abs=0)
    assert placed.text.endswith("(limit)")
    # diagonally onto the opposite corner, and beyond it, where nothing crosses any more
    x, y = pull(node, "vertices", (-10, -10), index=2).node.geometry.vertices[2]
    assert (x, y) == pytest.approx((-4.9e-6, -4.9e-6), rel=1e-9, abs=0)
    placed = pull(node, "vertices", (-30, -30), index=2)
    assert placed.node.geometry.vertices[2] == (-25e-6, -25e-6) and "limit" not in placed.text
    # onto the next vertex
    x, y = pull(node, "vertices", (0, -10), index=2).node.geometry.vertices[2]
    assert (x, y) == pytest.approx((5e-6, -4.9e-6), rel=1e-9, abs=0)


def test_a_triangle_can_be_turned_inside_out():
    """Nothing crosses there: only the moment in between is impossible."""
    node = polygon((-5, 0), (5, 0), (0, 5))
    assert pull(node, "vertices", (0, -12), index=2).node.geometry.vertices[2] == (0.0, -7e-6)
    x, y = pull(node, "vertices", (0, -5), index=2).node.geometry.vertices[2]
    assert x == 0.0 and y == pytest.approx(0.1e-6, rel=1e-9)


@pytest.mark.parametrize("exact", [False, True])
def test_a_vertex_stops_as_near_to_the_cursor_as_it_can(exact):
    """Compared with a search in small steps along the way, for a star with many edges."""
    star = [
        (radius * math.cos(math.pi * i / 5), radius * math.sin(math.pi * i / 5))
        for i, radius in enumerate([9, 4] * 5)
    ]
    node = polygon(*star)
    vertices = node.geometry.vertices
    chance = random.Random(1)
    limited = 0
    for _ in range(60):
        index = chance.randrange(10)
        shift = (chance.uniform(-15, 15), chance.uniform(-15, 15))

        def is_valid(fraction, index=index, shift=shift):
            x, y = vertices[index]
            point = (x + fraction * shift[0] * UM, y + fraction * shift[1] * UM)
            try:
                Polygon(vertices=(*vertices[:index], point, *vertices[index + 1 :]))
            except ProjectError:
                return False
            return True

        last = next(i for i in range(400, -1, -1) if is_valid(i / 400)) / 400
        placed = pull(node, "vertices", shift, index=index, exact=exact)
        x, y = placed.node.geometry.vertices[index]
        target = [vertices[index][i] / UM + last * shift[i] for i in range(2)]
        tolerance = 0.3 + 1.5 * math.hypot(*shift) / 400  # [µm]
        assert math.dist((x / UM, y / UM), target) < tolerance
        limited += placed.text.endswith("(limit)")
    assert limited > 10


# ============================================
# WHICH ONES ARE SHOWN
# ============================================


@pytest.mark.parametrize("angle", ANGLES)
@pytest.mark.parametrize("kind", BuilderItem)
def test_a_node_can_be_moved_by_its_middle_at_every_zoom(kind, angle):
    """And its handles are apart from each other, and do what they show."""
    node = item(kind, angle)
    project = project_with(node)
    path = path_in(project)
    for pixel_size in np.geomspace(1e-9, 2e-6, 40):
        view = (
            X - 900 * pixel_size,
            Y - 300 * pixel_size,
            X + 900 * pixel_size,
            Y + 300 * pixel_size,
        )
        assert grip_at(project, path, X, Y, view, pixel_size) is Grip.MOVE
        rotation, shapes = handles(project, path, view, pixel_size)
        points = [(handle.x, handle.y) for handle in shapes]
        for handle, point in zip(shapes, points, strict=True):
            assert grip_at(project, path, *point, view, pixel_size) == handle
            assert math.dist(point, (X, Y)) >= 0.999 * CLEAR_CENTRE * pixel_size
        if rotation is not None:
            assert grip_at(project, path, *rotation, view, pixel_size) is Grip.ROTATE
            points.append(rotation)
        for index, point in enumerate(points):
            for other in points[:index]:
                assert math.dist(point, other) >= 0.999 * HANDLE_DISTANCE * pixel_size


def test_a_deep_mirror_can_be_bent_only_when_its_handle_is_clear_of_its_middle():
    """The handle on the front of a Parabolic Mirror passes close by the node's middle, which moves
    the whole node. It waits until the user zooms in, and its other handles don't."""
    node = item(BuilderItem.PARABOLIC_MIRROR)
    handle = handle_of(node, "radius")
    away = math.hypot(handle.x - X, handle.y - Y)  # [m]
    for pixels, shown in ((CLEAR_CENTRE * 0.98, False), (CLEAR_CENTRE * 1.02, True)):
        found = {each.quantity for each in shown_handles(node, away / pixels)}
        assert found == {"clear_aperture", "thickness"} | ({"radius"} if shown else set())


def test_a_small_node_has_no_shape_handles():
    node = BasicShape(
        pose=Pose(X, Y), geometry=Rectangle(width=1 * UM, height=2 * UM), material=GLASS
    )
    assert shown_handles(node, 2 * UM / (0.99 * SMALLEST_NODE)) == ()
    assert len(shown_handles(node, 2 * UM / (1.01 * SMALLEST_NODE))) == 2


def test_a_thin_wall_can_be_made_thicker():
    """The handle for its width floats beside it."""
    wall = BasicShape(
        pose=Pose(X, Y), geometry=Rectangle(width=0.5 * UM, height=20 * UM), material=GLASS
    )
    handle = handle_of(wall, "width", pixel_size=FAR)
    assert handle.x - X == pytest.approx(CLEAR_CENTRE * FAR, rel=1e-9)
    assert handle.foot == pytest.approx((X + 0.25 * UM, Y), rel=1e-9, abs=0)
    assert size(pull(wall, "width", (0.5, 0), FAR).node, "width") == pytest.approx(1.5)


def test_a_handle_changes_sides_where_its_first_place_is_out_of_view():
    node = item(BuilderItem.RECTANGLE)  # 6.6 × 19.8 µm
    view = (X - 10 * UM, Y - 12 * UM, X + 2 * UM, Y + 8 * UM)
    found = {handle.quantity: handle for handle in shown_handles(node, NEAR, view)}
    assert found["width"].x == pytest.approx(X - 3.3 * UM, rel=1e-9)
    assert found["height"].y == pytest.approx(Y - 9.9 * UM, rel=1e-9)
    project = project_with(node)
    for quantity, shift, expected in (("width", (-1, 0), 8.6), ("height", (0, -1), 21.8)):
        handle = found[quantity]
        drag = NodeDrag(project, ELEMENT, handle, handle.x, handle.y)
        placed = drag.placed_at(handle.x + shift[0] * UM, handle.y + shift[1] * UM, NEAR)
        assert size(placed.node, quantity) == pytest.approx(expected)
        assert placed.shape_handle.x == pytest.approx(handle.x + shift[0] * UM, rel=1e-9)
    nothing = (X + 20 * UM, Y, X + 30 * UM, Y + 5 * UM)
    assert shown_handles(node, NEAR, nothing) == ()


def test_no_point_belongs_to_two_handles():
    node = item(BuilderItem.BICONVEX_LENS)
    project = project_with(node)
    rotation, shapes = handles(project, ELEMENT, EVERYTHING, FAR)
    top = next(handle for handle in shapes if handle.quantity == "clear_aperture")
    assert (rotation[1] - top.y) / FAR == pytest.approx(24.0, abs=0.1)  # [px]
    grips = [
        grip_at(project, ELEMENT, top.x, top.y + pixel * FAR, EVERYTHING, FAR)
        for pixel in range(25)
    ]
    assert grips[:8] == [top] * 8 and grips[13:] == [Grip.ROTATE] * 12
    assert grips[9:12] == [None] * 3  # between them


def test_an_axis_and_the_scene_have_no_shape_handles():
    project = project_with(axis_with(item(BuilderItem.RECTANGLE)))
    for path in (ELEMENT, NodePath(NodeGroup.SCENE), None):
        assert handles(project, path, EVERYTHING, NEAR)[1] == ()


# ============================================
# ON AN OPTICAL AXIS
# ============================================


def axis_with(*nodes, angle=0.0, enabled=True):
    """An axis that begins at (20, 16.5) µm, with elements 5 µm apart."""
    entries = tuple(AxisEntry(gap=5e-6, element=replace(node, pose=None)) for node in nodes)
    return OpticalAxis(pose=Pose(20 * UM, Y, angle), entries=entries, enabled=enabled)


ON_AN_AXIS = [
    size
    for size in SIZES
    if size[0] not in (BuilderItem.LINE_SOURCE, BuilderItem.GAUSSIAN_BEAM, BuilderItem.PROBE)
]


@pytest.mark.parametrize("angle", [0.0, math.radians(30), -2.5])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(("kind", "quantity", "outwards", "default", "rate", "label"), ON_AN_AXIS)
def test_a_size_on_an_axis_leaves_the_front_and_pushes_those_behind(
    kind, quantity, outwards, default, rate, label, enabled, angle
):
    node = item(kind)
    follower = replace(item(BuilderItem.RECTANGLE), name="Follower")
    axis = axis_with(follower, node, follower, follower, angle=angle, enabled=enabled)
    project, path = project_with(axis), replace(ELEMENT, attached_index=1)
    found = handles(project, path, EVERYTHING, NEAR)
    assert found[0] is None  # no rotation handle
    (handle,) = [each for each in found[1] if each.quantity == quantity]
    along, across = (component * 0.8 * UM for component in outwards)
    shift_x, shift_y = replace(axis.pose, x=0.0, y=0.0).to_scene(along, across)
    drag = NodeDrag(project, path, handle, handle.x, handle.y)
    placed = drag.placed_at(handle.x + shift_x, handle.y + shift_y, NEAR)

    growth = rate / 2 if outwards == (1, 0) else rate  # [-] at the rear only
    assert size(placed.node, quantity) == pytest.approx(size(node, quantity) + 0.8 * growth)
    assert placed.text.startswith(label) and placed.guide_axis is not None
    # the handle goes as far as the cursor (the rim of a mirror also moves along the axis)
    moved = (placed.shape_handle.x - handle.x, placed.shape_handle.y - handle.y)  # [m]
    moved = replace(axis.pose, x=0.0, y=0.0).to_local(*moved)[outwards.index(1)]
    assert moved == pytest.approx(0.8 * UM, rel=0, abs=1e-12)
    edit = drag.edit(placed)
    assert edit.selection == path and edit.label == f"Change {label} of {node.name}"
    old, new = axis.placed_elements(), node_at(edit.project, ELEMENT).placed_elements()
    assert new[1] == placed.node
    assert [entry.gap for entry in node_at(edit.project, ELEMENT).entries] == [5e-6] * 4
    thicker = 0.8 * UM if outwards == (1, 0) else 0.0
    for index, moved in ((0, 0.0), (1, thicker / 2), (2, thicker), (3, thicker)):
        x, y = axis.pose.to_scene(moved, 0.0)
        expected = (old[index].pose.x + x - axis.pose.x, old[index].pose.y + y - axis.pose.y)
        pose = new[index].pose
        assert (pose.x, pose.y) == pytest.approx(expected, rel=0, abs=1e-12)
    assert placed.others == (new[2:] if thicker else ())


def test_a_limit_and_a_vertex_on_an_axis():
    prism = item(BuilderItem.POLYGON)
    project = project_with(axis_with(item(BuilderItem.BICONVEX_LENS), prism))
    lens_path, prism_path = (replace(ELEMENT, attached_index=index) for index in (0, 1))

    def pulled(path, quantity, index, shift):
        found = handles(project, path, EVERYTHING, NEAR)[1]
        handle = next(each for each in found if (each.quantity, each.place) == (quantity, index))
        drag = NodeDrag(project, path, handle, handle.x, handle.y)
        placed = drag.placed_at(handle.x + shift * UM, handle.y, NEAR)
        return handle, placed

    _, thin = pulled(lens_path, "centre_thickness", 0, -50)
    assert thin.text.endswith("(limit)") and len(thin.others) == 1
    x_min = min(x for x, _ in prism.geometry.vertices)  # [m]
    front = 20 * UM + 5e-6 + node_at(project, lens_path).centre_thickness + 5e-6  # [m]
    for index, shift in ((0, -1), (0, 1), (1, 2)):  # the front left one and the right one
        handle, placed = pulled(prism_path, "vertices", index, shift)
        vertices = placed.node.geometry.vertices
        assert vertices[index][0] == pytest.approx(prism.geometry.vertices[index][0] + shift * UM)
        new_front = placed.node.pose.x + min(x for x, _ in vertices)
        assert new_front == pytest.approx(front, rel=0, abs=1e-12)
        assert placed.shape_handle.x == pytest.approx(placed.node.pose.x + vertices[index][0])
    assert x_min < 0


# ============================================
# THE EDIT
# ============================================


@pytest.mark.parametrize(
    ("kind", "quantity", "label"),
    [
        (BuilderItem.BICONVEX_LENS, "radius_1", "Change Front radius R₁ of Lens 1"),
        (BuilderItem.CIRCLE, "radius", "Change Radius of Circle 1"),
        (BuilderItem.POLYGON, "vertices", "Change Vertices of Polygon 1"),
        (BuilderItem.GAUSSIAN_BEAM, "waist", "Change Waist radius w₀ of Gaussian Beam 1"),
    ],
)
def test_the_edit_changes_the_size_and_nothing_else(kind, quantity, label):
    node = item(kind)
    project = project_with(node)
    path, handle = path_in(project), handle_of(node, quantity)
    drag = NodeDrag(project, path, handle, handle.x, handle.y)
    placed = drag.placed_at(handle.x + 0.7 * UM, handle.y + 0.7 * UM, NEAR)
    edit = drag.edit(placed)
    assert edit.label == label and edit.selection == path
    assert node_at(edit.project, path) == placed.node != node
    assert edit.project.scene.cell_size == project.scene.cell_size
    undone = replace(edit.project, scene=replace(edit.project.scene, **{path.group: (node,)}))
    assert undone == project


def test_a_source_keeps_everything_else():
    beam = replace(
        item(BuilderItem.GAUSSIAN_BEAM), shape=GaussianBeam(waist=3 * UM, focus_distance=20 * UM)
    )
    shape = pull(beam, "waist", (0, 1)).node.shape
    assert shape == GaussianBeam(waist=4e-6, focus_distance=20 * UM)
    line = pull(item(BuilderItem.LINE_SOURCE), "length", (0, 1)).node.shape
    assert line == LineSource(length=21.8e-6, one_sided=True)


def test_a_shape_handle_is_told_apart_from_the_other_grips():
    project = project_with(item(BuilderItem.CIRCLE))
    (handle,) = handles(project, ELEMENT, EVERYTHING, FAR)[1]
    assert isinstance(grip_at(project, ELEMENT, handle.x, handle.y, EVERYTHING, FAR), ShapeHandle)
