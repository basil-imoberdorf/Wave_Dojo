"""The Focal points of every wavelength in use and the Chromatic shift (SPEC §6, WP4.7): the
values, the small crosshairs, and what the Properties panel says. Without Qt and GPU. That the
crosshairs follow a drag is in ``test_gui_node_dragging.py``."""

import math
from dataclasses import replace

import pytest

from wave_dojo.app import (
    BuilderItem,
    MarkKind,
    NodeGroup,
    NodePath,
    add_node,
    automatic_colour,
    builder_node,
    derived_values,
    lens_system,
    light_foci,
    new_project,
    selected_focal_marks,
    selected_wavelength_marks,
    switch_node,
)
from wave_dojo.model import (
    MATERIAL_LIBRARY,
    SPECTRUM,
    AxisEntry,
    BasicShape,
    CurvedMirror,
    CustomIndexMaterial,
    Lens,
    LibraryMaterial,
    OpticalAxis,
    Pose,
    Rectangle,
    ReflectiveMaterial,
)

DESIGN = 550e-9  # [m]
RED, GREEN, BLUE = 630e-9, 532e-9, 467e-9  # [m]
CROWN = LibraryMaterial(name="N-BK7")
STRONG = CustomIndexMaterial(refractive_index=1.7, abbe_number=10.0)
WITHOUT_DISPERSION = CustomIndexMaterial(refractive_index=1.5)
ELEMENT = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
EXACT = 1e-12  # [m] the acceptance of WP4.7


def lens(material=CROWN, radius_1=30e-6, radius_2=-50e-6, pose=None, **others) -> Lens:
    """Lengths in m."""
    sizes = {"centre_thickness": 5e-6, "clear_aperture": 16e-6} | others
    return Lens(
        name="Lens 1", pose=pose, radius_1=radius_1, radius_2=radius_2, material=material, **sizes
    )


def project_with(node, *emitted):
    """99 × 33 µm, with a beam for each of these: a wavelength [m], None or SPECTRUM."""
    project = add_node(new_project(1800), node).project
    for wavelength in emitted:
        beam = builder_node(BuilderItem.GAUSSIAN_BEAM, project.scene, 5e-6, 16.5e-6)
        project = add_node(project, replace(beam, wavelength=wavelength)).project
    return project


def free(material=CROWN, angle=0.0, **sizes) -> Lens:
    return lens(material, pose=Pose(30e-6, 16.5e-6, angle), **sizes)


def back_focal_distance(element: Lens, n: float) -> float:
    """[m] behind the rear vertex, by the lensmaker's equation written out."""
    r1, r2, t = element.radius_1, element.radius_2, element.centre_thickness  # [m]
    power = (n - 1) * (1 / r1 - 1 / r2 + (n - 1) * t / (n * r1 * r2))  # [1/m]
    return (1 - (n - 1) * t / (n * r1)) / power


def cauchy(wavelength: float) -> float:
    """n [-] of ``STRONG``, written out: n_D = 1.7 at 550 nm, V = 10."""
    lines = 1 / 486.1327e-9**2 - 1 / 656.2725e-9**2  # [1/m²]
    return 1.7 + 0.7 / (10 * lines) * (1 / wavelength**2 - 1 / DESIGN**2)


# ============================================
# THE VALUES
# ============================================


@pytest.mark.parametrize("material", [CROWN, LibraryMaterial(name="N-SF11"), STRONG])
def test_the_chromatic_shift_is_the_one_calculated_by_hand(material):
    element = free(material)
    foci = light_foci(element, project_with(element, SPECTRUM).scene)
    assert tuple(foci.by_wavelength) == (RED, GREEN, BLUE) and foci.outermost == (RED, BLUE)

    def index(wavelength: float) -> float:
        if isinstance(material, LibraryMaterial):
            return MATERIAL_LIBRARY[material.name].refractive_index(wavelength)
        return cauchy(wavelength)

    turned = lens(material, radius_1=50e-6, radius_2=-30e-6)
    for from_front, as_met in ((True, element), (False, turned)):
        red, blue = (back_focal_distance(as_met, index(one)) for one in (RED, BLUE))  # [m]
        assert red - blue > 0.1e-6  # blue is bent more
        assert foci.shift(from_front) == pytest.approx(red - blue, abs=EXACT)


def test_a_single_lens_on_an_axis_has_the_shift_that_it_has_alone():
    axis = OpticalAxis(pose=Pose(10e-6, 10e-6, 0.3), entries=[AxisEntry(gap=9e-6, element=lens())])
    scene = project_with(axis, SPECTRUM).scene
    alone = light_foci(free(), scene)
    for member in (None, 0):
        for side in (True, False):
            there = light_foci(axis, scene, member).shift(side)
            assert there == pytest.approx(alone.shift(side), abs=EXACT)


def test_cemented_lenses_count_together():
    """An achromat: its crown has more shift alone than both together. Any member gives the same,
    and so does the axis, as there is nothing else on it."""
    flint = lens(LibraryMaterial(name="N-SF11"), radius_1=-30e-6, radius_2=-64e-6)
    crown = lens(radius_1=30e-6, radius_2=-30e-6)
    axis = OpticalAxis(
        pose=Pose(10e-6, 16.5e-6),
        entries=[AxisEntry(gap=9e-6, element=crown), AxisEntry(gap=0.0, element=flint)],
    )
    scene = project_with(axis, SPECTRUM).scene
    foci = [light_foci(axis, scene, member) for member in (None, 0, 1)]
    assert len({one.shift(True) for one in foci}) == 1
    crown_alone = light_foci(replace(crown, pose=Pose(30e-6, 16.5e-6)), scene)
    assert foci[0].shift(True) < 0.25 * crown_alone.shift(True)
    system = lens_system(axis, DESIGN, light=RED)
    (behind, _) = foci[0].by_wavelength[RED]
    assert behind.distance == pytest.approx(system.distance_behind, abs=EXACT)


def test_nothing_without_a_focal_point_at_the_design_wavelength():
    scene = project_with(free(), SPECTRUM).scene
    mirror = CurvedMirror(
        pose=Pose(30e-6, 16.5e-6), radius=-60e-6, thickness=2e-6, clear_aperture=20e-6
    )
    window = free(radius_1=math.inf, radius_2=math.inf)
    empty = OpticalAxis(pose=Pose(0.0, 0.0), entries=[])
    with_a_mirror = OpticalAxis(
        pose=Pose(0.0, 16.5e-6),
        entries=[
            AxisEntry(gap=9e-6, element=lens()),
            AxisEntry(gap=9e-6, element=replace(mirror, pose=None)),
        ],
    )
    for node in (mirror, window, empty, with_a_mirror):
        assert light_foci(node, scene) is None


def telescope() -> OpticalAxis:
    """Two equal Lenses at the distance that makes them afocal at the Design Wavelength."""
    one = lens(STRONG, 40e-6, -40e-6, clear_aperture=10e-6)
    half = back_focal_distance(one, 1.7)  # [m]
    return OpticalAxis(
        pose=Pose(0.0, 16.5e-6),
        entries=[AxisEntry(gap=5e-6, element=one), AxisEntry(gap=2 * half, element=one)],
    )


def test_lenses_that_are_afocal_at_the_design_wavelength_have_no_marks():
    scene = project_with(telescope(), SPECTRUM).scene
    assert light_foci(telescope(), scene) is None
    assert selected_wavelength_marks(scene, ELEMENT) == ()
    first = replace(ELEMENT, attached_index=0)
    assert len(selected_wavelength_marks(scene, first)) == 6  # but a single one has


# ============================================
# THE CROSSHAIRS
# ============================================


@pytest.mark.parametrize("angle", [0.0, 0.4, -2.0])
def test_each_wavelength_has_a_crosshair_at_its_focal_point(angle):
    element = free(STRONG, angle)
    marks = selected_wavelength_marks(project_with(element, SPECTRUM).scene, ELEMENT)
    assert [mark.wavelength for mark in marks] == [RED, RED, GREEN, GREEN, BLUE, BLUE]
    for mark in marks:
        assert mark.colour == automatic_colour(mark.wavelength)
        assert mark.kind is MarkKind.FOCAL_POINT and mark.path == ELEMENT and not mark.label
        x, y = element.pose.to_local(mark.x, mark.y)  # [m]
        as_met = element if x > 0 else lens(STRONG, 50e-6, -30e-6)
        expected = 2.5e-6 + back_focal_distance(as_met, cauchy(mark.wavelength))  # [m]
        assert (abs(x), y) == pytest.approx((expected, 0.0), abs=EXACT)
    assert marks[0].text == "Focal point of Lens 1 for light of 0.63 µm."


def test_a_diverging_lens_has_virtual_ones():
    element = free(radius_1=-30e-6, radius_2=50e-6)
    marks = selected_wavelength_marks(project_with(element, SPECTRUM).scene, ELEMENT)
    assert {mark.kind for mark in marks} == {MarkKind.VIRTUAL_FOCAL_POINT} and len(marks) == 6
    assert marks[0].text.startswith("Virtual focal point of Lens 1 for light of 0.63 µm, which")


def test_only_the_wavelengths_in_use_count():
    """One that isn't the Design Wavelength shows where its light goes, also alone."""

    def shown(*emitted, node=None):
        scene = project_with(node or free(), *emitted).scene
        return [mark.wavelength for mark in selected_wavelength_marks(scene, ELEMENT)]

    assert shown() == shown(None) == shown(DESIGN) == []
    assert shown(RED) == [RED] * 2
    assert shown(None, BLUE) == [DESIGN] * 2 + [BLUE] * 2
    assert shown(SPECTRUM, node=free(WITHOUT_DISPERSION)) == []  # all in the same place
    project = project_with(free(), None, BLUE)
    off = switch_node(project, NodePath(NodeGroup.SOURCES, 1)).project
    assert selected_wavelength_marks(off.scene, ELEMENT) == ()


def test_only_the_selected_node_that_is_on_shows_them():
    project = project_with(free(), SPECTRUM)
    for path in (None, NodePath(NodeGroup.SCENE), NodePath(NodeGroup.SOURCES, 0)):
        assert selected_wavelength_marks(project.scene, path) == ()
    off = switch_node(project, ELEMENT).project
    assert selected_wavelength_marks(off.scene, ELEMENT) == ()


def test_a_flat_mirror_reflects_them_as_the_others():
    """At 45° behind the Lens, so that the light goes straight up or down from there."""
    project = project_with(free(STRONG), SPECTRUM)
    mirror = BasicShape(
        name="Rectangle 1",
        pose=Pose(45e-6, 16.5e-6, math.pi / 4),
        geometry=Rectangle(width=1e-6, height=16e-6),
        material=ReflectiveMaterial(),
    )
    scene = add_node(project, mirror).project.scene
    straight = selected_wavelength_marks(project.scene, ELEMENT)
    turned = selected_wavelength_marks(scene, ELEMENT)
    for before, after in zip(straight, turned, strict=True):
        if before.x < 30e-6:
            assert after == before
            continue
        surface = 45e-6 - 0.5e-6 * math.sqrt(2)  # [m] where the axis meets its front
        assert after.x == pytest.approx(surface, abs=EXACT)
        assert abs(after.y - 16.5e-6) == pytest.approx(before.x - surface, abs=EXACT)
        assert "for light of" in after.text and "reflected by Rectangle 1" in after.text


def test_the_marks_of_the_design_wavelength_stay_as_they_were():
    axis = OpticalAxis(pose=Pose(10e-6, 10e-6), entries=[AxisEntry(gap=9e-6, element=lens())])
    white, plain = (project_with(axis, light).scene for light in (SPECTRUM, None))
    assert selected_focal_marks(white, ELEMENT) == selected_focal_marks(plain, ELEMENT)


# ============================================
# THE PROPERTIES PANEL
# ============================================


def shifts(node, *emitted, path=ELEMENT) -> dict[str, str]:
    values = derived_values(project_with(node, *emitted), path, "").values
    return {value.label: value.text for value in values if value.label.startswith("Chromatic")}


def test_the_panel_gives_the_chromatic_shift():
    there = shifts(free(), SPECTRUM)
    foci = light_foci(free(), project_with(free(), SPECTRUM).scene)
    for from_front, side in ((True, "front"), (False, "rear")):
        text = there[f"Chromatic shift, light from the {side}"]
        assert float(text.removesuffix(" µm")) * 1e-6 == pytest.approx(
            foci.shift(from_front), rel=1e-3
        )
    symmetric = free(radius_1=40e-6, radius_2=-40e-6)
    assert list(shifts(symmetric, SPECTRUM)) == ["Chromatic shift"]  # the same for both sides
    axis = OpticalAxis(pose=Pose(0.0, 0.0), entries=[AxisEntry(gap=9e-6, element=lens())])
    assert shifts(axis, SPECTRUM) == there
    assert shifts(axis, SPECTRUM, path=replace(ELEMENT, attached_index=0)) == there


def test_the_panel_says_nothing_or_none_where_there_is_no_shift():
    assert shifts(free()) == shifts(free(), None) == shifts(free(), RED) == {}
    assert shifts(telescope(), SPECTRUM) == {}
    assert shifts(free(radius_1=math.inf, radius_2=math.inf), SPECTRUM) == {}
    assert shifts(free(WITHOUT_DISPERSION), SPECTRUM) == {
        "Chromatic shift": "none, n is the same for every wavelength"
    }
