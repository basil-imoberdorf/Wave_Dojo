"""The orders of a Diffraction grating (SPEC §6, WP4.2): their angles, the rays that show them, and
what the Properties panel says. Without Qt. That the light really goes there is V7, in
``test_solver_validation.py``.
"""

import math
from dataclasses import replace

import pytest

from wave_dojo.app import (
    BuilderItem,
    Grip,
    NodeDrag,
    NodeGroup,
    NodePath,
    add_node,
    automatic_colour,
    builder_node,
    derived_values,
    new_project,
    order_rays,
    selected_order_rays,
    switch_node,
)
from wave_dojo.app.diffraction_orders import MOST_ORDERS, highest_order, order_angle
from wave_dojo.model import (
    SPECTRUM,
    AxisEntry,
    CustomIndexMaterial,
    OpticalAxis,
    Pose,
    ReflectiveMaterial,
)

WAVELENGTH = 550e-9  # [m]
RED, GREEN, BLUE = 630e-9, 532e-9, 467e-9  # [m]
GRATING = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
GLASS = CustomIndexMaterial(refractive_index=1.5)
EVERYWHERE = 1e-9  # [m] how exactly a ray has to end on the border


def grating(x=30e-6, y=16.5e-6, angle=0.0, material=None, **sizes):
    """The one from the Builder, with other sizes."""
    node = builder_node(BuilderItem.DIFFRACTION_GRATING, new_project(1800).scene, x, y)
    return replace(
        node,
        pose=Pose(x, y, angle),
        geometry=replace(node.geometry, **sizes),
        material=material or ReflectiveMaterial(),
    )


def project_with(node):
    """99 × 33 µm."""
    return add_node(new_project(1800), node).project


def rays_of(node):
    return selected_order_rays(project_with(node).scene, GRATING)


# ============================================
# ANGLES
# ============================================


@pytest.mark.parametrize(
    ("spacing", "highest"), [(0.3, 0), (0.55, 0), (0.56, 1), (1.1, 1), (1.11, 2), (5.6, 10)]
)
def test_only_orders_with_a_direction_exist(spacing, highest):
    """|m| λ < d. At |m| λ = d an order would run along the grating."""
    assert highest_order(spacing * 1e-6, WAVELENGTH) == highest
    for order in range(-highest, highest + 1):
        angle = order_angle(order, spacing * 1e-6, WAVELENGTH)  # [rad]
        assert math.sin(angle) == pytest.approx(order * 0.55 / spacing) and abs(angle) < math.pi / 2


# ============================================
# RAYS
# ============================================


@pytest.mark.parametrize("angle", [0.0, 0.4, math.pi / 2, -2.0])
@pytest.mark.parametrize("material", [ReflectiveMaterial(), GLASS])
def test_a_ray_goes_from_the_middle_to_the_border_in_the_direction_of_its_order(angle, material):
    node = grating(angle=angle, material=material)
    rays = rays_of(node)
    kinds = [(ray.is_reflected, ray.order) for ray in rays]
    behind = [(False, -1), (False, 0), (False, 1)]
    in_front = [(True, -1), (True, 0), (True, 1)]
    assert kinds == behind + (in_front if material is not GLASS else [])
    for ray in rays:
        assert ray.start == (30e-6, 16.5e-6)
        x, y = ray.end
        on_a_border = min(abs(x), abs(x - 99e-6), abs(y), abs(y - 33e-6))  # [m]
        assert on_a_border < EVERYWHERE
        assert -EVERYWHERE < x < 99e-6 + EVERYWHERE and -EVERYWHERE < y < 33e-6 + EVERYWHERE
        local_x, local_y = node.pose.to_local(x, y)  # [m]
        assert (local_x < 0) is ray.is_reflected
        # the grating's equation, and the same side of the axis in front and behind
        sine = local_y / math.hypot(local_x, local_y)  # [-]
        assert sine == pytest.approx(ray.order * 0.55 / 0.8, abs=1e-12)


def test_what_a_ray_means():
    texts = {(ray.is_reflected, ray.order): ray.text for ray in rays_of(grating())}
    assert texts[False, 1] == (
        "Order +1 of Diffraction Grating 1: light of 0.55 µm that arrives along its axis goes on "
        "at 43.4° to the axis."
    )
    assert "Order −1 " in texts[True, -1] and "is sent back at −43.4°" in texts[True, -1]


def test_the_wavelength_is_the_design_wavelength():
    project = project_with(grating())
    scene = replace(project.scene, design_wavelength=0.4e-6)
    (ray,) = (
        each
        for each in selected_order_rays(scene, GRATING)
        if each.order == 1 and each.end[0] > 3e-5
    )
    assert ray.angle == pytest.approx(math.radians(30))


def test_a_coarse_grating_shows_the_first_orders_only():
    rays = rays_of(grating(spacing=20e-6, slit_width=10e-6, slit_count=1, material=GLASS))
    assert [ray.order for ray in rays] == list(range(-MOST_ORDERS, MOST_ORDERS + 1))


def test_rays_of_a_grating_beside_the_scene():
    """Only those that cross the Scene are drawn."""
    outside = grating(x=-10e-6)
    assert {(ray.is_reflected, ray.order) for ray in rays_of(outside)} >= {(False, 0), (False, 1)}
    assert not any(ray.is_reflected for ray in rays_of(outside))
    assert rays_of(grating(y=-100e-6)) == ()


def test_a_grating_on_an_optical_axis_has_rays_where_it_is():
    attached = replace(grating(), pose=None)
    axis = OpticalAxis(pose=Pose(10e-6, 5e-6, 0.2), entries=[AxisEntry(gap=8e-6, element=attached)])
    scene = project_with(axis).scene
    path = replace(GRATING, attached_index=0)
    rays = selected_order_rays(scene, path)
    placed = axis.placed_elements()[0]
    assert len(rays) == 6 and {ray.path for ray in rays} == {path}
    assert rays == order_rays(placed, path, scene)
    assert rays[1].start == pytest.approx((placed.pose.x, placed.pose.y))
    assert selected_order_rays(scene, GRATING) == ()  # the axis itself


def test_a_dragged_grating_takes_its_rays_along():
    """Free, and along an Optical Axis, which gives it its Pose."""
    attached = replace(grating(), pose=None)
    axis = OpticalAxis(pose=Pose(10e-6, 5e-6, 0.2), entries=[AxisEntry(gap=8e-6, element=attached)])
    for node, path in ((grating(), GRATING), (axis, replace(GRATING, attached_index=0))):
        project = project_with(node)
        rays = selected_order_rays(project.scene, path)
        x, y = rays[0].start  # [m]
        drag = NodeDrag(project, path, Grip.MOVE, x, y)
        placement = drag.placed_at(x + 5e-6 * math.cos(0.2), y + 5e-6 * math.sin(0.2), 0.05e-6)
        moved = order_rays(placement.node, path, project.scene)
        assert len(moved) == 6 and moved[0].start[0] - x == pytest.approx(4.9e-6, abs=0.2e-6)
        dropped = drag.edit(placement).project
        assert selected_order_rays(dropped.scene, path) == moved


def test_nothing_else_has_rays():
    project = new_project(1800)
    for item in BuilderItem:
        if item is BuilderItem.DIFFRACTION_GRATING:
            continue
        added = add_node(project, builder_node(item, project.scene, 30e-6, 16.5e-6))
        assert selected_order_rays(added.project.scene, added.selection) == (), item
    assert selected_order_rays(project_with(grating()).scene, None) == ()
    off = switch_node(project_with(grating()), GRATING).project
    assert selected_order_rays(off.scene, GRATING) == ()


# ============================================
# THE PROPERTIES PANEL
# ============================================


def derived(node, **scene_changes):
    project = project_with(node)
    project = replace(project, scene=replace(project.scene, **scene_changes))
    result = derived_values(project, GRATING, "")
    return {value.label: value.text for value in result.values}, result.notes, result.warnings


def test_the_panel_lists_height_and_angles():
    values, notes, warnings = derived(grating())
    assert values == {"Total height": "19.6 µm", "Order ±1": "±43.4°"}
    assert "along the grating's own axis, and in vacuum" in notes[0] and "0.55 µm" in notes[0]
    assert warnings == ()
    values, *_ = derived(grating(spacing=2e-6, slit_width=1e-6, material=GLASS))
    orders = {label: text for label, text in values.items() if label.startswith("Order")}
    assert orders == {"Order ±1": "±16°", "Order ±2": "±33.4°", "Order ±3": "±55.6°"}


def test_many_orders_are_summed_up():
    values, *_ = derived(grating(spacing=20e-6, slit_width=10e-6, slit_count=1))
    assert values["Order ±10"] == "±16°" and "Order ±11" not in values
    assert values["Higher orders"] == "up to ±36, neither listed nor drawn"


@pytest.mark.parametrize("spacing", [0.5e-6, 0.55e-6])
def test_a_grating_finer_than_the_wavelength_has_a_warning(spacing):
    values, notes, warnings = derived(grating(spacing=spacing, slit_width=0.25e-6))
    assert list(values) == ["Total height"] and notes == ()
    assert len(warnings) == 1 and "isn't larger than the wavelength (0.55 µm)" in warnings[0]


def test_bars_and_slits_of_few_cells_have_a_warning():
    """The cells of a new Project are 55 nm wide."""
    cell = WAVELENGTH / 10  # [m]
    for slit_cells, bar_cells, named in ((4, 11, None), (3.9, 11, "slits"), (11, 3, "bars")):
        spacing, slit_width = (slit_cells + bar_cells) * cell, slit_cells * cell  # [m]
        *_, warnings = derived(grating(spacing=spacing, slit_width=slit_width))
        assert len(warnings) == (named is not None)
        if named:
            fewest = min(slit_cells, bar_cells)
            assert f"The {named} are only {fewest:g} cells wide" in warnings[0]
    *_, warnings = derived(grating(), cell_size=0.2e-6)
    assert "The slits and bars are only 2 cells wide" in warnings[0]


def test_a_grating_that_is_off_has_no_warnings():
    fine = grating(spacing=0.3e-6, slit_width=0.15e-6)
    assert len(derived(fine)[2]) == 2
    assert derived(replace(fine, enabled=False))[2] == ()


# ============================================
# SEVERAL WAVELENGTHS
# ============================================


def in_white_light(node, *emitted):
    """The Project with a beam that emits the Spectrum, or one for each of these wavelengths [m]."""
    project = project_with(node)
    for wavelength in emitted or (SPECTRUM,):
        beam = builder_node(BuilderItem.GAUSSIAN_BEAM, project.scene, 5e-6, 16.5e-6)
        project = add_node(project, replace(beam, wavelength=wavelength)).project
    return project


def test_every_wavelength_in_use_has_its_rays_in_its_colour():
    """Order 0 goes straight on for all of them, so it is one ray, and white."""
    scene = in_white_light(grating(angle=0.3)).scene
    rays = selected_order_rays(scene, GRATING)
    assert len(rays) == 2 * (1 + 3 * 2)
    for is_reflected in (False, True):
        side = [ray for ray in rays if ray.is_reflected is is_reflected]
        (straight,) = (ray for ray in side if ray.order == 0)
        assert straight.wavelengths == (RED, GREEN, BLUE) and straight.colour == "#ffffff"
        first = {ray.wavelengths: ray for ray in side if ray.order == 1}
        assert set(first) == {(RED,), (GREEN,), (BLUE,)}
        for (wavelength,), ray in first.items():
            assert math.sin(ray.angle) == pytest.approx(wavelength / 0.8e-6)
            assert ray.colour == automatic_colour(wavelength)
    assert "light of 0.63, 0.532 and 0.467 µm that arrives" in straight.text
    assert "light of 0.467 µm that arrives" in first[(BLUE,)].text
    assert "at 35.7° to the axis" in first[(BLUE,)].text


def test_the_wavelength_of_the_only_source_counts_and_not_the_design_wavelength():
    scene = in_white_light(grating(), BLUE).scene
    assert {ray.wavelengths for ray in selected_order_rays(scene, GRATING)} == {(BLUE,)}


def test_an_order_that_only_short_waves_have():
    project = in_white_light(grating(spacing=0.5e-6, slit_width=0.25e-6, material=GLASS))
    rays = selected_order_rays(project.scene, GRATING)
    assert [ray.wavelengths for ray in rays if ray.order] == [(BLUE,)] * 2
    result = derived_values(project, GRATING, "")
    orders = {value.label: value.text for value in result.values if "Order" in value.label}
    assert orders == {"Order ±1, 0.467 µm": "±69.1°"}
    assert any("(0.63 and 0.532 µm), so this light isn't split" in text for text in result.warnings)


def test_the_panel_lists_the_angles_of_every_wavelength():
    result = derived_values(in_white_light(grating()), GRATING, "")
    orders = {value.label: value.text for value in result.values if "Order" in value.label}
    assert orders == {
        "Order ±1, 0.63 µm": "±52°",
        "Order ±1, 0.532 µm": "±41.7°",
        "Order ±1, 0.467 µm": "±35.7°",
    }
    assert "light of 0.63, 0.532 and 0.467 µm that arrives" in result.notes[0]
