"""The edit operations and their paths (WP2.1), and what a Precompute depends on (SPEC §4.1)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from wave_dojo.app import (
    DISPLAY_PATH,
    SCENE_PATH,
    SIMULATION_PATH,
    BuilderItem,
    Document,
    NodeGroup,
    NodePath,
    add_node,
    attach_node,
    axis_entry_at,
    builder_node,
    can_be_reversed,
    delete_node,
    detach_node,
    duplicate_node,
    move_node,
    move_node_down,
    move_node_up,
    new_project,
    node_at,
    remove_axis,
    rename_node,
    replace_node,
    reverse_node,
    reversed_element,
    shift_node,
    simulation_inputs,
    switch_node,
    tidy_step,
)
from wave_dojo.app.edits import (
    MovedEdges,
    dragged_size,
    moved_along,
    place_node,
    place_on_axis,
    resize_scene,
)
from wave_dojo.model import (
    AxisEntry,
    BasicShape,
    Circle,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    Ellipse,
    Lens,
    OpticalAxis,
    Polygon,
    Pose,
    Probe,
    Project,
    ProjectError,
    Rectangle,
    Scene,
    surface_sag,
)
from wave_dojo.raster import rasterize

GLASS = CustomIndexMaterial(refractive_index=1.5)
AXIS = NodePath(NodeGroup.OPTICAL_ELEMENTS, 2)


def element(index: int, attached: int | None = None) -> NodePath:
    return NodePath(NodeGroup.OPTICAL_ELEMENTS, index, attached)


def block(name: str, width: float) -> BasicShape:
    return BasicShape(name=name, geometry=Rectangle(width=width, height=5e-6), material=GLASS)


@pytest.fixture
def project() -> Project:
    """Lens 1, Circle 1, an Optical Axis with blocks A, B and C, a Line Source and a Probe."""
    project = new_project(1800)
    for item in (BuilderItem.BICONVEX_LENS, BuilderItem.CIRCLE, BuilderItem.LINE_SOURCE):
        project = add_node(project, builder_node(item, project.scene, 2e-5, 1.65e-5)).project
    axis = OpticalAxis(
        name="Rail",
        pose=Pose(1e-5, 1e-5, 0.1),
        entries=(
            AxisEntry(gap=4e-6, element=block("A", 1e-6)),
            AxisEntry(gap=2e-6, element=block("B", 3e-6)),
            AxisEntry(gap=5e-6, element=block("C", 2e-6)),
        ),
    )
    project = add_node(project, axis).project
    return add_node(project, Probe(name="Focus", pose=Pose(6e-5, 1.65e-5), length=1e-5)).project


def names(project: Project) -> list[str]:
    return [node.name for node in project.scene.optical_elements]


def attached_names(project: Project) -> list[str]:
    return [entry.element.name for entry in node_at(project, AXIS).entries]


def attached_poses(project: Project) -> dict[str, Pose]:
    return {placed.name: placed.pose for placed in node_at(project, AXIS).placed_elements()}


def assert_same_pose(pose: Pose, other: Pose) -> None:
    assert (pose.x, pose.y, pose.angle) == pytest.approx((other.x, other.y, other.angle), rel=1e-12)


# ============================================
# Paths
# ============================================


def test_node_at_finds_every_kind_of_node(project):
    assert node_at(project, SCENE_PATH) is project.scene
    assert node_at(project, SIMULATION_PATH) is project.simulation
    assert node_at(project, DISPLAY_PATH) is project.display
    assert node_at(project, element(0)).name == "Lens 1"
    assert node_at(project, element(2, 1)).name == "B"
    assert axis_entry_at(project, element(2, 1)).gap == 2e-6
    assert node_at(project, NodePath(NodeGroup.SOURCES, 0)).name == "Line Source 1"
    assert node_at(project, NodePath(NodeGroup.PROBES, 0)).name == "Focus"


@pytest.mark.parametrize(
    "path", [element(9), element(0, 0), element(2, 3), NodePath(NodeGroup.SOURCES, 1)]
)
def test_a_path_to_nowhere_is_an_error(project, path):
    for operation in (node_at, delete_node, duplicate_node, move_node_up):
        with pytest.raises(LookupError):
            operation(project, path)


def test_impossible_paths_are_rejected():
    for arguments in (
        (NodeGroup.SCENE, 0),
        (NodeGroup.SOURCES,),
        (NodeGroup.SOURCES, 0, 0),
        (NodeGroup.PROBES, -1),
    ):
        with pytest.raises(ValueError):
            NodePath(*arguments)


def test_the_fixed_nodes_can_only_be_replaced(project):
    for operation in (delete_node, duplicate_node, move_node_down):
        with pytest.raises(ValueError, match="only be replaced"):
            operation(project, SCENE_PATH)
    with pytest.raises(ValueError, match="no name"):
        rename_node(project, SIMULATION_PATH, "x")


# ============================================
# Replace, rename, add
# ============================================


def test_replace_changes_one_node_and_shares_the_rest(project):
    lens = replace(node_at(project, element(0)), clear_aperture=1e-5)
    edit = replace_node(project, element(0), lens)
    assert node_at(edit.project, element(0)) == lens
    assert edit.project.scene.optical_elements[1] is project.scene.optical_elements[1]
    assert (edit.selection, edit.label) == (element(0), "Change Lens 1")
    settings = replace(project.simulation, duration=1e-13)
    assert replace_node(project, SIMULATION_PATH, settings).project.simulation == settings


def test_replace_an_attached_element_with_or_without_its_gap(project):
    circle = BasicShape(name="B", geometry=Circle(radius=1e-6), material=GLASS)
    kept = replace_node(project, element(2, 1), circle).project
    assert axis_entry_at(kept, element(2, 1)) == AxisEntry(gap=2e-6, element=circle)
    entry = AxisEntry(gap=9e-6, element=circle)
    changed = replace_node(project, element(2, 1), entry, label="Change the Gap")
    assert axis_entry_at(changed.project, element(2, 1)) == entry
    assert changed.label == "Change the Gap"


def test_an_impossible_replacement_raises_the_models_message(project):
    with pytest.raises(ProjectError, match="must not have its own Pose"):
        replace_node(project, element(2, 1), node_at(project, element(0)))
    with pytest.raises(ProjectError, match="needs a Pose"):
        replace_node(project, element(0), node_at(project, element(2, 1)))


def test_rename(project):
    edit = rename_node(project, element(2, 0), "Collimator")
    assert attached_names(edit.project) == ["Collimator", "B", "C"]
    assert edit.label == "Rename A"
    assert node_at(rename_node(project, element(0), "").project, element(0)).name == ""


def test_add_appends_and_selects(project):
    edit = add_node(project, builder_node(BuilderItem.CIRCLE, project.scene, 0.0, 0.0))
    assert names(edit.project) == ["Lens 1", "Circle 1", "Rail", "Circle 2"]
    assert (edit.selection, edit.label) == (element(3), "Add Circle 2")


# ============================================
# Delete
# ============================================


def test_delete_selects_nothing(project):
    edit = delete_node(project, element(0))
    assert names(edit.project) == ["Circle 1", "Rail"]
    assert (edit.selection, edit.label) == (None, "Delete Lens 1")
    assert delete_node(project, NodePath(NodeGroup.PROBES, 0)).project.scene.probes == ()


@pytest.mark.parametrize("deleted", [0, 1, 2])
def test_deleting_from_an_axis_leaves_the_other_elements_in_place(project, deleted):
    before = attached_poses(project)
    after = attached_poses(delete_node(project, element(2, deleted)).project)
    assert len(after) == 2
    for name, pose in after.items():
        assert_same_pose(pose, before[name])


# ============================================
# Duplicate
# ============================================


def test_duplicate_stands_beside_the_original_at_the_same_height(project):
    edit = duplicate_node(project, element(0))
    assert names(edit.project) == ["Lens 1", "Lens 2", "Circle 1", "Rail"]
    assert (edit.selection, edit.label) == (element(1), "Duplicate Lens 1")
    original, copy = edit.project.scene.optical_elements[:2]
    assert copy.pose.x - original.pose.x == pytest.approx(0.05 * 33e-6, abs=0.51e-7)
    assert copy == replace(original, name="Lens 2", pose=copy.pose)
    assert copy.pose.y == original.pose.y


def test_duplicate_an_axis_and_an_attached_element(project):
    edit = duplicate_node(project, AXIS)
    copy = node_at(edit.project, edit.selection)
    assert copy.name == "Rail 2"
    assert [entry.element.name for entry in copy.entries] == ["A 2", "B 2", "C 2"]
    edit = duplicate_node(project, element(2, 1))
    assert attached_names(edit.project) == ["A", "B", "B 2", "C"]
    assert edit.selection == element(2, 2)
    assert axis_entry_at(edit.project, element(2, 2)).gap == 2e-6


@pytest.mark.parametrize(
    ("name", "expected"),
    [("Lens 1", "Lens 2"), ("Lens 7", "Lens 2"), ("Collimator", "Collimator 2"), ("", "Lens 1")],
)
def test_the_name_of_a_duplicate(project, name, expected):
    project = rename_node(project, element(0), name).project
    project = rename_node(project, element(1), "Lens 1" if name else "Circle 1").project
    edit = duplicate_node(project, element(0))
    assert node_at(edit.project, edit.selection).name == expected


# ============================================
# Move up and down
# ============================================


def test_move_swaps_neighbours_and_follows_the_node(project):
    down = move_node_down(project, element(0))
    assert names(down.project) == ["Circle 1", "Lens 1", "Rail"]
    assert (down.selection, down.label) == (element(1), "Move Lens 1 down")
    assert move_node_up(down.project, element(1)).project == project


def test_move_past_the_end_changes_nothing(project):
    assert move_node_up(project, element(0)).project is project
    edit = move_node_down(project, element(2, 2))
    assert edit.project is project
    assert edit.selection == element(2, 2)


def test_move_along_an_axis_keeps_the_gaps_and_the_elements_behind(project):
    edit = move_node_down(project, element(2, 0))
    assert attached_names(edit.project) == ["B", "A", "C"]
    assert edit.selection == element(2, 1)
    gaps = [entry.gap for entry in node_at(edit.project, AXIS).entries]
    assert gaps == [4e-6, 2e-6, 5e-6]
    assert_same_pose(attached_poses(edit.project)["C"], attached_poses(project)["C"])


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("places", [-2, -1, 1, 2, 5])
@pytest.mark.parametrize("attached", [False, True])
def test_moving_by_several_places_is_moving_several_times(project, attached, index, places):
    """The acceptance criterion: a drag in the tree does what Ctrl+Up or Ctrl+Down does."""
    path = element(2, index) if attached else element(index)
    once = move_node(project, path, places)
    changed, selection = project, path
    for _ in range(abs(places)):
        step = (move_node_up if places < 0 else move_node_down)(changed, selection)
        changed, selection = step.project, step.selection
    assert once.project == changed and once.selection == selection
    assert once.label.endswith("up" if places < 0 else "down")


# ============================================
# Switched off and on
# ============================================


@pytest.mark.parametrize(
    ("path", "name"),
    [
        (element(0), "Lens 1"),
        (AXIS, "Rail"),
        (element(2, 1), "B"),
        (NodePath(NodeGroup.SOURCES, 0), "Line Source 1"),
        (NodePath(NodeGroup.PROBES, 0), "Focus"),
    ],
)
def test_switching_off_and_on_again_gives_an_equal_project(project, path, name):
    off = switch_node(project, path)
    assert node_at(off.project, path) == replace(node_at(project, path), enabled=False)
    assert (off.selection, off.label) == (path, f"Switch {name} off")
    on = switch_node(off.project, path)
    assert on.project == project
    assert (on.selection, on.label) == (path, f"Switch {name} on")


def test_the_scene_and_the_settings_cannot_be_switched_off(project):
    for path in (SCENE_PATH, SIMULATION_PATH, DISPLAY_PATH):
        with pytest.raises(ValueError, match="always on"):
            switch_node(project, path)


def test_a_duplicate_of_what_is_off_is_off_too(project):
    off = switch_node(project, element(0)).project
    edit = duplicate_node(off, element(0))
    assert not node_at(edit.project, edit.selection).enabled


# ============================================
# Reverse
# ============================================

SURFACES = {"centre_thickness": 3e-6, "clear_aperture": 9e-6, "material": GLASS}
# what looks different from its other side
ONE_SIDED = {
    "meniscus": Lens(radius_1=9e-6, radius_2=15e-6, **SURFACES),
    "plano-convex Lens": Lens(radius_1=math.inf, radius_2=-8e-6, **SURFACES),
    "biconvex Lens with two conic constants": Lens(
        radius_1=9e-6, radius_2=-9e-6, conic_1=-8.0, conic_2=2.5, **SURFACES
    ),
    "mirror": CurvedMirror(radius=-9e-6, clear_aperture=9e-6, thickness=1e-6),
    "parabolic mirror": CurvedMirror(radius=-3e-6, conic=-1.0, clear_aperture=9e-6, thickness=1e-6),
    "polygon": BasicShape(
        geometry=Polygon(vertices=[(-2e-6, 0.0), (4e-6, -3e-6), (3e-6, 5e-6)]), material=GLASS
    ),
}


@pytest.mark.parametrize("name", ONE_SIDED)
def test_reversing_twice_gives_an_equal_element(name):
    node = replace(ONE_SIDED[name], name="It", pose=Pose(7e-6, 8e-6, 0.3), enabled=False)
    turned = reversed_element(node)
    assert turned != node and can_be_reversed(node)
    assert (turned.name, turned.pose, turned.enabled) == (node.name, node.pose, node.enabled)
    assert reversed_element(turned) == node


def test_the_thinnest_possible_lens_can_be_reversed():
    """Its edge thickness is 0, where a dragged handle stops. Rounding must not make the reversed
    one impossible: it did for one in eight of these."""
    generator = np.random.default_rng(1)
    for _ in range(300):
        aperture = generator.uniform(2e-6, 20e-6)  # [m]
        radius_1, radius_2 = generator.uniform(aperture / 2, 40e-6, 2) * (1, -1)  # [m]
        conics = generator.uniform(-3, 0, 2) * generator.integers(0, 2, 2)  # [-] many are circles
        sags = [
            surface_sag(radius, aperture / 2, conic)
            for radius, conic in zip((radius_1, radius_2), conics, strict=True)
        ]  # [m]
        thickness = (sags[0] - sags[1]) * (1 - 1e-14)  # [m] a little too thin
        lens = None
        while lens is None:
            try:
                lens = Lens(
                    radius_1=radius_1,
                    radius_2=radius_2,
                    conic_1=conics[0],
                    conic_2=conics[1],
                    centre_thickness=thickness,
                    clear_aperture=aperture,
                    material=GLASS,
                )
            except ProjectError:
                thickness = math.nextafter(thickness, 1.0)
        assert lens.edge_thickness == pytest.approx(0.0, abs=1e-18)
        assert reversed_element(reversed_element(lens)) == lens


def test_reverse_exchanges_the_surfaces_of_a_lens_and_the_corners_of_a_polygon():
    lens = reversed_element(ONE_SIDED["meniscus"])
    assert (lens.radius_1, lens.radius_2) == (-15e-6, -9e-6)
    lens = reversed_element(ONE_SIDED["plano-convex Lens"])
    assert (lens.radius_1, lens.radius_2) == (8e-6, math.inf)
    lens = reversed_element(ONE_SIDED["biconvex Lens with two conic constants"])
    assert (lens.radius_1, lens.radius_2, lens.conic_1, lens.conic_2) == (9e-6, -9e-6, 2.5, -8.0)
    assert reversed_element(ONE_SIDED["mirror"]).radius == 9e-6
    mirror = reversed_element(ONE_SIDED["parabolic mirror"])
    assert (mirror.radius, mirror.conic) == (3e-6, -1.0)
    corners = reversed_element(ONE_SIDED["polygon"]).geometry.vertices
    assert corners == ((2e-6, 0.0), (-4e-6, 3e-6), (-3e-6, -5e-6))
    assert math.copysign(1.0, corners[0][1]) == 1.0  # 0 and not −0


@pytest.mark.parametrize("name", ONE_SIDED)
def test_reversing_gives_the_same_grid_as_turning_by_180_degrees(name):
    """Apart from rounding: a sample exactly on an outline may fall to either side, in a cell or
    two."""
    pose = Pose(10.13e-6, 9.87e-6, 0.4)
    node = replace(ONE_SIDED[name], pose=pose)

    def grid(shown):
        scene = Scene(
            width=20e-6,
            height=20e-6,
            cell_size=50e-9,
            design_wavelength=500e-9,
            optical_elements=(shown,),
        )
        return rasterize(scene)

    def different_cells(first, second):
        return np.count_nonzero(
            (first.coefficient != second.coefficient)
            | (first.reflective_mask != second.reflective_mask)
        )

    turned = grid(replace(node, pose=replace(pose, angle=pose.angle + math.pi)))
    count = different_cells(grid(reversed_element(node)), turned)  # [-]
    print(f"{name}: {count} cells differ")
    assert count <= 2
    assert different_cells(grid(node), turned) > 1000


def test_reverse_on_an_axis_leaves_everything_behind_it_in_place(project):
    triangle = replace(ONE_SIDED["polygon"], name="B")
    project = replace_node(project, element(2, 1), triangle).project
    before = attached_poses(project)
    edit = reverse_node(project, element(2, 1))
    assert (edit.selection, edit.label) == (element(2, 1), "Reverse B")
    assert axis_entry_at(edit.project, element(2, 1)).gap == 2e-6
    after = attached_poses(edit.project)
    assert after["A"] == before["A"] and after["C"] == before["C"]


def test_what_looks_the_same_from_both_sides_cannot_be_reversed(project):
    symmetric = [
        node_at(project, element(0)),  # a biconvex Lens
        CurvedMirror(radius=math.inf, clear_aperture=9e-6, thickness=1e-6),
        BasicShape(geometry=Ellipse(semi_axis_x=1e-6, semi_axis_y=2e-6), material=GLASS),
        BasicShape(
            geometry=DiffractionGrating(
                spacing=1e-6, slit_width=0.4e-6, slit_count=5, thickness=1e-6
            ),
            material=GLASS,
        ),
        block("A", 1e-6),
    ]
    for node in symmetric:
        assert reversed_element(node) == node and not can_be_reversed(node)
    for path in (AXIS, NodePath(NodeGroup.SOURCES, 0), NodePath(NodeGroup.PROBES, 0), SCENE_PATH):
        assert not can_be_reversed(node_at(project, path))
        with pytest.raises(TypeError):
            reverse_node(project, path)
    assert reverse_node(project, element(0)).project == project


# ============================================
# What a Precompute depends on
# ============================================


def test_names_probes_and_display_do_not_need_a_new_precompute(project):
    inputs = simulation_inputs(project)
    unaffected = [
        rename_node(project, element(0), "Collimator"),
        rename_node(project, element(2, 0), "Stop"),
        rename_node(project, NodePath(NodeGroup.SOURCES, 0), "Laser"),
        delete_node(project, NodePath(NodeGroup.PROBES, 0)),
        add_node(project, Probe(pose=Pose(1e-5, 1e-5), length=1e-6)),
        replace_node(project, DISPLAY_PATH, replace(project.display, gain=7.0)),
        replace_node(project, SIMULATION_PATH, replace(project.simulation, auto_precompute=False)),
        add_node(project, OpticalAxis(pose=Pose(1e-5, 1e-5))),
        switch_node(project, NodePath(NodeGroup.PROBES, 0)),
    ]
    for edit in unaffected:
        assert edit.project != project
        assert simulation_inputs(edit.project) == inputs, edit.label


def test_everything_else_needs_a_new_precompute(project):
    inputs = simulation_inputs(project)
    scene, simulation = project.scene, project.simulation
    affected = [
        move_node_down(project, element(0)),
        move_node_down(project, element(2, 0)),
        delete_node(project, element(2, 1)),
        switch_node(project, element(2, 1)),
        duplicate_node(project, NodePath(NodeGroup.SOURCES, 0)),
        replace_node(project, SCENE_PATH, replace(scene, cell_size=scene.cell_size / 2)),
        replace_node(project, SCENE_PATH, replace(scene, width=scene.width / 2)),
        replace_node(project, SIMULATION_PATH, replace(simulation, duration=1e-13)),
        replace_node(
            project, AXIS, replace(node_at(project, AXIS), pose=Pose(1e-5, 1e-5, math.pi))
        ),
    ]
    for edit in affected:
        assert simulation_inputs(edit.project) != inputs, edit.label


# ============================================
# THE SHORTEST WAVELENGTH IN USE SETS THE GRID
# ============================================


def test_adding_and_deleting_a_shorter_wavelength_moves_the_grid_in_the_same_edit():
    """The cells per wavelength stay, and undo restores every bit."""
    project = new_project(1800)
    beam = builder_node(BuilderItem.POINT_SOURCE, project.scene, 2e-5, 1.5e-5)
    follower, longer = beam, replace(beam, wavelength=800e-9)
    shorter = replace(beam, wavelength=400e-9)
    cell_size = project.scene.cell_size  # [m]
    document = Document(project)
    for source in (follower, longer):
        document.apply(add_node(document.project, source))
        assert document.project.scene.cell_size == cell_size
    before = document.project
    document.apply(add_node(document.project, shorter))
    path = document.selection
    assert document.project.scene.cell_size == pytest.approx(40e-9, rel=1e-15)
    with_shorter = document.project
    document.apply(duplicate_node(document.project, path))
    assert document.project.scene.cell_size == with_shorter.scene.cell_size
    document.undo()
    document.apply(delete_node(document.project, path))
    assert document.project.scene == before.scene
    document.undo()
    assert document.project.scene is with_shorter.scene
    document.undo()
    assert document.project.scene is before.scene


def test_a_replaced_source_moves_the_grid_too_and_a_design_wavelength_always_counts():
    project = new_project(1800)
    beam = builder_node(BuilderItem.POINT_SOURCE, project.scene, 2e-5, 1.5e-5)
    project = add_node(project, beam).project
    path = NodePath(NodeGroup.SOURCES, 0)
    longer = replace_node(project, path, replace(beam, wavelength=800e-9)).project
    assert longer.scene.cell_size == project.scene.cell_size
    shorter = replace_node(longer, path, replace(beam, wavelength=275e-9)).project
    assert shorter.scene.cell_size == pytest.approx(project.scene.cell_size / 2, rel=1e-15)
    assert simulation_inputs(shorter) != simulation_inputs(project)


# ============================================
# ON AN OPTICAL AXIS
# ============================================

LENS, CIRCLE, RAIL = element(0), element(1), element(2)
STAYS = 1e-12  # [m] what moves by less has stayed


def rail_at(project: Project, angle: float, enabled: bool = True) -> Project:
    """The Project with its Optical Axis at another angle [°], on or Switched off."""
    axis = node_at(project, AXIS)
    pose = replace(axis.pose, angle=math.radians(angle))
    return replace_node(project, AXIS, replace(axis, pose=pose, enabled=enabled)).project


def distances(project: Project, path: NodePath = AXIS) -> dict[str, tuple[float, float]]:
    """How far along its axis [m] each element is, and how far off it."""
    axis = node_at(project, path)
    return {
        placed.name: axis.pose.to_local(placed.pose.x, placed.pose.y)
        for placed in axis.placed_elements()
    }


def assert_moved(before: Project, after: Project, moves: dict[str, float]) -> None:
    """Every element of the axis has moved along it by its distance [m], and the others not."""
    old, new = distances(before), distances(after)
    for name in old.keys() & new.keys():
        assert new[name][0] - old[name][0] == pytest.approx(moves.get(name, 0.0), rel=0, abs=STAYS)
        assert new[name][1] == pytest.approx(0.0, rel=0, abs=STAYS)


def gaps(project: Project, path: NodePath = AXIS) -> list[float]:
    return [entry.gap for entry in node_at(project, path).entries]


def lens_at(project: Project, along: float, across: float = 0.0, turned: float = 0.0) -> Project:
    """The Project with Lens 1 at a point [m] given along and across the axis, turned against it
    [°], and with two different surfaces."""
    axis = node_at(project, AXIS)
    x, y = axis.pose.to_scene(along, across)
    lens = replace(
        node_at(project, LENS),
        pose=Pose(x, y, axis.pose.angle + math.radians(turned)),
        radius_2=math.inf,
        conic_1=-0.5,
        centre_thickness=2e-6,
        clear_aperture=6e-6,
    )
    return replace_node(project, LENS, lens).project


ANGLES = pytest.mark.parametrize("angle", [0.0, 30.0, -90.0, 170.0])  # [°] of the axis


@ANGLES
@pytest.mark.parametrize("with_those_behind", [False, True])
def test_moving_along_the_axis_leaves_the_others_or_takes_those_behind(
    project, angle, with_those_behind
):
    """A, B and C are at 4 to 5, 7 to 10 and 15 to 17 µm."""
    project = rail_at(project, angle)
    axis = node_at(project, AXIS)

    def move(index: int, gap: float) -> Project:
        moved = moved_along(axis, index, gap, with_those_behind)
        return replace_node(project, AXIS, moved).project

    behind = 1.0 if with_those_behind else 0.0  # [-]
    for gap in (3.1e-6, 0.3e-6, 0.0):
        shift = gap - 2e-6  # [m]
        assert_moved(project, move(1, gap), {"B": shift, "C": behind * shift})
        assert gaps(move(1, gap))[1] == gap
    assert gaps(move(1, 3.1e-6)) == [4e-6, 3.1e-6, 5e-6 if with_those_behind else 3.9e-6]
    # in front it stops at its neighbour, and the first one at the axis origin
    assert gaps(move(1, -1e-6))[1] == 0.0 and gaps(move(0, -1e-6))[0] == 0.0
    assert_moved(project, move(1, -1e-6), {"B": -2e-6, "C": behind * -2e-6})
    # behind it stops there too, with a Gap of exactly 0, unless those behind move along
    if with_those_behind:
        assert_moved(project, move(1, 20e-6), {"B": 18e-6, "C": 18e-6})
    else:
        assert gaps(move(1, 20e-6)) == [4e-6, 7e-6, 0.0]
        assert_moved(project, move(1, 20e-6), {"B": 5e-6})
    assert_moved(project, move(2, 50e-6), {"C": 45e-6})  # nothing is behind the last one


def test_a_move_along_the_axis_and_back_gives_the_same_bits(project):
    axis = node_at(project, AXIS)
    for gap in (0.1e-6, 2.3e-6, 6.9e-6, 7e-6, 0.0):
        assert moved_along(moved_along(axis, 1, gap), 1, 2e-6) == axis
    odd = replace(axis.entries[2], gap=1e-5 / 3)
    axis = replace(axis, entries=(*axis.entries[:2], odd))
    assert moved_along(axis, 1, 2e-6) == axis  # nothing to do


@ANGLES
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize(
    ("along", "index", "lands_at"),
    [
        # a Lens 2 µm thick. A, B and C are at 4 to 5, 7 to 10 and 15 to 17 µm
        (2.0, 0, 2.0),
        (12.4, 2, 12.4),
        (30.0, 3, 30.0),
        (0.3, 0, 1.0),  # it can't begin in front of the axis
        (3.8, 0, 3.0),  # there is room, only not exactly there
        (10.5, 2, 11.0),
        (14.7, 2, 14.0),
        (6.0, 1, 6.0),  # it just fits
        (16.1, 3, 18.0),  # behind the middle of C
    ],
)
def test_attaching_puts_an_element_where_it_is_dropped(
    project, angle, enabled, along, index, lands_at
):
    project = lens_at(rail_at(project, angle, enabled), along * 1e-6, 0.2e-6, 20.0)
    edit = attach_node(project, LENS, AXIS)
    assert names(edit.project) == ["Circle 1", "Rail"]
    rail = element(1)
    assert edit.selection == element(1, index)
    assert node_at(edit.project, edit.selection).name == "Lens 1"
    assert edit.label == "Attach Lens 1 to Rail"
    assert min(gaps(edit.project, rail)) >= 0.0
    after, before = distances(edit.project, rail), distances(project)
    assert after["Lens 1"] == pytest.approx((lands_at * 1e-6, 0.0), rel=0, abs=STAYS)
    for name, place in before.items():
        assert after[name] == pytest.approx(place, rel=0, abs=STAYS)
    placed = node_at(edit.project, rail).placed_elements()[index]
    assert placed.pose.angle == math.radians(angle) and placed.enabled is enabled


@ANGLES
def test_too_little_room_moves_the_ones_behind_back_just_enough(project, angle):
    project = lens_at(rail_at(project, angle), 6.2e-6)
    lens = replace(node_at(project, LENS), centre_thickness=2.7e-6)  # between A and B are 2 µm
    project = replace_node(project, LENS, lens).project
    after = attach_node(project, LENS, AXIS).project
    assert gaps(after, element(1)) == [4e-6, 0.0, 0.0, 5e-6]
    old, new = distances(project), distances(after, element(1))
    for name, shift in (("A", 0.0), ("B", 0.7e-6), ("C", 0.7e-6)):
        assert new[name][0] - old[name][0] == pytest.approx(shift, rel=0, abs=STAYS)


@ANGLES
@pytest.mark.parametrize(
    ("turned", "backwards"),
    [(0, False), (89, False), (90, False), (-90, False), (91, True), (180, True), (-100, True)],
)
def test_an_attached_element_takes_the_nearer_direction_of_the_axis(
    project, angle, turned, backwards
):
    project = lens_at(rail_at(project, angle), 12e-6, turned=turned)
    lens = node_at(project, LENS)
    edit = attach_node(project, LENS, AXIS)
    expected = reversed_element(lens) if backwards else lens
    assert node_at(edit.project, edit.selection) == replace(expected, pose=None)


def test_a_polygon_is_attached_by_its_position_also_backwards(project):
    """Its middle isn't its position, and Reverse exchanges what is in front of it and behind."""
    triangle = Polygon(vertices=((-1e-6, -1e-6), (2e-6, 0.0), (-1e-6, 1e-6)))
    for angle in (0.0, 30.0):
        for turned, front in ((0.0, 1e-6), (180.0, 2e-6)):
            rail = rail_at(project, angle)
            pose = node_at(rail, AXIS).pose
            x, y = pose.to_scene(12.5e-6, 0.0)
            shape = BasicShape(
                name="Prism",
                geometry=triangle,
                material=GLASS,
                pose=Pose(x, y, pose.angle + math.radians(turned)),
            )
            edit = attach_node(add_node(rail, shape).project, element(3), AXIS)
            assert edit.selection == element(2, 2)
            assert distances(edit.project)["Prism"][0] == pytest.approx(12.5e-6, rel=0, abs=STAYS)
            assert gaps(edit.project)[2] == pytest.approx(2.5e-6 - front, rel=0, abs=STAYS)


def test_attaching_rounds_the_gap_in_front(project):
    project = lens_at(project, 12.4321e-6)
    axis, lens = node_at(project, AXIS), node_at(project, LENS)
    place = place_on_axis(AXIS, axis, lens, 12.4321e-6, step=1e-7)
    assert [entry.gap for entry in place.axis.entries] == [4e-6, 2e-6, 1.4e-6, 1.6e-6]
    assert place.element.name == "Lens 1" and place.index == 2


@ANGLES
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_detaching_leaves_everything_in_place(project, angle, enabled, index):
    project = rail_at(project, angle)
    path = element(2, index)
    project = replace_node(project, path, replace(node_at(project, path), enabled=enabled)).project
    before = {placed.name: placed for placed in project.scene.placed_optical_elements()}
    edit = detach_node(project, path)
    name = "ABC"[index]
    assert names(edit.project) == ["Lens 1", "Circle 1", "Rail", name]
    assert edit.selection == element(3) and edit.label == f"Detach {name}"
    for placed in edit.project.scene.placed_optical_elements():
        old = before.pop(placed.name)
        assert replace(placed, pose=old.pose) == old
        assert (placed.pose.x, placed.pose.y) == pytest.approx(
            (old.pose.x, old.pose.y), rel=0, abs=STAYS
        )
        assert placed.pose.angle == old.pose.angle
    assert before == {}
    # and back again
    back = attach_node(edit.project, element(3), AXIS)
    assert back.selection == path
    assert gaps(back.project) == pytest.approx(gaps(project), rel=0, abs=STAYS)
    with pytest.raises(ValueError, match="isn't on an Optical Axis"):
        detach_node(project, LENS)


@ANGLES
def test_removing_the_axis_keeps_its_elements_and_their_order(project, angle):
    project = rail_at(project, angle)
    edit = remove_axis(project, AXIS)
    assert names(edit.project) == ["Lens 1", "Circle 1", "A", "B", "C"]
    assert edit.project.scene.placed_optical_elements() == project.scene.placed_optical_elements()
    assert (edit.selection, edit.label) == (None, "Remove Rail, keep elements")
    with pytest.raises(ValueError, match="no Optical Axis"):
        remove_axis(project, LENS)


def test_off_a_switched_off_axis_an_element_has_its_own_setting_again(project):
    project = switch_node(rail_at(project, 30.0, enabled=False), element(2, 1)).project
    detached = detach_node(project, element(2, 0)).project
    assert node_at(detached, element(3)).enabled
    assert not node_at(detach_node(project, element(2, 1)).project, element(3)).enabled
    assert [node.enabled for node in remove_axis(project, AXIS).project.scene.optical_elements] == [
        *(True, True),
        *(True, False, True),
    ]


@ANGLES
def test_an_element_can_change_from_one_axis_to_another(project, angle):
    other = OpticalAxis(name="Other", pose=Pose(1e-5, 2.5e-5, math.radians(angle)))
    project = add_node(rail_at(project, angle), other).project
    before = distances(project)
    edit = attach_node(project, element(2, 1), element(3))
    assert edit.selection == element(3, 0)
    assert attached_names(edit.project) == ["A", "C"]
    assert [entry.element.name for entry in node_at(edit.project, element(3)).entries] == ["B"]
    after = distances(edit.project)
    for name in "AC":
        assert after[name] == pytest.approx(before[name], rel=0, abs=STAYS)


def test_only_optical_elements_can_be_attached_and_only_to_an_axis(project):
    for path, axis in ((AXIS, AXIS), (NodePath(NodeGroup.SOURCES, 0), AXIS), (LENS, CIRCLE)):
        with pytest.raises(ValueError, match="can't be attached"):
            attach_node(project, path, axis)


@pytest.mark.parametrize(
    ("angle", "keys", "steps"),
    [
        (0, (1, 0), 1),
        (0, (-1, 0), -1),
        (0, (0, 1), 0),
        (30, (1, 0), 1),
        (30, (0, 1), 0),
        (60, (0, -1), -1),
        (60, (1, 0), 0),
        (45, (1, 0), 1),
        (45, (0, 1), 1),
        (180, (1, 0), -1),
        (-90, (0, 1), -1),
    ],
)
def test_arrow_keys_move_an_attached_element_along_its_axis(project, angle, keys, steps):
    project = rail_at(project, angle)
    path = element(2, 1)
    edit = shift_node(project, path, *keys)
    assert edit.selection == path and edit.label == "Move B"
    if steps == 0:
        assert edit.project is project
        return
    assert_moved(project, edit.project, {"B": steps * 1e-7})
    assert gaps(edit.project) == [4e-6, *((2.1e-6, 4.9e-6) if steps > 0 else (1.9e-6, 5.1e-6))]
    assert shift_node(edit.project, path, -keys[0], -keys[1]).project == project


def test_arrow_keys_stop_at_a_neighbour(project):
    path = element(2, 1)
    axis = node_at(project, AXIS)
    project = replace_node(project, AXIS, moved_along(axis, 1, 0.05e-6)).project
    edit = shift_node(project, path, -1, 0)
    assert gaps(edit.project) == [4e-6, 0.0, 7e-6]
    assert shift_node(edit.project, path, -1, 0).project is edit.project


@pytest.mark.parametrize("name", ONE_SIDED)
@pytest.mark.parametrize("angle", [0.0, 30.0])  # [°]
@pytest.mark.parametrize("backwards", [False, True])
def test_attaching_and_detaching_without_moving_gives_the_same_grid(name, angle, backwards):
    """Also as part of the axis, and also backwards, where the element is reversed. At this odd
    position no straight side lies exactly between two cells, where rounding would decide."""
    axis = OpticalAxis(name="Rail", pose=Pose(3.137e-6, 4.271e-6, math.radians(angle)))
    x, y = axis.pose.to_scene(9e-6, 0.0)
    pose = Pose(x, y, axis.pose.angle + math.pi * backwards)
    before = Scene(
        width=20e-6,
        height=20e-6,
        cell_size=50e-9,
        design_wavelength=500e-9,
        optical_elements=(replace(ONE_SIDED[name], pose=pose), axis),
    )
    attached = attach_node(replace(new_project(1800), scene=before), element(0), element(1))
    detached = detach_node(attached.project, attached.selection)
    assert len(attached.project.scene.optical_elements) == 1
    grids = [rasterize(scene) for scene in (before, attached.project.scene, detached.project.scene)]
    for grid in grids[1:]:
        assert np.array_equal(grid.reflective_mask, grids[0].reflective_mask)
        assert np.array_equal(grid.coefficient, grids[0].coefficient)


# ============================================
# The size of the Scene
# ============================================

LEFT, RIGHT, BOTTOM, TOP = (MovedEdges(*way) for way in ((-1, 0), (1, 0), (0, -1), (0, 1)))
CORNERS = tuple(MovedEdges(x, y) for x in (-1, 1) for y in (-1, 1))


def all_poses(project: Project) -> list[Pose]:
    """The Poses of all Sources, Probes and Optical Elements, attached ones included."""
    scene = project.scene
    nodes = [*scene.sources, *scene.probes, *scene.optical_elements]
    return [node.pose for node in (*nodes, *scene.placed_optical_elements())]


@pytest.mark.parametrize("edges", [LEFT, RIGHT, BOTTOM, TOP, *CORNERS])
@pytest.mark.parametrize("way", [7.34e-6, -7.34e-6])
def test_dragged_edges_move_and_everything_else_stays_on_the_screen(project, edges, way):
    width, height, limited = dragged_size(project.scene, edges, edges.x * way, edges.y * way)
    assert not limited
    # 99 × 33 µm. The right and top Edge stop at every 0.1 µm, the others at every 1.1 µm
    grown_x, grown_y = (
        math.copysign(7.7e-6 if edge < 0 else 7.3e-6, way) for edge in (edges.x, edges.y)
    )
    assert width == pytest.approx(99e-6 + abs(edges.x) * grown_x, abs=1e-18)
    assert height == pytest.approx(33e-6 + abs(edges.y) * grown_y, abs=1e-18)
    edit = resize_scene(project, width, height, edges, selection=AXIS)
    assert (edit.project.scene.width, edit.project.scene.height) == (width, height)
    assert edit.selection == AXIS
    shift = (grown_x * (edges.x < 0), grown_y * (edges.y < 0))
    assert edit.coordinate_shift == pytest.approx(shift, abs=1e-18)
    for before, after in zip(all_poses(project), all_poses(edit.project), strict=True):
        moved = (after.x - before.x, after.y - before.y, after.angle - before.angle)
        assert moved == pytest.approx((*shift, 0.0), abs=1e-18)
    # nothing but the size and the places is different, and the way back gives the same bits
    back = resize_scene(edit.project, project.scene.width, project.scene.height, edges)
    assert back.project == project


def test_the_left_edge_keeps_coordinates_as_round_as_they_were(project):
    """Also if the width is not round."""
    project = replace(project, scene=replace(project.scene, width=99.034e-6))
    width, height, _ = dragged_size(project.scene, LEFT, -5.02e-6, 1e-6)
    assert (width, height) == (104.534e-6, 33e-6)
    moved = resize_scene(project, width, height, LEFT).project
    assert moved.scene.probes[0].pose.x == 65.5e-6
    assert dragged_size(project.scene, RIGHT, 5.02e-6, 1e-6)[:2] == (104.1e-6, 33e-6)
    assert dragged_size(project.scene, LEFT, 0.0, 0.0)[:2] == (99.034e-6, 33e-6)


@pytest.mark.parametrize("wavelength", [550e-9, 532e-9, 633e-9, 400e-9, 1.55e-6])  # [m]
@pytest.mark.parametrize("cells", [6, 10, 12.5, 20])  # [-] per wavelength
def test_the_left_edge_leaves_the_nodes_on_their_cells(project, wavelength, cells):
    """As well as a multiple of the tidy step can within reach, which is exact for 10 cells per
    wavelength at 550 nm. And it only ever goes forwards."""
    scene = replace(project.scene, design_wavelength=wavelength, cell_size=wavelength / cells)
    step = tidy_step(wavelength)  # [m]

    def beside_the_cells(shift: float) -> float:
        return abs(shift / scene.cell_size - round(shift / scene.cell_size))  # [-] of a cell

    widths, off = [], []
    for way in np.arange(0.0, 60.0, 0.25) * step:  # [m]
        width, _, _ = dragged_size(scene, LEFT, -way, 0.0)
        shift = width - scene.width  # [m]
        assert abs(shift - way) <= 5.5 * step + 1e-15
        assert shift / step == pytest.approx(round(shift / step), abs=1e-6)
        assert beside_the_cells(shift) <= beside_the_cells(round(way / step) * step) + 0.01
        widths.append(width)
        off.append(beside_the_cells(shift))
    assert widths == sorted(widths) and len(set(widths)) >= 5
    assert np.mean(off) < 0.2  # 0.25 without looking at the cells
    if (wavelength, cells) == (550e-9, 10):
        assert max(off) < 1e-6


def test_a_dragged_scene_is_the_one_that_was_typed_with_the_same_places(project):
    """Bit for bit, so its waves are the same, too."""
    edges = MovedEdges(-1, -1)
    width, height, _ = dragged_size(project.scene, edges, -11.2e-6, -5.4e-6)
    dragged = resize_scene(project, width, height, edges).project
    typed = resize_scene(project, 110e-6, 38.5e-6).project
    scene = project.scene
    for group, nodes in (
        (NodeGroup.SOURCES, scene.sources),
        (NodeGroup.OPTICAL_ELEMENTS, scene.optical_elements),
        (NodeGroup.PROBES, scene.probes),
    ):
        for index, node in enumerate(nodes):
            x, y = (
                float(f"{old + by:.10g}")
                for old, by in ((node.pose.x, 11e-6), (node.pose.y, 5.5e-6))
            )
            pose = replace(node.pose, x=x, y=y)
            typed = place_node(typed, NodePath(group, index), pose).project
    assert replace(dragged.scene, width=110e-6) == typed.scene
    assert dragged.scene.width == pytest.approx(110e-6, abs=1e-18)  # it began as 99.00000000000001


def test_the_grid_is_the_same_after_the_left_edge_was_dragged(project):
    """All that was there before has the same cells, apart from rounding."""
    width, height, _ = dragged_size(project.scene, MovedEdges(-1, -1), -7e-6, -3e-6)
    moved = resize_scene(project, width, height, MovedEdges(-1, -1)).project
    before, after = rasterize(project.scene), rasterize(moved.scene)
    x, y = (round(size / 55e-9) for size in (width - 99e-6, height - 33e-6))  # [cells]
    assert (x, y) == (120, 60)
    for name in ("coefficient", "reflective_mask", "damping"):
        old, new = (
            getattr(grid, name)[grid.layout.visible_slices].astype(float)
            for grid in (before, after)
        )
        np.testing.assert_allclose(new[x:, y:], old, atol=1e-6)


def test_an_edge_that_comes_back_changes_nothing(project):
    """Also if the width isn't quite round, as in a new Project: 9.900000000000001e-05 m."""
    assert project.scene.width != 99e-6
    for edges in (LEFT, RIGHT, *CORNERS):
        width, height, _ = dragged_size(project.scene, edges, 1e-8, -1e-8)
        assert resize_scene(project, width, height, edges).project == project


def test_without_rounding_the_edge_follows_exactly(project):
    for edges, way in ((RIGHT, 1.23456e-6), (LEFT, -1.23456e-6)):
        width, _, _ = dragged_size(project.scene, edges, way, 0.0, exact=True)
        assert width == pytest.approx(100.23456e-6, abs=1e-18)


@pytest.mark.parametrize("edges", [LEFT, RIGHT, BOTTOM, TOP, *CORNERS])
@pytest.mark.parametrize("cell_size", [55e-9, 1e-7, 1.3e-7])  # [m]
@pytest.mark.parametrize("exact", [False, True])
def test_a_scene_stays_at_least_one_cell_large(project, edges, cell_size, exact):
    project = replace(project, scene=replace(project.scene, width=99.034e-6, cell_size=cell_size))
    for scale_positions in (False, True):
        width, height, limited = dragged_size(
            project.scene, edges, -edges.x, -edges.y, scale_positions, exact
        )  # 1 m
        assert limited
        for size, edge, before in ((width, edges.x, 99.034e-6), (height, edges.y, 33e-6)):
            # as near to one cell as whole tidy steps lead, and whole cells if nodes move
            steps = 11 if edge < 0 and not scale_positions else 1
            assert cell_size <= size <= cell_size + steps * 1e-7 if edge else size == before
        resize_scene(project, width, height, edges, scale_positions)  # possible
    with pytest.raises(ProjectError):
        resize_scene(project, 0.9 * cell_size, 33e-6, edges)


@pytest.mark.parametrize("edges", [LEFT, RIGHT, BOTTOM, TOP, *CORNERS])
def test_with_scaled_positions_every_edge_does_what_a_typed_size_does(project, edges):
    """All nodes keep their fraction of the size, so it makes no difference which Edge it was."""
    width, height, _ = dragged_size(project.scene, edges, edges.x * 99e-6, edges.y * 33e-6, True)
    edit = resize_scene(project, width, height, edges, scale_positions=True)
    assert edit.project == resize_scene(project, width, height, scale_positions=True).project
    for before, after in zip(project.scene.sources, edit.project.scene.sources, strict=True):
        assert after.pose.x / width == pytest.approx(before.pose.x / 99e-6, rel=1e-12)
        assert after.pose.y / height == pytest.approx(before.pose.y / 33e-6, rel=1e-12)
    # what stays on the screen is the opposite Edge
    grown = (width - 99e-6, height - 33e-6)
    shift = (grown[0] * (edges.x < 0), grown[1] * (edges.y < 0))
    assert edit.coordinate_shift == pytest.approx(shift, abs=1e-18)


def test_what_ends_up_outside_stays_in_the_project(project):
    for edges, way in ((RIGHT, -80e-6), (LEFT, 80e-6)):
        width, height, _ = dragged_size(project.scene, edges, way, 0.0)
        moved = resize_scene(project, width, height, edges).project
        assert width == pytest.approx(19e-6, abs=0.5e-6) and len(all_poses(moved)) == len(
            all_poses(project)
        )
        assert any(not 0 <= pose.x <= width for pose in all_poses(moved))
        rasterize(moved.scene)


def test_a_document_adds_up_the_shifts_and_undo_takes_them_back(project):
    document = Document(project)
    assert document.coordinate_shift == (0.0, 0.0)
    document.apply(resize_scene(project, 104e-6, 33e-6, LEFT))
    document.apply(resize_scene(document.project, 105e-6, 30e-6, MovedEdges(1, -1)))
    assert document.coordinate_shift == pytest.approx((5e-6, -3e-6), abs=1e-18)
    document.apply(delete_node(document.project, element(0)))
    assert document.coordinate_shift == pytest.approx((5e-6, -3e-6), abs=1e-18)
    document.undo()
    document.undo()
    assert document.coordinate_shift == pytest.approx((5e-6, 0.0), abs=1e-18)
    document.undo()
    assert document.coordinate_shift == (0.0, 0.0) and document.project == project
    document.redo()
    assert document.coordinate_shift == pytest.approx((5e-6, 0.0), abs=1e-18)
    document.open(project)
    assert document.coordinate_shift == (0.0, 0.0)
