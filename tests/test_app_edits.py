"""The edit operations and their paths (WP2.1), and what a Precompute depends on (SPEC §4.1)."""

import math
from dataclasses import replace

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
    axis_entry_at,
    builder_node,
    delete_node,
    duplicate_node,
    move_node_down,
    move_node_up,
    new_project,
    node_at,
    rename_node,
    replace_node,
    simulation_inputs,
)
from wave_dojo.model import (
    AxisEntry,
    BasicShape,
    Circle,
    CustomIndexMaterial,
    OpticalAxis,
    Pose,
    Probe,
    Project,
    ProjectError,
    Rectangle,
)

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
        duplicate_node(project, NodePath(NodeGroup.SOURCES, 0)),
        replace_node(project, SCENE_PATH, replace(scene, cell_size=scene.cell_size / 2)),
        replace_node(project, SCENE_PATH, replace(scene, width=scene.width / 2)),
        replace_node(project, SIMULATION_PATH, replace(simulation, duration=1e-13)),
        replace_node(project, SIMULATION_PATH, replace(simulation, checkpoint_budget=10**9)),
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
