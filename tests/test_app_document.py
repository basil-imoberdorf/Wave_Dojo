"""The open document: undo history, selection, saved state and listeners (WP2.1, ADR 0006)."""

import random
from dataclasses import replace

import pytest

from wave_dojo.app import (
    DISPLAY_PATH,
    SCENE_PATH,
    SIMULATION_PATH,
    BuilderItem,
    Change,
    Document,
    NodeGroup,
    NodePath,
    add_node,
    builder_node,
    delete_node,
    duplicate_node,
    move_node_down,
    move_node_up,
    new_project,
    node_at,
    rename_node,
    replace_node,
    with_design_wavelength,
)
from wave_dojo.model import AxisEntry, OpticalAxis, Pose, Probe, Project

STEP = 1e-7  # [m] one tidy step at 550 nm
LENS = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
CIRCLE = NodePath(NodeGroup.OPTICAL_ELEMENTS, 1)


def starting_project() -> Project:
    """A Lens, a Circle, an Optical Axis with two elements, a Source and a Probe."""
    project = new_project(1800)
    for item in (BuilderItem.BICONVEX_LENS, BuilderItem.CIRCLE, BuilderItem.POINT_SOURCE):
        project = add_node(project, builder_node(item, project.scene, 2e-5, 1.65e-5)).project
    entries = tuple(
        AxisEntry(gap=3e-6, element=replace(node, pose=None, name=f"Attached {node.name}"))
        for node in project.scene.optical_elements
    )
    project = add_node(project, OpticalAxis(pose=Pose(5e-5, 1e-5, 0.2), entries=entries)).project
    return add_node(project, Probe(pose=Pose(6e-5, 1e-5), length=1e-5)).project


@pytest.fixture
def document() -> Document:
    return Document(starting_project())


def nudge(document: Document, path: NodePath, x_steps: int = 1) -> None:
    """One arrow-key move, as the views will do it."""
    node = node_at(document.project, path)
    pose = replace(node.pose, x=node.pose.x + x_steps * STEP)
    edit = replace_node(document.project, path, replace(node, pose=pose), label="Move")
    document.apply(edit, merge_key=("arrow keys", path))


def set_gain(document: Document, gain: float) -> None:
    document.set_display(replace(document.project.display, gain=gain))


def undo_count(document: Document) -> int:
    count = 0
    while document.undo_label is not None:
        document.undo()
        count += 1
    return count


# ============================================
# Undo and redo
# ============================================


def every_path(project: Project) -> list[NodePath]:
    """All nodes in the lists of the Scene, attached elements included."""
    scene = project.scene
    paths = [
        NodePath(group, index)
        for group in (NodeGroup.SOURCES, NodeGroup.OPTICAL_ELEMENTS, NodeGroup.PROBES)
        for index in range(len(getattr(scene, group)))
    ]
    paths += [
        NodePath(NodeGroup.OPTICAL_ELEMENTS, index, attached)
        for index, element in enumerate(scene.optical_elements)
        if isinstance(element, OpticalAxis)
        for attached in range(len(element.entries))
    ]
    return paths


def random_edit(document: Document, generator: random.Random) -> None:
    """Change the document in one random way: any edit operation, the Display or the selection."""
    project = document.project
    scene = project.scene
    paths = every_path(project)
    path = generator.choice(paths) if paths else None
    x, y = generator.uniform(0, scene.width), generator.uniform(0, scene.height)  # [m]
    if path is None or generator.random() < 0.25:
        item = generator.choice(list(BuilderItem))
        document.apply(add_node(project, builder_node(item, scene, x, y)))
        return
    movable = not path.is_attached
    match generator.randrange(10):
        case 0:
            document.apply(delete_node(project, path))
        case 1:
            document.apply(duplicate_node(project, path))
        case 2:
            document.apply(rename_node(project, path, generator.choice(["", "Stop", "Lens 1"])))
        case 3:
            document.apply(move_node_up(project, path))
        case 4:
            document.apply(move_node_down(project, path))
        case 5 if movable:
            moved = replace(node_at(project, path), pose=Pose(x, y, generator.uniform(-3, 3)))
            document.apply(replace_node(project, path, moved))
        case 6 if movable:
            nudge(document, path, generator.choice([-1, 1]))
        case 7:
            wavelength = generator.uniform(4e-7, 9e-7)  # [m]
            changed = with_design_wavelength(scene, wavelength)
            document.apply(replace_node(project, SCENE_PATH, changed))
        case 8:
            set_gain(document, generator.uniform(0.1, 10))
        case _:
            document.select(path)


@pytest.mark.parametrize("seed", range(30))
def test_undoing_and_redoing_everything_after_any_edits(seed):
    generator = random.Random(seed)
    first = starting_project()
    document = Document(first)
    for _ in range(60):
        random_edit(document, generator)
        if generator.random() < 0.15:
            document.undo()
        if generator.random() < 0.1:
            document.redo()
    while document.redo_label is not None:
        document.redo()
    last, last_selection = document.project, document.selection
    display = last.display

    steps = [last]
    while document.undo_label is not None:
        document.undo()
        steps.append(document.project)
        if document.selection is not None:
            node_at(document.project, document.selection)  # raises if it isn't there
    assert len(steps) > 10
    assert document.project == replace(first, display=display)
    assert not document.has_unsaved_changes
    for before, after in zip(steps, steps[1:], strict=False):
        assert before != after  # every undo did something

    for expected in reversed(steps[:-1]):
        document.redo()
        assert document.project == expected
    assert document.redo_label is None
    assert (document.project, document.selection) == (last, last_selection)


def test_undo_and_redo_at_the_ends_do_nothing(document):
    before = document.project
    document.undo()
    document.redo()
    assert document.project == before
    assert document.undo_label is document.redo_label is None


def test_undo_restores_the_selection_from_before_the_edit(document):
    document.select(LENS)
    document.apply(delete_node(document.project, LENS))
    assert document.selection is None
    document.select(LENS)  # now the Circle
    document.undo()
    assert document.selection == LENS
    assert node_at(document.project, LENS).name == "Lens 1"
    document.redo()
    assert document.selection == LENS


def test_labels_and_a_new_edit_after_undo(document):
    document.apply(rename_node(document.project, LENS, "Collimator"))
    document.apply(delete_node(document.project, CIRCLE))
    assert (document.undo_label, document.redo_label) == ("Delete Circle 1", None)
    document.undo()
    assert (document.undo_label, document.redo_label) == ("Rename Lens 1", "Delete Circle 1")
    document.apply(duplicate_node(document.project, LENS))
    assert (document.undo_label, document.redo_label) == ("Duplicate Collimator", None)


def test_an_edit_that_changes_nothing_leaves_no_entry_and_keeps_redo(document):
    document.apply(delete_node(document.project, CIRCLE))
    document.undo()
    lens = node_at(document.project, LENS)
    document.apply(replace_node(document.project, LENS, replace(lens)))
    document.apply(move_node_up(document.project, LENS))
    assert document.undo_label is None
    assert document.redo_label == "Delete Circle 1"
    assert document.selection == LENS


def test_an_edit_with_a_wrong_selection_is_refused(document):
    edit = replace(delete_node(document.project, LENS), selection=NodePath(NodeGroup.SOURCES, 5))
    before = document.project
    with pytest.raises(LookupError):
        document.apply(edit)
    with pytest.raises(LookupError):
        document.select(NodePath(NodeGroup.SOURCES, 5))
    assert document.project == before
    assert document.undo_label is None


# ============================================
# Display settings
# ============================================


def test_undo_after_a_gain_change_keeps_the_gain(document):
    document.apply(delete_node(document.project, LENS))
    set_gain(document, 4.0)
    assert document.undo_label == "Delete Lens 1"
    document.undo()
    assert document.project.display.gain == 4.0
    set_gain(document, 5.0)
    document.redo()
    assert document.project.display.gain == 5.0


def test_editing_the_display_node_stays_out_of_the_history(document):
    display = replace(document.project.display, gain=3.0)
    document.apply(replace_node(document.project, DISPLAY_PATH, display))
    assert document.project.display.gain == 3.0
    assert document.selection == DISPLAY_PATH
    assert document.undo_label is None
    assert not document.has_unsaved_changes


# ============================================
# Merging arrow-key moves
# ============================================


def test_consecutive_moves_of_one_node_are_one_edit(document):
    before = document.project
    for _ in range(5):
        nudge(document, LENS)
    set_gain(document, 2.0)  # not an edit, so it doesn't come between them
    nudge(document, LENS)
    moved = node_at(document.project, LENS).pose.x - node_at(before, LENS).pose.x  # [m]
    assert moved == pytest.approx(6 * STEP)
    document.undo()
    assert document.project.scene == before.scene
    document.redo()
    assert node_at(document.project, LENS).pose.x == pytest.approx(2e-5 + 6 * STEP)


def test_another_node_another_edit_or_undo_starts_a_new_edit(document):
    nudge(document, LENS)
    nudge(document, CIRCLE)
    nudge(document, LENS)
    document.apply(rename_node(document.project, LENS, "Collimator"))
    nudge(document, LENS)
    document.undo()
    nudge(document, LENS)
    assert undo_count(document) == 5


def test_selecting_in_between_starts_a_new_edit(document):
    nudge(document, LENS)
    document.select(CIRCLE)
    document.select(LENS)
    nudge(document, LENS)
    assert undo_count(document) == 2


def test_moves_that_cancel_out_leave_no_entry(document):
    project = document.project
    lens = node_at(project, LENS)
    away = replace(lens, pose=replace(lens.pose, x=1e-5))
    for node in (away, lens):
        document.apply(replace_node(document.project, LENS, node), merge_key="arrows")
    assert document.project == project
    assert document.undo_label is None
    assert document.selection == LENS


# ============================================
# Saved state
# ============================================


def test_undoing_to_the_saved_state_clears_unsaved_changes(document):
    assert not document.has_unsaved_changes
    document.apply(delete_node(document.project, LENS))
    assert document.has_unsaved_changes
    document.mark_saved()
    assert not document.has_unsaved_changes
    document.undo()
    assert document.has_unsaved_changes
    document.redo()
    assert not document.has_unsaved_changes


def test_typing_the_saved_value_again_clears_unsaved_changes(document):
    settings = document.project.simulation
    longer = replace(settings, duration=2 * settings.duration)
    document.apply(replace_node(document.project, SIMULATION_PATH, longer))
    assert document.has_unsaved_changes
    document.apply(replace_node(document.project, SIMULATION_PATH, settings))
    assert not document.has_unsaved_changes


def test_saving_between_two_moves_keeps_the_saved_state_reachable(document):
    nudge(document, LENS)
    document.mark_saved()
    nudge(document, LENS)
    assert document.has_unsaved_changes
    document.undo()
    assert not document.has_unsaved_changes


def test_display_changes_are_not_unsaved_changes(document):
    set_gain(document, 9.0)
    assert not document.has_unsaved_changes


def test_a_recovery_copy_counts_as_unsaved_until_it_is_saved():
    document = Document(starting_project(), saved=False)
    assert document.has_unsaved_changes
    document.mark_saved()
    assert not document.has_unsaved_changes


# ============================================
# Opening and listeners
# ============================================


def test_open_starts_a_new_history(document):
    document.apply(delete_node(document.project, LENS))
    document.select(LENS)
    other = new_project(1200)
    document.open(other)
    assert document.project == other
    assert document.undo_label is document.selection is None
    assert not document.has_unsaved_changes


def test_listeners_hear_what_changed(document):
    changes = []
    document.add_listener(changes.append)

    document.select(LENS)
    assert changes.pop() == Change.SELECTION
    document.select(LENS)
    set_gain(document, document.project.display.gain)
    assert changes == []
    set_gain(document, 2.0)
    assert changes.pop() == Change.DISPLAY
    document.apply(rename_node(document.project, LENS, "Collimator"))
    assert changes.pop() == Change.SCENE | Change.HISTORY | Change.SAVED_STATE
    document.apply(delete_node(document.project, LENS))
    assert changes.pop() == Change.SCENE | Change.HISTORY | Change.SELECTION
    document.mark_saved()
    assert changes.pop() == Change.SAVED_STATE
    longer = replace(document.project.simulation, duration=1e-12)
    document.apply(replace(replace_node(document.project, SIMULATION_PATH, longer), selection=None))
    assert changes.pop() == Change.SIMULATION | Change.HISTORY | Change.SAVED_STATE
    document.open(document.project)
    assert Change.OPENED in changes.pop()
    assert changes == []

    document.remove_listener(changes.append)
    document.select(LENS)
    assert changes == []


def test_a_listener_sees_the_new_state_and_may_change_the_document(document):
    seen = []

    def deselect_everything(change: Change) -> None:
        seen.append((change, document.selection))
        document.select(None)

    document.add_listener(deselect_everything)
    document.select(LENS)
    assert seen == [(Change.SELECTION, LENS), (Change.SELECTION, None)]
    assert document.selection is None
