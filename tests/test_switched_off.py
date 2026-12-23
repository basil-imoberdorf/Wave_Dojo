"""What is Switched off is left out of the waves, and of all that is said about them (SPEC §5, §6,
WP3.8).

The acceptance criteria tested here:
- with a node off, the waves are the same bits as in a Scene without it, with the same cell size
  and duration,
- off and on again gives an equal Project, and the kept Checkpoints count again (the latter in
  test_app_precompute_controller.py).

The Scene "without" a node is made with ``replace`` and not with ``delete_node``, which would change
the cell size with the shortest wavelength, and round the Gaps of an Optical Axis.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from wave_dojo.app import (
    NodeGroup,
    NodePath,
    Simulation,
    cells_per_wavelength,
    estimate_precompute,
    fixed_value_range,
    gpu_memory_estimate,
    maximum_refractive_index,
    maximum_source_amplitude,
    node_at,
    placed_element_paths,
    simulation_inputs,
    switch_node,
)
from wave_dojo.app.project_tree import listed_paths
from wave_dojo.model import (
    AbsorbingMaterial,
    AxisEntry,
    BasicShape,
    Circle,
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    Lens,
    LineSource,
    OpticalAxis,
    PointSource,
    Pose,
    Probe,
    Project,
    Rectangle,
    Scene,
    SimulationSettings,
    Source,
)
from wave_dojo.raster import rasterize
from wave_dojo.raster.rasterize import rasterize_reference
from wave_dojo.solver import Quantity, stable_time_step

WAVELENGTH = 1e-6  # [m] the Design Wavelength
CELL = 0.08e-6  # [m] 10 cells per wavelength of the Source with the shortest one, 0.8 µm
STEPS = 360  # [-]
ELEMENTS, SOURCES, PROBES = NodeGroup.OPTICAL_ELEMENTS, NodeGroup.SOURCES, NodeGroup.PROBES
GLASS = CustomIndexMaterial(refractive_index=1.5)
DENSE = CustomIndexMaterial(refractive_index=2.2)


def continuous(wavelength: float) -> ContinuousWave:
    return ContinuousWave.with_default_ramp(wavelength)


def busy_project() -> Project:
    """90 × 70 cells with every kind of node. Each of them changes the waves, except the Probe. Two
    elements overlap. The two Continuous Waves beat, which sets how long the Intensity is averaged,
    and one of them has both the shortest wavelength and the largest amplitude."""
    axis = OpticalAxis(
        name="Rail",
        pose=Pose(30 * CELL, 38 * CELL, 0.1),
        entries=(
            AxisEntry(
                gap=2 * CELL,
                element=Lens(
                    radius_1=40 * CELL,
                    radius_2=math.inf,
                    centre_thickness=6 * CELL,
                    clear_aperture=30 * CELL,
                    material=GLASS,
                ),
            ),
            AxisEntry(
                gap=4 * CELL,
                element=BasicShape(
                    geometry=Rectangle(width=5 * CELL, height=9 * CELL), material=DENSE
                ),
            ),
        ),
    )
    scene = Scene(
        width=90 * CELL,
        height=70 * CELL,
        cell_size=CELL,
        design_wavelength=WAVELENGTH,
        optical_elements=(
            BasicShape(
                name="Ball",
                pose=Pose(24 * CELL, 20 * CELL),
                geometry=Circle(radius=7 * CELL),
                material=GLASS,
            ),
            axis,
            BasicShape(
                name="Stop",
                pose=Pose(29 * CELL, 18 * CELL),
                geometry=Rectangle(width=4 * CELL, height=14 * CELL),
                material=AbsorbingMaterial(damping=4e14),
            ),
            CurvedMirror(
                name="Mirror",
                pose=Pose(75 * CELL, 40 * CELL),
                radius=-60 * CELL,
                clear_aperture=40 * CELL,
                thickness=3 * CELL,
            ),
        ),
        sources=(
            Source(
                name="Wall",
                pose=Pose(8 * CELL, 38 * CELL),
                amplitude=1.0,
                shape=LineSource(length=40 * CELL, one_sided=True),
                time_signal=continuous(WAVELENGTH),
            ),
            Source(
                name="Blue",
                pose=Pose(12 * CELL, 12 * CELL),
                amplitude=-3.0,
                shape=PointSource(),
                time_signal=continuous(0.8e-6),
                wavelength=0.8e-6,
            ),
        ),
        probes=(Probe(name="Screen", pose=Pose(60 * CELL, 35 * CELL), length=20 * CELL),),
    )
    duration = STEPS * stable_time_step(CELL)  # [s]
    return Project(scene=scene, simulation=SimulationSettings(duration=duration))


def without(project: Project, path: NodePath) -> Project:
    """The Project without a node, everything else exactly where it was: every Optical Axis is
    taken apart into its elements with their Poses."""
    scene = project.scene
    placed = zip(placed_element_paths(project), scene.placed_optical_elements(), strict=True)
    return replace(
        project,
        scene=replace(
            scene,
            optical_elements=tuple(
                element
                for element_path, element in placed
                if path not in (element_path, replace(element_path, attached_index=None))
            ),
            sources=tuple(
                source
                for index, source in enumerate(scene.sources)
                if path != NodePath(SOURCES, index)
            ),
        ),
    )


BUSY = busy_project()
WITH_AN_EFFECT = [path for path in listed_paths(BUSY) if path.group is not PROBES]
IDS = [f"{path.group} {path.index} {path.attached_index}" for path in WITH_AN_EFFECT]


def test_the_scene_of_these_tests_has_every_kind_of_node():
    assert len(WITH_AN_EFFECT) == 8 and len(set(BUSY.scene.source_wavelengths)) == 2
    assert len(rasterize(BUSY.scene).overlaps) == 1


# ============================================
# THE WAVES
# ============================================


@pytest.fixture(scope="module")
def states_of(solver_class):
    """A function that Precomputes a Project and returns the states of all its runs at three
    steps."""
    simulation = Simulation(solver_factory=solver_class, memory_limit=lambda held: 10**9)

    def states(project):
        assert simulation.precompute(project).completed
        states = []
        for step_number in (STEPS // 3, 2 * STEPS // 3, STEPS):
            simulation.seek(step_number)
            states += [solver.get_state() for solver in simulation.waves.solvers]
        return states

    yield states
    simulation.close()


@pytest.mark.parametrize("path", WITH_AN_EFFECT, ids=IDS)
def test_with_a_node_off_the_waves_are_those_of_a_scene_without_it(states_of, path):
    switched = switch_node(BUSY, path).project
    removed = without(BUSY, path)
    assert switched.scene.cell_size == removed.scene.cell_size == CELL
    assert switched.simulation == removed.simulation
    states = states_of(switched)
    for state, reference in zip(states, states_of(removed), strict=True):
        assert state.is_identical_to(reference)
    # with the node on, they are others
    with_it = states_of(BUSY)
    assert len(with_it) > len(states) or not any(
        state.is_identical_to(other) for state, other in zip(states[-2:], with_it[-2:], strict=True)
    )


@pytest.mark.parametrize("path", WITH_AN_EFFECT, ids=IDS)
def test_with_a_node_off_the_grid_and_the_overlaps_are_those_without_it(path):
    switched, removed = switch_node(BUSY, path).project, without(BUSY, path)
    for rasterizer in (rasterize, rasterize_reference):
        grid, reference = rasterizer(switched.scene), rasterizer(removed.scene)
        assert np.array_equal(grid.coefficient, reference.coefficient)
        assert np.array_equal(grid.reflective_mask, reference.reflective_mask)
        assert np.array_equal(grid.damping, reference.damping)
        # an Overlap names elements by their place in a list that is one shorter in the other Scene
        names = [
            [
                (placed[overlap.lower_index].name, placed[overlap.upper_index].name, overlap.area)
                for overlap in found.overlaps
            ]
            for found, placed in (
                (grid, switched.scene.placed_optical_elements()),
                (reference, removed.scene.placed_optical_elements()),
            )
        ]
        assert names[0] == names[1]


# ============================================
# WHAT A PRECOMPUTE DEPENDS ON
# ============================================


@pytest.mark.parametrize("path", WITH_AN_EFFECT, ids=IDS)
def test_a_node_that_is_off_is_no_part_of_the_inputs(path):
    switched = switch_node(BUSY, path).project
    assert simulation_inputs(switched) == simulation_inputs(without(BUSY, path))
    assert simulation_inputs(switched) != simulation_inputs(BUSY)
    again = switch_node(switched, path).project
    assert again == BUSY and simulation_inputs(again) == simulation_inputs(BUSY)


def test_moving_what_is_off_needs_no_precompute_but_its_place_on_an_axis_counts():
    ball, axis = NodePath(ELEMENTS, 0), NodePath(ELEMENTS, 1)
    for path in (ball, axis, NodePath(SOURCES, 1)):
        switched = switch_node(BUSY, path).project
        node = node_at(switched, path)
        nodes = list(getattr(switched.scene, path.group))
        nodes[path.index] = replace(node, pose=Pose(node.pose.x + 1e-6, node.pose.y))
        moved = replace(switched, scene=replace(switched.scene, **{path.group: tuple(nodes)}))
        assert simulation_inputs(moved) == simulation_inputs(switched)
    # a thicker Lens pushes the one behind it back, also while it is off
    lens = NodePath(ELEMENTS, 1, 0)
    switched = switch_node(BUSY, lens).project
    entries = list(node_at(switched, axis).entries)
    thicker = replace(entries[0].element, centre_thickness=9 * CELL)
    entries[0] = replace(entries[0], element=thicker)
    elements = list(switched.scene.optical_elements)
    elements[1] = replace(elements[1], entries=tuple(entries))
    changed = replace(switched, scene=replace(switched.scene, optical_elements=tuple(elements)))
    assert simulation_inputs(changed) != simulation_inputs(switched)


def test_a_probe_makes_no_difference_either_way():
    switched = switch_node(BUSY, NodePath(PROBES, 0)).project
    assert not switched.scene.probes[0].enabled
    assert simulation_inputs(switched) == simulation_inputs(BUSY)


# ============================================
# AN OPTICAL AXIS
# ============================================


def test_what_is_on_an_axis_that_is_off_is_off_and_keeps_its_own_setting():
    lens, axis = NodePath(ELEMENTS, 1, 0), NodePath(ELEMENTS, 1)
    lens_off = switch_node(BUSY, lens).project
    both_off = switch_node(lens_off, axis).project
    assert [element.enabled for element in lens_off.scene.placed_optical_elements()] == [
        True,
        False,
        True,
        True,
        True,
    ]
    own = [entry.element.enabled for entry in node_at(both_off, axis).entries]
    assert own == [False, True]
    assert [element.enabled for element in node_at(both_off, axis).placed_elements()] == [False] * 2
    assert switch_node(both_off, axis).project == lens_off


def test_the_list_of_placed_elements_stays_the_same():
    """An Overlap refers to an element by its place in it."""
    everything_off = BUSY
    for path in listed_paths(BUSY):
        everything_off = switch_node(everything_off, path).project
    before, after = (p.scene.placed_optical_elements() for p in (BUSY, everything_off))
    assert [replace(element, enabled=True) for element in after] == list(before)
    assert not any(element.enabled for element in after)
    assert placed_element_paths(everything_off) == placed_element_paths(BUSY)


# ============================================
# ESTIMATES, WARNINGS AND THE COLOUR SCALE
# ============================================


def test_the_estimates_leave_out_what_is_off():
    dense, wall = NodePath(ELEMENTS, 1, 1), NodePath(SOURCES, 0)
    assert maximum_refractive_index(BUSY.scene) == 2.2
    for path in (dense, NodePath(ELEMENTS, 1)):
        switched = switch_node(BUSY, path).project
        assert maximum_refractive_index(switched.scene) == 1.5
        assert cells_per_wavelength(switched.scene) == pytest.approx(10 / 1.5)
        assert estimate_precompute(BUSY).warnings and not estimate_precompute(switched).warnings
    for path in WITH_AN_EFFECT:
        switched, removed = switch_node(BUSY, path).project, without(BUSY, path)
        assert gpu_memory_estimate(switched.scene) == gpu_memory_estimate(removed.scene)
    long_wave = replace(BUSY.scene.sources[0], wavelength=3e-6)
    warned = replace(BUSY, scene=replace(BUSY.scene, sources=(long_wave, BUSY.scene.sources[1])))
    assert any("Absorbing Edges" in text for text in estimate_precompute(warned).warnings)
    silent = switch_node(warned, wall).project
    assert not any("Absorbing Edges" in text for text in estimate_precompute(silent).warnings)


def test_a_source_that_is_off_keeps_the_grid_and_the_colour_scale():
    blue = NodePath(SOURCES, 1)
    switched = switch_node(BUSY, blue).project
    assert switched.scene.shortest_wavelength == BUSY.scene.shortest_wavelength == 0.8e-6
    assert switched.scene.cell_size == BUSY.scene.cell_size
    assert maximum_source_amplitude(switched) == maximum_source_amplitude(BUSY) == 3.0
    for quantity in Quantity:
        ranges = [fixed_value_range(project, quantity, 1.0) for project in (switched, BUSY)]
        assert ranges[0] == ranges[1]
