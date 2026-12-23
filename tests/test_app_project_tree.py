"""The entries of the Project tree and the derived values with their warnings (SPEC §3.3, §6)."""

from dataclasses import replace

import pytest
from gui_fakes import FAKE_CALIBRATION

from wave_dojo.app import (
    SCENE_PATH,
    SIMULATION_PATH,
    BuilderItem,
    NodeGroup,
    NodePath,
    add_node,
    builder_node,
    derived_values,
    estimate_precompute,
    new_project,
    overlap_texts,
    placed_element_paths,
    tree_entries,
    tree_names,
)
from wave_dojo.app.number_text import format_memory
from wave_dojo.model import (
    AxisEntry,
    CustomIndexMaterial,
    GaussianBeam,
    LibraryMaterial,
    OpticalAxis,
    Pose,
    Probe,
)
from wave_dojo.raster import rasterize

ELEMENTS, SOURCES = NodeGroup.OPTICAL_ELEMENTS, NodeGroup.SOURCES


def project_with(*nodes):
    project = new_project(1024)
    for node in nodes:
        project = add_node(project, node).project
    return project


def element(item, x=20e-6, y=10e-6, **changes):
    """One of the builder's nodes at x, y [m]."""
    return replace(builder_node(item, new_project(1024).scene, x, y), **changes)


def on_an_axis(*elements):
    entries = tuple(AxisEntry(gap=1e-6, element=replace(node, pose=None)) for node in elements)
    return OpticalAxis(name="Axis", pose=Pose(5e-6, 5e-6), entries=entries)


def outline(entries):
    """The texts of the tree, with those below each."""
    return [
        (entry.text, outline(entry.children)) if entry.children else entry.text for entry in entries
    ]


def test_an_empty_project_has_the_scene_and_the_settings():
    entries = tree_entries(new_project(1024))
    assert outline(entries) == ["Scene", "Simulation", "Display"]
    assert not any(entry.can_be_renamed for entry in entries)


def test_groups_appear_with_their_first_entry_and_attached_elements_under_their_axis():
    lens = element(BuilderItem.PLANO_CONVEX_LENS, name="Relay")
    project = project_with(
        element(BuilderItem.POINT_SOURCE, name="Lamp"),
        element(BuilderItem.CIRCLE, name="Ball"),
        on_an_axis(lens),
        Probe(name="Screen", pose=Pose(5e-6, 5e-6), length=1e-6),
    )
    entries = tree_entries(project)
    assert outline(entries)[3:] == [
        ("Sources", ["Lamp"]),
        ("Optical Elements", ["Ball", ("Axis", ["Relay"])]),
        ("Probes", ["Screen"]),
    ]
    group = entries[4]
    assert group.path is None and not group.can_be_renamed
    axis = group.children[1]
    assert axis.path == NodePath(ELEMENTS, 1)
    assert axis.children[0].path == NodePath(ELEMENTS, 1, 0)
    assert axis.children[0].kind == "Lens"
    assert axis.children[0].can_be_renamed


def test_equal_and_missing_names_are_told_apart():
    project = project_with(
        element(BuilderItem.CIRCLE, name="Ball"),
        element(BuilderItem.CIRCLE, name=""),
        element(BuilderItem.CIRCLE, name="Ball"),
        element(BuilderItem.RECTANGLE, name=""),
    )
    names = [tree_names(project)[NodePath(ELEMENTS, index)] for index in range(4)]
    assert names == ["Ball #1", "Circle", "Ball #2", "Rectangle"]
    ball, circle = tree_entries(project)[3].children[:2]
    assert (ball.name, circle.name) == ("Ball", "")  # what a rename starts from


def test_an_entry_says_what_is_set_at_its_node_and_whether_the_waves_ignore_it():
    lens = element(BuilderItem.PLANO_CONVEX_LENS, name="Relay")
    axis = replace(on_an_axis(lens, replace(lens, enabled=False)), enabled=False)
    project = project_with(element(BuilderItem.POINT_SOURCE, name="Lamp"), axis)
    scene, *_, sources, elements = tree_entries(project)
    for always_on in (scene, sources, elements):
        assert always_on.enabled is None and not always_on.is_off
    lamp, rail = sources.children[0], elements.children[0]
    assert (lamp.enabled, lamp.is_off, lamp.tooltip) == (True, False, "Lamp (Point Source)")
    assert (rail.enabled, rail.is_off) == (False, True)
    assert rail.tooltip == "Axis (Optical Axis), switched off"
    first, second = rail.children
    assert (first.enabled, first.is_off) == (True, True)
    assert first.tooltip == "Relay (Lens), off with its Optical Axis"
    assert (second.enabled, second.is_off) == (False, True)
    assert second.tooltip == "Relay (Lens), switched off"


def overlapping_project():
    """An Optical Axis stands before two overlapping shapes, which shifts their indices."""
    return project_with(
        on_an_axis(element(BuilderItem.CIRCLE, name="Far"), element(BuilderItem.CIRCLE)),
        element(BuilderItem.RECTANGLE, name="Below"),
        element(BuilderItem.CIRCLE, name="Above"),
    )


def test_an_overlap_names_the_elements_of_the_rasterizer():
    project = overlapping_project()
    placed = project.scene.placed_optical_elements()
    assert len(placed_element_paths(project)) == len(placed) == 4
    overlaps = rasterize(project.scene).overlaps
    sentence = "Above overlaps Below and wins there, because it is lower in the Project tree."
    assert sentence in overlap_texts(project, overlaps)
    above, far = NodePath(ELEMENTS, 2), NodePath(ELEMENTS, 0, 0)
    assert overlap_texts(project, overlaps, only=above) == (sentence,)
    assert sentence not in overlap_texts(project, overlaps, only=far)
    for path in (SCENE_PATH, SIMULATION_PATH, above):
        warnings = derived_values(project, path, "", overlaps).warnings
        assert sentence in warnings


def texts(project, path, estimate=None, overlaps=()):
    estimate = estimate or estimate_precompute(project, FAKE_CALIBRATION)
    values = derived_values(project, path, estimate, overlaps)
    return {value.label: value.text for value in values.values}, values.warnings


def test_the_grid_and_the_costs():
    values, warnings = texts(project_with(), SCENE_PATH)
    assert values["Cell size"] == "0.055 µm"
    assert values["Grid"].startswith("1,020 × ")
    assert values["Cells per wavelength in the densest Material"] == "10.0 (n = 1)"
    estimate = estimate_precompute(project_with(), FAKE_CALIBRATION)
    assert values["GPU memory"] == format_memory(estimate.total_gpu_memory)
    checkpoint_text = values["Checkpoint memory"]
    assert checkpoint_text.startswith(format_memory(estimate.checkpoint_memory))
    assert "Checkpoint" in checkpoint_text
    assert values["Precompute time"].startswith("about ")
    assert values["Longest seek"].startswith("up to ")
    assert warnings == ()


def test_the_costs_before_the_machine_is_measured():
    project = project_with()
    values, _ = texts(project, SIMULATION_PATH, estimate_precompute(project))
    assert values["Precompute time"] == values["Longest seek"] == "not measured yet"


def test_a_coarse_grid_warns_at_the_scene_and_at_the_element_that_causes_it():
    dense = CustomIndexMaterial(refractive_index=2.5)
    project = project_with(
        element(BuilderItem.CIRCLE, material=dense), element(BuilderItem.CIRCLE, x=40e-6)
    )
    values, warnings = texts(project, SCENE_PATH)
    assert values["Cells per wavelength in the densest Material"] == "4.0 (n = 2.5)"
    assert len(warnings) == 1 and "Only 4.0 cells per wavelength" in warnings[0]
    values, own_warnings = texts(project, NodePath(ELEMENTS, 0))
    assert values == {"n at 0.55 µm": "2.5000", "Cells per wavelength inside": "4.0"}
    assert own_warnings == warnings
    _, other_warnings = texts(project, NodePath(ELEMENTS, 1))
    assert other_warnings == ()


def test_a_scene_without_an_estimate_still_shows_its_grid():
    values, warnings = texts(project_with(), SCENE_PATH, "Too many steps.")
    assert "Grid" in values and "Precompute time" not in values
    assert warnings == ("Too many steps.",)


@pytest.mark.parametrize("path", [None, NodePath(NodeGroup.DISPLAY), NodePath(SOURCES, 0)])
def test_the_others_have_no_derived_values(path):
    project = project_with(element(BuilderItem.POINT_SOURCE))
    assert texts(project, path) == ({}, ())


@pytest.mark.parametrize("wavelength", [None, 440e-9])
def test_a_focused_gaussian_beam_shows_where_it_should_be_brightest(wavelength):
    """By hand for w₀ = 8 λ and d = 20, 30 and 40 λ, with λ what the Source emits. The simulated
    peak and exact diffraction are in the notes of WP1.6: 19.06, 28.04 and 36.6 λ, and 19.64,
    29.02 and 37.94 λ."""
    emitted = wavelength or 550e-9  # [m]
    beam = element(BuilderItem.GAUSSIAN_BEAM, wavelength=wavelength)
    for focus, expected in ((20, 19.804), (30, 29.347), (40, 38.477)):  # [λ]
        shape = GaussianBeam(waist=8 * emitted, focus_distance=focus * emitted)
        assert shape.expected_peak_distance(emitted) / emitted == pytest.approx(expected, abs=1e-3)
        project = project_with(replace(beam, shape=shape))
        values, _ = texts(project, NodePath(SOURCES, 0))
        micrometres = expected * emitted / 1e-6  # [µm]
        shown = values.pop("Expected peak")
        assert values == {}
        assert float(shown.removesuffix(" µm from the Source")) == pytest.approx(
            micrometres, rel=1e-3
        )
    collimated = project_with(beam)
    assert texts(collimated, NodePath(SOURCES, 0))[0] == {}


# ============================================
# DIFFERENT WAVELENGTHS (WP2.5b)
# ============================================


def notes(project, path):
    estimate = estimate_precompute(project, FAKE_CALIBRATION)
    return derived_values(project, path, estimate, ()).notes


def with_waves(*wavelengths):
    """A Lens of glass and a Point Source for each wavelength [m]."""
    sources = (
        element(BuilderItem.POINT_SOURCE, name=f"S{index}", wavelength=wavelength)
        for index, wavelength in enumerate(wavelengths)
    )
    return project_with(element(BuilderItem.BICONVEX_LENS, x=40e-6), *sources)


def test_differing_wavelengths_are_noted_wherever_glass_or_a_wavelength_is_shown():
    different = with_waves(None, 450e-9)
    for path in (SCENE_PATH, NodePath(ELEMENTS, 0), NodePath(SOURCES, 1)):
        text = " ".join(notes(different, path))
        assert "0.55 µm" in text, path
    assert notes(different, NodePath(SOURCES, 0)) == ()  # it has the wavelength n is for
    alike = with_waves(None, 550e-9)
    for path in (SCENE_PATH, SIMULATION_PATH, NodePath(SOURCES, 1)):
        assert notes(alike, path) == ()
    (note,) = notes(alike, NodePath(ELEMENTS, 0))
    assert note.startswith("The expected focus")  # which has nothing to do with it


def test_the_abbe_number_of_a_glass_is_shown_and_an_exaggerated_one_noted():
    def lens_of(material):
        return project_with(element(BuilderItem.BICONVEX_LENS, material=material))

    path = NodePath(ELEMENTS, 0)
    for name, abbe_number in (("N-BK7", "64.2"), ("N-SF11", "25.7")):
        project = lens_of(LibraryMaterial(name=name))
        assert texts(project, path)[0]["Abbe number"] == abbe_number
        assert not any("real glass" in note for note in notes(project, path))
    for abbe_number, is_noted in ((None, False), (20.0, False), (19.9, True), (10.0, True)):
        project = lens_of(CustomIndexMaterial(refractive_index=1.7, abbe_number=abbe_number))
        assert "Abbe number" not in texts(project, path)[0]  # it has a field
        found = [note for note in notes(project, path) if "real glass" in note]
        assert len(found) == is_noted
        assert not is_noted or f"an Abbe number of {abbe_number:g}." in found[0]


def test_the_scene_shows_which_wavelength_sets_the_grid_and_the_longer_average():
    values, _ = texts(with_waves(None, 450e-9), SCENE_PATH)
    assert "0.45 µm" in values["Shortest wavelength"] and "S1" in values["Shortest wavelength"]
    assert values["Intensity averaged over"].startswith("10 Periods")  # the limit: a beat takes 4.5
    alike, _ = texts(with_waves(None, None), SCENE_PATH)
    assert "Shortest wavelength" not in alike and "Intensity averaged over" not in alike


def test_a_wave_too_long_for_the_sponge_layer_warns():
    _, warnings = texts(with_waves(2.4 * 550e-9), SCENE_PATH)
    assert warnings == ()
    _, warnings = texts(with_waves(2.6 * 550e-9), SCENE_PATH)
    assert len(warnings) == 1 and "absorb" in warnings[0].lower()
