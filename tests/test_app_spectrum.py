"""The Spectrum of a Scene (WP4.5): the model and its file, the colours of light, the resolution,
and the fields of the Properties panel. No Qt and no GPU."""

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from wave_dojo.app import (
    SCENE_PATH,
    BuilderItem,
    Document,
    NodeGroup,
    NodePath,
    PropertyEditor,
    add_node,
    automatic_colour,
    builder_node,
    colours_of_waves,
    delete_node,
    derived_values,
    duplicate_node,
    estimate_precompute,
    has_several_wavelengths,
    light_colour,
    line_colour,
    linear_light,
    mixed_colour,
    new_project,
    node_at,
    replace_node,
    resolution_notice,
    simulation_inputs,
    switch_node,
    wavelength_runs,
    with_design_wavelength,
    with_wavelength,
)
from wave_dojo.app import light_colours as light_colours_module
from wave_dojo.app.conversions import cells_per_vacuum_wavelength
from wave_dojo.app.properties import CELLS_PER_WAVELENGTH, spectrum_fields
from wave_dojo.model import (
    DEFAULT_SPECTRUM,
    SPECTRUM,
    ContinuousWave,
    GaussianBeam,
    ProjectError,
    Pulse,
    SpectrumEntry,
    WavePacket,
)
from wave_dojo.model.project_json import (
    load_project,
    project_from_dict,
    project_from_json,
    project_to_dict,
    project_to_json,
)

FOLDER = Path(__file__).parents[1]
DESIGN = 550e-9  # [m]
RED, GREEN, BLUE = 630e-9, 532e-9, 467e-9  # [m]
SOURCE, SECOND = NodePath(NodeGroup.SOURCES, 0), NodePath(NodeGroup.SOURCES, 1)


def project_with(*emitted, spectrum=DEFAULT_SPECTRUM, signal=ContinuousWave.with_default_ramp):
    """A Project with a focused beam for each of these: a wavelength [m], None or SPECTRUM."""
    project = new_project(1800)
    project = replace(project, scene=replace(project.scene, spectrum=spectrum))
    for wavelength in emitted:
        beam = builder_node(BuilderItem.GAUSSIAN_BEAM, project.scene, 5e-6, 16.5e-6)
        beam = replace(
            beam, shape=replace(beam.shape, focus_distance=30e-6), time_signal=signal(DESIGN)
        )
        project = add_node(project, with_wavelength(beam, wavelength, DESIGN)).project
    return project


def entries(*wavelengths, **changes):
    return tuple(SpectrumEntry(wavelength=wavelength, **changes) for wavelength in wavelengths)


def cells(project):
    return cells_per_vacuum_wavelength(project.scene)


class Desk:
    """A PropertyEditor on a document, following it as the window does."""

    def __init__(self, project, path):
        self.document = Document(project)
        self.document.select(path)
        self.editor = PropertyEditor(self.document)
        self.document.add_listener(lambda change: self.editor.follow_document())

    @property
    def project(self):
        return self.document.project

    @property
    def node(self):
        return node_at(self.project, self.editor.path)

    def field(self, name):
        return next(one for one in self.editor.fields() if one.path[-1] == name)

    def names(self):
        return [placed.path[-1] for placed in self.editor.fields()]

    def choose(self, label):
        options = [option.label for option in self.field("light").field.options]
        self.editor.choose(self.field("light"), options.index(label))

    def entry(self, index):
        return spectrum_fields(self.field("spectrum"), index)


# ============================================
# THE MODEL
# ============================================


def test_by_default_it_is_red_green_and_blue():
    scene = new_project(1800).scene
    assert [entry.wavelength for entry in scene.spectrum] == [RED, GREEN, BLUE]
    assert all(entry.enabled and entry.colour is None for entry in scene.spectrum)


@pytest.mark.parametrize(
    ("spectrum", "message"),
    [
        ((), "At least one"),
        (entries(RED, GREEN, enabled=False), "At least one"),
        (entries(RED, GREEN, RED), "twice"),
        (entries(BLUE, 467 * 1e-9), "twice"),  # differs in the last bit only
        ((RED,), "SpectrumEntry"),
    ],
)
def test_an_impossible_spectrum_is_refused(spectrum, message):
    with pytest.raises(ProjectError, match=message):
        replace(new_project(1800).scene, spectrum=spectrum)


def test_an_impossible_entry_or_source_is_refused():
    for wrong in ({"wavelength": 0.0}, {"wavelength": RED, "colour": "red"}):
        with pytest.raises(ProjectError):
            SpectrumEntry(**wrong)
    assert SpectrumEntry(wavelength=RED, colour="#FF00aa").colour == "#ff00aa"
    source = project_with(None).scene.sources[0]
    for wrong in ({"wavelength": "white"}, {"colour": "#ff0000"}):
        with pytest.raises(ProjectError):
            replace(source, **wrong)
    with pytest.raises(ProjectError, match="wavelength of its own"):
        replace(source, wavelength=SPECTRUM, colour="#ff0000")
    with pytest.raises(ValueError, match="more than one"):
        replace(source, wavelength=SPECTRUM).emitted_wavelength(DESIGN)


def test_a_source_with_the_spectrum_is_computed_as_one_source_for_each_wavelength():
    """The acceptance criterion, as far as it goes without a solver: this is all that one gets."""
    white = project_with(SPECTRUM)
    beam = white.scene.sources[0]
    three = replace(
        white,
        scene=replace(
            white.scene,
            sources=tuple(replace(beam, wavelength=each) for each in (RED, GREEN, BLUE)),
        ),
    )
    assert wavelength_runs(white.scene) == wavelength_runs(three.scene)
    assert simulation_inputs(white) == simulation_inputs(three)
    first, second = estimate_precompute(white), estimate_precompute(three)
    assert first == second and first.run_count == 3


def test_an_entry_that_is_off_has_no_run_but_counts_for_the_grid():
    on = project_with(SPECTRUM)
    red, green, blue = DEFAULT_SPECTRUM
    spectrum = (red, green, replace(blue, enabled=False))
    off = replace(on, scene=replace(on.scene, spectrum=spectrum))
    assert [run.wavelength for run in wavelength_runs(off.scene)] == [RED, GREEN]
    assert off.scene.shortest_wavelength == BLUE
    dark = switch_node(on, SOURCE).project
    assert dark.scene.cell_size == on.scene.cell_size and cells(dark) == 12
    assert dark.scene.shortest_wavelength == BLUE
    assert [run.sources for run in wavelength_runs(dark.scene)] == [()]


def test_the_spectrum_matters_only_while_a_source_has_it():
    """An ultraviolet entry would make the grid finer."""
    project = project_with(None, spectrum=entries(RED, 200e-9))
    assert project.scene.shortest_wavelength == DESIGN and cells(project) == 10
    assert project_with(SPECTRUM, spectrum=entries(RED, 200e-9)).scene.shortest_wavelength == 200e-9


def test_colours_and_an_unused_spectrum_need_no_precompute():
    white = project_with(SPECTRUM, BLUE)
    red, *others = white.scene.spectrum
    scene = replace(white.scene, spectrum=(replace(red, colour="#ffffff"), *others))
    beam, blue = scene.sources
    scene = replace(scene, sources=(beam, replace(blue, colour="#00ffff")))
    assert simulation_inputs(replace(white, scene=scene)) == simulation_inputs(white)
    single = project_with(BLUE)
    other = replace(single, scene=replace(single.scene, spectrum=entries(RED)))
    assert simulation_inputs(other) == simulation_inputs(single)
    fewer = replace(white, scene=replace(white.scene, spectrum=entries(RED, BLUE)))
    assert simulation_inputs(fewer) != simulation_inputs(white)


# ============================================
# THE FILE
# ============================================


def test_the_spectrum_and_the_colours_are_in_the_file():
    spectrum = (
        SpectrumEntry(wavelength=RED, colour="#ff8800"),
        SpectrumEntry(wavelength=BLUE, enabled=False),
    )
    project = project_with(SPECTRUM, BLUE, None, spectrum=spectrum)
    project = replace_node(
        project, SECOND, replace(project.scene.sources[1], colour="#123456")
    ).project
    data = project_to_dict(project)
    assert data["format_version"] == 1
    assert data["scene"]["spectrum"] == [
        {"wavelength": RED, "enabled": True, "colour": "#ff8800"},
        {"wavelength": BLUE, "enabled": False, "colour": None},
    ]
    assert [one["wavelength"] for one in data["scene"]["sources"]] == ["spectrum", BLUE, None]
    assert [one["colour"] for one in data["scene"]["sources"]] == [None, "#123456", None]
    assert project_from_json(project_to_json(project)) == project


def test_a_file_without_the_new_keys_has_the_default_spectrum():
    project = project_with(BLUE)
    data = project_to_dict(project)
    del data["scene"]["spectrum"], data["scene"]["sources"][0]["colour"]
    assert project_from_dict(data) == project


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda scene: scene.update(spectrum=[]), r"^scene: At least one"),
        (lambda scene: scene.update(spectrum=None), r"scene\.spectrum: expected an array"),
        (lambda scene: scene["spectrum"][1].pop("wavelength"), r"spectrum\[1\]: missing"),
        (lambda scene: scene["spectrum"][1].update(color=1), r"spectrum\[1\]: unknown key"),
        (lambda scene: scene["spectrum"][0].update(colour=7), r"\[0\]\.colour: expected a string"),
        (
            lambda scene: scene["sources"][0].update(wavelength="white"),
            r'sources\[0\]\.wavelength: expected a number, null or "spectrum"',
        ),
    ],
)
def test_a_wrong_spectrum_in_a_file_is_refused_with_its_place(change, message):
    data = project_to_dict(project_with(SPECTRUM))
    change(data["scene"])
    with pytest.raises(ProjectError, match=message):
        project_from_dict(data)


@pytest.mark.parametrize(
    "path",
    [*sorted((FOLDER / "projects").glob("*.json")), *sorted((FOLDER / "examples").glob("*.json"))],
    ids=lambda path: path.stem,
)
def test_older_files_open_unchanged(path):
    """The user's Projects are only read. Whatever is in a file is still the same when written."""
    before = json.loads(path.read_text(encoding="utf-8"))["scene"]
    project = load_project(path)
    after = project_to_dict(project)["scene"]
    assert (
        project.scene.uses_spectrum
        or "spectrum" in before
        or (project.scene.spectrum == DEFAULT_SPECTRUM)
    )
    for key in ("width", "height", "cell_size", "design_wavelength"):
        assert after[key] == before[key]
    for old, new in zip(before.get("sources", []), after["sources"], strict=True):
        assert new["wavelength"] == old.get("wavelength") and new["colour"] == old.get("colour")
        assert new["time_signal"] == old["time_signal"]


# ============================================
# THE COLOURS
# ============================================


def test_the_table_is_the_one_that_the_cie_published():
    # the original has CRLF line ends, and Git may have changed them
    lines = light_colours_module._TABLE_FILE.read_bytes().splitlines()
    text = b"".join(line + b"\r\n" for line in lines)
    assert hashlib.sha256(text).hexdigest() == (
        "fa663e3535a7e0763a745993a1f0a192eb0275ac46ad2d1befd7626841e713c1"
    )


def test_the_default_spectrum_is_the_three_colours_of_the_screen():
    """The acceptance criterion: exactly red, green and blue, which add up to white."""
    colours = [automatic_colour(wavelength) for wavelength in (RED, GREEN, BLUE)]
    assert colours == ["#ff0000", "#00ff00", "#0000ff"]
    total = [sum(parts) for parts in zip(*map(linear_light, colours), strict=True)]
    assert total == [1.0, 1.0, 1.0]


def test_every_colour_is_equally_bright_and_constant_beyond_the_visible_range():
    for nanometres in range(100, 2000, 7):
        assert max(linear_light(automatic_colour(nanometres * 1e-9))) == 1.0
    for inside, beyond in ((400e-9, (10e-9, 150e-9, 380e-9)), (650e-9, (700e-9, 1.5e-6, 1e-3))):
        assert {automatic_colour(wavelength) for wavelength in beyond} == {automatic_colour(inside)}
    violet, yellow = linear_light(automatic_colour(400e-9)), linear_light(automatic_colour(575e-9))
    assert violet[2] == 1.0 and 0.1 < violet[0] < 0.3 and violet[1] == 0.0
    assert min(yellow[:2]) > 0.5 and yellow[2] == 0.0


def test_linear_light_follows_the_srgb_curve():
    assert linear_light("#000000") == (0.0, 0.0, 0.0)
    assert linear_light("#ffffff") == (1.0, 1.0, 1.0)
    assert linear_light("#bc0a00") == pytest.approx((0.5029, 0.003035, 0.0), rel=1e-3)


def test_who_says_which_colour_a_wavelength_has():
    """The Spectrum first, then the first Source in the tree, and only what somebody picked."""
    project = project_with(BLUE, BLUE, None)
    scene = project.scene
    assert light_colour(scene, BLUE) == "#0000ff"
    first, second, third = scene.sources
    scene = replace(scene, sources=(first, replace(second, colour="#222222"), third))
    assert light_colour(scene, BLUE) == light_colour(scene, 467 * 1e-9) == "#222222"
    scene = replace(
        scene, sources=(replace(first, colour="#111111", enabled=False), *scene.sources[1:])
    )
    assert light_colour(scene, BLUE) == "#111111"
    red, green, blue = scene.spectrum
    scene = replace(scene, spectrum=(red, green, replace(blue, colour="#333333", enabled=False)))
    assert light_colour(scene, BLUE) == "#333333"
    assert light_colour(scene, RED) == "#ff0000"


# ============================================
# THE RESOLUTION
# ============================================


def test_the_colours_of_all_waves_are_in_the_order_of_the_runs():
    """Which waves there are comes from the Scene that was computed, their colours from the
    present one."""
    computed = project_with(SPECTRUM, 500e-9).scene
    assert has_several_wavelengths(computed)
    runs = [run.wavelength for run in wavelength_runs(computed)]  # [m]
    assert runs == pytest.approx([RED, GREEN, 500e-9, BLUE], abs=0)
    expected = [linear_light(automatic_colour(one)) for one in runs]
    assert colours_of_waves(computed, computed).of_waves == tuple(expected)
    first, *rest = computed.spectrum
    present = replace(computed, spectrum=(replace(first, colour="#ffffff"), *rest), sources=())
    assert colours_of_waves(computed, present).of_waves == ((1.0, 1.0, 1.0), *expected[1:])
    alone = project_with(None).scene
    assert not has_several_wavelengths(alone) and len(colours_of_waves(alone, alone).of_waves) == 1


def with_light(project, path, wavelength):
    source = with_wavelength(node_at(project, path), wavelength, DESIGN)
    return replace_node(project, path, source).project


def with_cells(project, count):
    scene = replace(project.scene, cell_size=project.scene.shortest_wavelength / count)
    return replace(project, scene=scene)


def test_the_first_source_with_the_spectrum_raises_the_cells_and_the_last_lowers_them():
    start = project_with(None, None)
    one = with_light(start, SOURCE, SPECTRUM)
    assert cells(one) == 12 and one.scene.cell_size == pytest.approx(BLUE / 12, rel=1e-12, abs=0)
    both = with_light(one, SECOND, SPECTRUM)
    assert both.scene.cell_size == one.scene.cell_size
    left = with_light(both, SOURCE, None)
    assert cells(left) == 12
    assert with_light(left, SECOND, None) == start
    assert cells(delete_node(left, SECOND).project) == 10


@pytest.mark.parametrize(("before", "during", "after"), [(6, 12, 10), (12, 12, 10), (16, 16, 16)])
def test_only_fewer_cells_are_raised_and_only_exactly_twelve_are_lowered(before, during, after):
    white = with_light(with_cells(project_with(None), before), SOURCE, SPECTRUM)
    assert cells(white) == during
    assert cells(with_light(white, SOURCE, None)) == after


def test_cells_that_were_typed_while_the_spectrum_is_in_use_stay():
    white = with_cells(project_with(SPECTRUM, None), 8)
    assert cells(with_light(white, SECOND, SPECTRUM)) == 8
    assert cells(duplicate_node(white, SOURCE).project) == 8
    assert cells(with_light(white, SOURCE, None)) == 8


def test_the_notice_says_what_happened_to_the_cells_and_why():
    start = project_with(None)
    white = with_light(start, SOURCE, SPECTRUM)
    raised = resolution_notice(start.scene, white.scene)
    assert "12 cells per wavelength instead of 10" in raised
    lowered = resolution_notice(white.scene, start.scene)
    assert "10 cells per wavelength again instead of 12" in lowered
    for before, after in (
        (start, start),
        (start, with_cells(start, 14)),
        (white, with_cells(white, 14)),
        (with_cells(start, 16), with_light(with_cells(start, 16), SOURCE, SPECTRUM)),
        (start, with_light(start, SOURCE, BLUE)),
    ):
        assert resolution_notice(before.scene, after.scene) is None


# ============================================
# THE TIMES
# ============================================


@pytest.mark.parametrize(
    ("signal", "name"),
    [
        (ContinuousWave.with_default_ramp, "ramp_time"),
        (Pulse.with_default_width, "envelope_width"),
    ],
)
def test_all_colours_have_the_same_time_which_counts_in_design_periods(signal, name):
    project = project_with(BLUE, signal=signal)
    desk = Desk(project, SOURCE)
    count = desk.editor.text(desk.field(name))
    desk.choose("Spectrum")
    assert desk.editor.text(desk.field(name)) == count
    assert desk.node.time_signal == signal(DESIGN)
    singles = desk.project.scene.single_wavelength_sources
    assert {getattr(one.time_signal, name) for one in singles} == {
        getattr(desk.node.time_signal, name)
    }
    # the light doesn't change with the Design Wavelength, so the time [s] stays
    other = with_design_wavelength(desk.project.scene, 600e-9)
    assert other.sources == desk.project.scene.sources
    desk.document.undo()
    assert desk.project == project


# ============================================
# THE FIELDS OF A SOURCE
# ============================================


def test_choosing_the_spectrum_is_one_edit_with_the_resolution():
    """The acceptance criterion: undo takes back both together."""
    project = project_with(None)
    desk = Desk(project, SOURCE)
    assert {"wavelength", "frequency", "type_frequency"} <= set(desk.names())
    desk.choose("Spectrum")
    assert desk.node == replace(project.scene.sources[0], wavelength=SPECTRUM)
    assert cells(desk.project) == 12
    assert not {"wavelength", "frequency", "type_frequency", "colour"} & set(desk.names())
    assert desk.document.undo_label == "Change Light of Gaussian Beam 1"
    desk.document.undo()
    assert desk.project == project and desk.document.undo_label is None
    desk.document.redo()
    desk.choose("Own wavelength")
    assert desk.node.wavelength == DESIGN and cells(desk.project) == 10
    desk.choose("Design Wavelength")
    assert desk.project == project


def test_the_design_wavelength_typed_in_a_draft_after_the_spectrum_is_a_number():
    desk = Desk(project_with(SPECTRUM), SOURCE)
    desk.editor.enter_text(desk.field("amplitude"), "?")
    desk.choose("Own wavelength")
    desk.editor.enter_text(desk.field("wavelength"), "0.6")
    desk.editor.enter_text(desk.field("wavelength"), "0.55")
    desk.editor.enter_text(desk.field("amplitude"), "1")
    assert desk.node.wavelength == DESIGN and not desk.editor.has_draft


def test_the_colour_belongs_to_the_own_wavelength():
    project = project_with(None)
    desk = Desk(project, SOURCE)
    assert "colour" not in desk.names()
    desk.editor.enter_text(desk.field("wavelength"), "150 nm")
    assert desk.editor.shown_colour(desk.field("colour")) == automatic_colour(400e-9)
    desk.editor.set_colour(desk.field("colour"), "#00ffff")
    desk.editor.enter_text(desk.field("wavelength"), "160 nm")
    assert desk.node.colour == desk.editor.shown_colour(desk.field("colour")) == "#00ffff"
    desk.choose("Spectrum")
    assert desk.node.colour is None and not desk.editor.has_draft
    desk.document.undo()
    assert desk.node.colour == "#00ffff"
    desk.editor.set_colour(desk.field("colour"), None)
    assert desk.node.colour is None


# ============================================
# THE LIST IN THE SCENE
# ============================================


def test_the_wavelengths_of_the_spectrum_are_typed():
    desk = Desk(project_with(SPECTRUM), SCENE_PATH)
    wavelength = desk.entry(2)["wavelength"]
    assert desk.editor.text(wavelength) == "0.467"
    desk.editor.enter_text(wavelength, "450 nm")
    assert desk.node.spectrum == entries(RED, GREEN, 450e-9)
    assert cells(desk.project) == 12 and desk.node.shortest_wavelength == 450e-9
    assert desk.document.undo_label == "Change Wavelength of Scene"
    desk.document.undo()
    assert desk.node.shortest_wavelength == BLUE
    before = desk.project
    for text, message in (
        ("0", "Wavelength: the value must be greater than 0."),
        ("red", "Wavelength: “red” is not a number."),
        ("0.532", "The Spectrum has the wavelength 0.532 µm twice."),
    ):
        desk.editor.enter_text(desk.entry(2)["wavelength"], text)
        assert desk.editor.message == message and desk.project is before
        desk.editor.discard()


def test_an_unused_spectrum_leaves_the_grid_alone():
    desk = Desk(project_with(None), SCENE_PATH)
    size = desk.node.cell_size
    desk.editor.enter_text(desk.entry(2)["wavelength"], "200 nm")
    assert desk.node.spectrum == entries(RED, GREEN, 200e-9) and desk.node.cell_size == size


def test_wavelengths_are_added_switched_and_deleted_down_to_one():
    project = project_with(SPECTRUM)
    desk = Desk(project, SCENE_PATH)
    spectrum = desk.field("spectrum")
    desk.editor.add_wavelength(spectrum)
    assert desk.node.spectrum == (*DEFAULT_SPECTRUM, *entries(581e-9))  # the widest gap
    assert desk.node.cell_size == project.scene.cell_size
    desk.document.undo()
    desk.editor.switch_wavelength(spectrum, 0, False)
    desk.editor.switch_wavelength(spectrum, 2, False)
    assert [entry.enabled for entry in desk.node.spectrum] == [False, True, False]
    assert desk.node.cell_size == project.scene.cell_size
    assert [desk.editor.is_last_one_on(spectrum, index) for index in range(3)] == [
        False,
        True,
        False,
    ]
    before = desk.project
    desk.editor.switch_wavelength(spectrum, 1, False)
    desk.editor.remove_wavelength(spectrum, 1)
    assert desk.project is before and not desk.editor.has_draft
    desk.editor.remove_wavelength(spectrum, 2)
    assert desk.node.shortest_wavelength == GREEN and cells(desk.project) == 12
    desk.editor.remove_wavelength(spectrum, 0)
    assert desk.node.spectrum == entries(GREEN)
    desk.editor.remove_wavelength(spectrum, 0)
    assert desk.node.spectrum == entries(GREEN)
    while desk.document.undo_label is not None:
        desk.document.undo()
    assert desk.project == project


def test_twenty_wavelengths_can_be_added_one_after_the_other():
    desk = Desk(project_with(None, spectrum=entries(150e-9)), SCENE_PATH)
    for _ in range(20):
        desk.editor.add_wavelength(desk.field("spectrum"))
    wavelengths = [entry.wavelength for entry in desk.node.spectrum]
    assert len(set(wavelengths)) == 21 and wavelengths[1] == 525e-9
    assert all(400e-9 < wavelength < 650e-9 for wavelength in wavelengths[1:])


def test_a_colour_is_picked_and_given_back():
    desk = Desk(project_with(SPECTRUM), SCENE_PATH)
    colour = desk.entry(0)["colour"]
    assert desk.editor.shown_colour(colour) == "#ff0000"
    desk.editor.set_colour(colour, "#ff8800")
    assert desk.node.spectrum[0] == SpectrumEntry(wavelength=RED, colour="#ff8800")
    assert desk.editor.shown_colour(colour) == "#ff8800"
    desk.editor.set_colour(colour, None)
    assert desk.node.spectrum == DEFAULT_SPECTRUM


def test_the_design_wavelength_and_the_cells_are_typed_with_a_spectrum():
    desk = Desk(project_with(SPECTRUM), SCENE_PATH)
    source = desk.node.sources[0]
    desk.editor.enter_text(desk.field("design_wavelength"), "0.4")
    assert desk.node.cell_size == pytest.approx(400e-9 / 12, rel=1e-12, abs=0)
    assert desk.node.sources == (source,) and desk.node.spectrum == DEFAULT_SPECTRUM
    desk.editor.enter_text(desk.field(CELLS_PER_WAVELENGTH), "8")
    assert cells(desk.project) == 8  # what is typed counts


# ============================================
# WHAT THE PANEL SAYS
# ============================================


def said(project, path):
    found = derived_values(project, path, estimate_precompute(project))
    return {value.label: value.text for value in found.values}, " ".join(found.notes)


def test_a_source_with_the_spectrum_shows_a_peak_for_each_wavelength_and_the_cost():
    project = project_with(SPECTRUM)
    values, notes = said(project, SOURCE)
    beam = project.scene.sources[0].shape
    assert isinstance(beam, GaussianBeam) and math.isfinite(beam.focus_distance)
    assert list(values) == [f"Expected peak, {each} µm" for each in ("0.63", "0.532", "0.467")]
    assert len(set(values.values())) == 3
    assert "0.63, 0.532 and 0.467 µm" in notes and "3 times as long" in notes
    red, *others = (replace(entry, enabled=False) for entry in DEFAULT_SPECTRUM)
    alone = (replace(red, enabled=True), *others)
    project = replace(project, scene=replace(project.scene, spectrum=alone))
    values, notes = said(project, SOURCE)
    assert list(values) == ["Expected peak"] and "Only 0.63 µm" in notes


def test_the_scene_names_the_spectrum_as_what_sets_the_grid():
    values, notes = said(project_with(SPECTRUM), SCENE_PATH)
    assert values["Shortest wavelength"] == "0.467 µm (the Spectrum)" and notes == ""
    values, notes = said(with_cells(project_with(SPECTRUM, 300e-9), 10), SCENE_PATH)
    assert values["Shortest wavelength"] == "0.3 µm (Gaussian Beam 2)"
    assert "fewer than 12 cells" in notes


def test_a_colour_that_doesnt_count_is_noted():
    project = project_with(BLUE, BLUE)
    first, second = project.scene.sources
    scene = replace(project.scene, sources=(first, replace(second, colour="#00ffff")))
    assert said(replace(project, scene=scene), SECOND)[1] == ""
    scene = replace(scene, sources=(replace(first, colour="#ff00ff"), scene.sources[1]))
    assert said(replace(project, scene=scene), SOURCE)[1] == ""
    assert "another colour" in said(replace(project, scene=scene), SECOND)[1]


def test_a_wave_packet_can_have_the_spectrum_too():
    project = project_with(SPECTRUM, signal=lambda wavelength: WavePacket())
    assert len(wavelength_runs(project.scene)) == 3


@pytest.mark.parametrize("colour", ["#0000ff", "#000000", "#400000", "#ff0000", "#00ff00"])
def test_a_line_on_a_dark_ground_is_bright_enough(colour):
    """Only what is too dark gets white, no more than necessary, and keeps its hue."""

    def luminance(shown):
        red, green, blue = linear_light(shown)
        return 0.2126 * red + 0.7152 * green + 0.0722 * blue

    line = line_colour(colour)
    if luminance(colour) >= 0.14:
        assert line == colour
        return
    assert luminance(line) == pytest.approx(0.14, abs=0.002)
    before, after = linear_light(colour), linear_light(line)
    assert before.index(max(before)) == after.index(max(after))


def test_the_colours_of_all_wavelengths_together():
    assert mixed_colour(["#ff0000", "#00ff00", "#0000ff"]) == "#ffffff"
    assert mixed_colour(["#ff0000", "#00ff00"]) == "#ffff00"
    assert mixed_colour(["#12ab56"]).startswith("#") and mixed_colour(["#ff0000"]) == "#ff0000"
    assert mixed_colour(["#000000"]) == "#000000"
