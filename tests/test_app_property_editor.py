"""The table of fields and the PropertyEditor: values between the panel and the model, the Draft and
its messages (SPEC §6, WP2.5). No Qt."""

import dataclasses
import math
import random
from dataclasses import replace
from pathlib import Path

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
    PropertyEditor,
    absorption_length_from_damping,
    add_node,
    builder_node,
    default_absorber,
    delete_node,
    detach_node,
    move_node_down,
    new_project,
    node_at,
    place_node,
    replace_node,
    reverse_node,
    shift_node,
    switch_node,
    with_design_wavelength,
    with_linked_views,
)
from wave_dojo.app.project_tree import listed_paths
from wave_dojo.app.properties import (
    CELLS_PER_WAVELENGTH,
    FIELDS,
    ChoiceField,
    Field,
    NumberField,
    Part,
    TextField,
    ToggleField,
    VerticesField,
    vertex_fields,
)
from wave_dojo.app.property_editor import PanelPreferences
from wave_dojo.app.user_settings import UserSettings
from wave_dojo.model import (
    SPEED_OF_LIGHT,
    AbsorbingMaterial,
    AxisEntry,
    BasicShape,
    Circle,
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    DisplaySettings,
    EdgeKind,
    Edges,
    Ellipse,
    FieldColormap,
    GaussianBeam,
    IntensityColormap,
    Lens,
    LibraryMaterial,
    LineSource,
    OpticalAxis,
    PointSource,
    Polygon,
    Pose,
    Probe,
    Pulse,
    Rectangle,
    ReflectiveMaterial,
    ScaleMode,
    Scene,
    SimulationSettings,
    Source,
    SpectrumEntry,
    WavePacket,
    period,
)
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize

EXAMPLES = sorted((Path(__file__).parents[1] / "examples").glob("*.json"))
WAVELENGTH = 550e-9  # [m]
ELEMENT = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
SOURCE = NodePath(NodeGroup.SOURCES, 0)
PROBE = NodePath(NodeGroup.PROBES, 0)
ATTACHED = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0, 1)

LENS = Lens(
    name="Lens 1",
    pose=Pose(40e-6, 16.5e-6),
    radius_1=10e-6,
    radius_2=math.inf,
    centre_thickness=6e-6,
    clear_aperture=15e-6,
    material=CustomIndexMaterial(refractive_index=1.5),
)
MIRROR = CurvedMirror(
    pose=Pose(40e-6, 16.5e-6), radius=-44e-6, clear_aperture=20e-6, thickness=1.1e-6
)


def project_with(*nodes, **scene_changes):
    project = new_project(1800)
    project = replace(project, scene=replace(project.scene, **scene_changes))
    for node in nodes:
        project = add_node(project, node).project
    return project


def shape(geometry, material=None):
    material = material or CustomIndexMaterial(refractive_index=1.5)
    return BasicShape(pose=Pose(30e-6, 16.5e-6), geometry=geometry, material=material)


def source(source_shape, time_signal=None):
    time_signal = time_signal or WavePacket()
    return Source(
        pose=Pose(5e-6, 16.5e-6), amplitude=1.0, shape=source_shape, time_signal=time_signal
    )


class Desk:
    """An editor on a document, following it as the window does."""

    def __init__(self, project, path):
        self.document = Document(project)
        self.document.select(path)
        self.dropped = []
        self.editor = PropertyEditor(self.document, on_dropped=self.dropped.append)
        self.document.add_listener(lambda change: self.editor.follow_document())

    @property
    def node(self):
        return node_at(self.document.project, self.editor.path)

    def field(self, *path):
        """A placed field by its path; a vertex coordinate too."""
        for placed in self.editor.fields():
            if placed.path == path:
                return placed
            if isinstance(placed.field, VerticesField) and path[: len(placed.path)] == placed.path:
                return vertex_fields(placed, path[-2])[path[-1]]
        raise LookupError(path)

    def type(self, path, text):
        self.editor.enter_text(self.field(*path), text)

    def choose(self, path, label):
        placed = self.field(*path)
        labels = [option.label for option in placed.field.options]
        self.editor.choose(placed, labels.index(label))

    def edit_count(self):
        count = 0
        while self.document.undo_label is not None:
            self.document.undo()
            count += 1
        for _ in range(count):
            self.document.redo()
        return count


# ============================================
# THE TABLE IS COMPLETE, AND EVERY FIELD GIVES THE SAME PROJECT AS CODE
# ============================================

# attributes of the model that have no field, and why
WITHOUT_A_FIELD = {
    (Scene, "cell_size"),  # shown as the cells per wavelength
    (Scene, "optical_elements"),  # entries of the Project tree
    (Scene, "sources"),
    (Scene, "probes"),
    (OpticalAxis, "entries"),
    (LibraryMaterial, "name"),  # is the choice of the Material
    # the eye in the Project tree, and H
    *(
        (node_class, "enabled")
        for node_class in (Lens, CurvedMirror, BasicShape, OpticalAxis, Source, Probe)
    ),
}
# fields that stand for no single attribute
WITHOUT_AN_ATTRIBUTE = {
    (Scene, CELLS_PER_WAVELENGTH),
    (Scene, "design_frequency"),
    (Source, "frequency"),
    (Source, "light"),
    (DisplaySettings, "linked"),
}
# fields that change how the panel works, and nothing in the Project
PREFERENCES = {
    (Pose, "relative_positions"),
    (Scene, "scale_positions"),
    (Scene, "type_frequency"),
    (Source, "type_frequency"),
}


def model_classes():
    """Every dataclass of the model that a Project is built from, except the Project."""
    from wave_dojo.model import common, elements, materials, project, scene, sources

    classes = set()
    for module in (common, elements, materials, project, scene, sources):
        for value in vars(module).values():
            if isinstance(value, type) and dataclasses.is_dataclass(value):
                classes.add(value)
    return {found for found in classes if found.__name__ not in ("Project", "SellmeierEntry")}


def test_the_table_has_an_entry_for_every_attribute_of_the_model():
    """Fails when the model gets a new field or class that the panel doesn't know."""
    assert set(FIELDS) == model_classes()
    for model_class, entries in FIELDS.items():
        in_the_model = {(model_class, field.name) for field in dataclasses.fields(model_class)}
        in_the_panel = {(model_class, entry.name) for entry in entries}
        assert len(in_the_panel) == len(entries), model_class
        without = WITHOUT_AN_ATTRIBUTE | PREFERENCES
        assert in_the_panel - without == in_the_model - WITHOUT_A_FIELD, model_class


T = period(WAVELENGTH)  # [s]
GRATING = DiffractionGrating(spacing=0.8e-6, slit_width=0.4e-6, slit_count=9, thickness=0.5e-6)
SCENE_IN_CODE = project_with().scene
# (class, attribute): (node, its path, path of the value, what is done, the expected node).
# What is done: a typed text, a chosen label in [brackets], True or False for a toggle.
CASES = {
    (Pose, "x"): (LENS, ELEMENT, ("pose", "x"), "12.3", replace(LENS, pose=Pose(12.3e-6, 16.5e-6))),
    (Pose, "y"): (LENS, ELEMENT, ("pose", "y"), "7,7", replace(LENS, pose=Pose(40e-6, 7.7e-6))),
    (Pose, "angle"): (
        LENS,
        ELEMENT,
        ("pose", "angle"),
        "30",
        replace(LENS, pose=Pose(40e-6, 16.5e-6, math.radians(30))),
    ),
    (Lens, "name"): (LENS, ELEMENT, ("name",), "Collimator", replace(LENS, name="Collimator")),
    (Lens, "radius_1"): (LENS, ELEMENT, ("radius_1",), "12.3", replace(LENS, radius_1=12.3e-6)),
    (Lens, "radius_2"): (LENS, ELEMENT, ("radius_2",), "-21.7", replace(LENS, radius_2=-21.7e-6)),
    (Lens, "conic_1"): (LENS, ELEMENT, ("conic_1",), "-0.6", replace(LENS, conic_1=-0.6)),
    (Lens, "conic_2"): (LENS, ELEMENT, ("conic_2",), "2", replace(LENS, conic_2=2.0)),
    (Lens, "centre_thickness"): (
        LENS,
        ELEMENT,
        ("centre_thickness",),
        "4.9",
        replace(LENS, centre_thickness=4.9e-6),
    ),
    (Lens, "clear_aperture"): (
        LENS,
        ELEMENT,
        ("clear_aperture",),
        "13.7",
        replace(LENS, clear_aperture=13.7e-6),
    ),
    (Lens, "material"): (
        LENS,
        ELEMENT,
        ("material",),
        "[N-SF11]",
        replace(LENS, material=LibraryMaterial(name="N-SF11")),
    ),
    (CurvedMirror, "name"): (MIRROR, ELEMENT, ("name",), "M", replace(MIRROR, name="M")),
    (CurvedMirror, "radius"): (MIRROR, ELEMENT, ("radius",), "31", replace(MIRROR, radius=31e-6)),
    (CurvedMirror, "conic"): (MIRROR, ELEMENT, ("conic",), "-1", replace(MIRROR, conic=-1.0)),
    (CurvedMirror, "clear_aperture"): (
        MIRROR,
        ELEMENT,
        ("clear_aperture",),
        "11.1",
        replace(MIRROR, clear_aperture=11.1e-6),
    ),
    (CurvedMirror, "thickness"): (
        MIRROR,
        ELEMENT,
        ("thickness",),
        "2.3",
        replace(MIRROR, thickness=2.3e-6),
    ),
    (CurvedMirror, "material"): (MIRROR, ELEMENT, ("material",), "[Reflective]", MIRROR),
    (BasicShape, "name"): (
        shape(Circle(radius=5e-6)),
        ELEMENT,
        ("name",),
        "Stop",
        replace(shape(Circle(radius=5e-6)), name="Stop"),
    ),
    (BasicShape, "geometry"): (
        shape(Circle(radius=5e-6)),
        ELEMENT,
        ("geometry",),
        "[Rectangle]",
        shape(builder_node(BuilderItem.RECTANGLE, SCENE_IN_CODE, 0, 0).geometry),
    ),
    (BasicShape, "material"): (
        shape(Circle(radius=5e-6)),
        ELEMENT,
        ("material",),
        "[Absorbing]",
        shape(Circle(radius=5e-6), default_absorber(WAVELENGTH)),
    ),
    (Rectangle, "width"): (
        shape(Rectangle(width=1e-6, height=2e-6)),
        ELEMENT,
        ("geometry", "width"),
        "3.3",
        shape(Rectangle(width=3.3e-6, height=2e-6)),
    ),
    (Rectangle, "height"): (
        shape(Rectangle(width=1e-6, height=2e-6)),
        ELEMENT,
        ("geometry", "height"),
        "3.3",
        shape(Rectangle(width=1e-6, height=3.3e-6)),
    ),
    (Circle, "radius"): (
        shape(Circle(radius=5e-6)),
        ELEMENT,
        ("geometry", "radius"),
        "4.7",
        shape(Circle(radius=4.7e-6)),
    ),
    (Ellipse, "semi_axis_x"): (
        shape(Ellipse(semi_axis_x=1e-6, semi_axis_y=2e-6)),
        ELEMENT,
        ("geometry", "semi_axis_x"),
        "3.3",
        shape(Ellipse(semi_axis_x=3.3e-6, semi_axis_y=2e-6)),
    ),
    (Ellipse, "semi_axis_y"): (
        shape(Ellipse(semi_axis_x=1e-6, semi_axis_y=2e-6)),
        ELEMENT,
        ("geometry", "semi_axis_y"),
        "3.3",
        shape(Ellipse(semi_axis_x=1e-6, semi_axis_y=3.3e-6)),
    ),
    (Polygon, "vertices"): (
        shape(Polygon(vertices=((0, 0), (4e-6, 0), (0, 4e-6)))),
        ELEMENT,
        ("geometry", "vertices", 1, 1),
        "-1.3",
        shape(Polygon(vertices=((0, 0), (4e-6, -1.3e-6), (0, 4e-6)))),
    ),
    (DiffractionGrating, "spacing"): (
        shape(GRATING),
        ELEMENT,
        ("geometry", "spacing"),
        "1.1",
        shape(replace(GRATING, spacing=1.1e-6)),
    ),
    (DiffractionGrating, "slit_width"): (
        shape(GRATING),
        ELEMENT,
        ("geometry", "slit_width"),
        "300 nm",
        shape(replace(GRATING, slit_width=0.3e-6)),
    ),
    (DiffractionGrating, "slit_count"): (
        shape(GRATING),
        ELEMENT,
        ("geometry", "slit_count"),
        "17",
        shape(replace(GRATING, slit_count=17)),
    ),
    (DiffractionGrating, "thickness"): (
        shape(GRATING),
        ELEMENT,
        ("geometry", "thickness"),
        "0.7",
        shape(replace(GRATING, thickness=0.7e-6)),
    ),
    (CustomIndexMaterial, "refractive_index"): (
        LENS,
        ELEMENT,
        ("material", "refractive_index"),
        "1.77",
        replace(LENS, material=CustomIndexMaterial(refractive_index=1.77)),
    ),
    (CustomIndexMaterial, "abbe_number"): (
        LENS,
        ELEMENT,
        ("material", "abbe_number"),
        "12.5",
        replace(LENS, material=CustomIndexMaterial(refractive_index=1.5, abbe_number=12.5)),
    ),
    (AbsorbingMaterial, "damping"): (
        shape(Circle(radius=5e-6), AbsorbingMaterial(damping=1e15)),
        ELEMENT,
        ("material", "damping"),
        "0.55",
        shape(Circle(radius=5e-6), default_absorber(WAVELENGTH)),
    ),
    (Source, "name"): (
        source(PointSource()),
        SOURCE,
        ("name",),
        "Lamp",
        replace(source(PointSource()), name="Lamp"),
    ),
    (Source, "amplitude"): (
        source(PointSource()),
        SOURCE,
        ("amplitude",),
        "-0.7",
        replace(source(PointSource()), amplitude=-0.7),
    ),
    (Source, "shape"): (
        source(PointSource()),
        SOURCE,
        ("shape",),
        "[Gaussian Beam]",
        source(builder_node(BuilderItem.GAUSSIAN_BEAM, SCENE_IN_CODE, 0, 0).shape),
    ),
    (Source, "time_signal"): (
        source(PointSource()),
        SOURCE,
        ("time_signal",),
        "[Pulse]",
        source(PointSource(), Pulse.with_default_width(WAVELENGTH)),
    ),
    (Source, "start_time"): (
        source(PointSource()),
        SOURCE,
        ("start_time",),
        "2.5",
        replace(source(PointSource()), start_time=2.5 * T),
    ),
    (Source, "wavelength"): (
        source(PointSource()),
        SOURCE,
        ("wavelength",),
        "450 nm",
        replace(source(PointSource()), wavelength=450e-9),
    ),
    (Source, "light"): (
        source(PointSource()),
        SOURCE,
        ("light",),
        "[Own wavelength]",
        replace(source(PointSource()), wavelength=WAVELENGTH),
    ),
    (Source, "frequency"): (
        source(PointSource()),
        SOURCE,
        ("frequency",),
        "500",
        replace(source(PointSource()), wavelength=SPEED_OF_LIGHT / 500e12),
    ),
    (LineSource, "length"): (
        source(LineSource(length=5e-6)),
        SOURCE,
        ("shape", "length"),
        "9.9",
        source(LineSource(length=9.9e-6)),
    ),
    (LineSource, "one_sided"): (
        source(LineSource(length=5e-6)),
        SOURCE,
        ("shape", "one_sided"),
        True,
        source(LineSource(length=5e-6, one_sided=True)),
    ),
    (GaussianBeam, "one_sided"): (
        source(GaussianBeam(waist=2e-6, one_sided=True)),
        SOURCE,
        ("shape", "one_sided"),
        False,
        source(GaussianBeam(waist=2e-6)),
    ),
    (GaussianBeam, "waist"): (
        source(GaussianBeam(waist=2e-6)),
        SOURCE,
        ("shape", "waist"),
        "3.3",
        source(GaussianBeam(waist=3.3e-6)),
    ),
    (GaussianBeam, "focus_distance"): (
        source(GaussianBeam(waist=2e-6)),
        SOURCE,
        ("shape", "focus_distance"),
        "28.6",
        source(GaussianBeam(waist=2e-6, focus_distance=28.6e-6)),
    ),
    (ContinuousWave, "ramp_time"): (
        source(PointSource(), ContinuousWave(ramp_time=1e-15)),
        SOURCE,
        ("time_signal", "ramp_time"),
        "3",
        source(PointSource(), ContinuousWave.with_default_ramp(WAVELENGTH)),
    ),
    (Pulse, "envelope_width"): (
        source(PointSource(), Pulse(envelope_width=1e-15)),
        SOURCE,
        ("time_signal", "envelope_width"),
        "2",
        source(PointSource(), Pulse.with_default_width(WAVELENGTH)),
    ),
    (Probe, "name"): (
        Probe(pose=Pose(), length=3e-6),
        PROBE,
        ("name",),
        "P",
        Probe(name="P", pose=Pose(), length=3e-6),
    ),
    (Probe, "length"): (
        Probe(pose=Pose(), length=3e-6),
        PROBE,
        ("length",),
        "4.4",
        Probe(pose=Pose(), length=4.4e-6),
    ),
    (OpticalAxis, "name"): (
        OpticalAxis(pose=Pose()),
        ELEMENT,
        ("name",),
        "Axis",
        OpticalAxis(name="Axis", pose=Pose()),
    ),
}
SETTINGS_CASES = {
    (Scene, "width"): (SCENE_PATH, ("width",), "88.8", {"width": 88.8e-6}),
    (Scene, "height"): (SCENE_PATH, ("height",), "28.6", {"height": 28.6e-6}),
    (Scene, "design_wavelength"): (
        SCENE_PATH,
        ("design_wavelength",),
        "633 nm",
        {"design_wavelength": 633e-9, "cell_size": 633e-9 / 10},
    ),
    (Scene, "design_frequency"): (
        SCENE_PATH,
        ("design_frequency",),
        "0.5 PHz",
        {
            "design_wavelength": SPEED_OF_LIGHT / 0.5e15,
            "cell_size": SPEED_OF_LIGHT / 0.5e15 / 10,
        },
    ),
    (Scene, CELLS_PER_WAVELENGTH): (
        SCENE_PATH,
        (CELLS_PER_WAVELENGTH,),
        "13",
        {"cell_size": WAVELENGTH / 13},
    ),
    (SimulationSettings, "duration"): (SIMULATION_PATH, ("duration",), "77", {"duration": 77 * T}),
    (SimulationSettings, "auto_precompute"): (
        SIMULATION_PATH,
        ("auto_precompute",),
        False,
        {"auto_precompute": False},
    ),
    (DisplaySettings, "field_view_visible"): (
        DISPLAY_PATH,
        ("field_view_visible",),
        False,
        {"field_view_visible": False},
    ),
    (DisplaySettings, "intensity_view_visible"): (
        DISPLAY_PATH,
        ("intensity_view_visible",),
        False,
        {"intensity_view_visible": False},
    ),
    (DisplaySettings, "field_colormap"): (
        DISPLAY_PATH,
        ("field_colormap",),
        "[Red-White-Blue]",
        {"field_colormap": FieldColormap.RED_WHITE_BLUE},
    ),
    (DisplaySettings, "intensity_colormap"): (
        DISPLAY_PATH,
        ("intensity_colormap",),
        "[Jet]",
        {"intensity_colormap": IntensityColormap.JET},
    ),
    (DisplaySettings, "field_colormap_several"): (
        DISPLAY_PATH,
        ("field_colormap_several",),
        "[Icefire]",
        {"field_colormap_several": FieldColormap.ICEFIRE},
    ),
    (DisplaySettings, "intensity_colormap_several"): (
        DISPLAY_PATH,
        ("intensity_colormap_several",),
        "[Magma]",
        {"intensity_colormap_several": IntensityColormap.MAGMA},
    ),
    (DisplaySettings, "linked"): (
        DISPLAY_PATH,
        ("linked",),
        False,
        {"intensity_gain": 1.0, "intensity_scale_mode": ScaleMode.FIXED},
    ),
    (DisplaySettings, "gain"): (DISPLAY_PATH, ("gain",), "2.5", {"gain": 2.5}),
    (DisplaySettings, "scale_mode"): (
        DISPLAY_PATH,
        ("scale_mode",),
        "[Auto]",
        {"scale_mode": ScaleMode.AUTO},
    ),
    (DisplaySettings, "playback_speed"): (
        DISPLAY_PATH,
        ("playback_speed",),
        "3.3333",
        {"playback_speed": 3.3333},
    ),
    (Edges, "periodic_x"): (
        SCENE_PATH,
        ("edges", "periodic_x"),
        True,
        {"edges": Edges(periodic_x=True, bottom=EdgeKind.ABSORBING, top=EdgeKind.ABSORBING)},
    ),
    (Edges, "periodic_y"): (
        SCENE_PATH,
        ("edges", "periodic_y"),
        True,
        {"edges": Edges(periodic_y=True, left=EdgeKind.ABSORBING, right=EdgeKind.ABSORBING)},
    ),
    **{
        (Edges, side): (
            SCENE_PATH,
            ("edges", side),
            "[Reflective]",
            {"edges": replace(Edges.uniform(EdgeKind.ABSORBING), **{side: EdgeKind.REFLECTIVE})},
        )
        for side in ("left", "right", "bottom", "top")
    },
}


def act(desk, path, action):
    placed = desk.field(*path)
    if isinstance(placed.field, NumberField) and desk.editor.is_locked(placed):
        desk.editor.switch(desk.field("type_frequency"), placed.field.typed_as_frequency)
    if isinstance(action, bool):
        assert isinstance(placed.field, ToggleField)
        desk.editor.switch(placed, action)
    elif action.startswith("["):
        assert isinstance(placed.field, ChoiceField)
        desk.choose(path, action.strip("[]"))
    else:
        assert isinstance(placed.field, NumberField | TextField)
        desk.editor.enter_text(placed, action)


@pytest.mark.parametrize("key", CASES, ids=lambda key: f"{key[0].__name__}.{key[1]}")
def test_every_field_of_a_node_gives_the_same_project_as_code(key):
    node, node_path, path, action, expected = CASES[key]
    desk = Desk(project_with(node), node_path)
    before = desk.document.project
    act(desk, path, action)
    assert desk.document.project == project_with(expected)  # every bit of every float
    assert not desk.editor.has_draft and desk.document.selection == node_path
    if expected != node:
        desk.document.undo()
        assert desk.document.project == before and desk.document.undo_label is None


@pytest.mark.parametrize("key", SETTINGS_CASES, ids=lambda key: f"{key[0].__name__}.{key[1]}")
def test_every_field_of_the_settings_gives_the_same_project_as_code(key):
    node_path, path, action, changes = SETTINGS_CASES[key]
    desk = Desk(project_with(), node_path)
    expected = replace(desk.node, **changes)
    act(desk, path, action)
    assert desk.node == expected and not desk.editor.has_draft


def test_the_two_views_settings_while_they_are_not_linked():
    project = project_with()
    desk = Desk(replace(project, display=with_linked_views(project.display, False)), DISPLAY_PATH)
    act(desk, ("intensity_gain",), "4")
    act(desk, ("intensity_scale_mode",), "[Auto]")
    expected = replace(project.display, intensity_gain=4.0, intensity_scale_mode=ScaleMode.AUTO)
    assert desk.node == expected
    act(desk, ("linked",), True)
    assert desk.node == project.display and desk.document.undo_label is None


def axis():
    return OpticalAxis(
        name="Axis",
        pose=Pose(10e-6, 16.5e-6),
        entries=(
            AxisEntry(gap=5e-6, element=replace(LENS, pose=None)),
            AxisEntry(gap=7e-6, element=replace(MIRROR, pose=None)),
        ),
    )


def test_an_element_on_an_optical_axis_has_a_gap_and_no_position():
    desk = Desk(project_with(axis()), ATTACHED)
    paths = [placed.path for placed in desk.editor.fields()]
    assert paths[0] == ("element", "name") and ("gap",) in paths
    assert not any("pose" in path for path in paths)
    act(desk, ("gap",), "8.25")
    act(desk, ("element", "radius"), "-50")
    entry = desk.document.project.scene.optical_elements[0].entries[1]
    expected = AxisEntry(gap=8.25e-6, element=replace(MIRROR, pose=None, radius=-50e-6))
    assert entry == expected


def test_the_test_above_covers_every_field_of_the_table():
    covered = set(CASES) | set(SETTINGS_CASES) | {(AxisEntry, "gap")}
    covered |= {(DisplaySettings, "intensity_gain"), (DisplaySettings, "intensity_scale_mode")}
    # in test_app_spectrum.py
    covered |= {(Scene, "spectrum"), (Source, "colour")}
    covered |= {(SpectrumEntry, name) for name in ("wavelength", "enabled", "colour")}
    fields = {
        (model_class, entry.name)
        for model_class, entries in FIELDS.items()
        for entry in entries
        if isinstance(entry, Field)
    }
    assert covered == fields - PREFERENCES
    parts = {entry.name for entries in FIELDS.values() for entry in entries if type(entry) is Part}
    assert parts == {"pose", "edges", "element"}


# ============================================
# ONLY LOOKED AT
# ============================================


def every_path(project):
    return [SCENE_PATH, SIMULATION_PATH, DISPLAY_PATH, *listed_paths(project)]


def every_number_and_text(desk):
    for placed in desk.editor.fields():
        if isinstance(placed.field, VerticesField):
            for index in range(len(desk.editor.vertices(placed))):
                yield from vertex_fields(placed, index)
        elif isinstance(placed.field, NumberField | TextField):
            yield placed


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
@pytest.mark.parametrize("other", [False, True])
def test_entering_the_shown_texts_again_changes_nothing(path, other):
    """Also when they are written differently: with a comma, another exponent, more zeros. With
    either position and either of wavelength and frequency, and a Source with its own."""
    project = load_project(path)
    source = replace(project.scene.sources[0], wavelength=443.123456789012e-9)
    project = replace_node(project, SOURCE, source).project
    project = add_node(project, load_project(path).scene.sources[0]).project
    desk = Desk(project, None)
    desk.editor.preferences = PanelPreferences(relative_positions=other, type_frequency=other)
    count = 0
    for node_path in every_path(project):
        desk.document.select(node_path)
        for placed in every_number_and_text(desk):
            text = desk.editor.text(placed)
            variants = [text]
            if isinstance(placed.field, NumberField) and text[-1].isdigit():
                variants += [f" {text} ", text.replace(".", ","), f"{text}e0"]
                variants += [f"{text}0" if "." in text else f"{text}.0"]
            for variant in variants:
                desk.editor.enter_text(placed, variant)
                count += 1
    assert desk.document.project is project and count > 50
    assert not desk.editor.has_draft and not desk.document.has_unsaved_changes


def test_a_value_with_more_digits_than_are_shown():
    value = 12.345678901234567e-6  # [m]
    desk = Desk(project_with(replace(LENS, clear_aperture=value)), ELEMENT)
    placed = desk.field("clear_aperture")
    assert desk.editor.text(placed) == "12.3456789"
    desk.editor.enter_text(placed, "12.3456789")
    assert desk.node.clear_aperture == value and desk.document.undo_label is None
    desk.editor.enter_text(placed, "12.34567891")  # really another number
    assert desk.node.clear_aperture == 12.34567891e-6


def test_random_numbers_arrive_as_if_they_were_written_in_si_units():
    rng = random.Random(11)
    desk = Desk(project_with(LENS), ELEMENT)
    for _ in range(300):
        digits = f"{rng.uniform(-90, 90):.{rng.randint(0, 12)}f}"
        desk.type(("pose", "x"), digits)
        assert desk.node.pose.x == float(f"{digits}e-6")
        desk.type(("pose", "angle"), digits)
        assert desk.node.pose.angle == math.radians(float(digits))


# ============================================
# POSITIONS
# The new Scene is 99 × 33 µm.
# ============================================

RELATIVE = ("pose", "relative_positions")


def relative_desk(*nodes, path=ELEMENT):
    desk = Desk(project_with(*nodes, width=99e-6, height=33e-6), path)
    desk.editor.preferences = PanelPreferences(relative_positions=True)
    return desk


@pytest.mark.parametrize("relative", [False, True])
def test_a_node_is_centred_along_one_axis(relative):
    desk = relative_desk(LENS)
    desk.editor.switch(desk.field(*RELATIVE), relative)
    desk.editor.centre(desk.field("pose", "x"))
    assert desk.node == replace(LENS, pose=Pose(99e-6 / 2, 16.5e-6))
    assert desk.document.undo_label == "Change Position x of Lens 1"
    desk.type(("pose", "y"), "3 µm")
    desk.editor.centre(desk.field("pose", "y"))
    assert desk.node.pose == Pose(99e-6 / 2, 33e-6 / 2)
    assert desk.edit_count() == 3
    desk.editor.centre(desk.field("pose", "y"))  # it is there already
    assert desk.edit_count() == 3


def test_a_relative_position_is_a_fraction_of_the_scene():
    desk = relative_desk(LENS)
    desk.type(("pose", "x"), "0.2")
    desk.type(("pose", "y"), "0,2")
    assert desk.node.pose == Pose(19.8e-6, 6.6e-6)  # [m] as if typed in µm, every bit
    x, y = desk.field("pose", "x"), desk.field("pose", "y")
    assert (desk.editor.text(x), desk.editor.unit_text(x)) == ("0.2", "× width (19.8 µm)")
    assert (desk.editor.text(y), desk.editor.unit_text(y)) == ("0.2", "× height (6.6 µm)")
    before = desk.document.project
    desk.editor.switch(desk.field(*RELATIVE), False)
    assert (desk.editor.text(x), desk.editor.unit_text(x)) == ("19.8", "µm")
    assert desk.document.project is before and desk.edit_count() == 2


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.parametrize(
    ("text", "expected"),
    [("20 %", 19.8e-6), ("20%", 19.8e-6), ("12.3 µm", 12.3e-6), ("550 nm", 550e-9)],
)
def test_other_units_of_a_position(relative, text, expected):
    desk = relative_desk(LENS)
    desk.editor.switch(desk.field(*RELATIVE), relative)
    desk.type(("pose", "x"), text)
    assert desk.node.pose.x == expected


def test_a_unit_that_isnt_one_for_a_relative_position():
    desk = relative_desk(LENS)
    desk.type(("pose", "x"), "0.2 fs")
    assert desk.editor.message == (
        "Position x: “fs” is not a unit for it. Type the number in × width or % or µm or nm or mm."
    )


def contents_at(x, y):
    """One node of every listed kind [m]."""
    pose = Pose(x, y, 0.3)
    return (
        replace(LENS, pose=pose),
        replace(axis(), pose=pose),
        replace(source(PointSource()), pose=pose),
        Probe(name="Probe", pose=pose, length=5e-6),
    )


def test_a_resized_scene_leaves_its_contents_where_they_are():
    desk = relative_desk(*contents_at(19.8e-6, 16.5e-6), path=SCENE_PATH)
    desk.type(("width",), "200")
    expected = project_with(*contents_at(19.8e-6, 16.5e-6), width=200e-6, height=33e-6)
    assert desk.document.project == expected


def test_a_resized_scene_takes_its_contents_along():
    desk = relative_desk(*contents_at(19.8e-6, 16.5e-6), path=SCENE_PATH)
    before = desk.document.project
    desk.editor.switch(desk.field("scale_positions"), True)
    assert desk.document.project is before
    desk.type(("width",), "200")
    expected = project_with(*contents_at(40e-6, 16.5e-6), width=200e-6, height=33e-6)
    assert desk.document.project == expected
    desk.type(("height",), "-1")  # a Draft moves nothing
    assert desk.document.project == expected
    desk.type(("height",), "66")
    expected = project_with(*contents_at(40e-6, 33e-6), width=200e-6, height=66e-6)
    assert desk.document.project == expected
    desk.document.undo()
    desk.document.undo()  # size and positions are one Edit
    assert desk.document.project == before
    desk.type(("design_wavelength",), "0.6")  # no change of size
    assert desk.document.project.scene.sources == before.scene.sources


def test_the_preferences_are_remembered(tmp_path):
    settings = UserSettings(tmp_path)
    document = Document(project_with(LENS))
    document.select(ELEMENT)
    editor = PropertyEditor(document, settings=settings)
    assert editor.preferences == PanelPreferences()
    placed = next(placed for placed in editor.fields() if placed.path == RELATIVE)
    editor.switch(placed, True)
    assert editor.is_on(placed) and not editor.is_locked(placed)
    again = PropertyEditor(document, settings=UserSettings(tmp_path))
    assert again.preferences == PanelPreferences(relative_positions=True)
    settings.write("properties_panel", {"relative_positions": "yes", "unknown": 1})
    assert PropertyEditor(document, settings=settings).preferences == PanelPreferences()


# ============================================
# CONVERSIONS
# ============================================


@pytest.mark.parametrize(
    ("path", "text", "expected"),
    [
        (("clear_aperture",), "14000 nm", 14e-6),
        (("clear_aperture",), "14 um", 14e-6),
        (("clear_aperture",), "14 µm", 14e-6),
        (("clear_aperture",), "14 \N{GREEK SMALL LETTER MU}m", 14e-6),
        (("clear_aperture",), "0,014 mm", 14e-6),
    ],
)
def test_other_units_may_be_typed(path, text, expected):
    desk = Desk(project_with(LENS), ELEMENT)
    desk.type(path, text)
    assert desk.node.clear_aperture == expected


def test_a_time_may_be_typed_in_femtoseconds_and_shows_both():
    desk = Desk(project_with(), SIMULATION_PATH)
    desk.type(("duration",), "500 fs")
    assert desk.node.duration == 500e-15
    placed = desk.field("duration")
    assert desk.editor.unit_text(placed) == "Periods (500 fs)"
    assert float(desk.editor.text(placed)) == pytest.approx(500e-15 / T)


def test_the_absorption_length_follows_the_design_wavelength_and_the_damping_stays():
    desk = Desk(project_with(shape(Circle(radius=5e-6), default_absorber(WAVELENGTH))), ELEMENT)
    assert desk.editor.text(desk.field("material", "damping")) == "0.55"
    damping = desk.node.material.damping
    desk.document.select(SCENE_PATH)
    desk.type(("design_wavelength",), "0.6")
    desk.document.select(ELEMENT)
    assert desk.node.material.damping == damping
    shown = float(desk.editor.text(desk.field("material", "damping")))
    assert shown == pytest.approx(absorption_length_from_damping(damping, 600e-9) * 1e6)


# ============================================
# THE DRAFT
# ============================================


def test_radius_first_then_the_aperture_is_one_edit():
    """The acceptance criterion: R = 10 µm and aperture 15 µm to R = 5 µm and aperture 8 µm."""
    desk = Desk(project_with(LENS), ELEMENT)
    before = desk.document.project
    desk.type(("radius_1",), "5")
    assert desk.document.project is before and desk.editor.has_draft
    assert desk.editor.is_unapplied(desk.field("radius_1"))
    assert not desk.editor.is_unapplied(desk.field("clear_aperture"))
    assert desk.editor.message == (
        "Front radius R₁ (5 µm) is smaller than half the Clear aperture (7.5 µm), so the surface "
        "cannot span the aperture."
    )
    assert desk.editor.text(desk.field("radius_1")) == "5"
    desk.type(("clear_aperture",), "8")
    assert not desk.editor.has_draft and desk.editor.message == ""
    assert desk.node == replace(LENS, radius_1=5e-6, clear_aperture=8e-6)
    assert desk.edit_count() == 1 and desk.document.undo_label == "Change Lens 1"
    desk.document.undo()
    assert desk.document.project == before


def test_a_conic_constant_that_ends_the_surface_too_early_says_so():
    desk = Desk(project_with(LENS), ELEMENT)
    desk.type(("conic_1",), "3")  # an ellipse of half the height
    assert desk.editor.has_draft and desk.editor.message == (
        "Front radius R₁ (10 µm) is too small for Conic constant K₁ (3.0): the surface ends 5 µm "
        "from the axis, before half the Clear aperture (7.5 µm)."
    )
    desk.type(("clear_aperture",), "9")
    assert desk.node == replace(LENS, conic_1=3.0, clear_aperture=9e-6)


def test_the_name_of_the_curve_stands_beside_the_conic_constant():
    desk = Desk(project_with(LENS), ELEMENT)
    field = desk.field("conic_1")
    for text, name in (
        ("0", "circle"),
        ("-1", "parabola"),
        ("-2.25", "hyperbola"),
        ("-1.0001", "hyperbola"),
        ("-0.9999", "ellipse"),
        ("0.5", "ellipse"),
    ):
        desk.type(("conic_1",), text)
        assert not desk.editor.has_draft
        assert (desk.editor.text(field), desk.editor.unit_text(field)) == (text, name)
    desk.type(("conic_1",), "3")  # impossible with this radius, and still an ellipse
    assert desk.editor.has_draft and desk.editor.unit_text(field) == "ellipse"
    desk.type(("conic_1",), "three")
    assert desk.editor.unit_text(field) == ""
    desk.editor.discard()
    # the rear surface is flat, whatever its conic constant, until it gets a radius
    rear = desk.field("conic_2")
    desk.type(("conic_2",), "-1")
    assert desk.node.conic_2 == -1.0 and desk.editor.unit_text(rear) == "flat"
    desk.type(("radius_2",), "-20")
    assert desk.editor.unit_text(rear) == "parabola"
    mirror = Desk(project_with(MIRROR), ELEMENT)
    assert mirror.editor.unit_text(mirror.field("conic")) == "circle"


def test_a_flat_surface_gets_a_radius_that_suits_its_conic_constant():
    """An ellipse with K = 80 reaches only R / 9 from the axis."""
    lens = replace(LENS, radius_1=math.inf, conic_1=80.0, radius_2=math.inf, conic_2=80.0)
    desk = Desk(project_with(lens), ELEMENT)
    for name in ("radius_1", "radius_2"):
        desk.editor.set_special(desk.field(name), False)
        assert not desk.editor.has_draft, desk.editor.message
        assert math.isfinite(getattr(desk.node, name)) and desk.node.conic_1 == 80.0
    mirror = replace(MIRROR, radius=math.inf, conic=80.0)
    desk = Desk(project_with(mirror), ELEMENT)
    desk.editor.set_special(desk.field("radius"), False)
    assert not desk.editor.has_draft and math.isfinite(desk.node.radius)


def test_the_label_of_a_single_change_names_the_field():
    desk = Desk(project_with(LENS), ELEMENT)
    desk.type(("centre_thickness",), "5.5")
    assert desk.document.undo_label == "Change Centre thickness of Lens 1"
    desk.type(("name",), "Eyepiece")
    assert desk.document.undo_label == "Rename Lens 1"


def test_nonsense_keeps_everything_back_until_it_is_corrected():
    desk = Desk(project_with(LENS), ELEMENT)
    desk.type(("centre_thickness",), "abc")
    desk.type(("clear_aperture",), "14")
    assert desk.node == LENS
    assert desk.editor.message == "Centre thickness: “abc” is not a number."
    assert desk.editor.text(desk.field("centre_thickness")) == "abc"
    desk.type(("centre_thickness",), "7")
    assert desk.node == replace(LENS, centre_thickness=7e-6, clear_aperture=14e-6)
    assert desk.edit_count() == 1


@pytest.mark.parametrize("wrong", ["5", "abc", "-3", "0", ""])
def test_typing_the_old_value_again_ends_the_draft(wrong):
    desk = Desk(project_with(LENS), ELEMENT)
    desk.type(("clear_aperture",), "300")
    assert desk.editor.has_draft
    desk.type(("radius_1",), wrong)
    desk.type(("radius_1",), "10.0")
    desk.type(("clear_aperture",), "15")
    assert not desk.editor.has_draft and desk.document.undo_label is None


def test_discard_shows_the_documents_values_again():
    desk = Desk(project_with(LENS), ELEMENT)
    desk.type(("radius_1",), "5")
    desk.type(("centre_thickness",), "?")
    desk.editor.discard()
    assert not desk.editor.has_draft and desk.editor.message == ""
    assert desk.editor.text(desk.field("radius_1")) == "10"
    assert desk.editor.text(desk.field("centre_thickness")) == "6"
    assert desk.dropped == []


def test_selecting_another_node_drops_the_draft_and_says_so():
    desk = Desk(project_with(LENS, MIRROR), ELEMENT)
    desk.type(("radius_1",), "5")
    desk.document.select(NodePath(NodeGroup.OPTICAL_ELEMENTS, 1))
    assert desk.dropped == [["Front radius R₁"]] and not desk.editor.has_draft
    desk.document.select(ELEMENT)
    assert desk.editor.text(desk.field("radius_1")) == "10"


def test_a_draft_ends_when_its_node_changes_or_goes():
    desk = Desk(project_with(LENS), ELEMENT)
    desk.type(("centre_thickness",), "7")
    desk.type(("radius_1",), "5")
    desk.document.undo()
    assert not desk.editor.has_draft and desk.node == LENS
    desk.type(("radius_1",), "5")
    desk.document.apply(delete_node(desk.document.project, ELEMENT))
    assert not desk.editor.has_draft and desk.editor.fields() == ()


def test_moving_the_node_keeps_a_draft_of_something_else():
    """With the mouse or the arrow keys (WP2.7). The Draft is completed at the new place."""
    desk = Desk(project_with(LENS), ELEMENT)
    desk.type(("radius_1",), "5")
    moved = Pose(x=41e-6, y=9e-6, angle=0.5)
    desk.document.apply(place_node(desk.document.project, ELEMENT, moved))
    assert desk.editor.has_draft and desk.dropped == [] and desk.editor.message
    assert desk.editor.text(desk.field("pose", "x")) == "41"
    desk.type(("clear_aperture",), "8")
    assert not desk.editor.has_draft
    assert desk.node == replace(LENS, radius_1=5e-6, clear_aperture=8e-6, pose=moved)


def test_moving_the_node_drops_a_draft_of_its_position_and_says_so():
    desk = Desk(project_with(LENS), ELEMENT)
    desk.type(("radius_1",), "5")
    desk.type(("pose", "x"), "somewhere")
    desk.document.apply(place_node(desk.document.project, ELEMENT, Pose(x=41e-6, y=9e-6)))
    assert not desk.editor.has_draft and len(desk.dropped) == 1 and len(desk.dropped[0]) == 2
    assert desk.editor.text(desk.field("pose", "x")) == "41"


@pytest.mark.parametrize("attached", [False, True])
def test_switching_the_node_off_keeps_a_draft_and_reversing_it_drops_it(attached):
    path = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0, 0) if attached else ELEMENT
    prefix = ("element",) if attached else ()
    desk = Desk(project_with(axis() if attached else LENS), path)
    desk.type((*prefix, "radius_1"), "5")
    desk.document.apply(switch_node(desk.document.project, path))
    assert desk.editor.has_draft and desk.dropped == []
    desk.type((*prefix, "clear_aperture"), "8")
    changed = replace(LENS, radius_1=5e-6, clear_aperture=8e-6, enabled=False)
    assert desk.node == (replace(changed, pose=None) if attached else changed)
    desk.type((*prefix, "radius_1"), "3")
    desk.document.apply(reverse_node(desk.document.project, path))
    assert not desk.editor.has_draft and desk.dropped == [["Front radius R₁"]]


def test_moving_an_attached_element_along_its_axis_keeps_a_draft_unless_it_is_of_the_gap():
    path = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0, 0)
    desk = Desk(project_with(axis()), path)
    desk.type(("element", "radius_1"), "5")
    desk.document.apply(shift_node(desk.document.project, path, 1, 0))
    assert desk.editor.has_draft and desk.dropped == []
    desk.type(("gap",), "-3")
    desk.document.apply(shift_node(desk.document.project, path, 1, 0))
    assert not desk.editor.has_draft and len(desk.dropped) == 1
    desk.type(("element", "radius_1"), "5")
    desk.document.apply(detach_node(desk.document.project, path))
    assert not desk.editor.has_draft and len(desk.dropped) == 2


def test_another_change_of_the_document_leaves_the_draft_alone():
    desk = Desk(project_with(LENS), ELEMENT)
    desk.type(("radius_1",), "5")
    desk.document.set_display(replace(desk.document.project.display, gain=2.0))
    assert desk.editor.has_draft


# ============================================
# MESSAGES
# ============================================


@pytest.mark.parametrize(
    ("node", "path", "text", "message"),
    [
        (LENS, ("clear_aperture",), "-5", "Clear aperture must be greater than 0, not −5 µm."),
        (LENS, ("radius_1",), "0", "Front radius R₁ can't be 0. For a flat surface, press Flat."),
        (LENS, ("clear_aperture",), "1e400", "Clear aperture is too large."),
        (LENS, ("radius_1",), "1e200", "A number is too large or too small."),
        (LENS, ("material", "refractive_index"), "0.9", "Refractive index n must be at least 1, "
         "not 0.9."),
        (LENS, ("clear_aperture",), "", "Clear aperture: a number is missing."),
        (LENS, ("clear_aperture",), "5 cm", "Clear aperture: “cm” is not a unit for it. Type the "
         "number in µm or nm or mm."),
        (LENS, ("material", "refractive_index"), "1.5x", "Refractive index n: “1.5x” is not a "
         "number."),
        (LENS, ("material", "abbe_number"), "0.5", "Abbe number V must be at least 1, not 0.5."),
        (
            shape(Circle(radius=5e-6), AbsorbingMaterial(damping=1e15)),
            ("material", "damping"),
            "0",
            "Absorption length: the value must be greater than 0.",
        ),
        (
            shape(Polygon(vertices=((0, 0), (4e-6, 0), (4e-6, 4e-6), (0, 4e-6)))),
            ("geometry", "vertices", 0, 0),
            "9",
            "Polygon crosses itself: the side after vertex 2 and the side after vertex 4 "
            "intersect.",
        ),
        (
            shape(Polygon(vertices=((0, 0), (4e-6, 0), (4e-6, 4e-6), (0, 4e-6)))),
            ("geometry", "vertices", 1, 0),
            "0",
            "Vertex 1 repeats the next vertex.",
        ),
        (shape(GRATING), ("geometry", "slit_count"), "7.5", "Number of slits: it must be a whole "
         "number."),
        (shape(GRATING), ("geometry", "slit_count"), "0", "Number of slits must be a whole number "
         "from 1 to 2,000, not 0."),
        (shape(GRATING), ("geometry", "slit_count"), "5000", "Number of slits must be a whole "
         "number from 1 to 2,000, not 5,000."),
        (shape(GRATING), ("geometry", "slit_count"), "1e400", "Number of slits: the number is too "
         "large."),
        (shape(GRATING), ("geometry", "slit_width"), "0.9", "Slit width must be less than the "
         "spacing of 0.8 µm, not 0.9 µm."),
        (shape(GRATING), ("geometry", "spacing"), "0.4", "Slit width must be less than the "
         "spacing of 0.4 µm, not 0.4 µm."),
    ],
)  # fmt: skip
def test_the_models_messages_in_the_words_of_the_panel(node, path, text, message):
    desk = Desk(project_with(node), ELEMENT)
    before = desk.document.project
    desk.type(path, text)
    assert desk.editor.message == message
    assert desk.document.project is before


def test_messages_of_the_settings():
    desk = Desk(project_with(), SCENE_PATH)
    desk.type((CELLS_PER_WAVELENGTH,), "0")
    assert desk.editor.message == "Cells per wavelength must be greater than 0, not 0."
    desk.type((CELLS_PER_WAVELENGTH,), "10")
    assert not desk.editor.has_draft
    desk.type(("width",), "0.01")
    assert desk.editor.message == (
        "Scene must be at least one cell wide and high: width 0.01 µm and height 33 µm, "
        "cell size 0.055 µm."
    )
    desk.document.select(DISPLAY_PATH)
    desk.type(("playback_speed",), "50")
    assert desk.editor.message == "Playback speed must be within [0.25, 20.0], not 50 Periods/s."


def test_no_message_names_an_attribute():
    """Whatever is typed, the user reads neither ``Lens.radius_1`` nor powers of ten of a metre."""
    nodes = [LENS, MIRROR, shape(Rectangle(width=1e-6, height=1e-6)), axis()]
    nodes += [shape(Polygon(vertices=((0, 0), (4e-6, 0), (0, 4e-6)))), shape(GRATING)]
    nodes += [source(GaussianBeam(waist=2e-6), ContinuousWave(ramp_time=T))]
    project = project_with(*nodes, Probe(pose=Pose(), length=1e-6))
    texts = ("0", "-3", "1e400", "-1e400", "1e-400", "", "x", "1e200", "-1e200", "1e30")
    messages = set()
    for node_path in every_path(project):
        for text in texts:
            desk = Desk(project, node_path)
            for placed in list(every_number_and_text(desk)):
                desk.editor.enter_text(placed, text)
                messages.add(desk.editor.message)
                desk.editor.discard()
    assert len(messages) > 40
    for message in messages:
        assert "_" not in message and "e-0" not in message and " m " not in message, message
        assert not any(f"{model_class.__name__}." in message for model_class in FIELDS), message


def test_an_abbe_number_that_takes_n_below_one_is_a_draft_with_its_message():
    """The wavelength of the Source decides: at 0.55 µm the same number is fine."""
    red = replace(source(PointSource()), wavelength=0.85e-6)
    desk = Desk(project_with(LENS, red), ELEMENT)
    before = desk.document.project
    desk.type(("material", "abbe_number"), "1")
    assert desk.document.project is before and desk.editor.has_draft
    assert desk.editor.message == (
        "The Abbe number of the Material is too small (Lens 1): n would be 0.9968 at 0.85 µm, and "
        "must be at least 1 at every wavelength in use."
    )
    desk.type(("material", "abbe_number"), "1.1")
    assert not desk.editor.has_draft and desk.node.material.abbe_number == 1.1


def test_a_custom_index_is_constant_until_it_gets_an_abbe_number():
    desk = Desk(project_with(LENS), ELEMENT)
    path = ("material", "abbe_number")
    placed = desk.field(*path)
    assert desk.editor.is_special(placed) and desk.editor.text(placed) == "∞"
    desk.editor.set_special(placed, False)
    assert desk.node.material == CustomIndexMaterial(refractive_index=1.5, abbe_number=10.0)
    desk.type(path, "∞")
    assert desk.node.material == LENS.material
    desk.type(path, "64")
    desk.editor.set_special(placed, True)
    assert desk.node.material == LENS.material


# ============================================
# KINDS AND SPECIAL VALUES
# ============================================


def test_only_the_allowed_materials_are_offered():
    def labels(node):
        desk = Desk(project_with(node), ELEMENT)
        return [option.label for option in desk.field("material").field.options]

    glasses = ["N-BK7", "N-ZK7", "N-SK16", "F2", "N-SF11", "S-FPL53", "Fused silica", "CaF₂"]
    glasses.append("Custom n")
    assert labels(LENS) == glasses
    assert labels(MIRROR) == ["Reflective"]
    assert labels(shape(Circle(radius=1e-6))) == [*glasses, "Reflective", "Absorbing"]


@pytest.mark.parametrize(
    "wavelength", [0.2e-6, 0.55e-6, 4e-6]
)  # [m] also outside the glasses' range
@pytest.mark.parametrize("height", [18e-6, 73e-6])  # [m]
def test_every_kind_starts_with_valid_values(wavelength, height):
    scene = {"design_wavelength": wavelength, "cell_size": wavelength / 10, "height": height}
    nodes = {
        ELEMENT: shape(Circle(radius=5e-6)),
        SOURCE: source(PointSource()),
    }
    for node_path, node in nodes.items():
        desk = Desk(project_with(node, **scene), node_path)
        choices = [p for p in desk.editor.fields() if isinstance(p.field, ChoiceField)]
        assert len(choices) == (3 if node_path is SOURCE else 2)
        for placed in choices:
            for index, option in enumerate(placed.field.options):
                desk.editor.choose(placed, index)
                if desk.editor.has_draft:  # a glass outside its range
                    reason = f"is outside the range of {option.label}, the Material of"
                    assert reason in desk.editor.message
                    desk.editor.discard()
                    continue
                assert desk.editor.option_index(placed) == index, option.label


def test_choosing_the_present_kind_again_keeps_its_values():
    node = source(LineSource(length=1.23e-6))
    desk = Desk(project_with(node), SOURCE)
    desk.choose(("shape",), "Line Source")
    assert desk.node == node and desk.document.undo_label is None


def test_another_kind_in_a_draft_forgets_the_values_typed_for_the_old_one():
    desk = Desk(project_with(shape(Rectangle(width=1e-6, height=2e-6))), ELEMENT)
    desk.type(("geometry", "width"), "-1")
    assert desk.editor.has_draft
    desk.choose(("geometry",), "Circle")
    assert not desk.editor.has_draft and isinstance(desk.node.geometry, Circle)


def test_a_kind_chosen_in_a_draft_shows_its_fields_and_is_applied_with_the_rest():
    desk = Desk(project_with(shape(Circle(radius=5e-6))), ELEMENT)
    desk.type(("pose", "x"), "?")
    desk.choose(("geometry",), "Rectangle")
    desk.type(("geometry", "width"), "2.5")
    assert isinstance(desk.node.geometry, Circle) and desk.editor.is_unapplied(
        desk.field("geometry")
    )
    desk.type(("pose", "x"), "31")
    height = builder_node(BuilderItem.RECTANGLE, SCENE_IN_CODE, 0, 0).geometry.height
    assert desk.node.geometry == Rectangle(width=2.5e-6, height=height)
    assert desk.node.pose.x == 31e-6 and desk.edit_count() == 1


def test_flat_surfaces_have_a_way_in_and_out():
    desk = Desk(project_with(LENS), ELEMENT)
    rear, front = desk.field("radius_2"), desk.field("radius_1")
    assert desk.editor.is_special(rear) and desk.editor.text(rear) == "∞"
    desk.editor.set_special(rear, False)
    assert not desk.editor.has_draft and desk.node.radius_2 < 0  # bulges outwards
    desk.editor.set_special(front, True)
    assert desk.node.radius_1 == math.inf and desk.editor.is_special(front)
    desk.type(("radius_1",), "12")  # typing a number curves it again
    assert desk.node.radius_1 == 12e-6
    for word in ("∞", "inf", "Flat", " flat "):
        desk.type(("radius_1",), word)
        assert desk.node.radius_1 == math.inf
        desk.type(("radius_1",), "12")


@pytest.mark.parametrize("thickness", [6e-6, 2.6e-6, 0.2e-6])
@pytest.mark.parametrize("aperture", [5e-6, 15e-6, 33e-6])
def test_a_flat_surface_becomes_curved_without_a_draft(thickness, aperture):
    lens = replace(LENS, radius_1=math.inf, centre_thickness=thickness, clear_aperture=aperture)
    for name in ("radius_1", "radius_2"):
        desk = Desk(project_with(lens), ELEMENT)
        desk.editor.set_special(desk.field(name), False)
        assert not desk.editor.has_draft, desk.editor.message
        assert math.isfinite(getattr(desk.node, name))
    mirror = replace(MIRROR, radius=math.inf, clear_aperture=10 * aperture)
    desk = Desk(project_with(mirror), ELEMENT)
    desk.editor.set_special(desk.field("radius"), False)
    assert not desk.editor.has_draft and desk.node.radius < 0


def test_a_collimated_beam_has_a_way_in_and_out():
    desk = Desk(project_with(source(GaussianBeam(waist=3e-6))), SOURCE)
    placed = desk.field("shape", "focus_distance")
    assert desk.editor.is_special(placed)
    desk.editor.set_special(placed, False)
    assert desk.node.shape.focus_distance == pytest.approx(33e-6)
    desk.editor.set_special(placed, True)
    assert desk.node.shape.focus_distance == math.inf


def test_periodic_edges_lose_their_kinds_and_get_absorbing_ones_back():
    edges = replace(Edges.uniform(EdgeKind.ABSORBING), left=EdgeKind.REFLECTIVE)
    desk = Desk(project_with(edges=edges), SCENE_PATH)
    desk.editor.switch(desk.field("edges", "periodic_x"), True)
    shown = [placed.path[-1] for placed in desk.editor.fields() if placed.path[0] == "edges"]
    assert shown == ["periodic_x", "periodic_y", "bottom", "top"]
    desk.editor.switch(desk.field("edges", "periodic_x"), False)
    assert desk.node.edges == Edges.uniform(EdgeKind.ABSORBING)


def test_the_last_visible_view_is_locked():
    desk = Desk(project_with(), DISPLAY_PATH)
    field, intensity = desk.field("field_view_visible"), desk.field("intensity_view_visible")
    assert not desk.editor.is_locked(field) and not desk.editor.is_locked(intensity)
    desk.editor.switch(field, False)
    assert desk.editor.is_locked(intensity) and not desk.editor.is_locked(field)


def test_vertices_are_added_and_removed():
    square = ((0.0, 0.0), (4e-6, 0.0), (4e-6, 4e-6), (0.0, 4e-6))
    desk = Desk(project_with(shape(Polygon(vertices=square))), ELEMENT)
    placed = desk.field("geometry", "vertices")
    desk.editor.insert_vertex(placed, 3)
    assert desk.node.geometry.vertices == (*square, (0.0, 2e-6))
    desk.editor.remove_vertex(placed, 1)
    assert desk.node.geometry.vertices == (square[0], *square[2:], (0.0, 2e-6))
    desk.editor.remove_vertex(placed, 3)
    desk.editor.remove_vertex(placed, 1)  # two are left: no Polygon
    assert desk.editor.message == "Polygon needs at least 3 vertices, got 2."
    assert len(desk.node.geometry.vertices) == 3
    desk.editor.insert_vertex(placed, 0)
    assert desk.editor.message.startswith("Polygon has zero area")


# ============================================
# THE DESIGN WAVELENGTH AND THE TREE ORDER
# ============================================


def test_the_design_wavelength_keeps_the_cells_per_wavelength():
    project = project_with(LENS)
    desk = Desk(project, SCENE_PATH)
    desk.type(("design_wavelength",), "0.633")
    assert desk.node == with_design_wavelength(project.scene, 0.633e-6)
    assert desk.editor.text(desk.field(CELLS_PER_WAVELENGTH)) == "10"
    desk.type(("design_wavelength",), "0.55")
    assert desk.node == project.scene


def test_a_design_wavelength_outside_the_range_of_a_material_is_a_draft_with_its_message():
    lens = replace(LENS, material=LibraryMaterial(name="N-BK7"))
    desk = Desk(project_with(lens), SCENE_PATH)
    before = desk.document.project
    desk.type(("design_wavelength",), "5")
    assert desk.document.project is before and desk.editor.has_draft
    assert desk.editor.message == (
        "The Design Wavelength (5 µm) is outside the range of N-BK7, the Material of Lens 1, "
        "whose dispersion formula is valid from 0.3 to 2.5 µm."
    )


def test_wavelength_and_resolution_in_one_draft():
    desk = Desk(project_with(), SCENE_PATH)
    desk.type(("width",), "0.03")  # less than one cell
    desk.type(("design_wavelength",), "0.5")
    desk.type((CELLS_PER_WAVELENGTH,), "20")
    assert not desk.editor.has_draft
    assert desk.node.width == 0.03e-6 and desk.node.cell_size == 0.5e-6 / 20
    assert desk.edit_count() == 1


# ============================================
# A WAVELENGTH FOR EACH SOURCE (WP2.5b)
# ============================================

BLUE = 450e-9  # [m]
SWITCH = ("type_frequency",)


def waves(*wavelengths, signal=ContinuousWave.with_default_ramp):
    """A Project with a Point Source for each wavelength [m]; None follows the Design Wavelength."""
    return project_with(
        *(
            replace(source(PointSource(), signal(wavelength or WAVELENGTH)), wavelength=wavelength)
            for wavelength in wavelengths
        )
    )


def shown(desk, *path):
    placed = desk.field(*path)
    return f"{desk.editor.text(placed)} {desk.editor.unit_text(placed)}"


def test_a_wavelength_and_its_frequency_are_both_shown_and_one_is_typed():
    desk = Desk(waves(None, BLUE), SCENE_PATH)
    before = desk.document.project
    for path, wavelength, frequency, expected in (
        (SCENE_PATH, "design_wavelength", "design_frequency", ("0.55 µm", "545.0771964 THz")),
        (SOURCE, "wavelength", "frequency", ("0.55 µm", "545.0771964 THz")),
        (NodePath(NodeGroup.SOURCES, 1), "wavelength", "frequency", ("0.45 µm", "666.2054622 THz")),
    ):
        desk.document.select(path)
        for typed_as_frequency in (False, True, False):
            desk.editor.switch(desk.field(*SWITCH), typed_as_frequency)
            assert (shown(desk, wavelength), shown(desk, frequency)) == expected
            assert desk.editor.is_locked(desk.field(wavelength)) is typed_as_frequency
            assert desk.editor.is_locked(desk.field(frequency)) is not typed_as_frequency
            locked = frequency if not typed_as_frequency else wavelength
            desk.type((locked,), "0.3")  # not possible in the panel
    assert desk.document.project is before and desk.document.undo_label is None
    assert not desk.editor.has_draft


def test_a_typed_frequency_is_shown_as_it_was_typed():
    rng = random.Random(5)
    desk = Desk(waves(None), SOURCE)
    desk.editor.switch(desk.field(*SWITCH), True)
    for _ in range(300):
        text = f"{rng.uniform(300, 900):.{rng.randint(1, 6)}f}".rstrip("0") + "1"  # no last 0
        desk.type(("frequency",), text)
        assert desk.editor.text(desk.field("frequency")) == text
        assert desk.node.wavelength == SPEED_OF_LIGHT / float(f"{text}e12")
    for text, frequency in (("0.6 PHz", 6e14), ("600000 GHz", 6e14), ("6e14 Hz", 6e14)):
        desk.type(("frequency",), text)
        assert desk.node.wavelength == SPEED_OF_LIGHT / frequency


@pytest.mark.parametrize("text", ["0", "-500"])
def test_an_impossible_wavelength_or_frequency_is_a_draft_with_the_reason(text):
    desk = Desk(waves(None), SOURCE)
    before = desk.document.project
    desk.type(("wavelength",), text)
    assert desk.editor.message == "Wavelength: the value must be greater than 0."
    assert shown(desk, "time_signal", "ramp_time") == "3 Periods (5.504 fs)"
    desk.editor.switch(desk.field(*SWITCH), True)  # keeps the Draft
    desk.type(("frequency",), text)  # in place of what was typed for the wavelength
    assert desk.editor.message == "Frequency: the value must be greater than 0."
    assert desk.editor.text(desk.field("wavelength")) == "0.55"
    assert desk.document.project is before
    desk.type(("frequency",), "500")
    assert not desk.editor.has_draft and desk.edit_count() == 1


def test_a_source_leaves_the_design_wavelength_and_returns_to_it():
    desk = Desk(waves(None), SOURCE)
    before = desk.document.project
    light, field = desk.field("light"), desk.field("wavelength")
    assert desk.editor.option_index(light) == 0 and desk.editor.text(field) == "0.55"
    desk.choose(("light",), "Own wavelength")
    assert desk.node == replace(before.scene.sources[0], wavelength=WAVELENGTH)
    assert desk.document.project.scene.cell_size == before.scene.cell_size
    desk.type(("wavelength",), "0.45")
    assert desk.editor.option_index(light) == 1
    desk.choose(("light",), "Design Wavelength")
    assert desk.document.project == before
    desk.type(("wavelength",), "0.45")  # a number alone gives it its own
    assert desk.editor.option_index(light) == 1 and desk.node.wavelength == BLUE


def test_another_wavelength_keeps_the_oscillations_and_the_resolution_in_one_edit():
    for signal, name in (
        (ContinuousWave.with_default_ramp, "ramp_time"),
        (Pulse.with_default_width, "envelope_width"),
    ):
        project = waves(None, signal=signal)
        started = replace(project.scene.sources[0], start_time=7 * T)
        project = replace_node(project, SOURCE, started).project
        desk = Desk(project, SOURCE)
        periods = shown(desk, "time_signal", name).split()[0]
        desk.type(("wavelength",), "0.45")
        scene = desk.document.project.scene
        assert scene.sources[0] == replace(started, wavelength=BLUE, time_signal=signal(BLUE))
        assert scene.cell_size == BLUE / 10
        assert shown(desk, "time_signal", name).split()[0] == periods
        assert shown(desk, "start_time") == "7 Periods (12.84 fs)"  # of the Design Wavelength
        assert desk.document.undo_label == "Change Wavelength of Point Source"
        assert desk.edit_count() == 1
        desk.type(("wavelength",), "0.65")  # longer than the Design Wavelength
        assert desk.document.project.scene.cell_size == project.scene.cell_size
        desk.document.undo()
        desk.document.undo()
        assert desk.document.project == project


def test_the_times_of_a_source_are_typed_in_its_own_periods():
    desk = Desk(waves(BLUE), SOURCE)
    desk.type(("time_signal", "ramp_time"), "5")
    assert desk.node.time_signal == ContinuousWave(ramp_time=5 * period(BLUE))
    desk.type(("time_signal", "ramp_time"), "5 fs")
    assert desk.node.time_signal == ContinuousWave(ramp_time=5e-15)
    desk.choose(("time_signal",), "Pulse")
    assert desk.node.time_signal == Pulse.with_default_width(BLUE)
    desk.type(("time_signal", "envelope_width"), "-2")
    assert desk.editor.message == "Envelope width τ must be greater than 0, not −2 Periods."
    desk.type(("time_signal", "envelope_width"), "2")
    desk.type(("start_time",), "4")
    assert desk.node.start_time == 4 * T and not desk.editor.has_draft


def test_a_wavelength_within_a_draft_takes_its_times_along():
    """Something else is wrong, so the wavelength waits. All that is shown fits together."""
    project = waves(None)
    odd = replace(project.scene.sources[0], time_signal=ContinuousWave(ramp_time=1.2345e-15 / 3))
    project = replace_node(project, SOURCE, odd).project
    desk = Desk(project, SOURCE)
    ramp = shown(desk, "time_signal", "ramp_time").split()[0]
    desk.type(("amplitude",), "?")
    desk.type(("wavelength",), "0.45")
    assert desk.document.project is project
    assert shown(desk, "time_signal", "ramp_time").split()[0] == ramp
    desk.type(("wavelength",), "0.65")
    desk.type(("wavelength",), "0.55")
    desk.choose(("light",), "Design Wavelength")
    desk.type(("amplitude",), "1")
    assert desk.document.project is project and not desk.editor.has_draft  # every bit
    # a ramp typed before the wavelength counts as many Periods as typed
    desk.type(("amplitude",), "?")
    desk.type(("time_signal", "ramp_time"), "4")
    desk.type(("wavelength",), "0.45")
    desk.type(("amplitude",), "2")
    expected = ContinuousWave(ramp_time=4 * period(BLUE))
    assert desk.node.time_signal == expected and desk.edit_count() == 1


def test_a_text_typed_for_the_ramp_survives_another_wavelength():
    desk = Desk(waves(None), SOURCE)
    desk.type(("time_signal", "ramp_time"), "soon")
    desk.type(("wavelength",), "0.45")
    assert desk.editor.text(desk.field("time_signal", "ramp_time")) == "soon"
    desk.type(("time_signal", "ramp_time"), "3")
    assert desk.node == replace(waves(BLUE).scene.sources[0]) and desk.edit_count() == 1


def test_the_design_wavelength_takes_along_what_follows_it():
    project = waves(None, BLUE)
    desk = Desk(project, SCENE_PATH)
    desk.type(("design_wavelength",), "0.633")
    follower, own = desk.node.sources
    assert follower.time_signal == ContinuousWave.with_default_ramp(633e-9)
    assert own is project.scene.sources[1]
    assert desk.node.cell_size == project.scene.cell_size  # the blue Source still sets it
    assert desk.document.project.simulation == project.simulation
    desk.type(("design_wavelength",), "0.4")
    assert desk.node.cell_size == pytest.approx(40e-9, rel=1e-15)
    assert desk.editor.text(desk.field(CELLS_PER_WAVELENGTH)) == "10"
    desk.type((CELLS_PER_WAVELENGTH,), "12")
    assert desk.node.cell_size == 0.4e-6 / 12
    for _ in range(3):
        desk.document.undo()
    assert desk.document.project == project


# ============================================
# Cementing
# ============================================

FRONT_LENS = Lens(
    name="Crown",
    radius_1=40e-6,
    radius_2=-30e-6,
    conic_2=-0.7,
    centre_thickness=6e-6,
    clear_aperture=20e-6,
    material=CustomIndexMaterial(refractive_index=1.5),
)
REAR_LENS = replace(FRONT_LENS, name="Flint", radius_1=-50e-6, radius_2=math.inf, conic_2=0.0)


def desk_at_a_doublet(selected=1, gap=0.0, front=FRONT_LENS, rear=REAR_LENS):
    entries = (AxisEntry(gap=5e-6, element=front), AxisEntry(gap=gap, element=rear))
    axis = OpticalAxis(pose=Pose(10e-6, 16.5e-6), entries=entries)
    return Desk(project_with(axis), NodePath(NodeGroup.OPTICAL_ELEMENTS, 0, selected))


@pytest.mark.parametrize(
    ("selected", "name", "conic_name", "expected"),
    [(1, "radius_1", "conic_1", (-30e-6, -0.7)), (0, "radius_2", "conic_2", (-50e-6, 0.0))],
)
def test_cementing_copies_the_surface_that_touches(selected, name, conic_name, expected):
    """From either side, as one Edit. Everything else of both Lenses stays."""
    desk = desk_at_a_doublet(selected)
    before = desk.document.project
    field = desk.field("element", name)
    touching = desk.editor.touching_surface(field)
    assert (touching.radius, touching.conic, touching.is_same) == (*expected, False)
    assert (touching.name, touching.side) == (("Crown", "rear") if selected else ("Flint", "front"))
    desk.editor.cement(field)
    assert desk.edit_count() == 1 and not desk.editor.has_draft
    lenses = [entry.element for entry in desk.document.project.scene.optical_elements[0].entries]
    wanted = [FRONT_LENS, REAR_LENS]
    wanted[selected] = replace(wanted[selected], **{name: expected[0], conic_name: expected[1]})
    assert lenses == wanted
    assert desk.document.project.scene.cemented_pairs() == ((0, 1),)
    assert desk.editor.touching_surface(field).is_same
    desk.editor.cement(field)  # nothing left to copy
    assert desk.edit_count() == 1
    # independent afterwards
    desk.type(("element", name), "-70")
    assert not desk.document.project.scene.cemented_pairs()
    for _ in range(2):
        desk.document.undo()
    assert desk.document.project == before


def test_only_a_lens_that_touches_can_be_cemented():
    mirror = replace(MIRROR, pose=None)
    for desk in (
        desk_at_a_doublet(gap=0.1e-6),
        desk_at_a_doublet(front=mirror),
        Desk(project_with(LENS), ELEMENT),
    ):
        for field in desk.editor.fields():
            assert desk.editor.touching_surface(field) is None
    desk = desk_at_a_doublet(gap=1e-10)  # far thinner than light can tell
    assert desk.editor.touching_surface(desk.field("element", "radius_1")) is not None
    assert desk.editor.touching_surface(desk.field("element", "radius_2")) is None  # the last one
    assert desk.editor.touching_surface(desk.field("element", "centre_thickness")) is None


def test_a_surface_that_the_lens_is_too_thin_for_waits_in_the_draft():
    """The answer is the reason, and the user can give the Lens the thickness that it needs."""
    bent = replace(FRONT_LENS, radius_2=30e-6, conic_2=-1.0)
    thin = replace(REAR_LENS, radius_1=math.inf, centre_thickness=1e-6)
    desk = desk_at_a_doublet(front=bent, rear=thin)
    before = desk.document.project
    desk.editor.cement(desk.field("element", "radius_1"))
    assert desk.document.project is before
    assert desk.editor.has_draft
    assert "Lens surfaces cross" in desk.editor.message
    assert "centre_thickness" not in desk.editor.message  # in the words of the panel
    for name in ("radius_1", "conic_1"):
        assert desk.editor.is_unapplied(desk.field("element", name))
    desk.type(("element", "centre_thickness"), "3")
    assert not desk.editor.has_draft
    assert (desk.node.radius_1, desk.node.conic_1) == (30e-6, -1.0)
    assert desk.document.project.scene.cemented_pairs() == ((0, 1),)
    assert desk.edit_count() == 1


def test_moving_an_element_down_changes_the_winner_of_an_overlap():
    """Seen in the rasterized Scene."""
    glass = replace(shape(Circle(radius=5e-6)), name="Glass")
    stop = replace(shape(Circle(radius=5e-6), ReflectiveMaterial()), name="Stop")
    project = project_with(glass, stop, cell_size=0.2e-6)
    document = Document(project)
    middle = tuple(slice(147, 153) for _ in range(2))

    def is_reflective(scene):
        grid = rasterize(scene)
        visible = grid.reflective_mask[grid.layout.visible_slices]
        return visible[middle[0], slice(79, 86)]

    assert np.all(is_reflective(document.project.scene))
    document.apply(move_node_down(document.project, ELEMENT))
    assert [node.name for node in document.project.scene.optical_elements] == ["Stop", "Glass"]
    assert not np.any(is_reflective(document.project.scene))
