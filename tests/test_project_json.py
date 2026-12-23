"""Project JSON: save and load round trip, strict JSON, and clear errors for bad files (WP1.2)."""

import json
import math

import pytest

from wave_dojo.model import (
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
    Project,
    ProjectError,
    Pulse,
    Rectangle,
    ReflectiveMaterial,
    ScaleMode,
    Scene,
    SimulationSettings,
    Source,
    WavePacket,
)
from wave_dojo.model.project_json import (
    FORMAT_VERSION,
    load_project,
    project_from_dict,
    project_from_json,
    project_to_dict,
    project_to_json,
    save_project,
)

DESIGN_WAVELENGTH = 500e-9  # [m]


@pytest.fixture
def full_project() -> Project:
    """A Project that uses every element, geometry, Material, Source shape and time signal, and
    a name on every kind of node (the others have none)."""
    bk7 = LibraryMaterial(name="N-BK7")
    plano_convex = Lens(
        name="Collimator",
        radius_1=12.3e-6,
        radius_2=math.inf,
        conic_1=-2.3,
        conic_2=0.7,
        centre_thickness=2.1e-6,
        clear_aperture=8e-6,
        material=bk7,
    )
    axis = OpticalAxis(
        name="Optical Axis 1",
        pose=Pose(3e-6, 10e-6, math.radians(10.0)),
        entries=[
            AxisEntry(gap=2e-6, element=plano_convex),
            AxisEntry(
                gap=1e-6,
                element=BasicShape(
                    geometry=Rectangle(width=1e-6, height=6e-6),
                    material=CustomIndexMaterial(refractive_index=1.7, abbe_number=10.0),
                ),
            ),
        ],
    )
    scene = Scene(
        width=40e-6,
        height=20e-6,
        cell_size=25e-9,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=Edges(periodic_y=True, left=EdgeKind.ABSORBING, right=EdgeKind.REFLECTIVE),
        optical_elements=[
            BasicShape(
                name="Prism µ",
                pose=Pose(30e-6, 5e-6, 0.25),
                geometry=Polygon(vertices=[(0.0, 0.0), (4e-6, 0.0), (2e-6, 3.4641e-6)]),
                material=LibraryMaterial(name="N-SF11"),
            ),
            axis,
            CurvedMirror(
                name="Curved Mirror 1",
                pose=Pose(35e-6, 15e-6, math.pi),
                radius=-30e-6,
                conic=-1.0,
                clear_aperture=8e-6,
                thickness=0.5e-6,
            ),
            BasicShape(
                pose=Pose(20e-6, 2e-6),
                geometry=Ellipse(semi_axis_x=2e-6, semi_axis_y=1e-6),
                material=AbsorbingMaterial(damping=3.2e14),
            ),
            BasicShape(
                pose=Pose(10e-6, 2e-6),
                geometry=Circle(radius=0.7e-6),
                material=ReflectiveMaterial(),
            ),
            BasicShape(
                name="Diffraction Grating 1",
                pose=Pose(15e-6, 12e-6, 0.1),
                geometry=DiffractionGrating(
                    spacing=0.8e-6, slit_width=0.3e-6, slit_count=12, thickness=0.55e-6
                ),
                material=ReflectiveMaterial(),
            ),
        ],
        sources=[
            Source(
                name="Laser",
                pose=Pose(1e-6, 10e-6),
                amplitude=1.0,
                shape=GaussianBeam(waist=2e-6, focus_distance=15e-6),
                time_signal=ContinuousWave.with_default_ramp(DESIGN_WAVELENGTH),
            ),
            Source(
                pose=Pose(1e-6, 4e-6, -0.1),
                amplitude=0.5,
                shape=LineSource(length=3e-6, one_sided=True),
                time_signal=Pulse.with_default_width(DESIGN_WAVELENGTH),
                start_time=1.7e-14,
            ),
            Source(
                pose=Pose(5e-6, 18e-6),
                amplitude=-2.0,
                shape=PointSource(),
                time_signal=WavePacket(),
            ),
            Source(
                pose=Pose(5e-6, 16e-6),
                amplitude=1.0,
                shape=GaussianBeam(waist=1e-6, one_sided=True),
                time_signal=WavePacket(),
            ),
        ],
        probes=[Probe(name="Focus", pose=Pose(25e-6, 10e-6, 0.1), length=10e-6)],
    )
    return Project(
        scene=scene,
        simulation=SimulationSettings(duration=1.234e-13, auto_precompute=False),
        display=DisplaySettings(
            field_colormap=FieldColormap.RED_WHITE_BLUE,
            intensity_colormap=IntensityColormap.VIRIDIS,
            gain=2.5,
            scale_mode=ScaleMode.AUTO,
            intensity_gain=0.5,
            intensity_scale_mode=ScaleMode.FIXED,
            playback_speed=0.25,
            intensity_view_visible=False,
        ),
    )


def minimal_project_dict() -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "scene": {
            "width": 20e-6,
            "height": 10e-6,
            "cell_size": 25e-9,
            "design_wavelength": 500e-9,
        },
        "simulation": {"duration": 1e-13},
    }


# ============================================
# Round trip
# ============================================


def test_save_then_load_returns_an_identical_project(full_project, tmp_path):
    path = tmp_path / "setup.json"
    save_project(full_project, path)
    assert load_project(path) == full_project


def test_round_trip_is_stable(full_project):
    text = project_to_json(full_project)
    assert project_to_json(project_from_json(text)) == text


def test_file_is_strict_json_with_format_version(full_project):
    def reject_constant(name):
        raise AssertionError(f"non-standard JSON constant {name}")

    data = json.loads(project_to_json(full_project), parse_constant=reject_constant)
    assert data["format_version"] == FORMAT_VERSION
    lens = data["scene"]["optical_elements"][1]["entries"][0]["element"]
    assert lens["radius_2"] is None  # flat surface
    assert "pose" not in lens  # attached elements are positioned by their Gap


def test_minimal_file_gets_defaults():
    project = project_from_dict(minimal_project_dict())
    assert project.scene.edges == Edges.uniform(EdgeKind.ABSORBING)
    assert project.display == DisplaySettings()
    assert project.simulation.auto_precompute is True


@pytest.mark.parametrize("budget", [None, 4_000_000_000, "a quarter"])
def test_the_checkpoint_budget_of_an_older_file_is_dropped(budget, tmp_path):
    """It was a setting until WP3.3. The file opens, and saving it loses the key."""
    data = minimal_project_dict()
    data["simulation"]["checkpoint_budget"] = budget
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    project = load_project(path)
    assert project == project_from_dict(minimal_project_dict())
    save_project(project, path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["format_version"] == FORMAT_VERSION == 1
    assert saved["simulation"] == {"duration": 1e-13, "auto_precompute": True}


def test_a_file_with_the_removed_colormap_opens_with_the_default(tmp_path):
    """Wildfire was the default until WP3.16, so most older files name it."""
    data = minimal_project_dict() | {"display": {"field_colormap": "wildfire", "gain": 2.0}}
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    project = load_project(path)
    assert project.display == DisplaySettings(gain=2.0)
    assert data["display"]["field_colormap"] == "wildfire"  # what was read isn't changed
    save_project(project, path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["display"]["field_colormap"] == "red_black_blue"
    data["display"]["field_colormap"] = "wildfires"
    with pytest.raises(ProjectError, match="field_colormap: expected one of"):
        project_from_dict(data)


def test_only_that_old_key_is_accepted():
    data = minimal_project_dict()
    data["simulation"] |= {"checkpoint_budget": None, "checkpoint_limit": 1}
    with pytest.raises(ProjectError, match="unknown key 'checkpoint_limit'"):
        project_from_dict(data)


def test_names_and_unlinked_display_settings_are_in_the_file(full_project):
    data = project_to_dict(full_project)
    axis = data["scene"]["optical_elements"][1]
    assert axis["name"] == "Optical Axis 1"
    assert [entry["element"]["name"] for entry in axis["entries"]] == ["Collimator", ""]
    assert data["scene"]["sources"][0]["name"] == "Laser"
    assert data["scene"]["probes"][0]["name"] == "Focus"
    assert data["display"]["intensity_gain"] == 0.5
    assert data["display"]["intensity_scale_mode"] == "fixed"


@pytest.mark.parametrize(
    "shape", [{"type": "line", "length": 3e-6}, {"type": "gaussian_beam", "waist": 2e-6}]
)
def test_a_source_is_two_sided_unless_the_file_says_otherwise(shape):
    """Files from before WP2.5a don't have the key and must keep their picture."""

    def read(shape):
        data = minimal_project_dict()
        data["scene"]["sources"] = [
            {
                "pose": {"x": 1e-6, "y": 5e-6},
                "amplitude": 1.0,
                "shape": shape,
                "time_signal": {"type": "wave_packet"},
            }
        ]
        return project_from_dict(data).scene.sources[0].shape

    assert read(shape).one_sided is False
    assert read(shape | {"one_sided": True}).one_sided is True
    with pytest.raises(ProjectError, match=r"sources\[0\]\.shape\.one_sided: expected true or"):
        read(shape | {"one_sided": 1})
    with pytest.raises(ProjectError, match=r"unknown key 'one_sided'"):
        read({"type": "point", "one_sided": True})


def test_a_node_is_on_unless_the_file_says_otherwise(full_project):
    """Files from before WP3.8 don't have the key. What is on an Optical Axis keeps its own."""
    data = project_to_dict(full_project)
    scene = data["scene"]
    axis = scene["optical_elements"][1]
    attached = [entry["element"] for entry in axis["entries"]]
    nodes = [*scene["optical_elements"], *attached, *scene["sources"], *scene["probes"]]
    assert len(nodes) == 13
    for node in nodes:
        assert node.pop("enabled") is True
    assert project_from_dict(data) == full_project
    for node in nodes:
        node["enabled"] = False
        changed = project_from_dict(data)
        assert changed != full_project
        assert project_from_json(project_to_json(changed)) == changed
        assert project_to_json(changed).count('"enabled": false') == 1
        node["enabled"] = "no"
        with pytest.raises(ProjectError, match=r"enabled: expected true or false, got string 'no'"):
            project_from_dict(data)
        del node["enabled"]


def test_surfaces_are_circles_unless_the_file_says_otherwise(full_project):
    """Files from before WP3.9 don't have the conic constants."""
    data = project_to_dict(full_project)
    axis, mirror = data["scene"]["optical_elements"][1:3]
    lens = axis["entries"][0]["element"]
    assert (lens.pop("conic_1"), lens.pop("conic_2"), mirror.pop("conic")) == (-2.3, 0.7, -1.0)
    axis, mirror = project_from_dict(data).scene.optical_elements[1:3]
    lens = axis.entries[0].element
    assert (lens.conic_1, lens.conic_2, mirror.conic) == (0.0, 0.0, 0.0)
    data["scene"]["optical_elements"][2]["conic"] = "a parabola"
    with pytest.raises(ProjectError, match=r"conic: expected a number"):
        project_from_dict(data)


def test_linked_display_settings_are_null():
    data = project_to_dict(project_from_dict(minimal_project_dict()))
    assert data["display"]["intensity_gain"] is None
    assert data["display"]["intensity_scale_mode"] is None
    assert project_from_dict(data).display == DisplaySettings()


@pytest.mark.parametrize(
    ("present", "missing"),
    [
        ({"intensity_gain": 2.0}, "intensity_scale_mode"),
        ({"intensity_scale_mode": "auto"}, "intensity_gain"),
        ({"intensity_gain": 2.0, "intensity_scale_mode": None}, "intensity_scale_mode"),
    ],
)
def test_one_intensity_setting_without_the_other_is_rejected(present, missing):
    data = minimal_project_dict()
    data["display"] = present
    with pytest.raises(ProjectError, match=rf"display: DisplaySettings.* but {missing} is not"):
        project_from_dict(data)


def test_a_name_must_be_text():
    data = minimal_project_dict()
    data["scene"]["probes"] = [{"name": 5, "pose": {"x": 0.0, "y": 0.0}, "length": 1e-6}]
    with pytest.raises(ProjectError, match=r"scene\.probes\[0\]\.name: expected a string"):
        project_from_dict(data)
    with pytest.raises(ProjectError, match="Probe.name must be text"):
        Probe(name=None, pose=Pose(), length=1e-6)


def test_integer_numbers_are_accepted():
    data = minimal_project_dict()
    data["display"] = {"gain": 2}
    assert project_from_dict(data).display.gain == 2.0


def test_saving_does_not_leave_a_temporary_file(full_project, tmp_path):
    save_project(full_project, tmp_path / "setup.json")
    assert [path.name for path in tmp_path.iterdir()] == ["setup.json"]


def test_dict_form_matches_saved_file(full_project, tmp_path):
    path = tmp_path / "setup.json"
    save_project(full_project, path)
    assert json.loads(path.read_text(encoding="utf-8")) == project_to_dict(full_project)


# ============================================
# Errors name the place in the file
# ============================================


def test_missing_key_is_reported_with_its_path():
    data = minimal_project_dict()
    del data["scene"]["cell_size"]
    with pytest.raises(ProjectError, match=r"scene: missing required key 'cell_size'"):
        project_from_dict(data)


def test_unknown_key_is_reported():
    data = minimal_project_dict()
    data["scene"]["cellsize"] = 1e-9
    with pytest.raises(ProjectError, match=r"scene: unknown key 'cellsize'"):
        project_from_dict(data)


def test_wrong_type_is_reported():
    data = minimal_project_dict()
    data["scene"]["width"] = "20 um"
    with pytest.raises(ProjectError, match=r"scene\.width: expected a number, got string"):
        project_from_dict(data)


def test_boolean_is_not_a_number():
    data = minimal_project_dict()
    data["scene"]["width"] = True
    with pytest.raises(ProjectError, match=r"scene\.width: expected a number"):
        project_from_dict(data)


def test_invalid_value_is_reported_with_its_path():
    data = minimal_project_dict()
    data["scene"]["optical_elements"] = [
        {
            "type": "basic_shape",
            "pose": {"x": 0.0, "y": 0.0, "angle": 0.0},
            "geometry": {"type": "circle", "radius": -1e-6},
            "material": {"type": "reflective"},
        }
    ]
    with pytest.raises(
        ProjectError, match=r"scene\.optical_elements\[0\]\.geometry: Circle\.radius must be > 0"
    ):
        project_from_dict(data)


def test_unknown_material_in_file_is_reported():
    data = minimal_project_dict()
    data["scene"]["optical_elements"] = [
        {
            "type": "basic_shape",
            "pose": {"x": 0.0, "y": 0.0, "angle": 0.0},
            "geometry": {"type": "circle", "radius": 1e-6},
            "material": {"type": "library", "name": "unobtainium"},
        }
    ]
    with pytest.raises(ProjectError, match=r"material: Unknown Material 'unobtainium'"):
        project_from_dict(data)


def test_unknown_element_type_is_reported():
    data = minimal_project_dict()
    data["scene"]["optical_elements"] = [{"type": "lense"}]
    with pytest.raises(ProjectError, match=r"optical_elements\[0\]\.type: unknown.*'lense'.*lens"):
        project_from_dict(data)


def test_periodic_axis_with_edge_setting_in_file_is_rejected():
    data = minimal_project_dict()
    data["scene"]["edges"] = {"periodic_x": True, "left": "absorbing"}
    with pytest.raises(ProjectError, match=r"scene\.edges: Edges\.left.*periodic"):
        project_from_dict(data)


def test_newer_format_version_is_rejected():
    data = minimal_project_dict()
    data["format_version"] = FORMAT_VERSION + 1
    with pytest.raises(ProjectError, match="newer version of Wave Dojo"):
        project_from_dict(data)


def test_missing_format_version_is_rejected():
    data = minimal_project_dict()
    del data["format_version"]
    with pytest.raises(ProjectError, match="format_version"):
        project_from_dict(data)


def test_non_standard_json_constants_are_rejected():
    text = json.dumps(minimal_project_dict()).replace("2e-05", "Infinity")
    with pytest.raises(ProjectError, match="Infinity"):
        project_from_json(text)


def test_invalid_json_is_reported():
    with pytest.raises(ProjectError, match="not valid JSON"):
        project_from_json("{ not json")


def test_a_source_follows_the_design_wavelength_unless_the_file_says_otherwise():
    """Files from before WP2.5b don't have the key. The cell size is read as it is written, also
    when the Source has a shorter wavelength."""

    def read(**keys):
        data = minimal_project_dict()
        data["scene"]["sources"] = [
            {
                "pose": {"x": 1e-6, "y": 5e-6},
                "amplitude": 1.0,
                "shape": {"type": "point"},
                "time_signal": {"type": "wave_packet"},
            }
            | keys
        ]
        project = project_from_dict(data)
        assert project.scene.cell_size == data["scene"]["cell_size"]
        assert project_from_dict(project_to_dict(project)) == project
        return project_to_dict(project)["scene"]["sources"][0]["wavelength"]

    assert read() is None and read(wavelength=None) is None
    assert read(wavelength=443.123456789012e-9) == 443.123456789012e-9
    for wrong in (0, -4.5e-7, "blue", True):
        with pytest.raises(ProjectError, match="wavelength"):
            read(wavelength=wrong)


def test_a_custom_index_has_no_dispersion_unless_the_file_says_otherwise(full_project):
    """Files from before WP4.3 don't have the key."""
    data = project_to_dict(full_project)
    material = data["scene"]["optical_elements"][1]["entries"][1]["element"]["material"]
    assert material == {"type": "custom_index", "refractive_index": 1.7, "abbe_number": 10.0}

    def read():
        entries = project_from_dict(data).scene.optical_elements[1].entries
        return entries[1].element.material

    material["abbe_number"] = None
    constant = read()
    assert constant == CustomIndexMaterial(refractive_index=1.7)
    del material["abbe_number"]
    assert read() == constant
    for wrong, message in (("low", "expected a number or null"), (0.5, "must be >= 1")):
        material["abbe_number"] = wrong
        with pytest.raises(ProjectError, match=rf"entries\[1\].*abbe_number.*{message}"):
            read()
