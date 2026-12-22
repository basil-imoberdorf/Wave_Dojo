"""The dimensional check of the interface (WP2.9): every unit in which a value is typed or shown,
against numbers worked out here in SI units.

Nothing on the expected side comes from the application: not its speed of light, not its
conversions, not its Period. No Qt and no GPU.
"""

import cmath
import math
from dataclasses import replace

import pytest

from wave_dojo.app import (
    SCENE_PATH,
    SIMULATION_PATH,
    Document,
    NodeGroup,
    NodePath,
    PropertyEditor,
    add_node,
    new_project,
    node_at,
)
from wave_dojo.app.property_editor import PanelPreferences
from wave_dojo.model import (
    AbsorbingMaterial,
    BasicShape,
    Circle,
    ContinuousWave,
    LineSource,
    Pose,
    Pulse,
    Scene,
    SimulationSettings,
    Source,
)

LIGHT_SPEED = 299_792_458.0  # [m/s] exact by the definition of the metre
DESIGN = 500e-9  # [m] Design Wavelength
OWN = 400e-9  # [m] the second Source's wavelength
WIDTH, HEIGHT = 120e-6, 40e-6  # [m]
DESIGN_PERIOD = DESIGN / LIGHT_SPEED  # [m / (m/s)] = [s] 1.668 fs
OWN_PERIOD = OWN / LIGHT_SPEED  # [s] 1.334 fs
DAMPING = 5e14  # [1/s]

ELEMENT = NodePath(NodeGroup.OPTICAL_ELEMENTS, 0)
FOLLOWING, WITH_OWN, PULSE = (NodePath(NodeGroup.SOURCES, index) for index in range(3))
MICRO_SIGN, GREEK_MU = "\N{MICRO SIGN}", "\N{GREEK SMALL LETTER MU}"


def project():
    """An absorbing disc, a Source that follows the Design Wavelength and two that don't."""
    scene = Scene(width=WIDTH, height=HEIGHT, cell_size=DESIGN / 20, design_wavelength=DESIGN)
    result = replace(new_project(1800), scene=scene)
    disc = BasicShape(
        pose=Pose(36e-6, 14e-6, math.pi / 6),
        geometry=Circle(radius=5e-6),
        material=AbsorbingMaterial(damping=DAMPING),
    )
    follows = Source(
        pose=Pose(5e-6, 20e-6),
        amplitude=1.0,
        shape=LineSource(length=20e-6),
        time_signal=ContinuousWave(ramp_time=6e-15),
        start_time=9e-15,
    )
    own = replace(follows, wavelength=OWN)
    pulse = replace(own, time_signal=Pulse(envelope_width=6e-15))
    for node in (disc, follows, own, pulse):
        result = add_node(result, node).project
    return replace(result, simulation=SimulationSettings(duration=8e-13, checkpoint_budget=2**31))


def open_editor(path, **preferences):
    document = Document(project())
    document.select(path)
    editor = PropertyEditor(document)
    editor.preferences = PanelPreferences(**preferences)
    document.add_listener(lambda change: editor.follow_document())
    return document, editor


def field_at(editor, path):
    return next(placed for placed in editor.fields() if placed.path == path)


def absorption_length(damping, wavelength):
    """[m], from the equation u_tt + σ u_t = c² u_xx itself: exp(i(kx − ωt)) needs
    c² k² = ω² + iσω, and the amplitude falls as exp(−x Im k)."""
    frequency = 2 * math.pi * LIGHT_SPEED / wavelength  # [rad/s] ω
    wavenumber = cmath.sqrt(frequency**2 + 1j * damping * frequency) / LIGHT_SPEED  # [rad/m]
    return 1 / wavenumber.imag


def exactly(value):
    """To 12 digits. ``approx`` alone also allows 1e-12, more than any time here [s]."""
    return pytest.approx(value, rel=1e-12, abs=0)


POSE_X, POSE_Y, ANGLE = ("pose", "x"), ("pose", "y"), ("pose", "angle")
RELATIVE = {"relative_positions": True}
FREQUENCY = {"type_frequency": True}


@pytest.mark.parametrize(
    ("node", "path", "text", "read", "expected", "preferences"),
    [
        # lengths [m]
        (SCENE_PATH, ("width",), "150", lambda n: n.width, 150e-6, {}),
        (SCENE_PATH, ("width",), "0.15 mm", lambda n: n.width, 150e-6, {}),
        (SCENE_PATH, ("height",), "35000 nm", lambda n: n.height, 35e-6, {}),
        (ELEMENT, ("geometry", "radius"), "2.5", lambda n: n.geometry.radius, 2.5e-6, {}),
        # positions [m], as a length, as a fraction and in %
        (ELEMENT, POSE_X, "45", lambda n: n.pose.x, 45e-6, {}),
        (ELEMENT, POSE_X, "25 %", lambda n: n.pose.x, 30e-6, {}),
        (ELEMENT, POSE_Y, "25 %", lambda n: n.pose.y, 10e-6, {}),
        (ELEMENT, POSE_X, "0.4", lambda n: n.pose.x, 48e-6, RELATIVE),
        (ELEMENT, POSE_Y, "0.4", lambda n: n.pose.y, 16e-6, RELATIVE),
        (ELEMENT, POSE_X, "40 %", lambda n: n.pose.x, 48e-6, RELATIVE),
        (ELEMENT, POSE_X, "45000 nm", lambda n: n.pose.x, 45e-6, RELATIVE),
        # angles [rad]
        (ELEMENT, ANGLE, "45", lambda n: n.pose.angle, math.pi / 4, {}),
        (ELEMENT, ANGLE, "0.5 rad", lambda n: n.pose.angle, 0.5, {}),
        # simulated times [s]
        (SIMULATION_PATH, ("duration",), "300", lambda n: n.duration, 300 * DESIGN_PERIOD, {}),
        (SIMULATION_PATH, ("duration",), "750 fs", lambda n: n.duration, 750e-15, {}),
        # a Source's start counts in Periods of the Design Wavelength, its signal in its own
        (WITH_OWN, ("start_time",), "10", lambda n: n.start_time, 10 * DESIGN_PERIOD, {}),
        (
            FOLLOWING,
            ("time_signal", "ramp_time"),
            "4",
            lambda n: n.time_signal.ramp_time,
            4 * DESIGN_PERIOD,
            {},
        ),
        (
            WITH_OWN,
            ("time_signal", "ramp_time"),
            "4",
            lambda n: n.time_signal.ramp_time,
            4 * OWN_PERIOD,
            {},
        ),
        (
            PULSE,
            ("time_signal", "envelope_width"),
            "4",
            lambda n: n.time_signal.envelope_width,
            4 * OWN_PERIOD,
            {},
        ),
        # wavelengths [m], also typed as frequencies
        (SCENE_PATH, ("design_wavelength",), "0.6", lambda n: n.design_wavelength, 600e-9, {}),
        (WITH_OWN, ("wavelength",), "450 nm", lambda n: n.wavelength, 450e-9, {}),
        (
            WITH_OWN,
            ("frequency",),
            "600",
            lambda n: n.wavelength,
            LIGHT_SPEED / 600e12,
            FREQUENCY,
        ),
        # cells per wavelength, counted at the shortest one in use [m]
        (SCENE_PATH, ("cells_per_wavelength",), "10", lambda n: n.cell_size, OWN / 10, {}),
        # memory [byte]
        (
            SIMULATION_PATH,
            ("checkpoint_budget",),
            "1.5",
            lambda n: n.checkpoint_budget,
            1_610_612_736,
            {},
        ),
    ],
)
def test_what_is_typed_arrives_in_si_units(node, path, text, read, expected, preferences):
    document, editor = open_editor(node, **preferences)
    before = read(node_at(document.project, node))
    editor.enter_text(field_at(editor, path), text)
    assert not editor.has_draft, editor.message
    value = read(node_at(document.project, node))
    assert abs(before / expected - 1) > 1e-3  # it was another one
    assert value == exactly(expected)


@pytest.mark.parametrize(
    "text", ["0.25", "250 nm", "0.25 um", f"0.25 {MICRO_SIGN}m", f"0.25 {GREEK_MU}m", "0.00025 mm"]
)
def test_a_typed_absorption_length_gives_the_damping_that_has_it(text):
    document, editor = open_editor(ELEMENT)
    editor.enter_text(field_at(editor, ("material", "damping")), text)
    damping = node_at(document.project, ELEMENT).material.damping  # [1/s]
    assert absorption_length(damping, DESIGN) == exactly(0.25e-6)


@pytest.mark.parametrize(
    ("node", "path", "expected", "unit", "preferences"),
    [
        (SCENE_PATH, ("width",), 120, "µm", {}),
        (SCENE_PATH, ("design_frequency",), LIGHT_SPEED / DESIGN / 1e12, "THz", {}),
        (SCENE_PATH, ("cells_per_wavelength",), 20, "", {}),  # 400 nm / 20 nm
        (SIMULATION_PATH, ("duration",), 8e-13 / DESIGN_PERIOD, "Periods (800 fs)", {}),
        (SIMULATION_PATH, ("checkpoint_budget",), 2, "GiB", {}),
        (ELEMENT, POSE_X, 36, "µm", {}),
        (ELEMENT, POSE_X, 0.3, "× width (36 µm)", RELATIVE),
        (ELEMENT, POSE_Y, 0.35, "× height (14 µm)", RELATIVE),
        (ELEMENT, ANGLE, 30, "°", {}),
        (ELEMENT, ("material", "damping"), absorption_length(DAMPING, DESIGN) / 1e-6, "µm", {}),
        (FOLLOWING, ("time_signal", "ramp_time"), 6e-15 / DESIGN_PERIOD, "Periods (6 fs)", {}),
        (WITH_OWN, ("time_signal", "ramp_time"), 6e-15 / OWN_PERIOD, "Periods (6 fs)", {}),
        (PULSE, ("time_signal", "envelope_width"), 6e-15 / OWN_PERIOD, "Periods (6 fs)", {}),
        (WITH_OWN, ("start_time",), 9e-15 / DESIGN_PERIOD, "Periods (9 fs)", {}),
        (WITH_OWN, ("frequency",), LIGHT_SPEED / OWN / 1e12, "THz", {}),
    ],
)
def test_what_is_stored_is_shown_in_its_unit(node, path, expected, unit, preferences):
    _, editor = open_editor(node, **preferences)
    placed = field_at(editor, path)
    assert float(editor.text(placed)) == pytest.approx(expected, rel=1e-9)
    assert editor.unit_text(placed) == unit
