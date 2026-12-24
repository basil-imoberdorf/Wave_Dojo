"""The Gain, scale mode and link of the two views, and the value range they give (SPEC §6, WP2.3).

Pure Python, except for the plane wave at the end, which runs a small Precompute on the GPU.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wave_dojo.app import (
    FrameRequest,
    Simulation,
    ViewRequest,
    colormap_of,
    colormap_table,
    fixed_value_range,
    gain_of,
    held_range,
    render_frame,
    scale_mode_of,
    scale_unit,
    steps_per_period,
    value_range_of,
    views_are_linked,
    with_colormap,
    with_gain,
    with_linked_views,
    with_scale_mode,
)
from wave_dojo.model import (
    ContinuousWave,
    DisplaySettings,
    EdgeKind,
    Edges,
    FieldColormap,
    IntensityColormap,
    LineSource,
    Pose,
    Project,
    ScaleMode,
    Scene,
    SimulationSettings,
    Source,
    period,
)
from wave_dojo.model.project_json import load_project, save_project
from wave_dojo.solver import Quantity
from wave_dojo.solver.rendering import AutomaticRange

FIELD, INTENSITY = Quantity.FIELD, Quantity.INTENSITY
FIXED, AUTO = ScaleMode.FIXED, ScaleMode.AUTO
EXAMPLES = Path(__file__).parents[1] / "examples"


def project_with(display: DisplaySettings, amplitude: float = 1.0) -> Project:
    """The double slit with this Source amplitude [u] and these Display settings."""
    project = load_project(EXAMPLES / "double_slit.json")
    (source,) = project.scene.sources
    scene = replace(project.scene, sources=(replace(source, amplitude=amplitude),))
    return replace(project, scene=scene, display=display)


# ============================================
# The value range
# ============================================


@pytest.mark.parametrize("amplitude", [1.0, -2.5])  # [u] a negative one inverts the phase
def test_the_fixed_scale_divides_the_amplitude_by_the_gain_and_squares_it_for_the_intensity(
    amplitude,
):
    project = project_with(DisplaySettings(gain=4.0), amplitude)
    largest = abs(amplitude)  # [u] A_max
    assert value_range_of(project, FIELD) == (-largest / 4, largest / 4)
    assert value_range_of(project, INTENSITY) == (0.0, largest**2 / 16)
    assert scale_unit(project, FIELD) == largest
    assert scale_unit(project, INTENSITY) == largest**2


def test_without_sources_the_scale_is_that_of_amplitude_one():
    project = project_with(DisplaySettings())
    project = replace(project, scene=replace(project.scene, sources=()))
    assert value_range_of(project, FIELD) == (-1.0, 1.0)
    assert value_range_of(project, INTENSITY) == (0.0, 1.0)


def test_an_impossible_gain_is_rejected():
    project = project_with(DisplaySettings())
    for gain in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            fixed_value_range(project, FIELD, gain)


def test_auto_scale_leaves_the_maximum_to_the_solver_and_falls_back_to_the_fixed_scale():
    project = project_with(DisplaySettings(gain=4.0, scale_mode=AUTO), amplitude=2.0)
    assert value_range_of(project, FIELD) == AutomaticRange(fallback=(-0.5, 0.5), divisor=4.0)
    assert value_range_of(project, INTENSITY) == AutomaticRange(fallback=(0.0, 0.25), divisor=16.0)


def test_a_held_range_does_not_depend_on_the_image():
    """For waves on their way (WP3.5): the auto scale takes an earlier image's largest value, here
    3 A_max or 3 A_max²."""
    project = project_with(DisplaySettings(gain=4.0, scale_mode=AUTO), amplitude=2.0)
    held = [
        held_range(value_range_of(project, quantity), scale_unit(project, quantity), 3.0)
        for quantity in (FIELD, INTENSITY)
    ]
    assert held[0] == pytest.approx((-3 * 2.0 / 4, 3 * 2.0 / 4))  # [u]
    assert held[1] == pytest.approx((0.0, 3 * 2.0**2 / 4**2))  # [u²]


@pytest.mark.parametrize("quantity", [FIELD, INTENSITY])
def test_a_held_range_without_an_earlier_image_or_with_the_fixed_scale_is_the_fixed_one(quantity):
    fixed = project_with(DisplaySettings(gain=4.0), amplitude=2.0)
    automatic = project_with(DisplaySettings(gain=4.0, scale_mode=AUTO), amplitude=2.0)
    unit = scale_unit(fixed, quantity)  # [u] or [u²]
    expected = fixed_value_range(fixed, quantity, 4.0)
    assert held_range(value_range_of(fixed, quantity), unit, 3.0) == expected
    assert held_range(value_range_of(automatic, quantity), unit, None) == expected


def test_scaling_all_amplitudes_changes_no_colour():
    """A dimensional check: u ∝ A, so the ranges go with A and A², and in their units (which the
    colour bar shows) they stay the same."""
    display = DisplaySettings(gain=3.0)
    for quantity in Quantity:
        one, seven = (project_with(display, amplitude) for amplitude in (1.0, 7.0))
        factor = 7.0 if quantity is FIELD else 49.0
        high_one, high_seven = (value_range_of(project, quantity)[1] for project in (one, seven))
        assert high_seven == pytest.approx(factor * high_one)
        assert high_seven / scale_unit(seven, quantity) == pytest.approx(
            high_one / scale_unit(one, quantity)
        )


# ============================================
# Linked and unlinked
# ============================================


def test_linked_views_share_one_gain_and_one_scale_mode():
    display = DisplaySettings(gain=2.0)
    assert views_are_linked(display)
    display = with_scale_mode(with_gain(display, INTENSITY, 5.0), INTENSITY, AUTO)
    for quantity in Quantity:
        assert (gain_of(display, quantity), scale_mode_of(display, quantity)) == (5.0, AUTO)
    display = with_scale_mode(with_gain(display, FIELD, 6.0), FIELD, FIXED)
    assert display == DisplaySettings(gain=6.0)


def test_unlinking_starts_from_the_shared_values_and_linking_takes_the_field_views():
    display = DisplaySettings(gain=2.0, scale_mode=AUTO)
    display = with_linked_views(display, False)
    assert not views_are_linked(display)
    for quantity in Quantity:
        assert (gain_of(display, quantity), scale_mode_of(display, quantity)) == (2.0, AUTO)

    display = with_scale_mode(with_gain(display, INTENSITY, 9.0), INTENSITY, FIXED)
    display = with_gain(display, FIELD, 3.0)
    assert (gain_of(display, FIELD), scale_mode_of(display, FIELD)) == (3.0, AUTO)
    assert (gain_of(display, INTENSITY), scale_mode_of(display, INTENSITY)) == (9.0, FIXED)
    assert with_linked_views(display, False) is display  # doing it again changes nothing
    assert value_range_of(project_with(display), INTENSITY) == (0.0, pytest.approx(1 / 81))

    display = with_linked_views(display, True)
    assert display == DisplaySettings(gain=3.0, scale_mode=AUTO)


def test_each_colormap_goes_to_its_own_view():
    display = with_colormap(DisplaySettings(), FieldColormap.RED_WHITE_BLUE)
    display = with_colormap(display, IntensityColormap.JET)
    assert colormap_of(display, FIELD) is FieldColormap.RED_WHITE_BLUE
    assert colormap_of(display, INTENSITY) is IntensityColormap.JET


def test_each_view_remembers_a_colormap_for_one_wavelength_and_one_for_several():
    display = DisplaySettings()
    assert colormap_of(display, FIELD) is FieldColormap.RED_BLACK_BLUE
    assert colormap_of(display, INTENSITY) is IntensityColormap.MAGMA
    assert colormap_of(display, FIELD, True) is FieldColormap.COLOURS_OF_LIGHT
    assert colormap_of(display, INTENSITY, True) is IntensityColormap.COLOURS_OF_LIGHT
    display = with_colormap(display, FieldColormap.ICEFIRE, several=True)
    display = with_colormap(display, IntensityColormap.COLOURS_OF_LIGHT)
    assert colormap_of(display, FIELD) is FieldColormap.RED_BLACK_BLUE
    assert colormap_of(display, FIELD, True) is FieldColormap.ICEFIRE
    assert colormap_of(display, INTENSITY) is IntensityColormap.COLOURS_OF_LIGHT


def test_the_range_of_coloured_light_begins_at_zero():
    fixed, auto = DisplaySettings(gain=2.0), DisplaySettings(gain=2.0, scale_mode=AUTO)
    for quantity in (FIELD, INTENSITY):
        low, high = value_range_of(project_with(fixed), quantity)
        assert value_range_of(project_with(fixed), quantity, True) == (0.0, high)
        automatic = value_range_of(project_with(auto), quantity, True)
        assert automatic.fallback == (0.0, high) and not automatic.symmetric
        assert automatic.divisor == value_range_of(project_with(auto), quantity).divisor


@pytest.mark.parametrize("linked", [True, False])
def test_display_settings_survive_saving_and_loading(tmp_path, linked):
    display = with_linked_views(DisplaySettings(gain=0.35), linked)
    display = with_gain(with_scale_mode(display, INTENSITY, AUTO), INTENSITY, 12.5)
    display = with_colormap(display, FieldColormap.RED_BLACK_BLUE)
    display = with_colormap(display, IntensityColormap.PLASMA)
    display = with_colormap(display, FieldColormap.VANIMO, several=True)
    save_project(project_with(display), tmp_path / "display.json")
    loaded = load_project(tmp_path / "display.json").display
    assert loaded == display and views_are_linked(loaded) is linked
    assert gain_of(loaded, FIELD) == (12.5 if linked else 0.35)


# ============================================
# A plane wave (acceptance)
# ============================================


@pytest.fixture(scope="module")
def plane_wave(solver_class):
    """A steady plane wave of amplitude A/10 beside a Source of amplitude A that never starts:
    (Simulation, Project)."""
    wavelength = 500e-9  # [m]
    cycle = period(wavelength)  # [s]
    width, height = 20 * wavelength, 4 * wavelength  # [m]
    duration = 40 * cycle  # [s]

    def line_source(amplitude: float, start_time: float) -> Source:
        return Source(
            pose=Pose(x=4 * wavelength, y=height / 2),
            amplitude=amplitude,
            shape=LineSource(length=height),
            time_signal=ContinuousWave.with_default_ramp(wavelength),
            start_time=start_time,
        )

    project = Project(
        scene=Scene(
            width=width,
            height=height,
            cell_size=wavelength / 10,
            design_wavelength=wavelength,
            edges=Edges(periodic_y=True, left=EdgeKind.ABSORBING, right=EdgeKind.ABSORBING),
            sources=(line_source(0.3, 0.0), line_source(3.0, 2 * duration)),
        ),
        simulation=SimulationSettings(duration=duration),
        display=DisplaySettings(gain=10.0),
    )
    simulation = Simulation(solver_factory=solver_class, memory_limit=lambda held: 10**9)
    assert simulation.precompute(project).completed
    yield simulation, project
    simulation.close()


def shown_positions(simulation, project, step_number):
    """Render both views right of the Source. Returns per view the position of each pixel's
    colour in the colormap, 0 to 1 [-], and the value range."""
    scene = project.scene
    view = (6 * scene.design_wavelength, 0.0, scene.width, scene.height)  # [m]
    requests = tuple(
        ViewRequest(
            quantity=quantity,
            view=view,
            output_size=(560, 160),
            colormap=colormap_of(project.display, quantity),
            value_range=value_range_of(project, quantity),
            scale_unit=scale_unit(project, quantity),
        )
        for quantity in Quantity
    )
    frame = render_frame(simulation, FrameRequest(step_number=step_number, views=requests))
    shown = {}
    for request, image in zip(requests, frame.images, strict=True):
        table = colormap_table(request.colormap).astype(int)
        distance = np.abs(image.pixels.reshape(-1, 1, 4).astype(int) - table[None]).sum(axis=2)
        assert distance.min(axis=1).max() == 0  # every pixel has a colour of the table
        shown[request.quantity] = (distance.argmin(axis=1) / (len(table) - 1), image.value_range)
    return shown


def test_a_plane_wave_of_a_tenth_at_gain_ten_fills_the_field_and_half_of_the_intensity(plane_wave):
    simulation, project = plane_wave
    last_period = steps_per_period(project)
    end = project.simulation.duration / simulation.waves.time_step
    field_ends, intensity_means = [], []
    for fraction in (0.75, 0.5, 0.25, 0.0):  # over the last Period
        shown = shown_positions(simulation, project, int(end - fraction * last_period))
        positions, value_range = shown[FIELD]
        assert value_range == pytest.approx((-0.3, 0.3))
        field_ends.append((positions.min(), positions.max()))
        positions, value_range = shown[INTENSITY]
        assert value_range == pytest.approx((0.0, 0.09))
        intensity_means.append(positions.mean())
        # not clipped: the wave itself, not only its colours, reaches the end of the range
        state = simulation.waves.solvers[0].get_state()
        assert np.abs(state.field).max() == pytest.approx(0.3, rel=0.05)
    print("Field view from", field_ends, "Intensity view mean", intensity_means)
    for low, high in field_ends:
        assert low == pytest.approx(0.0, abs=0.025) and high == pytest.approx(1.0, abs=0.025)
    assert intensity_means == pytest.approx([0.5] * 4, rel=0.05)


def test_auto_scale_spans_what_each_view_shows(plane_wave):
    simulation, project = plane_wave
    display = with_scale_mode(replace(project.display, gain=1.0), FIELD, AUTO)
    project = replace(project, display=display)
    end = int(project.simulation.duration / simulation.waves.time_step)
    shown = shown_positions(simulation, project, end)
    positions, value_range = shown[FIELD]
    assert value_range == pytest.approx((-0.3, 0.3), rel=0.05)
    assert max(positions.max(), 1.0 - positions.min()) == 1.0
    positions, value_range = shown[INTENSITY]
    assert value_range[0] == 0.0 and 0.045 * 0.95 < value_range[1] < 0.045 * 1.15
    assert positions.max() == 1.0

    shown = shown_positions(simulation, project, 0)  # u = 0 and I = 0 everywhere
    assert shown[FIELD][1] == (-3.0, 3.0) and np.all(shown[FIELD][0] == 0.5)
    assert shown[INTENSITY][1] == (0.0, 9.0) and np.all(shown[INTENSITY][0] == 0.0)
