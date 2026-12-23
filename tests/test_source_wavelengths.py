"""Sources with a wavelength of their own (WP2.5b): the emitted waves, the Intensity average and
the Sponge Layer, where wavelengths differ.

The waves are plane ones in a strip that is periodic along y, a few cells high, so that the float64
reference (``solver_checks.ReferenceRun``) runs in about a second. One test then checks the solver
against that reference, with both wavelengths at once.
"""

import dataclasses
import math
from dataclasses import replace

import numpy as np
import pytest
from solver_checks import ReferenceRun

from wave_dojo.model import (
    SPEED_OF_LIGHT,
    BasicShape,
    ContinuousWave,
    CustomIndexMaterial,
    EdgeKind,
    Edges,
    GaussianBeam,
    LineSource,
    PointSource,
    Pose,
    Pulse,
    Rectangle,
    Scene,
    Source,
    WavePacket,
    period,
)
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium, SolverState
from wave_dojo.solver.scheme import intensity_time_constant
from wave_dojo.solver.sources import grid_source, grid_wavenumber

DESIGN_WAVELENGTH = 550e-9  # [m]
BLUE, RED = 450e-9, 650e-9  # [m]
CELL_SIZE = BLUE / 10  # [m] the shortest wavelength sets it
PERIOD = period(DESIGN_WAVELENGTH)  # [s]


def strip_source(wavelength, x, amplitude, signal_class=ContinuousWave, **shape) -> Source:
    """A line across the whole strip, which emits a plane wave along x."""
    emitted = wavelength or DESIGN_WAVELENGTH  # [m]
    make = {
        ContinuousWave: ContinuousWave.with_default_ramp,
        Pulse: Pulse.with_default_width,
        WavePacket: lambda _: WavePacket(),
    }[signal_class]
    return Source(
        pose=Pose(x, 4 * CELL_SIZE),
        amplitude=amplitude,
        shape=LineSource(length=8 * CELL_SIZE, **shape),
        time_signal=make(emitted),
        wavelength=wavelength,
    )


BLUE_SOURCE = strip_source(BLUE, 6.03e-6, 1.0, one_sided=True)
RED_SOURCE = strip_source(RED, 6.51e-6, 0.7, one_sided=True)


def strip_scene(*sources, refractive_index=1.0, width=16e-6) -> Scene:
    glass = BasicShape(
        pose=Pose(width / 2, 0.0),
        geometry=Rectangle(width=2 * width, height=2 * width),
        material=CustomIndexMaterial(refractive_index=refractive_index),
    )
    return Scene(
        width=width,
        height=8 * CELL_SIZE,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        edges=Edges(periodic_y=True, left=EdgeKind.ABSORBING, right=EdgeKind.ABSORBING),
        optical_elements=() if refractive_index == 1.0 else (glass,),
        sources=sources,
    )


def medium_of(scene: Scene) -> Medium:
    return Medium.from_rasterized(rasterize(scene), scene.design_wavelength)


class StripRun:
    """The float64 reference of a strip: u and I in one row of cells, at every step, and its
    state at the end."""

    def __init__(self, scene: Scene, periods: float) -> None:
        self.medium = medium_of(scene)
        self.sources = [
            grid_source(source, self.medium, scene.design_wavelength) for source in scene.sources
        ]
        self.end = ReferenceRun(self.medium, self.sources)
        self.step_count = round(periods * PERIOD / self.medium.time_step)
        self.field = np.empty((self.step_count, self.medium.shape[0]))  # [u] u^n for n = 1 …
        self.intensity = np.empty((self.step_count, self.medium.shape[0]))  # [u²]
        for step in range(self.step_count):
            self.end.step()
            self.field[step] = self.end.field[:, 4]
            self.intensity[step] = self.end.intensity[:, 4]

    def cell(self, x: float) -> int:
        """The column of cells at a position [m] in the Scene."""
        return math.floor((x - self.medium.origin[0]) / self.medium.cell_size)

    def phasors(self, first_x: float, last_x: float) -> np.ndarray:
        """The complex amplitude [u] of every Source's wave in the cells between two positions [m],
        from a fit over the last 12 Periods: (Source, cell)."""
        count = round(12 * PERIOD / self.medium.time_step)
        steps = np.arange(self.step_count - count, self.step_count) + 1
        columns = [np.ones(count)]
        for source in self.sources:
            columns += [
                np.cos(source.phase_per_step * steps),
                np.sin(source.phase_per_step * steps),
            ]
        samples = self.field[-count:, self.cell(first_x) : self.cell(last_x)]
        fit, *_ = np.linalg.lstsq(np.stack(columns, axis=1), samples, rcond=None)
        return np.stack([fit[1 + 2 * i] + 1j * fit[2 + 2 * i] for i in range(len(self.sources))])


# ============================================
# THE EMITTED WAVES
# ============================================


@pytest.mark.parametrize("refractive_index", [1.0, 1.5])
def test_two_sources_each_give_the_wave_they_give_alone(refractive_index):
    """With the right wavelength and amplitude, and nothing backwards."""
    sources = (BLUE_SOURCE, RED_SOURCE)
    periods = 60 * refractive_index
    scene = strip_scene(*sources, refractive_index=refractive_index)
    together = StripRun(scene, periods)
    alone = [StripRun(replace(scene, sources=(source,)), periods) for source in sources]
    difference = together.field - alone[0].field - alone[1].field  # [u]
    assert np.abs(difference).max() < 1e-12

    ahead = together.phasors(8e-6, 14e-6)
    behind = together.phasors(1e-6, 5e-6)
    for index, source in enumerate(sources):
        amplitude = np.abs(ahead[index])
        backwards = np.abs(behind[index]).max() / source.amplitude
        phase = np.unwrap(np.angle(ahead[index]))  # [rad]
        wavenumber = np.polyfit(np.arange(phase.size), phase, 1)[0] / CELL_SIZE  # [rad/m]
        wavelength = 2 * math.pi * refractive_index / wavenumber  # [m] in vacuum
        print(
            f"{source.wavelength * 1e9:.0f} nm, n = {refractive_index}: amplitude "
            f"{amplitude.min():.5f} to {amplitude.max():.5f} (set {source.amplitude}), "
            f"backwards {backwards:.1e}, wavelength {wavelength * 1e9:.3f} nm"
        )
        np.testing.assert_allclose(amplitude, source.amplitude, rtol=3e-3)
        on_the_grid = grid_wavenumber(
            2 * math.pi * SPEED_OF_LIGHT / source.wavelength, 0.0, CELL_SIZE, refractive_index
        )  # [rad/m]
        assert wavenumber == pytest.approx(on_the_grid, rel=1e-4)
        assert wavelength == pytest.approx(source.wavelength, rel=0.01)
        assert backwards < 3e-3


@pytest.mark.parametrize("signal", [ContinuousWave, Pulse, WavePacket])
@pytest.mark.parametrize(
    "shape",
    [
        PointSource(),
        LineSource(length=2e-6, one_sided=True),
        GaussianBeam(waist=6e-7, focus_distance=3e-6, one_sided=True),
        GaussianBeam(waist=6e-7),
    ],
    ids=["point", "line", "focused", "two-sided"],
)
def test_an_own_wavelength_is_injected_as_if_it_were_the_design_wavelength(shape, signal):
    """Every cell, strength, delay and phase, bit for bit: so the normalization, the focus and the
    dipole all use the Source's own wavelength."""
    medium = medium_of(strip_scene(refractive_index=1.5))
    source = replace(strip_source(RED, 6e-6, 1.3, signal), shape=shape)
    own = grid_source(source, medium, DESIGN_WAVELENGTH)
    design = grid_source(replace(source, wavelength=None), medium, RED)
    for field in dataclasses.fields(own):
        first, second = getattr(own, field.name), getattr(design, field.name)
        assert np.array_equal(first, second), field.name
    other = grid_source(replace(source, wavelength=None), medium, DESIGN_WAVELENGTH)
    assert other.phase_per_step != own.phase_per_step


def test_the_kernel_agrees_with_the_reference_for_two_wavelengths(solver_class):
    sources = (
        BLUE_SOURCE,
        RED_SOURCE,
        strip_source(800e-9, 4e-6, 0.5, Pulse),
        strip_source(None, 6.03e-6, 0.3, WavePacket),  # in the same cells as the first
    )
    scene = strip_scene(*sources, refractive_index=1.3, width=9e-6)
    reference = StripRun(scene, 40)
    with solver_class(medium_of(scene)) as solver:
        solver.load_sources(scene.sources, scene.design_wavelength)
        solver.step(reference.step_count)
        state = solver.get_state()
        solver.set_state(SolverState.zeros(solver.shape))
        solver.step(reference.step_count)
        assert solver.get_state().is_identical_to(state)  # deterministic
    end = reference.end
    np.testing.assert_allclose(state.field, end.field, atol=3e-5)
    np.testing.assert_allclose(state.previous_field, end.previous_field, atol=3e-5)
    np.testing.assert_allclose(state.intensity, end.intensity, atol=3e-5)


# ============================================
# THE INTENSITY AVERAGE
# ============================================


def averaged(wavelength: float, envelope_width: float = math.inf) -> np.ndarray:
    """The Intensity [u²] at one place, updated as a run does it, while light of a vacuum wavelength
    [m] passes with an amplitude of 1: 40 Periods of the Design Wavelength, with the middle of its
    envelope [Periods] after 15."""
    time_step = 0.5818 * BLUE / 10 / SPEED_OF_LIGHT  # [s]
    time = np.arange(0.0, 40 * PERIOD, 2 * time_step) - 15 * PERIOD  # [s] every second step
    envelope = np.exp(-((time / (envelope_width * PERIOD)) ** 2) / 2)  # [-]
    values = (envelope * np.sin(2 * math.pi * SPEED_OF_LIGHT / wavelength * time)) ** 2  # [u²]
    rate = 2 * time_step / intensity_time_constant(DESIGN_WAVELENGTH)  # [-]
    average, history = 0.0, np.empty(time.size)
    for index, value in enumerate(values):
        average += rate * (value - average)
        history[index] = average
    return history


def test_every_run_averages_over_two_periods_of_the_design_wavelength():
    """Whatever wavelength it has."""
    assert intensity_time_constant(DESIGN_WAVELENGTH) == pytest.approx(2 * PERIOD, rel=1e-15)
    for sources in ((), (BLUE_SOURCE,), (BLUE_SOURCE, RED_SOURCE)):
        medium = medium_of(strip_scene(*sources))
        assert medium.intensity_time_constant == intensity_time_constant(DESIGN_WAVELENGTH)


def test_a_white_pulse_stays_white_in_the_intensity():
    """Its colours rise and fade together. If each were averaged over 2 oscillations of its own, the
    peaks would differ by 6%, and the tail would have three times as much red as blue (WP4.4b)."""
    red, green, blue = (averaged(wavelength, 2.0) for wavelength in (630e-9, 532e-9, 467e-9))
    tail = 100  # [-] updates before the end
    for colour in (red, blue):
        assert colour.max() == pytest.approx(green.max(), rel=0.015)
        assert colour[-tail] == pytest.approx(green[-tail], rel=0.01)


def test_the_ripple_of_every_colour_stays_small():
    """The mean of sin² is 1/2, and the average lets about ±4% of its swing through at the Design
    Wavelength, a little more of red light and a little less of blue."""
    ripples = []  # [-]
    for wavelength in (630e-9, 550e-9, 467e-9):
        steady = averaged(wavelength)[-100:]  # [u²] the last 9 Periods
        ripples.append((steady.max() - steady.min()) / 2 / steady.mean())  # [-] ±
        print(f"{wavelength * 1e9:.0f} nm: +-{ripples[-1]:.1%}")
        assert steady.mean() == pytest.approx(0.5, rel=0.01)
    assert 0.03 < ripples[2] < ripples[1] < ripples[0] < 0.052


# ============================================
# THE SPONGE LAYER
# ============================================


@pytest.mark.parametrize(
    ("design", "wavelength"),
    [(550e-9, 450e-9), (550e-9, 650e-9), (550e-9, 800e-9), (400e-9, 800e-9), (800e-9, 400e-9)],
)
def test_the_sponge_layer_keeps_v4s_limits_for_other_wavelengths(design, wavelength):
    """SPEC §7 V4 (2% at 0°, 5% at 45°) with the layer made for the Design Wavelength, from the
    exact discrete reflection coefficient."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "studies"))
    from sponge_layer_reflection import reflection_magnitude

    shortest = min(design, wavelength)  # [m]
    for angle, limit in ((0, 0.02), (45, 0.05)):
        reflected = reflection_magnitude(
            angle, 1.0, cells_per_wavelength=10 * design / shortest,
            frequency_ratio=design / wavelength,
        )  # fmt: skip
        assert reflected < limit / 4
