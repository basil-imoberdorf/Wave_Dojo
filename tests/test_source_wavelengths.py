"""Sources with a wavelength of their own (WP2.5b): the emitted waves, the Intensity average and
the Sponge Layer, where wavelengths differ.

The waves are plane ones in a strip that is periodic along y, a few cells high, so that the float64
reference (``scheme.reference_step``) runs in about a second. One test then checks the GPU kernel
against that reference, with both wavelengths at once.
"""

import dataclasses
import math
from dataclasses import replace

import numpy as np
import pytest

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
from wave_dojo.solver import Medium, SolverState, reference_step
from wave_dojo.solver.scheme import intensity_time_constant
from wave_dojo.solver.sources import grid_source, grid_wavenumber, source_increment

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
    return Medium.from_rasterized(rasterize(scene), scene.design_wavelength, scene.sources)


class ReferenceRun:
    """The float64 reference of a strip: u and I in one row of cells, at every step."""

    def __init__(self, scene: Scene, periods: float) -> None:
        self.medium = medium_of(scene)
        self.sources = [
            grid_source(source, self.medium, scene.design_wavelength) for source in scene.sources
        ]
        shape = self.medium.shape
        coefficient, damping = self.medium.step_coefficient(), self.medium.half_damping()
        rate = self.medium.intensity_rate()  # [-]
        field, previous, intensity = (np.zeros(shape) for _ in range(3))
        self.step_count = round(periods * PERIOD / self.medium.time_step)
        self.field = np.empty((self.step_count, shape[0]))  # [u] u^n for n = 1 …
        self.intensity = np.empty((self.step_count, shape[0]))  # [u²]
        for step in range(self.step_count):
            increment = source_increment(self.sources, step, shape)
            field, previous, intensity = reference_step(
                field, previous, intensity, coefficient, damping, rate, increment, step_number=step
            )
            self.field[step], self.intensity[step] = field[:, 4], intensity[:, 4]
        self.state = (field, previous, intensity)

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
    together = ReferenceRun(scene, periods)
    alone = [ReferenceRun(replace(scene, sources=(source,)), periods) for source in sources]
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


def test_the_kernel_agrees_with_the_reference_for_two_wavelengths(taichi_gpu):
    from wave_dojo.solver.taichi_solver import TaichiSolver

    sources = (
        BLUE_SOURCE,
        RED_SOURCE,
        strip_source(800e-9, 4e-6, 0.5, Pulse),
        strip_source(None, 6.03e-6, 0.3, WavePacket),  # in the same cells as the first
    )
    scene = strip_scene(*sources, refractive_index=1.3, width=9e-6)
    reference = ReferenceRun(scene, 40)
    with TaichiSolver(medium_of(scene)) as solver:
        solver.load_sources(scene.sources, scene.design_wavelength)
        solver.step(reference.step_count)
        state = solver.get_state()
        solver.set_state(SolverState.zeros(solver.shape))
        solver.step(reference.step_count)
        assert solver.get_state().is_identical_to(state)  # deterministic
    field, previous, intensity = reference.state
    np.testing.assert_allclose(state.field, field, atol=3e-5)
    np.testing.assert_allclose(state.previous_field, previous, atol=3e-5)
    np.testing.assert_allclose(state.intensity, intensity, atol=3e-5)


# ============================================
# THE INTENSITY AVERAGE
# ============================================


def continuous(*wavelengths) -> list[Source]:
    return [strip_source(wavelength, 6e-6, 1.0) for wavelength in wavelengths]


def average_in_periods(sources) -> float:
    """τ_I [Periods of the Design Wavelength]."""
    return intensity_time_constant(DESIGN_WAVELENGTH, sources) / PERIOD


def test_the_average_is_two_periods_unless_continuous_waves_beat():
    usual = intensity_time_constant(DESIGN_WAVELENGTH)
    for sources in (
        [],
        continuous(None, None),
        continuous(RED),
        continuous(RED, RED),
        continuous(None, DESIGN_WAVELENGTH),
        [*continuous(None), strip_source(RED, 6e-6, 1.0, Pulse)],  # they meet only for a moment
        [strip_source(BLUE, 6e-6, 1.0, Pulse), strip_source(RED, 6e-6, 1.0, WavePacket)],
    ):
        assert intensity_time_constant(DESIGN_WAVELENGTH, sources) == usual  # every bit


def test_the_average_follows_the_beat_within_its_limits():
    # 400 + 800 nm: T_b = 1/(550/400 − 550/800) = 1.4545 Periods
    assert average_in_periods(continuous(400e-9, 800e-9)) == pytest.approx(4 / 0.6875)
    assert average_in_periods(continuous(BLUE, RED)) == pytest.approx(10)  # 4 T_b = 10.6
    assert average_in_periods(continuous(None, 551e-9)) == pytest.approx(10)
    assert average_in_periods(continuous(100e-9, 550e-9)) == pytest.approx(2)  # 4 T_b = 0.9
    # the slowest of three beats counts
    between = 550 / 300 - 550 / 400  # [1/Periods]
    assert average_in_periods(continuous(300e-9, 800e-9, 400e-9)) == pytest.approx(4 / between)


def test_the_medium_of_a_scene_averages_accordingly():
    assert medium_of(strip_scene(BLUE_SOURCE, RED_SOURCE)).intensity_time_constant == (
        intensity_time_constant(DESIGN_WAVELENGTH, (BLUE_SOURCE, RED_SOURCE))
    )


@pytest.mark.parametrize(
    ("wavelengths", "largest"),
    [((BLUE, RED), 0.06), ((400e-9, 800e-9), 0.07), ((540e-9, 560e-9), 0.42)],
    ids=["450+650", "400+800", "540+560"],
)
def test_the_ripple_that_is_left(wavelengths, largest):
    """Of the Intensity of two equal Continuous Waves in one place, updated as the solver does."""
    frequencies = [SPEED_OF_LIGHT / wavelength for wavelength in wavelengths]  # [Hz]
    time_step = 0.5818 * min(*wavelengths, DESIGN_WAVELENGTH) / 10 / SPEED_OF_LIGHT  # [s]
    time = np.arange(0, 400 * PERIOD, 2 * time_step)  # [s] every second step
    values = sum(np.sin(2 * math.pi * frequency * time) for frequency in frequencies) ** 2  # [u²]

    def ripple(time_constant: float) -> float:
        rate = 2 * time_step / time_constant  # [-]
        average, history = 0.0, np.empty(time.size)
        for index, value in enumerate(values):
            average += rate * (value - average)
            history[index] = average
        steady = history[time > 200 * PERIOD]
        return (steady.max() - steady.min()) / 2 / steady.mean()  # [-] ±

    before = ripple(intensity_time_constant(DESIGN_WAVELENGTH))
    chosen = intensity_time_constant(DESIGN_WAVELENGTH, continuous(*wavelengths))  # [s]
    now = ripple(chosen)
    print(
        f"{wavelengths[0] * 1e9:.0f} + {wavelengths[1] * 1e9:.0f} nm: beat "
        f"{1 / abs(frequencies[0] - frequencies[1]) / PERIOD:.2f} Periods, average over "
        f"{chosen / PERIOD:.2f} Periods, ripple +-{now:.1%} (over 2: +-{before:.1%})"
    )
    assert now < largest and now < before / 2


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
