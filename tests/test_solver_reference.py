"""Whole Scenes against the float64 reference: small ones for 500 steps (WP3.1), and an example's
complete run (WP3.6).

The other tests check one thing at a time, over a few steps or by its physics. Here everything a
Scene can hold acts at once: glass, reflective layers one cell thick, an absorbing Material, the
Sponge Layer, periodic axes, and every Source shape with every time signal, one-sided and with a
wavelength of its own too. Field and Intensity must stay within ``LARGEST_DIFFERENCE`` of the
largest value that the reference reaches.

**The grid shapes** are the ones that are hard for a solver that works in tiles. The CUDA solver
copies 64 × 96 cells into fast memory, advances them by up to 6 steps, and keeps the inner 40 × 72
(ADR 0007). A grid smaller than a tile then appears in it several times, and a grid that isn't a
multiple of the inner part ends within a tile.

**The step counts** vary from 1 to 13 between two comparisons, from even and from odd steps,
because such a solver groups its steps.

**Solvers with deliberate errors** must fail the same comparison, or it would prove nothing.

**The complete run** shows what 500 steps can't: how far float32 rounding drifts. It grows about
linearly with the steps, and no correct float32 solver avoids it (SPEC §7).
"""

import itertools
from dataclasses import dataclass, replace

import numpy as np
import pytest
from solver_checks import FastReferenceRun, ReferenceRun
from test_examples import EXAMPLES_FOLDER

from wave_dojo.app.estimates import total_steps
from wave_dojo.model import (
    AbsorbingMaterial,
    BasicShape,
    Circle,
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
    ReflectiveMaterial,
    Scene,
    Source,
    WavePacket,
    period,
)
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium, Solver, SolverState, grid_source

WAVELENGTH = 600e-9  # [m]
CELL_SIZE = WAVELENGTH / 6  # [m] the coarsest without a warning, so the Sponge Layer is thinnest
SPONGE_CELLS = 24  # [-] 4 wavelengths
PERIOD = period(WAVELENGTH)  # [s] 10.3 steps
STEP_COUNT = 500  # [-]
STEPS_BETWEEN_COMPARISONS = (1, 6, 7, 2, 12, 5, 3, 13)  # [-] over and over
LARGEST_DIFFERENCE = 5e-5  # [-] of the largest value

# After the concave mirror's complete run at 1024² visible cells, of the largest value. Measured in
# WP3.6: 1.9e-4 (Field) and 3.2e-5 (Intensity). The limits leave a margin of about 1.6
LARGEST_FIELD_DRIFT = 3e-4  # [-]
LARGEST_INTENSITY_DRIFT = 5e-5  # [-]

ABSORBING, REFLECTIVE = EdgeKind.ABSORBING, EdgeKind.REFLECTIVE


# ============================================
# THE SCENE
# ============================================


def every_source(width: float, height: float) -> list[Source]:
    """Every shape with every time signal, spread over the left 60% of a Scene of a size [m], at
    any angle. They start between two steps, one after the other."""
    shapes = (
        PointSource(),
        LineSource(length=14 * CELL_SIZE),
        LineSource(length=11 * CELL_SIZE, one_sided=True),
        GaussianBeam(waist=4 * CELL_SIZE),
        GaussianBeam(waist=5 * CELL_SIZE, focus_distance=20 * CELL_SIZE, one_sided=True),
    )
    signals = (
        ContinuousWave.with_default_ramp(WAVELENGTH),
        Pulse(envelope_width=0.7 * PERIOD),
        WavePacket(),
    )
    sources = []
    for index, (shape, signal) in enumerate(itertools.product(shapes, signals)):
        # multiples of the golden ratio and of √2 spread the positions evenly
        across, up = (index * 0.618034 + 0.31) % 1.0, (index * 0.414214 + 0.17) % 1.0  # [-]
        sources.append(
            Source(
                pose=Pose((0.05 + 0.55 * across) * width, (0.05 + 0.9 * up) * height, 0.9 * index),
                amplitude=(1.0, -0.6, 0.8, 0.5)[index % 4],
                shape=shape,
                time_signal=signal,
                start_time=1.37 * index * PERIOD,
                wavelength=1.3 * WAVELENGTH if index % 5 == 3 else None,
            )
        )
    return sources


def whole_scene(cells: tuple[int, int], edges: Edges) -> Scene:
    """Everything a Scene can hold, on a padded grid of so many cells."""
    visible_x = cells[0] - SPONGE_CELLS * (edges.left, edges.right).count(ABSORBING)  # [-]
    visible_y = cells[1] - SPONGE_CELLS * (edges.bottom, edges.top).count(ABSORBING)  # [-]
    width, height = visible_x * CELL_SIZE, visible_y * CELL_SIZE  # [m]
    plate_column, plate_row = round(0.7 * visible_x), round(0.85 * visible_y)  # [-]
    return Scene(
        width=width,
        height=height,
        cell_size=CELL_SIZE,
        design_wavelength=WAVELENGTH,
        edges=edges,
        optical_elements=[
            BasicShape(
                pose=Pose(0.35 * width, 0.55 * height),
                geometry=Circle(radius=0.25 * min(width, height)),
                material=CustomIndexMaterial(refractive_index=1.5),
            ),
            BasicShape(
                pose=Pose((plate_column + 0.5) * CELL_SIZE, 0.4 * height),  # exactly one column
                geometry=Rectangle(width=CELL_SIZE, height=0.6 * height),
                material=ReflectiveMaterial(),
            ),
            BasicShape(
                pose=Pose(0.78 * width, (plate_row + 0.5) * CELL_SIZE),  # exactly one row
                geometry=Rectangle(width=0.35 * width, height=CELL_SIZE),
                material=ReflectiveMaterial(),
            ),
            BasicShape(
                pose=Pose(0.88 * width, 0.6 * height),
                geometry=Rectangle(width=0.12 * width, height=0.4 * height),
                material=AbsorbingMaterial(damping=4e14),
            ),
        ],
        sources=every_source(width, height),
    )


CLOSED = Edges(left=ABSORBING, right=REFLECTIVE, bottom=ABSORBING, top=ABSORBING)
PERIODIC_X = Edges(periodic_x=True, bottom=ABSORBING, top=REFLECTIVE)
PERIODIC_Y = Edges(periodic_y=True, left=ABSORBING, right=ABSORBING)
TORUS = Edges(periodic_x=True, periodic_y=True)

SCENES = {
    # one cell more than 4 × 2 inner parts, with Sponge Layers that overlap in the corners
    "161 x 145, closed": whole_scene((161, 145), CLOSED),
    "161 x 145, periodic along y": whole_scene((161, 145), PERIODIC_Y),
    "63 x 170, narrower than a tile": whole_scene((63, 170), PERIODIC_X),
    "130 x 50, lower than a tile": whole_scene((130, 50), PERIODIC_Y),
    "40 x 72, one inner part": whole_scene((40, 72), TORUS),
    "23 x 31, several times in one tile": whole_scene((23, 31), TORUS),
}


def medium_of(scene: Scene) -> Medium:
    return Medium.from_rasterized(rasterize(scene), scene.design_wavelength, scene.sources)


def test_the_scenes_hold_what_they_are_meant_to():
    """A plate that covers no cell, or a Source beside the Scene, would check nothing."""
    for name, scene in SCENES.items():
        medium = medium_of(scene)
        coefficient, reflective = medium.coefficient, medium.reflective_mask
        assert f"{medium.shape[0]} x {medium.shape[1]}" == name.split(",")[0]
        assert np.any((coefficient > 0) & (coefficient < 1)), name  # glass
        assert medium.has_absorbing_material, name
        for axis in (0, 1):  # a plate that is one cell thick along each axis
            thin = reflective & (np.roll(coefficient, 1, axis) > 0)
            thin &= np.roll(coefficient, -1, axis) > 0
            assert thin.sum() >= 8, name  # [cells] with a transparent one on both sides
        damped = [profile.any() for profile in medium.sponge_damping]
        absorbing = [scene.edges.left is ABSORBING, scene.edges.bottom is ABSORBING]
        assert damped == absorbing, name
        for source in scene.sources:
            assert grid_source(source, medium, WAVELENGTH).cell_count > 0, name
            first, last = grid_source(source, medium, WAVELENGTH).active_steps()
            assert first < STEP_COUNT / 2 and (last is None or last < STEP_COUNT), name


# ============================================
# THE COMPARISON
# ============================================


@dataclass(frozen=True)
class Differences:
    """The largest differences from the reference over a run, as fractions of the largest value
    that the reference reaches."""

    field: float  # [-] of u^n and u^(n−1)
    intensity: float  # [-]


def differences_from_the_reference(solver_class: type[Solver], scene: Scene) -> Differences:
    """Run a Scene from rest on a solver and in float64, and compare the states on the way."""
    medium = medium_of(scene)
    reference = ReferenceRun(
        medium, [grid_source(source, medium, scene.design_wavelength) for source in scene.sources]
    )
    field_difference = field_scale = 0.0  # [u]
    intensity_difference = intensity_scale = 0.0  # [u²]
    counts = itertools.cycle(STEPS_BETWEEN_COMPARISONS)
    with solver_class(medium) as solver:
        solver.load_sources(scene.sources, scene.design_wavelength)
        while reference.step_number < STEP_COUNT:
            count = min(next(counts), STEP_COUNT - reference.step_number)
            solver.step(count)
            reference.step(count)
            state = solver.get_state()
            field_difference = max(
                field_difference,
                np.abs(state.field - reference.field).max(),
                np.abs(state.previous_field - reference.previous_field).max(),
            )
            intensity_difference = max(
                intensity_difference, np.abs(state.intensity - reference.intensity).max()
            )
            field_scale = max(field_scale, np.abs(reference.field).max())
            intensity_scale = max(intensity_scale, reference.intensity.max())
    return Differences(
        field=float(field_difference / field_scale),
        intensity=float(intensity_difference / intensity_scale),
    )


@pytest.mark.parametrize("name", SCENES)
def test_a_whole_scene_matches_the_reference_over_500_steps(solver_class, name):
    differences = differences_from_the_reference(solver_class, SCENES[name])
    print(f"{name}: field {differences.field:.1e}, Intensity {differences.intensity:.1e}")
    assert differences.field < LARGEST_DIFFERENCE
    assert differences.intensity < LARGEST_DIFFERENCE


@pytest.mark.parametrize("first_step", [0, 37])
@pytest.mark.parametrize(
    "name", ["161 x 145, periodic along y", "23 x 31, several times in one tile"]
)
def test_the_bits_do_not_depend_on_how_the_steps_are_grouped(solver_class, name, first_step):
    """One step per call, all in one call, and split at random (ADR 0002), from an even and an odd
    step. A solver that computes several steps at once must hide it. Most Sources start and stop
    during these steps."""
    last_step = 300  # [-]
    scene = SCENES[name]
    generator = np.random.default_rng(first_step)
    splits = [np.ones(last_step - first_step, dtype=int), [last_step - first_step]]
    for _ in range(3):
        ends = np.unique(generator.integers(first_step + 1, last_step, 60))
        splits.append(np.diff([first_step, *ends, last_step]))
    with solver_class(medium_of(scene)) as solver:
        solver.load_sources(scene.sources, scene.design_wavelength)
        solver.step(first_step)
        start = solver.get_state()
        results = []
        for counts in splits:
            solver.set_state(start)
            for count in counts:
                solver.step(int(count))
            results.append(solver.get_state())
    assert results[0].step_number == last_step and np.abs(results[0].field).max() > 0.1
    for result in results[1:]:
        assert result.is_identical_to(results[0])


# ============================================
# DELIBERATE ERRORS
# ============================================
# Each makes a solver that is wrong in one way out of a right one, by changing what goes in. So it
# works with every solver, whatever is inside.


def one_step_later(sources) -> list[Source]:
    """The same Sources, each starting one time step later."""
    time_step = medium_of(SCENES["40 x 72, one inner part"]).time_step  # [s] the same in all
    return [replace(source, start_time=source.start_time + time_step) for source in sources]


def with_late_sources(solver_class: type[Solver]) -> type[Solver]:
    """Every Source acts one step late."""

    class LateSources(solver_class):
        def load_sources(self, sources, design_wavelength):
            super().load_sources(one_step_later(sources), design_wavelength)

    return LateSources


def with_intensity_on_odd_steps(solver_class: type[Solver]) -> type[Solver]:
    """The Intensity is updated when n + 1 is odd. Such a solver counts from 1 where it should
    count from 0. Its Sources start a step later, so only the Intensity notices."""

    class IntensityOnOddSteps(solver_class):
        def load_sources(self, sources, design_wavelength):
            super().load_sources(one_step_later(sources), design_wavelength)
            self.set_state(replace(SolverState.zeros(self.shape), step_number=1))

    return IntensityOnOddSteps


def without_sponge_layer(solver_class: type[Solver]) -> type[Solver]:
    """The Sponge Layer's σ is left out."""

    class NoSpongeLayer(solver_class):
        def __init__(self, medium):
            super().__init__(replace(medium, sponge_damping=None))

    return NoSpongeLayer


def with_leaking_layers(solver_class: type[Solver]) -> type[Solver]:
    """A ±2 neighbour is read across a reflective layer one cell thick (SPEC §3.3).

    A solver leaves it out where the cell between them has 1/n² = 0. With 10⁻³⁰ instead it doesn't,
    but the wave in that cell still stays 0 for all practical purposes. The outer rows of a closed
    axis are left as they are."""

    class LeakingLayers(solver_class):
        def __init__(self, medium):
            coefficient = medium.coefficient.copy()
            inner = coefficient[1:-1, 1:-1]
            inner[inner == 0.0] = 1e-30  # [-]
            super().__init__(replace(medium, coefficient=coefficient))

    return LeakingLayers


@pytest.mark.parametrize(
    ("with_error", "in_the_field"),
    [
        (with_late_sources, True),
        (with_intensity_on_odd_steps, False),
        (without_sponge_layer, True),
        (with_leaking_layers, True),
    ],
)
def test_the_comparison_notices_a_wrong_solver(solver_class, with_error, in_the_field):
    """By far, and in the Intensity alone where the waves are right."""
    scene = SCENES["161 x 145, periodic along y"]
    differences = differences_from_the_reference(with_error(solver_class), scene)
    print(
        f"{with_error.__name__}: field {differences.field:.1e}, "
        f"Intensity {differences.intensity:.1e}"
    )
    assert differences.intensity > 10 * LARGEST_DIFFERENCE
    if in_the_field:
        assert differences.field > 10 * LARGEST_DIFFERENCE
    else:
        assert differences.field < LARGEST_DIFFERENCE


# ============================================
# A COMPLETE RUN
# ============================================


@pytest.mark.parametrize("name", SCENES)
def test_the_fast_reference_is_the_reference(name):
    scene = SCENES[name]
    medium = medium_of(scene)
    sources = [grid_source(source, medium, scene.design_wavelength) for source in scene.sources]
    reference, fast = ReferenceRun(medium, sources), FastReferenceRun(medium, sources)
    for run in (reference, fast):
        run.step(201)
    for quantity in ("field", "previous_field", "intensity"):
        expected = getattr(reference, quantity)
        largest = np.abs(expected).max()  # [u] or [u²]
        assert largest > 0
        np.testing.assert_allclose(getattr(fast, quantity), expected, rtol=0, atol=1e-12 * largest)


def with_a_slightly_wrong_wave_speed(solver_class: type[Solver]) -> type[Solver]:
    """1/n² is too small by 2·10⁻⁶ in every cell, about 30 float32 roundings."""

    class SlowWaves(solver_class):
        def __init__(self, medium):
            super().__init__(replace(medium, coefficient=medium.coefficient * (1.0 - 2e-6)))

    return SlowWaves


def test_a_complete_run_drifts_from_the_reference_only_by_rounding(solver_class):
    """The concave mirror, from start to end: of the examples at 1024², the one in which two
    float32 solvers differed most (WP3.6). A solver with a slightly wrong wave speed must fail."""
    project = load_project(EXAMPLES_FOLDER / "concave_mirror.json")
    scene = project.scene
    medium = medium_of(scene)
    step_count = total_steps(project.simulation.duration, medium.time_step)  # [-]
    sources = [grid_source(source, medium, scene.design_wavelength) for source in scene.sources]
    reference = FastReferenceRun(medium, sources)
    reference.step(step_count)

    drifts = []  # [-] of the Field and the Intensity
    for tested_class in (solver_class, with_a_slightly_wrong_wave_speed(solver_class)):
        with tested_class(medium) as solver:
            solver.load_sources(scene.sources, scene.design_wavelength)
            solver.step(step_count)
            state = solver.get_state()
        field = np.abs(state.field - reference.field).max() / np.abs(reference.field).max()
        intensity = np.abs(state.intensity - reference.intensity).max() / reference.intensity.max()
        print(f"{tested_class.__name__}: Field {field:.2e}, Intensity {intensity:.2e}")
        drifts.append((field, intensity))
    (field, intensity), (wrong_field, wrong_intensity) = drifts
    assert field < LARGEST_FIELD_DRIFT
    assert intensity < LARGEST_INTENSITY_DRIFT
    assert wrong_field > LARGEST_FIELD_DRIFT
    assert wrong_intensity > LARGEST_INTENSITY_DRIFT
