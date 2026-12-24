"""Several solvers that act as one, and the sum of their waves (WP4.4a, ADR 0008).

The Scene is small, with every kind of Material, a glass whose n depends on the wavelength, and
Sources of three wavelengths. How a sum is drawn is compared with the NumPy reference in
``test_solver_rendering.py``, and what happens to the GPU's memory in ``test_solver_cuda.py``.
"""

import math
import statistics
import time
from dataclasses import replace

import numpy as np
import pytest
from test_examples import EXAMPLES_FOLDER

from wave_dojo.app import (
    FrameRequest,
    ViewRequest,
    colormap_table,
    colours_of_waves,
    indices_on_grid,
    probe_lines,
)
from wave_dojo.app.playback import draw_frame
from wave_dojo.app.wavelength_runs import load_runs, rasterize_runs
from wave_dojo.model import (
    SPECTRUM,
    AbsorbingMaterial,
    BasicShape,
    Circle,
    ContinuousWave,
    CustomIndexMaterial,
    FieldColormap,
    GaussianBeam,
    IntensityColormap,
    LineSource,
    PointSource,
    Pose,
    Probe,
    Pulse,
    Rectangle,
    ReflectiveMaterial,
    Scene,
    Source,
    period,
)
from wave_dojo.model.project_json import load_project
from wave_dojo.raster import grid_layout, rasterize
from wave_dojo.solver import Medium, Quantity, SolverGroup, SolverState
from wave_dojo.solver.rendering import AutomaticRange, LightColours

DESIGN_WAVELENGTH = 550e-9  # [m]
RED, GREEN, BLUE = 630e-9, 532e-9, 467e-9  # [m]
CELL_SIZE = BLUE / 12  # [m]
WIDTH, HEIGHT = 8e-6, 6e-6  # [m]
STEPS = 700  # [-] light crosses the Scene in 350
FRAME_TIME = 1 / 60  # [s]


def source(x, y, shape, wavelength, signal=None, amplitude=1.0) -> Source:
    return Source(
        pose=Pose(x, y),
        amplitude=amplitude,
        shape=shape,
        time_signal=signal or ContinuousWave.with_default_ramp(DESIGN_WAVELENGTH),
        wavelength=wavelength,
    )


RED_SOURCES = (
    source(1e-6, 3e-6, GaussianBeam(waist=1e-6, focus_distance=4e-6, one_sided=True), RED),
    source(5e-6, 1e-6, PointSource(), RED, amplitude=0.4),
)
GREEN_SOURCE = source(1.2e-6, 3e-6, LineSource(length=3e-6), GREEN, amplitude=0.7)
BLUE_SOURCE = source(
    1e-6, 3.3e-6, GaussianBeam(waist=8e-7), BLUE, Pulse.with_default_width(DESIGN_WAVELENGTH)
)
ALL_SOURCES = (GREEN_SOURCE, *RED_SOURCES, BLUE_SOURCE)


def scene_of(*sources: Source, glass: bool = True) -> Scene:
    """A disc of glass with strong dispersion, a mirror and an absorber."""
    disc = BasicShape(
        pose=Pose(4e-6, 3.2e-6),
        geometry=Circle(radius=1.1e-6),
        material=CustomIndexMaterial(refractive_index=1.7, abbe_number=10.0),
    )
    others = tuple(
        BasicShape(
            pose=Pose(x, y, angle), geometry=Rectangle(width=4e-7, height=2e-6), material=material
        )
        for x, y, angle, material in (
            (6.5e-6, 4e-6, 0.4, ReflectiveMaterial()),
            (6.5e-6, 1.5e-6, -0.2, AbsorbingMaterial(damping=1e15)),
        )
    )
    return Scene(
        width=WIDTH,
        height=HEIGHT,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        optical_elements=(disc, *others) if glass else others,
        sources=sources,
    )


def load(group: SolverGroup, scene: Scene) -> SolverGroup:
    """Load the runs of a Scene, as a Precompute does."""
    load_runs(group, scene, rasterize_runs(scene))
    return group


def solver_alone(solver_class, scene: Scene, wavelength: float | None = None):
    """One solver for the whole Scene, with every n at one wavelength [m], default the Design
    Wavelength: what the program did before there were several runs."""
    rasterized = rasterize(scene, refractive_indices=indices_on_grid(scene, wavelength))
    medium = Medium.from_rasterized(rasterized, scene.design_wavelength)
    solver = solver_class(medium)
    solver.load_sources(scene.enabled_sources, scene.design_wavelength)
    return solver


@pytest.fixture
def three_waves(solver_class):
    """The group of the whole Scene after ``STEPS`` steps."""
    with load(SolverGroup(solver_class), scene_of(*ALL_SOURCES)) as group:
        group.step(STEPS)
        yield group


LINE = ((0.3e-6, 0.5e-6), (7.7e-6, 5.2e-6), 301)  # [m], [m], [-]
WHOLE_SCENE = (0.0, 0.0, WIDTH, HEIGHT)  # [m]
IMAGE_SIZE = (173, 131)  # [px]
FALLBACK = {Quantity.FIELD: (-1.0, 1.0), Quantity.INTENSITY: (0.0, 1.0)}  # [u] and [u²]
COLORMAP = colormap_table(IntensityColormap.MAGMA)


def everything_read(waves) -> list[np.ndarray]:
    """Lines and images of both quantities, with every way to draw them."""
    arrays = []
    for quantity in Quantity:
        arrays.append(waves.sample_line(*LINE, quantity))
        fixed = FALLBACK[quantity]
        for value_range in (fixed, AutomaticRange(fallback=fixed, divisor=1.7)):
            for interpolated in (True, False):
                image = waves.render(
                    WHOLE_SCENE, IMAGE_SIZE, quantity, COLORMAP, value_range, interpolated
                )
                arrays += [image.pixels, np.array(image.value_range)]
    return arrays


def assert_same_bits(first: list[np.ndarray], second: list[np.ndarray]) -> None:
    assert len(first) == len(second)
    for one, other in zip(first, second, strict=True):
        assert one.dtype == other.dtype and one.tobytes() == other.tobytes()


# ============================================
# THE WAVES
# ============================================


def test_with_one_wavelength_a_group_has_the_bits_of_a_solver(solver_class):
    """States, lines and images, for the Medium and Sources that a Precompute loads today."""
    scene = scene_of(*(replace(one, wavelength=None) for one in ALL_SOURCES))
    with (
        load(SolverGroup(solver_class), scene) as group,
        solver_alone(solver_class, scene) as alone,
    ):
        assert len(group.solvers) == 1
        for count in (1, 6, STEPS - 7):
            group.step(count)
            alone.step(count)
            assert group.solvers[0].get_state().is_identical_to(alone.get_state())
        assert_same_bits(everything_read(group), everything_read(alone))
        assert (group.step_number, group.time) == (alone.step_number, alone.time)
        assert len(group.sources) == len(alone.sources) == len(ALL_SOURCES)


def test_with_glass_each_run_is_that_of_its_sources_alone(solver_class, three_waves):
    """Bit for bit: only its own Sources, and the n of its own light."""
    for solver, wavelength, sources in zip(
        three_waves.solvers,
        (RED, GREEN, BLUE),
        (RED_SOURCES, (GREEN_SOURCE,), (BLUE_SOURCE,)),
        strict=True,
    ):
        with solver_alone(solver_class, scene_of(*sources), wavelength) as alone:
            alone.step(STEPS)
            assert np.abs(alone.get_state().field).max() > 0.1  # [u]
            assert solver.get_state().is_identical_to(alone.get_state())


def test_a_source_with_the_spectrum_has_the_bits_of_three_sources(solver_class):
    """States, lines and images, next to another Source that shares one of the wavelengths."""
    beam = source(1e-6, 3e-6, GaussianBeam(waist=1e-6, focus_distance=4e-6), SPECTRUM)
    three = [replace(beam, wavelength=wavelength) for wavelength in (RED, GREEN, BLUE)]
    with (
        load(SolverGroup(solver_class), scene_of(beam, GREEN_SOURCE)) as white,
        load(SolverGroup(solver_class), scene_of(*three, GREEN_SOURCE)) as group,
    ):
        for waves in (white, group):
            assert len(waves.solvers) == 3
            waves.step(STEPS)
        for one, other in zip(white.solvers, group.solvers, strict=True):
            assert np.abs(one.get_state().field).max() > 0.1  # [u]
            assert one.get_state().is_identical_to(other.get_state())
        assert_same_bits(everything_read(white), everything_read(group))


def test_without_glass_the_sum_is_the_wave_of_one_common_run(solver_class):
    """The equation is linear. What is left is the rounding of single precision."""
    scene = scene_of(*RED_SOURCES, BLUE_SOURCE, GREEN_SOURCE, glass=False)
    with (
        load(SolverGroup(solver_class), scene) as group,
        solver_alone(solver_class, scene) as common,
    ):
        for steps in (250, STEPS - 250):  # the blue Pulse is still there at the first moment
            group.step(steps)
            common.step(steps)
            whole = common.get_state().field  # [u]
            parts = [solver.get_state().field for solver in group.solvers]  # [u]
            assert len(parts) == 3 and all(np.abs(part).max() > 1e-3 for part in parts)
            largest = np.abs(whole).max()  # [u]
            difference = np.abs(sum(parts) - whole).max() / largest  # [-]
            on_the_line = group.sample_line(*LINE) - common.sample_line(*LINE)  # [u]
            print(f"after {group.step_number} steps: {difference:.1e} of the largest value")
            assert difference < 5e-5
            assert np.abs(on_the_line).max() < 5e-5 * largest


def test_the_intensities_of_different_wavelengths_dont_beat(solver_class):
    """Two plane waves in one place: the Intensity of the sum settles, and that of a common run,
    averaged over 2 Periods as well, swings with the beat (SPEC §3.6)."""
    waves = [
        source(1e-6, 3e-6, LineSource(length=6e-6, one_sided=True), colour)
        for colour in (RED, BLUE)
    ]
    scene = replace(scene_of(*waves, glass=False), optical_elements=())
    medium = Medium.from_rasterized(rasterize(scene), scene.design_wavelength)
    place = ((4e-6, 3e-6), (4e-6, 3e-6), 1)
    with load(SolverGroup(solver_class), scene) as group, solver_class(medium) as common:
        common.load_sources(scene.sources, scene.design_wavelength)
        ripples = []  # [-]
        for one in (group, common):
            one.step(1200)
            values = []  # [u²]
            for _ in range(150):  # one beat takes 88 steps
                one.step(2)
                values.append(float(one.sample_line(*place, Quantity.INTENSITY)[0]))
            ripples.append((max(values) - min(values)) / 2 / statistics.mean(values))
    print(f"ripple: +-{ripples[0]:.1%} in the sum, +-{ripples[1]:.1%} in a common run")
    assert ripples[0] < 0.06 < 0.2 < ripples[1]


# ============================================
# READING
# ============================================


def test_a_line_is_the_sum_of_the_lines_of_all_waves(three_waves):
    for quantity in Quantity:
        first, second, third = (
            solver.sample_line(*LINE, quantity) for solver in three_waves.solvers
        )
        assert min(np.abs(one).max() for one in (first, second)) > 0.1
        assert np.array_equal(three_waves.sample_line(*LINE, quantity), first + second + third)
        each = three_waves.sample_line_of_each(*LINE, quantity)
        assert len(each) == 3
        assert all(map(np.array_equal, each, (first, second, third)))
        (alone,) = three_waves.solvers[0].sample_line_of_each(*LINE, quantity)
        assert np.array_equal(alone, first)


def test_reading_changes_nothing(three_waves):
    before = [solver.get_state() for solver in three_waves.solvers]
    everything_read(three_waves)
    for solver, state in zip(three_waves.solvers, before, strict=True):
        assert solver.get_state().is_identical_to(state)


def test_the_values_of_one_wave_can_be_read_alone_afterwards(three_waves):
    """The number of added waves changes from one image to the next."""
    alone = everything_read(three_waves.solvers[0])
    together = everything_read(three_waves)
    assert_same_bits(everything_read(three_waves.solvers[0]), alone)
    assert_same_bits(everything_read(three_waves), together)


@pytest.mark.parametrize("interpolated", [True, False])
@pytest.mark.parametrize("quantity", list(Quantity))
def test_every_wavelength_is_drawn_in_its_own_colour(three_waves, quantity, interpolated):
    """In red, green and blue, each channel is the picture of one solver alone."""
    primaries = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))  # [-]
    arguments = (WHOLE_SCENE, IMAGE_SIZE, quantity)
    scale = (0.0, 0.8)  # [u] or [u²]
    together = three_waves.render(*arguments, LightColours(primaries), scale, interpolated).pixels
    for channel, solver in enumerate(three_waves.solvers):
        white = LightColours(((1.0, 1.0, 1.0),))
        alone = solver.render(*arguments, white, scale, interpolated).pixels
        assert np.array_equal(together[..., channel], alone[..., channel])
        assert np.ptp(alone[..., channel]) > 50  # there is something to see


def test_waves_that_dont_belong_together_are_refused(solver_class, three_waves):
    red, green, _ = three_waves.solvers
    finer = replace(scene_of(GREEN_SOURCE), cell_size=0.9 * CELL_SIZE)
    shifted = replace(red.medium, origin=(0.0, 0.0))
    with solver_alone(solver_class, finer) as other, solver_class(shifted) as moved:
        for one in (other, moved):
            one.step(STEPS)
            with pytest.raises(ValueError, match="same grid"):
                red.sample_line(*LINE, others=[one])
    green.step(1)
    with pytest.raises(ValueError, match="same step"):
        red.render(WHOLE_SCENE, IMAGE_SIZE, Quantity.FIELD, COLORMAP, (-1, 1), others=[green])
    with pytest.raises(ValueError, match="can't add the waves of a SolverGroup"):
        red.sample_line(*LINE, others=[three_waves])


# ============================================
# STATES
# ============================================


def test_a_saved_state_brings_all_waves_back(solver_class):
    with load(SolverGroup(solver_class), scene_of(*ALL_SOURCES)) as group:
        group.step(300)
        saved = group.save_state()
        cells = math.prod(group.shape)  # [-]
        assert (saved.step_number, saved.nbytes) == (300, 3 * 12 * cells)
        group.step(STEPS - 300)
        expected = [solver.get_state() for solver in group.solvers]
        images = everything_read(group)
        for start in (saved, None):  # from the saved state, and from rest
            if start is None:
                group.reset()
                assert group.step_number == 0
                assert not group.sample_line(*LINE).any()
                group.step(300)
            else:
                group.set_state(start)
                assert group.step_number == 300
            group.step(STEPS - 300)
            group.synchronize()
            for solver, state in zip(group.solvers, expected, strict=True):
                assert solver.get_state().is_identical_to(state)
            assert_same_bits(everything_read(group), images)
        saved.free()
        saved.free()  # does nothing
        with pytest.raises(RuntimeError, match="freed"):
            group.set_state(saved)


def test_a_state_of_other_media_is_refused_and_changes_nothing(solver_class):
    scene = scene_of(*ALL_SOURCES)
    with load(SolverGroup(solver_class), scene) as group:
        saved = group.save_state()
        load(group, scene)  # the same Scene again, but another load
        group.step(10)
        for state in (saved, group.solvers[0].save_state(), SolverState.zeros(group.shape)):
            with pytest.raises(ValueError, match="other Media"):
                group.set_state(state)
        assert group.step_number == 10
        saved.free()


# ============================================
# LOADING
# ============================================


def test_loading_again_gives_what_a_new_group_gives(solver_class):
    """With more waves, fewer, another grid, and without a Source."""
    everything = scene_of(*ALL_SOURCES)
    wider = replace(everything, width=1.2 * WIDTH)
    scenes = (scene_of(GREEN_SOURCE), everything, wider, scene_of(BLUE_SOURCE), scene_of())
    with SolverGroup(solver_class) as group:
        for scene, count in zip(scenes, (1, 3, 3, 1, 1), strict=True):
            load(group, scene)
            assert len(group.solvers) == count and group.step_number == 0
            group.step(200)
            with load(SolverGroup(solver_class), scene) as new:
                new.step(200)
                assert new.medium.shape == group.medium.shape
                for one, other in zip(group.solvers, new.solvers, strict=True):
                    assert one.get_state().is_identical_to(other.get_state())


def test_an_empty_or_closed_group_says_so(solver_class):
    group = load(SolverGroup(solver_class), scene_of(GREEN_SOURCE))
    assert group.solvers
    group.close()
    group.close()  # does nothing
    for one in (group, SolverGroup(solver_class)):
        assert one.solvers == one.sources == ()
        for use in (one.step, one.save_state, one.reset, lambda one=one: one.medium):
            with pytest.raises(RuntimeError, match="empty or closed"):
                use()
    load(group, scene_of(GREEN_SOURCE)).step(3)  # it can be used again
    assert group.step_number == 3
    group.close()


def test_what_cant_be_loaded_together_is_refused(solver_class):
    medium = Medium.from_rasterized(rasterize(scene_of()), DESIGN_WAVELENGTH)
    finer = replace(scene_of(), cell_size=0.9 * CELL_SIZE)
    other = Medium.from_rasterized(rasterize(finer), DESIGN_WAVELENGTH)
    with load(SolverGroup(solver_class), scene_of(GREEN_SOURCE)) as group:
        group.step(5)
        for media, sources, message in (
            ((), (), "at least one"),
            ((medium, other), ((), ()), "same grid"),
            ((medium, medium), ((),), "Sources for 1 runs"),
        ):
            with pytest.raises(ValueError, match=message):
                group.load(media, sources, DESIGN_WAVELENGTH)
        assert group.step_number == 5  # it still has what it had


# ============================================
# SPEED
# ============================================


@pytest.mark.performance
def test_three_waves_are_stepped_and_drawn_within_a_frame_at_2048(solver_class):
    """The Lens at 2048² with red, green and blue light: both views in a window of 2560 × 1440, and
    five Probes, at the default playback speed. 95% of the Frames must take less than 1/60 s.

    Measured (WP4.4a): 10.0 ms, 95% under 11.5 ms, and 7.3 ms with one wave. Most of it is copying
    the two images to the host. What the interface adds is not in it. The last case has both views
    in *Colours of light*."""
    project = load_project(EXAMPLES_FOLDER / "plano_convex_lens_2048.json")
    lamp = project.scene.sources[0]
    waves = tuple(replace(lamp, wavelength=colour) for colour in (RED, GREEN, BLUE))
    probes = tuple(
        Probe(pose=Pose(x * project.scene.width, project.scene.height / 2), length=2e-5)
        for x in (0.2, 0.4, 0.6, 0.7, 0.8)
    )
    scene = replace(project.scene, sources=waves, probes=probes)
    whole = (0.0, 0.0, scene.width, scene.height)  # [m]
    views = tuple(
        ViewRequest(
            quantity=quantity,
            view=whole,
            output_size=(1280, 1300),
            colormap=colormap,
            value_range=AutomaticRange(fallback=FALLBACK[quantity]),
        )
        for quantity, colormap in (
            (Quantity.FIELD, FieldColormap.RED_BLACK_BLUE),
            (Quantity.INTENSITY, IntensityColormap.MAGMA),
        )
    )
    lines = probe_lines(dict(enumerate(scene.probes)), scene)
    assert len(lines) == 5
    colours = colours_of_waves(scene, scene)
    in_colour = tuple(
        replace(
            view,
            light_colours=colours,
            value_range=AutomaticRange(fallback=(0.0, 1.0)),
        )
        for view in views
    )
    for sources, shown in ((waves[:1], views), (waves, views), (waves, in_colour)):
        request = FrameRequest(step_number=0, views=shown, probes=lines)
        with load(SolverGroup(solver_class), replace(scene, sources=sources)) as group:
            steps_per_frame = math.ceil(
                project.display.playback_speed
                * period(scene.design_wavelength)
                / group.time_step
                * FRAME_TIME
            )  # [-]
            group.step(1200)  # the waves fill the grid, and the GPU's clock rises
            group.synchronize()
            stepping, drawing = [], []  # [s]
            for _ in range(200):
                start = time.perf_counter()
                group.step(steps_per_frame)
                group.synchronize()
                stepped = time.perf_counter()
                draw_frame(group, request)
                stepping.append(stepped - start)
                drawing.append(time.perf_counter() - stepped)
        whole_frame = sorted(a + b for a, b in zip(stepping, drawing, strict=True))  # [s]
        print(
            f"{len(sources)} waves{' in colour' if shown is in_colour else ''} at "
            f"{grid_layout(scene).padded_shape}, "
            f"{steps_per_frame} steps per Frame: "
            f"stepping {1e3 * statistics.median(stepping):.2f} ms, "
            f"drawing {1e3 * statistics.median(drawing):.2f} ms, "
            f"both {1e3 * whole_frame[100]:.2f} ms (95%: {1e3 * whole_frame[190]:.2f} ms)"
        )
        assert whole_frame[190] < FRAME_TIME
