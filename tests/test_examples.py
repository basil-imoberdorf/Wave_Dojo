"""The example Projects in ``examples/`` (WP1.9): each file matches its generator,
``examples/make_examples.py``, loads, Precomputes without warnings and passes a smoke check.

Smoke check, at evenly spaced steps reached with ``Simulation.seek``:

- u, u^(n−1) and the Intensity are finite everywhere;
- |u| stays below FIELD_LIMIT × the largest Source amplitude (a focus reaches about 8 A);
- the scheme's discrete energy is bounded. With damping it can only fall once every Source has
  stopped (WP1.5 notes), so after a Pulse it must never rise. A Continuous Wave keeps feeding
  energy in, which the Sponge Layers carry away, so the energy levels off: an instability would
  instead grow it by orders of magnitude.
"""

import importlib.util
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_solver_validation import (
    direction_behind_the_prism,
    plane_waves_on_a_line,
    steps_in_two_periods,
)

from wave_dojo.app import Simulation, curve_numbers, lens_system, probe_lines
from wave_dojo.model import SPEED_OF_LIGHT
from wave_dojo.model.project_json import load_project
from wave_dojo.solver import Quantity, discrete_energy

EXAMPLES_FOLDER = Path(__file__).resolve().parents[1] / "examples"

SMOKE_SAMPLES = 9  # [-] steps checked, evenly spaced from 0 to the end
FIELD_LIMIT = 20.0  # [-] times the largest Source amplitude
LEVELLING_SAMPLE = 5  # [-] the sample at 5/8 of the run
CONTINUOUS_ENERGY_GROWTH_LIMIT = 2.0  # [-] energy at the end / energy at LEVELLING_SAMPLE
ENERGY_ROUNDING = 1e-6  # [-] relative rise allowed after the Sources stop (float32 state)


def load_generator():
    """``examples/make_examples.py`` as a module (``examples`` is not a package)."""
    specification = importlib.util.spec_from_file_location(
        "make_examples", EXAMPLES_FOLDER / "make_examples.py"
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


GENERATOR = load_generator()
EXAMPLE_NAMES = tuple(GENERATOR.EXAMPLES)
showcases = GENERATOR.showcases  # the study with the lens tables and the measured numbers


def test_every_example_file_comes_from_the_generator():
    assert {path.stem for path in EXAMPLES_FOLDER.glob("*.json")} == set(EXAMPLE_NAMES)
    assert set(EXAMPLE_NAMES) == {
        "plano_convex_lens",
        "plano_convex_lens_2048",
        "double_slit",
        "prism",
        "concave_mirror",
        "cooke_triplet",
        "telescope",
        "newtonian_telescope",
        "white_light",
    }


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_file_matches_its_generator(name):
    """If this fails, the file or the generator was edited alone: change the generator and run
    ``uv run python examples/make_examples.py``."""
    assert load_project(EXAMPLES_FOLDER / f"{name}.json") == GENERATOR.EXAMPLES[name]()


@pytest.fixture(scope="module")
def simulation(solver_class):
    """One Simulation for all examples. A fixed memory limit keeps the Checkpoint plan the same
    whatever else is on the GPU. It has room for three Checkpoints of the largest example."""
    shared = Simulation(solver_factory=solver_class, memory_limit=lambda held: 2 * 10**9)
    yield shared
    shared.close()


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_precomputes_and_passes_the_smoke_check(simulation, name):
    project = load_project(EXAMPLES_FOLDER / f"{name}.json")
    assert simulation.estimate(project).warnings == ()
    result = simulation.precompute(project)
    assert result.completed
    assert result.last_step == result.total_steps
    assert result.overlaps == ()

    solvers = simulation.waves.solvers  # one for each wavelength
    step_coefficients = [solver.medium.step_coefficient() for solver in solvers]
    amplitude_max = max(abs(source.amplitude) for source in project.scene.sources)  # [u]
    # the last step at which a Source can still inject; None while a Continuous Wave runs
    active_windows = [source.active_steps() for solver in solvers for source in solver.sources]
    last_active_steps = [window[1] for window in active_windows if window is not None]
    assert last_active_steps, "no Source has a cell in the visible Scene"
    sources_end = None if None in last_active_steps else max(last_active_steps)  # [-]

    steps = np.linspace(0, result.total_steps, SMOKE_SAMPLES).round().astype(int)
    energies = np.zeros(SMOKE_SAMPLES)  # [u²] of all waves together
    field_maxima = np.zeros(SMOKE_SAMPLES)  # [u] of the wave that is highest
    for index, step in enumerate(steps):
        simulation.seek(int(step))
        for solver, step_coefficient in zip(solvers, step_coefficients, strict=True):
            state = solver.get_state()
            for values in (state.field, state.previous_field, state.intensity):
                assert np.isfinite(values).all(), f"not finite at step {step}"
            field_maxima[index] = max(field_maxima[index], np.abs(state.field).max())
            energies[index] += discrete_energy(state.field, state.previous_field, step_coefficient)
    print(
        f"{name}: {result.total_steps} steps in {result.elapsed_time:.1f} s, max |u| "
        f"{field_maxima.max():.2f} A, energy at k/8 of the run: "
        + ", ".join(f"{energy:.3g}" for energy in energies)
    )
    assert field_maxima.max() < FIELD_LIMIT * amplitude_max
    assert energies[-1] > 0.0  # something was emitted and is still there
    if sources_end is None:
        assert energies[-1] < CONTINUOUS_ENERGY_GROWTH_LIMIT * energies[LEVELLING_SAMPLE]
    else:
        after_sources = energies[steps > sources_end]
        assert after_sources.size >= 2
        rises = np.diff(after_sources)  # [u²]
        assert np.all(rises <= ENERGY_ROUNDING * after_sources[:-1])


# ============================================
# THE SHOWCASES SHOW WHAT WP3.7 FOUND
# ============================================


def probe_numbers(simulation, project, shift=0.0):
    """Peak, position and width as the Scope shows them at the end of the run, with the Probe pushed
    up by a shift [m]. The position counts from the Optical Axis [m]."""
    (probe,) = project.scene.probes
    moved = replace(probe, pose=replace(probe.pose, y=probe.pose.y + shift))
    (line,) = probe_lines({0: moved}, project.scene)
    simulation.seek(simulation.result.last_step)
    values = simulation.waves.sample_line(
        line.start, line.end, line.sample_count, Quantity.INTENSITY
    )
    numbers = curve_numbers(line.positions(), values)
    position = moved.pose.y + numbers.peak_position - project.scene.height / 2  # [m]
    return numbers.peak, position, numbers.width


def test_the_cooke_triplet_has_a_flat_image_and_the_single_lens_has_not(simulation):
    """The widths in the image plane with both beams on: 1.70 and 2.20 µm, and 1.70 and 3.95 µm for
    the single Lens. WP3.7 measured 4.65 µm for the last one, without the correction of n for the
    grid. At 20 cells per wavelength it is 3.85 µm with it and 3.87 µm without (WP4.3)."""
    project = GENERATOR.cooke_triplet()
    triplet, single_lens = project.scene.optical_elements
    exchanged = replace(
        project,
        scene=replace(
            project.scene,
            optical_elements=(replace(triplet, enabled=False), replace(single_lens, enabled=True)),
        ),
    )
    widths = {}
    for name, setup in (("triplet", project), ("single", exchanged)):
        assert simulation.precompute(setup).overlaps == ()
        for beam, shift, height in (("straight", 0.0, 0.0), ("tilted", 10e-6, 36e-6)):
            peak, position, widths[name, beam] = probe_numbers(simulation, setup, shift)
            print(f"{name}, {beam}: I = {peak:.2f} A², {widths[name, beam] * 1e6:.2f} µm wide")
            assert position == pytest.approx(height, abs=2e-6)
    measured = {
        ("triplet", "straight"): 1.70e-6,
        ("triplet", "tilted"): 2.20e-6,
        ("single", "straight"): 1.70e-6,
        ("single", "tilted"): 3.95e-6,
    }  # [m]
    assert widths == pytest.approx(measured, rel=0.05, abs=0)


def test_the_telescope_is_the_one_of_the_study():
    project = GENERATOR.telescope()
    (axis,) = project.scene.optical_elements
    system = lens_system(axis, project.scene.design_wavelength)
    assert system.is_afocal
    assert system.magnification == pytest.approx(-4.30, abs=0.01)
    assert [source.enabled for source in project.scene.sources] == [False, True]
    study = showcases.telescope_project("gaussian", ("straight", "tilted"), 10)
    assert project.simulation == study.simulation
    assert (project.scene.width, project.scene.height) == (462e-6, 60e-6)


# ============================================
# THE NEWTONIAN TELESCOPE (WP3.20)
# Followed by exact rays that use nothing of the program but the numbers in the Project, and by the
# waves.
# ============================================


def meeting_with_conic(start, way, vertex, axis, radius, conic):
    """Where a ray meets a surface, and the surface's normal there.

    All points [m] and directions [-] are arrays (x, y). The surface has its vertex at a place on
    an axis, and follows (1 + K) s² + h² = 2 R s, with s along the axis and h across it."""
    across = np.array([-axis[1], axis[0]])
    s, h = (start - vertex) @ axis, (start - vertex) @ across  # [m]
    way_s, way_h = way @ axis, way @ across  # [-]
    if math.isinf(radius):
        return start - s / way_s * way, axis
    a = (1 + conic) * way_s**2 + way_h**2  # [-]
    b = (1 + conic) * s * way_s + h * way_h - radius * way_s  # [m] half of it
    c = (1 + conic) * s**2 + h**2 - 2 * radius * s  # [m²]
    root = math.sqrt(b * b - a * c)  # [m]
    distances = [c / each for each in (-b - root, -b + root) if each != 0]  # [m] also for a = 0
    distance = min(distances, key=lambda each: abs(s + each * way_s))  # [m] the side of the vertex
    point = start + distance * way
    s, h = (point - vertex) @ axis, (point - vertex) @ across
    normal = ((1 + conic) * s - radius) * axis + h * across  # [m] the gradient
    return point, normal / np.linalg.norm(normal)


def reflected(way, normal):
    return way - 2 * (way @ normal) * normal


def refracted(way, normal, ratio):
    """Snell's law, with the ratio of the refractive indices before and behind the surface [-]."""
    normal = normal if way @ normal > 0 else -normal
    cosine = way @ normal
    return ratio * way + (math.sqrt(1 - ratio**2 * (1 - cosine**2)) - ratio * cosine) * normal


def ray_through_newtonian(project, start, angle):
    """The direction [°] in which a ray leaves the eyepiece, counter-clockwise from its axis, and
    how far from that axis it goes through the last surface [m]. It starts at a point [m] with an
    angle [rad]. None: it passes beside the main mirror."""
    main_axis, flat_mirror, eyepiece_axis = project.scene.optical_elements
    ((mirror_entry,), (lens_entry,)) = main_axis.entries, eyepiece_axis.entries
    mirror, lens = mirror_entry.element, lens_entry.element
    right, up = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    vertex = np.array([main_axis.pose.x + mirror_entry.gap, main_axis.pose.y])  # [m]
    start, way = np.array(start), np.array([math.cos(angle), math.sin(angle)])
    point, normal = meeting_with_conic(start, way, vertex, right, mirror.radius, mirror.conic)
    if abs(point[1] - vertex[1]) > mirror.clear_aperture / 2:
        return None
    way = reflected(way, normal)
    facing = np.array([math.cos(flat_mirror.pose.angle), math.sin(flat_mirror.pose.angle)])
    middle = np.array([flat_mirror.pose.x, flat_mirror.pose.y])  # [m]
    surface = middle + flat_mirror.geometry.width / 2 * facing  # [m]
    point = point + ((surface - point) @ facing) / (way @ facing) * way
    assert np.linalg.norm(point - surface) <= flat_mirror.geometry.height / 2
    way = reflected(way, facing)
    index = lens.material.refractive_index_at(project.scene.design_wavelength)  # [-]
    vertex = np.array([eyepiece_axis.pose.x, eyepiece_axis.pose.y + lens_entry.gap])  # [m]
    for radius, conic, ratio in (
        (lens.radius_1, lens.conic_1, 1 / index),
        (lens.radius_2, lens.conic_2, index),
    ):
        point, normal = meeting_with_conic(point, way, vertex, up, radius, conic)
        assert abs(point[0] - vertex[0]) <= lens.clear_aperture / 2
        way = refracted(way, normal, ratio)
        vertex = vertex + lens.centre_thickness * up
    return math.degrees(math.atan2(-way[0], way[1])), point[0] - vertex[0]


def test_exact_rays_leave_the_newtonian_telescope_parallel():
    """Within the brighter part of both beams, one w₀ up and down: within 0.012° for the star on the
    axis. The light of the star at 2° passes the eyepiece up to 14 µm beside its axis, where the
    Lens bends it too much: 6.0° to 6.7°."""
    project = GENERATOR.newtonian_telescope()
    main_focal_length = 150e-6  # [m]
    index = GENERATOR.GLASS_INDEX
    magnification = main_focal_length / (GENERATOR.EYEPIECE_RADIUS / (index - 1))  # [-] f₁ / f₂
    assert magnification == pytest.approx(2.99, abs=0.005)
    for star, limit in ((0.0, 0.02), (2.0, 0.75)):  # [°]
        angles = []
        for source in project.scene.sources:
            if source.pose.angle != pytest.approx(math.radians(star)):
                continue
            for share in np.linspace(-1, 1, 9):
                start = source.pose.to_scene(0.0, share * source.shape.waist)  # [m]
                angles.append(ray_through_newtonian(project, start, source.pose.angle))
        lost = angles.count(None)
        angles = [each[0] for each in angles if each is not None]
        expected = -math.degrees(math.atan(magnification * math.tan(math.radians(star))))
        print(f"star at {star}°: rays leave at {min(angles):.3f} to {max(angles):.3f}°")
        assert lost == (star > 0)  # the outermost one of the upper beam of the star at 2°
        assert np.abs(np.array(angles) - expected).max() < limit


def direction_behind_the_eyepiece(simulation, project, distance=45e-6):
    """The mean direction of the light [°], counter-clockwise from the eyepiece's axis, and the
    brightest one, from the angular spectrum of the steady wave on a line this far behind the
    eyepiece [m]."""
    axis = project.scene.optical_elements[2]
    x = showcases.cell_centres(0.0, project.scene.width, 0.0, project.scene.cell_size)  # [m]
    y = axis.pose.y + axis.vertices()[-1][1] + distance  # [m]
    solver = simulation.waves
    phase_per_step = solver.sources[0].phase_per_step  # [rad]
    last = simulation.result.last_step
    steps = np.arange(last - round(4 * math.pi / phase_per_step), last + 1)
    phases = steps * phase_per_step  # [rad]
    weights = np.linalg.pinv(np.column_stack([np.cos(phases), np.sin(phases)]))
    wave = np.zeros(x.size, dtype=complex)  # [u] u = Re(U) cos + Im(U) sin
    for step, weight in zip(steps, weights[0] + 1j * weights[1], strict=True):
        simulation.seek(int(step))
        wave += weight * solver.sample_line((x[0], y), (x[-1], y), x.size)
    directions = np.radians(np.linspace(-20.0, 20.0, 801))  # [rad]
    wavenumber = 2 * math.pi / project.scene.design_wavelength  # [rad/m]
    # u = Re(U exp(−iωt)), so light toward +x has exp(i k x sin θ)
    spectrum = np.exp(-1j * wavenumber * np.outer(np.sin(directions), x)) @ wave
    brightness = np.abs(spectrum) ** 2
    mean = float(np.sum(brightness * directions) / np.sum(brightness))  # [rad]
    brightest = float(directions[np.argmax(brightness)])  # [rad]
    return -math.degrees(mean), -math.degrees(brightest)


def test_the_waves_leave_the_newtonian_telescope_as_they_should(simulation):
    """A star on the axis along the axis, and one at 2° at 2.99 · 2° = 6.0°.

    The two beams make fringes of 550 nm / 11.7 µm = 2.7° in the angular spectrum. Their brightest
    one is where both are in step, so it is as good as the rays. The mean direction depends on how
    much of each beam arrives, too."""
    project = GENERATOR.newtonian_telescope()
    upper, lower = project.scene.sources[:2], project.scene.sources[2:]
    for on, off, expected, tolerance in ((upper, lower, 0.0, 0.3), (lower, upper, -5.98, 0.5)):
        sources = (
            *(replace(source, enabled=True) for source in on),
            *(replace(source, enabled=False) for source in off),
        )
        setup = replace(project, scene=replace(project.scene, sources=sources))
        assert simulation.precompute(setup).overlaps == ()
        mean, brightest = direction_behind_the_eyepiece(simulation, setup)
        print(f"star at {on[0].name}: mean {mean:.2f}°, brightest {brightest:.2f}°")
        assert mean == pytest.approx(expected, abs=tolerance)
        assert brightest == pytest.approx(expected, abs=tolerance)


# ============================================
# WHITE LIGHT ON A PRISM AND A GRATING (WP4.8)
# ============================================

COLOURS = {"red": 630e-9, "green": 532e-9, "blue": 467e-9}  # [m] the default Spectrum


def directions_of_the_colours(project) -> dict[str, dict[str, float]]:
    """Where the colours should go [rad], from nothing but the numbers in the Project: by Snell's
    law at both faces of the prism, and by sin θ = m λ/d for both first orders of the grating."""
    prism, grating, _ = project.scene.optical_elements
    lamp_of_prism, lamp_of_grating = project.scene.sources
    assert prism.pose.angle == grating.pose.angle == lamp_of_grating.pose.angle == 0.0
    corners = np.array(prism.geometry.vertices)  # [m]
    sides = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)  # [m]
    # equilateral, as the formula for the prism assumes (the height is rounded to 10 nm)
    assert sides == pytest.approx(55e-6, rel=2e-4)
    design_wavelength = project.scene.design_wavelength  # [m]
    behind_prism, above, below = {}, {}, {}
    for colour, wavelength in COLOURS.items():
        index = prism.material.refractive_index_at(design_wavelength, wavelength)  # [-]
        behind_prism[colour] = direction_behind_the_prism(lamp_of_prism.pose.angle, index)
        above[colour] = math.asin(wavelength / grating.geometry.spacing)
        below[colour] = -above[colour]
    return {"prism": behind_prism, "order +1": above, "order -1": below}


def steady_waves_on(simulation, lines_x) -> dict[float, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """The plane waves of each colour at the end of the run, on upright lines through the Scene at
    these x [m]: their directions [rad] and the power that each carries [arbitrary unit]."""
    solvers = simulation.waves.solvers
    cell_size = solvers[0].medium.cell_size  # [m]
    count = round(solvers[0].medium.visible_size[1] / cell_size)  # [-]
    phases = [solver.sources[0].phase_per_step for solver in solvers]  # [rad]
    last = simulation.result.last_step
    first = last - steps_in_two_periods(min(phases)) + 1  # [-]
    samples = {x: [] for x in lines_x}  # [u] [step][colour][cell]
    for step in range(first, last + 1):
        simulation.seek(step)
        for x, of_line in samples.items():
            line_x = (math.floor(x / cell_size) + 0.5) * cell_size  # [m] centres of cells
            line = ((line_x, 0.5 * cell_size), (line_x, (count - 0.5) * cell_size))  # [m]
            of_line.append([solver.sample_line(*line, count) for solver in solvers])
    return {
        x: {
            colour: plane_waves_on_a_line(
                np.array(of_line)[: steps_in_two_periods(phase), number], phase, cell_size
            )
            for number, (colour, phase) in enumerate(zip(COLOURS, phases, strict=True))
        }
        for x, of_line in samples.items()
    }


def test_prism_and_grating_send_the_colours_the_opposite_way(simulation):
    """The acceptance of M4: each colour leaves the prism within 0.5° of Snell's law and the grating
    within 0.5° of its equation, and the prism bends blue the most, the grating red.

    The beams are focused, so each holds many directions. The mean over them is compared, not the
    brightest point of the focus, which coma moves by up to 1.4° (WP4.1)."""
    project = GENERATOR.white_light()
    expected = directions_of_the_colours(project)
    result = simulation.precompute(project)
    assert result.completed and result.overlaps == ()
    light_per_step = SPEED_OF_LIGHT * simulation.waves.time_step  # [m]
    wavelengths = [  # [m]
        2 * math.pi * light_per_step / solver.sources[0].phase_per_step
        for solver in simulation.waves.solvers
    ]
    assert wavelengths == pytest.approx(list(COLOURS.values()), rel=1e-6)
    prism, grating, _ = project.scene.optical_elements
    line_of = {"prism": prism.pose.x + 30e-6, "order +1": grating.pose.x + 2.5e-6}  # [m]
    line_of["order -1"] = line_of["order +1"]
    waves = steady_waves_on(simulation, set(line_of.values()))
    measured = {arm: {} for arm in expected}  # [°]
    for arm, colours in expected.items():
        for colour, direction in colours.items():
            directions, power = waves[line_of[arm]][colour]
            near = np.abs(directions - direction) < math.radians(10)
            strong = near & (power > 0.1 * power[near].max())
            mean = math.degrees(np.average(directions[strong], weights=power[strong]))  # [°]
            measured[arm][colour] = mean
            print(f"{arm}, {colour}: {mean:.2f}° ({math.degrees(direction):.2f}°)")
    for arm, colours in expected.items():
        for colour, direction in colours.items():
            assert measured[arm][colour] == pytest.approx(math.degrees(direction), abs=0.5)
    arrival = math.degrees(project.scene.sources[0].pose.angle)  # [°]
    bent_by_prism = {colour: abs(angle - arrival) for colour, angle in measured["prism"].items()}
    assert bent_by_prism["red"] < bent_by_prism["green"] < bent_by_prism["blue"]
    for order in ("order +1", "order -1"):
        bent = {colour: abs(angle) for colour, angle in measured[order].items()}
        assert bent["red"] > bent["green"] > bent["blue"]


def test_each_probe_shows_three_peaks_in_the_opposite_order(simulation):
    """What the Scope shows with *By wavelength*: on both Probes, one peak for each colour, further
    apart than they are wide. From the lower end of the Probe on, the prism gives blue, green, red.
    So does the grating, but its straight direction lies below its Probe, and that of the light that
    arrives at the prism above it."""
    project = GENERATOR.white_light()
    if simulation.result is None or len(simulation.waves.solvers) != len(COLOURS):
        simulation.precompute(project)
    simulation.seek(simulation.result.last_step)
    for probe in project.scene.probes:
        (line,) = probe_lines({0: probe}, project.scene)
        found = [
            curve_numbers(
                line.positions(),
                solver.sample_line(line.start, line.end, line.sample_count, Quantity.INTENSITY),
            )
            for solver in simulation.waves.solvers
        ]
        for colour, numbers in zip(COLOURS, found, strict=True):
            print(
                f"{probe.name}, {colour}: {numbers.peak:.2f} at "
                f"{numbers.peak_position * 1e6:.1f} µm, {numbers.width * 1e6:.2f} µm wide"
            )
        red, green, blue = found
        for one, other in ((green, red), (blue, green)):
            apart = other.peak_position - one.peak_position  # [m]
            assert apart > (one.width + other.width) / 2
