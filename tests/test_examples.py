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
from pathlib import Path

import numpy as np
import pytest

from wave_dojo.app import Simulation
from wave_dojo.model.project_json import load_project
from wave_dojo.solver import discrete_energy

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


def test_every_example_file_comes_from_the_generator():
    assert {path.stem for path in EXAMPLES_FOLDER.glob("*.json")} == set(EXAMPLE_NAMES)
    assert set(EXAMPLE_NAMES) == {
        "plano_convex_lens",
        "plano_convex_lens_2048",
        "double_slit",
        "prism",
        "concave_mirror",
    }


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_example_file_matches_its_generator(name):
    """If this fails, the file or the generator was edited alone: change the generator and run
    ``uv run python examples/make_examples.py``."""
    assert load_project(EXAMPLES_FOLDER / f"{name}.json") == GENERATOR.EXAMPLES[name]()


@pytest.fixture(scope="module")
def simulation(solver_class):
    """One Simulation for all examples: all but the 2048² Lens share the grid shape, so the
    fields and kernels are reused. A fixed memory limit keeps the Checkpoint plan the same whatever
    else is on the GPU."""
    shared = Simulation(solver_factory=solver_class, memory_limit=lambda held: 10**9)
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

    solver = simulation.solver
    step_coefficient = solver.medium.step_coefficient()
    amplitude_max = max(abs(source.amplitude) for source in project.scene.sources)  # [u]
    # the last step at which a Source can still inject; None while a Continuous Wave runs
    active_windows = [source.active_steps() for source in solver.sources]
    last_active_steps = [window[1] for window in active_windows if window is not None]
    assert last_active_steps, "no Source has a cell in the visible Scene"
    sources_end = None if None in last_active_steps else max(last_active_steps)  # [-]

    steps = np.linspace(0, result.total_steps, SMOKE_SAMPLES).round().astype(int)
    energies = np.empty(SMOKE_SAMPLES)  # [u²]
    field_maxima = np.empty(SMOKE_SAMPLES)  # [u]
    for index, step in enumerate(steps):
        simulation.seek(int(step))
        state = solver.get_state()
        for values in (state.field, state.previous_field, state.intensity):
            assert np.isfinite(values).all(), f"not finite at step {step}"
        field_maxima[index] = np.abs(state.field).max()
        energies[index] = discrete_energy(state.field, state.previous_field, step_coefficient)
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
