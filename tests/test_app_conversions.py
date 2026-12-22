"""Absorption length, tidy step and resolution (WP2.1), with a dimensional check of each."""

import cmath
import math
from dataclasses import replace

import pytest

from wave_dojo.app import (
    absorption_length_from_damping,
    cells_per_vacuum_wavelength,
    damping_from_absorption_length,
    default_absorber,
    new_project,
    round_to_step,
    tidy_step,
    with_design_wavelength,
)
from wave_dojo.app.conversions import (
    periods_of,
    time_at_wavelength,
    with_resolution_of,
    with_wavelength,
)
from wave_dojo.model import (
    SPEED_OF_LIGHT,
    LibraryMaterial,
    PointSource,
    Pose,
    ProjectError,
    Pulse,
    Scene,
    Source,
    WavePacket,
)

WAVELENGTH = 550e-9  # [m]
OMEGA = 2 * math.pi * SPEED_OF_LIGHT / WAVELENGTH  # [rad/s]


# ============================================
# Absorption length
# ============================================


@pytest.mark.parametrize("wavelengths", [1e-6, 0.01, 0.3, 1.0, 7.0, 1e3, 1e8])
def test_absorption_length_survives_the_round_trip(wavelengths):
    length = wavelengths * WAVELENGTH  # [m]
    damping = damping_from_absorption_length(length, WAVELENGTH)  # [1/s]
    assert absorption_length_from_damping(damping, WAVELENGTH) == pytest.approx(length, rel=1e-14)


def test_one_wavelength_gives_the_documented_damping():
    damping = damping_from_absorption_length(WAVELENGTH, WAVELENGTH)  # [1/s]
    assert damping / OMEGA == pytest.approx(0.322, abs=5e-4)
    assert default_absorber(WAVELENGTH).damping == damping


@pytest.mark.parametrize("damping_ratio", [0.01, 0.322, 1.0, 5.0])
def test_amplitude_falls_to_one_over_e_by_the_complex_index(damping_ratio):
    """Independent check: N = √(1 + iσ/ω) from the wave equation, amplitude |exp(i N k x)|."""
    length = absorption_length_from_damping(damping_ratio * OMEGA, WAVELENGTH)  # [m]
    index = cmath.sqrt(1 + 1j * damping_ratio)  # [-]
    amplitude = abs(cmath.exp(1j * index * 2 * math.pi / WAVELENGTH * length))  # [-]
    assert amplitude == pytest.approx(math.exp(-1), rel=1e-12)


def test_absorption_length_has_the_right_dimensions():
    """Scaling both lengths by s scales σ [1/s] by 1/s, as c₀ stays the same."""
    scale = 1e6
    small = damping_from_absorption_length(2 * WAVELENGTH, WAVELENGTH)
    large = damping_from_absorption_length(2 * WAVELENGTH * scale, WAVELENGTH * scale)
    assert large == pytest.approx(small / scale, rel=1e-14)
    assert absorption_length_from_damping(large, WAVELENGTH * scale) == pytest.approx(
        2 * WAVELENGTH * scale, rel=1e-14
    )


@pytest.mark.parametrize("bad", [0.0, -1e-6, math.inf, math.nan])
def test_impossible_absorption_is_rejected(bad):
    with pytest.raises(ProjectError, match="Absorption length"):
        damping_from_absorption_length(bad, WAVELENGTH)
    with pytest.raises(ProjectError, match="Damping"):
        absorption_length_from_damping(bad, WAVELENGTH)


# ============================================
# Tidy step
# ============================================


@pytest.mark.parametrize(
    ("wavelength", "step"),
    [
        (550e-9, 1e-7),
        (400e-9, 1e-7),  # λ/5 = 80 nm
        (800e-9, 2e-7),  # λ/5 = 160 nm
        (200e-9, 5e-8),  # λ/5 = 40 nm
        (4e-6, 1e-6),  # λ/5 = 0.8 µm, the next power of ten
        (500e-9, 1e-7),
        (0.05, 1e-2),
    ],
)
def test_tidy_step_is_the_nearest_round_length(wavelength, step):
    assert tidy_step(wavelength) == step


def test_rounding_leaves_no_float_noise():
    assert round_to_step(1.6512e-5, 1e-7) == 1.65e-5
    assert round_to_step(-3.04e-6, 1e-7) == -3.0e-6
    assert round_to_step(4e-8, 1e-7) == 0.0
    for count in range(1, 2000):
        assert round_to_step(count * 1e-7, 1e-7) == float(f"{count}e-7")


# ============================================
# Design Wavelength and resolution
# ============================================


def test_changing_the_design_wavelength_keeps_the_cells_per_wavelength():
    scene = new_project(1800).scene
    changed = with_design_wavelength(scene, 633e-9)
    assert changed.design_wavelength == 633e-9
    assert changed.cell_size == pytest.approx(63.3e-9, rel=1e-14)
    assert cells_per_vacuum_wavelength(changed) == cells_per_vacuum_wavelength(scene) == 10
    assert (changed.width, changed.height) == (scene.width, scene.height)
    assert with_design_wavelength(changed, 550e-9) == scene


def test_uneven_resolutions_survive_a_change_and_its_reverse():
    scene = Scene(width=2e-5, height=1e-5, cell_size=31.7e-9, design_wavelength=500e-9)
    there_and_back = with_design_wavelength(with_design_wavelength(scene, 1.1e-6), 500e-9)
    assert there_and_back.cell_size == pytest.approx(scene.cell_size, rel=1e-11)


def test_the_shortest_wavelength_in_use_sets_the_cell_size():
    """The Design Wavelength counts too, also when no Source emits it."""
    scene = new_project(1800).scene
    source = Source(
        pose=Pose(),
        amplitude=1.0,
        shape=PointSource(),
        time_signal=Pulse.with_default_width(WAVELENGTH),
    )
    longer = with_wavelength(source, 800e-9, WAVELENGTH)
    shorter = with_wavelength(source, 400e-9, WAVELENGTH)
    assert longer.time_signal == Pulse.with_default_width(800e-9)
    assert with_wavelength(longer, None, WAVELENGTH) == source
    assert replace(scene, sources=(longer,)).shortest_wavelength == WAVELENGTH
    both = with_resolution_of(replace(scene, sources=(longer, shorter)), scene)
    assert both.shortest_wavelength == 400e-9 and both.cell_size == pytest.approx(40e-9, rel=1e-15)
    assert cells_per_vacuum_wavelength(both) == 10
    assert with_resolution_of(replace(both, sources=()), both) == scene


def test_an_odd_cell_size_stays_as_it_is_unless_the_shortest_wavelength_changes():
    scene = Scene(width=2e-5, height=1e-5, cell_size=31.7123456789012e-9, design_wavelength=5e-7)
    assert with_design_wavelength(scene, 5e-7) == scene
    source = Source(
        pose=Pose(),
        amplitude=1.0,
        shape=PointSource(),
        time_signal=WavePacket(),
        wavelength=6e-7,
    )
    assert with_resolution_of(replace(scene, sources=(source,)), scene).cell_size == scene.cell_size


def test_periods_of_a_source_have_the_right_dimensions():
    """Scaling wavelength and time by s keeps the Periods [1]; the time [s] scales with λ [m]."""
    assert periods_of(5e-15, WAVELENGTH) == pytest.approx(5e-15 * SPEED_OF_LIGHT / WAVELENGTH)
    assert periods_of(5e-9, WAVELENGTH * 1e6) == pytest.approx(periods_of(5e-15, WAVELENGTH))
    assert time_at_wavelength(5e-15, WAVELENGTH, 2 * WAVELENGTH) == pytest.approx(
        1e-14, rel=1e-12, abs=0
    )
    assert time_at_wavelength(5e-15, WAVELENGTH, WAVELENGTH) == 5e-15


def test_a_design_wavelength_outside_a_materials_range_is_rejected():
    from wave_dojo.app import BuilderItem, add_node, builder_node

    project = new_project(1800)
    lens = builder_node(BuilderItem.BICONVEX_LENS, project.scene, 1e-5, 1e-5)
    assert lens.material == LibraryMaterial(name="N-BK7")
    scene = add_node(project, lens).project.scene
    with pytest.raises(ProjectError, match="N-BK7"):
        with_design_wavelength(scene, 5e-6)
