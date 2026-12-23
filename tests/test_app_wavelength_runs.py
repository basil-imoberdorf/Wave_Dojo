"""The runs of a Scene, one per wavelength in use (WP4.4a). Without a GPU."""

from dataclasses import replace

import pytest

from wave_dojo.app import indices_on_grid, wavelength_runs
from wave_dojo.model import (
    BasicShape,
    Circle,
    ContinuousWave,
    CustomIndexMaterial,
    LibraryMaterial,
    PointSource,
    Pose,
    ReflectiveMaterial,
    Scene,
    Source,
)
from wave_dojo.solver import index_on_grid

DESIGN_WAVELENGTH = 550e-9  # [m]
RED, GREEN, BLUE = 630e-9, 532e-9, 467e-9  # [m]
CELL_SIZE = BLUE / 12  # [m]
DISPERSIVE = CustomIndexMaterial(refractive_index=1.7, abbe_number=10.0)


def source(name: str, wavelength: float | None, enabled: bool = True) -> Source:
    return Source(
        name=name,
        enabled=enabled,
        pose=Pose(1e-6, 1e-6),
        amplitude=1.0,
        shape=PointSource(),
        time_signal=ContinuousWave.with_default_ramp(DESIGN_WAVELENGTH),
        wavelength=wavelength,
    )


def scene_of(*sources: Source, materials=(DISPERSIVE,)) -> Scene:
    return Scene(
        width=4e-6,
        height=4e-6,
        cell_size=CELL_SIZE,
        design_wavelength=DESIGN_WAVELENGTH,
        optical_elements=tuple(
            BasicShape(pose=Pose(2e-6, 2e-6), geometry=Circle(radius=5e-7), material=material)
            for material in materials
        ),
        sources=sources,
    )


def names(scene: Scene) -> list[tuple[float, list[str]]]:
    return [(run.wavelength, [one.name for one in run.sources]) for run in wavelength_runs(scene)]


def test_sources_of_the_same_wavelength_share_a_run():
    """Also one that follows the Design Wavelength and one that has the same as its own. The
    longest wavelength comes first, and the Sources of a run keep the order of the tree."""
    scene = scene_of(
        source("blue", BLUE),
        source("design", None),
        source("red", RED),
        source("blue too", BLUE),
        source("own 550", DESIGN_WAVELENGTH),
    )
    assert names(scene) == [
        (RED, ["red"]),
        (DESIGN_WAVELENGTH, ["design", "own 550"]),
        (BLUE, ["blue", "blue too"]),
    ]


def test_a_rounding_error_doesnt_keep_sources_from_interfering():
    rounded = 467 * 1e-9  # [m] and BLUE is 467e-9
    assert rounded > BLUE
    scene = scene_of(source("first", BLUE), source("second", rounded), source("third", BLUE))
    assert names(scene) == [(rounded, ["first", "second", "third"])]
    # but 467 and 467.001 nm are two wavelengths
    assert len(names(scene_of(source("first", BLUE), source("second", BLUE + 1e-12)))) == 2


def test_every_source_is_in_exactly_one_run_even_if_wavelengths_are_close_in_a_row():
    """The first and the third are too far apart, but each is close enough to the second."""
    row = [BLUE * (1 + step * 0.8e-9) for step in range(3)]  # [m]
    runs = names(scene_of(*(source(str(index), one) for index, one in enumerate(row))))
    assert sorted(name for _, group in runs for name in group) == ["0", "1", "2"]
    assert len(runs) == 2


def test_sources_that_are_switched_off_get_no_run():
    scene = scene_of(source("red", RED, enabled=False), source("blue", BLUE))
    assert names(scene) == [(BLUE, ["blue"])]


@pytest.mark.parametrize("sources", [(), (source("off", RED, enabled=False),)])
def test_without_a_source_there_is_one_run_at_the_design_wavelength(sources):
    scene = scene_of(*sources)
    (run,) = wavelength_runs(scene)
    assert (run.wavelength, run.sources) == (DESIGN_WAVELENGTH, ())
    assert run.refractive_indices == indices_on_grid(scene)


def test_each_run_has_the_n_of_its_light_corrected_for_the_grid():
    glass = LibraryMaterial(name="N-SF11")
    scene = scene_of(
        source("red", RED),
        source("blue", BLUE),
        materials=(
            DISPERSIVE,
            ReflectiveMaterial(),
            glass,
            CustomIndexMaterial(refractive_index=1.5),
        ),
    )
    for run in wavelength_runs(scene):
        true = [
            DISPERSIVE.refractive_index_at(DESIGN_WAVELENGTH, run.wavelength),
            1.0,
            glass.refractive_index_at(DESIGN_WAVELENGTH, run.wavelength),
            1.5,
        ]  # [-]
        assert run.refractive_indices == tuple(
            index_on_grid(index, run.wavelength, CELL_SIZE) for index in true
        )
    red, blue = wavelength_runs(scene)
    assert red.refractive_indices[0] < 1.7 < blue.refractive_indices[0]
    # the same glass, but on a grid that is finer for red
    assert red.refractive_indices[3] > blue.refractive_indices[3]


def test_a_glass_without_data_there_gets_n_at_the_end_of_its_range():
    glass = LibraryMaterial(name="N-SF11")
    ultraviolet = 200e-9  # [m]
    assert not glass.has_data_at(ultraviolet)
    scene = replace(
        scene_of(source("ultraviolet", ultraviolet), materials=(glass,)), cell_size=2e-8
    )
    (run,) = wavelength_runs(scene)
    end = glass.refractive_index_at(DESIGN_WAVELENGTH, ultraviolet)  # [-]
    assert run.refractive_indices == (index_on_grid(end, ultraviolet, 2e-8),)


def test_at_the_design_wavelength_the_indices_are_those_of_before():
    """Every bit, so a Scene with one wavelength keeps its waves."""
    scene = scene_of(source("design", None), materials=(DISPERSIVE, LibraryMaterial(name="N-BK7")))
    (run,) = wavelength_runs(scene)
    assert run.refractive_indices == indices_on_grid(scene)
    assert run.refractive_indices == tuple(
        index_on_grid(
            element.material.refractive_index_at(DESIGN_WAVELENGTH), DESIGN_WAVELENGTH, CELL_SIZE
        )
        for element in scene.optical_elements
    )
