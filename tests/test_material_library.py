"""Material Library: Sellmeier entries, their cited n_d, and n at the Design Wavelength (WP1.3,
WP3.7)."""

import math

import pytest

from wave_dojo.model import (
    MATERIAL_LIBRARY,
    MATERIAL_LIBRARY_NAMES,
    AxisEntry,
    BasicShape,
    Circle,
    CustomIndexMaterial,
    Lens,
    LibraryMaterial,
    OpticalAxis,
    Pose,
    ProjectError,
    Scene,
)
from wave_dojo.model.material_library import HELIUM_D_LINE_WAVELENGTH


def test_library_has_the_specified_entries_under_their_file_keys():
    """Glasses by rising index (N-BK7 first, it is the default), then the ones of low index."""
    assert MATERIAL_LIBRARY_NAMES == (
        "N-BK7",
        "N-ZK7",
        "N-SK16",
        "F2",
        "N-SF11",
        "S-FPL53",
        "Fused silica",
        "CaF2",
    )
    assert tuple(MATERIAL_LIBRARY) == MATERIAL_LIBRARY_NAMES


@pytest.mark.parametrize("name", MATERIAL_LIBRARY_NAMES)
def test_index_at_d_line_matches_cited_n_d_to_5_decimals(name):
    entry = MATERIAL_LIBRARY[name]
    index = entry.refractive_index(HELIUM_D_LINE_WAVELENGTH)
    assert round(index, 5) == pytest.approx(entry.published_index_d, abs=1e-12)


@pytest.mark.parametrize(
    ("name", "published_index_d"),
    [
        ("N-BK7", 1.51680),
        ("N-ZK7", 1.50847),
        ("N-SK16", 1.62041),
        ("F2", 1.62004),
        ("N-SF11", 1.78472),
        ("S-FPL53", 1.43875),
        ("Fused silica", 1.45846),
        ("CaF2", 1.43385),
    ],
)
def test_published_n_d_values_are_the_ones_from_the_sources(name, published_index_d):
    """Guards the reference values themselves, so a typo in the data can't pass the test above."""
    assert MATERIAL_LIBRARY[name].published_index_d == published_index_d


# Indices printed in the manufacturers' data sheets at other spectral lines: the formula has to
# give them too. One index alone would not notice two errors that cancel out at the d line.
T_LINE, C_LINE, E_LINE, G_LINE = 1013.98e-9, 656.2725e-9, 546.0740e-9, 435.8343e-9  # [m] in air
FURTHER_PRINTED_INDICES = {  # [m] wavelength: [-] index
    "N-ZK7": {T_LINE: 1.49876, C_LINE: 1.50592, E_LINE: 1.51045, G_LINE: 1.51869},
    "N-SK16": {T_LINE: 1.60871, C_LINE: 1.61727, E_LINE: 1.62286, G_LINE: 1.63312},
    "F2": {T_LINE: 1.60279, C_LINE: 1.61503, E_LINE: 1.62408, G_LINE: 1.64202},
    "S-FPL53": {T_LINE: 1.43346, C_LINE: 1.43733, E_LINE: 1.43985, G_LINE: 1.44442},
}


@pytest.mark.parametrize("name", FURTHER_PRINTED_INDICES)
def test_the_formula_gives_the_other_printed_indices_too(name):
    for wavelength, index in FURTHER_PRINTED_INDICES[name].items():
        computed = MATERIAL_LIBRARY[name].refractive_index(wavelength)
        assert round(computed, 5) == pytest.approx(index, abs=1e-12), f"{wavelength * 1e9:g} nm"


@pytest.mark.parametrize("name", MATERIAL_LIBRARY_NAMES)
def test_every_entry_cites_a_source(name):
    entry = MATERIAL_LIBRARY[name]
    assert len(entry.source) > 20
    assert entry.conditions


@pytest.mark.parametrize("name", MATERIAL_LIBRARY_NAMES)
def test_normal_dispersion_and_index_above_one_over_the_valid_range(name):
    """n falls with wavelength (normal dispersion) and stays >= 1 between the range limits, so the
    formula has no pole inside the range."""
    entry = MATERIAL_LIBRARY[name]
    steps = 200
    wavelengths = [
        entry.minimum_wavelength + (entry.maximum_wavelength - entry.minimum_wavelength) * i / steps
        for i in range(steps + 1)
    ]
    indices = [entry.refractive_index(wavelength) for wavelength in wavelengths]
    assert all(index > 1.0 for index in indices)
    assert all(later < earlier for earlier, later in zip(indices, indices[1:], strict=False))


def test_dense_flint_is_densest_in_the_visible():
    """N-SF11 > N-BK7 > fused silica > CaF2 at 500 nm, as for the catalogue values."""
    order = ["N-SF11", "N-BK7", "Fused silica", "CaF2"]
    indices = [MATERIAL_LIBRARY[key].refractive_index(500e-9) for key in order]
    assert indices == sorted(indices, reverse=True)


@pytest.mark.parametrize("name", MATERIAL_LIBRARY_NAMES)
def test_wavelength_outside_the_valid_range_is_rejected(name):
    entry = MATERIAL_LIBRARY[name]
    for wavelength in (entry.minimum_wavelength * 0.9, entry.maximum_wavelength * 1.1):
        with pytest.raises(ProjectError, match=name):
            entry.refractive_index(wavelength)


def test_library_material_gives_its_entry_index():
    material = LibraryMaterial(name="N-BK7")
    assert material.refractive_index_at(633e-9) == MATERIAL_LIBRARY["N-BK7"].refractive_index(
        633e-9
    )


def test_custom_index_material_ignores_the_wavelength():
    material = CustomIndexMaterial(refractive_index=2.4)
    assert material.refractive_index_at(400e-9) == 2.4
    assert material.refractive_index_at(10e-6) == 2.4


def test_wavelength_must_be_a_positive_number():
    for wavelength in (0.0, -500e-9, math.nan, math.inf):
        with pytest.raises(ProjectError):
            MATERIAL_LIBRARY["N-BK7"].refractive_index(wavelength)


# ============================================
# A Scene rejects a Design Wavelength outside the range of a Material it uses
# ============================================


def make_scene(design_wavelength, optical_elements):
    return Scene(
        width=20e-6,
        height=10e-6,
        cell_size=25e-9,
        design_wavelength=design_wavelength,
        optical_elements=optical_elements,
    )


def make_lens(material_name, pose=None):
    return Lens(
        pose=pose,
        radius_1=10e-6,
        radius_2=math.inf,
        centre_thickness=2e-6,
        clear_aperture=6e-6,
        material=LibraryMaterial(name=material_name),
    )


def test_scene_rejects_design_wavelength_outside_a_used_material_range():
    lens = make_lens("N-SF11", Pose(x=5e-6, y=5e-6))
    with pytest.raises(ProjectError, match=r"N-SF11.*0\.37.*2\.5"):
        make_scene(350e-9, [lens])


def test_scene_checks_materials_on_an_optical_axis_and_basic_shapes():
    axis = OpticalAxis(
        pose=Pose(x=1e-6, y=5e-6), entries=[AxisEntry(gap=1e-6, element=make_lens("CaF2"))]
    )
    with pytest.raises(ProjectError, match="CaF2"):
        make_scene(12e-6, [axis])
    blob = BasicShape(
        pose=Pose(x=5e-6, y=5e-6),
        geometry=Circle(radius=1e-6),
        material=LibraryMaterial(name="Fused silica"),
    )
    with pytest.raises(ProjectError, match="Fused silica"):
        make_scene(5e-6, [blob])


def test_scene_ignores_ranges_of_unused_materials():
    """N-BK7 is valid to 2.5 µm. A Scene at 5 µm with only CaF2 (valid to 9.7 µm) is fine."""
    scene = make_scene(5e-6, [make_lens("CaF2", Pose(x=5e-6, y=5e-6))])
    assert scene.design_wavelength == 5e-6
