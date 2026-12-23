"""Material Library: Sellmeier entries, their cited n_d, and n at the Design Wavelength (WP1.3,
WP3.7)."""

import math
from dataclasses import replace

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
    PointSource,
    Pose,
    ProjectError,
    Scene,
    Source,
    WavePacket,
)
from wave_dojo.model.material_library import (
    HELIUM_D_LINE_WAVELENGTH,
    HYDROGEN_C_LINE_WAVELENGTH,
    HYDROGEN_F_LINE_WAVELENGTH,
)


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


def test_custom_index_material_ignores_the_wavelength_without_an_abbe_number():
    material = CustomIndexMaterial(refractive_index=2.4)
    assert material.abbe_number is None
    for design_wavelength in (400e-9, 10e-6):
        assert material.refractive_index_at(design_wavelength) == 2.4
        assert material.refractive_index_at(design_wavelength, 633e-9) == 2.4
    assert material.has_data_at(1e-9) and material.has_data_at(1.0)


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


# ============================================
# n at any wavelength, and the Abbe number (WP4.3)
# ============================================


@pytest.mark.parametrize(
    ("name", "printed", "tolerance"),
    [
        ("N-BK7", 64.17, 0.005),  # data sheets of SCHOTT
        ("N-SF11", 25.68, 0.005),
        ("N-ZK7", 61.2, 0.06),  # glass codes, rounded to 0.1: 508612, 620603, 620364, 439950
        ("N-SK16", 60.3, 0.06),
        ("F2", 36.4, 0.06),
        ("S-FPL53", 95.0, 0.06),
    ],
)
def test_the_abbe_numbers_are_the_printed_ones(name, printed, tolerance):
    assert MATERIAL_LIBRARY[name].abbe_number == pytest.approx(printed, abs=tolerance)
    assert LibraryMaterial(name=name).abbe_number == MATERIAL_LIBRARY[name].abbe_number


def test_a_library_material_has_n_at_the_nearest_end_outside_its_range():
    entry, material = MATERIAL_LIBRARY["N-SF11"], LibraryMaterial(name="N-SF11")
    design = 550e-9  # [m]
    assert material.refractive_index_at(design, 467e-9) == entry.refractive_index(467e-9)
    assert material.refractive_index_at(design, design) == material.refractive_index_at(design)
    for wavelength, end in ((150e-9, 0.37e-6), (0.3699e-6, 0.37e-6), (3e-6, 2.5e-6)):
        assert material.refractive_index_at(design, wavelength) == entry.refractive_index(end)
        assert not material.has_data_at(wavelength) and material.has_data_at(end)
    # the Design Wavelength has no such excuse
    for arguments in ((0.3e-6,), (0.3e-6, 0.5e-6)):
        with pytest.raises(ProjectError, match="N-SF11"):
            material.refractive_index_at(*arguments)


def test_a_custom_index_with_an_abbe_number_follows_the_formula():
    """By hand, for n_D = 1.7 at 550 nm and V = 10, with wavelengths in µm:
    1/λ_F² − 1/λ_C² = 4.231463 − 2.321850 = 1.909613 µm⁻², so B = 0.7 / 19.09613 = 0.0366566 µm².
    At 467 nm, 1/λ² − 1/λ_D² = 4.585272 − 3.305785 = 1.279487 µm⁻², so n = 1.7 + 0.0469016."""
    glass = CustomIndexMaterial(refractive_index=1.7, abbe_number=10)
    design = 550e-9  # [m]
    assert glass.refractive_index_at(design) == glass.refractive_index_at(design, design) == 1.7
    assert glass.refractive_index_at(design, 467e-9) == pytest.approx(1.7469016, abs=1e-6)
    assert glass.refractive_index_at(design, 630e-9) < 1.7 < glass.refractive_index_at(design, 1e-7)
    assert glass.has_data_at(1e-7)
    for abbe_number in (5.0, 64.17):
        glass = CustomIndexMaterial(refractive_index=1.7, abbe_number=abbe_number)
        blue, red = (
            glass.refractive_index_at(design, line)
            for line in (HYDROGEN_F_LINE_WAVELENGTH, HYDROGEN_C_LINE_WAVELENGTH)
        )
        assert (1.7 - 1) / (blue - red) == pytest.approx(abbe_number, rel=1e-9)


def test_a_custom_glass_with_the_numbers_of_a_real_one_is_close_to_it():
    """Between 450 and 650 nm within 0.00015, while n of N-BK7 changes by 0.0108 there."""
    glass = MATERIAL_LIBRARY["N-BK7"]
    design = 550e-9  # [m]
    custom = CustomIndexMaterial(
        refractive_index=glass.refractive_index(design), abbe_number=glass.abbe_number
    )
    for wavelength in (450e-9, 500e-9, 600e-9, 650e-9):
        difference = custom.refractive_index_at(design, wavelength) - glass.refractive_index(
            wavelength
        )
        assert abs(difference) < 1.5e-4


@pytest.mark.parametrize("abbe_number", [0.0, -30.0, 0.99, math.nan, math.inf, "10", True])
def test_an_impossible_abbe_number_is_rejected(abbe_number):
    with pytest.raises(ProjectError, match="abbe_number must be"):
        CustomIndexMaterial(refractive_index=1.5, abbe_number=abbe_number)


def test_a_scene_rejects_an_abbe_number_that_takes_n_below_one():
    """At V = 1, n(λ) = 1.5 + 0.2618 µm² (1/λ² − 3.3058 µm⁻²), which is 1 at 0.845 µm."""

    def scene(abbe_number, *wavelengths, enabled=True):
        disc = BasicShape(
            pose=Pose(x=5e-6, y=5e-6),
            geometry=Circle(radius=1e-6),
            material=CustomIndexMaterial(refractive_index=1.5, abbe_number=abbe_number),
            enabled=enabled,
        )
        sources = [
            Source(
                pose=Pose(x=1e-6, y=5e-6),
                amplitude=1.0,
                shape=PointSource(),
                time_signal=WavePacket(),
                wavelength=wavelength,
                enabled=enabled,
            )
            for wavelength in wavelengths
        ]
        return replace(make_scene(550e-9, [disc]), sources=sources)

    assert scene(1.0).optical_elements  # only the Design Wavelength is in use
    assert scene(1.0, 0.84e-6, 0.4e-6) and scene(None, 5e-6) and scene(30.0, 5e-6)
    for enabled in (True, False):  # switching it on must always be possible
        with pytest.raises(ProjectError, match=r"Abbe number .*Optical Element 0.*at 8\.5e-07 m"):
            scene(1.0, None, 0.85e-6, enabled=enabled)


def test_absurd_wavelengths_are_an_error_and_no_crash():
    disc = BasicShape(
        pose=Pose(x=5e-6, y=5e-6),
        geometry=Circle(radius=1e-6),
        material=CustomIndexMaterial(refractive_index=1.5, abbe_number=1.0),
    )
    source = Source(
        pose=Pose(x=1e-6, y=5e-6),
        amplitude=1.0,
        shape=PointSource(),
        time_signal=WavePacket(),
        wavelength=1e-300,
    )
    with pytest.raises(ProjectError, match="Abbe number"):
        replace(make_scene(550e-9, [disc]), sources=[source])
