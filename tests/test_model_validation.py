"""Impossible states are rejected with clear messages when model objects are built (WP1.2)."""

import math
from dataclasses import replace

import pytest

from wave_dojo.model import (
    AbsorbingMaterial,
    AxisEntry,
    BasicShape,
    Circle,
    ContinuousWave,
    CurvedMirror,
    CustomIndexMaterial,
    DiffractionGrating,
    DisplaySettings,
    EdgeKind,
    Edges,
    Ellipse,
    GaussianBeam,
    Lens,
    LibraryMaterial,
    LineSource,
    OpticalAxis,
    PointSource,
    Polygon,
    Pose,
    Probe,
    ProjectError,
    Pulse,
    Rectangle,
    ReflectiveMaterial,
    Scene,
    SimulationSettings,
    Source,
)

GLASS = CustomIndexMaterial(refractive_index=1.5)


def make_scene(**overrides):
    arguments = dict(width=20e-6, height=10e-6, cell_size=25e-9, design_wavelength=500e-9)
    arguments.update(overrides)
    return Scene(**arguments)


def make_lens(**overrides):
    arguments = dict(
        pose=Pose(5e-6, 5e-6),
        radius_1=10e-6,
        radius_2=-10e-6,
        centre_thickness=2e-6,
        clear_aperture=6e-6,
        material=GLASS,
    )
    arguments.update(overrides)
    return Lens(**arguments)


# ============================================
# Edges: a periodic axis has no per-Edge setting
# ============================================


def test_periodic_axis_with_edge_setting_is_rejected():
    with pytest.raises(ProjectError, match=r"Edges\.left.*x axis is periodic"):
        Edges(
            periodic_x=True,
            left=EdgeKind.ABSORBING,
            right=None,
            bottom=EdgeKind.REFLECTIVE,
            top=EdgeKind.REFLECTIVE,
        )


def test_periodic_y_axis_with_edge_setting_is_rejected():
    with pytest.raises(ProjectError, match=r"Edges\.top.*y axis is periodic"):
        Edges(
            periodic_y=True,
            left=EdgeKind.ABSORBING,
            right=EdgeKind.ABSORBING,
            top=EdgeKind.REFLECTIVE,
        )


def test_non_periodic_axis_needs_every_edge_setting():
    with pytest.raises(ProjectError, match=r"Edges\.right.*not periodic"):
        Edges(left=EdgeKind.ABSORBING, bottom=EdgeKind.ABSORBING, top=EdgeKind.ABSORBING)


def test_valid_edges_are_accepted():
    edges = Edges(periodic_x=True, bottom="reflective", top=EdgeKind.ABSORBING)
    assert edges.bottom is EdgeKind.REFLECTIVE
    assert Edges.uniform(EdgeKind.ABSORBING).right is EdgeKind.ABSORBING


def test_unknown_edge_kind_is_rejected():
    with pytest.raises(ProjectError, match=r"Edges\.left.*'sticky'"):
        Edges(left="sticky", right="absorbing", bottom="absorbing", top="absorbing")


# ============================================
# Negative or zero sizes
# ============================================


@pytest.mark.parametrize("field_name", ["width", "height", "cell_size", "design_wavelength"])
def test_scene_negative_size_is_rejected(field_name):
    with pytest.raises(ProjectError, match=rf"Scene\.{field_name} must be > 0"):
        make_scene(**{field_name: -1e-6})


def test_scene_smaller_than_one_cell_is_rejected():
    with pytest.raises(ProjectError, match="at least one cell"):
        make_scene(width=10e-9)


@pytest.mark.parametrize("field_name", ["centre_thickness", "clear_aperture"])
def test_lens_negative_size_is_rejected(field_name):
    with pytest.raises(ProjectError, match=rf"Lens\.{field_name} must be > 0"):
        make_lens(**{field_name: -1e-6})


@pytest.mark.parametrize(
    "build",
    [
        lambda: Rectangle(width=-1e-6, height=1e-6),
        lambda: Circle(radius=0.0),
        lambda: Ellipse(semi_axis_x=1e-6, semi_axis_y=-1e-6),
        lambda: make_grating(spacing=0.0),
        lambda: make_grating(slit_width=-1e-6),
        lambda: make_grating(thickness=0.0),
        lambda: LineSource(length=-1e-6),
        lambda: GaussianBeam(waist=0.0),
        lambda: Probe(pose=Pose(), length=-1e-6),
        lambda: CurvedMirror(pose=Pose(), radius=-20e-6, clear_aperture=5e-6, thickness=-1e-6),
        lambda: ContinuousWave(ramp_time=-1e-15),
        lambda: Pulse(envelope_width=0.0),
        lambda: AxisEntry(gap=-1e-6, element=make_lens(pose=None)),
        lambda: SimulationSettings(duration=-1e-12),
        lambda: AbsorbingMaterial(damping=-1e12),
        lambda: DisplaySettings(gain=0.0),
    ],
)
def test_negative_or_zero_sizes_are_rejected(build):
    with pytest.raises(ProjectError, match="must be"):
        build()


def test_non_finite_values_are_rejected():
    with pytest.raises(ProjectError, match=r"Pose\.x must be a number, got NaN"):
        Pose(math.nan, 0.0)
    with pytest.raises(ProjectError, match=r"Scene\.width must be"):
        make_scene(width=math.inf)


def test_non_numbers_are_rejected():
    with pytest.raises(ProjectError, match=r"Lens\.centre_thickness must be a number"):
        make_lens(centre_thickness="2e-6")
    with pytest.raises(ProjectError, match=r"Pose\.angle must be a number"):
        Pose(0.0, 0.0, True)


def test_playback_speed_outside_range_is_rejected():
    with pytest.raises(ProjectError, match="playback_speed"):
        DisplaySettings(playback_speed=30.0)


# ============================================
# Materials
# ============================================


def test_unknown_library_material_is_rejected():
    with pytest.raises(ProjectError, match=r"Unknown Material 'N-BK8'.*N-BK7"):
        LibraryMaterial(name="N-BK8")


def test_known_library_material_is_accepted():
    assert LibraryMaterial(name="N-BK7").name == "N-BK7"


def test_custom_index_below_one_is_rejected():
    # n < 1 would make waves faster than in vacuum and break the vacuum-based time step.
    with pytest.raises(ProjectError, match=r"refractive_index must be >= 1"):
        CustomIndexMaterial(refractive_index=0.9)


def test_lens_needs_a_transparent_material():
    with pytest.raises(ProjectError, match="Lens.material must be transparent"):
        make_lens(material=ReflectiveMaterial())


def test_curved_mirror_needs_a_reflective_material():
    with pytest.raises(ProjectError, match="CurvedMirror.material must be reflective"):
        CurvedMirror(
            pose=Pose(), radius=-20e-6, clear_aperture=5e-6, thickness=1e-6, material=GLASS
        )


def test_basic_shape_accepts_any_material():
    for material in (GLASS, ReflectiveMaterial(), AbsorbingMaterial(damping=1e14)):
        BasicShape(pose=Pose(), geometry=Circle(radius=1e-6), material=material)


# ============================================
# Lens and Curved Mirror geometry
# ============================================


def test_infinite_radius_means_flat_and_its_sign_is_dropped():
    lens = make_lens(radius_1=-math.inf, radius_2=-10e-6)
    assert lens.radius_1 == math.inf


def test_zero_radius_is_rejected():
    with pytest.raises(ProjectError, match=r"Lens\.radius_1 must be nonzero"):
        make_lens(radius_1=0.0)


def test_radius_smaller_than_half_aperture_is_rejected():
    with pytest.raises(ProjectError, match=r"radius_2.*half the clear_aperture"):
        make_lens(radius_2=-2e-6, clear_aperture=6e-6)


def test_lens_surfaces_crossing_inside_aperture_is_rejected():
    # Biconvex with R = 10 µm and aperture 12 µm: each sag is 2 µm, so a 2 µm centre is too thin.
    with pytest.raises(ProjectError, match="edge thickness"):
        make_lens(clear_aperture=12e-6, centre_thickness=2e-6)


def test_lens_edge_thickness():
    lens = make_lens(radius_1=10e-6, radius_2=math.inf, clear_aperture=12e-6, centre_thickness=3e-6)
    assert lens.edge_thickness == pytest.approx(1e-6, rel=1e-12)  # sag of R1 at h = 6 µm is 2 µm


def test_curved_mirror_radius_smaller_than_half_aperture_is_rejected():
    with pytest.raises(ProjectError, match="half the clear_aperture"):
        CurvedMirror(pose=Pose(), radius=-2e-6, clear_aperture=5e-6, thickness=1e-6)


@pytest.mark.parametrize("conic", [math.nan, math.inf, "0", None])
def test_a_conic_constant_is_a_finite_number(conic):
    for name in ("conic_1", "conic_2"):
        with pytest.raises(ProjectError, match=rf"Lens\.{name}"):
            make_lens(**{name: conic})
    with pytest.raises(ProjectError, match=r"CurvedMirror\.conic"):
        CurvedMirror(radius=-9e-6, clear_aperture=5e-6, thickness=1e-6, conic=conic)


def test_a_conic_surface_has_to_reach_the_rim():
    """The curve ends where (1 + K) h² = R²: a circle at R, an ellipse with K = 3 at R / 2, one with
    K = −0.75 at 2 R, and a parabola or hyperbola nowhere."""

    def mirror(radius, conic, half_aperture):
        return CurvedMirror(
            radius=radius, conic=conic, clear_aperture=2 * half_aperture, thickness=1e-6
        )

    for conic, reach in ((0.0, 1.0), (3.0, 0.5), (-0.75, 2.0)):
        for radius in (8e-6, -8e-6):
            half_aperture = reach * abs(radius)  # [m]
            assert mirror(radius, conic, half_aperture).conic == conic
            with pytest.raises(ProjectError, match=r"CurvedMirror\.radius .*half the\s+clear_aper"):
                mirror(radius, conic, half_aperture * 1.0001)
    for conic in (-1.0, -1.0001, -50.0):
        mirror(-1e-6, conic, 100e-6)
    with pytest.raises(
        ProjectError, match=r"Lens\.radius_2 .* too small for Lens\.conic_2 \(4\.0\)"
    ):
        make_lens(conic_1=4.0, conic_2=4.0, radius_1=math.inf, clear_aperture=10e-6)
    # a flat surface has no use for its conic constant, and keeps it
    assert make_lens(radius_1=math.inf, conic_1=1e6).conic_1 == 1e6


def test_the_edge_thickness_with_conic_surfaces():
    """A parabola has the sag h² / 2R, and h² = 2 R s − (1 + K) s² with K = −5, R = 5 µm, s = 1 µm
    is at h² = 14 µm²."""
    lens = make_lens(
        radius_1=9e-6,
        conic_1=-1.0,
        radius_2=-5e-6,
        conic_2=-5.0,
        clear_aperture=2 * math.sqrt(14) * 1e-6,
        centre_thickness=3e-6,
    )
    assert lens.edge_thickness == pytest.approx((3 - 14 / 18 - 1) * 1e-6, rel=1e-12)
    with pytest.raises(ProjectError, match="edge thickness"):
        replace(lens, centre_thickness=1.7e-6)


# ============================================
# Diffraction gratings
# ============================================


def make_grating(**changes) -> DiffractionGrating:
    values = dict(spacing=0.8e-6, slit_width=0.3e-6, slit_count=4, thickness=0.5e-6)
    return DiffractionGrating(**(values | changes))


def test_a_grating_ends_in_a_bar_on_both_sides():
    grating = make_grating()
    positions = grating.bar_positions()
    assert len(positions) == 5
    assert positions == pytest.approx([-1.6e-6, -0.8e-6, 0.0, 0.8e-6, 1.6e-6], abs=1e-18)
    assert grating.bar_width == pytest.approx(0.5e-6, abs=0)
    assert grating.height == pytest.approx(4 * 0.8e-6 + 0.5e-6, abs=0)  # N d + (d − slit width)
    assert grating.height == pytest.approx(positions[-1] - positions[0] + 0.5e-6, abs=0)
    assert grating.x_extent() == (-0.25e-6, 0.25e-6)


@pytest.mark.parametrize("slit_width", [0.8e-6, 0.9e-6])
def test_slits_as_wide_as_the_spacing_leave_no_bars(slit_width):
    with pytest.raises(ProjectError, match="slit_width must be less than the spacing"):
        make_grating(slit_width=slit_width)


@pytest.mark.parametrize("slit_count", [0, -3, 2.5, 2001, math.inf])
def test_the_number_of_slits_must_be_a_whole_one_within_the_limits(slit_count):
    with pytest.raises(ProjectError, match="slit_count must be a whole number from 1 to 2,000"):
        make_grating(slit_count=slit_count)


def test_a_whole_number_of_slits_is_stored_as_an_integer():
    assert type(make_grating(slit_count=5.0).slit_count) is int


# ============================================
# Polygons
# ============================================


def test_polygon_needs_three_vertices():
    with pytest.raises(ProjectError, match="at least 3 vertices"):
        Polygon(vertices=[(0.0, 0.0), (1e-6, 0.0)])


def test_collinear_polygon_is_rejected():
    with pytest.raises(ProjectError, match="zero area"):
        Polygon(vertices=[(0.0, 0.0), (1e-6, 0.0), (2e-6, 0.0)])


def test_self_intersecting_polygon_is_rejected():
    bow_tie = [(0.0, 0.0), (1e-6, 1e-6), (1e-6, 0.0), (0.0, 1e-6)]
    with pytest.raises(ProjectError, match="crosses itself"):
        Polygon(vertices=bow_tie)


def test_valid_polygon_is_stored_as_tuples():
    prism = Polygon(vertices=[[0.0, 0.0], [2e-6, 0.0], [1e-6, 1.7e-6]])
    assert prism.vertices == ((0.0, 0.0), (2e-6, 0.0), (1e-6, 1.7e-6))


# ============================================
# Poses of free and attached elements
# ============================================


def test_switched_off_is_true_or_false_and_nothing_else():
    for build in (
        lambda value: make_lens(enabled=value),
        lambda value: CurvedMirror(radius=1e-5, clear_aperture=1e-6, thickness=1e-6, enabled=value),
        lambda value: BasicShape(geometry=Circle(radius=1e-6), material=GLASS, enabled=value),
        lambda value: OpticalAxis(pose=Pose(), enabled=value),
        lambda value: Probe(pose=Pose(), length=1e-6, enabled=value),
    ):
        assert build(True).enabled and not build(False).enabled
        with pytest.raises(ProjectError, match=r"\.enabled must be True or False, got 0"):
            build(0)


def test_a_switched_off_element_must_suit_the_design_wavelength_too():
    """So that switching it on is always possible."""
    glass = LibraryMaterial(name="N-BK7")
    with pytest.raises(ProjectError, match="design_wavelength"):
        make_scene(
            design_wavelength=10e-6,
            optical_elements=[make_lens(pose=Pose(), material=glass, enabled=False)],
        )


def test_free_element_without_pose_is_rejected():
    with pytest.raises(ProjectError, match=r"optical_elements\[0\].*needs a Pose"):
        make_scene(optical_elements=[make_lens(pose=None)])


def test_attached_element_with_pose_is_rejected():
    with pytest.raises(ProjectError, match="positioned by its Gap"):
        AxisEntry(gap=1e-6, element=make_lens())


def test_optical_axes_cannot_be_nested():
    inner = OpticalAxis(pose=Pose())
    with pytest.raises(ProjectError, match="AxisEntry.element must be"):
        AxisEntry(gap=0.0, element=inner)


def test_wrong_item_type_in_scene_is_rejected():
    with pytest.raises(ProjectError, match=r"Scene\.sources\[0\] must be a Source"):
        make_scene(sources=[make_lens()])


# ============================================
# Sources
# ============================================


def test_source_with_zero_amplitude_is_rejected():
    with pytest.raises(ProjectError, match="amplitude must be nonzero"):
        Source(
            pose=Pose(), amplitude=0.0, shape=PointSource(), time_signal=Pulse(envelope_width=1e-15)
        )


def test_negative_focus_distance_is_rejected():
    with pytest.raises(ProjectError, match=r"focus_distance must be > 0"):
        GaussianBeam(waist=1e-6, focus_distance=-5e-6)


def test_gaussian_beam_length_is_four_waists():
    assert GaussianBeam(waist=1.5e-6).length == pytest.approx(6e-6)


def test_default_time_signals_scale_with_the_period():
    period = 500e-9 / 299_792_458.0  # [s]
    assert ContinuousWave.with_default_ramp(500e-9).ramp_time == pytest.approx(
        3 * period, rel=1e-12, abs=0
    )
    assert Pulse.with_default_width(500e-9).envelope_width == pytest.approx(
        2 * period, rel=1e-12, abs=0
    )


def test_negative_start_time_is_rejected():
    with pytest.raises(ProjectError, match="start_time must be >= 0"):
        Source(
            pose=Pose(),
            amplitude=1.0,
            shape=LineSource(length=5e-6),
            time_signal=Pulse(envelope_width=1e-15),
            start_time=-1e-15,
        )


# ============================================
# Probe geometry
# ============================================


def test_probe_endpoints_lie_along_local_y():
    probe = Probe(pose=Pose(1e-6, 2e-6, math.pi / 2), length=4e-6)
    (x_start, y_start), (x_end, y_end) = probe.endpoints()
    # local y points along scene -x after a 90° rotation
    assert (x_start, y_start) == pytest.approx((3e-6, 2e-6))
    assert (x_end, y_end) == pytest.approx((-1e-6, 2e-6))
