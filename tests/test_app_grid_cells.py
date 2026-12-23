"""The grid cells under a view, without Qt (SPEC §6, *Grid cells*, WP3.15): that a Frame brings
exactly the cells of the solver's Medium, in the right place, and only on request.
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_app_simulation import room_for_five, small_project

from wave_dojo.app import (
    FrameRequest,
    Simulation,
    ViewRequest,
    cells_are_large_enough,
    indices_on_grid,
    render_frame,
    shaded_image,
)
from wave_dojo.app.grid_cells import (
    ABSORBING_COLOUR,
    ABSORBING_OPACITY,
    GLASS_COLOUR,
    GLASS_OPACITY,
    PIXELS_PER_CELL,
    REFLECTIVE_COLOURS,
    cells_in_view,
)
from wave_dojo.app.playback import draw_frame
from wave_dojo.model import (
    AbsorbingMaterial,
    BasicShape,
    CustomIndexMaterial,
    FieldColormap,
    IntensityColormap,
    Pose,
    Rectangle,
    ReflectiveMaterial,
    Scene,
)
from wave_dojo.raster import rasterize
from wave_dojo.solver import Medium, Quantity
from wave_dojo.solver.rendering import RenderedImage

CELL = 50e-9  # [m]
GLASS, MIRROR, ABSORBER = (
    CustomIndexMaterial(refractive_index=1.5),
    ReflectiveMaterial(),
    AbsorbingMaterial(damping=1e15),
)


def rectangle(x, y, width, height, material, angle=0.0):
    """An element whose middle is at (x, y), all in cells."""
    return BasicShape(
        pose=Pose(x * CELL, y * CELL, angle),
        geometry=Rectangle(width=width * CELL, height=height * CELL),
        material=material,
    )


def medium_of(*elements, width=30, height=20):
    """What the solver would load for a Scene of so many cells, with a Sponge Layer around it."""
    scene = Scene(
        width=width * CELL,
        height=height * CELL,
        cell_size=CELL,
        design_wavelength=10 * CELL,
        optical_elements=elements,
    )
    return Medium.from_rasterized(rasterize(scene), scene.design_wavelength)


def view_of(left, bottom, right, top):
    """A view rectangle [m], given in cells."""
    return tuple(value * CELL for value in (left, bottom, right, top))


# ============================================
# WHICH CELLS
# ============================================


def test_a_cell_is_where_the_rasterizer_put_it():
    """Glass covers exactly the cells x = 3 to 4 and y = 12: far from the middle, and nowhere else.
    Whoever exchanges x and y, or up and down, finds it elsewhere."""
    medium = medium_of(rectangle(4, 12.5, 2, 1, GLASS))
    cells = cells_in_view(medium, view_of(0, 0, 30, 20))
    assert cells.shape == (30, 20)
    assert (cells.left, cells.bottom) == pytest.approx((0.0, 0.0), abs=1e-6 * CELL)
    assert np.argwhere(cells.coefficient < 1.0).tolist() == [[3, 12], [4, 12]]
    # the lower-left corner of a cell, not its centre, and row 12 from the bottom
    part = cells_in_view(medium, view_of(2.5, 11.2, 5.5, 13.8))
    assert (part.left, part.bottom) == pytest.approx((2 * CELL, 11 * CELL), rel=1e-9)
    assert part.shape == (4, 3)
    assert np.argwhere(part.coefficient < 1.0).tolist() == [[1, 1], [2, 1]]
    image = shaded_image(part)
    assert PIXELS_PER_CELL == 2
    assert image.shape == (6, 8, 4)  # rows are y, row 0 the lowest
    glass = np.zeros((6, 8), dtype=bool)
    glass[2:4, 2:6] = True
    np.testing.assert_array_equal(image[..., 3] > 0, glass)


def test_the_part_is_cut_out_of_the_medium_unchanged():
    medium = medium_of(
        rectangle(8, 9, 7, 5, GLASS, 0.4),
        rectangle(20, 6, 2, 9, MIRROR, -0.3),
        rectangle(22, 14, 6, 4, ABSORBER, 0.2),
    )
    sponge = medium.origin[0] / -CELL  # [cells]
    assert sponge == pytest.approx(40)
    cells = cells_in_view(medium, view_of(4.3, 3.7, 25.1, 17.0))
    part = np.s_[44:66, 43:57]
    np.testing.assert_array_equal(cells.coefficient, medium.coefficient[part])
    np.testing.assert_array_equal(cells.damping, medium.damping[part])
    assert not np.shares_memory(cells.coefficient, medium.coefficient)  # frees the large array
    assert not np.shares_memory(cells.damping, medium.damping)


def test_the_sponge_layer_is_never_shown():
    medium = medium_of(rectangle(0, 10, 6, 4, GLASS))  # reaches over the left Edge
    cells = cells_in_view(medium, view_of(-25, -25, 60, 60))
    assert cells.shape == (30, 20) and cells.left == pytest.approx(0.0, abs=1e-6 * CELL)
    assert cells_in_view(medium, view_of(-20, 5, -1, 10)) is None
    assert cells_in_view(medium, view_of(5, 20.5, 9, 25)) is None


@pytest.mark.parametrize("width", [29.6, 30.4])
def test_a_scene_that_is_no_whole_number_of_cells_shows_those_of_its_grid(width):
    cells = cells_in_view(medium_of(width=width), view_of(-5, -5, 50, 50))
    assert cells.shape == (30, 20)


# ============================================
# THE SHADING
# ============================================


def test_the_shading_says_what_the_solver_holds():
    medium = medium_of(
        rectangle(8, 9, 7, 5, GLASS, 0.4),
        rectangle(20, 6, 2, 9, MIRROR, -0.3),
        rectangle(10, 11, 6, 4, ABSORBER, 0.2),  # partly over the glass
    )
    cells = cells_in_view(medium, view_of(0, 0, 30, 20))
    image = shaded_image(cells).astype(int)
    seen = {"vacuum": 0, "mix": 0, "reflective": 0, "absorbing": 0}
    for ix, iy in np.ndindex(cells.shape):
        coefficient = float(cells.coefficient[ix, iy])
        pixels = image[2 * iy : 2 * iy + 2, 2 * ix : 2 * ix + 2]
        glass = GLASS_OPACITY * (1.0 - coefficient)  # [-]
        if coefficient == 0.0:
            seen["reflective"] += 1
            light, dark = ((*colour, 255) for colour in REFLECTIVE_COLOURS)
            np.testing.assert_array_equal(pixels, [[light, dark], [dark, light]])
            continue
        absorbing = cells.damping[ix, iy] > 0.0
        through = 1.0 - ABSORBING_OPACITY if absorbing else 1.0  # [-]
        expected = [part * glass * through for part in (*GLASS_COLOUR, 255)]
        if absorbing:
            seen["absorbing"] += 1
            violet = (part * ABSORBING_OPACITY for part in (*ABSORBING_COLOUR, 255))
            expected = [below + above for below, above in zip(expected, violet, strict=True)]
        elif coefficient == 1.0:
            seen["vacuum"] += 1
        elif coefficient > 1 / 1.5**2 + 1e-6:
            seen["mix"] += 1
        np.testing.assert_allclose(pixels, np.broadcast_to(expected, (2, 2, 4)), atol=0.51)
    assert min(seen.values()) > 5


def test_all_sixteen_mixtures_of_a_glass_look_different():
    covered = np.arange(17, dtype=np.float32) / 16  # [-]
    coefficient = 1.0 - covered[:, np.newaxis] * (1 - 1 / 1.5**2)
    cells = SimpleNamespace(coefficient=coefficient, damping=np.zeros_like(coefficient))
    opacity = shaded_image(cells)[0, ::PIXELS_PER_CELL, 3].astype(int)
    assert opacity[0] == 0 and np.diff(opacity).min() >= 5
    assert np.ptp(np.diff(opacity)) <= 1  # proportional to how much of the cell is glass


# ============================================
# WITH THE SOLVER
# ============================================


@pytest.fixture(scope="module")
def simulation(solver_class):
    simulation = Simulation(solver_factory=solver_class, memory_limit=room_for_five)
    yield simulation
    simulation.close()


def requests(project, with_cells):
    """Both views at a deep zoom, of different heights."""
    dx = project.scene.cell_size  # [m]
    field = ViewRequest(
        Quantity.FIELD,
        (20.5 * dx, 8.5 * dx, 60.5 * dx, 28.5 * dx),
        (400, 200),
        FieldColormap.RED_BLACK_BLUE,
        (-1.0, 1.0),
        with_cells=with_cells,
    )
    intensity = replace(
        field,
        quantity=Quantity.INTENSITY,
        view=(20.5 * dx, 13.5 * dx, 60.5 * dx, 23.5 * dx),
        output_size=(400, 100),
        colormap=IntensityColormap.MAGMA,
        value_range=(0.0, 1.0),
    )
    return FrameRequest(30, (field, intensity))


def test_a_frame_brings_the_cells_that_the_solver_has_loaded(simulation):
    """And these are what the rasterizer gave, cell by cell. The right Edge is reflective: its
    outermost cells are, too."""
    project = small_project(60)
    simulation.precompute(project)
    frame = render_frame(simulation, requests(project, with_cells=True))
    medium = simulation.solver.medium
    rasterized = rasterize(project.scene, refractive_indices=indices_on_grid(project.scene))
    left, bottom = (round(-start / medium.cell_size) for start in medium.origin)  # [cells]
    assert left == bottom == 40
    for quantity, rows in ((Quantity.FIELD, (8, 29)), (Quantity.INTENSITY, (13, 24))):
        cells = frame.cells[quantity]
        part = np.s_[left + 20 : left + 60, bottom + rows[0] : bottom + rows[1]]
        for source in (medium, rasterized):
            np.testing.assert_array_equal(cells.coefficient, source.coefficient[part])
            np.testing.assert_array_equal(cells.damping, source.damping[part])
        assert (cells.coefficient[-1] == 0.0).all() and (cells.coefficient[-2] == 1.0).any()


def test_without_the_switch_nobody_asks_for_the_cells(simulation, monkeypatch):
    """Switched off, it costs nothing: the Medium isn't even looked at, and the Frame is the same
    as before."""
    project = small_project(60)
    simulation.precompute(project)
    with_cells = render_frame(simulation, requests(project, with_cells=True))

    def fail(*arguments):
        raise AssertionError("the cells were asked for")

    monkeypatch.setattr("wave_dojo.app.playback.cells_in_view", fail)
    frame = render_frame(simulation, requests(project, with_cells=False))
    assert frame.cells == {}
    for image, other in zip(frame.images, with_cells.images, strict=True):
        np.testing.assert_array_equal(image.pixels, other.pixels)  # and it changes no wave
    # a solver without a Medium to look at
    image = RenderedImage(np.zeros((1, 1, 4), np.uint8), (0.0, 1.0))
    blind = SimpleNamespace(render=lambda *arguments: image)
    assert draw_frame(blind, requests(project, with_cells=False)).cells == {}


def test_cells_show_from_eight_pixels_on():
    assert cells_are_large_enough(CELL, CELL / 8)
    assert not cells_are_large_enough(CELL, CELL / 7.99)
