"""Dragging the Edges of the Scene, without Qt (WP3.17): where an Edge or a corner is taken, and
what a drag makes of the size. The rule for the size and the nodes is tested in ``test_app_edits``.
"""

from dataclasses import replace

import numpy as np
import pytest
from gui_mouse import project_with_nodes

from wave_dojo.app import SCENE_PATH, EdgeDrag, MovedEdges, edge_outlines, edges_at
from wave_dojo.app.edge_dragging import CORNER_REACH, EDGE_REACH

PIXEL = 0.1e-6  # [m] per logical pixel: the Scene is 990 × 330 px on the screen


@pytest.fixture
def project():
    """99 × 33 µm with a Line Source at 10 µm, a Lens at 30 µm and a circle at 60 µm."""
    return project_with_nodes()


@pytest.mark.parametrize(
    ("x", "y", "expected"),  # x, y: [px] from the bottom left corner
    [
        (0, 165, (-1, 0)),
        (990, 165, (1, 0)),
        (400, 0, (0, -1)),
        (400, 330, (0, 1)),
        (EDGE_REACH - 0.1, 165, (-1, 0)),
        (-EDGE_REACH + 0.1, 165, (-1, 0)),
        (EDGE_REACH + 0.1, 165, None),
        (-EDGE_REACH - 0.1, 165, None),
        (400, 165, None),
        (0, 0, (-1, -1)),
        (CORNER_REACH - 0.1, 0, (-1, -1)),  # along the bottom Edge, near its end
        (CORNER_REACH + 0.1, 0, (0, -1)),
        (0, CORNER_REACH - 0.1, (-1, -1)),
        (CORNER_REACH - 0.1, CORNER_REACH - 0.1, None),  # inside the corner, at neither Edge
        (990, 330, (1, 1)),
        (993, 333, (1, 1)),
        (0, 330, (-1, 1)),
        (990, 0, (1, -1)),
        (997, 165, None),
        (400, -7, None),
        (-20, 0, None),  # in line with the bottom Edge, but beyond its end
    ],
)
def test_where_edges_and_corners_are_taken(project, x, y, expected):
    found = edges_at(project.scene, x * PIXEL, y * PIXEL, PIXEL)
    assert found == (None if expected is None else MovedEdges(*expected))


def test_a_scene_that_is_tiny_on_the_screen_can_be_made_larger_again(project):
    """The nearer of two Edges counts, and in the middle the right or the top one."""
    scene = replace(project.scene, width=4 * PIXEL, height=4 * PIXEL)
    for x, expected in ((0, -1), (1, -1), (2, 1), (4, 1), (8, 1), (-4, -1)):
        assert edges_at(scene, x * PIXEL, 2 * PIXEL, PIXEL).x == expected
    # the middle of an Edge is free as soon as the zones of the corners leave room
    scene = replace(project.scene, width=30 * PIXEL, height=30 * PIXEL)
    assert edges_at(scene, 30 * PIXEL, 15 * PIXEL, PIXEL) == MovedEdges(1, 0)


def test_a_drag_starts_where_the_mouse_was_pressed(project):
    """4 px beside the Edge: it doesn't jump to the cursor."""
    drag = EdgeDrag(project, MovedEdges(1, 0), 99.4e-6, 10e-6)
    assert drag.edit(drag.placed_at(99.4e-6, 20e-6)).project == project
    size = drag.placed_at(109.4e-6, 20e-6)
    assert (size.width, size.height) == pytest.approx((109e-6, 33e-6), abs=1e-18)
    assert size.text == "Scene 109 × 33 µm"


def test_the_text_and_the_limit(project):
    drag = EdgeDrag(project, MovedEdges(1, 1), 99e-6, 33e-6)
    assert drag.placed_at(109.26e-6, 30.04e-6).text == "Scene 109.3 × 30 µm"
    assert drag.placed_at(109.26e-6, 30.04e-6, exact=True).text == "Scene 109.26 × 30.04 µm"
    assert drag.placed_at(-1.0, 33e-6).text == "Scene 0.1 × 33 µm (limit)"


def test_a_drag_keeps_the_selection(project):
    for selection in (None, SCENE_PATH):
        drag = EdgeDrag(project, MovedEdges(1, 0), 99e-6, 0.0, selection=selection)
        assert drag.edit(drag.placed_at(1e-4, 0.0)).selection == selection


@pytest.mark.parametrize("edges", [MovedEdges(1, 0), MovedEdges(-1, -1)])
def test_the_outlines_are_in_the_coordinates_of_the_scene_as_it_was(project, edges):
    drag = EdgeDrag(project, edges, 0.0, 0.0)
    size = drag.placed_at(edges.x * 11e-6, edges.y * 5.5e-6)
    lines = [
        line.points for outline in drag.outlines(drag.edit(size), PIXEL) for line in outline.lines
    ]
    assert len(lines) == len([line for one in edge_outlines(project.scene) for line in one.lines])
    points = np.concatenate(lines)
    left, bottom = (-11e-6, -5.5e-6) if edges.x < 0 else (0.0, 0.0)
    right, top = (99e-6 if edges.x < 0 else 110e-6), 33e-6
    assert points.min(axis=0) == pytest.approx((left, bottom), abs=1e-12)
    assert points.max(axis=0) == pytest.approx((right, top), abs=1e-12)


def test_with_scaled_positions_the_nodes_are_shown_where_they_go(project):
    for scaled in (False, True):
        drag = EdgeDrag(project, MovedEdges(1, 0), 99e-6, 0.0, scale_positions=scaled)
        outlines = drag.outlines(drag.edit(drag.placed_at(198e-6, 0.0)), PIXEL)
        assert (len(outlines) > len(edge_outlines(project.scene))) is scaled
