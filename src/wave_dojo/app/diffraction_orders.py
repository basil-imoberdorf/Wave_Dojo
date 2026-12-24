"""Where a Diffraction grating sends light: the angles of its orders, and rays that show them
(SPEC §6). Without Qt.

Light that arrives along the grating's own x axis leaves in the directions sin θ = m λ/d, with the
order m, the wavelength λ and the spacing d, both in m. θ counts from that axis, counter-clockwise,
so a positive order goes toward local +y. Only orders with |m| λ < d exist. The slits, the thickness
and the Material decide how bright an order is, but not where it goes.

**Rays** go from the middle of the grating to the border of the Scene, for every wavelength in use,
in the colour of its light. Order 0 goes straight on for all of them, so it is a single ray in the
colour of all together. They are drawn behind the grating for every Material, and in front of it for
reflective bars, which send the same orders back. They ignore everything else in the Scene, also the
direction from which the light really comes, and that it bends in glass.

A coarse grating has many orders, close together. More than ``MOST_ORDERS`` on each side are neither
listed nor drawn.
"""

import math
from dataclasses import dataclass

from wave_dojo.app.edits import ListedNode, NodeGroup, NodePath, display_name
from wave_dojo.app.light_colours import light_colour, mixed_colour
from wave_dojo.app.number_text import short_text, wavelengths_text
from wave_dojo.app.wavelength_runs import sources_by_wavelength
from wave_dojo.model import BasicShape, DiffractionGrating, MaterialKind, OpticalAxis, Scene

MOST_ORDERS = 10  # [-] on each side of order 0

type Point = tuple[float, float]  # [m]


def highest_order(spacing: float, wavelength: float) -> int:
    """The largest m [-] with m λ < d, for a spacing d and a wavelength λ in m. 0: there is only the
    light that goes straight on."""
    return math.ceil(spacing / wavelength) - 1


def order_angle(order: int, spacing: float, wavelength: float) -> float:
    """The angle θ [rad] of an order that exists: sin θ = m λ/d, both in m."""
    return math.asin(order * wavelength / spacing)


def order_text(order: int) -> str:
    """The number of an order for the user: "+1", "0" or "−1"."""
    return f"{order:+d}".replace("-", "\N{MINUS SIGN}") if order else "0"


def angle_text(angle: float) -> str:
    """An angle [rad] for the user: "43.4°", "−43.4°", "0°"."""
    return f"{short_text(round(math.degrees(angle), 1))}°"


@dataclass(frozen=True, kw_only=True)
class OrderRay:
    """The way of one order from the middle of its grating to the border of the Scene."""

    path: NodePath  # of the grating
    owner: str  # its name
    order: int  # [-] m
    angle: float  # [rad] θ, from the grating's axis
    wavelengths: tuple[float, ...]  # [m] in vacuum: one, or all in use for order 0
    colour: str  # "#rrggbb" of this light
    is_reflected: bool  # it goes back to where the light came from
    start: Point
    end: Point

    @property
    def text(self) -> str:
        """What it means, for the user."""
        way = "is sent back" if self.is_reflected else "goes on"
        return (
            f"Order {order_text(self.order)} of {self.owner}: light of "
            f"{wavelengths_text(self.wavelengths)} that arrives along its axis {way} at "
            f"{angle_text(self.angle)} to the axis."
        )


def _border_distance(scene: Scene, start: Point, direction: Point) -> float | None:
    """How far [m] a ray goes until it leaves the Scene for good. None: it never is inside."""
    enters, leaves = 0.0, math.inf  # [m]
    for place, component, size in zip(start, direction, (scene.width, scene.height), strict=True):
        if abs(component) < 1e-12:  # along these borders
            if not 0.0 <= place <= size:
                return None
            continue
        crossings = sorted((-place / component, (size - place) / component))  # [m]
        enters, leaves = max(enters, crossings[0]), min(leaves, crossings[1])
    return leaves if enters < leaves else None


def order_rays(node: ListedNode, path: NodePath, scene: Scene) -> tuple[OrderRay, ...]:
    """The rays of a node, which needn't be in the Scene but has a Pose. Empty for everything that
    isn't a Diffraction grating, and for one that is Switched off."""
    if not isinstance(node, BasicShape) or not isinstance(node.geometry, DiffractionGrating):
        return ()
    if not node.enabled:
        return ()
    spacing = node.geometry.spacing  # [m]
    colours = {
        wavelength: light_colour(scene, wavelength) for wavelength in sources_by_wavelength(scene)
    }
    lights = [(0, tuple(colours), mixed_colour(colours.values()))]  # (order, wavelengths, colour)
    for wavelength, colour in colours.items():
        highest = min(highest_order(spacing, wavelength), MOST_ORDERS)
        lights += [
            (order, (wavelength,), colour) for order in range(-highest, highest + 1) if order
        ]
    lights.sort(key=lambda light: light[0])
    start = node.pose.x, node.pose.y  # [m]
    rays = []
    for is_reflected in (False, True)[: 1 + (node.material.kind is MaterialKind.REFLECTIVE)]:
        for order, wavelengths, colour in lights:
            angle = order_angle(order, spacing, wavelengths[0])  # [rad]
            direction = node.pose.angle + (math.pi - angle if is_reflected else angle)  # [rad]
            along = math.cos(direction), math.sin(direction)  # [-]
            distance = _border_distance(scene, start, along)  # [m]
            if distance is None:
                continue
            rays.append(
                OrderRay(
                    path=path,
                    owner=display_name(node),
                    order=order,
                    angle=angle,
                    wavelengths=wavelengths,
                    colour=colour,
                    is_reflected=is_reflected,
                    start=start,
                    end=(start[0] + distance * along[0], start[1] + distance * along[1]),
                )
            )
    return tuple(rays)


def selected_order_rays(scene: Scene, selection: NodePath | None) -> tuple[OrderRay, ...]:
    """The rays of the selected node, if it is a Diffraction grating, also on an Optical Axis."""
    if selection is None or selection.group is not NodeGroup.OPTICAL_ELEMENTS:
        return ()
    node = scene.optical_elements[selection.index]
    if selection.is_attached:
        node = node.placed_elements()[selection.attached_index]
    return () if isinstance(node, OpticalAxis) else order_rays(node, selection, scene)
