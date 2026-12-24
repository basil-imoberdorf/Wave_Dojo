"""All Lenses in a run on an Optical Axis taken together, by ray matrices (SPEC §6, *Focal points*).

**The matrix.** For rays close to the axis (paraxial), a ray is its height y [m] and its angle θ
[rad], and everything it passes is a 2 × 2 matrix. With n θ instead of θ, all of them have the
determinant 1, and a flat surface changes nothing:

    a surface of radius R from index n₁ to n₂:   [[1, 0], [−(n₂ − n₁) / R, 1]]
    a way d in a medium of index n:              [[1, d / n], [0, 1]]

Multiplied from the front vertex of the first Lens to the rear vertex of the last one, both in
vacuum, they give y' = A y + B θ and θ' = C y + D θ. So

- parallel light (θ = 0) leaves at the angle C y, which makes the focal length f = −1/C,
- it meets the axis −A/C = A f behind the last vertex,
- light that leaves parallel to the axis comes from D f before the first vertex, which is where
  light from the other side is focused.

Conic constants don't matter: close to its vertex every surface is like a circle. For a single Lens
all three are the values of ``focal_points.py``.

**Afocal.** Two groups of Lenses at the right distance make a telescope or a beam expander: C = 0,
and parallel light leaves parallel. All its angles are then D times as large as before, and the beam
is A = 1/D times as wide. With rounded Gaps, C is never exactly 0. ``LensSystem.is_afocal`` says
whether it is close enough, by two conditions:

- **Diffraction hides the focus.** The outgoing beam has the half width a, and its focus is at least
  2 a²/λ away. Then its waves are bent by at most a²/(2 · 2 a²/λ) = λ/4 from the axis to the rim,
  which is Rayleigh's limit for a sharp image, and on its way there diffraction alone widens the
  beam by about its own width. a belongs to the widest parallel beam that passes the clear
  apertures of all surfaces.
- **There is one magnification.** Not exactly afocal, angles are D times as large and beams 1/A
  times as narrow. A D may differ from 1 by at most ``MAGNIFICATION_TOLERANCE``. The first
  condition alone would accept the telescope of WP3.7 with a Gap that is wrong by a third, where
  A and D don't even have the same sign any more. It would also be deceived by a beam that is
  focused right on the last surface, where a is 0.

A single Lens isn't called afocal, however weak it is, unless it has no power at all: it shows the
same values as in its own panel. The same holds for Lenses that are cemented to one
(``group_count``), which is no telescope either.

**Any run of Lenses.** ``lens_system`` takes the elements of an axis from one index to another. What
is Switched off is empty space. Snapping (WP3.13) compares the focal points of the run in front of a
Gap with those of the run behind it.
"""

import math
from dataclasses import dataclass

from wave_dojo.model import Lens, OpticalAxis

WEAKEST_POWER = 1e-9  # [-] clear aperture / focal length: anything weaker has no focus
MAGNIFICATION_TOLERANCE = 0.1  # [-] how far A D may be from 1


@dataclass(frozen=True, kw_only=True)
class LensSystem:
    """Some Lenses on an Optical Axis, and what they do together to rays close to it."""

    lens_count: int  # [-]
    group_count: int  # [-] the same, but cemented ones count as one Lens
    a: float  # [-] A of the module docstring
    b: float  # [m]
    c: float  # [1/m]
    d: float  # [-]
    front_vertex: float  # [m] of the first Lens, along the axis from its origin
    rear_vertex: float  # [m] of the last one
    beam_half_width: float  # [m] of the widest parallel beam from the front that passes all Lenses
    wavelength: float  # [m] the Design Wavelength

    @property
    def has_power(self) -> bool:
        """Whether there is a focal length at all."""
        return abs(self.c) * 2 * self.beam_half_width >= WEAKEST_POWER

    @property
    def focal_length(self) -> float:
        """[m], negative if parallel light diverges. Infinite without any power."""
        return -1 / self.c if self.has_power else math.inf

    @property
    def distance_behind(self) -> float:
        """How far behind the last vertex light from the front is focused [m]. Negative: virtual."""
        return self.a * self.focal_length

    @property
    def distance_before(self) -> float:
        """How far before the first vertex light from the rear is focused [m]."""
        return self.d * self.focal_length

    @property
    def magnification(self) -> float:
        """How many times larger the angles are behind the Lenses, if they are afocal [-]. Negative:
        the image is upside down. The beam is this many times narrower."""
        return self.d

    @property
    def is_afocal(self) -> bool:
        """Whether parallel light leaves parallel, for all that waves can tell."""
        if not self.has_power:
            return True
        if self.group_count == 1 or not abs(self.a * self.d - 1) <= MAGNIFICATION_TOLERANCE:
            return False
        outgoing = self.a * self.beam_half_width  # [m] half width
        return abs(self.distance_behind) >= 2 * outgoing * outgoing / self.wavelength


def other_elements(axis: OpticalAxis, first: int = 0, end: int | None = None) -> tuple[int, ...]:
    """The indices of what is on and isn't a Lens, among the elements from ``first`` up to, but
    without, ``end``. ``lens_system`` can't take it into account."""
    return tuple(
        index
        for index, element in list(enumerate(axis.placed_elements()))[first:end]
        if element.enabled and not isinstance(element, Lens)
    )


def lens_system(
    axis: OpticalAxis,
    wavelength: float,
    first: int = 0,
    end: int | None = None,
    light: float | None = None,
) -> LensSystem | None:
    """All Lenses together that are on, among some neighbours on an Optical Axis.

    Args:
        axis: the Optical Axis.
        wavelength: the Design Wavelength [m].
        first, end: the elements that count, from ``first`` up to, but without, ``end``. Default:
            all.
        light: the vacuum wavelength [m] of the light, if it isn't the Design Wavelength. It only
            decides the refractive indices.

    Returns:
        None if no Lens is on there, or if something else than a Lens is.
    """
    if other_elements(axis, first, end):
        return None
    a, b, c, d = 1.0, 0.0, 0.0, 1.0
    front_vertex = rear_vertex = None  # [m]
    beam_half_width = math.inf  # [m]
    lens_count = cemented_count = 0
    cemented = axis.cemented_indices(wavelength)
    placed = zip(axis.placed_elements(), axis.vertices(), strict=True)
    for index, (element, (front_place, rear_place)) in list(enumerate(placed))[first:end]:
        # both places are in m along the axis
        if not element.enabled:
            continue
        if lens_count:
            cemented_count += index - 1 in cemented
            way = front_place - rear_vertex  # [m] in vacuum
            a, b = a + way * c, b + way * d
        else:
            front_vertex = front_place
        refractive_index = element.material.refractive_index_at(wavelength, light)  # [-]
        for radius, step, way in (
            (element.radius_1, refractive_index - 1, element.centre_thickness / refractive_index),
            (element.radius_2, 1 - refractive_index, 0.0),
        ):
            if a != 0.0:  # a ray that arrives parallel at the height y is at A y here
                beam_half_width = min(beam_half_width, element.clear_aperture / 2 / abs(a))
            power = step / radius  # [1/m] of the surface
            c, d = c - power * a, d - power * b
            a, b = a + way * c, b + way * d
        rear_vertex = rear_place
        lens_count += 1
    if not lens_count:
        return None
    return LensSystem(
        lens_count=lens_count,
        group_count=lens_count - cemented_count,
        a=a,
        b=b,
        c=c,
        d=d,
        front_vertex=front_vertex,
        rear_vertex=rear_vertex,
        beam_half_width=beam_half_width,
        wavelength=wavelength,
    )
