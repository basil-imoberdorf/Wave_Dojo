"""Probes, without Qt (SPEC §6, *The Scope*): what is sampled along them for a Frame, and the curves
and numbers that the Scope makes of it.

**Two threads.** The GUI's says which lines to sample (``probe_lines``), as part of a
``FrameRequest``. The worker's samples them (``sample_probes``) in the same step as the images of
the Frame (``playback.draw_frame``). Sampling only reads the solver's state.

**Only inside the visible Scene.** The solver refuses points outside its grid, and what the Sponge
Layer does to the waves is not what the Scene shows. So a line ends at the Edge, and a Probe that
lies outside completely has none. The Scene in question is the one that the waves were computed
from, which isn't the present one while its waves are Outdated.

**Positions** along a Probe are in m from its middle, positive toward its local +y (``Pose``). They
belong to the whole Probe, also where a part of it isn't sampled.

**By wavelength** (WP4.7): the waves of one Probe can be sampled for each wavelength alone, too
(``split`` of ``probe_lines``). The line then names the wavelengths of the waves, because only the
Scene that they were computed from says which there are.

A ``ProbeLine`` knows its Probe by the place among the Scene's Probes, like a ``NodePath``. The
colour of a Probe follows from that place, so the ones that are Switched off count too.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from wave_dojo.app.wavelength_runs import sources_by_wavelength
from wave_dojo.model import Probe, Scene
from wave_dojo.raster.layout import grid_layout
from wave_dojo.solver import Quantity, Waves

SAMPLES_PER_CELL = 2  # [-] the solver interpolates between cell centres, so more would show no more
SMALLEST_SCALE = 1e-3  # [-] in units of A_max or A_max²
_ROUND_ENDS = (10, 12, 15, 20, 25, 30, 40, 50, 60, 80)  # [-] tenths, times a power of ten
_FLOAT32_TOLERANCE = 1e-6  # [-] relative: the samples have single precision
_ROUNDING_TOLERANCE = 1e-9  # [-] relative: 300.0000000001 intervals count as 300
_EDGE_TOLERANCE_CELLS = 1e-6  # [-] a Probe this close outside an Edge still lies on it
_SHORTEST_LINE_CELLS = 1e-3  # [-] a Probe that only touches an Edge isn't sampled

type Point = tuple[float, float]  # [m] in Scene coordinates


# ============================================
# WHAT TO SAMPLE
# ============================================


@dataclass(frozen=True)
class ProbeLine:
    """The part of a Probe inside the visible Scene, and how finely it is sampled."""

    index: int  # [-] the Probe's place among the Scene's Probes
    start: Point  # [m]
    end: Point  # [m]
    start_position: float  # [m] along the Probe, from its middle
    end_position: float  # [m]
    sample_count: int  # [-] at even distances, both ends included
    # [m] in vacuum: those of all waves, in their order, to sample each alone, too. Empty: don't
    wavelengths: tuple[float, ...] = ()

    def positions(self) -> np.ndarray:
        """Where the samples are along the Probe [m], from its middle."""
        return np.linspace(self.start_position, self.end_position, self.sample_count)


def _visible_part(
    start: Point, end: Point, size: tuple[float, float], tolerance: float
) -> tuple[float, float]:
    """Where the way from one point [m] to another enters and leaves the rectangle from (0, 0) to
    ``size`` [m], widened by a tolerance [m], as fractions [-] of the way. The first is the larger
    one if it never does."""
    enter, leave = 0.0, 1.0
    for begin, stop, extent in zip(start, end, size, strict=True):
        low, high = -tolerance, extent + tolerance  # [m]
        step = stop - begin  # [m]
        if step == 0.0:
            if not low <= begin <= high:
                return 1.0, 0.0
            continue
        crossings = sorted(((low - begin) / step, (high - begin) / step))  # [-]
        enter, leave = max(enter, crossings[0]), min(leave, crossings[1])
    return enter, leave


def probe_line(index: int, probe: Probe, scene: Scene) -> ProbeLine | None:
    """What to sample of a Probe in the waves of a Scene, or None if it lies outside.

    Args:
        index: the Probe's place among the Scene's Probes [-].
        probe: whether it is Switched off doesn't matter here.
        scene: what the waves were computed from. Its own Probes don't matter.
    """
    layout = grid_layout(scene)
    # A Scene that isn't a whole number of cells long may reach up to half a cell beyond its grid
    visible = (
        min(scene.width, layout.visible_cells_x * layout.cell_size),
        min(scene.height, layout.visible_cells_y * layout.cell_size),
    )  # [m]
    start, end = probe.endpoints()  # [m]
    tolerance = _EDGE_TOLERANCE_CELLS * scene.cell_size  # [m]
    enter, leave = _visible_part(start, end, visible, tolerance)  # [-]
    if (leave - enter) * probe.length < _SHORTEST_LINE_CELLS * scene.cell_size:
        return None

    def at(fraction: float) -> Point:
        # neither the tolerance nor rounding errors may lead out of the Scene
        return tuple(
            min(max(begin + fraction * (stop - begin), 0.0), extent)
            for begin, stop, extent in zip(start, end, visible, strict=True)
        )

    intervals = (leave - enter) * probe.length / scene.cell_size * SAMPLES_PER_CELL  # [-]
    return ProbeLine(
        index=index,
        start=at(enter),
        end=at(leave),
        start_position=(enter - 0.5) * probe.length,
        end_position=(leave - 0.5) * probe.length,
        sample_count=max(1, math.ceil(intervals * (1.0 - _ROUNDING_TOLERANCE))) + 1,
    )


def probe_lines(
    probes: Mapping[int, Probe], scene: Scene, split: int | None = None
) -> tuple[ProbeLine, ...]:
    """What to sample of several Probes. Those outside the Scene are left out.

    Args:
        probes: each with its place among the Scene's Probes.
        scene: what the waves were computed from.
        split: the place of the Probe along which every wavelength is sampled alone, too, if there
            is more than one.
    """
    lines = []
    for index, probe in probes.items():
        line = probe_line(index, probe, scene)
        if line is not None and index == split:
            wavelengths = tuple(sources_by_wavelength(scene))  # [m]
            line = replace(line, wavelengths=wavelengths if len(wavelengths) > 1 else ())
        if line is not None:
            lines.append(line)
    return tuple(lines)


def enabled_probes(probes: Mapping[int, Probe]) -> dict[int, Probe]:
    """Those of the Probes that are switched on, in the order of their places."""
    return {index: probe for index, probe in sorted(probes.items()) if probe.enabled}


# ============================================
# SAMPLING
# ============================================


@dataclass(frozen=True, eq=False)
class ProbeSamples:
    """The waves along one Probe in one step."""

    line: ProbeLine
    values: Mapping[Quantity, np.ndarray]  # u [u] and I [u²] at ``line.positions()``, float32
    # the same for each of ``line.wavelengths`` alone. Their sum is ``values``
    by_wavelength: Mapping[Quantity, tuple[np.ndarray, ...]] = field(default_factory=dict)


def sample_probes(
    waves: Waves, lines: Iterable[ProbeLine], quantities: Iterable[Quantity]
) -> tuple[ProbeSamples, ...]:
    """The waves along the Probes in the state that they are in. Runs on the worker thread."""
    quantities = tuple(quantities)
    return tuple(
        ProbeSamples(
            line=line,
            values={
                quantity: waves.sample_line(line.start, line.end, line.sample_count, quantity)
                for quantity in quantities
            },
            by_wavelength={
                quantity: waves.sample_line_of_each(
                    line.start, line.end, line.sample_count, quantity
                )
                for quantity in quantities
                if line.wavelengths
            },
        )
        for line in lines
    )


# ============================================
# CURVES
# ============================================


@dataclass(frozen=True)
class CurveNumbers:
    """What the Scope says about the Intensity along a Probe. Read off the samples, so indicative
    only (ADR 0003)."""

    peak: float  # [u²] or whatever unit the curve has
    peak_position: float  # [m] along the Probe
    # [m] between the places where the curve falls to half the peak. None: it doesn't on both sides
    width: float | None


def curve_numbers(positions: np.ndarray, values: np.ndarray) -> CurveNumbers | None:
    """The peak of a curve and its width at half the peak, or None if it is zero everywhere.

    Args:
        positions: ascending [m].
        values: ≥ 0, in any unit.
    """
    top = int(np.argmax(values))
    peak = float(values[top])
    if not peak > 0.0:
        return None
    below = values < peak / 2
    before, after = np.flatnonzero(below[:top]), np.flatnonzero(below[top:])
    width = None  # [m]
    if len(before) and len(after):
        left, right = int(before[-1]), top + int(after[0])  # the nearest samples below half

        def crossing(low: int, high: int) -> float:
            """Where the straight line between two samples has half the peak [m]."""
            part = (peak / 2 - values[low]) / (values[high] - values[low])  # [-]
            return float(positions[low] + part * (positions[high] - positions[low]))

        width = crossing(right, right - 1) - crossing(left, left + 1)
    return CurveNumbers(peak=peak, peak_position=float(positions[top]), width=width)


def curve_points(
    positions: np.ndarray, values: np.ndarray, column_width: float
) -> tuple[np.ndarray, np.ndarray]:
    """The points of a polyline that looks like a curve on a screen.

    A Probe along a beam crosses hundreds of wavelengths, far more than a plot has pixels. Leaving
    out samples would then draw another wave, longer and lower than the real one. So with more than
    two samples per pixel column, each column gets its smallest and its largest value.

    Args:
        positions: of the samples, ascending and evenly spaced [m].
        values: in any unit.
        column_width: the width of a pixel column [m].

    Returns:
        x: ascending [m]. Each column has two points at its middle.
        y: in the unit of the values.
    """
    spacing = (positions[-1] - positions[0]) / max(len(positions) - 1, 1)  # [m]
    if 2 * spacing >= column_width:
        return positions, values
    columns = np.floor((positions - positions[0]) / column_width).astype(np.int64)  # [-]
    starts = np.flatnonzero(np.diff(columns, prepend=-1))
    lowest, highest = np.minimum.reduceat(values, starts), np.maximum.reduceat(values, starts)
    x = np.repeat(positions[0] + (columns[starts] + 0.5) * column_width, 2)  # [m]
    y = np.empty(2 * len(starts), dtype=values.dtype)
    # one column upwards and the next downwards, so that the way to the next one is short
    rising = np.arange(len(starts)) % 2 == 0
    y[0::2] = np.where(rising, lowest, highest)
    y[1::2] = np.where(rising, highest, lowest)
    return x, y


class CurveScale:
    """Up to which value the Scope draws its curves. It grows to the largest one seen and never
    shrinks by itself, so that the height of a curve can be compared from one moment to the next.
    Without a unit [-], like the colour bars: values are divided by A_max or A_max² first."""

    def __init__(self) -> None:
        self._largest = 0.0  # [-]

    def include(self, values: np.ndarray) -> None:
        """Make room for a curve [-], also for its negative values."""
        if len(values):
            self._largest = max(self._largest, float(np.abs(values).max()))

    def reset(self) -> None:
        self._largest = 0.0

    @property
    def end(self) -> float:
        """The end of the axis [-]: a round number above the largest value, so that the axis stays
        still during a small rise. It is never below ``SMALLEST_SCALE``, or the first faint trace of
        a wave would fill the plot. Without any wave it is 1."""
        if self._largest == 0.0:
            return 1.0
        largest = max(self._largest, SMALLEST_SCALE) * (1.0 - _FLOAT32_TOLERANCE)
        power = math.floor(math.log10(largest))  # [-]
        return min(
            end
            for digits in (*_ROUND_ENDS, 10 * _ROUND_ENDS[0])
            if (end := float(f"{digits}e{power - 1}")) >= largest
        )


def value_at(positions: np.ndarray, values: np.ndarray, position: float) -> float | None:
    """The value of a curve at a position [m] along the Probe, or None beyond its ends."""
    if not positions[0] <= position <= positions[-1]:
        return None
    return float(np.interp(position, positions, values))


def followed(
    samples: Iterable[ProbeSamples], lines: Iterable[ProbeLine]
) -> tuple[ProbeSamples, ...]:
    """Which curves of an earlier Frame still belong to a Probe after the Scene has changed, until
    the next Frame brings new ones.

    A curve whose line is still there goes with it, also to another place in the tree. One whose
    Probe was moved stays. One whose Probe was deleted, or switched off, goes.

    Args:
        samples: of the earlier Frame.
        lines: what would be sampled now.
    """
    samples = tuple(samples)
    left = {line.index: line for line in lines}  # nobody's yet
    kept: list[ProbeSamples] = []

    def take(sample: ProbeSamples, index: int) -> None:
        del left[index]
        kept.append(replace(sample, line=replace(sample.line, index=index)))

    def place(line: ProbeLine) -> tuple:
        return line.start, line.end

    moved = []
    for sample in samples:
        same = [index for index, line in left.items() if place(line) == place(sample.line)]
        if same:
            take(sample, sample.line.index if sample.line.index in same else same[0])
        else:
            moved.append(sample)
    for sample in moved:
        if sample.line.index in left:
            take(sample, sample.line.index)
    return tuple(sorted(kept, key=lambda sample: sample.line.index))
