"""What the Scope contains (SPEC §6): ``CurvePlot``, a plot with one curve per Probe, and
``ProbeTable``, which says whose curve is whose, with the numbers of the Intensity.

Both paint everything themselves. The curves change with every Frame, up to 60 times per second, and
the axes hardly ever, so ``CurvePlot`` keeps its axes as a picture (``_background``).

**Extremes per pixel** (``curve_points``): a Probe along a beam crosses more wavelengths than the
plot has pixels.

**The value under the cursor** is that of the curve that passes closest to it, at the position of
the cursor. It is read again at every repaint, so it follows the waves under a cursor at rest.

The colours of the Probes are those of their lines in the views (``overlays.PROBE_COLOURS``), and
the curves of single wavelengths have those of their light (``light_colours.line_colour``). Text has
the usual text colours, with a coloured mark beside it.
"""

import math
from dataclasses import KW_ONLY, dataclass

import numpy as np
from pyqtgraph.functions import arrayToQPolygonF
from PySide6.QtCore import QEvent, QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
    QPixmap,
    QResizeEvent,
    QStaticText,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from wave_dojo.app import CurveNumbers, curve_points, value_at
from wave_dojo.app.conversions import round_number_below
from wave_dojo.app.number_text import MICROMETRE, MINUS
from wave_dojo.gui.view_header import SCALE_UNITS, format_number
from wave_dojo.solver import Quantity

PLOT_COLOUR = QColor("#1e1e1e")
GRID_COLOUR = QColor(58, 58, 58)
ZERO_COLOUR = QColor(105, 105, 105)  # u = 0, and the middle of the Probes
TEXT_COLOUR = QColor(170, 170, 170)
STRONG_TEXT_COLOUR = QColor(230, 230, 230)
OUTDATED_COLOUR = QColor(110, 110, 110)  # curves, marks and numbers of Outdated waves
OUTDATED_CURVE_COLOUR = QColor(128, 128, 128)
LABEL_FILL = QColor(20, 20, 20, 225)
CURVE_WIDTH = 1.5  # [px]
LEFT_MARGIN = 46  # [px] for the numbers of the vertical axis
RIGHT_MARGIN = 12  # [px]
TICK_LENGTH = 4  # [px]
SPACING = 5  # [px]
HEADROOM = 0.04  # [-] of the axis, beyond the round number at its end, and below I = 0
HORIZONTAL_TICKS, VERTICAL_TICKS = 55, 34  # [px] apart at least
POINTING_REACH = 25  # [px] a curve is pointed at from this far above or below
MARK_RADIUS = 4.0  # [px] of the dot where a value is read
SWATCH_SIZE = QSize(16, 3)  # [px]
ROW_PADDING = 5  # [px] added to the height of the letters
MINIMUM_PLOT_SIZE = QSize(220, 90)  # [px]
CURVE_NAMES = {Quantity.FIELD: "Field <i>u</i>", Quantity.INTENSITY: "Intensity <i>I</i>"}
POSITION_LABEL = "Position along the Probe [µm]"
NO_WIDTH = "\N{EN DASH}"  # and no peak


def micrometres(length: float) -> str:
    """A length [m] for reading, in µm with two decimals: a cell is a few hundredths of 1 µm."""
    text = f"{abs(length) / MICROMETRE:.2f}"
    return f"{MINUS}{text}" if length < 0 and float(text) else text


@dataclass(frozen=True, eq=False)
class Curve:
    """One Probe in one plot, or one wavelength along it."""

    name: str
    colour: QColor
    positions: np.ndarray  # [m] along the Probe, ascending and evenly spaced
    values: np.ndarray  # [-] in units of A_max or A_max²


def _ticks(low: float, high: float, spacing: float) -> tuple[list[float], int]:
    """Round numbers between two others, at least ``spacing`` apart, all in the same unit, and how
    many decimals they need [-]."""
    step = round_number_below(spacing)
    while step < spacing:  # 1, 2 or 5 × 10ⁿ: the next one above
        step = round_number_below(step * 2.6)
    first, last = math.ceil(low / step - 1e-9), math.floor(high / step + 1e-9)
    decimals = max(0, -math.floor(math.log10(step) + 1e-9))
    return [index * step for index in range(first, last + 1)], decimals


class CurvePlot(QWidget):
    """The curves of one quantity. Its horizontal axis is the position along the Probes."""

    double_clicked = Signal()

    def __init__(self, quantity: Quantity) -> None:
        super().__init__()
        self.quantity = quantity
        self.curves: tuple[Curve, ...] = ()
        self.outdated = False
        self.message = ""  # in the middle of a plot without curves
        self.end = 1.0  # [-] of the vertical axis, in units of A_max or A_max²
        self.half_length = 1e-6  # [m] the horizontal axis goes this far to both sides
        self._shows_positions = True
        self._cursor: QPointF | None = None  # [px]
        self._background = QPixmap()
        self._title = QStaticText(f"{CURVE_NAMES[quantity]} in {SCALE_UNITS[quantity]}")
        self._title.setTextFormat(Qt.TextFormat.RichText)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMinimumSize(MINIMUM_PLOT_SIZE)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        return 2 * MINIMUM_PLOT_SIZE

    # ============================================
    # What it shows
    # ============================================

    def show_axes(self, half_length: float, end: float, with_positions: bool) -> None:
        """Set the axes.

        Args:
            half_length: how far the horizontal axis goes to both sides [m].
            end: of the vertical axis [-] in units of A_max or A_max². u goes down as far, too.
            with_positions: whether this is the lowest plot, which has the numbers below it."""
        axes = (half_length, end, with_positions)
        if axes != (self.half_length, self.end, self._shows_positions):
            self.half_length, self.end, self._shows_positions = axes
            self._background = QPixmap()
            self.update()

    def show_curves(self, curves: tuple[Curve, ...], outdated: bool, message: str = "") -> None:
        """Show other curves, or none.

        Args:
            curves: from below to above.
            outdated: whether to grey them out.
            message: a text for when there are none."""
        if curves or self.curves or (outdated, message) != (self.outdated, self.message):
            self.curves, self.outdated, self.message = curves, outdated, message
            self.update()

    # ============================================
    # Pixels
    # ============================================

    def plot_area(self) -> QRectF:
        """Where the curves are [px]."""
        letters = self.fontMetrics().height()  # [px]
        below = TICK_LENGTH + SPACING + (2 * letters if self._shows_positions else 0)  # [px]
        above = letters + SPACING + 2  # [px]
        return QRectF(
            LEFT_MARGIN,
            above,
            max(self.width() - LEFT_MARGIN - RIGHT_MARGIN, 1),
            max(self.height() - above - below, 1),
        )

    def _vertical_range(self) -> tuple[float, float]:
        """The values [-] at the lower and upper border of the plot."""
        beyond = HEADROOM * self.end
        low = -self.end if self.quantity is Quantity.FIELD else 0.0
        return low - beyond, self.end + beyond

    def to_pixels(self, positions, values) -> tuple[np.ndarray, np.ndarray]:
        """Where positions [m] and values [-] are [px]."""
        area, (low, high) = self.plot_area(), self._vertical_range()
        x = area.center().x() + np.asarray(positions) * (area.width() / 2 / self.half_length)
        y = area.bottom() - (np.asarray(values) - low) * (area.height() / (high - low))
        return x, y

    def position_at(self, x: float) -> float:
        """The position along the Probes [m] at a pixel."""
        area = self.plot_area()
        return (x - area.center().x()) * 2 * self.half_length / area.width()

    # ============================================
    # Painting
    # ============================================

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        if self._background.isNull():
            self._draw_background()
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._background)
        area = self.plot_area()
        if not self.curves:
            centred = Qt.AlignmentFlag.AlignCenter
            painter.fillRect(painter.boundingRect(area, centred, self.message), PLOT_COLOUR)
            painter.setPen(TEXT_COLOUR)
            painter.drawText(area, centred, self.message)
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.save()
        painter.setClipRect(area)
        pixel = 2 * self.half_length / area.width() / self.devicePixelRatioF()  # [m] device pixel
        for curve in self.curves:
            points = curve_points(curve.positions, curve.values, pixel)
            colour = OUTDATED_CURVE_COLOUR if self.outdated else curve.colour
            painter.setPen(QPen(colour, CURVE_WIDTH))
            painter.drawPolyline(arrayToQPolygonF(*self.to_pixels(*points)))
        painter.restore()
        self._draw_value(painter, area)

    def _draw_background(self) -> None:
        """Paint everything but the curves."""
        ratio = self.devicePixelRatioF()  # [-]
        self._background = QPixmap(self.size() * ratio)
        self._background.setDevicePixelRatio(ratio)
        self._background.fill(self.palette().color(QPalette.ColorRole.Window))
        painter = QPainter(self._background)
        painter.setFont(self.font())
        area, metrics = self.plot_area(), self.fontMetrics()
        letters = metrics.height()  # [px]
        painter.fillRect(area, PLOT_COLOUR)
        painter.setPen(STRONG_TEXT_COLOUR)
        painter.drawStaticText(QPointF(area.left(), 1), self._title)

        half = self.half_length / MICROMETRE  # [µm]
        spacing = HORIZONTAL_TICKS * 2 * half / area.width()  # [µm]
        positions, decimals = _ticks(-half, half, spacing)
        for position in positions:
            x = round(float(self.to_pixels(position * MICROMETRE, 0.0)[0])) + 0.5  # [px]
            painter.setPen(ZERO_COLOUR if position == 0.0 else GRID_COLOUR)
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom() + TICK_LENGTH))
            if self._shows_positions:
                box = QRectF(x - 40, area.bottom() + TICK_LENGTH + 1, 80, letters)
                painter.setPen(TEXT_COLOUR)
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, _tick_text(position, decimals))
        low, high = self._vertical_range()
        spacing = VERTICAL_TICKS * (high - low) / area.height()  # [-]
        values, decimals = _ticks(low, high, spacing)
        if values[-1] <= 0.0:  # a low plot: at least the end of the axis has its number
            values = [value for value in (-self.end, 0.0, self.end) if value >= low]
            decimals = max(0, 1 - math.floor(math.log10(self.end) + 1e-9))
        for value in values:
            y = round(float(self.to_pixels(0.0, value)[1])) + 0.5  # [px]
            painter.setPen(ZERO_COLOUR if value == 0.0 else GRID_COLOUR)
            painter.drawLine(QPointF(area.left() - TICK_LENGTH, y), QPointF(area.right(), y))
            box = QRectF(0, y - letters / 2, area.left() - TICK_LENGTH - 3, letters)
            painter.setPen(TEXT_COLOUR)
            sides = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            painter.drawText(box, sides, _tick_text(value, decimals))
        if self._shows_positions:
            top = area.bottom() + TICK_LENGTH + letters  # [px]
            box = QRectF(area.left(), top, area.width(), letters + SPACING)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, POSITION_LABEL)
        painter.end()

    # ============================================
    # The value under the cursor
    # ============================================

    def pointed_at(self) -> tuple[Curve, float, float] | None:
        """The curve that the cursor points at, the position along its Probe [m] and the value there
        [-]. None: there is no curve close to the cursor."""
        area = self.plot_area()
        if self._cursor is None or not area.contains(self._cursor):
            return None
        position = self.position_at(self._cursor.x())  # [m]
        half_column = self.half_length / area.width()  # [m] of a logical pixel
        nearest, found = POINTING_REACH, None
        for curve in self.curves:
            value = value_at(curve.positions, curve.values, position)
            if value is None:
                continue
            beside = np.abs(curve.positions - position) <= half_column
            passed = np.append(curve.values[beside], value)  # by the curve within this column
            _, y = self.to_pixels(0.0, np.array([passed.min(), passed.max()]))  # [px]
            distance = max(y[1] - self._cursor.y(), self._cursor.y() - y[0], 0.0)  # [px]
            if distance < nearest:
                nearest, found = distance, (curve, position, value)
        return found

    def value_text(self) -> str:
        """What is written beside the cursor, or nothing."""
        found = self.pointed_at()
        if found is None:
            return ""
        curve, position, value = found
        return f"{curve.name}: {format_number(value)} at {micrometres(position)} µm"

    def _draw_value(self, painter: QPainter, area: QRectF) -> None:
        found = self.pointed_at()
        if found is None:
            return
        curve, position, value = found
        x, y = (float(each) for each in self.to_pixels(position, value))  # [px]
        painter.setPen(QPen(ZERO_COLOUR, 1))
        painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
        painter.setPen(QPen(PLOT_COLOUR, 2))
        painter.setBrush(OUTDATED_CURVE_COLOUR if self.outdated else curve.colour)
        painter.drawEllipse(QPointF(x, y), MARK_RADIUS, MARK_RADIUS)
        text, metrics = self.value_text(), self.fontMetrics()
        width = metrics.horizontalAdvance(text) + 2 * SPACING  # [px]
        height = metrics.height() + 4  # [px]
        left = x + 2 * SPACING if x + 2 * SPACING + width < area.right() else x - 10 - width
        top = min(max(self._cursor.y() - height - SPACING, area.top()), area.bottom() - height)
        box = QRectF(max(left, area.left()), top, width, height)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(LABEL_FILL)
        painter.drawRoundedRect(box, 3, 3)
        painter.setPen(OUTDATED_CURVE_COLOUR if self.outdated else STRONG_TEXT_COLOUR)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)

    # ============================================
    # Events
    # ============================================

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        self._cursor = event.position()
        self.update()

    def leaveEvent(self, event: QEvent) -> None:  # noqa: N802 (Qt override)
        self._cursor = None
        self.update()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt override)
        self._background = QPixmap()

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 (Qt override)
        """Another font or palette, or a screen with other pixels."""
        self._background = QPixmap()
        super().changeEvent(event)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.DevicePixelRatioChange:
            self._background = QPixmap()
        return super().event(event)


def _tick_text(value: float, decimals: int) -> str:
    text = f"{abs(value):.{decimals}f}"
    return f"{MINUS}{text}" if value < 0 and float(text) else text


@dataclass(frozen=True)
class ProbeRow:
    """What the table says about one Probe, or about one wavelength along it."""

    name: str
    light: str = ""  # its wavelength, "0.63 µm". "": all waves together
    _: KW_ONLY
    colour: QColor
    numbers: CurveNumbers | None  # its peak [-] in units of A_max². None: there is no Intensity
    outside: bool = False  # the Probe lies outside the Scene


class ProbeTable(QWidget):
    """One row per Probe: its colour, its name and the numbers of its Intensity."""

    HEADINGS = ("Peak", "Position", "Width at half peak")
    WIDEST = ("8.8e-10", f"{MINUS}888.88 µm", "888.88 µm")

    def __init__(self) -> None:
        super().__init__()
        self.rows: tuple[ProbeRow, ...] = ()
        self.with_numbers = True
        self.outdated = False
        self._unit = QStaticText(f"Peak in {SCALE_UNITS[Quantity.INTENSITY]}")
        self._unit.setTextFormat(Qt.TextFormat.RichText)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def show_rows(self, rows: tuple[ProbeRow, ...], with_numbers: bool, outdated: bool) -> None:
        """Show other rows.

        Args:
            rows: from top to bottom.
            with_numbers: whether the Intensity is shown at all.
            outdated: whether the numbers are those of Outdated waves."""
        shown = (rows, with_numbers, outdated)
        if shown == (self.rows, self.with_numbers, self.outdated):
            return
        resized = (len(rows), with_numbers) != (len(self.rows), self.with_numbers)
        self.rows, self.with_numbers, self.outdated = shown
        if resized:
            self.updateGeometry()
        self.update()

    @property
    def row_height(self) -> int:
        """[px]"""
        return self.fontMetrics().height() + ROW_PADDING

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        return QSize(MINIMUM_PLOT_SIZE.width(), self.row_height * (len(self.rows) + 1))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        return self.sizeHint()

    def texts(self, row: ProbeRow) -> tuple[str, str, str]:
        """The three numbers of a row."""
        numbers = row.numbers
        if numbers is None:
            return (NO_WIDTH,) * 3
        width = NO_WIDTH if numbers.width is None else f"{micrometres(numbers.width)} µm"
        return format_number(numbers.peak), f"{micrometres(numbers.peak_position)} µm", width

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().color(QPalette.ColorRole.Window))
        metrics, height = self.fontMetrics(), self.row_height  # [px]
        # from the right: every column is as wide as its heading or its longest number
        columns, right = [], self.width() - RIGHT_MARGIN  # [px]
        for heading, widest in reversed(list(zip(self.HEADINGS, self.WIDEST, strict=True))):
            if heading == self.HEADINGS[0]:
                width = math.ceil(self._unit.size().width())  # [px]
            else:
                width = metrics.horizontalAdvance(heading)  # [px]
            width = max(width, metrics.horizontalAdvance(widest))
            columns.insert(0, QRect(right - width, 0, width, height))
            right -= width + 3 * SPACING
        at_the_right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        at_the_left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        names_end = columns[0].left() - 3 * SPACING if self.with_numbers else self.width()  # [px]
        painter.setPen(TEXT_COLOUR)
        painter.drawText(QRect(SPACING, 0, names_end, height), at_the_left, "Probe")
        if self.with_numbers:
            left = columns[0].right() + 1 - self._unit.size().width()  # [px]
            painter.drawStaticText(QPointF(left, ROW_PADDING / 2), self._unit)
            for column, heading in zip(columns[1:], self.HEADINGS[1:], strict=True):
                painter.drawText(column, at_the_right, heading)
        for index, row in enumerate(self.rows, start=1):
            top = index * height  # [px]
            swatch = QRect(
                SPACING, top + (height - SWATCH_SIZE.height()) // 2, *SWATCH_SIZE.toTuple()
            )
            painter.fillRect(swatch, row.colour)
            name_left = swatch.right() + 2 * SPACING  # [px]
            room = max(names_end - name_left, 0)  # [px]
            # the wavelength is never cut, as it tells the rows of a Probe apart
            taken = metrics.horizontalAdvance(f", {row.light}") if row.light else 0  # [px]
            name = metrics.elidedText(row.name, Qt.TextElideMode.ElideRight, max(room - taken, 0))
            name = ", ".join(filter(None, (name, row.light)))
            painter.setPen(STRONG_TEXT_COLOUR)
            painter.drawText(QRect(name_left, top, room, height), at_the_left, name)
            painter.setPen(OUTDATED_COLOUR if self.outdated else STRONG_TEXT_COLOUR)
            if row.outside:
                painter.setPen(TEXT_COLOUR)
                box = QRect(name_left, top, self.width() - RIGHT_MARGIN - name_left, height)
                painter.drawText(box, at_the_right, "outside the Scene")
            elif self.with_numbers:
                for column, text in zip(columns, self.texts(row), strict=True):
                    painter.drawText(column.translated(0, top), at_the_right, text)
