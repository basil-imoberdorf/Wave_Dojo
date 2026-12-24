"""The header strip above each view (SPEC §6): title, colormap, Gain, auto scale, the link between
the views, the switches for grid cells and raw values, the colour bar and the close button. The last
visible view can't be closed: in the place of its close button it has one that brings the other view
back.

``ViewHeader`` only shows the Display settings and reports what the user does, by signals. The
window puts the change into the document, which comes back through ``show_display``. The two
switches are no Display settings: the window keeps them in step with the View menu.

``ColourBar`` belongs to the Frame, not to the controls: it shows the colormap and the value range
of the Frame on screen, which ``WaveView`` hands it together with the image. It draws its numbers
itself, because with the auto scale they change with every Frame, and a text label would lay out
the whole row again each time.
"""

import math
import textwrap

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
    QPixmap,
    QStaticText,
)
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QStyle,
    QToolButton,
    QWidget,
)

from wave_dojo.app import (
    COLORMAP_DESCRIPTIONS,
    COLORMAP_NAMES,
    Colormap,
    colormap_of,
    colormap_table,
    gain_of,
    scale_mode_of,
    views_are_linked,
)
from wave_dojo.model import DisplaySettings, FieldColormap, IntensityColormap, ScaleMode
from wave_dojo.solver import Quantity

TITLES = {Quantity.FIELD: "Field view", Quantity.INTENSITY: "Intensity view"}
SHORT_TITLES = {Quantity.FIELD: "Field", Quantity.INTENSITY: "Intensity"}  # in the header
SCALE_UNITS = {Quantity.FIELD: "A<sub>max</sub>", Quantity.INTENSITY: "A<sub>max</sub>²"}
COLORMAPS = {Quantity.FIELD: tuple(FieldColormap), Quantity.INTENSITY: tuple(IntensityColormap)}

GAIN_SLIDER_STEPS_PER_DECADE = 20  # [-] each step multiplies the Gain by 10^(1/20) ≈ 1.12
GAIN_SLIDER_DECADES = 2  # [-] the slider spans Gain 10^-2 to 10^2
GAIN_SLIDER_WIDTHS = (48, 160)  # [px] minimum and maximum
COLOUR_BAR_WIDTHS = (48, 220)  # [px] minimum and maximum of the gradient, without the numbers
COLOUR_BAR_HEIGHT = 12  # [px]
SPACING = 5  # [px]
BUTTON_SPACING = 2  # [px] between two buttons that belong together
# as wide as any number of ``format_number`` but for its sign: a Gain, and an end of the colour
# bar (with the auto scale, what is left after a Pulse has gone can be tiny)
WIDEST_GAIN = "0.0888"
WIDEST_NUMBER = "8.8e-10"
MINUS = "\N{MINUS SIGN}"
TOOLTIP_WIDTH = 80  # [characters]

GRID_CELLS_TOOLTIP = (
    "Grid cells: the cells that the waves are computed on, with their Material.\n"
    "They show once you have zoomed in far enough. For both views."
)
RAW_VALUES_TOOLTIP = (
    "Raw values: every pixel shows the value of the one grid cell it lies in,\n"
    "without interpolation between the cells. For both views.\n"
    "Zoomed out, most cells are left out. That can make patterns that aren't in the waves."
)


def format_number(value: float) -> str:
    """A number [-] with 3 significant digits, or 2 where it needs a power of ten."""
    if value == 0.0 or not math.isfinite(value):
        return f"{abs(value):g}"
    sign = MINUS if value < 0 else ""
    rounded = float(f"{abs(value):.3g}")
    if 0.01 <= rounded < 1000:
        return f"{sign}{rounded:g}"
    mantissa, exponent = f"{abs(value):.1e}".split("e")
    return f"{sign}{float(mantissa):g}e{int(exponent)}"


def _wrapped(text: str) -> str:
    """A text for a tooltip, which Qt would show in a single line."""
    return textwrap.fill(text, TOOLTIP_WIDTH)


class ColourBar(QWidget):
    """A horizontal colour bar with the values at its two ends and their unit. In a narrow view
    there is no room for the unit. The tooltip says it, too."""

    def __init__(self, quantity: Quantity) -> None:
        super().__init__()
        units = {quantity: QStaticText(text) for quantity, text in SCALE_UNITS.items()}
        for unit in units.values():
            unit.setTextFormat(Qt.TextFormat.RichText)
            unit.prepare(font=self.font())
        self._unit = units[quantity]
        self.colormap: Colormap | None = None
        self.texts: tuple[str, str] | None = None  # the numbers shown at the low and high end
        self._gradient = QImage()
        # room for the longest texts of either view, so that the two headers line up
        metrics = self.fontMetrics()
        self._low_width = metrics.horizontalAdvance(f"{MINUS}{WIDEST_NUMBER}")  # [px]
        self._high_width = metrics.horizontalAdvance(WIDEST_NUMBER)  # [px]
        unit_width = math.ceil(max(unit.size().width() for unit in units.values()))  # [px]
        self._unit_width = unit_width + SPACING  # [px]
        self._width_beside_gradient = self._low_width + self._high_width + 2 * SPACING  # [px]
        self.setMinimumWidth(self._width_beside_gradient + COLOUR_BAR_WIDTHS[0])
        self.setMaximumWidth(self._width_beside_gradient + self._unit_width + COLOUR_BAR_WIDTHS[1])
        square = "the square of " if quantity is Quantity.INTENSITY else ""
        self.setToolTip(
            f"The values that the colours stand for, in units of {square}the largest Source "
            f"amplitude, {SCALE_UNITS[quantity]}"
        )
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        # It paints its own background, so Qt doesn't paint everything beneath it at every Frame.
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        return QSize(self.maximumWidth(), self.fontMetrics().height())

    @property
    def shows_unit(self) -> bool:
        """Whether there is room for the unit."""
        return self.width() >= self.minimumWidth() + self._unit_width

    def show_range(
        self, colormap: Colormap, value_range: tuple[float, float] | None, unit: float = 1.0
    ) -> None:
        """Show a colormap and the values at its ends.

        Args:
            colormap: the one of the Frame on screen.
            value_range: (low, high) [u] or [u²]. None: there is no Frame, so no numbers.
            unit: A_max [u] or A_max² [u²].
        """
        texts = None
        if value_range is not None:
            texts = tuple(format_number(value / unit) for value in value_range)
        if (colormap, texts) == (self.colormap, self.texts):
            return
        if colormap is not self.colormap:
            table = np.ascontiguousarray(colormap_table(colormap))
            image = QImage(
                table.tobytes(), len(table), 1, 4 * len(table), QImage.Format.Format_RGBA8888
            )
            self._gradient = image.copy()  # the first one borrows the bytes
        self.colormap, self.texts = colormap, texts
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().color(QPalette.ColorRole.Window))
        if self.colormap is None:
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        width, height = self.width(), self.height()  # [px]
        gradient_width = width - self._width_beside_gradient  # [px]
        if self.shows_unit:
            gradient_width -= self._unit_width
        gradient = QRect(
            self._low_width + SPACING,
            (height - COLOUR_BAR_HEIGHT) // 2,
            gradient_width,
            COLOUR_BAR_HEIGHT,
        )
        painter.drawImage(gradient, self._gradient)
        painter.setPen(self.palette().color(QPalette.ColorRole.Mid))
        painter.drawRect(gradient.adjusted(0, 0, -1, -1))
        if self.texts is None:
            return
        painter.setPen(self.palette().color(QPalette.ColorRole.WindowText))
        low, high = self.texts
        centred = Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextDontClip
        right, left = Qt.AlignmentFlag.AlignRight, Qt.AlignmentFlag.AlignLeft
        painter.drawText(QRect(0, 0, self._low_width, height), centred | right, low)
        high_left = gradient.right() + 1 + SPACING  # [px]
        painter.drawText(QRect(high_left, 0, self._high_width, height), centred | left, high)
        if not self.shows_unit:
            return
        # the unit follows its number, with the letter A on the same baseline
        unit_left = high_left + self.fontMetrics().horizontalAdvance(high) + SPACING  # [px]
        top = (height - self.fontMetrics().height()) / 2  # [px]
        painter.drawStaticText(QPointF(unit_left, top), self._unit)


def _empty_pixmap(widget: QWidget, size: int) -> QPixmap:
    """A transparent square of so many logical pixels, as fine as the widget's screen."""
    ratio = widget.devicePixelRatioF()  # [-] device pixels per logical pixel
    pixmap = QPixmap(round(size * ratio), round(size * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(QColor(0, 0, 0, 0))
    return pixmap


def grid_cells_icon(widget: QWidget, size: int) -> QIcon:
    """Three by three empty cells."""
    pixmap = _empty_pixmap(widget, size)
    painter = QPainter(pixmap)
    painter.setPen(widget.palette().color(QPalette.ColorRole.ButtonText))
    cell = (size - 2) // 3  # [px] whole pixels, so that the lines are sharp
    for line in range(4):
        painter.drawLine(1, 1 + line * cell, 1 + 3 * cell, 1 + line * cell)
        painter.drawLine(1 + line * cell, 1, 1 + line * cell, 1 + 3 * cell)
    painter.end()
    return QIcon(pixmap)


def raw_values_icon(widget: QWidget, size: int) -> QIcon:
    """A slanting wave crest in even squares, as the cells of a raw image show it."""
    pixmap = _empty_pixmap(widget, size)
    painter = QPainter(pixmap)
    colour = widget.palette().color(QPalette.ColorRole.ButtonText)
    cell = (size - 1) // 4  # [px]
    for row in range(4):
        for column in range(4):
            distance = abs(row + column - 3)  # [cells] from the crest
            colour.setAlphaF((1.0, 0.5, 0.2, 0.1)[distance])
            painter.fillRect(column * cell, row * cell, cell, cell, colour)
    painter.end()
    return QIcon(pixmap)


def link_icon(widget: QWidget, size: int) -> QIcon:
    """Two chain links, joined while the button is checked and apart while it is not."""
    icon = QIcon()
    colour = widget.palette().color(QPalette.ColorRole.ButtonText)
    for state, shift in ((QIcon.State.On, 0.0), (QIcon.State.Off, 0.13)):
        pixmap = _empty_pixmap(widget, size)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(colour, 0.1 * size))
        link = QRectF(0, 0.32 * size, 0.46 * size, 0.36 * size)
        for left in (0.19 - shift, 0.35 + shift):  # [sizes]
            painter.drawRoundedRect(link.translated(left * size, 0), 0.18 * size, 0.18 * size)
        painter.end()
        icon.addPixmap(pixmap, QIcon.Mode.Normal, state)
    return icon


def reopen_icon(widget: QWidget, size: int, quantity: Quantity) -> QIcon:
    """The two views above each other: the visible one as a frame, and in the place of the closed
    one a plus.

    Args:
        widget: gives the colour and the screen's pixel ratio.
        size: edge length [px].
        quantity: of the visible view.
    """
    pixmap = _empty_pixmap(widget, size)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(widget.palette().color(QPalette.ColorRole.ButtonText), 0.09 * size))
    upper, lower = 0.08 * size, 0.6 * size  # [px] the tops of the two places
    field_is_visible = quantity is Quantity.FIELD
    visible_top, closed_top = (upper, lower) if field_is_visible else (lower, upper)
    height = 0.32 * size  # [px]
    painter.drawRect(QRectF(0.08 * size, visible_top, 0.84 * size, height))
    middle = QPointF(size / 2, closed_top + height / 2)
    arm = 0.2 * size  # [px]
    painter.drawLine(middle - QPointF(arm, 0), middle + QPointF(arm, 0))
    painter.drawLine(middle - QPointF(0, arm), middle + QPointF(0, arm))
    painter.end()
    return QIcon(pixmap)


class ToggleButton(QToolButton):
    """A button that stays pressed, in the highlight colour: Fusion's dark palette alone hardly
    shows the difference."""

    def __init__(self) -> None:
        super().__init__()
        self.setCheckable(True)
        self.toggled.connect(self._show_state)

    def _show_state(self, checked: bool) -> None:
        palette = QPalette()  # the application's
        if checked:
            highlight = palette.color(QPalette.ColorRole.Highlight)
            palette.setColor(QPalette.ColorRole.Button, highlight)
        self.setPalette(palette)


class ViewHeader(QWidget):
    """The strip above one view. See the module docstring."""

    colormap_chosen = Signal(object)  # a Colormap
    gain_changed = Signal(float)  # [-]
    scale_mode_chosen = Signal(object)  # a ScaleMode
    link_toggled = Signal(bool)
    close_clicked = Signal()
    reopen_clicked = Signal()  # to bring the other view back

    def __init__(self, quantity: Quantity) -> None:
        super().__init__()
        self.quantity = quantity
        title = QLabel(SHORT_TITLES[quantity])
        # the same widths in both headers, so that their controls line up
        title.setMinimumWidth(
            max(self.fontMetrics().horizontalAdvance(text) for text in SHORT_TITLES.values())
        )

        self.colormap_box = QComboBox()
        for colormap in COLORMAPS[quantity]:
            self.colormap_box.addItem(COLORMAP_NAMES[colormap], colormap)
            self.colormap_box.setItemData(
                self.colormap_box.count() - 1,
                _wrapped(COLORMAP_DESCRIPTIONS[colormap]),
                Qt.ItemDataRole.ToolTipRole,
            )
        every_name = QComboBox()
        every_name.addItems(list(COLORMAP_NAMES.values()))
        self.colormap_box.setFixedWidth(every_name.sizeHint().width())
        self.colormap_box.activated.connect(
            lambda index: self.colormap_chosen.emit(COLORMAPS[quantity][index])
        )

        self.gain_slider = QSlider(Qt.Orientation.Horizontal)
        gain_steps = GAIN_SLIDER_STEPS_PER_DECADE * GAIN_SLIDER_DECADES
        self.gain_slider.setRange(-gain_steps, gain_steps)
        self.gain_slider.setMinimumWidth(GAIN_SLIDER_WIDTHS[0])
        self.gain_slider.setMaximumWidth(GAIN_SLIDER_WIDTHS[1])
        self.gain_slider.setToolTip(
            "Gain: multiplies the wave's amplitude before it is coloured"
            + (", and so the intensity by its square" if quantity is Quantity.INTENSITY else "")
        )
        self.gain_slider.valueChanged.connect(
            lambda value: self.gain_changed.emit(10.0 ** (value / GAIN_SLIDER_STEPS_PER_DECADE))
        )
        self.gain_label = QLabel()
        self.gain_label.setFixedWidth(self.fontMetrics().horizontalAdvance(WIDEST_GAIN))

        self.auto_button = ToggleButton()
        self.auto_button.setText("Auto")
        self.auto_button.setToolTip(
            "Auto scale: the colours span the largest value this view shows in each Frame,\n"
            "instead of a fixed range set by the largest Source amplitude"
        )
        self.auto_button.clicked.connect(
            lambda checked: self.scale_mode_chosen.emit(
                ScaleMode.AUTO if checked else ScaleMode.FIXED
            )
        )

        self.link_button = ToggleButton()
        self.link_button.setIcon(link_icon(self, self.link_button.iconSize().width()))
        self.link_button.setToolTip(
            "Linked: both views use the same Gain and the same scale mode.\n"
            "Linking them again takes those of the Field view."
        )
        self.link_button.clicked.connect(self.link_toggled)

        # both act on both views, and the window connects them with the View menu
        self.grid_cells_button = ToggleButton()
        self.grid_cells_button.setIcon(
            grid_cells_icon(self, self.grid_cells_button.iconSize().width())
        )
        self.grid_cells_button.setToolTip(GRID_CELLS_TOOLTIP)
        self.raw_values_button = ToggleButton()
        self.raw_values_button.setIcon(
            raw_values_icon(self, self.raw_values_button.iconSize().width())
        )
        self.raw_values_button.setToolTip(RAW_VALUES_TOOLTIP)

        self.colour_bar = ColourBar(quantity)

        self.close_button = QToolButton()
        self.close_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarCloseButton)
        )
        self.close_button.setAutoRaise(True)
        self.close_button.setToolTip("Close this view (the View menu brings it back)")
        self.close_button.clicked.connect(self.close_clicked)

        self.reopen_button = QToolButton()
        self.reopen_button.setIcon(
            reopen_icon(self, self.reopen_button.iconSize().width(), quantity)
        )
        self.reopen_button.setAutoRaise(True)
        (other,) = set(TITLES) - {quantity}
        self.reopen_button.setToolTip(f"Bring the {TITLES[other]} back")
        self.reopen_button.clicked.connect(self.reopen_clicked)
        self.reopen_button.hide()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(SPACING, 2, 0, 2)
        layout.setSpacing(SPACING)
        layout.addWidget(title)
        layout.addWidget(self.colormap_box)
        layout.addWidget(QLabel("Gain"))
        layout.addWidget(self.gain_slider, stretch=10)
        layout.addWidget(self.gain_label)
        for pair in (
            (self.auto_button, self.link_button),
            (self.grid_cells_button, self.raw_values_button),
        ):
            together = QHBoxLayout()
            together.setSpacing(BUTTON_SPACING)
            for button in pair:
                together.addWidget(button)
            layout.addLayout(together)
        layout.addStretch(1)
        layout.addWidget(self.colour_bar, stretch=10)
        layout.addWidget(self.close_button)
        layout.addWidget(self.reopen_button)
        # A click on a control leaves the keyboard with the view. Tab still reaches them all.
        for control in (
            self.colormap_box,
            self.gain_slider,
            self.auto_button,
            self.link_button,
            self.grid_cells_button,
            self.raw_values_button,
            self.close_button,
            self.reopen_button,
        ):
            control.setFocusPolicy(Qt.FocusPolicy.TabFocus)

    def show_alone(self, alone: bool) -> None:
        """Whether this is the only visible view, which can't be closed."""
        self.close_button.setVisible(not alone)
        self.reopen_button.setVisible(alone)

    def show_display(self, display: DisplaySettings, several: bool = False) -> None:
        """Show the Display settings, without reporting them as changes. The slider rounds, the
        settings don't. ``several``: whether more than one wavelength is in use, for which there
        is a colormap of its own."""
        colormap = colormap_of(display, self.quantity, several)
        self.colormap_box.setCurrentIndex(COLORMAPS[self.quantity].index(colormap))
        self.colormap_box.setToolTip(_wrapped(f"Colormap. {COLORMAP_DESCRIPTIONS[colormap]}"))
        gain = gain_of(display, self.quantity)  # [-]
        self.gain_slider.blockSignals(True)
        self.gain_slider.setValue(round(GAIN_SLIDER_STEPS_PER_DECADE * math.log10(gain)))
        self.gain_slider.blockSignals(False)
        self.gain_label.setText(format_number(gain))
        self.auto_button.setChecked(scale_mode_of(display, self.quantity) is ScaleMode.AUTO)
        self.link_button.setChecked(views_are_linked(display))
