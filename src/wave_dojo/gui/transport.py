"""The transport row below the views (SPEC §6): play and pause, restart, the time slider with the
moment shown, and the playback speed.

``TransportBar`` only shows values and reports what the user does. The window connects it to the
``Player`` and the document.
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QStyle,
    QStyleOptionSlider,
    QToolButton,
    QWidget,
)

from wave_dojo.app.number_text import FEMTOSECOND
from wave_dojo.gui.text_fields import GuardedLineEdit
from wave_dojo.model import DisplaySettings, Project
from wave_dojo.model.project import MAXIMUM_PLAYBACK_SPEED, MINIMUM_PLAYBACK_SPEED
from wave_dojo.model.sources import period
from wave_dojo.solver.scheme import stable_time_step

SPEED_STEP = 0.25  # [Periods/s] spin box increment
MINIMUM_SLIDER_WIDTH = 120  # [px]


class TimeSlider(QSlider):
    """A slider that jumps to where it is pressed, and follows the mouse from there.

    Qt's own only moves by a page step on a click beside the handle. Pressing puts the middle of
    the handle under the cursor. The ends of the travel therefore lie half a handle inside the
    widget, as they do when Qt draws it.
    """

    pressed_at = Signal(int)  # the value under the cursor, also if it is the one already shown

    def __init__(self) -> None:
        super().__init__(Qt.Orientation.Horizontal)

    def travel(self) -> tuple[float, float]:
        """Where the middle of the handle is at the minimum and at the maximum: x [px]."""
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        control = QStyle.ComplexControl.CC_Slider
        groove = self.style().subControlRect(
            control, option, QStyle.SubControl.SC_SliderGroove, self
        )
        handle = self.style().subControlRect(
            control, option, QStyle.SubControl.SC_SliderHandle, self
        )
        half_handle = handle.width() / 2  # [px]
        return groove.x() + half_handle, groove.x() + groove.width() - half_handle

    def value_at(self, x: float) -> int:
        """The value whose handle is centred at x [px], clamped to the slider's range."""
        start, end = self.travel()
        fraction = min(max((x - start) / max(end - start, 1.0), 0.0), 1.0)  # [-]
        return self.minimum() + round(fraction * (self.maximum() - self.minimum()))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        if event.button() != Qt.MouseButton.LeftButton:
            event.ignore()
            return
        value = self.value_at(event.position().x())
        self.setSliderDown(True)  # emits sliderPressed
        self.setSliderPosition(value)
        self.pressed_at.emit(value)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        if self.isSliderDown():
            self.setSliderPosition(self.value_at(event.position().x()))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderDown(False)  # emits sliderReleased


class TransportBar(QWidget):
    """The row of controls. See the module docstring."""

    play_clicked = Signal()
    restart_clicked = Signal()
    scrub_started = Signal()
    moment_chosen = Signal(int)  # a step [-]
    scrub_ended = Signal()
    speed_changed = Signal(float)  # [Periods/s]

    def __init__(self) -> None:
        super().__init__()
        self._time_step = 0.0  # [s]
        self._period = 1.0  # [s]
        style = self.style()
        self._play_icon = style.standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
        self._pause_icon = style.standardIcon(QStyle.StandardPixmap.SP_MediaPause)
        self._shows_pause: bool | None = None

        self.restart_button = QToolButton()
        self.restart_button.setIcon(style.standardIcon(QStyle.StandardPixmap.SP_MediaSkipBackward))
        self.restart_button.setToolTip("Restart from the beginning")
        self.restart_button.clicked.connect(self.restart_clicked)
        self.play_button = QToolButton()
        self.play_button.setToolTip("Play / pause (Space)")
        self.play_button.clicked.connect(self.play_clicked)

        self.time_slider = TimeSlider()
        self.time_slider.setMinimumWidth(MINIMUM_SLIDER_WIDTH)
        self.time_slider.sliderPressed.connect(self.scrub_started)
        self.time_slider.valueChanged.connect(self.moment_chosen)
        self.time_slider.pressed_at.connect(self.moment_chosen)
        self.time_slider.sliderReleased.connect(self.scrub_ended)
        self.time_label = QLabel()
        self.time_label.setMinimumWidth(260)

        self.speed_box = QDoubleSpinBox()
        self.speed_box.setLineEdit(GuardedLineEdit())
        self.speed_box.setRange(MINIMUM_PLAYBACK_SPEED, MAXIMUM_PLAYBACK_SPEED)
        self.speed_box.setSingleStep(SPEED_STEP)
        self.speed_box.setSuffix(" Periods/s")
        self.speed_box.setToolTip("Playback speed: simulated Periods per second")
        self.speed_box.valueChanged.connect(self.speed_changed)
        # after Enter, Space plays again instead of going to the text field
        self.speed_box.lineEdit().returnPressed.connect(self.speed_box.clearFocus)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.restart_button)
        layout.addWidget(self.play_button)
        layout.addWidget(self.time_slider, stretch=1)
        layout.addWidget(self.time_label)
        layout.addWidget(QLabel("Speed"))
        layout.addWidget(self.speed_box)

        self.close_run()

    def open_run(self, project: Project, last_step: int) -> None:
        """Cover a finished Precompute of the Project, up to its last step [-]."""
        self._time_step = stable_time_step(project.scene.cell_size)
        self._period = period(project.scene.design_wavelength)
        self._set_run(last_step, enabled=True)

    def close_run(self) -> None:
        """There is nothing to play."""
        self._set_run(0, enabled=False)

    def _set_run(self, last_step: int, enabled: bool) -> None:
        self.time_slider.setSliderDown(False)
        self.time_slider.blockSignals(True)
        self.time_slider.setRange(0, last_step)
        self.time_slider.blockSignals(False)
        self.set_enabled(enabled)
        self.show_moment(0, playing=False)

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable playing and scrubbing. The moment shown stays."""
        if not enabled:
            self.time_slider.setSliderDown(False)  # an edit during a drag ends it
            self._show_playing(False)
        for widget in (self.play_button, self.restart_button, self.time_slider):
            widget.setEnabled(enabled)

    def show_moment(self, step_number: int, playing: bool) -> None:
        """Show a step [-], unless the user is dragging the slider."""
        if not self.time_slider.isSliderDown():
            self.time_slider.blockSignals(True)
            self.time_slider.setValue(step_number)
            self.time_slider.blockSignals(False)
        time_value = step_number * self._time_step  # [s]
        self.time_label.setText(
            f"{time_value / self._period:7.2f} Periods ({time_value / FEMTOSECOND:,.1f} fs)"
            f"   step {step_number:,} / {self.time_slider.maximum():,}"
        )
        self._show_playing(playing)

    def _show_playing(self, playing: bool) -> None:
        if playing is not self._shows_pause:
            self._shows_pause = playing
            self.play_button.setIcon(self._pause_icon if playing else self._play_icon)

    def show_display(self, display: DisplaySettings) -> None:
        """Show the playback speed, without reporting it as a change. The spin box rounds, the
        settings don't."""
        if round(display.playback_speed, self.speed_box.decimals()) != self.speed_box.value():
            self.speed_box.blockSignals(True)
            self.speed_box.setValue(display.playback_speed)
            self.speed_box.blockSignals(False)
