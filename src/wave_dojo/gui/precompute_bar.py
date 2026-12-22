"""The controls of the Precompute in the status bar (SPEC §4.1, §6): progress with Cancel, the
Precompute button and the automatic toggle, and the sentence that says what is going on.

``PrecomputeBar`` only shows what the ``PrecomputeController`` says and reports clicks.
``status_texts`` is a plain function, so that the wording can be tested without a window.
"""

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QHBoxLayout, QProgressBar, QPushButton, QWidget

from wave_dojo.app import (
    AUTOMATIC_TIME_LIMIT,
    PrecomputeController,
    PrecomputePhase,
    PrecomputeRun,
    steps_per_period,
)
from wave_dojo.gui.view_header import ToggleButton
from wave_dojo.solver import stable_time_step

PROGRESS_BAR_WIDTH = 220  # [px]
SPACING = 6  # [px]
# the Precompute button while everything waits for it, unlike the blue of a switched-on toggle
ATTENTION = QColor(184, 112, 0)
GIBIBYTE = 2**30  # [byte]
MEBIBYTE = 2**20  # [byte]
FEMTOSECOND = 1e-15  # [s]


def format_duration(duration: float) -> str:
    """A wall-clock duration [s] in words: "0.6 s", "42 s", "5 min", "2.5 h"."""
    if duration < 9.95:
        return f"{duration:.1f} s"
    if duration < 99.5:
        return f"{duration:.0f} s"
    if duration < 5970:
        return f"{duration / 60:.0f} min"
    return f"{duration / 3600:.1f} h"


def _format_memory(size: int, up: bool) -> str:
    """A memory size [byte] in GiB, rounded away from the other number of a comparison."""
    tenths = 10 * size / GIBIBYTE
    return f"{(math.ceil(tenths) if up else math.floor(tenths)) / 10:.1f} GiB"


def _run_texts(run: PrecomputeRun) -> list[str]:
    """What the kept run holds."""
    result = run.result
    texts = [
        f"Precomputed {result.last_step:,} steps in {result.elapsed_time:.1f} s, "
        f"{result.checkpoint_count} Checkpoints ({result.checkpoint_memory / MEBIBYTE:,.0f} MiB)"
    ]
    if not result.completed:
        periods = result.last_step / steps_per_period(run.project)  # [Periods]
        time = result.last_step * stable_time_step(run.project.scene.cell_size)  # [s] simulated
        texts = [
            f"Precompute cancelled at {result.last_step / result.total_steps:.0%}: it can be "
            f"played up to {periods:,.1f} Periods ({time / FEMTOSECOND:,.0f} fs). "
            "Precompute computes all of it."
        ]
    if result.overlaps:
        texts.append(f"{len(result.overlaps)} overlapping Optical Element pairs")
    return texts


def status_texts(controller: PrecomputeController) -> list[str]:
    """What the Precompute does or waits for, for the status bar."""
    phase = controller.phase
    if phase is PrecomputePhase.IDLE:
        return []
    if phase is PrecomputePhase.READY:
        return _run_texts(controller.current_run)
    if phase is PrecomputePhase.NO_SOURCE:
        texts = ["The Scene has no Source yet, so there is nothing to Precompute."]
        if controller.measuring:
            texts.append("Measuring this machine's speed (once, about 7 s)")
        return texts
    if phase is PrecomputePhase.SETTLING:
        return ["The Scene has changed."]
    if phase is PrecomputePhase.MEASURING:
        return ["Measuring this machine's speed first (once, about 7 s). The Precompute follows."]
    if phase is PrecomputePhase.REFUSED:
        shortage = controller.gpu_memory_shortage
        return [
            f"Not Precomputed: this Scene needs {_format_memory(shortage.needed, up=True)} of GPU "
            f"memory, and {_format_memory(shortage.available, up=False)} are free. "
            "Use fewer cells per wavelength or a smaller Scene."
        ]
    if phase is PrecomputePhase.FAILED:
        return [f"Precompute failed: {controller.failure}"]
    if phase is PrecomputePhase.CANCELLED:
        return ["Precompute cancelled before it computed anything. Press Precompute to start it."]
    if controller.cancelling:
        return ["Cancelling the Precompute…"]

    estimate = controller.estimate()
    duration = f"about {format_duration(estimate.precompute_time)}"
    if phase is PrecomputePhase.MANUAL:
        text = f"The Precompute is not automatic. Press Precompute to start it ({duration})."
    elif phase is PrecomputePhase.TOO_LONG:
        text = (
            f"This Precompute takes {duration}. Above {AUTOMATIC_TIME_LIMIT:.0f} s it doesn't "
            "start by itself: press Precompute."
        )
    else:
        layout = estimate.layout
        text = (
            f"Precompute: {layout.visible_cells_x} × {layout.visible_cells_y} cells, "
            f"{estimate.total_steps:,} steps, {duration}"
        )
    return [text, *estimate.warnings]


class PrecomputeBar(QWidget):
    """The widgets. See the module docstring."""

    precompute_clicked = Signal()
    cancel_clicked = Signal()
    automatic_chosen = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedWidth(PROGRESS_BAR_WIDTH)
        self.progress_bar.setFormat("Precompute %p%")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setToolTip("Stop the Precompute and keep the part already computed")
        self.cancel_button.clicked.connect(lambda: self.cancel_clicked.emit())
        self.precompute_button = QPushButton("Precompute")
        self.precompute_button.setToolTip("Start the Precompute now, however long it takes")
        self.precompute_button.clicked.connect(lambda: self.precompute_clicked.emit())
        self.automatic_button = ToggleButton()
        self.automatic_button.setText("Automatic")
        self.automatic_button.setToolTip(
            "Precompute by itself, half a second after the last edit.\n"
            f"One that takes more than {AUTOMATIC_TIME_LIMIT:.0f} s always waits for the button."
        )
        self.automatic_button.clicked.connect(self.automatic_chosen)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, SPACING, 0)
        layout.setSpacing(SPACING)
        for widget in (
            self.progress_bar,
            self.cancel_button,
            self.precompute_button,
            self.automatic_button,
        ):
            layout.addWidget(widget)
        # A click leaves the keyboard with the view, so that Space plays. Tab reaches them all.
        for button in (self.cancel_button, self.precompute_button, self.automatic_button):
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._highlighted = False
        self.progress_bar.hide()
        self.cancel_button.hide()
        self.precompute_button.setEnabled(False)

    def show_automatic(self, automatic: bool) -> None:
        """Show the setting, without reporting it as a change."""
        self.automatic_button.setChecked(automatic)

    def show_state(self, controller: PrecomputeController) -> None:
        """Follow the controller. Called for every progress report, so it changes little."""
        running = controller.phase is PrecomputePhase.RUNNING
        steps_done, total_steps = controller.progress if running else (0, 1)  # [-]
        self.progress_bar.setRange(0, max(total_steps, 1))
        self.progress_bar.setValue(steps_done)
        self.progress_bar.setVisible(running)
        self.cancel_button.setVisible(running)
        self.cancel_button.setEnabled(controller.can_cancel)
        self.precompute_button.setEnabled(controller.can_precompute)
        self._highlight(controller.waits_for_the_button)

    def _highlight(self, highlighted: bool) -> None:
        """Draw attention to the Precompute button while everything waits for it."""
        if highlighted == self._highlighted:
            return
        self._highlighted = highlighted
        palette = QPalette()  # the application's
        if highlighted:
            palette.setColor(QPalette.ColorRole.Button, ATTENTION)
        self.precompute_button.setPalette(palette)
