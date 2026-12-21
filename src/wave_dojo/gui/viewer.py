"""The minimal viewer window (WP1.10): Field view, Intensity view, transport and Gain.

Threads. The window lives on the GUI thread and never calls Taichi. Precomputes and Frames run
on the ``SimulationWorker`` thread. Their futures finish there, so ``WorkerSignals`` carries
each result back as a Qt signal, always queued: the handler runs later in the GUI's event loop,
even when the future was already done.

The Frame loop. A precise timer ticks at 60 Hz. Each tick asks the ``PlaybackClock`` which step
to show and builds a ``FrameRequest`` from the views as they are on screen (zoom, size, Gain).
The ``FramePipeline`` skips a request equal to the Frame already shown and keeps at most one
with the worker, so scrubbing, zooming and Gain changes all go through the same tick.
"""

import math
import time
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QSlider,
    QSplitter,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from wave_dojo.app import (
    Frame,
    FramePipeline,
    FrameRequest,
    PlaybackClock,
    PrecomputeResult,
    SimulationWorker,
    available_colormaps,
    fixed_value_range,
    render_frame,
    steps_per_period,
)
from wave_dojo.gui.views import WaveView
from wave_dojo.model import (
    DisplaySettings,
    FieldColormap,
    IntensityColormap,
    Project,
    ScaleMode,
)
from wave_dojo.model.project import MAXIMUM_PLAYBACK_SPEED, MINIMUM_PLAYBACK_SPEED
from wave_dojo.model.sources import period
from wave_dojo.solver import Quantity
from wave_dojo.solver.scheme import stable_time_step

TICK_INTERVAL_MS = 16  # [ms] the Frame timer, just above the 60 Hz target (TARGET_FRAME_RATE)
GAIN_SLIDER_STEPS_PER_DECADE = 20  # [-] each step multiplies the Gain by 10^(1/20) ≈ 1.12
GAIN_SLIDER_DECADES = 2  # [-] the slider spans Gain 10^-2 to 10^2
SPEED_STEP = 0.25  # [Periods/s] spin box increment
FEMTOSECOND = 1e-15  # [s]


class WorkerSignals(QObject):
    """Carries futures from the worker thread to the GUI thread."""

    progress = Signal(int, int)  # (steps done, total steps) [-]
    precompute_finished = Signal(object)  # Future[PrecomputeResult]
    frame_finished = Signal(object)  # Future[Frame]
    estimate_finished = Signal(object)  # Future[PrecomputeEstimate]


class ViewerWindow(QMainWindow):
    """The minimal viewer for one Project. Call ``start`` after showing it.

    Args:
        project: the Project to Precompute and play back.
        worker: the Taichi worker; the window closes it when it closes. None only in tests
            that don't call ``start``.
        title: the window title, usually the file name.
    """

    def __init__(self, project: Project, worker: SimulationWorker | None, title: str) -> None:
        super().__init__()
        self.project = project
        self.worker = worker
        self.setWindowTitle(f"{title} – Wave Dojo")
        scene = project.scene
        self._time_step = stable_time_step(scene.cell_size)  # [s]
        self._period = period(scene.design_wavelength)  # [s]
        self._steps_per_period = steps_per_period(project)  # [-]
        self._notes: list[str] = []
        display = self._supported_display(project.display)
        self.gain = display.gain  # [-]
        self.clock: PlaybackClock | None = None  # set when a Precompute has finished
        self.result: PrecomputeResult | None = None
        self.pipeline = FramePipeline(self._submit_frame)
        self.frames_shown = 0  # [-] for measurements
        self.last_frame: Frame | None = None
        self._resume_after_scrub = False

        self.signals = WorkerSignals()
        queued = Qt.ConnectionType.QueuedConnection
        self.signals.progress.connect(self._on_progress, queued)
        self.signals.precompute_finished.connect(self._on_precompute_finished, queued)
        self.signals.frame_finished.connect(self._on_frame_finished, queued)
        self.signals.estimate_finished.connect(self._on_estimate_finished, queued)

        # views
        scene_size = (scene.width, scene.height)
        self.field_view = WaveView(
            "Field view", Quantity.FIELD, display.field_colormap, scene_size, scene.cell_size
        )
        self.intensity_view = WaveView(
            "Intensity view",
            Quantity.INTENSITY,
            display.intensity_colormap,
            scene_size,
            scene.cell_size,
        )
        self.views = (self.field_view, self.intensity_view)
        self._linking = False
        for view in self.views:
            # the signal's arguments differ between pyqtgraph versions: ignore them all
            view.view_box.sigRangeChanged.connect(
                lambda *_arguments, view=view: self._link_views(view)
            )
        show_field = display.field_view_visible or not display.intensity_view_visible
        self.field_view.setVisible(show_field)
        self.intensity_view.setVisible(display.intensity_view_visible)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.field_view)
        splitter.addWidget(self.intensity_view)

        # transport
        style = self.style()
        self._play_icon = style.standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
        self._pause_icon = style.standardIcon(QStyle.StandardPixmap.SP_MediaPause)
        self.play_button = QToolButton()
        self.play_button.setIcon(self._play_icon)
        self.play_button.setToolTip("Play / pause (Space)")
        self.play_button.clicked.connect(self.toggle_play)
        self.restart_button = QToolButton()
        self.restart_button.setIcon(style.standardIcon(QStyle.StandardPixmap.SP_MediaSkipBackward))
        self.restart_button.setToolTip("Restart from the beginning")
        self.restart_button.clicked.connect(self.restart)
        self.time_slider = QSlider(Qt.Orientation.Horizontal)
        self.time_slider.setRange(0, 0)
        self.time_slider.valueChanged.connect(self._on_slider_moved)
        self.time_slider.sliderPressed.connect(self._on_slider_pressed)
        self.time_slider.sliderReleased.connect(self._on_slider_released)
        self.time_label = QLabel()
        self.time_label.setMinimumWidth(260)
        self.speed_box = QDoubleSpinBox()
        self.speed_box.setRange(MINIMUM_PLAYBACK_SPEED, MAXIMUM_PLAYBACK_SPEED)
        self.speed_box.setSingleStep(SPEED_STEP)
        self.speed_box.setSuffix(" Periods/s")
        self.speed_box.setValue(display.playback_speed)
        self.speed_box.setToolTip("Playback speed: simulated Periods per second")
        self.speed_box.valueChanged.connect(self._on_speed_changed)
        self.gain_slider = QSlider(Qt.Orientation.Horizontal)
        gain_steps = GAIN_SLIDER_STEPS_PER_DECADE * GAIN_SLIDER_DECADES
        self.gain_slider.setRange(-gain_steps, gain_steps)
        self.gain_slider.setValue(round(GAIN_SLIDER_STEPS_PER_DECADE * math.log10(self.gain)))
        self.gain_slider.setFixedWidth(160)
        self.gain_slider.setToolTip("Gain: multiplies the fixed colour scale of both views")
        self.gain_slider.valueChanged.connect(self._on_gain_moved)
        self.gain_label = QLabel()
        self.gain_label.setMinimumWidth(70)

        transport = QHBoxLayout()
        transport.addWidget(self.restart_button)
        transport.addWidget(self.play_button)
        transport.addWidget(self.time_slider, stretch=1)
        transport.addWidget(self.time_label)
        transport.addWidget(QLabel("Speed"))
        transport.addWidget(self.speed_box)
        transport.addSpacing(12)
        transport.addWidget(QLabel("Gain"))
        transport.addWidget(self.gain_slider)
        transport.addWidget(self.gain_label)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(splitter, stretch=1)
        layout.addLayout(transport)
        self.setCentralWidget(central)

        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(220)
        self.progress_bar.setFormat("Precompute %p%")
        self.status_label = QLabel()
        self.statusBar().addWidget(self.status_label, stretch=1)
        self.statusBar().addPermanentWidget(self.progress_bar)

        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.toggle_play)
        QShortcut(QKeySequence(Qt.Key.Key_Home), self, activated=self.fit_scene)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(TICK_INTERVAL_MS)
        self.timer.timeout.connect(self.tick)

        self._set_transport_enabled(False)
        self._update_gain_label()
        self._update_time_label(0)
        self.resize(1100, 1000)

    # --------------------------------------------
    # Setup
    # --------------------------------------------

    def _supported_display(self, display: DisplaySettings) -> DisplaySettings:
        """The Project's display settings, with what the minimal viewer lacks replaced by the
        defaults and noted in the status bar."""
        available = available_colormaps()
        changes = {}
        if display.field_colormap not in available:
            changes["field_colormap"] = FieldColormap.WILDFIRE
            self._notes.append(f"colormap {display.field_colormap} comes in M2, showing wildfire")
        if display.intensity_colormap not in available:
            changes["intensity_colormap"] = IntensityColormap.MAGMA
            self._notes.append(f"colormap {display.intensity_colormap} comes in M2, showing magma")
        if display.scale_mode is not ScaleMode.FIXED:
            changes["scale_mode"] = ScaleMode.FIXED
            self._notes.append("auto scale comes in M2, showing the fixed scale")
        return replace(display, **changes) if changes else display

    def _link_views(self, source: WaveView) -> None:
        """Linked zoom (SPEC §6): give the other view the same centre and µm per pixel.

        pyqtgraph's own axis links align views by their position on screen, which for two views
        stacked vertically fights the locked aspect ratio."""
        if self._linking or not source.isVisible():
            return
        self._linking = True
        try:
            for view in self.views:
                if view is not source and view.isVisible():
                    view.show_area(source.centre(), source.scale())
        finally:
            self._linking = False

    def fit_scene(self) -> None:
        """Zoom both views (they are linked) so that the whole Scene fits."""
        visible = [view for view in self.views if view.isVisible()]
        (visible or [self.field_view])[0].fit_scene()

    def start(self) -> None:
        """Ask for the estimate and start the Precompute. Call it after ``show``."""
        # the views have their final size only once the event loop has laid out the window
        QTimer.singleShot(0, self.fit_scene)
        self._show_status("Starting the GPU…")
        self.worker.estimate(self.project).add_done_callback(self.signals.estimate_finished.emit)
        job = self.worker.start_precompute(self.project, progress=self.signals.progress.emit)
        job.future.add_done_callback(self.signals.precompute_finished.emit)
        self.timer.start()

    def _set_transport_enabled(self, enabled: bool) -> None:
        for widget in (self.play_button, self.restart_button, self.time_slider):
            widget.setEnabled(enabled)

    def _show_status(self, text: str) -> None:
        self.status_label.setText("   ·   ".join([text, *self._notes]))

    # --------------------------------------------
    # Worker results (GUI thread, queued)
    # --------------------------------------------

    def _on_estimate_finished(self, future: Future) -> None:
        if future.exception() is not None or self.result is not None:
            return
        estimate = future.result()
        cells_x, cells_y = estimate.layout.visible_cells_x, estimate.layout.visible_cells_y
        duration = (
            "measuring this machine's speed first (once, about 5 s)"
            if estimate.precompute_time is None
            else f"about {estimate.precompute_time:.1f} s"
        )
        text = (
            f"Precompute: {cells_x} × {cells_y} cells, {estimate.total_steps:,} steps, {duration}"
        )
        self._show_status("   ·   ".join([text, *estimate.warnings]))

    def _on_progress(self, steps_done: int, total_steps: int) -> None:
        self.progress_bar.setMaximum(max(total_steps, 1))
        self.progress_bar.setValue(steps_done)

    def _on_precompute_finished(self, future: Future) -> None:
        error = future.exception()
        if error is not None:
            self._show_status(f"Precompute failed: {error}")
            self.progress_bar.hide()
            return
        result: PrecomputeResult = future.result()
        self.result = result
        self.progress_bar.hide()
        self.clock = PlaybackClock(self._steps_per_period, result.last_step, self.speed_box.value())
        self.time_slider.setRange(0, result.last_step)
        self.pipeline.reset()
        self._set_transport_enabled(True)
        overlaps = (
            f"   ·   {len(result.overlaps)} overlapping Optical Element pairs"
            if result.overlaps
            else ""
        )
        self._show_status(
            f"Precomputed {result.last_step:,} steps in {result.elapsed_time:.1f} s, "
            f"{result.checkpoint_count} Checkpoints ({result.checkpoint_memory / 2**20:,.0f} MiB)"
            + overlaps
        )
        self.play()

    def _submit_frame(self, request: FrameRequest) -> None:
        future = self.worker.submit(render_frame, request)
        future.add_done_callback(self.signals.frame_finished.emit)

    def _on_frame_finished(self, future: Future) -> None:
        self.pipeline.completed()
        error = future.exception()
        if error is not None:
            self._show_status(f"Frame failed: {error}")
            return
        frame: Frame = future.result()
        view_of = {view.quantity: view for view in self.views}
        for image, view_request in zip(frame.images, frame.request.views, strict=True):
            view_of[view_request.quantity].show_frame(image, view_request)
        self.last_frame = frame
        self.frames_shown += 1
        self.frame_shown_time = time.perf_counter()  # [s]

    # --------------------------------------------
    # The Frame loop
    # --------------------------------------------

    def frame_request(self, step_number: int) -> FrameRequest | None:
        """The Frame the visible views need at a step."""
        views = []
        for view in self.views:
            value_range = fixed_value_range(self.project, view.quantity, self.gain)
            request = view.view_request(value_range)
            if request is not None:
                views.append(request)
        if not views:
            return None
        return FrameRequest(step_number=step_number, views=tuple(views))

    def tick(self) -> None:
        """Every 16 ms: show the step the clock says, with the views as they are now."""
        if self.clock is None:
            return
        step_number = self.clock.step_number
        if not self.time_slider.isSliderDown():
            self.time_slider.blockSignals(True)
            self.time_slider.setValue(step_number)
            self.time_slider.blockSignals(False)
        self._update_time_label(step_number)
        self.play_button.setIcon(self._pause_icon if self.clock.playing else self._play_icon)
        request = self.frame_request(step_number)
        if request is not None:
            self.pipeline.request(request)

    # --------------------------------------------
    # Controls
    # --------------------------------------------

    def play(self) -> None:
        if self.clock is not None:
            self.clock.play()
            self.tick()

    def pause(self) -> None:
        if self.clock is not None:
            self.clock.pause()
            self.tick()

    def toggle_play(self) -> None:
        if self.clock is None:
            return
        if self.clock.playing:
            self.pause()
        else:
            self.play()

    def restart(self) -> None:
        if self.clock is not None:
            self.clock.restart()
            self.tick()

    def seek(self, step_number: int) -> None:
        """Show a step, as the time slider does."""
        if self.clock is not None:
            self.clock.seek(step_number)
            self.tick()

    def _on_slider_moved(self, value: int) -> None:
        self.seek(value)

    def _on_slider_pressed(self) -> None:
        if self.clock is not None:
            self._resume_after_scrub = self.clock.playing
            self.clock.pause()

    def _on_slider_released(self) -> None:
        if self._resume_after_scrub:
            self.play()
        self._resume_after_scrub = False

    def _on_speed_changed(self, speed: float) -> None:
        if self.clock is not None:
            self.clock.speed = speed

    def _on_gain_moved(self, value: int) -> None:
        self.gain = 10.0 ** (value / GAIN_SLIDER_STEPS_PER_DECADE)
        self._update_gain_label()
        self.tick()

    def _update_gain_label(self) -> None:
        self.gain_label.setText(f"{self.gain:.3g}")

    def _update_time_label(self, step_number: int) -> None:
        time_value = step_number * self._time_step  # [s]
        last_step = 0 if self.result is None else self.result.last_step
        self.time_label.setText(
            f"{time_value / self._period:7.2f} Periods ({time_value / FEMTOSECOND:,.1f} fs)"
            f"   step {step_number:,} / {last_step:,}"
        )

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        self.timer.stop()
        if self.worker is not None:
            self.worker.close()
        super().closeEvent(event)


def window_for(path: Path, worker: SimulationWorker) -> ViewerWindow:
    """A viewer for a Project file (see ``main.py``)."""
    from wave_dojo.model.project_json import load_project

    return ViewerWindow(load_project(path), worker, path.name)
