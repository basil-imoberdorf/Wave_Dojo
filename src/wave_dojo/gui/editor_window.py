"""The editor window (SPEC §6): panels around the two views, the menus and the status bar.

``EditorWindow`` only connects its parts:

- ``Document`` and ``ProjectFiles`` (``wave_dojo.app``): the open Project, its history and files,
- ``FileMenu`` with its ``Dialogs``,
- ``LinkedViews``: the Field view and Intensity view, showing the Project, each below a
  ``ViewHeader`` with its display controls,
- ``PrecomputeController`` (``wave_dojo.app``): when to Precompute, and which run is current,
  with its ``PrecomputeBar`` in the status bar,
- ``Player``: playback and the Frame loop,
- ``TransportBar``: the row of controls below the views.

**One direction.** Controls change the document (or the Player), never each other. The document
reports what changed, and ``_on_document_change`` brings the parts up to date. So it makes no
difference whether a change comes from a control, from undo or from another file. The document
also tells the ``PrecomputeController``, and ``_show_precompute`` brings the views, the Player and
the bars up to date with it, before Qt can paint anything: an edit greys out the Frames at once.

**Threads.** The window lives on the GUI thread and never calls Taichi: Precomputes and Frames run
on the ``SimulationWorker`` thread.

**The layout** of the panels, the size of the window and of the views are remembered in the user's
settings. Which views are visible belongs to the Project's Display settings.
"""

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QByteArray, Qt, SignalInstance
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDockWidget,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from wave_dojo.app import (
    SIMULATION_PATH,
    Change,
    Document,
    FrameRequest,
    PrecomputeController,
    PrecomputePhase,
    PrecomputeResult,
    PrecomputeRun,
    ProjectFiles,
    SimulationWorker,
    UserSettings,
    new_project,
    render_frame,
    replace_node,
    with_colormap,
    with_gain,
    with_linked_views,
    with_scale_mode,
)
from wave_dojo.gui.dialogs import Dialogs
from wave_dojo.gui.event_loop import QtEventLoop
from wave_dojo.gui.file_menu import FileMenu
from wave_dojo.gui.player import Player
from wave_dojo.gui.precompute_bar import PrecomputeBar, status_texts
from wave_dojo.gui.transport import TransportBar
from wave_dojo.gui.view_header import ViewHeader
from wave_dojo.gui.views import LinkedViews
from wave_dojo.model import DisplaySettings, Project
from wave_dojo.solver import Quantity

LEFT_PANEL_WIDTH = 400  # [px] default width of the Project tree and the Properties panel
RIGHT_PANEL_WIDTH = 280  # [px] default width of the Builder
WIDTH_BESIDE_PLOTS = 754  # [px] the default panels, the y axis and the borders, measured
DEFAULT_SIZE = (1800, 1000)  # [px] of the window when it isn't maximized
MIDDLE_MARGIN = 4  # [px]

_LAYOUT_KEY = "layout"
_LAYOUT_VERSION = 1  # [-] raise it when panels are added or renamed: old layouts are then ignored


def _to_text(state: QByteArray) -> str:
    return bytes(state.toBase64()).decode("ascii")


def _from_text(text: object) -> QByteArray:
    return QByteArray.fromBase64(text.encode()) if isinstance(text, str) else QByteArray()


class EditorWindow(QMainWindow):
    """The editor. Call ``start`` after showing it.

    Args:
        worker: the Taichi worker; the window closes it when it closes. None only in tests that
            don't call ``start``.
        user_folder: where the settings, the layout and the recovery copy are kept.
        project: the Project to open. None: a new one that suits the screen.
        path: the file the Project was read from.
        dialogs: asks the user; replaceable for tests.
    """

    def __init__(
        self,
        worker: SimulationWorker | None,
        user_folder: Path,
        project: Project | None = None,
        path: Path | None = None,
        dialogs: Dialogs | None = None,
    ) -> None:
        super().__init__()
        self.worker = worker
        self._started = False
        self._closed = False
        self._status = ""

        self.document = Document(project or self.make_new_project())
        self.files = ProjectFiles(self.document, user_folder, path)
        self._settings = UserSettings(user_folder)

        self.views = LinkedViews(self.document.project)
        self.precomputes = PrecomputeController(worker, QtEventLoop(self), self._show_precompute)
        self.player = Player(self.views, self._submit_frame, self)
        self.transport = TransportBar()
        self._build_middle()
        self._build_panels()
        self._build_status_bar()
        self._build_menus(dialogs or Dialogs(self))
        self._connect_parts()
        self.resize(*DEFAULT_SIZE)

        self.document.add_listener(self._on_document_change)
        self._show_title()
        self._show_history()
        self._show_simulation()
        self._show_display()

    @property
    def result(self) -> PrecomputeResult | None:
        """The Precompute of the present Scene that can be played, or None."""
        run = self.precomputes.current_run
        return None if run is None else run.result

    def make_new_project(self) -> Project:
        """An empty Project whose Scene has one cell per pixel in a fullscreen window on this
        screen, with the default panels (SPEC §5)."""
        plot_width = self.screen().size().width() - WIDTH_BESIDE_PLOTS  # [px] logical
        return new_project(round(plot_width * self.screen().devicePixelRatio()))

    # ============================================
    # Construction
    # ============================================

    def _build_middle(self) -> None:
        middle = QWidget()
        layout = QVBoxLayout(middle)
        layout.setContentsMargins(MIDDLE_MARGIN, MIDDLE_MARGIN, MIDDLE_MARGIN, MIDDLE_MARGIN)
        layout.addWidget(self.views, stretch=1)
        layout.addWidget(self.transport)
        self.setCentralWidget(middle)

    def _build_panels(self) -> None:
        left, right = Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea
        # WP2.5 and WP2.8 replace the empty widgets
        self.tree_panel = self._add_panel("Project tree", QWidget(), left)
        self.properties_panel = self._add_panel("Properties", QWidget(), left)
        self.builder_panel = self._add_panel("Builder", QWidget(), right)
        self.panels = (self.tree_panel, self.properties_panel, self.builder_panel)
        self.resizeDocks(
            [self.tree_panel, self.builder_panel],
            [LEFT_PANEL_WIDTH, RIGHT_PANEL_WIDTH],
            Qt.Orientation.Horizontal,
        )

    def _add_panel(self, title: str, content: QWidget, area: Qt.DockWidgetArea) -> QDockWidget:
        """Add a panel that can be closed and moved between left and right, but not floated."""
        panel = QDockWidget(title, self)
        panel.setObjectName(f"{title} panel")  # the remembered layout refers to it
        features = QDockWidget.DockWidgetFeature
        panel.setFeatures(features.DockWidgetClosable | features.DockWidgetMovable)
        panel.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        panel.setWidget(content)
        self.addDockWidget(area, panel)
        return panel

    def _build_status_bar(self) -> None:
        self.status_label = QLabel()
        # a long text is cut off instead of keeping the window wide; the tooltip has all of it
        self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.precompute_bar = PrecomputeBar()
        self.progress_bar = self.precompute_bar.progress_bar
        self.statusBar().addWidget(self.status_label, stretch=1)
        self.statusBar().addPermanentWidget(self.precompute_bar)

    def _build_menus(self, dialogs: Dialogs) -> None:
        self.file_menu = FileMenu(
            self.document, self.files, dialogs, self.make_new_project, self._show_title, self
        )
        self.menuBar().addMenu(self.file_menu)

        edit_menu = self.menuBar().addMenu("&Edit")
        self.undo_action = edit_menu.addAction("&Undo", self.document.undo)
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.redo_action = edit_menu.addAction("&Redo", self.document.redo)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])

        view_menu = self.menuBar().addMenu("&View")
        for panel in self.panels:
            view_menu.addAction(panel.toggleViewAction())
        view_menu.addSeparator()
        self.view_actions: dict[Quantity, QAction] = {}
        for quantity, name in (
            (Quantity.FIELD, "&Field view"),
            (Quantity.INTENSITY, "&Intensity view"),
        ):
            action = view_menu.addAction(name)
            action.setCheckable(True)
            action.triggered.connect(
                lambda checked, quantity=quantity: self.set_view_visible(quantity, checked)
            )
            self.view_actions[quantity] = action
        view_menu.addSeparator()
        view_menu.addAction("Fit &Scene", QKeySequence(Qt.Key.Key_Home), self.views.fit_scene)
        view_menu.addAction("F&ullscreen", QKeySequence(Qt.Key.Key_F11), self.toggle_fullscreen)

    def _connect_parts(self) -> None:
        self.precompute_bar.precompute_clicked.connect(self.precomputes.precompute_now)
        self.precompute_bar.cancel_clicked.connect(self.precomputes.cancel)
        self.precompute_bar.automatic_chosen.connect(self.set_automatic_precompute)
        self.player.run_opened.connect(self._on_run_opened)
        self.player.ticked.connect(self.transport.show_moment)
        self.player.failed.connect(lambda reason: self._show_status(f"Frame failed: {reason}"))
        self.transport.play_clicked.connect(self.player.toggle_play)
        self.transport.restart_clicked.connect(self.player.restart)
        self.transport.scrub_started.connect(self.player.begin_scrub)
        self.transport.moment_chosen.connect(self.player.seek)
        self.transport.scrub_ended.connect(self.player.end_scrub)
        self.transport.speed_changed.connect(
            lambda speed: self.change_display(playback_speed=speed)
        )
        for view in self.views.views:
            self._connect_header(view.header)
        # A text field with the focus takes the Space key for itself: Qt asks it first.
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, activated=self.player.toggle_play)

    def _connect_header(self, header: ViewHeader) -> None:
        """Let the display controls of one view change the document."""
        quantity = header.quantity

        def connect(signal: SignalInstance, change: Callable[..., DisplaySettings]) -> None:
            """change(display, value) returns the settings changed to the signal's value."""
            signal.connect(
                lambda value: self.document.set_display(
                    change(self.document.project.display, value)
                )
            )

        connect(header.colormap_chosen, with_colormap)
        connect(header.gain_changed, lambda display, gain: with_gain(display, quantity, gain))
        connect(
            header.scale_mode_chosen,
            lambda display, scale_mode: with_scale_mode(display, quantity, scale_mode),
        )
        connect(header.link_toggled, with_linked_views)
        header.close_clicked.connect(lambda: self.set_view_visible(quantity, False))

    # ============================================
    # The document
    # ============================================

    def change_display(self, **changes) -> None:
        """Change some of the Display settings, by their field names."""
        self.document.set_display(replace(self.document.project.display, **changes))

    def set_view_visible(self, quantity: Quantity, visible: bool) -> None:
        """Show or hide a view. The last visible one stays."""
        shown = {view.quantity for view in self.views.visible_views}
        shown = shown | {quantity} if visible else shown - {quantity}
        if shown:
            self.change_display(
                field_view_visible=Quantity.FIELD in shown,
                intensity_view_visible=Quantity.INTENSITY in shown,
            )
        self._show_display()  # also when nothing changed: the menu has already switched its tick

    def set_automatic_precompute(self, automatic: bool) -> None:
        """Switch the automatic Precompute on or off: an Edit of the Simulation settings."""
        project = self.document.project
        simulation = replace(project.simulation, auto_precompute=automatic)
        label = f"Switch automatic Precompute {'on' if automatic else 'off'}"
        edit = replace_node(project, SIMULATION_PATH, simulation, label)
        self.document.apply(replace(edit, selection=self.document.selection))

    def _on_document_change(self, change: Change) -> None:
        if change & (Change.OPENED | Change.SCENE | Change.DISPLAY):
            self.views.show_project(self.document.project)
        if change & (Change.OPENED | Change.DISPLAY):
            self._show_display()
        if change & (Change.OPENED | Change.HISTORY):
            self._show_history()
        if change & (Change.OPENED | Change.SAVED_STATE):
            self._show_title()
        if change & (Change.OPENED | Change.SIMULATION):
            self._show_simulation()
        if change & Change.OPENED:
            self.views.fit_scene()
            self._start_over()
        elif change & (Change.SCENE | Change.SIMULATION):
            self.precomputes.update(self.document.project)
            self._show_status(self._status)  # it also says if the recovery copy failed

    def _show_title(self) -> None:
        self.setWindowTitle(f"{self.files.name}[*] – Wave Dojo")
        self.setWindowModified(self.document.has_unsaved_changes)

    def _show_history(self) -> None:
        for action, name, label in (
            (self.undo_action, "&Undo", self.document.undo_label),
            (self.redo_action, "&Redo", self.document.redo_label),
        ):
            action.setEnabled(label is not None)
            action.setText(name if not label else f"{name} {label.replace('&', '&&')}")

    def _show_simulation(self) -> None:
        self.precompute_bar.show_automatic(self.document.project.simulation.auto_precompute)

    def _show_display(self) -> None:
        """Bring the controls up to date with the Display settings."""
        display = self.document.project.display
        self.transport.show_display(display)
        self.player.set_speed(display.playback_speed)
        visible = self.views.visible_views
        for view in self.views.views:
            action = self.view_actions[view.quantity]
            action.setChecked(view in visible)
            action.setEnabled(visible != (view,))  # the last visible view can't be closed

    # ============================================
    # Precompute
    # ============================================

    def start(self) -> None:
        """Offer a recovery copy if a crash has left one, then Precompute the open Project. Call
        it after ``show``."""
        self.file_menu.offer_recovery()
        self._started = True
        self._start_over()

    def _start_over(self) -> None:
        """Another Project is open: play it from t = 0 as soon as it is Precomputed."""
        self.player.start_over()
        self.transport.close_run()
        self.views.clear()
        if self._started:
            self.precomputes.open(self.document.project)

    def _submit_frame(self, request: FrameRequest) -> Future:
        return self.worker.submit(render_frame, request)

    def _show_precompute(self) -> None:
        """Bring everything up to date with the ``PrecomputeController``."""
        controller = self.precomputes
        if controller.phase is PrecomputePhase.NO_SOURCE:
            # without a Source there are no waves, not even Outdated ones
            self.player.show_run(None, is_current=False)
            self.views.clear()
        else:
            self.player.show_run(controller.run, controller.current_run is not None)
        self.transport.set_enabled(self.player.enabled)
        self.precompute_bar.show_state(controller)
        self._show_status(*status_texts(controller))

    def _on_run_opened(self, run: PrecomputeRun) -> None:
        self.transport.open_run(run.project, run.result.last_step)

    def _show_status(self, *texts: str) -> None:
        """Show a message, with everything that stays true until it is dealt with."""
        self._status = "   ·   ".join(text for text in texts if text)
        notes = [self._status]
        if self.files.recovery_error is not None:
            notes.append(f"no recovery copy: {self.files.recovery_error}")
        text = "   ·   ".join(note for note in notes if note)
        if text != self.status_label.text():
            self.status_label.setText(text)
            self.status_label.setToolTip(text)

    # ============================================
    # Window and layout
    # ============================================

    def toggle_fullscreen(self) -> None:
        """Switch between fullscreen and what the window was before, normal or maximized."""
        self.setWindowState(self.windowState() ^ Qt.WindowState.WindowFullScreen)

    def restore_layout(self) -> bool:
        """Take over the layout of the last time. Call it before ``show``. Returns False if there
        is none, and the window keeps the default one."""
        layout = self._settings.read(_LAYOUT_KEY)
        if not isinstance(layout, dict):
            return False
        if not self.restoreState(_from_text(layout.get("panels")), _LAYOUT_VERSION):
            return False
        self.views.restoreState(_from_text(layout.get("views")))
        return self.restoreGeometry(_from_text(layout.get("window")))

    def _save_layout(self) -> None:
        layout = {
            "window": _to_text(self.saveGeometry()),
            "panels": _to_text(self.saveState(_LAYOUT_VERSION)),
            "views": _to_text(self.views.saveState()),
        }
        self._settings.write(_LAYOUT_KEY, layout)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt override)
        if self._closed:
            return
        if not self.file_menu.may_discard():
            event.ignore()
            return
        self._closed = True
        self._save_layout()
        self.precomputes.close()
        self.player.start_over()  # no more Frames
        self.files.close()
        if self.worker is not None:
            self.worker.close()
        super().closeEvent(event)
