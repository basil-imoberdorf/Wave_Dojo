"""The editor window (SPEC §6): panels around the two views, the menus and the status bar.

``EditorWindow`` only connects its parts:

- ``Document`` and ``ProjectFiles`` (``wave_dojo.app``): the open Project, its history and files,
- ``FileMenu`` with its ``Dialogs``, and the ``HelpWindow``,
- ``ProjectTree`` and ``PropertiesPanel``: the nodes, and what the selected one is made of,
- ``LinkedViews``: the Field view and Intensity view, showing the Project with its overlays, each
  below a ``ViewHeader`` with its display controls,
- ``Scope``: a window of its own with the waves along the Probes,
- ``Builder``: the items that are dragged into the Scene,
- ``PrecomputeController`` (``wave_dojo.app``): when to Precompute, and which run is current,
  with its ``PrecomputeBar`` in the status bar,
- ``Player``: playback and the Frame loop,
- ``TransportBar``: the row of controls below the views.

**One direction.** Controls change the document (or the Player), never each other. The document
reports what changed, and ``_on_document_change`` brings the parts up to date. So it makes no
difference whether a change comes from a control, from undo or from another file. The document
also tells the ``PrecomputeController``, and ``_show_precompute`` brings the views, the Player and
the bars up to date with it, before Qt can paint anything: from an edit on, the views know that
their Frames are Outdated. The controller hands the Previews of a running Precompute to the Player.

**Threads.** The window lives on the GUI thread and never calls the GPU: Precomputes and Frames run
on the ``SimulationWorker`` thread.

**The layout** of the panels, the size of the window and of the views are remembered in the user's
settings. Which views are visible belongs to the Project's Display settings.

**The selected node.** The document has the selection, and the tree, the panel, the overlays in the
views and the actions of the Edit menu (which the tree's context menu shares) follow it. A click
into a view selects the topmost node there, or nothing (``node_at_point``), and Esc nothing. A text
field keeps the keys of those actions for itself (``text_fields.py``). H, which switches the node
off or on, works only while a view or the tree has the keyboard. The eye in the tree switches any
node and leaves the selection alone. What is typed and not applied yet is applied before an action
or a file command. Undo with a Draft open discards the Draft first.

**Dragging a node** (``LinkedViews.dragging``), also a new one from the Builder, or an Edge of the
Scene, changes the document only on release. In between, the ``PrecomputeController`` starts
nothing.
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
    BuilderItem,
    Change,
    DerivedValues,
    Document,
    Edit,
    FrameRequest,
    NodeGroup,
    NodePath,
    PrecomputeController,
    PrecomputeEstimate,
    PrecomputePhase,
    PrecomputeResult,
    PrecomputeRun,
    ProjectFiles,
    SimulationWorker,
    UserSettings,
    can_be_reversed,
    delete_node,
    derived_values,
    detach_node,
    duplicate_node,
    estimate_precompute,
    has_several_wavelengths,
    move_node,
    move_node_down,
    move_node_up,
    new_project,
    node_at,
    node_at_point,
    remove_axis,
    rename_node,
    render_frame,
    replace_node,
    resolution_notice,
    reverse_node,
    shift_node,
    switch_node,
    tree_names,
    with_colormap,
    with_gain,
    with_linked_views,
    with_scale_mode,
)
from wave_dojo.gui.builder import Builder, scene_hint
from wave_dojo.gui.dialogs import Dialogs
from wave_dojo.gui.event_loop import QtEventLoop
from wave_dojo.gui.file_menu import FileMenu
from wave_dojo.gui.help import HelpWindow
from wave_dojo.gui.player import Player
from wave_dojo.gui.precompute_bar import PrecomputeBar, forecast_text, status_texts
from wave_dojo.gui.project_tree import ProjectTree
from wave_dojo.gui.properties_panel import PropertiesPanel
from wave_dojo.gui.scope import Scope
from wave_dojo.gui.transport import TransportBar
from wave_dojo.gui.view_header import ViewHeader
from wave_dojo.gui.views import LinkedViews
from wave_dojo.model import DisplaySettings, OpticalAxis, Project
from wave_dojo.solver import Quantity

LEFT_PANEL_WIDTH = 400  # [px] default width of the Project tree and the Properties panel
TREE_PANEL_HEIGHT, PROPERTIES_PANEL_HEIGHT = 1, 2  # [-] how they share the left section
RIGHT_PANEL_WIDTH = 280  # [px] default width of the Builder
WIDTH_BESIDE_PLOTS = 754  # [px] the default panels, the y axis and the borders, measured
DEFAULT_SIZE = (1800, 1000)  # [px] of the window when it isn't maximized
MIDDLE_MARGIN = 4  # [px]
SWITCH_OFF, SWITCH_ON = "&Switch off", "&Switch on"  # of the selected node
NOTICE_TIME = 10_000  # [ms] a sentence about something that just happened stays in the status bar

_LAYOUT_KEY = "layout"
_LAYOUT_VERSION = 1  # [-] raise it when panels are added or renamed: old layouts are then ignored


def _to_text(state: QByteArray) -> str:
    return bytes(state.toBase64()).decode("ascii")


def _from_text(text: object) -> QByteArray:
    return QByteArray.fromBase64(text.encode()) if isinstance(text, str) else QByteArray()


class EditorWindow(QMainWindow):
    """The editor. Call ``start`` after showing it.

    Args:
        worker: does all work on the GPU; the window closes it when it closes. None only in tests
            that don't call ``start``.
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
        self.player = Player(self.views, self._submit_frame, self)
        self.precomputes = PrecomputeController(
            worker, QtEventLoop(self), self._show_precompute, self.player
        )
        self.scope = Scope(self.views, self._settings, self)
        self.transport = TransportBar()
        self._calculated_from: object = None  # the run and the calibration of the values shown
        self._build_middle()
        self._build_node_actions()
        dialogs = dialogs or Dialogs(self)
        self._build_panels(dialogs)
        self._build_status_bar()
        self._build_menus(dialogs)
        self._connect_parts()
        self.resize(*DEFAULT_SIZE)

        self._shown_scene = self.document.project.scene  # as it was before a change
        self.document.add_listener(self._on_document_change)
        self._show_title()
        self._show_history()
        self._show_simulation()
        self._show_display()
        self._show_nodes()
        self._show_hint()
        self.views.show_selection(self.document.selection)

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

    def _build_node_actions(self) -> None:
        """What can be done with the selected node, in the Edit menu and in the tree's."""

        def action(text: str, keys: str, function: Callable[[], None]) -> QAction:
            action = QAction(text, self)
            action.setShortcut(QKeySequence(keys))
            action.triggered.connect(lambda _checked=False: function())
            return action

        self.rename_action = action("Re&name", "F2", self._start_renaming)
        self.duplicate_action = action("Dup&licate", "Ctrl+D", lambda: self._edit(duplicate_node))
        self.delete_action = action("&Delete", "Del", lambda: self._edit(delete_node))
        self.move_up_action = action("&Move up", "Ctrl+Up", lambda: self._edit(move_node_up))
        self.move_down_action = action(
            "Move do&wn", "Ctrl+Down", lambda: self._edit(move_node_down)
        )
        self.switch_action = action(SWITCH_OFF, "H", lambda: self._edit(switch_node))
        # a plain letter: only in the views and in the tree (_connect_parts), never while typing
        self.switch_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.switch_action.setAutoRepeat(False)
        self.reverse_action = action("Re&verse", "", lambda: self._edit(reverse_node))
        self.detach_action = action("Detach from a&xis", "", lambda: self._edit(detach_node))
        self.remove_axis_action = action(
            "Remove axis, &keep elements", "", lambda: self._edit(remove_axis)
        )
        self.node_actions = (
            self.rename_action,
            self.duplicate_action,
            self.delete_action,
            self.move_up_action,
            self.move_down_action,
            self.switch_action,
            self.reverse_action,
            self.detach_action,
            self.remove_axis_action,
        )

    def _build_panels(self, dialogs: Dialogs) -> None:
        left, right = Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea
        self.tree = ProjectTree(self.node_actions)
        self.properties = PropertiesPanel(
            self.document, self._derived_values, self._settings, dialogs.colour
        )
        self.tree_panel = self._add_panel("Project tree", self.tree, left)
        self.properties_panel = self._add_panel("Properties", self.properties, left)
        self.builder = Builder(self.views)
        self.builder_panel = self._add_panel("Builder", self.builder, right)
        self.panels = (self.tree_panel, self.properties_panel, self.builder_panel)
        self.resizeDocks(
            [self.tree_panel, self.builder_panel],
            [LEFT_PANEL_WIDTH, RIGHT_PANEL_WIDTH],
            Qt.Orientation.Horizontal,
        )
        self.resizeDocks(
            [self.tree_panel, self.properties_panel],
            [TREE_PANEL_HEIGHT, PROPERTIES_PANEL_HEIGHT],
            Qt.Orientation.Vertical,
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
            self.document,
            self.files,
            dialogs,
            self.make_new_project,
            self._show_title,
            self.finish_typing,
            self,
        )
        self.menuBar().addMenu(self.file_menu)

        edit_menu = self.menuBar().addMenu("&Edit")
        self.undo_action = edit_menu.addAction("&Undo", self.undo)
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.redo_action = edit_menu.addAction("&Redo", self.redo)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        edit_menu.addSeparator()
        edit_menu.addActions(self.node_actions)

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
        self.overlays_action = view_menu.addAction("Scene &overlays")
        self.overlays_action.setCheckable(True)
        self.overlays_action.setChecked(True)
        self.overlays_action.toggled.connect(self.views.set_overlays_visible)
        self.grid_cells_action = view_menu.addAction("&Grid cells")
        self.grid_cells_action.setCheckable(True)
        self.grid_cells_action.toggled.connect(self.views.set_grid_cells_visible)
        self.raw_values_action = view_menu.addAction("&Raw values")
        self.raw_values_action.setCheckable(True)
        self.raw_values_action.toggled.connect(self.views.set_raw_values_visible)
        view_menu.addAction("F&ullscreen", QKeySequence(Qt.Key.Key_F11), self.toggle_fullscreen)

        self.help_window: HelpWindow | None = None  # built when it is first asked for
        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction("&Controls, limits and examples", QKeySequence("F1"), self.show_help)

    def _connect_parts(self) -> None:
        self.tree.node_selected.connect(self.document.select)
        self.tree.node_renamed.connect(self._rename)
        self.tree.node_switched.connect(self._switch)
        self.tree.node_dragged.connect(self._move_in_the_tree)
        self.tree.node_clicked.connect(self._bring_scope_back)
        for widget in (self.tree, *(view.plot_widget for view in self.views.views)):
            widget.addAction(self.switch_action)  # H works where the keyboard is in one of them
        self.properties.draft_changed.connect(self._show_history)
        self.properties.draft_dropped.connect(
            lambda text: self.statusBar().showMessage(text, NOTICE_TIME)
        )
        self.precompute_bar.precompute_clicked.connect(self._precompute_now)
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
        escape = QShortcut(QKeySequence(Qt.Key.Key_Escape), self, activated=self._deselect)
        escape.setAutoRepeat(False)  # Esc held a little too long only cancels a drag
        self.views.clicked.connect(self._on_view_clicked)
        self.views.left_pressed.connect(self.finish_typing)
        self.views.arrow_pressed.connect(self._shift_selected)
        dragging = self.views.dragging
        dragging.scale_positions = lambda: self.properties.editor.preferences.scale_positions
        dragging.cost_of = self._cost_of
        dragging.began.connect(self.precomputes.hold)
        dragging.moved.connect(self.statusBar().showMessage)
        dragging.dropped.connect(self.document.apply)
        dragging.added.connect(self._add_node)
        dragging.ended.connect(self.precomputes.release)
        self.builder.pressed.connect(self.finish_typing)
        self.builder.clicked.connect(self._explain_builder)
        self.builder.double_clicked.connect(self._add_in_the_middle)
        self.builder_panel.toggleViewAction().toggled.connect(self._show_hint)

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

        connect(
            header.colormap_chosen,
            lambda display, colormap: with_colormap(
                display, colormap, has_several_wavelengths(self.document.project.scene)
            ),
        )
        connect(header.gain_changed, lambda display, gain: with_gain(display, quantity, gain))
        connect(
            header.scale_mode_chosen,
            lambda display, scale_mode: with_scale_mode(display, quantity, scale_mode),
        )
        connect(header.link_toggled, with_linked_views)
        for button, action in (
            (header.grid_cells_button, self.grid_cells_action),
            (header.raw_values_button, self.raw_values_action),
        ):
            button.clicked.connect(action.trigger)
            action.toggled.connect(button.setChecked)
        header.close_clicked.connect(lambda: self.set_view_visible(quantity, False))
        (other,) = set(Quantity) - {quantity}
        header.reopen_clicked.connect(lambda: self.set_view_visible(other, True))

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

    def finish_typing(self) -> None:
        """Take over what is still being typed in the tree or the Properties panel."""
        self.tree.finish_typing()
        self.properties.finish_typing()

    def undo(self) -> None:
        """Take back what was done last: typed values that aren't applied yet, or an Edit."""
        self.finish_typing()
        if self.properties.has_draft:
            self.properties.discard_draft()
        else:
            self.document.undo()

    def redo(self) -> None:
        self.finish_typing()
        self.document.redo()

    def _edit(self, operation: Callable[[Project, NodePath], Edit]) -> None:
        """Do something to the selected node."""
        self.finish_typing()
        path = self.document.selection
        if path is not None and path.index is not None:
            self.document.apply(operation(self.document.project, path))

    def _on_view_clicked(self, x: float, y: float, pixel_size: float) -> None:
        """Select the topmost node at a point [m] in a view, or nothing."""
        self.finish_typing()  # the values typed belong to the node selected until now
        if self.views.overlays.visible:  # what can't be seen can't be meant
            path = node_at_point(self.document.project, x, y, pixel_size)
            self.document.select(path)
            self._bring_scope_back(path)

    def _bring_scope_back(self, path: NodePath | None) -> None:
        """A node was clicked, in a view or in the tree. If it is a Probe, show its curve."""
        if path is not None and path.group is NodeGroup.PROBES:
            self.scope.bring_back()

    def _deselect(self) -> None:
        self.document.select(None)

    def _shift_selected(self, steps_x: int, steps_y: int) -> None:
        """Move the selected node by tidy steps, an attached element along its Optical Axis. Moves
        of the same node in a row are one Edit."""
        self.finish_typing()
        path = self.document.selection
        if path is None or path.index is None:
            return
        edit = shift_node(self.document.project, path, steps_x, steps_y)
        if edit.project is self.document.project:
            name = tree_names(self.document.project)[path]
            self.statusBar().showMessage(
                f"{name} is on an Optical Axis: it only moves along it, up to its neighbours. Drag "
                "it further away to detach it.",
                NOTICE_TIME,
            )
            return
        self.document.apply(edit, merge_key=("arrow keys", path))

    def _add_node(self, edit: Edit) -> None:
        """Add a node from the Builder. It must be seen, so hidden overlays come back."""
        self.document.apply(edit)
        self.overlays_action.setChecked(True)

    def _add_in_the_middle(self, item: BuilderItem) -> None:
        """A Builder item was double-clicked."""
        self.finish_typing()
        self.statusBar().clearMessage()  # of the first click
        self._add_node(self.views.edit_to_add(item))
        self.views.visible_views[0].setFocus()  # as after a drop: the arrow keys move the node

    def _explain_builder(self, item: BuilderItem) -> None:
        """A Builder item was only clicked."""
        self.statusBar().showMessage(
            f"{item}: drag it onto a view, or double-click it to add it in the middle.", NOTICE_TIME
        )

    def _start_renaming(self) -> None:
        self.properties.finish_typing()
        self.tree_panel.show()  # the name is typed there
        self.tree.rename_selected()

    def _rename(self, path: NodePath, name: str) -> None:
        self.document.apply(rename_node(self.document.project, path, name))

    def _switch(self, path: NodePath) -> None:
        """The eye of a node was clicked, which needn't be the selected one."""
        self.finish_typing()
        edit = switch_node(self.document.project, path)
        self.document.apply(replace(edit, selection=self.document.selection))

    def _move_in_the_tree(self, path: NodePath, places: int) -> None:
        """A node was dragged to another place in its list."""
        self.finish_typing()
        self.document.apply(move_node(self.document.project, path, places))

    def set_automatic_precompute(self, automatic: bool) -> None:
        """Switch the automatic Precompute on or off: an Edit of the Simulation settings."""
        project = self.document.project
        simulation = replace(project.simulation, auto_precompute=automatic)
        label = f"Switch automatic Precompute {'on' if automatic else 'off'}"
        edit = replace_node(project, SIMULATION_PATH, simulation, label)
        self.document.apply(replace(edit, selection=self.document.selection))

    def _on_document_change(self, change: Change) -> None:
        if change & (Change.OPENED | Change.SCENE | Change.SIMULATION | Change.DISPLAY):
            # also for the Simulation settings: a drag makes its Edit from the views' Project
            self.views.show_project(self.document.project, self.document.coordinate_shift)
        if change & (Change.OPENED | Change.SCENE | Change.SELECTION):
            # at once, as the old path may lead nowhere now, and a progress bar paints immediately
            self.views.show_selection(self.document.selection)
            self.scope.show_selection()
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
            self.precomputes.update(self.document.project, self.document.coordinate_shift)
            self._show_status(self._status)  # it also says if the recovery copy failed
        if change & (Change.OPENED | Change.SCENE | Change.SIMULATION):
            self._show_hint()
        if self._started and change & (Change.OPENED | Change.SCENE | Change.DISPLAY):
            self.scope.show_project(self.document.project, opened=bool(change & Change.OPENED))
        if change & (Change.OPENED | Change.SCENE | Change.SELECTION):
            self._show_nodes()
        self.properties.follow_document(opened=bool(change & Change.OPENED))
        before, self._shown_scene = self._shown_scene, self.document.project.scene
        if not change & Change.OPENED:
            notice = resolution_notice(before, self._shown_scene)
            if notice is not None:
                self.statusBar().showMessage(notice, NOTICE_TIME)

    def _show_nodes(self) -> None:
        """Bring the tree and the actions up to date with the nodes and the selection."""
        project, path = self.document.project, self.document.selection
        self.tree.show_project(project, path)
        listed = path is not None and path.index is not None
        for action in self.node_actions:
            action.setEnabled(listed)
        node = node_at(project, path) if listed else None
        self.switch_action.setText(SWITCH_OFF if node is None or node.enabled else SWITCH_ON)
        if listed:
            self.reverse_action.setEnabled(can_be_reversed(node))
            self.detach_action.setEnabled(path.is_attached)
            self.remove_axis_action.setEnabled(isinstance(node, OpticalAxis))
            # at the end of its list, a move changes nothing
            for action, move in (
                (self.move_up_action, move_node_up),
                (self.move_down_action, move_node_down),
            ):
                action.setEnabled(move(project, path).project is not project)

    def _show_hint(self) -> None:
        """Say in the views what to do while no Source emits."""
        self.views.show_hint(scene_hint(self.document.project, not self.builder_panel.isHidden()))

    def _derived_values(self) -> DerivedValues:
        """What the Properties panel shows below the fields of the selected node."""
        project, path = self.document.project, self.document.selection
        estimate: PrecomputeEstimate | str = ""
        try:
            if path is not None and path.index is None:  # the others show nothing of it
                estimate = self._estimate()
        except (MemoryError, ArithmeticError) as error:
            estimate = f"A Precompute is impossible: {error}."
        try:
            return derived_values(project, path, estimate, self.views.overlays.overlaps())
        except ArithmeticError:  # numbers near the largest there are
            return DerivedValues(warnings=("The grid is too large to calculate anything.",))

    def _estimate(self) -> PrecomputeEstimate:
        if self.precomputes.phase is PrecomputePhase.IDLE:  # it doesn't know the Project yet
            return estimate_precompute(self.document.project)
        return self.precomputes.estimate()

    def _cost_of(self, project: Project) -> str:
        """What a Precompute of a Project would cost, in a few words, without starting any."""
        if self.precomputes.phase is PrecomputePhase.IDLE:
            return ""
        try:
            return forecast_text(self.precomputes.forecast(project))
        except (MemoryError, ArithmeticError) as error:
            return f"a Precompute is impossible: {error}"

    def _show_title(self) -> None:
        self.setWindowTitle(f"{self.files.name}[*] – Wave Dojo")
        self.setWindowModified(self.document.has_unsaved_changes)

    def _show_history(self) -> None:
        undo_label = "typed values" if self.properties.has_draft else self.document.undo_label
        for action, name, label in (
            (self.undo_action, "&Undo", undo_label),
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
        self.scope.show_project(self.document.project, opened=True)

    def _start_over(self) -> None:
        """Another Project is open: play it from t = 0 as soon as it is Precomputed."""
        self.player.start_over()
        self.transport.close_run()
        self.views.clear()
        if self._started:
            self.precomputes.open(self.document.project, self.document.coordinate_shift)

    def _precompute_now(self) -> None:
        """The Precompute button. What was typed just before counts."""
        self.finish_typing()
        self.precomputes.precompute_now()

    def _submit_frame(self, request: FrameRequest) -> Future:
        return self.worker.submit(render_frame, request)

    def _show_precompute(self) -> None:
        """Bring everything up to date with the ``PrecomputeController``."""
        controller = self.precomputes
        self.views.set_valid_inputs(controller.valid_inputs, controller.waves_expected)
        if controller.phase is PrecomputePhase.NO_SOURCE:
            # without a Source there are no waves, not even Outdated ones
            self.player.show_run(None, is_current=False)
            self.views.clear()
        else:
            self.player.show_run(controller.run, controller.current_run is not None)
        self.transport.set_enabled(self.player.enabled)
        self.precompute_bar.show_state(controller)
        self._show_status(*status_texts(controller))
        # reports of the progress come many times per second and change none of the values
        calculated_from = (controller.current_run, getattr(self.worker, "calibration", None))
        if calculated_from != self._calculated_from:
            self._calculated_from = calculated_from
            self.properties.show_calculated()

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

    def show_help(self) -> None:
        if self.help_window is None:
            self.help_window = HelpWindow()
        self.help_window.bring_up()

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
        self.scope.save_place()
        self.scope.hide()
        if self.help_window is not None:
            self.help_window.close()
        self.precomputes.close()
        self.player.start_over()  # no more Frames
        self.files.close()
        if self.worker is not None:
            self.worker.close()
        super().closeEvent(event)
