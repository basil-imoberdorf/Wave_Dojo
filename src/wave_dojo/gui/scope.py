"""The Scope (SPEC §6): the small window that plots the waves along all Probes at the moment on
screen.

``Scope`` follows ``LinkedViews``. Every Frame brings the samples along the Probes from the same
step as its images (``app/probes.py``), and each plot is greyed out with the image of its view. It
changes nothing: neither the document nor the views know about it. ``EditorWindow`` tells it when
the Project has changed and when a Probe was clicked.

**By wavelength** (WP4.7), a button in the title bar: the selected Probe has a curve and a row of
numbers for each wavelength, in the colours of the light, instead of those of all waves together.
The views ask for the samples (``LinkedViews.split_probe``), which come with the next Frame. Until
then, the curve stays as it was. The button is off whenever the program starts.

**A window without a frame of the system's.** Windows gives a small window that stays in front of
another one (``Qt.WindowType.Tool``) no minimise button, and if one is forced on, the window shrinks
to a stub in the corner of the screen. So the title bar is drawn here, with a button that rolls the
window up to it, and the borders are dragged here, too.

**It never takes the keyboard**, not even when it is clicked (``WindowDoesNotAcceptFocus``). A view
that loses the keyboard cancels its drag, and the Scope opens and changes at any time. All keys stay
with the main window, so every shortcut works while the Scope is used.

**When it opens and closes.** It opens when the Scene gets a Probe more, however that happens (from
the Builder, a duplicate, an undo, another file), and ``bring_back`` opens it after a click on a
Probe. It closes with its button, and when there is no Probe left.

**Its place** is remembered in the user's settings, as it is when it isn't rolled up. It is used
only if enough of the title bar can be seen on one of the present screens.
"""

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QGuiApplication,
    QIcon,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from wave_dojo.app import (
    CurveNumbers,
    CurveScale,
    Frame,
    NodeGroup,
    ProbeSamples,
    SimulationInputs,
    UserSettings,
    WaveOrigin,
    curve_numbers,
    followed,
    has_several_wavelengths,
    light_colour,
    line_colour,
    probe_line,
    tree_names,
)
from wave_dojo.app.number_text import wavelengths_text
from wave_dojo.gui.overlays import probe_colour
from wave_dojo.gui.scope_plot import Curve, CurvePlot, ProbeRow, ProbeTable
from wave_dojo.gui.views import LinkedViews
from wave_dojo.model import Probe, Project
from wave_dojo.solver import Quantity

DEFAULT_SIZE = QSize(540, 430)  # [px]
MINIMUM_SIZE = QSize(380, 240)  # [px]
DISTANCE_FROM_CORNER = QPoint(12, 12)  # [px] of the first place, inside the views
VISIBLE_TITLE = QSize(120, 30)  # [px] of the title bar that must be on a screen
LARGEST_PLACE = 2**20  # [px] no window is as far away, and Qt's numbers go little further
BORDER_WIDTH = 5  # [px] around the window, to resize it
CORNER_REACH = 14  # [px] along the borders, a corner changes width and height
BORDER_COLOUR = QColor(95, 95, 95)
TITLE_COLOUR = QColor(58, 58, 58)
BUTTON_SIZE = 16  # [px] of a picture on a button
MARGIN = 6  # [px]
MAXIMUM_ROWS = 6  # [-] of the table, with its heading, before it scrolls
ALL_OFF = "All Probes are switched off."
NO_WAVES = "No waves yet."
OUTSIDE = "No Probe lies in the Scene."
BY_WAVELENGTH = (
    "Show the curve of the selected Probe for each wavelength alone,\nin the colours of the light"
)
ONE_WAVELENGTH = "There is only one wavelength in use"

_SETTINGS_KEY = "scope"
_LEFT = Qt.MouseButton.LeftButton
_EDGE_CURSORS = {
    Qt.Edge.LeftEdge: Qt.CursorShape.SizeHorCursor,
    Qt.Edge.RightEdge: Qt.CursorShape.SizeHorCursor,
    Qt.Edge.TopEdge: Qt.CursorShape.SizeVerCursor,
    Qt.Edge.BottomEdge: Qt.CursorShape.SizeVerCursor,
    Qt.Edge.LeftEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeFDiagCursor,
    Qt.Edge.RightEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeFDiagCursor,
    Qt.Edge.RightEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeBDiagCursor,
    Qt.Edge.LeftEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeBDiagCursor,
}


def _roll_icon(widget: QWidget) -> QIcon:
    """A line at the bottom, as on a minimise button. Checked (rolled up): a window."""
    icon = QIcon()
    ratio = widget.devicePixelRatioF()  # [-] device pixels per logical pixel
    colour = widget.palette().color(QPalette.ColorRole.ButtonText)
    for state in (QIcon.State.Off, QIcon.State.On):
        pixmap = QPixmap(round(BUTTON_SIZE * ratio), round(BUTTON_SIZE * ratio))
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(QColor(0, 0, 0, 0))
        painter = QPainter(pixmap)
        painter.setPen(QPen(colour, 1.0))
        if state is QIcon.State.Off:
            painter.drawLine(QPointF(4, 11.5), QPointF(12, 11.5))
        else:
            painter.drawRect(QRectF(3.5, 4.5, 9, 7))
        painter.end()
        icon.addPixmap(pixmap, QIcon.Mode.Normal, state)
    return icon


class _TitleBar(QWidget):
    """The name of the window and its buttons. Dragging it moves the window, and a double-click
    rolls it up or down."""

    def __init__(self, scope: "Scope") -> None:
        super().__init__()
        self._scope = scope
        self._grabbed: tuple[QPointF, QPoint] | None = None  # the cursor and the window then [px]
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(QPalette.ColorRole.Window, TITLE_COLOUR)
        self.setPalette(palette)
        self.roll_button = QToolButton()
        self.roll_button.setIcon(_roll_icon(self))
        self.roll_button.setCheckable(True)
        self.roll_button.clicked.connect(scope.set_rolled_up)
        self.close_button = QToolButton()
        self.close_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarCloseButton)
        )
        self.close_button.setToolTip("Close the Scope. A click on a Probe brings it back")
        self.close_button.clicked.connect(scope.close)
        self.wavelength_button = QToolButton()
        self.wavelength_button.setText("By wavelength")
        self.wavelength_button.setCheckable(True)
        self.wavelength_button.toggled.connect(scope.show_by_wavelength)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(MARGIN, 2, 2, 2)
        layout.setSpacing(2)
        layout.addWidget(QLabel("Scope"), stretch=1)
        for button in (self.wavelength_button, self.roll_button, self.close_button):
            button.setAutoRaise(True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            layout.addWidget(button)
        self.show_rolled_up(False)
        self.show_several_wavelengths(False)

    def show_several_wavelengths(self, several: bool) -> None:
        """Say whether there is more than one wavelength in use, to be told apart."""
        self.wavelength_button.setEnabled(several)
        self.wavelength_button.setToolTip(BY_WAVELENGTH if several else ONE_WAVELENGTH)

    def show_rolled_up(self, rolled_up: bool) -> None:
        self.wavelength_button.setHidden(rolled_up)
        self.roll_button.setChecked(rolled_up)
        self.roll_button.setToolTip("Open the Scope again" if rolled_up else "Roll the Scope up")

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        if event.button() == _LEFT:
            self._grabbed = (event.globalPosition(), self._scope.pos())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        if self._grabbed is not None and event.buttons() & _LEFT:
            cursor, window = self._grabbed
            self._scope.move(window + (event.globalPosition() - cursor).toPoint())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        self._grabbed = None

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        if event.button() == _LEFT:
            self._scope.set_rolled_up(not self._scope.rolled_up)


class Scope(QWidget):
    """See the module docstring.

    Args:
        views: whose Frames it shows, and in front of whose window it stays.
        settings: where its size and place are remembered.
        parent: the main window.
    """

    def __init__(self, views: LinkedViews, settings: UserSettings, parent: QWidget) -> None:
        flags = Qt.WindowType
        super().__init__(
            parent, flags.Tool | flags.FramelessWindowHint | flags.WindowDoesNotAcceptFocus
        )
        self._views = views
        self._settings = settings
        self._probe_count = 0  # [-] of the Project shown last, Switched off or not
        self._names: dict[int, str] = {}  # of the Probes, as in the Project tree
        self._placed = False  # it has got its place, which happens when it opens first
        self._full_height = DEFAULT_SIZE.height()  # [px] when it isn't rolled up
        self._resizing: tuple[Qt.Edge, QPointF, QRect] | None = None  # edges, cursor, geometry [px]
        self._samples: dict[Quantity, tuple[ProbeSamples, ...]] = {}  # as they are on screen
        self._units: dict[Quantity, float] = {}  # [u] A_max or [u²] A_max² of these
        self._computed_from: SimulationInputs | None = None
        self._origin: WaveOrigin | None = None  # of the waves shown
        self._scales = {quantity: CurveScale() for quantity in Quantity}

        self.setWindowTitle("Scope")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_AlwaysShowToolTips)  # it is never the active window
        self.setMouseTracking(True)  # for the cursor at the borders
        self.setMinimumSize(MINIMUM_SIZE)
        self.title_bar = _TitleBar(self)
        self.plots = {quantity: CurvePlot(quantity) for quantity in Quantity}
        self.table = ProbeTable()
        self._table_area = QScrollArea()
        self._table_area.setWidget(self.table)
        self._table_area.setWidgetResizable(True)
        self._table_area.setFrameShape(QFrame.Shape.NoFrame)
        self._table_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._table_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._content = QWidget()
        inside = QVBoxLayout(self._content)
        inside.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        inside.setSpacing(MARGIN)
        for plot in self.plots.values():
            inside.addWidget(plot, stretch=1)
            plot.double_clicked.connect(self.reset_scale)
        inside.addWidget(self._table_area)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(BORDER_WIDTH, BORDER_WIDTH, BORDER_WIDTH, BORDER_WIDTH)
        layout.setSpacing(0)
        layout.addWidget(self.title_bar)
        layout.addWidget(self._content, stretch=1)
        for child in (self.title_bar, self._content):
            child.setCursor(Qt.CursorShape.ArrowCursor)  # not the one of the border

        views.frame_shown.connect(self._on_frame)
        views.outdated_changed.connect(self._refresh)
        views.cleared.connect(self._on_cleared)

    # ============================================
    # Opening and closing
    # ============================================

    def show_project(self, project: Project, opened: bool = False) -> None:
        """Take over a changed Project, after the views have.

        Args:
            project: the one shown now.
            opened: whether it is another one, and not a changed one."""
        count = len(project.scene.probes)
        more = count > (0 if opened else self._probe_count)
        self._probe_count = count
        self._names = {
            path.index: name
            for path, name in tree_names(project).items()
            if path.group is NodeGroup.PROBES
        }
        self.title_bar.show_several_wavelengths(has_several_wavelengths(project.scene))
        self._tell_the_views()
        lines = self._views.probe_lines(self._origin)
        for quantity, samples in self._samples.items():
            self._samples[quantity] = followed(samples, lines)
        self._refresh()
        if count == 0:
            self.hide()
        elif more:
            self.bring_back()

    def show_selection(self) -> None:
        """The views have another selected node."""
        if self.title_bar.wavelength_button.isChecked():
            self._refresh()

    def show_by_wavelength(self, _on: bool) -> None:
        """The button was pressed."""
        self._tell_the_views()
        self._refresh()

    def _tell_the_views(self) -> None:
        """Whether to sample each wavelength alone. The button stays pressed while there is only one
        wavelength, but does nothing."""
        button = self.title_bar.wavelength_button
        self._views.set_by_wavelength(button.isChecked() and button.isEnabled())

    def bring_back(self) -> None:
        """Open it, and roll it down."""
        if self._probe_count == 0:
            return
        if not self._placed:
            self._placed = True
            self._restore_place()
        self.set_rolled_up(False)
        self.show()
        self._refresh()

    @property
    def rolled_up(self) -> bool:
        """Whether only the title bar is there."""
        return self._content.isHidden()

    def set_rolled_up(self, rolled_up: bool) -> None:
        """Leave only the title bar, or bring everything back."""
        self.title_bar.show_rolled_up(rolled_up)
        if rolled_up == self.rolled_up:
            return
        if rolled_up:
            self._full_height = self.height()
        self._content.setHidden(rolled_up)
        title_height = self.title_bar.sizeHint().height() + 2 * BORDER_WIDTH  # [px]
        smallest = title_height if rolled_up else MINIMUM_SIZE.height()  # [px]
        self.setMinimumSize(MINIMUM_SIZE.width(), smallest)
        self.layout().activate()
        self.resize(self.width(), title_height if rolled_up else self._full_height)
        self._refresh()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 (Qt override)
        """Its own button, or Alt+F4: it is only hidden."""
        event.accept()

    # ============================================
    # Size and place
    # ============================================

    def full_geometry(self) -> QRect:
        """Where it is when it isn't rolled up [px]."""
        height = self._full_height if self.rolled_up else self.height()  # [px]
        return QRect(self.pos(), QSize(self.width(), height))

    def save_place(self) -> None:
        """Remember size and place, unless it was never open."""
        if self._placed:
            self._settings.write(_SETTINGS_KEY, list(self.full_geometry().getRect()))

    def _restore_place(self) -> None:
        """Take over the place of the last time, or else the lower right corner of the views. There
        it leaves the Builder, the Properties panel and the controls below the views free."""
        place = _remembered_place(self._settings.read(_SETTINGS_KEY))
        if place is None:
            corner = self._views.mapToGlobal(self._views.rect().bottomRight())  # [px]
            place = QRect(QPoint(0, 0), DEFAULT_SIZE)
            place.moveBottomRight(corner - DISTANCE_FROM_CORNER)
            place = _within(place, self.parentWidget().screen().availableGeometry())
        self.setGeometry(place)
        self._full_height = place.height()

    def _edges_at(self, position: QPointF) -> Qt.Edge | None:
        """The borders at a pixel of the window: one, two at a corner, or none. Rolled up, only its
        width can be changed."""
        x, y = position.x(), position.y()  # [px]
        away = {
            Qt.Edge.LeftEdge: x,
            Qt.Edge.RightEdge: self.width() - x,
            Qt.Edge.TopEdge: y,
            Qt.Edge.BottomEdge: self.height() - y,
        }  # [px]
        if self.rolled_up:
            del away[Qt.Edge.TopEdge], away[Qt.Edge.BottomEdge]
        if min(away.values()) > BORDER_WIDTH:
            return None
        edges = Qt.Edge(0)
        for edge, distance in away.items():
            if distance <= CORNER_REACH:
                edges |= edge
        return edges

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        edges = self._edges_at(event.position())
        if event.button() == _LEFT and edges is not None:
            self._resizing = (edges, event.globalPosition(), self.geometry())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        if self._resizing is None or not event.buttons() & _LEFT:
            self._resizing = None
            edges = self._edges_at(event.position())
            self.setCursor(_EDGE_CURSORS.get(edges, Qt.CursorShape.ArrowCursor))
            return
        edges, start, before = self._resizing
        moved = (event.globalPosition() - start).toPoint()  # [px]
        smallest = self.minimumSize().expandedTo(self.minimumSizeHint())  # [px]
        place = QRect(before)
        if edges & Qt.Edge.LeftEdge:
            place.setLeft(min(before.left() + moved.x(), before.right() + 1 - smallest.width()))
        if edges & Qt.Edge.RightEdge:
            place.setRight(max(before.right() + moved.x(), before.left() - 1 + smallest.width()))
        if edges & Qt.Edge.TopEdge:
            place.setTop(min(before.top() + moved.y(), before.bottom() + 1 - smallest.height()))
        if edges & Qt.Edge.BottomEdge:
            place.setBottom(max(before.bottom() + moved.y(), before.top() - 1 + smallest.height()))
        self.setGeometry(place)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt override)
        self._resizing = None

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        """The border."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), self.palette().color(QPalette.ColorRole.Window))
        painter.setPen(BORDER_COLOUR)
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

    # ============================================
    # The curves
    # ============================================

    def reset_scale(self) -> None:
        """Let the axes fit the curves on screen, and grow from there."""
        for scale in self._scales.values():
            scale.reset()
        self._refresh()

    def _on_frame(self, frame: Frame, origin: WaveOrigin | None) -> None:
        """The views show another Frame, or Preview."""
        inputs = None if origin is None else origin.inputs
        if inputs is not self._computed_from:
            if inputs != self._computed_from:  # other waves, and not only the end of a Precompute
                for scale in self._scales.values():
                    scale.reset()
            self._computed_from = inputs
        self._origin = origin
        for view in frame.request.views:
            self._samples[view.quantity] = frame.samples
            self._units[view.quantity] = view.scale_unit
        self._refresh()

    def _on_cleared(self) -> None:
        """The views have no waves any more."""
        self._samples.clear()
        self._units.clear()
        self._computed_from = self._origin = None
        for scale in self._scales.values():
            scale.reset()
        self._refresh()

    def _refresh(self) -> None:
        """Show the curves of the Frame on screen, for the views that are open."""
        if self.isHidden() or self.rolled_up:
            return  # nobody sees it
        probes = self._views.probes_shown()
        half_length = max((probe.length / 2 for probe in probes.values()), default=1e-6)  # [m]
        visible = {view.quantity: view for view in self._views.visible_views}
        # by the place of the Probe and the wavelength [m], or None for all waves together
        numbers: dict[tuple[int, float | None], CurveNumbers | None] = {}
        shown_apart: dict[int, tuple[float, ...]] = {}  # [m] the wavelengths of a split Probe
        for quantity, plot in self.plots.items():
            view = visible.get(quantity)
            plot.setHidden(view is None)
            if view is None:
                continue
            curves, scale = [], self._scales[quantity]
            for sample in self._samples.get(quantity, ()):
                probe, index = probes.get(sample.line.index), sample.line.index
                if probe is None:
                    continue
                positions = sample.line.positions()  # [m]
                waves = {None: sample.values[quantity]}  # [u] or [u²] by wavelength [m]
                apart = sample.by_wavelength.get(quantity, ())
                if index == self._views.split_probe and apart:
                    waves = dict(zip(sample.line.wavelengths, apart, strict=True))
                    shown_apart[index] = sample.line.wavelengths
                for wavelength, values in waves.items():
                    values = values / self._units[quantity]  # [-]
                    scale.include(values)
                    name = ", ".join(self._names_of(index, probe, wavelength))
                    colour = self._colour_of(index, wavelength)
                    curves.append(Curve(name, colour, positions, values))
                    if quantity is Quantity.INTENSITY:
                        numbers[index, wavelength] = curve_numbers(positions, values)
            is_lowest = view is self._views.visible_views[-1]
            plot.show_axes(half_length, scale.end, with_positions=is_lowest)
            # a long Probe crosses many waves and fills an area, so it goes below the short ones
            curves.sort(key=lambda curve: curve.positions[0] - curve.positions[-1])
            message = NO_WAVES if view.frame_item.is_empty else OUTSIDE
            plot.show_curves(
                tuple(curves), view.frame_item.is_outdated, message if probes else ALL_OFF
            )
        intensity = visible.get(Quantity.INTENSITY)
        scene = self._views.scene_shown
        rows = tuple(
            ProbeRow(
                *self._names_of(index, probe, wavelength),
                colour=self._colour_of(index, wavelength),
                numbers=numbers.get((index, wavelength)),
                outside=probe_line(index, probe, scene) is None,
            )
            for index, probe in probes.items()
            for wavelength in shown_apart.get(index, (None,))
        )
        self.table.show_rows(
            rows,
            with_numbers=intensity is not None,
            outdated=intensity is not None and intensity.frame_item.is_outdated,
        )
        height = self.table.row_height * min(len(rows) + 1, MAXIMUM_ROWS)  # [px]
        if self._table_area.height() != height:
            self._table_area.setFixedHeight(height)
        needed = self.minimumSizeHint()  # [px] a plot or a row may have come
        if needed.height() > self.height():
            self.resize(self.width(), needed.height())

    def _names_of(self, index: int, probe: Probe, wavelength: float | None) -> tuple[str, ...]:
        """The name of a Probe, and the wavelength [m] if its curve is that of only one."""
        name = self._names.get(index, probe.name)
        return (name,) if wavelength is None else (name, wavelengths_text([wavelength]))

    def _colour_of(self, index: int, wavelength: float | None) -> QColor:
        """That of a Probe, or of the light of a wavelength [m]."""
        if wavelength is None:
            return probe_colour(index)
        return QColor(line_colour(light_colour(self._views.scene_shown, wavelength)))

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Leave and self._resizing is None:
            self.unsetCursor()
        return super().event(event)


def _within(place: QRect, area: QRect) -> QRect:
    """A place [px] moved, and made smaller if necessary, until it is inside an area."""
    size = place.size().boundedTo(area.size())
    left = min(max(place.left(), area.left()), area.right() + 1 - size.width())
    top = min(max(place.top(), area.top()), area.bottom() + 1 - size.height())
    return QRect(QPoint(left, top), size)


def _remembered_place(value: object) -> QRect | None:
    """The place [px] in the settings, if it is one, and enough of the title bar can be seen there
    on one of the present screens to take hold of it."""
    if not (
        isinstance(value, list) and len(value) == 4 and all(type(each) is int for each in value)
    ):
        return None
    if max(abs(each) for each in value) > LARGEST_PLACE:
        return None
    place = QRect(*value)
    place.setSize(place.size().expandedTo(MINIMUM_SIZE))
    title = QRect(place.left(), place.top(), place.width(), VISIBLE_TITLE.height())  # [px]
    for screen in QGuiApplication.screens():
        area = screen.availableGeometry()  # [px]
        seen = (area & title).size()
        if seen.width() >= VISIBLE_TITLE.width() and seen.height() == title.height():
            return QRect(place.topLeft(), place.size().boundedTo(area.size()))
    return None
