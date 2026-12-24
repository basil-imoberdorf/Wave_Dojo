"""The Properties panel (SPEC §6): every property of the selected node, one line each, with the
values that follow from them below.

What the lines are, what typing means and what is wrong with it comes from ``PropertyEditor``
(``wave_dojo.app``). The widgets here show it and pass on what the user does. There is one ``_Line``
class per kind of field, and the list of lines is made anew only when other fields are to be shown.
Otherwise their widgets stay, with the cursor in them.

**When a typed value applies:** on Enter, on Tab, and when the user goes elsewhere (``TypedField``).
Enter also leaves the field, so that the keyboard belongs to the window again. Buttons and dropdowns
don't take the keyboard when clicked, so they first call ``finish_typing``, and so does the window
before it saves, closes, or changes the node.

**A Draft** is marked red, with the reason at the bottom of the panel, where it stays in sight and
doesn't move the fields.
"""

from collections.abc import Callable

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QPainter,
    QPaintEvent,
    QPalette,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from wave_dojo.app import (
    DerivedValues,
    Document,
    PropertyEditor,
    UserSettings,
    tree_names,
    type_name,
)
from wave_dojo.app.edits import node_at
from wave_dojo.app.properties import (
    ChoiceField,
    ColourField,
    NumberField,
    Path,
    PlacedField,
    PreferenceField,
    SpectrumField,
    TextField,
    ToggleField,
    VerticesField,
    spectrum_fields,
    vertex_fields,
)
from wave_dojo.gui.project_tree import CROSSED_EYE, OPEN_EYE, draw_eye
from wave_dojo.gui.text_fields import TypedField
from wave_dojo.gui.view_header import ToggleButton

MARGIN = 8  # [px]
SPACING = 6  # [px]
ICON_SIZE = 16  # [px]
SWATCH_SIZE = QSize(26, 14)  # [px] a colour of light
EYE_BUTTON_WIDTH = 26  # [px]
SECTION_GAP = 10  # [px] above the heading of a section
WIDEST_LABEL = "Cells per wavelength"  # longer ones are wrapped
MINIMUM_FIELD_WIDTH = 60  # [px]
UNAPPLIED = QColor(112, 32, 32)  # behind what is typed but not applied
UNAPPLIED_TEXT = QColor(255, 235, 235)
WARNING = QColor(255, 190, 90)
MUTED = QColor(165, 165, 165)
HINT = "Select an entry in the Project tree to see and change its properties."


def _coloured(widget: QWidget, **colours: QColor) -> None:
    """Give a widget the application's palette with other colours, by the names of the roles."""
    palette = QPalette()
    for role, colour in colours.items():
        palette.setColor(QPalette.ColorRole[role], colour)
    widget.setPalette(palette)


def _wrapped(text: str) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)  # a name may contain < or &
    label.setWordWrap(True)
    return label


def centre_icon(widget: QWidget, extent: str, size: int) -> QIcon:
    """The Scene as a frame, with a dot on its vertical or horizontal centre line.

    Args:
        widget: gives the colour and the screen's pixel ratio.
        extent: "width" for the middle between left and right, "height" between bottom and top.
        size: edge length [px].
    """
    ratio = widget.devicePixelRatioF()
    pixmap = QPixmap(round(size * ratio), round(size * ratio))
    pixmap.setDevicePixelRatio(ratio)
    pixmap.fill(Qt.GlobalColor.transparent)
    colour = widget.palette().color(QPalette.ColorRole.ButtonText)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    middle = size / 2
    painter.setPen(QPen(MUTED, 1.0))
    painter.drawRect(QRectF(1.5, 1.5, size - 3.0, size - 3.0))
    painter.setPen(QPen(colour, 1.5))
    if extent == "width":
        painter.drawLine(QPointF(middle, 0.0), QPointF(middle, size))
    else:
        painter.drawLine(QPointF(0.0, middle), QPointF(size, middle))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(colour)
    painter.drawEllipse(QPointF(middle, middle), 0.2 * size, 0.2 * size)
    painter.end()
    return QIcon(pixmap)


class ElidedLabel(QLabel):
    """A line of text that is cut off with … where the room ends. The tooltip has all of it."""

    def __init__(self) -> None:
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def show_text(self, text: str) -> None:
        self.setText(text)
        self.setToolTip(text)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        painter = QPainter(self)
        mode = Qt.TextElideMode.ElideRight
        text = self.fontMetrics().elidedText(self.text(), mode, self.width())
        painter.drawText(self.rect(), self.alignment() | Qt.TextFlag.TextSingleLine, text)


class Dropdown(QComboBox):
    """A dropdown that leaves the mouse wheel to the panel, so that scrolling past it changes
    nothing, and the keyboard where it is when it is clicked."""

    def __init__(self) -> None:
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setMinimumContentsLength(6)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 (Qt override)
        event.ignore()


class EyeButton(QToolButton):
    """The eye of an entry of the Spectrum, like those in the Project tree."""

    def __init__(self) -> None:
        super().__init__()
        self.setCheckable(True)
        self.setFixedWidth(EYE_BUTTON_WIDTH)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt override)
        on = self.isChecked()
        painter = QPainter(self)
        painter.setOpacity(1.0 if self.isEnabled() else 0.4)
        draw_eye(painter, QRectF(self.rect()).center(), OPEN_EYE if on else CROSSED_EYE, not on)


class ColourButtons(QWidget):
    """The colour of the light of a wavelength: a button that shows it and asks for another one, and
    *Auto*, which lets it follow the wavelength again."""

    def __init__(self, panel: "PropertiesPanel", placed: PlacedField) -> None:
        super().__init__()
        self._panel, self._placed = panel, placed
        self.swatch = QToolButton()
        self.swatch.setIconSize(SWATCH_SIZE)
        self.swatch.setToolTip(placed.field.tooltip)
        self.swatch.clicked.connect(self._pick)
        self.automatic = ToggleButton()
        self.automatic.setText("Auto")
        self.automatic.setToolTip("Automatic: the colour follows the wavelength")
        self.automatic.clicked.connect(self._on_automatic)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(SPACING)
        for button in (self.swatch, self.automatic):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            layout.addWidget(button)
        self.shown = ""  # the colour of the swatch

    def _pick(self) -> None:
        self._panel.finish_typing()
        colour = self._panel.ask_for_colour(self._panel.editor.shown_colour(self._placed))
        if colour is not None:
            self._panel.editor.set_colour(self._placed, colour)

    def _on_automatic(self, on: bool) -> None:
        self._panel.finish_typing()
        # switched off, the colour stays as it is, and no longer follows
        colour = None if on else self._panel.editor.shown_colour(self._placed)
        self._panel.editor.set_colour(self._placed, colour)

    def refresh(self) -> None:
        editor = self._panel.editor
        self.automatic.setChecked(editor.value(self._placed.path) is None)
        colour = editor.shown_colour(self._placed)
        if colour != self.shown:
            self.shown = colour
            pixmap = QPixmap(SWATCH_SIZE)
            pixmap.fill(QColor(colour))
            self.swatch.setIcon(QIcon(pixmap))


# ============================================
# LINES
# One per field. ``refresh`` brings the widgets up to date with the PropertyEditor.
# ============================================


class _Line:
    """A field with its label in the first column of the grid."""

    def __init__(
        self, panel: "PropertiesPanel", grid: QGridLayout, row: int, placed: PlacedField
    ) -> None:
        self.panel = panel
        self.editor = panel.editor
        self.placed = placed
        self.label = _wrapped(placed.field.label)
        self.label.setToolTip(placed.field.tooltip)
        self.label.setFixedWidth(panel.label_width)
        grid.addWidget(self.label, row, 0)

    def typed_fields(self) -> list[TypedField]:
        """The text fields of the line, in the order of the Tab key."""
        return []

    def widget_for(self, path: Path) -> QWidget | None:
        """The widget that edits a path, to give it the keyboard back."""
        return None

    def refresh(self) -> None:
        raise NotImplementedError

    def _make_typed_field(self, placed: PlacedField) -> TypedField:
        field = TypedField()
        field.setMinimumWidth(MINIMUM_FIELD_WIDTH)
        field.setToolTip(placed.field.tooltip)
        field.committed.connect(lambda text: self.editor.enter_text(placed, text))
        field.entered.connect(lambda: self.panel.leave_field(field))
        field.escaped.connect(lambda: self.panel.escape(field))
        return field

    def _show_typed(self, field: TypedField, placed: PlacedField) -> None:
        field.show_text(self.editor.text(placed))
        self._mark(field, self.editor.is_unapplied(placed), "Base", "Text")

    def _mark(self, widget: QWidget, unapplied: bool, background: str, text: str) -> None:
        """Colour a widget red while it shows something that isn't applied."""
        if widget.property("unapplied") != unapplied:
            widget.setProperty("unapplied", unapplied)
            if unapplied:
                _coloured(widget, **{background: UNAPPLIED, text: UNAPPLIED_TEXT})
            else:
                _coloured(widget)


class _TextLine(_Line):
    """A name."""

    def __init__(self, panel, grid, row, placed) -> None:
        super().__init__(panel, grid, row, placed)
        self.field = self._make_typed_field(placed)
        grid.addWidget(self.field, row, 1, 1, 2)

    def typed_fields(self) -> list[TypedField]:
        return [self.field]

    def widget_for(self, path: Path) -> QWidget | None:
        return self.field if path == self.placed.path else None

    def refresh(self) -> None:
        self._show_typed(self.field, self.placed)


class _NumberLine(_TextLine):
    """A number with its unit, and a button for its special value (a flat surface), or one that
    centres a position. Beside the radius of a surface that touches another Lens, there is one that
    copies its surface."""

    def __init__(self, panel, grid, row, placed) -> None:
        super().__init__(panel, grid, row, placed)
        grid.addWidget(self.field, row, 1)  # only one column
        self.unit = QLabel()
        beside = QHBoxLayout()
        beside.setSpacing(SPACING)
        beside.addWidget(self.unit)
        beside.addStretch(1)
        self.special_button: ToggleButton | None = None
        special = placed.field.special
        if special is not None:
            self.special_button = ToggleButton()
            self.special_button.setText(special.label)
            self.special_button.setToolTip(special.tooltip)
            # without the keyboard, so that Tab goes from number to number: "∞" can be typed
            self.special_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.special_button.clicked.connect(self._on_special)
            beside.addWidget(self.special_button)
        self.centre_button: QToolButton | None = None
        extent = placed.field.extent
        if extent is not None:
            self.centre_button = QToolButton()
            self.centre_button.setIcon(centre_icon(self.centre_button, extent, ICON_SIZE))
            self.centre_button.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
            self.centre_button.setToolTip(f"Put it at the middle of the Scene's {extent}")
            self.centre_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.centre_button.clicked.connect(self._on_centre)
            beside.addWidget(self.centre_button)
        self.cement_button: QToolButton | None = None
        if placed.path[-1] in ("radius_1", "radius_2"):
            self.cement_button = QToolButton()
            self.cement_button.setText("Cement")
            self.cement_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.cement_button.clicked.connect(self._on_cement)
            self.cement_button.hide()
            beside.addWidget(self.cement_button)
        grid.addLayout(beside, row, 2)

    def _on_cement(self) -> None:
        self.panel.finish_typing()
        self.editor.cement(self.placed)

    def _show_cement_button(self) -> None:
        touching = self.editor.touching_surface(self.placed)
        self.cement_button.setVisible(touching is not None)
        if touching is None:
            return
        self.cement_button.setEnabled(not touching.is_same)
        self.cement_button.setToolTip(
            f"This surface has the same curve as the {touching.side} of {touching.name}, "
            "which it touches."
            if touching.is_same
            else f"Give this surface the curve of the {touching.side} of {touching.name},\n"
            "which it touches: the same radius and conic constant. Then nothing is between them.\n"
            "Afterwards each can be changed on its own."
        )

    def _on_centre(self) -> None:
        self.panel.finish_typing()
        self.editor.centre(self.placed)

    def _on_special(self, on: bool) -> None:
        self.panel.finish_typing()
        self.editor.set_special(self.placed, on)

    def refresh(self) -> None:
        super().refresh()
        only_shown = self.editor.is_locked(self.placed)
        if only_shown and self.field.hasFocus():
            self.field.clearFocus()  # otherwise Qt hands the keyboard to some other widget
        self.field.setEnabled(not only_shown)
        self.unit.setText(self.editor.unit_text(self.placed))
        if self.special_button is not None:
            self.special_button.setChecked(self.editor.is_special(self.placed))
        if self.cement_button is not None:
            self._show_cement_button()


class _ToggleLine(_Line):
    """On or off."""

    def __init__(self, panel, grid, row, placed) -> None:
        super().__init__(panel, grid, row, placed)
        self.button = ToggleButton()
        self.button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.button.setToolTip(placed.field.tooltip)
        self.button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.button.clicked.connect(self._on_clicked)
        grid.addWidget(self.button, row, 1)

    def _on_clicked(self, on: bool) -> None:
        self.panel.finish_typing()
        self.editor.switch(self.placed, on)

    def widget_for(self, path: Path) -> QWidget | None:
        return self.button if path == self.placed.path else None

    def refresh(self) -> None:
        on = self.editor.is_on(self.placed)
        self.button.setChecked(on)
        states = getattr(self.placed.field, "states", ("Off", "On"))
        self.button.setText(states[on])
        self.button.setEnabled(not self.editor.is_locked(self.placed))


class _ChoiceLine(_Line):
    """One of several kinds, or a text where there is only one."""

    def __init__(self, panel, grid, row, placed) -> None:
        super().__init__(panel, grid, row, placed)
        labels = [option.label for option in placed.field.options]
        self.box: Dropdown | None = None
        if len(labels) == 1:
            grid.addWidget(QLabel(labels[0]), row, 1, 1, 2)
            return
        self.box = Dropdown()
        self.box.addItems(labels)
        self.box.setToolTip(placed.field.tooltip)
        self.box.activated.connect(self._on_activated)
        grid.addWidget(self.box, row, 1, 1, 2)

    def _on_activated(self, index: int) -> None:
        self.panel.finish_typing()
        self.editor.choose(self.placed, index)

    def widget_for(self, path: Path) -> QWidget | None:
        return self.box if path == self.placed.path else None

    def refresh(self) -> None:
        if self.box is not None:
            self.box.setCurrentIndex(self.editor.option_index(self.placed))
            self._mark(self.box, self.editor.is_unapplied(self.placed), "Button", "ButtonText")


class _VerticesLine(_Line):
    """The vertices of a Polygon: a small table with a button to add a vertex after each one, and
    one to remove it."""

    def __init__(self, panel, grid, row, placed) -> None:
        super().__init__(panel, grid, row, placed)
        self.label.setText(f"{placed.field.label} (µm)")
        self.label.setAlignment(Qt.AlignmentFlag.AlignTop)
        table = QGridLayout()
        table.setSpacing(SPACING)
        for column, title in enumerate(("x", "y"), start=1):
            heading = QLabel(title)
            heading.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            table.addWidget(heading, 0, column)
            table.setColumnStretch(column, 1)
        self.cells: list[tuple[PlacedField, TypedField]] = []
        self.remove_buttons: list[QToolButton] = []
        self.add_buttons: list[QToolButton] = []
        for index in range(len(self.editor.vertices(placed))):
            table.addWidget(QLabel(str(index + 1)), index + 1, 0)
            for column, coordinate in enumerate(vertex_fields(placed, index), start=1):
                field = self._make_typed_field(coordinate)
                table.addWidget(field, index + 1, column)
                self.cells.append((coordinate, field))
            add = self._make_button("+", "Add a vertex in the middle of the side after this one")
            add.clicked.connect(lambda _=False, index=index: self._insert(index))
            remove = self._make_button("\N{MINUS SIGN}", "Remove this vertex")
            remove.clicked.connect(lambda _=False, index=index: self._remove(index))
            table.addWidget(add, index + 1, 3)
            table.addWidget(remove, index + 1, 4)
            self.add_buttons.append(add)
            self.remove_buttons.append(remove)
        grid.addLayout(table, row, 1, 1, 2)

    def _make_button(self, text: str, tooltip: str) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setToolTip(tooltip)
        button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        return button

    def _insert(self, index: int) -> None:
        self.panel.finish_typing()
        self.editor.insert_vertex(self.placed, index)

    def _remove(self, index: int) -> None:
        self.panel.finish_typing()
        self.editor.remove_vertex(self.placed, index)

    def typed_fields(self) -> list[TypedField]:
        return [field for _, field in self.cells]

    def widget_for(self, path: Path) -> QWidget | None:
        return next((field for placed, field in self.cells if placed.path == path), None)

    def refresh(self) -> None:
        whole_table = self.editor.is_unapplied(self.placed)
        for placed, field in self.cells:
            field.show_text(self.editor.text(placed))
            self._mark(field, whole_table or self.editor.is_unapplied(placed), "Base", "Text")
        for button in self.remove_buttons:
            button.setEnabled(len(self.remove_buttons) > 3)


class _ColourLine(_Line):
    """The colour of the light of a Source with a wavelength of its own."""

    def __init__(self, panel, grid, row, placed) -> None:
        super().__init__(panel, grid, row, placed)
        self.buttons = ColourButtons(panel, placed)
        grid.addWidget(self.buttons, row, 1, 1, 2, Qt.AlignmentFlag.AlignLeft)

    def refresh(self) -> None:
        self.buttons.refresh()


class _SpectrumLine(_Line):
    """The Spectrum: a line for each wavelength with its number, its colour, its eye and a button to
    delete it, and below them one to add another."""

    def __init__(self, panel, grid, row, placed) -> None:
        super().__init__(panel, grid, row, placed)
        self.label.hide()  # the heading above says it, and the table needs the room
        table = QGridLayout()
        table.setSpacing(SPACING)
        table.setColumnStretch(0, 1)
        self.fields: list[tuple[PlacedField, TypedField]] = []
        self.colours: list[ColourButtons] = []
        self.eyes: list[EyeButton] = []
        self.remove_buttons: list[QToolButton] = []
        for index in range(len(self.editor.spectrum(placed))):
            entry = spectrum_fields(placed, index)
            field = self._make_typed_field(entry["wavelength"])
            self.fields.append((entry["wavelength"], field))
            self.colours.append(ColourButtons(panel, entry["colour"]))
            eye = EyeButton()
            eye.clicked.connect(lambda on, index=index: self._switch(index, on))
            self.eyes.append(eye)
            remove = QToolButton()
            remove.setText("\N{MINUS SIGN}")
            remove.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            remove.clicked.connect(lambda _=False, index=index: self._remove(index))
            self.remove_buttons.append(remove)
            for column, widget in enumerate(
                (
                    field,
                    QLabel(entry["wavelength"].field.unit.symbol),
                    self.colours[-1],
                    eye,
                    remove,
                )
            ):
                table.addWidget(widget, index, column)
        self.add_button = QPushButton("Add wavelength")
        self.add_button.setToolTip(
            "Every wavelength that is on takes as much time and memory as the first,\n"
            "while a Source emits the Spectrum."
        )
        self.add_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.add_button.clicked.connect(self._add)
        table.addWidget(self.add_button, table.rowCount(), 0, 1, 5)
        grid.addLayout(table, row, 0, 1, 3)

    def _add(self) -> None:
        self.panel.finish_typing()
        self.editor.add_wavelength(self.placed)

    def _remove(self, index: int) -> None:
        self.panel.finish_typing()
        self.editor.remove_wavelength(self.placed, index)

    def _switch(self, index: int, on: bool) -> None:
        self.panel.finish_typing()
        self.editor.switch_wavelength(self.placed, index, on)

    def typed_fields(self) -> list[TypedField]:
        return [field for _, field in self.fields]

    def widget_for(self, path: Path) -> QWidget | None:
        return next((field for placed, field in self.fields if placed.path == path), None)

    def refresh(self) -> None:
        whole_table = self.editor.is_unapplied(self.placed)
        entries = self.editor.spectrum(self.placed)
        for index, (placed, field) in enumerate(self.fields):
            field.show_text(self.editor.text(placed))
            self._mark(field, whole_table or self.editor.is_unapplied(placed), "Base", "Text")
            self.colours[index].refresh()
            is_on = entries[index].enabled
            has_to_stay = self.editor.is_last_one_on(self.placed, index)
            eye, remove = self.eyes[index], self.remove_buttons[index]
            eye.setChecked(is_on)
            eye.setEnabled(not (is_on and has_to_stay))
            remove.setEnabled(not has_to_stay)
            reason = "The last wavelength that is on has to stay"
            eye.setToolTip(
                reason if not eye.isEnabled() else f"Switch it {'off' if is_on else 'on'}"
            )
            remove.setToolTip(reason if has_to_stay else "Delete this wavelength")


_LINES = {
    TextField: _TextLine,
    NumberField: _NumberLine,
    ToggleField: _ToggleLine,
    PreferenceField: _ToggleLine,
    ChoiceField: _ChoiceLine,
    VerticesField: _VerticesLine,
    ColourField: _ColourLine,
    SpectrumField: _SpectrumLine,
}


# ============================================
# THE PANEL
# ============================================


class PropertiesPanel(QWidget):
    """See the module docstring. Call ``follow_document`` after every change of the document.

    Args:
        document: the open Project.
        calculate: returns the derived values of the selected node.
        settings: where the panel's preferences are remembered.
        ask_for_colour: asks the user for a colour "#rrggbb", starting with the one given. It
            returns None if they cancel.
    """

    draft_changed = Signal()  # there is a Draft now, or no longer
    draft_dropped = Signal(str)  # a sentence for the user

    def __init__(
        self,
        document: Document,
        calculate: Callable[[], DerivedValues],
        settings: UserSettings | None = None,
        ask_for_colour: Callable[[str], str | None] = lambda present: None,
    ) -> None:
        super().__init__()
        self._document = document
        self.ask_for_colour = ask_for_colour
        self._calculate = calculate
        self._lines: list[_Line] = []
        self._shape: object = None  # which lines there are
        self._had_draft = False
        self.label_width = self.fontMetrics().horizontalAdvance(WIDEST_LABEL) + SPACING  # [px]
        # a click beside the fields takes the keyboard from them, which applies what was typed
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)

        self.title = ElidedLabel()
        font = self.title.font()
        font.setBold(True)
        font.setPointSizeF(1.15 * font.pointSizeF())
        self.title.setFont(font)
        self.kind = ElidedLabel()
        _coloured(self.kind, WindowText=MUTED)
        self.hint = _wrapped(HINT)
        _coloured(self.hint, WindowText=MUTED)

        self._content = QWidget()
        self._content.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        content_layout = QVBoxLayout(self._content)
        content_layout.setContentsMargins(MARGIN, 0, MARGIN, MARGIN)
        content_layout.setSpacing(0)
        self._fields_box, self._calculated_box = QWidget(), QWidget()
        for box in (self._fields_box, self._calculated_box):
            content_layout.addWidget(box)
        content_layout.addStretch(1)
        self.scroll_area = QScrollArea()
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroll_area.setWidget(self._content)

        self.message = _wrapped("")
        self.discard_button = QPushButton("Discard")
        self.discard_button.setToolTip("Forget what is marked red (Esc)")
        self.discard_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.discard_button.clicked.connect(self.discard_draft)
        self.footer = QFrame()
        self.footer.setAutoFillBackground(True)
        _coloured(self.footer, Window=UNAPPLIED, WindowText=UNAPPLIED_TEXT)
        footer_layout = QHBoxLayout(self.footer)
        footer_layout.addWidget(self.message, stretch=1)
        footer_layout.addWidget(self.discard_button, 0, Qt.AlignmentFlag.AlignBottom)

        header = QVBoxLayout()
        header.setContentsMargins(MARGIN, MARGIN, MARGIN, 2)
        header.setSpacing(0)
        for widget in (self.title, self.kind, self.hint):
            header.addWidget(widget)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(header)
        layout.addWidget(self.scroll_area, stretch=1)
        layout.addWidget(self.footer)

        self.calculated = DerivedValues()
        self.editor = PropertyEditor(document, self._refresh, self._on_dropped, settings)
        self.follow_document()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 (Qt override)
        return QSize(200, 120)

    # ============================================
    # Showing
    # ============================================

    def follow_document(self, opened: bool = False) -> None:
        """The document has changed. ``opened``: another Project was opened."""
        self.editor.follow_document(opened)
        self.show_calculated()
        # lay the new lines out before they are painted, or they flash up squeezed
        QApplication.sendPostedEvents(self._content, QEvent.Type.LayoutRequest)

    @property
    def has_draft(self) -> bool:
        return self.editor.has_draft

    def _refresh(self) -> None:
        """Bring everything but the calculated values up to date with the editor."""
        editor = self.editor
        fields = editor.fields()
        list_lengths = [
            len(editor.value(placed.path))
            for placed in fields
            if isinstance(placed.field, VerticesField | SpectrumField)
        ]
        shape = (editor.path, list_lengths, [(placed.path, placed.field) for placed in fields])
        if shape != self._shape:
            self._rebuild(fields, same_node=self._shape is not None and self._shape[0] == shape[0])
            self._shape = shape
        for line in self._lines:
            line.refresh()

        project, path = self._document.project, editor.path
        self.hint.setVisible(path is None)
        self.title.setVisible(path is not None)
        self.kind.setVisible(path is not None and path.index is not None)
        if path is not None:
            self.title.show_text(tree_names(project)[path])
            kind = type_name(node_at(project, path))
            self.kind.show_text(f"{kind} on an Optical Axis" if path.is_attached else kind)

        self.message.setText(f"Not applied yet. {editor.message}")
        self.footer.setVisible(editor.has_draft)
        if editor.has_draft != self._had_draft:
            self._had_draft = editor.has_draft
            self.draft_changed.emit()

    def _rebuild(self, fields: tuple[PlacedField, ...], same_node: bool) -> None:
        """Make all lines anew. If the node is the same (it got another kind of something), the
        keyboard stays with the field that has it, and the panel keeps its place."""
        focus_widget = QApplication.focusWidget()
        focused_path = next(
            (
                line.placed.path
                for line in self._lines
                if focus_widget is not None and line.widget_for(line.placed.path) is focus_widget
            ),
            None,
        )
        for line in self._lines:
            for field in line.typed_fields():
                field.setModified(False)  # what is still being typed goes with its field
        if focus_widget is not None and self._fields_box.isAncestorOf(focus_widget):
            focus_widget.clearFocus()  # otherwise Qt hands the keyboard to some other widget
        box = QWidget()
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(SPACING)
        grid.setVerticalSpacing(SPACING)
        grid.setColumnStretch(1, 1)
        self._lines = []
        for placed in fields:
            if placed.heading:
                grid.addWidget(_section_heading(placed.heading), grid.rowCount(), 0, 1, 3)
            line_class = _LINES[type(placed.field)]
            self._lines.append(line_class(self, grid, grid.rowCount(), placed))
        self._fields_box = self._replace_box(self._fields_box, box)
        if not same_node:
            self.scroll_area.verticalScrollBar().setValue(0)
        elif focused_path is not None:
            for line in self._lines:
                widget = line.widget_for(focused_path)
                if widget is not None:
                    widget.setFocus()

    def _replace_box(self, old: QWidget, new: QWidget) -> QWidget:
        """Put a new box of lines in the place of an old one, which may be calling us."""
        self._content.layout().replaceWidget(old, new)
        old.hide()
        old.deleteLater()
        return new

    def show_calculated(self) -> None:
        """Bring the derived values and warnings up to date."""
        calculated = self._calculate()
        if calculated == self.calculated:
            return
        self.calculated = calculated
        box = QWidget()
        grid = QGridLayout(box)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(SPACING)
        grid.setVerticalSpacing(SPACING)
        grid.setColumnStretch(1, 1)
        if calculated.values:
            grid.addWidget(_section_heading("Calculated"), 0, 0, 1, 2)
        for value in calculated.values:
            row = grid.rowCount()
            label, text = _wrapped(value.label), _wrapped(value.text)
            label.setFixedWidth(self.label_width)
            for column, widget in enumerate((label, text)):
                widget.setToolTip(value.tooltip)
                grid.addWidget(widget, row, column)
        if calculated.notes:
            grid.addWidget(_section_heading("Please note"), grid.rowCount(), 0, 1, 2)
        for note in calculated.notes:
            grid.addWidget(_wrapped(note), grid.rowCount(), 0, 1, 2)
        if calculated.warnings:
            grid.addWidget(_section_heading("Warnings"), grid.rowCount(), 0, 1, 2)
        for warning in calculated.warnings:
            label = _wrapped(f"• {warning}")  # loading the font that has ⚠ takes 0.16 s
            _coloured(label, WindowText=WARNING)
            grid.addWidget(label, grid.rowCount(), 0, 1, 2)
        self._calculated_box = self._replace_box(self._calculated_box, box)

    def _on_dropped(self, labels: list[str]) -> None:
        self.draft_dropped.emit(f"Not applied, because it was invalid: {', '.join(labels)}")

    # ============================================
    # What the user does
    # ============================================

    def finish_typing(self) -> None:
        """Apply what is typed in a field that still has the keyboard."""
        for line in tuple(self._lines):
            for field in line.typed_fields():
                field.commit()

    def discard_draft(self) -> None:
        """Forget what is typed and not applied."""
        for line in self._lines:
            for field in line.typed_fields():
                field.setModified(False)
        self.editor.discard()

    def leave_field(self, field: TypedField) -> None:
        """Enter: the keyboard belongs to the window again, unless there is something to
        correct."""
        if not self.has_draft:
            field.clearFocus()

    def escape(self, field: TypedField) -> None:
        """Esc with nothing being typed: discard the Draft, or leave the field."""
        if self.has_draft:
            self.discard_draft()
        else:
            field.clearFocus()


def _section_heading(text: str) -> QWidget:
    """A title with a line beside it."""
    heading = QWidget()
    layout = QHBoxLayout(heading)
    layout.setContentsMargins(0, SECTION_GAP, 0, 0)
    label = QLabel(text)
    font = label.font()
    font.setBold(True)
    label.setFont(font)
    rule = QFrame()
    rule.setFrameShape(QFrame.Shape.HLine)
    rule.setFrameShadow(QFrame.Shadow.Plain)
    _coloured(rule, WindowText=QColor(90, 90, 90))
    layout.addWidget(label)
    layout.addWidget(rule, stretch=1)
    return heading
