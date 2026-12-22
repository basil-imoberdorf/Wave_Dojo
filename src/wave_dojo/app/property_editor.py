"""PropertyEditor: what typing in the Properties panel does (SPEC §6), without Qt.

It shows the values of the selected node as texts, takes what the user types, and turns it into
Edits of the document. The panel only passes both on.

**Values stay exact.** The document holds the numbers, the panel shows them rounded. A field whose
text is still the one shown, or the same number written differently (28.60 for 28.6), changes
nothing. Any other number is converted once, from the decimal digits as typed.

**The Draft** holds what is typed and not applied yet: ``_changes``, new values by their path within
the node, and ``_texts``, typed texts that aren't numbers. After every entry the editor builds the
node with all changes at once and puts it into the Project. If the model accepts that, it becomes
one Edit. If not, everything stays in the Draft, the Scene keeps its last valid state, and
``message`` says why in the model's own words (``in_words_of_the_panel`` replaces attribute names by
labels and metres by µm). A change back to the document's value leaves the Draft again.

**Preferences** (``PanelPreferences``) belong to the panel and not to a Project: whether positions
are shown relative to the Scene's size, and whether nodes move along when the Scene is resized.

**A Draft ends** when it becomes valid, when the user discards it (Esc, or undo), and when the
document changes under it: another node is selected, or the node itself is changed or deleted.
"""

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from decimal import Decimal

from wave_dojo.app.conversions import cell_size_from_resolution, cells_per_vacuum_wavelength
from wave_dojo.app.document import Document
from wave_dojo.app.edits import (
    Edit,
    NodePath,
    axis_entry_at,
    display_name,
    node_at,
    rename_node,
    replace_node,
    with_scaled_positions,
)
from wave_dojo.app.number_text import field_text, read_number, short_text
from wave_dojo.app.project_tree import placed_element_paths, tree_names
from wave_dojo.app.properties import (
    CELLS_PER_WAVELENGTH,
    FIELDS,
    MICROMETRE_SPELLINGS,
    MICROMETRES,
    Field,
    NumberField,
    Path,
    PlacedField,
    PreferenceField,
    Read,
    TextField,
    Unit,
    attribute,
    placed_fields,
    position_unit,
)
from wave_dojo.app.user_settings import UserSettings
from wave_dojo.model import Project, ProjectError, Scene

INFINITY_WORDS = ("∞", "inf", "infinity", "infinite")
_PREFERENCES_KEY = "properties_panel"  # in the user settings


@dataclass(frozen=True, kw_only=True)
class PanelPreferences:
    """How the panel works, remembered on this computer. Each has a ``PreferenceField``."""

    relative_positions: bool = False  # shown as fractions of the Scene's width and height
    scale_positions: bool = False  # nodes move along when the Scene is resized

    @classmethod
    def read(cls, settings: UserSettings | None) -> "PanelPreferences":
        """The remembered preferences. What is missing or damaged is off."""
        stored = settings.read(_PREFERENCES_KEY) if settings is not None else None
        if not isinstance(stored, dict):
            return cls()
        return cls(**{name: stored.get(name) is True for name in asdict(cls())})


class PropertyEditor:
    """See the module docstring.

    Args:
        document: the open Project. Call ``follow_document`` after each of its changes.
        on_change: called whenever something that the panel shows may be different, after the
            document's listeners.
        on_dropped: called with the labels of the fields whose Draft was lost because another
            node was selected.
        settings: where the preferences are remembered. None: nowhere.
    """

    def __init__(
        self,
        document: Document,
        on_change: Callable[[], None] = lambda: None,
        on_dropped: Callable[[list[str]], None] = lambda labels: None,
        settings: UserSettings | None = None,
    ) -> None:
        self._settings = settings
        self.preferences = PanelPreferences.read(settings)
        self._document = document
        self._on_change: Callable[[], None] = lambda: None  # not while it is being made
        self._on_dropped = on_dropped
        self.path: NodePath | None = None  # the node shown
        self.message = ""  # why the Draft isn't applied
        self._base: object = None  # the node as the document has it; an AxisEntry if attached
        self._clear()
        self.follow_document()
        self._on_change = on_change

    # ============================================
    # Reading
    # ============================================

    @property
    def has_draft(self) -> bool:
        """Whether something is typed that isn't applied."""
        return bool(self._changes or self._texts)

    def fields(self) -> tuple[PlacedField, ...]:
        """The fields of the selected node, the name first. They follow the kinds chosen in the
        Draft."""
        if self.path is None:
            return ()
        fields = placed_fields(type(self._base), self.value)
        return tuple(sorted(fields, key=lambda placed: not isinstance(placed.field, TextField)))

    def value(self, path: Path) -> object:
        """The value at a path within the node: the Draft's, or else the document's. An object of
        which only a part has changed is returned as it was."""
        value, rest = self._base, path
        for length in range(len(path), 0, -1):
            if path[:length] in self._changes:
                value, rest = self._changes[path[:length]], path[length:]
                break
        for name in rest:
            value = attribute(value, name)
        return value

    def _reader(self, placed: PlacedField) -> Read:
        """Reads the attributes beside a field."""
        return lambda name: self.value((*placed.parent, name))

    def text(self, placed: PlacedField) -> str:
        """What a text or number field shows."""
        if placed.path in self._texts:
            return self._texts[placed.path][0]
        return self._text_of(placed.field, self.value(placed.path))

    def _text_of(self, field: Field, value: object) -> str:
        if isinstance(field, TextField):
            return value
        if field.special is not None and value == field.special.value:
            return field.special.shown
        return field_text(self._unit(field).to_shown(value, self._wavelength))

    def _unit(self, field: NumberField) -> Unit:
        """The unit in which a field is shown and typed now."""
        if field.extent is None:
            return field.unit
        extent = getattr(self._project.scene, field.extent)  # [m]
        return position_unit(field.extent, extent, self.preferences.relative_positions)

    def unit_text(self, placed: PlacedField) -> str:
        """The unit beside a number, with its value in a second unit: "Periods (5.5 fs)"."""
        unit = self._unit(placed.field)
        value = self.value(placed.path)
        if unit.note is None or placed.path in self._texts or self.is_special(placed):
            return unit.symbol
        return f"{unit.symbol} {unit.note(value, self._wavelength)}"

    def is_special(self, placed: PlacedField) -> bool:
        """Whether a number field has its special value: flat, collimated, the default."""
        special = placed.field.special
        return (
            special is not None
            and placed.path not in self._texts
            and self.value(placed.path) == special.value
        )

    def is_on(self, placed: PlacedField) -> bool:
        """Whether a ToggleField or PreferenceField is on."""
        if isinstance(placed.field, PreferenceField):
            return getattr(self.preferences, placed.field.name)
        if placed.field.value is not None:
            return placed.field.value(self._reader(placed))
        return self.value(placed.path)

    def is_locked(self, placed: PlacedField) -> bool:
        """Whether a ToggleField can't be switched at the moment."""
        if isinstance(placed.field, PreferenceField):
            return False
        return placed.field.is_locked(self._reader(placed))

    def option_index(self, placed: PlacedField) -> int:
        """Which option of a ChoiceField is chosen."""
        value = self.value(placed.path)
        matches = [option.matches(value) for option in placed.field.options]
        return matches.index(True)

    def is_unapplied(self, placed: PlacedField) -> bool:
        """Whether a field shows something that the document doesn't have."""
        return placed.path in self._changes or placed.path in self._texts

    @property
    def _project(self) -> Project:
        return self._document.project

    @property
    def _wavelength(self) -> float:
        return self._project.scene.design_wavelength  # [m]

    # ============================================
    # What the user does
    # ============================================

    def enter_text(self, placed: PlacedField, text: str) -> None:
        """The user typed a text into a field and left it, or pressed Enter."""
        field = placed.field
        if text == self.text(placed):
            return
        if isinstance(field, TextField):
            self._change(placed, {placed.path: text.strip()})
            return
        try:
            value = self._value_of(placed, text)
        except ValueError as error:  # ProjectError is one, too
            self._texts.pop(placed.path, None)  # the newest text comes last
            self._texts[placed.path] = (text, f"{field.label}: {error}")
            self._touched[placed.path] = field.label
            self._apply_if_valid()
            return
        self._change(placed, {placed.path: value})

    def _value_of(self, placed: PlacedField, text: str) -> object:
        """The stored value for a typed number. Raises ValueError with the reason."""
        field = placed.field
        special = field.special
        words = text.strip().lower()
        if special is not None and words in (
            special.shown.lower(),
            special.label.lower(),
            *(INFINITY_WORDS if special.shown == "∞" else ()),
        ):
            return special.value
        number, typed_unit = read_number(text)
        unit = self._unit(field)
        if typed_unit in ("", unit.symbol):
            for value in self._present_values(placed.path):
                if self._is_shown_as(field, value, number):
                    return value  # as it was, bit for bit
            to_model = unit.to_model
        elif typed_unit in unit.others:
            to_model = unit.others[typed_unit]
        else:
            if not unit.symbol:
                raise ValueError(f"“{text.strip()}” is not a number")
            known = [symbol for symbol in unit.others if symbol not in MICROMETRE_SPELLINGS]
            raise ValueError(
                f"“{typed_unit}” is not a unit for it. Type the number in "
                + " or ".join((unit.symbol, *known))
            )
        try:
            return to_model(number, self._wavelength)
        except ProjectError:  # the conversions only refuse what isn't positive
            raise ValueError("the value must be greater than 0") from None
        except ArithmeticError:
            raise ValueError("the number is too large") from None

    def _present_values(self, path: Path) -> list[object]:
        """What a field has now, in the Draft and in the document."""
        values = [self.value(path)]
        if not self._is_replaced(path[:-1]):
            values.append(self._base_value(path))
        return values

    def _is_shown_as(self, field: NumberField, value: object, number: Decimal) -> bool:
        if field.special is not None and value == field.special.value:
            return False
        shown = Decimal(field_text(self._unit(field).to_shown(value, self._wavelength)))
        return shown == number

    def set_special(self, placed: PlacedField, on: bool) -> None:
        """The user pressed the button beside a number: flat, collimated, the default."""
        special = placed.field.special
        value = special.value if on else special.start(self._reader(placed), self._project)
        self._change(placed, {placed.path: value})

    def centre(self, placed: PlacedField) -> None:
        """The user pressed the button beside a position: put it at the middle of the Scene."""
        extent = getattr(self._project.scene, placed.field.extent)  # [m]
        self._change(placed, {placed.path: extent / 2})

    def switch(self, placed: PlacedField, on: bool) -> None:
        """The user switched a ToggleField or PreferenceField on or off."""
        if isinstance(placed.field, PreferenceField):
            self.preferences = replace(self.preferences, **{placed.field.name: on})
            if self._settings is not None:
                self._settings.write(_PREFERENCES_KEY, asdict(self.preferences))
            self._on_change()
            return
        changes = {placed.field.name: on}
        if placed.field.changes is not None:
            changes = placed.field.changes(on, self._reader(placed))
        self._change(placed, {(*placed.parent, name): value for name, value in changes.items()})

    def choose(self, placed: PlacedField, index: int) -> None:
        """The user chose an option of a ChoiceField. Another kind comes with its own starting
        values, and choosing the present one again changes nothing."""
        if index != self.option_index(placed):
            value = placed.field.options[index].make(self._project)
            self._change(placed, {placed.path: value})

    def vertices(self, placed: PlacedField) -> tuple[tuple[float, float], ...]:
        """The vertices [m] of a VerticesField as they are typed."""
        count = len(self.value(placed.path))
        return tuple(
            (self.value((*placed.path, index, 0)), self.value((*placed.path, index, 1)))
            for index in range(count)
        )

    def insert_vertex(self, placed: PlacedField, index: int) -> None:
        """Add a vertex in the middle of the side that follows a vertex."""
        vertices = self.vertices(placed)
        start, end = vertices[index], vertices[(index + 1) % len(vertices)]
        middle = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        self._change(
            placed, {placed.path: (*vertices[: index + 1], middle, *vertices[index + 1 :])}
        )

    def remove_vertex(self, placed: PlacedField, index: int) -> None:
        vertices = self.vertices(placed)
        self._change(placed, {placed.path: vertices[:index] + vertices[index + 1 :]})

    def discard(self) -> None:
        """Forget the Draft and show the document's values again."""
        self._clear()
        self._on_change()

    # ============================================
    # The Draft
    # ============================================

    def _clear(self) -> None:
        self._changes: dict[Path, object] = {}
        self._texts: dict[Path, tuple[str, str]] = {}  # what was typed, and what is wrong with it
        self._touched: dict[Path, str] = {}  # the labels of the fields the user changed
        self.message = ""

    def follow_document(self, opened: bool = False) -> None:
        """The document has changed: take over its selection and values.

        Args:
            opened: another Project was opened, so nobody needs to hear of a lost Draft.
        """
        path = self._document.selection
        base = None
        if path is not None:
            base = (axis_entry_at if path.is_attached else node_at)(self._project, path)
        if opened or path != self.path or base != self._base:
            dropped = list(dict.fromkeys(self._touched.values()))
            other_node = path != self.path
            self._clear()
            if dropped and other_node and not opened:
                self._on_dropped(dropped)
        self.path, self._base = path, base
        self._on_change()

    def _is_replaced(self, path: Path) -> bool:
        """Whether the Draft has another object at or above a path, such as another kind."""
        return any(path[:length] in self._changes for length in range(1, len(path) + 1))

    def _base_value(self, path: Path) -> object:
        """The document's value at a path."""
        value = self._base
        for name in path:
            value = attribute(value, name)
        return value

    def _change(self, placed: PlacedField, changes: dict[Path, object]) -> None:
        """Put new values into the Draft, and apply it if it is valid."""
        for path, value in changes.items():
            for entries in (self._changes, self._texts, self._touched):
                for inside in [key for key in entries if key[: len(path)] == path]:
                    del entries[inside]
            unchanged = not self._is_replaced(path) and self._base_value(path) == value
            if not unchanged:
                self._changes[path] = value
                self._touched[path] = placed.field.label
        self._apply_if_valid()

    def _apply_if_valid(self) -> None:
        self.message = ""
        if self._texts:
            _, reason = next(reversed(self._texts.values()))
            self.message = f"{reason}."
        elif self._changes:
            try:
                edit = self._edit()
            except ProjectError as error:
                self.message = in_words_of_the_panel(str(error), self._project)
            except ArithmeticError:
                self.message = "A number is too large or too small."
            else:
                self._clear()
                self._document.apply(edit)  # its listeners call follow_document
        self._on_change()

    def _edit(self) -> Edit:
        """The Edit with everything in the Draft. Raises ProjectError if that is impossible."""
        node = _rebuilt(self._base, self._changes)
        if isinstance(node, Scene) and self.preferences.scale_positions:
            node = with_scaled_positions(node, self._base.width, self._base.height)
        if [path[-1] for path in self._changes] == ["name"]:
            return rename_node(self._project, self.path, self._changes[next(iter(self._changes))])
        labels = set(self._touched.values())
        name = display_name(node_at(self._project, self.path))
        label = f"Change {labels.pop()} of {name}" if len(labels) == 1 else None
        return replace_node(self._project, self.path, node, label)


def _rebuilt(owner: object, changes: dict[Path, object]) -> object:
    """A model object or tuple with other values at some paths, checked by the model only once,
    when everything has been changed."""
    if () in changes:
        owner = changes[()]
    inside: dict[str | int, dict[Path, object]] = {}
    for path, value in changes.items():
        if path:
            inside.setdefault(path[0], {})[path[1:]] = value
    if not inside:
        return owner
    values = {name: _rebuilt(attribute(owner, name), part) for name, part in inside.items()}
    if isinstance(owner, tuple):
        return tuple(values.get(index, item) for index, item in enumerate(owner))
    if isinstance(owner, Scene) and values.keys() & {CELLS_PER_WAVELENGTH, "design_wavelength"}:
        # another Design Wavelength keeps the cells per wavelength (``with_design_wavelength``)
        cells = values.pop(CELLS_PER_WAVELENGTH, cells_per_vacuum_wavelength(owner))  # [-]
        wavelength = values.get("design_wavelength", owner.design_wavelength)  # [m]
        values["cell_size"] = cell_size_from_resolution(wavelength, cells)
    return replace(owner, **values)


# ============================================
# THE MODEL'S MESSAGES IN THE PANEL'S WORDS
# ============================================

_NUMBER = r"-?(?:\d+(?:\.\d+)?(?:e[+-]?\d+)?|inf)"
_LENGTH = re.compile(rf"(?<![\w.])({_NUMBER}) m\b")
_REFUSED_VALUE = re.compile(rf"(\w+)\.(\w+) (must be .*), got ({_NUMBER})")
_PLACED_ELEMENT = re.compile(r"placed Optical Element (\d+), an? \w+")


def _labels() -> dict[str, dict[str, Field]]:
    """The fields of every class by the names of the class and the attribute."""
    return {
        model_class.__name__: {entry.name: entry for entry in entries if isinstance(entry, Field)}
        for model_class, entries in FIELDS.items()
    }


def in_words_of_the_panel(message: str, project: Project) -> str:
    """The message of a ProjectError as the user should read it: with the labels of the fields
    instead of ``Lens.radius_1``, lengths in µm, and the names of elements."""
    fields = _labels()
    if match := _REFUSED_VALUE.fullmatch(message):
        class_name, name, rule, value = match.groups()
        field = fields.get(class_name, {}).get(name)
        if value.endswith("inf"):
            return f"{field.label if field else name} is too large."
        if isinstance(field, NumberField):
            shown = field.unit.to_shown(float(value), project.scene.design_wavelength)
            unit = field.unit.symbol
            message = f"{class_name}.{name} {rule}, not {short_text(float(shown))} {unit}".rstrip()

    message = _LENGTH.sub(
        lambda match: f"{short_text(float(MICROMETRES.to_shown(float(match[1]), 0.0)))} µm", message
    )

    def element_name(match: re.Match) -> str:
        paths = placed_element_paths(project)
        return tree_names(project)[paths[int(match[1])]]

    message = _PLACED_ELEMENT.sub(element_name, message)

    # the vertices are counted from 0 in the model and from 1 in the panel
    for pattern, words in (
        (r"Polygon\.vertices\[(\d+)\]", "Vertex {}"),
        (r"\bvertex (\d+)", "vertex {}"),
        (r"\bedge (\d+)", "the side after vertex {}"),
    ):
        message = re.sub(
            pattern, lambda match, words=words: words.format(int(match[1]) + 1), message
        )

    for class_name, by_name in fields.items():
        message = re.sub(
            rf"\b{class_name}\.(\w+)",
            lambda match, by_name=by_name: (
                by_name[match[1]].label if match[1] in by_name else match[0]
            ),
            message,
        )
    every_name = {
        name: field.label for by_name in fields.values() for name, field in by_name.items()
    }
    every_name |= {"cell_size": "cell size"}
    message = re.sub(r"\b[a-z]+(?:_[a-z0-9]+)+\b", lambda m: every_name.get(m[0], m[0]), message)
    for words, simpler in (
        ("must be > 0 (or infinite)", "must be greater than 0"),
        ("must be > 0", "must be greater than 0"),
        ("must be >= 0", "must be 0 or more"),
        ("must be >= 1.0", "must be at least 1"),
        (
            "must be nonzero (use infinity for a flat surface)",
            "can't be 0. For a flat surface, press Flat",
        ),
        ("must be nonzero", "can't be 0"),
    ):
        message = message.replace(words, simpler)
    message = re.sub(
        r"Design Wavelength \(needed by (.*)\) (\S+ µm) is outside the range of "
        r"the Material '(.*?)'",
        r"The Design Wavelength (\2) is outside the range of \3, the Material of \1",
        message,
    ).replace("CaF2", "CaF₂")  # as the Material's dropdown has it
    return message if message.endswith(".") else f"{message}."
