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

**Another wavelength of a Source** also changes its ramp time or envelope width [s], which keeps its
number of Periods (``conversions.time_at_wavelength``). Both go into the Draft together, so they are
always shown for the same wavelength and become one Edit. With the Spectrum, the times count in
Periods of the Design Wavelength. A colour that was picked belongs to the Source's own wavelength
as a kind: choosing another kind forgets it, and another number doesn't.

**The Spectrum** changes as a list: each button makes one Edit. The last entry that is on can
neither be deleted nor switched off (``is_last_one_on``).

**Cementing.** Where two Lenses on an Optical Axis touch, ``cement`` gives one the surface of the
other: radius and conic constant, as one change. They are independent afterwards. If the Lens is
too thin or too high for that surface, the two values stay in the Draft like typed ones, with the
reason, so that the user can make it thicker or give up.

**Preferences** (``PanelPreferences``) belong to the panel and not to a Project: whether positions
are shown relative to the Scene's size, whether nodes move along when the Scene is resized, and
whether the wavelength or the frequency of a wave is typed. The other one of the two is locked.

**A Draft ends** when it becomes valid, when the user discards it (Esc, or undo), and when the
document changes under it: another node is selected, or the node itself is changed or deleted. The
mouse and the arrow keys only change its Pose, so a Draft of anything else stays.
"""

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from decimal import Decimal

from wave_dojo.app.conversions import (
    TIME_IN_PERIODS,
    periods_of,
    time_at_wavelength,
    time_signal_at_wavelength,
    wavelength_changes,
)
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
from wave_dojo.app.light_colours import (
    LONGEST_COLOURED,
    NANOMETRE,
    SHORTEST_COLOURED,
    automatic_colour,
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
    ToggleField,
    Unit,
    attribute,
    placed_fields,
    position_unit,
    spectrum_fields,
)
from wave_dojo.app.shape_handles import CONIC_OF
from wave_dojo.app.user_settings import UserSettings
from wave_dojo.model import (
    SPECTRUM,
    AxisEntry,
    Lens,
    Project,
    ProjectError,
    Scene,
    Source,
    SpectrumEntry,
    are_touching,
)
from wave_dojo.model.sources import TIME_SIGNAL_TYPES

WAVELENGTH_PATH: Path = ("wavelength",)  # of a Source
COLOUR_PATH: Path = ("colour",)  # of a Source
INFINITY_WORDS = ("∞", "inf", "infinity", "infinite")
_PREFERENCES_KEY = "properties_panel"  # in the user settings


@dataclass(frozen=True, kw_only=True)
class PanelPreferences:
    """How the panel works, remembered on this computer. Each has a ``PreferenceField``."""

    relative_positions: bool = False  # shown as fractions of the Scene's width and height
    scale_positions: bool = False  # nodes move along when the Scene is resized
    type_frequency: bool = False  # a wave's frequency is typed, instead of its wavelength

    @classmethod
    def read(cls, settings: UserSettings | None) -> "PanelPreferences":
        """The remembered preferences. What is missing or damaged is off."""
        stored = settings.read(_PREFERENCES_KEY) if settings is not None else None
        if not isinstance(stored, dict):
            return cls()
        return cls(**{name: stored.get(name) is True for name in asdict(cls())})


@dataclass(frozen=True, kw_only=True)
class TouchingSurface:
    """The surface of another Lens that touches one of the selected Lens."""

    name: str  # of the other Lens in the Project tree
    side: str  # which of its surfaces: "front" or "rear"
    radius: float  # [m]
    conic: float  # [-]
    is_same: bool  # the selected Lens has the same surface there already


class PropertyEditor:
    """See the module docstring.

    Args:
        document: the open Project. Call ``follow_document`` after each of its changes.
        on_change: called whenever something that the panel shows may be different, after the
            document's listeners.
        on_dropped: called with the labels of the fields whose Draft was lost because another
            node was selected or the node was changed.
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
        return self._text_of(placed.field, self.value(placed.value_path))

    def _text_of(self, field: Field, value: object) -> str:
        if isinstance(field, TextField):
            return value
        if self._is_a_word(field, value):
            return field.special.shown
        return field_text(self._shown_number(field, value))

    def _is_a_word(self, field: NumberField, value: object) -> bool:
        """Whether a value is shown as a word and not as a number: ∞, 25% of RAM."""
        special = field.special
        return special is not None and value == special.value

    def _shown_number(self, field: NumberField, value: object) -> float | Decimal:
        """A stored value in the field's unit."""
        unit = self._unit(field)
        return unit.to_shown(self._number(field, value), self._wavelength_for(unit))

    def _number(self, field: NumberField, value: object) -> object:
        """The stored value, with the Design Wavelength for a Source without its own."""
        if field.follows_design_wavelength and not isinstance(value, float):
            return self._design_wavelength
        return value

    def _unit(self, field: NumberField) -> Unit:
        """The unit in which a field is shown and typed now."""
        if field.extent is None:
            return field.unit
        extent = getattr(self._project.scene, field.extent)  # [m]
        return position_unit(field.extent, extent, self.preferences.relative_positions)

    def unit_text(self, placed: PlacedField) -> str:
        """The unit beside a number, with its value in a second unit: "Periods (5.5 fs)". Or a
        remark, such as the name of a curve."""
        if placed.field.remark is not None:
            return "" if placed.path in self._texts else placed.field.remark(self._reader(placed))
        unit = self._unit(placed.field)
        value = self.value(placed.value_path)
        if unit.note is None or placed.path in self._texts or self.is_special(placed):
            return unit.symbol
        return f"{unit.symbol} {unit.note(value, self._wavelength_for(unit))}"

    def is_special(self, placed: PlacedField) -> bool:
        """Whether a number field has its special value: flat, collimated, constant."""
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
        """Whether a ToggleField can't be switched at the moment, or a NumberField is only shown:
        the frequency while the wavelength is typed, or the other way round."""
        if isinstance(placed.field, NumberField):
            typed = placed.field.typed_as_frequency
            return typed is not None and typed != self.preferences.type_frequency
        if not isinstance(placed.field, ToggleField):
            return False
        return placed.field.is_locked(self._reader(placed))

    def option_index(self, placed: PlacedField) -> int:
        """Which option of a ChoiceField is chosen."""
        value = self.value(placed.value_path)
        matches = [option.matches(value) for option in placed.field.options]
        return matches.index(True)

    def is_unapplied(self, placed: PlacedField) -> bool:
        """Whether a field shows something that the document doesn't have."""
        return placed.value_path in self._changes or placed.path in self._texts

    @property
    def _project(self) -> Project:
        return self._document.project

    @property
    def _design_wavelength(self) -> float:
        return self._project.scene.design_wavelength  # [m]

    @property
    def _source_wavelength(self) -> float:
        """The ``period_wavelength`` [m] of the selected Source, with what the Draft says that it
        emits. For other nodes, the Design Wavelength."""
        if not isinstance(self._base, Source):
            return self._design_wavelength
        return self._period_wavelength(self.value(WAVELENGTH_PATH))

    def _period_wavelength(self, emitted: float | str | None) -> float:
        """In Periods of which wavelength [m] the times of a Source count that emits this."""
        return emitted if isinstance(emitted, float) else self._design_wavelength

    def _wavelength_for(self, unit: Unit) -> float:
        """The wavelength [m] that a unit counts in."""
        return self._source_wavelength if unit.of_the_source else self._design_wavelength

    # ============================================
    # What the user does
    # ============================================

    def enter_text(self, placed: PlacedField, text: str) -> None:
        """The user typed a text into a field and left it, or pressed Enter."""
        field = placed.field
        if text == self.text(placed) or self.is_locked(placed):
            return
        if isinstance(field, TextField):
            self._change(placed, {placed.path: text.strip()})
            return
        try:
            value = self._value_of(placed, text)
        except ValueError as error:  # ProjectError is one, too
            self._forget_texts_of(placed.value_path)  # the newest text comes last
            self._texts[placed.path] = (text, f"{field.label}: {error}")
            self._touched[placed.path] = field.label
            self._apply_if_valid()
            return
        self._change(placed, {placed.value_path: value})

    def _forget_texts_of(self, value_path: Path) -> None:
        """Drop what was typed for a value, in whichever field."""
        for placed in self.fields():
            if placed.value_path == value_path and self._texts.pop(placed.path, None):
                if placed.path not in self._changes:
                    del self._touched[placed.path]
        self._texts.pop(value_path, None)  # a vertex coordinate, which isn't among the fields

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
            for value in self._present_values(placed.value_path):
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
            return to_model(number, self._wavelength_for(unit))
        except ProjectError:  # the conversions only refuse what isn't positive
            raise ValueError("the value must be greater than 0") from None
        except ArithmeticError:
            raise ValueError("the number is too large") from None

    def _present_values(self, path: Path) -> list[object]:
        """What a field has now, in the Draft and in the document."""
        values = [self.value(path)]
        if not self._is_replaced(path[:-1]):
            values.append(self._base_value(path))
        return [value for value in values if value != SPECTRUM]  # that is no number

    def _is_shown_as(self, field: NumberField, value: object, number: Decimal) -> bool:
        if self._is_a_word(field, value):
            return False
        return Decimal(field_text(self._shown_number(field, value))) == number

    def set_special(self, placed: PlacedField, on: bool) -> None:
        """The user pressed the button beside a number: flat, collimated, constant."""
        special = placed.field.special
        value = special.value if on else special.start(self._reader(placed), self._project)
        self._change(placed, {placed.path: value})

    def centre(self, placed: PlacedField) -> None:
        """The user pressed the button beside a position: put it at the middle of the Scene."""
        extent = getattr(self._project.scene, placed.field.extent)  # [m]
        self._change(placed, {placed.path: extent / 2})

    def touching_surface(self, placed: PlacedField) -> TouchingSurface | None:
        """What touches the surface whose radius a field shows, if that is another Lens on the same
        Optical Axis."""
        name = placed.path[-1]
        lens = self._base.element if isinstance(self._base, AxisEntry) else None
        if not isinstance(lens, Lens) or name not in ("radius_1", "radius_2"):
            return None
        entries = node_at(self._project, replace(self.path, attached_index=None)).entries
        own_index = self.path.attached_index
        is_front = name == "radius_1"
        other_index = own_index + (-1 if is_front else 1)
        if not 0 <= other_index < len(entries):
            return None
        other = entries[other_index].element
        gap = entries[max(own_index, other_index)].gap  # [m]
        if not isinstance(other, Lens) or not are_touching(gap, self._design_wavelength):
            return None
        radius, conic = (
            (other.radius_2, other.conic_2) if is_front else (other.radius_1, other.conic_1)
        )
        present = tuple(self.value((*placed.parent, each)) for each in (name, CONIC_OF[name]))
        return TouchingSurface(
            name=tree_names(self._project)[replace(self.path, attached_index=other_index)],
            side="rear" if is_front else "front",
            radius=radius,
            conic=conic,
            is_same=placed.path not in self._texts and present == (radius, conic),
        )

    def cement(self, placed: PlacedField) -> None:
        """The user pressed the button beside a radius: copy the surface that touches it."""
        touching = self.touching_surface(placed)
        if touching is not None:
            conic_path = (*placed.parent, CONIC_OF[placed.path[-1]])
            self._change(placed, {placed.path: touching.radius, conic_path: touching.conic})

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
            if isinstance(value, TIME_SIGNAL_TYPES):  # made for the Design Wavelength
                value = time_signal_at_wavelength(
                    value, self._design_wavelength, self._source_wavelength
                )
            self._change(placed, {placed.value_path: value})

    def shown_colour(self, placed: PlacedField) -> str:
        """The colour "#rrggbb" that a ColourField shows: the one picked, or the automatic one."""
        wavelength = self.value((*placed.parent, "wavelength"))  # [m]
        return self.value(placed.path) or automatic_colour(wavelength)

    def set_colour(self, placed: PlacedField, colour: str | None) -> None:
        """The user picked a colour "#rrggbb". None: it follows the wavelength again."""
        self._change(placed, {placed.path: colour})

    def spectrum(self, placed: PlacedField) -> tuple[SpectrumEntry, ...]:
        """The entries of a SpectrumField as they are typed."""
        return tuple(
            SpectrumEntry(
                **{
                    name: self.value(entry.path)
                    for name, entry in spectrum_fields(placed, index).items()
                }
            )
            for index in range(len(self.value(placed.path)))
        )

    def is_last_one_on(self, placed: PlacedField, index: int) -> bool:
        """Whether an entry of the Spectrum has to stay and stay on, as no other one is on."""
        entries = self.spectrum(placed)
        return not any(entry.enabled for entry in entries[:index] + entries[index + 1 :])

    def add_wavelength(self, placed: PlacedField) -> None:
        """Add an entry to the Spectrum, in the middle of the widest gap between those that are
        there, within the range that has colours, in whole nanometres."""
        entries = self.spectrum(placed)
        ends = (SHORTEST_COLOURED, LONGEST_COLOURED)  # [m]
        inside = [one.wavelength for one in entries if ends[0] < one.wavelength < ends[1]]  # [m]
        marks = sorted((*ends, *inside))  # [m]
        below, above = max(zip(marks, marks[1:], strict=False), key=lambda gap: gap[1] - gap[0])
        middle = float(f"{round((below + above) / 2 / NANOMETRE)}e-9")  # [m]
        self._change(placed, {placed.path: (*entries, SpectrumEntry(wavelength=middle))})

    def remove_wavelength(self, placed: PlacedField, index: int) -> None:
        if not self.is_last_one_on(placed, index):
            entries = self.spectrum(placed)
            self._change(placed, {placed.path: entries[:index] + entries[index + 1 :]})

    def switch_wavelength(self, placed: PlacedField, index: int, on: bool) -> None:
        """Switch an entry of the Spectrum on or off."""
        if on or not self.is_last_one_on(placed, index):
            self._change(placed, {spectrum_fields(placed, index)["enabled"].path: on})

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
        same_node = not opened and path == self.path
        if not (same_node and (base == self._base or self._leaves_the_draft_alone(base))):
            dropped = list(dict.fromkeys(self._touched.values()))
            self._clear()
            if dropped and not opened:
                self._on_dropped(dropped)
        self.path, self._base = path, base
        self._on_change()

    def _leaves_the_draft_alone(self, base: object) -> bool:
        """Whether the node was only switched off or on, moved or rotated, and the Draft has nothing
        to do with that."""
        before = self._base
        if isinstance(before, AxisEntry):
            element = replace(base.element, enabled=before.element.enabled)
            base = replace(base, element=element)
            if not any(path[0] == "gap" for path in (*self._changes, *self._texts)):
                base = replace(base, gap=before.gap)  # it was moved along its axis
            return base == before
        if getattr(before, "pose", None) is None:
            return False  # the Scene or the settings
        base = replace(base, enabled=before.enabled)
        if not any(path[0] == "pose" for path in (*self._changes, *self._texts)):
            base = replace(base, pose=before.pose)
        return base == before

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
        following = self._following_times(changes)
        if isinstance(self._base, Source) and WAVELENGTH_PATH in changes:
            if not isinstance(changes[WAVELENGTH_PATH], float):
                changes = {**changes, COLOUR_PATH: None}  # it has no wavelength of its own now
        for path, value in changes.items():
            self._forget_texts_of(path)
            for entries in (self._changes, self._texts, self._touched):
                for inside in [key for key in entries if key[: len(path)] == path]:
                    del entries[inside]
            self._put(path, value, placed.field.label)
        for path, value in following.items():  # what is typed in their fields stays
            self._changes.pop(path, None)
            self._put(path, value, self._touched.pop(path, placed.field.label))
        self._apply_if_valid()

    def _put(self, path: Path, value: object, label: str) -> None:
        """Put one new value into the Draft, unless the document has it."""
        if self._is_replaced(path) or self._base_value(path) != value:
            self._changes[path] = value
            self._touched[path] = label

    def _following_times(self, changes: dict[Path, object]) -> dict[Path, float]:
        """The ramp time or envelope width [s] of a Source that gets another wavelength: as many
        Periods as it is now."""
        if not isinstance(self._base, Source) or WAVELENGTH_PATH not in changes:
            return {}
        name = TIME_IN_PERIODS.get(type(self.value(("time_signal",))))
        if name is None:
            return {}
        path = ("time_signal", name)
        old = self._source_wavelength  # [m]
        new = self._period_wavelength(changes[WAVELENGTH_PATH])  # [m]
        time = self.value(path)  # [s]
        if not self._is_replaced(path[:-1]):
            # back to where it came from: the document's time, bit for bit
            base_wavelength = self._base.period_wavelength(self._design_wavelength)  # [m]
            base_time = self._base_value(path)  # [s]
            if new == base_wavelength and periods_of(time, old) == periods_of(base_time, new):
                return {path: base_time}
        return {path: time_at_wavelength(time, old, new)}

    def _apply_if_valid(self) -> None:
        self.message = ""
        if self._texts:
            _, reason = next(reversed(self._texts.values()))
            self.message = f"{reason}."
        elif self._changes:
            try:
                edit = self._edit()
            except ProjectError as error:
                self.message = in_words_of_the_panel(
                    str(error), self._project, self._source_wavelength
                )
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
    setting_the_grid = {CELLS_PER_WAVELENGTH, "design_wavelength", "spectrum"}
    if isinstance(owner, Scene) and values.keys() & setting_the_grid:
        cells = values.pop(CELLS_PER_WAVELENGTH, None)  # [-]
        wavelength = values.get("design_wavelength", owner.design_wavelength)  # [m]
        values |= wavelength_changes(owner, wavelength, cells, values.get("spectrum"))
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


def in_words_of_the_panel(
    message: str, project: Project, source_wavelength: float | None = None
) -> str:
    """The message of a ProjectError as the user should read it: with the labels of the fields
    instead of ``Lens.radius_1``, lengths in µm, and the names of elements.

    Args:
        message: of the ProjectError.
        project: the open Project.
        source_wavelength: what the selected Source emits [m], if one is selected.
    """
    fields = _labels()
    if match := _REFUSED_VALUE.fullmatch(message):
        class_name, name, rule, value = match.groups()
        field = fields.get(class_name, {}).get(name)
        if value.endswith("inf"):
            return f"{field.label if field else name} is too large."
        if isinstance(field, NumberField):
            wavelength = project.scene.design_wavelength  # [m]
            if field.unit.of_the_source and source_wavelength is not None:
                wavelength = source_wavelength
            shown = field.unit.to_shown(float(value), wavelength)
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
