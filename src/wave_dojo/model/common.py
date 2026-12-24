"""Shared building blocks of the model: constants, the error type, validation rules and Pose.

Every model class checks its own fields on construction (in ``__post_init__``) and raises
ProjectError with a message that names the class and the field. An impossible Project therefore
cannot exist in memory, whether it was built in code or loaded from a file.

A validation rule is a function ``rule(label, value) -> value`` that raises ProjectError when
the value is invalid and otherwise returns it in normalized form (for example an int as a float,
or a list as a tuple). ``check_fields`` applies rules to the fields of a frozen dataclass.
"""

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from numbers import Real

SPEED_OF_LIGHT = 299_792_458.0  # [m/s] exact by the SI definition of the metre

type Rule = Callable[[str, object], object]


class ProjectError(ValueError):
    """A Project, one of its parts, or a Project file is invalid."""


def check_fields(instance: object, rules: dict[str, Rule]) -> None:
    """Validate and normalize fields of a frozen dataclass instance in place.

    Args:
        instance: the dataclass instance, called from its ``__post_init__``.
        rules: field name -> rule. The rule's return value replaces the field's value.
    """
    class_name = type(instance).__name__
    for field_name, rule in rules.items():
        value = rule(f"{class_name}.{field_name}", getattr(instance, field_name))
        object.__setattr__(instance, field_name, value)  # frozen dataclass: bypass __setattr__


# ============================================
# Number rules
# ============================================


def number(label: str, value: object) -> float:
    """Any real number, including infinities. Booleans are rejected although Python counts them
    as integers."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ProjectError(f"{label} must be a number, got {value!r}")
    result = float(value)
    if math.isnan(result):
        raise ProjectError(f"{label} must be a number, got NaN")
    return result


def finite(label: str, value: object) -> float:
    result = number(label, value)
    if not math.isfinite(result):
        raise ProjectError(f"{label} must be finite, got {result!r}")
    return result


def positive(label: str, value: object) -> float:
    result = finite(label, value)
    if result <= 0.0:
        raise ProjectError(f"{label} must be > 0, got {result!r}")
    return result


def non_negative(label: str, value: object) -> float:
    result = finite(label, value)
    if result < 0.0:
        raise ProjectError(f"{label} must be >= 0, got {result!r}")
    return result


def nonzero(label: str, value: object) -> float:
    result = finite(label, value)
    if result == 0.0:
        raise ProjectError(f"{label} must be nonzero, got {result!r}")
    return result


def positive_or_infinite(label: str, value: object) -> float:
    """A positive number, or infinity (stored as +inf)."""
    result = number(label, value)
    if result <= 0.0:
        raise ProjectError(f"{label} must be > 0 (or infinite), got {result!r}")
    return result


def radius_of_curvature(label: str, value: object) -> float:
    """A surface radius [m]: nonzero, or infinite for a flat surface.

    Both infinities are stored as +inf, because the sign of a flat surface means nothing and a
    Project file stores a flat surface as null.
    """
    result = number(label, value)
    if result == 0.0:
        raise ProjectError(f"{label} must be nonzero (use infinity for a flat surface)")
    return math.inf if math.isinf(result) else result


def at_least(minimum: float) -> Rule:
    def rule(label: str, value: object) -> float:
        result = finite(label, value)
        if result < minimum:
            raise ProjectError(f"{label} must be >= {minimum}, got {result!r}")
        return result

    return rule


def within(minimum: float, maximum: float) -> Rule:
    def rule(label: str, value: object) -> float:
        result = finite(label, value)
        if not minimum <= result <= maximum:
            raise ProjectError(f"{label} must be within [{minimum}, {maximum}], got {result!r}")
        return result

    return rule


def whole_number(minimum: int, maximum: int) -> Rule:
    def rule(label: str, value: object) -> int:
        result = number(label, value)
        if not (minimum <= result <= maximum and result == math.floor(result)):
            raise ProjectError(
                f"{label} must be a whole number from {minimum} to {maximum:,}, got {result!r}"
            )
        return int(result)

    return rule


# ============================================
# Other rules
# ============================================


def boolean(label: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ProjectError(f"{label} must be True or False, got {value!r}")
    return value


def text(label: str, value: object) -> str:
    """Any text, also empty."""
    if not isinstance(value, str):
        raise ProjectError(f"{label} must be text, got {value!r}")
    return value


def colour(label: str, value: object) -> str:
    """A colour of the screen as "#rrggbb": red, green and blue from 00 to ff, in sRGB. Stored in
    lower case."""
    if not isinstance(value, str) or not re.fullmatch("#[0-9a-fA-F]{6}", value):
        raise ProjectError(f'{label} must be a colour like "#ff8000", got {value!r}')
    return value.lower()


def instance_of(types: type | object, description: str) -> Rule:
    """The value must be an instance of ``types`` (a class, a tuple of classes or a union)."""

    def rule(label: str, value: object) -> object:
        if not isinstance(value, types):
            raise ProjectError(f"{label} must be {description}, got {type(value).__name__}")
        return value

    return rule


def tuple_of(types: type | object, description: str) -> Rule:
    """A sequence whose items are all instances of ``types``, stored as a tuple."""

    def rule(label: str, value: object) -> tuple:
        if isinstance(value, str | bytes) or not isinstance(value, Sequence):
            raise ProjectError(f"{label} must be a sequence, got {type(value).__name__}")
        items = tuple(value)
        for index, item in enumerate(items):
            if not isinstance(item, types):
                raise ProjectError(
                    f"{label}[{index}] must be {description}, got {type(item).__name__}"
                )
        return items

    return rule


def enum_member[E: Enum](enum_class: type[E]) -> Rule:
    """A member of ``enum_class``, given as the member itself or as its value."""

    def rule(label: str, value: object) -> E:
        try:
            return enum_class(value)
        except ValueError:
            allowed = ", ".join(repr(member.value) for member in enum_class)
            raise ProjectError(f"{label} must be one of {allowed}, got {value!r}") from None

    return rule


def optional(inner: Rule) -> Rule:
    """None, or a value accepted by ``inner``."""

    def rule(label: str, value: object) -> object:
        return None if value is None else inner(label, value)

    return rule


# ============================================
# Pose
# ============================================


@dataclass(frozen=True)
class Pose:
    """Position and rotation of an Optical Element, Source or Probe in the Scene (SPEC §2).

    The angle turns the local frame counter-clockwise from the Scene's +x axis.
    """

    x: float = 0.0  # [m]
    y: float = 0.0  # [m]
    angle: float = 0.0  # [rad]

    def __post_init__(self) -> None:
        check_fields(self, {"x": finite, "y": finite, "angle": finite})

    def to_scene(self, local_x: float, local_y: float) -> tuple[float, float]:
        """Scene coordinates [m] of a point given in this Pose's local frame [m]."""
        cos_angle = math.cos(self.angle)
        sin_angle = math.sin(self.angle)
        return (
            self.x + cos_angle * local_x - sin_angle * local_y,
            self.y + sin_angle * local_x + cos_angle * local_y,
        )

    def to_local(self, scene_x: float, scene_y: float) -> tuple[float, float]:
        """The point in this Pose's local frame [m] of a point in Scene coordinates [m]."""
        cos_angle = math.cos(self.angle)
        sin_angle = math.sin(self.angle)
        offset_x = scene_x - self.x  # [m]
        offset_y = scene_y - self.y  # [m]
        return (
            cos_angle * offset_x + sin_angle * offset_y,
            -sin_angle * offset_x + cos_angle * offset_y,
        )
