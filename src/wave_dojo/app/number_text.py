"""Numbers as text: what the user types into a field, and how numbers are shown (SPEC §6), and the
units that the interface shows them in.

Typed numbers are read as ``Decimal``, so that a change of unit (12.3 µm → 1.23e-05 m) can be exact
before the one rounding to a float. Reading is independent of the computer's language settings:

- a decimal comma counts like a decimal point,
- a space or an apostrophe may group digits by three (1 000 or 1'000), as in Switzerland. A comma
  may not, because 1,000 would be ambiguous,
- exponents (1.5e-3), a typographic minus sign, and spaces around the number are fine.
"""

import math
import re
from collections.abc import Sequence
from decimal import Decimal

SHOWN_DIGITS = 10  # [-] significant digits of a value in a field: enough to hide float noise only
MINUS = "\N{MINUS SIGN}"
MICROMETRE = 1e-6  # [m]
FEMTOSECOND = 1e-15  # [s]
MEBIBYTE = 2**20  # [byte]
GIBIBYTE = 2**30  # [byte]

_GROUP_SEPARATORS = " '\N{RIGHT SINGLE QUOTATION MARK}\N{NO-BREAK SPACE}\N{NARROW NO-BREAK SPACE}"
_NUMBER = re.compile(
    rf"""(?P<sign>[+\-{MINUS}]?)\s*
    (?P<whole>[0-9]{{1,3}}(?:[{_GROUP_SEPARATORS}][0-9]{{3}})+(?![0-9])|[0-9]*)
    (?:[.,](?P<fraction>[0-9]*))?
    (?:[eE](?P<exponent>[+\-{MINUS}]?[0-9]{{1,4}}))?
    (?P<rest>.*)""",
    re.VERBOSE | re.DOTALL,
)


def read_number(text: str) -> tuple[Decimal, str]:
    """The number at the start of a text, and what follows it, usually a unit, without spaces
    around it. Raises ValueError with a sentence for the user if there is no number."""
    text = text.strip()
    if not text:
        raise ValueError("a number is missing")
    match = _NUMBER.fullmatch(text)
    whole = re.sub(rf"[{_GROUP_SEPARATORS}]", "", match["whole"])
    fraction = match["fraction"] or ""
    rest = match["rest"].strip()
    if not whole + fraction:
        raise ValueError(f"“{text}” is not a number")
    if rest[:1].isdigit() or rest[:1] in (".", ","):
        raise ValueError(f"“{text}” is not a number. Write one thousand and a half as 1000.5")
    sign = "-" if match["sign"] in ("-", MINUS) else ""
    exponent = (match["exponent"] or "0").replace(MINUS, "-")
    return Decimal(f"{sign}{whole or '0'}.{fraction or '0'}e{exponent}"), rest


def field_text(value: float | Decimal) -> str:
    """A number as it is shown in a field: up to 10 significant digits, without the noise of
    floating-point arithmetic (28.6, not 28.600000000000004). ``read_number`` reads it back."""
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    text = f"{float(value):.{SHOWN_DIGITS}g}"
    mantissa, separator, exponent = text.partition("e")
    if separator:
        return f"{mantissa}e{int(exponent)}"
    return "0" if text == "-0" else text


def short_text(value: float) -> str:
    """A number for reading only, with 4 significant digits: "1.519", "0.055", "12,345"."""
    if not math.isfinite(value):
        return field_text(value)
    if 1000 <= abs(value) < 1e15:
        text = f"{value:,.0f}"
    else:
        text = field_text(float(f"{value:.4g}"))
    return text.replace("-", MINUS, 1) if value < 0 else text


def wavelengths_text(wavelengths: Sequence[float]) -> str:
    """One or several wavelengths [m] for reading: "0.55 µm", "0.63, 0.532 and 0.467 µm"."""
    *others, last = (short_text(wavelength / MICROMETRE) for wavelength in wavelengths)
    return f"{', '.join(others)} and {last} µm" if others else f"{last} µm"


def format_duration(duration: float) -> str:
    """A wall-clock duration [s] in words: "0.6 s", "42 s", "5 min", "2.5 h"."""
    if duration < 9.95:
        return f"{duration:.1f} s"
    if duration < 99.5:
        return f"{duration:.0f} s"
    if duration < 5970:
        return f"{duration / 60:.0f} min"
    return f"{duration / 3600:,.1f} h"


def format_memory(size: int) -> str:
    """A memory size [byte]: "256 MiB", "3.4 GiB"."""
    if size < GIBIBYTE:
        return f"{size / MEBIBYTE:.0f} MiB"
    return f"{size / GIBIBYTE:,.1f} GiB"
