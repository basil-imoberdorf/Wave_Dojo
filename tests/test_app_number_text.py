"""Reading typed numbers and showing numbers (SPEC §6)."""

import random
from decimal import Decimal

import pytest

from wave_dojo.app.number_text import field_text, format_memory, read_number, short_text


@pytest.mark.parametrize(
    ("text", "number", "unit"),
    [
        ("12.5", "12.5", ""),
        ("12,5", "12.5", ""),  # a decimal comma
        ("  12.5  ", "12.5", ""),
        ("\N{NO-BREAK SPACE}7\t", "7", ""),
        ("-3", "-3", ""),
        ("\N{MINUS SIGN}3", "-3", ""),
        ("+3", "3", ""),
        (".5", "0.5", ""),
        ("5.", "5", ""),
        ("1.5e-3", "0.0015", ""),
        ("1,5E3", "1500", ""),
        ("1000", "1000", ""),
        ("1 000", "1000", ""),
        ("1'000,25", "1000.25", ""),
        ("12\N{RIGHT SINGLE QUOTATION MARK}345\N{RIGHT SINGLE QUOTATION MARK}678", "12345678", ""),
        ("1,000", "1", ""),  # always decimal, and shown as 1 afterwards
        ("550 nm", "550", "nm"),
        ("550nm", "550", "nm"),
        ("30°", "30", "°"),
        ("0", "0", ""),
    ],
)
def test_typed_numbers(text, number, unit):
    assert read_number(text) == (Decimal(number), unit)


@pytest.mark.parametrize(
    "text",
    ["", "  ", "abc", "-", ".", ",", "e5", "1.2.3", "1,234.5", "1.234,5", "1 2", "12 3456", "--1"],
)
def test_nonsense_is_refused_with_a_sentence(text):
    with pytest.raises(ValueError, match="number"):
        read_number(text)


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (28.600000000000004, "28.6"),
        (30.000000000000004, "30"),
        (0.0, "0"),
        (-0.0, "0"),
        (-44.0, "-44"),
        (1234567.875, "1234567.875"),
        (1.5e-7, "1.5e-7"),
        (2.5e20, "2.5e20"),
        (float("inf"), "∞"),
        (1 / 3, "0.3333333333"),
    ],
)
def test_field_text(value, text):
    assert field_text(value) == text


def test_every_shown_number_can_be_read_back():
    rng = random.Random(4)
    for _ in range(2000):
        value = rng.uniform(-10, 10) * 10.0 ** rng.randint(-20, 20)
        number, rest = read_number(field_text(value))
        assert rest == "" and float(number) == pytest.approx(value, rel=1e-9)
        assert field_text(number) == field_text(value)


def test_short_text_and_memory():
    assert [short_text(value) for value in (0.055, 1.51852, 495.339, 12345.6, -0.25, 0.0)] == [
        "0.055",
        "1.519",
        "495.3",
        "12,346",
        "\N{MINUS SIGN}0.25",
        "0",
    ]
    assert format_memory(256 * 2**20) == "256 MiB" and format_memory(4 * 2**30) == "4.0 GiB"
