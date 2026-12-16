"""Field parsers: the second line of defence after the vote."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from fieldscan.fields import (
    make_pattern_parser,
    parse_amount,
    parse_date,
    parse_integer,
    parse_text,
    resolve,
)


# ----------------------------------------------------------------------
# amounts
# ----------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("1234.56",      Decimal("1234.56")),
    ("1,234.56",     Decimal("1234.56")),   # UK/US grouping
    ("1.234,56",     Decimal("1234.56")),   # continental grouping
    ("€ 1.234,56",   Decimal("1234.56")),   # currency symbol stripped
    ("CHF 89.90",    Decimal("89.90")),
    ("1 234,56",     Decimal("1234.56")),   # space grouping
    ("-45,00",       Decimal("-45.00")),
    ("0,99",         Decimal("0.99")),
])
def test_amount_handles_both_separator_conventions(raw, expected):
    value, note = parse_amount(raw)
    assert note == ""
    assert value == expected


def test_amount_treats_a_lone_three_digit_group_as_thousands():
    """'1.234' is a thousands separator; '1.23' is a decimal point."""
    assert parse_amount("1.234")[0] == Decimal("1234")
    assert parse_amount("1.23")[0] == Decimal("1.23")
    assert parse_amount("1,234")[0] == Decimal("1234")


def test_amount_rejects_text():
    value, note = parse_amount("Total due")
    assert value is None
    assert "no digits" in note


# ----------------------------------------------------------------------
# dates
# ----------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("2026-03-14",    date(2026, 3, 14)),
    ("14.03.2026",    date(2026, 3, 14)),
    ("14/03/2026",    date(2026, 3, 14)),
    ("2026.03.14",    date(2026, 3, 14)),
    ("14 Mar 2026",   date(2026, 3, 14)),
])
def test_date_accepts_the_common_layouts(raw, expected):
    value, note = parse_date(raw)
    assert note == ""
    assert value == expected


def test_date_prefers_day_first_for_ambiguous_slashes():
    assert parse_date("03/04/2026")[0] == date(2026, 4, 3)


def test_date_can_be_told_to_read_month_first():
    value, _ = parse_date("03/04/2026", formats=("%m/%d/%Y",))
    assert value == date(2026, 3, 4)


def test_date_rejects_an_impossible_day():
    """A single misread digit often lands here; it must not pass."""
    value, note = parse_date("31.02.2026")
    assert value is None
    assert "unrecognised" in note


def test_date_rejects_noise():
    assert parse_date("~~~")[0] is None


# ----------------------------------------------------------------------
# patterns and integers
# ----------------------------------------------------------------------

def test_pattern_parser_accepts_a_matching_reference():
    parse = make_pattern_parser(r"INV-\d{4}-\d{4}")
    value, note = parse("  INV-2026-0042 ")
    assert value == "INV-2026-0042"
    assert note == ""


def test_pattern_parser_rejects_a_misread_reference():
    parse = make_pattern_parser(r"INV-\d{4}-\d{4}")
    value, note = parse("1NV-2026-OO42")
    assert value is None
    assert "does not match" in note


def test_integer_strips_surrounding_text():
    assert parse_integer("Qty: 12 units")[0] == 12


def test_text_collapses_whitespace_and_refuses_empty():
    assert parse_text("  two   words ")[0] == "two words"
    assert parse_text("   ")[0] is None


# ----------------------------------------------------------------------
# resolution from a template spec
# ----------------------------------------------------------------------

def test_resolve_returns_the_right_parser():
    assert resolve({"type": "amount"})("9,99")[0] == Decimal("9.99")
    assert resolve({"type": "date"})("2026-01-02")[0] == date(2026, 1, 2)
    assert resolve({})("plain")[0] == "plain"


def test_resolve_rejects_an_unknown_type_by_name():
    with pytest.raises(ValueError, match="unknown type"):
        resolve({"name": "total", "type": "currency"})


def test_resolve_requires_a_pattern_for_pattern_fields():
    with pytest.raises(ValueError, match="needs a 'pattern'"):
        resolve({"name": "ref", "type": "pattern"})
