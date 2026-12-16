"""Turning a read string into a typed, checked value.

OCR gives you text. A field wants a date, an amount, a reference code.
The conversion is where most of the remaining errors are caught,
because a misread digit usually produces something that is not a valid
date or not a plausible total, and a parser that refuses is far more
useful than a pipeline that quietly reports the 31st of February.

Each parser returns ``(value, note)``. ``value`` is None when the text
could not be parsed, and ``note`` says why — that string ends up in the
output so a human reviewing a flagged field knows what went wrong
without rerunning anything.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any, Callable

Parser = Callable[[str], tuple[Any, str]]


# ----------------------------------------------------------------------
# text
# ----------------------------------------------------------------------

def parse_text(raw: str) -> tuple[str | None, str]:
    """Collapse whitespace and strip. Fails only on an empty reading."""
    cleaned = " ".join(raw.split())
    if not cleaned:
        return None, "empty"
    return cleaned, ""


# ----------------------------------------------------------------------
# amounts
# ----------------------------------------------------------------------

_CURRENCY = re.compile(r"[^\d.,\-]")
_TRAILING_SEP = re.compile(r"[.,](?=\d{3}\b)")


def parse_amount(raw: str) -> tuple[Decimal | None, str]:
    """Parse a monetary amount, handling both decimal conventions.

    ``1,234.56`` and ``1.234,56`` are the same number written by
    different halves of Europe, and a receipt does not say which it
    used. The rule applied here: whichever separator appears last is
    the decimal point, and the other is a thousands separator. That
    resolves every well-formed amount with both separators present.

    With only one separator it is ambiguous — ``1.234`` is either one
    thousand two hundred and thirty-four, or one and a bit. The tie is
    broken by grouping: exactly three digits after the separator means
    a thousands separator, anything else means a decimal point. That is
    the convention real documents follow, and when it is wrong the
    amount is out by a factor of a thousand, which downstream sanity
    checks catch loudly rather than silently.
    """
    text = _CURRENCY.sub("", raw).strip()
    if not text:
        return None, "no digits found"

    negative = text.startswith("-")
    text = text.lstrip("-")

    last_dot = text.rfind(".")
    last_comma = text.rfind(",")

    if last_dot >= 0 and last_comma >= 0:
        # Both present: the later one is the decimal separator.
        if last_dot > last_comma:
            text = text.replace(",", "")
        else:
            text = text.replace(".", "").replace(",", ".")
    elif last_comma >= 0:
        digits_after = len(text) - last_comma - 1
        text = text.replace(",", "") if digits_after == 3 else text.replace(",", ".")
    elif last_dot >= 0:
        digits_after = len(text) - last_dot - 1
        if digits_after == 3:
            text = text.replace(".", "")

    try:
        value = Decimal(text)
    except InvalidOperation:
        return None, f"not a number: {raw!r}"

    if negative:
        value = -value

    return value, ""


# ----------------------------------------------------------------------
# dates
# ----------------------------------------------------------------------

_DATE_FORMATS = (
    "%Y-%m-%d", "%Y.%m.%d", "%Y/%m/%d",
    "%d.%m.%Y", "%d/%m/%Y", "%d-%m-%Y",
    "%d %b %Y", "%d %B %Y",
    "%b %d %Y", "%B %d %Y",
    "%m/%d/%Y",
)

_DATE_CLEAN = re.compile(r"[^\w./\- ]")


def parse_date(raw: str, *, formats: tuple[str, ...] = _DATE_FORMATS) -> tuple[date | None, str]:
    """Parse a date, trying the common layouts in a deliberate order.

    Day-first formats are tried before ``%m/%d/%Y`` so that ``03/04/2026``
    resolves as 3 April rather than 4 March. That is a guess, and it is
    the right guess for European paperwork; a template for US documents
    should pass its own ``formats`` tuple rather than relying on it.

    ``strptime`` is doing the validation as well as the parsing here —
    it rejects the 31st of February, which is exactly the kind of value
    a single misread digit produces.
    """
    text = _DATE_CLEAN.sub("", raw).strip()
    text = " ".join(text.split())
    if not text:
        return None, "empty"

    for fmt in formats:
        try:
            return datetime.strptime(text, fmt).date(), ""
        except ValueError:
            continue

    return None, f"unrecognised date: {text!r}"


# ----------------------------------------------------------------------
# reference codes
# ----------------------------------------------------------------------

def make_pattern_parser(pattern: str) -> Parser:
    """Build a parser that accepts only text matching ``pattern``.

    For invoice numbers, order references, postcodes — anything with a
    known shape. The shape is the check: a reference that should read
    ``INV-2026-0042`` and comes back as ``1NV-2026-OO42`` fails here
    rather than being filed as a new customer.
    """
    compiled = re.compile(pattern)

    def parse(raw: str) -> tuple[str | None, str]:
        text = " ".join(raw.split())
        if not text:
            return None, "empty"
        match = compiled.search(text)
        if not match:
            return None, f"does not match {pattern!r}: {text!r}"
        return match.group(0), ""

    return parse


def parse_integer(raw: str) -> tuple[int | None, str]:
    """Pull a whole number out of a reading."""
    digits = re.sub(r"[^\d\-]", "", raw)
    if not digits or digits == "-":
        return None, "no digits found"
    try:
        return int(digits), ""
    except ValueError:
        return None, f"not an integer: {raw!r}"


# ----------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------

BUILTIN: dict[str, Parser] = {
    "text": parse_text,
    "amount": parse_amount,
    "date": parse_date,
    "integer": parse_integer,
}


def resolve(spec: dict) -> Parser:
    """Pick the parser for one field definition from a template."""
    kind = spec.get("type", "text")

    if kind == "pattern":
        pattern = spec.get("pattern")
        if not pattern:
            raise ValueError(
                f"field {spec.get('name')!r}: type 'pattern' needs a 'pattern'")
        return make_pattern_parser(pattern)

    if kind == "date" and spec.get("formats"):
        formats = tuple(spec["formats"])
        return lambda raw: parse_date(raw, formats=formats)

    try:
        return BUILTIN[kind]
    except KeyError:
        raise ValueError(
            f"field {spec.get('name')!r}: unknown type {kind!r}. "
            f"Known types: {', '.join(sorted(BUILTIN))}, pattern"
        ) from None
