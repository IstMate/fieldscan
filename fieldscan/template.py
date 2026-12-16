"""Loading and checking a document template.

A template is a JSON file describing where the fields are, as fractions
of the page, plus how each should be parsed. Fractions rather than
pixels so that the same template works on a 150 DPI scan and a 600 DPI
one without a second thought.

Validation is strict and the errors name the offending field. A region
written as ``[0.1, 0.2, 0.05, 0.3]`` — x2 smaller than x1, from a
transposed pair — produces an empty crop, and an empty crop produces an
empty reading, and an empty reading looks exactly like a blank form.
That is a miserable thing to debug from the other end, so it is refused
at load time instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import fields as field_parsers


@dataclass(frozen=True)
class Region:
    """A rectangle on the page, as fractions of width and height."""

    x1: float
    y1: float
    x2: float
    y2: float

    def shifted(self, dx: float, dy: float) -> "Region":
        """Move the region by a fractional offset, clamped to the page."""
        def clamp(value: float) -> float:
            return min(1.0, max(0.0, value))

        return Region(clamp(self.x1 + dx), clamp(self.y1 + dy),
                      clamp(self.x2 + dx), clamp(self.y2 + dy))

    def pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Convert to integer pixel bounds for slicing."""
        return (int(self.x1 * width), int(self.y1 * height),
                int(self.x2 * width), int(self.y2 * height))


@dataclass(frozen=True)
class Field:
    """One field to extract."""

    name: str
    region: Region
    spec: dict[str, Any]

    @property
    def required(self) -> bool:
        return bool(self.spec.get("required", False))

    @property
    def min_agreement(self) -> int:
        """Per-field override of how many variants must agree.

        A total on an invoice deserves a higher bar than a free-text
        description, because a wrong total is a wrong payment while a
        wrong description is an inconvenience.
        """
        return int(self.spec.get("min_agreement", 2))

    @property
    def fold_confusions(self) -> bool:
        """Default on for numeric-ish types, off for prose."""
        if "fold_confusions" in self.spec:
            return bool(self.spec["fold_confusions"])
        return self.spec.get("type") in {"amount", "integer", "pattern"}

    def parser(self):
        return field_parsers.resolve({**self.spec, "name": self.name})


@dataclass(frozen=True)
class Anchor:
    """An alignment mark: an image, and where it ought to be."""

    image_path: Path
    expected: tuple[float, float]
    threshold: float = 0.75


@dataclass(frozen=True)
class Template:
    """A complete document description."""

    name: str
    fields: list[Field]
    anchor: Anchor | None = None
    scale: float = 2.0
    deskew: bool = True


def _check_region(raw: Any, where: str) -> Region:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        raise ValueError(f"{where}: 'region' must be [x1, y1, x2, y2]")

    try:
        x1, y1, x2, y2 = (float(v) for v in raw)
    except (TypeError, ValueError):
        raise ValueError(f"{where}: region values must be numbers") from None

    for label, value in (("x1", x1), ("y1", y1), ("x2", x2), ("y2", y2)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"{where}: {label}={value} is outside 0..1. "
                "Regions are fractions of the page, not pixels."
            )

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"{where}: region has no area (x1={x1}, y1={y1}, x2={x2}, y2={y2}). "
            "Check the corners are not transposed."
        )

    return Region(x1, y1, x2, y2)


def load(path: str | Path) -> Template:
    """Read a template from disk and validate it."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    return parse(data, base_dir=path.parent)


def parse(data: dict, *, base_dir: Path | None = None) -> Template:
    """Validate an already-decoded template object."""
    base_dir = base_dir or Path(".")

    name = data.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("template needs a non-empty 'name'")

    raw_fields = data.get("fields")
    if not isinstance(raw_fields, list) or not raw_fields:
        raise ValueError(f"template {name!r} defines no fields")

    seen: set[str] = set()
    parsed_fields: list[Field] = []

    for index, raw in enumerate(raw_fields):
        where = f"template {name!r}, field {index + 1}"

        if not isinstance(raw, dict):
            raise ValueError(f"{where}: must be an object")

        field_name = raw.get("name")
        if not isinstance(field_name, str) or not field_name:
            raise ValueError(f"{where}: missing 'name'")
        if field_name in seen:
            raise ValueError(f"{where}: duplicate field name {field_name!r}")
        seen.add(field_name)

        region = _check_region(raw.get("region"), f"{where} ({field_name})")

        spec = {k: v for k, v in raw.items() if k not in {"name", "region"}}
        # Resolving now means an unknown type or a missing pattern is an
        # error at load time, not halfway through a batch of documents.
        field_parsers.resolve({**spec, "name": field_name})

        parsed_fields.append(Field(field_name, region, spec))

    anchor = None
    if "anchor" in data:
        raw_anchor = data["anchor"]
        if not isinstance(raw_anchor, dict):
            raise ValueError(f"template {name!r}: 'anchor' must be an object")

        image = raw_anchor.get("image")
        expected = raw_anchor.get("expected")
        if not image:
            raise ValueError(f"template {name!r}: anchor needs an 'image' path")
        if (not isinstance(expected, (list, tuple))) or len(expected) != 2:
            raise ValueError(
                f"template {name!r}: anchor needs 'expected' as [x, y] fractions")

        anchor = Anchor(
            image_path=(base_dir / image),
            expected=(float(expected[0]), float(expected[1])),
            threshold=float(raw_anchor.get("threshold", 0.75)),
        )

    return Template(
        name=name,
        fields=parsed_fields,
        anchor=anchor,
        scale=float(data.get("scale", 2.0)),
        deskew=bool(data.get("deskew", True)),
    )
