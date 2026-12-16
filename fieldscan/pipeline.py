"""Putting the pieces together: a page in, typed fields out.

The order matters and each step exists for a reason.

1. Deskew the whole page, not each crop. A crop of a tilted page has
   already lost the text that drifted outside it, so straightening
   afterwards cannot bring it back.
2. Locate the anchor and work out the offset, once per page.
3. For each field: shift its region by that offset, crop, read it
   through the consensus vote, then parse the agreed string.

Nothing here throws on a bad field. A document where one region came
back unreadable is still worth returning — with that field flagged —
because the alternative is a batch job that dies on page 400 and
reports nothing about the first 399.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import anchors
from .ocr import Reader, Reading, read_crop, tesseract_reader
from .preprocess import deskew as deskew_page
from .template import Field, Template


@dataclass
class FieldResult:
    """What came out of one field."""

    name: str
    value: Any
    raw: str
    confidence: float
    agreed: bool
    note: str = ""
    alternatives: list[tuple[str, int]] = dataclass_field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Read consistently and parsed cleanly."""
        return self.agreed and self.value is not None and not self.note


@dataclass
class DocumentResult:
    """What came out of one page."""

    template: str
    source: str
    fields: dict[str, FieldResult]
    anchor_score: float | None = None
    anchor_found: bool | None = None

    @property
    def needs_review(self) -> list[str]:
        """Fields a human should look at before this is trusted.

        A required field that did not come out cleanly, or any field
        whose variants disagreed. This is the list that decides whether
        a document can be posted automatically or has to be queued.
        """
        flagged = []
        for name, result in self.fields.items():
            if not result.ok:
                flagged.append(name)
        return flagged

    def to_dict(self) -> dict:
        return {
            "template": self.template,
            "source": self.source,
            "anchor": {"found": self.anchor_found, "score": self.anchor_score},
            "needs_review": self.needs_review,
            "fields": {
                name: {
                    "value": str(result.value) if result.value is not None else None,
                    "raw": result.raw,
                    "confidence": round(result.confidence, 3),
                    "agreed": result.agreed,
                    "note": result.note,
                }
                for name, result in self.fields.items()
            },
        }


def load_page(path: str | Path) -> np.ndarray:
    """Read an image from disk, with a clear error if it is not one."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(
            f"could not read {path} as an image "
            "(a PDF must be rendered to PNG or JPEG first)"
        )
    return image


def _extract_field(
    page: np.ndarray,
    field: Field,
    offset: tuple[float, float],
    reader: Reader,
    scale: float,
) -> FieldResult:
    height, width = page.shape[:2]
    region = field.region.shifted(*offset)
    x1, y1, x2, y2 = region.pixels(width, height)
    crop = page[y1:y2, x1:x2]

    if crop.size == 0:
        return FieldResult(
            name=field.name, value=None, raw="", confidence=0.0,
            agreed=False, note="region fell outside the page after alignment",
        )

    reading: Reading = read_crop(
        crop,
        reader,
        min_agreement=field.min_agreement,
        fold_confusions=field.fold_confusions,
        preprocess_options={"scale": scale},
    )

    value, note = field.parser()(reading.text)

    return FieldResult(
        name=field.name,
        value=value,
        raw=reading.text,
        confidence=reading.confidence,
        agreed=reading.agreed,
        note=note or ("" if reading.agreed else "variants disagreed"),
        alternatives=reading.alternatives,
    )


def extract(
    page: np.ndarray,
    template: Template,
    *,
    reader: Reader | None = None,
    source: str = "<memory>",
) -> DocumentResult:
    """Run a template over one page."""
    reader = reader or tesseract_reader()

    if template.deskew:
        page = deskew_page(page)

    offset = (0.0, 0.0)
    anchor_score: float | None = None
    anchor_found: bool | None = None

    if template.anchor is not None:
        anchor_image = anchors.load_template_image(template.anchor.image_path)
        match = anchors.locate(page, anchor_image,
                               threshold=template.anchor.threshold)
        anchor_score = match.score
        anchor_found = match.found
        offset = anchors.offset_from(template.anchor.expected, match)

    results = {
        field.name: _extract_field(page, field, offset, reader, template.scale)
        for field in template.fields
    }

    return DocumentResult(
        template=template.name,
        source=source,
        fields=results,
        anchor_score=anchor_score,
        anchor_found=anchor_found,
    )


def extract_file(
    path: str | Path,
    template: Template,
    *,
    reader: Reader | None = None,
) -> DocumentResult:
    """Convenience wrapper: load an image file and run the template."""
    return extract(load_page(path), template, reader=reader, source=str(path))
