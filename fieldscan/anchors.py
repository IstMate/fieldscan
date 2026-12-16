"""Finding a known mark on the page, so regions land where they should.

A template describes where a field sits as a fraction of the page: the
invoice number is at x 0.62-0.92, y 0.08-0.13. That holds right up
until someone feeds the scanner a sheet a few millimetres off, or
photographs the receipt instead of scanning it, and every region slides
off its field at once.

An anchor fixes that. You give the template a small image of something
that is always printed in the same place — a logo, a form code, a box
corner — and the page is matched against it. The offset between where
the anchor was expected and where it actually is gets applied to every
region on the page.

Template matching is the right tool here precisely because it is dumb
and fast: the anchor is a fixed bit of print reproduced identically on
every copy of the form, so there is no need for feature detection or
anything that could decide to be clever.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .preprocess import to_gray


@dataclass(frozen=True)
class AnchorMatch:
    """Where an anchor was found, in fractional page coordinates."""

    found: bool
    cx: float
    cy: float
    score: float

    @property
    def centre(self) -> tuple[float, float]:
        return self.cx, self.cy


def locate(
    page: np.ndarray,
    template: np.ndarray,
    *,
    threshold: float = 0.75,
) -> AnchorMatch:
    """Find ``template`` in ``page``.

    Returns the matched centre as a fraction of page width and height,
    plus the correlation score. ``found`` is True only when the score
    clears ``threshold``.

    Matching is done on greyscale: an anchor printed in colour still
    matches when the scanner's colour balance drifts, which it does
    between machines and as toner ages.

    The score is reported even when the match fails, because the number
    is the useful diagnostic. A score of 0.72 against a 0.75 threshold
    means "right mark, slightly different scan" and suggests lowering
    the threshold; a score of 0.2 means the anchor is not on this page
    at all, and no threshold will save it.
    """
    page_gray = to_gray(page)
    template_gray = to_gray(template)

    page_h, page_w = page_gray.shape[:2]
    tpl_h, tpl_w = template_gray.shape[:2]

    # matchTemplate requires the template to fit inside the image, and
    # raises rather than returning a poor score if it does not.
    if tpl_h > page_h or tpl_w > page_w:
        return AnchorMatch(False, 0.0, 0.0, 0.0)

    # A flat template has zero variance, and normalised cross-correlation
    # is undefined for it: OpenCV answers 1.0 against any flat patch of
    # the page, so a blank anchor image would "match" perfectly at the
    # top-left corner and silently throw every region off. An anchor has
    # to have some structure to be an anchor.
    if float(template_gray.std()) < 1.0:
        return AnchorMatch(False, 0.0, 0.0, 0.0)

    result = cv2.matchTemplate(page_gray, template_gray, cv2.TM_CCOEFF_NORMED)
    _, score, _, location = cv2.minMaxLoc(result)

    cx = (location[0] + tpl_w / 2.0) / page_w
    cy = (location[1] + tpl_h / 2.0) / page_h

    return AnchorMatch(bool(score >= threshold), cx, cy, float(score))


def load_template_image(path: str | Path) -> np.ndarray:
    """Read an anchor image from disk, with a useful error if missing.

    ``cv2.imread`` returns None for a missing or unreadable file instead
    of raising, which otherwise surfaces hundreds of lines later as an
    inscrutable error inside the matcher.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"anchor image not readable: {path}")
    return image


def offset_from(expected: tuple[float, float], match: AnchorMatch) -> tuple[float, float]:
    """How far the page has shifted, in fractional coordinates.

    Returns ``(0.0, 0.0)`` when the anchor was not found, so a failed
    match degrades to "use the template as written" rather than
    throwing every region somewhere arbitrary.
    """
    if not match.found:
        return 0.0, 0.0
    return match.cx - expected[0], match.cy - expected[1]
