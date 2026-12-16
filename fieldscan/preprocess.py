"""Image preparation for OCR.

Tesseract is far more sensitive to how an image is prepared than people
expect. The same crop can read perfectly after an upscale and a fixed
threshold, and come back as noise after an adaptive one. Which variant
wins depends on the scan: paper colour, lighting, JPEG artefacts, how
heavy the printer was that day.

Rather than guessing one pipeline and hoping, this module produces
several, and :mod:`fieldscan.ocr` reads the crop through all of them and
looks for agreement. The cost is a handful of extra OCR calls on a small
crop, which is cheap. The benefit is that a field only gets accepted
when independent preparations of the pixels say the same thing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class Variant:
    """One prepared version of a crop, with a name for reporting."""

    name: str
    image: np.ndarray


def to_gray(image: np.ndarray) -> np.ndarray:
    """Collapse to a single channel, whatever came in.

    Scans arrive as BGR, BGRA or already-grey depending on the source
    (a camera, a flatbed, a PDF page render), and every later step
    assumes one channel.
    """
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def upscale(image: np.ndarray, factor: float = 2.0) -> np.ndarray:
    """Enlarge with cubic interpolation.

    Tesseract wants roughly 300 DPI worth of pixels per character and
    degrades badly below that. Small text lifted out of a 150 DPI scan
    reads much better after a 2x cubic upscale, even though no new
    information is added: the interpolation gives the character shapes
    enough pixels for the classifier to work with.
    """
    if factor == 1.0:
        return image
    return cv2.resize(image, None, fx=factor, fy=factor,
                      interpolation=cv2.INTER_CUBIC)


def deskew(image: np.ndarray, max_angle: float = 10.0) -> np.ndarray:
    """Straighten a crooked scan.

    A page fed in at three degrees produces text whose baseline drifts
    across the crop, which both confuses the line finder and causes a
    fixed region to clip words at one end. The angle is estimated from
    the minimum-area rectangle around the dark pixels.

    Rotations beyond ``max_angle`` are ignored rather than applied: a
    large estimate almost always means the heuristic latched onto a
    border or a photograph, and rotating by it would make things worse.
    """
    gray = to_gray(image)

    # Dark text on light paper -> invert so the text is the foreground.
    _, mask = cv2.threshold(gray, 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(mask)
    if coords is None:
        return image

    angle = cv2.minAreaRect(coords)[-1]
    # OpenCV reports the angle in (0, 90]; map it to a small signed tilt.
    if angle > 45:
        angle -= 90

    if abs(angle) < 0.1 or abs(angle) > max_angle:
        return image

    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h),
                          flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def variants(
    crop: np.ndarray,
    *,
    scale: float = 2.0,
    fixed_levels: Sequence[int] = (120, 150, 180),
    include_adaptive: bool = True,
    include_inverted: bool = False,
) -> list[Variant]:
    """Produce the set of prepared images to OCR.

    Parameters
    ----------
    scale:
        Upscale factor applied before thresholding.
    fixed_levels:
        Global threshold levels to try. Three spread across the range
        covers faint print, normal print and heavy print without the
        cost of a sweep.
    include_adaptive:
        Adaptive thresholding handles uneven lighting — a photographed
        receipt with a shadow across one half — where a global level
        throws away a whole corner.
    include_inverted:
        For light text on a dark background (a stamped total, a dark
        table header). Off by default because on ordinary dark-on-light
        print it produces a confidently wrong reading, which is exactly
        the kind of variant that poisons a consensus.
    """
    gray = upscale(to_gray(crop), scale)

    out: list[Variant] = [Variant("gray", gray)]

    for level in fixed_levels:
        _, thresh = cv2.threshold(gray, level, 255, cv2.THRESH_BINARY)
        out.append(Variant(f"fixed{level}", thresh))

    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    out.append(Variant("otsu", otsu))

    if include_adaptive:
        adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, blockSize=31, C=10,
        )
        out.append(Variant("adaptive", adaptive))

    if include_inverted:
        _, inverted = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        out.append(Variant("inverted", inverted))

    return out


def iter_variants(crop: np.ndarray, **kwargs) -> Iterator[Variant]:
    """Lazy form of :func:`variants`, for callers that stop early."""
    yield from variants(crop, **kwargs)
