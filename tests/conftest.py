"""Shared fixtures.

Test documents are generated rather than committed. A repository full
of binary fixture scans is awkward to review and impossible to tweak,
and generating them means a test can ask for a specific defect — a
three degree tilt, a shifted page — instead of needing someone to go
and scan one.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1000, 640


def _font(size: int) -> ImageFont.ImageFont:
    """A real TrueType face if one is installed, else the bitmap default.

    DejaVu ships with most Linux images and is what Pillow finds first;
    the fallback keeps the suite running on a machine without it, at
    the cost of OCR accuracy, which is why the end-to-end test is
    tolerant about exact strings.
    """
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_receipt(
    *,
    invoice_no: str = "INV-2026-0042",
    date_text: str = "14.03.2026",
    total: str = "1.234,56",
    shift: tuple[int, int] = (0, 0),
    rotate: float = 0.0,
) -> np.ndarray:
    """Draw a simple invoice as a BGR numpy array.

    ``shift`` moves the whole content, so alignment can be tested.
    ``rotate`` tilts it, so deskewing can be.
    """
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)

    dx, dy = shift
    title_font = _font(40)
    label_font = _font(22)
    value_font = _font(28)

    # The anchor: a solid bar with the company name, top left.
    draw.rectangle([40 + dx, 30 + dy, 360 + dx, 90 + dy], fill="black")
    draw.text((56 + dx, 40 + dy), "ACME LTD", font=title_font, fill="white")

    draw.text((620 + dx, 40 + dy), "Invoice number", font=label_font, fill="black")
    draw.text((620 + dx, 70 + dy), invoice_no, font=value_font, fill="black")

    draw.text((620 + dx, 140 + dy), "Date", font=label_font, fill="black")
    draw.text((620 + dx, 170 + dy), date_text, font=value_font, fill="black")

    draw.line([40 + dx, 260 + dy, 960 + dx, 260 + dy], fill="black", width=2)
    draw.text((40 + dx, 290 + dy), "Consulting services", font=label_font, fill="black")
    draw.text((40 + dx, 330 + dy), "Materials", font=label_font, fill="black")
    draw.line([40 + dx, 420 + dy, 960 + dx, 420 + dy], fill="black", width=2)

    draw.text((620 + dx, 450 + dy), "Total due", font=label_font, fill="black")
    draw.text((620 + dx, 480 + dy), total, font=value_font, fill="black")

    if rotate:
        image = image.rotate(rotate, expand=False, fillcolor="white",
                             resample=Image.BICUBIC)

    # PIL is RGB, OpenCV is BGR.
    return np.array(image)[:, :, ::-1].copy()


def crop_anchor(page: np.ndarray) -> np.ndarray:
    """The ACME bar, for use as an alignment template."""
    return page[30:90, 40:360].copy()


@pytest.fixture
def receipt() -> np.ndarray:
    return render_receipt()


@pytest.fixture
def receipt_template_dict() -> dict:
    """A template matching :func:`render_receipt`'s layout."""
    return {
        "name": "acme-invoice",
        "deskew": False,
        "fields": [
            {
                "name": "invoice_no",
                "region": [0.60, 0.10, 0.98, 0.17],
                "type": "pattern",
                "pattern": r"INV-\d{4}-\d{4}",
                "required": True,
            },
            {
                "name": "date",
                "region": [0.60, 0.25, 0.98, 0.33],
                "type": "date",
            },
            {
                "name": "total",
                "region": [0.60, 0.73, 0.98, 0.81],
                "type": "amount",
                "required": True,
                "min_agreement": 3,
            },
        ],
    }
