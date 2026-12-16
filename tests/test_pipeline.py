"""End to end, against a rendered document.

These run real OCR when Tesseract is installed and skip otherwise, so
the suite stays useful on a machine without it — the logic tests in
test_ocr.py carry the important coverage either way.
"""

from __future__ import annotations

import shutil
from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from fieldscan.pipeline import extract
from fieldscan.template import parse

from .conftest import render_receipt

needs_tesseract = pytest.mark.skipif(
    shutil.which("tesseract") is None,
    reason="Tesseract is not installed",
)


# ----------------------------------------------------------------------
# with a stub reader — structure, not recognition
# ----------------------------------------------------------------------

def stub_reader(mapping):
    """Return canned text depending on the crop's size.

    Crops differ in height per field in the test template, which is
    enough to tell them apart without the reader knowing field names.
    """
    def read(image, psm):
        return mapping.get(image.shape[0], "")
    return read


def test_a_field_whose_region_is_unreadable_is_flagged_not_fatal(receipt_template_dict):
    page = render_receipt()
    template = parse(receipt_template_dict)

    result = extract(page, template, reader=lambda image, psm: "")

    # Every field present, every one flagged, nothing raised.
    assert set(result.fields) == {"invoice_no", "date", "total"}
    assert result.needs_review == ["invoice_no", "date", "total"]
    assert all(f.value is None for f in result.fields.values())


def test_result_serialises_to_json_friendly_types(receipt_template_dict):
    page = render_receipt()
    template = parse(receipt_template_dict)
    result = extract(page, template, reader=lambda image, psm: "")

    payload = result.to_dict()
    assert payload["template"] == "acme-invoice"
    assert set(payload["fields"]) == {"invoice_no", "date", "total"}
    assert payload["fields"]["total"]["value"] is None


# ----------------------------------------------------------------------
# with real OCR
# ----------------------------------------------------------------------

@needs_tesseract
def test_reads_a_clean_document(receipt_template_dict):
    page = render_receipt()
    template = parse(receipt_template_dict)

    result = extract(page, template)

    assert result.fields["invoice_no"].value == "INV-2026-0042"
    assert result.fields["date"].value == date(2026, 3, 14)
    assert result.fields["total"].value == Decimal("1234.56")
    assert result.needs_review == []


@needs_tesseract
def test_agreement_is_high_on_clean_print(receipt_template_dict):
    page = render_receipt()
    template = parse(receipt_template_dict)

    result = extract(page, template)

    # Clean synthetic print should read identically through most
    # variants; if this drops, preprocessing has regressed.
    assert result.fields["total"].confidence > 0.5
    assert result.fields["total"].agreed


@needs_tesseract
def test_a_shifted_page_fails_without_an_anchor(receipt_template_dict, tmp_path):
    """Establishes the problem the anchor solves."""
    template = parse(receipt_template_dict)
    shifted = render_receipt(shift=(0, 90))

    result = extract(shifted, template)
    assert result.needs_review, "a 90px shift should break fixed regions"


@needs_tesseract
def test_an_anchor_recovers_a_shifted_page(receipt_template_dict, tmp_path):
    import cv2

    from .conftest import crop_anchor

    reference = render_receipt()
    anchor_path = tmp_path / "anchor.png"
    cv2.imwrite(str(anchor_path), crop_anchor(reference))

    spec = dict(receipt_template_dict)
    spec["anchor"] = {
        "image": "anchor.png",
        "expected": [0.20, 0.094],
        "threshold": 0.7,
    }
    template = parse(spec, base_dir=tmp_path)

    shifted = render_receipt(shift=(0, 90))
    result = extract(shifted, template)

    assert result.anchor_found is True
    assert result.fields["total"].value == Decimal("1234.56")
    assert result.fields["invoice_no"].value == "INV-2026-0042"


@needs_tesseract
def test_a_different_document_reads_its_own_values(receipt_template_dict):
    """Guards against a test that would pass on hardcoded output."""
    page = render_receipt(invoice_no="INV-2025-9001",
                          date_text="01.12.2025",
                          total="99,00")
    template = parse(receipt_template_dict)

    result = extract(page, template)

    assert result.fields["invoice_no"].value == "INV-2025-9001"
    assert result.fields["date"].value == date(2025, 12, 1)
    assert result.fields["total"].value == Decimal("99.00")
