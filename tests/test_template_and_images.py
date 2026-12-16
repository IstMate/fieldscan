"""Template validation, image preparation, and anchor alignment."""

from __future__ import annotations

import json

import numpy as np
import pytest

from fieldscan import anchors
from fieldscan.preprocess import deskew, to_gray, upscale, variants
from fieldscan.template import Region, load, parse

from .conftest import crop_anchor, render_receipt


# ----------------------------------------------------------------------
# template validation
# ----------------------------------------------------------------------

def test_a_valid_template_parses(receipt_template_dict):
    template = parse(receipt_template_dict)
    assert template.name == "acme-invoice"
    assert [f.name for f in template.fields] == ["invoice_no", "date", "total"]
    assert template.fields[2].min_agreement == 3


def test_transposed_corners_are_refused_at_load_time():
    """The bug this check exists for: an empty crop reads as a blank form."""
    bad = {
        "name": "t",
        "fields": [{"name": "f", "region": [0.8, 0.2, 0.3, 0.4]}],
    }
    with pytest.raises(ValueError, match="no area"):
        parse(bad)


def test_pixel_coordinates_are_refused():
    bad = {"name": "t", "fields": [{"name": "f", "region": [100, 200, 300, 400]}]}
    with pytest.raises(ValueError, match="fractions of the page"):
        parse(bad)


def test_duplicate_field_names_are_refused():
    bad = {
        "name": "t",
        "fields": [
            {"name": "total", "region": [0.1, 0.1, 0.2, 0.2]},
            {"name": "total", "region": [0.3, 0.3, 0.4, 0.4]},
        ],
    }
    with pytest.raises(ValueError, match="duplicate field name"):
        parse(bad)


def test_an_unknown_field_type_fails_at_load_not_mid_batch():
    bad = {
        "name": "t",
        "fields": [{"name": "f", "region": [0.1, 0.1, 0.2, 0.2], "type": "money"}],
    }
    with pytest.raises(ValueError, match="unknown type"):
        parse(bad)


def test_template_without_fields_is_refused():
    with pytest.raises(ValueError, match="no fields"):
        parse({"name": "t", "fields": []})


def test_load_reads_from_disk(tmp_path, receipt_template_dict):
    path = tmp_path / "t.json"
    path.write_text(json.dumps(receipt_template_dict), encoding="utf-8")
    assert load(path).name == "acme-invoice"


# ----------------------------------------------------------------------
# regions
# ----------------------------------------------------------------------

def test_region_shifts_and_clamps_to_the_page():
    region = Region(0.1, 0.1, 0.3, 0.3)

    moved = region.shifted(0.05, -0.05)
    assert moved.x1 == pytest.approx(0.15)
    assert moved.y1 == pytest.approx(0.05)

    # A shift that would push the region off the page is clamped, not
    # allowed to produce negative slice bounds.
    clamped = region.shifted(-0.5, -0.5)
    assert clamped.x1 == 0.0
    assert clamped.y1 == 0.0


def test_region_converts_to_pixels():
    assert Region(0.0, 0.5, 0.5, 1.0).pixels(1000, 640) == (0, 320, 500, 640)


# ----------------------------------------------------------------------
# preprocessing
# ----------------------------------------------------------------------

def test_to_gray_accepts_bgr_bgra_and_gray():
    assert to_gray(np.zeros((8, 8, 3), np.uint8)).ndim == 2
    assert to_gray(np.zeros((8, 8, 4), np.uint8)).ndim == 2
    assert to_gray(np.zeros((8, 8), np.uint8)).ndim == 2


def test_upscale_multiplies_both_dimensions():
    out = upscale(np.zeros((10, 20), np.uint8), 2.0)
    assert out.shape == (20, 40)


def test_variants_are_distinct_and_named():
    page = render_receipt()
    prepared = variants(page[100:200, 600:950], scale=2.0)

    names = [v.name for v in prepared]
    assert "otsu" in names and "adaptive" in names and "gray" in names
    assert len(names) == len(set(names))

    # Thresholded variants must actually differ from each other,
    # otherwise the consensus is counting the same read several times.
    fixed = [v.image for v in prepared if v.name.startswith("fixed")]
    assert not np.array_equal(fixed[0], fixed[-1])


def test_inverted_variant_is_opt_in():
    page = render_receipt()
    crop = page[100:200, 600:950]
    assert "inverted" not in [v.name for v in variants(crop)]
    assert "inverted" in [v.name for v in variants(crop, include_inverted=True)]


def test_deskew_straightens_a_tilted_page():
    """Text lines should line up with image rows after deskewing.

    Measured by how spiky the row-ink profile is. On a straight page
    each line of text fills its own rows completely, so the profile
    swings between "lots of ink" and "none". Tilt the page and every
    line smears across neighbouring rows, flattening the profile. A
    higher spread therefore means better alignment.
    """
    def row_profile_spread(image: np.ndarray) -> float:
        gray = to_gray(image).astype(np.float32)
        ink_per_row = (255.0 - gray).sum(axis=1)
        return float(ink_per_row.std())

    tilted = render_receipt(rotate=3.0)
    straightened = deskew(tilted)

    assert row_profile_spread(straightened) > row_profile_spread(tilted) * 1.05


def test_deskew_ignores_an_implausible_angle():
    """A wild estimate means the heuristic latched onto the wrong thing."""
    noise = np.random.default_rng(0).integers(0, 255, (120, 120), dtype=np.uint8)
    assert np.array_equal(deskew(noise, max_angle=0.0), noise)


# ----------------------------------------------------------------------
# anchors
# ----------------------------------------------------------------------

def test_anchor_is_found_where_it_was_drawn():
    page = render_receipt()
    match = anchors.locate(page, crop_anchor(page))

    assert match.found
    assert match.score > 0.95
    # The ACME bar spans x 40-360, y 30-90 on a 1000x640 page.
    assert match.cx == pytest.approx(0.20, abs=0.02)
    assert match.cy == pytest.approx(0.094, abs=0.02)


def test_anchor_tracks_a_shifted_page():
    reference = render_receipt()
    template_image = crop_anchor(reference)

    shifted = render_receipt(shift=(60, 40))
    match = anchors.locate(shifted, template_image)

    assert match.found
    dx, dy = anchors.offset_from((0.20, 0.094), match)
    assert dx == pytest.approx(60 / 1000, abs=0.015)
    assert dy == pytest.approx(40 / 640, abs=0.02)


def test_a_missing_anchor_reports_its_score_and_no_offset():
    page = render_receipt()
    rng = np.random.default_rng(7)
    unrelated = rng.integers(0, 255, (40, 80, 3), dtype=np.uint8)

    match = anchors.locate(page, unrelated)
    assert match.found is False
    # The offset degrades to zero so the template is used as written.
    assert anchors.offset_from((0.2, 0.1), match) == (0.0, 0.0)


def test_a_featureless_anchor_is_rejected_rather_than_matching_everywhere():
    """Normalised correlation is undefined on a flat patch.

    Without the variance guard OpenCV answers 1.0 against any uniform
    area, so a blank anchor would "match" at the top-left corner and
    quietly displace every region on the page.
    """
    page = render_receipt()
    flat = np.full((40, 80, 3), 127, np.uint8)

    match = anchors.locate(page, flat)
    assert match.found is False
    assert anchors.offset_from((0.2, 0.1), match) == (0.0, 0.0)


def test_an_oversized_anchor_does_not_raise():
    page = render_receipt()
    too_big = np.zeros((page.shape[0] + 10, page.shape[1] + 10, 3), np.uint8)
    assert anchors.locate(page, too_big).found is False
