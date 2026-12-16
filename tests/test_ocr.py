"""The consensus vote — the part worth testing hardest.

These use a fake reader rather than Tesseract. The point is not whether
OCR works; it is whether the voting does the right thing when readings
disagree, which is precisely the situation that is hard to provoke on
demand with a real engine.
"""

from __future__ import annotations

import numpy as np
import pytest

from fieldscan.ocr import Reading, normalise, read_crop
from fieldscan.preprocess import Variant


def fake_variants(names):
    """Variants carrying a tiny dummy image; the reader ignores pixels."""
    blank = np.zeros((4, 4), dtype=np.uint8)
    return [Variant(name, blank) for name in names]


class SequenceReader:
    """Returns the next scripted string on each call, in order."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.index = 0

    def __call__(self, image, psm):
        if self.index >= len(self.outputs):
            return ""
        value = self.outputs[self.index]
        self.index += 1
        return value


# ----------------------------------------------------------------------
# normalisation
# ----------------------------------------------------------------------

def test_normalise_collapses_whitespace():
    assert normalise("  INV   2026\n0042 \t") == "INV 2026 0042"


def test_normalise_folds_lookalikes_inside_a_mostly_numeric_run():
    assert normalise("1O0", fold_confusions=True) == "100"
    assert normalise("45S", fold_confusions=True) == "455"


def test_normalise_leaves_words_alone_even_when_folding():
    """Blanket folding would turn every O into a zero, including in prose."""
    assert normalise("Sold", fold_confusions=True) == "Sold"
    assert normalise("Total due", fold_confusions=True) == "Total due"


def test_normalise_does_not_damage_a_mixed_reference():
    """The bug this rule exists for.

    "INV-2026-0042" is a valid reference. A naive fold rewrites it as
    "1NV-2026-0042", which then fails the very pattern check meant to
    validate it — the repair becomes the defect.
    """
    assert normalise("INV-2026-0042", fold_confusions=True) == "INV-2026-0042"


def test_normalise_is_conservative_on_an_evenly_split_run():
    """Half letters, half digits is a coin flip, so nothing is changed.

    The pattern parser rejects it downstream and the field is flagged,
    which is the honest outcome — better than guessing and being
    confidently wrong.
    """
    assert normalise("OO42", fold_confusions=True) == "OO42"


def test_folding_is_opt_in():
    assert normalise("1O0", fold_confusions=False) == "1O0"


# ----------------------------------------------------------------------
# the vote
# ----------------------------------------------------------------------

def test_agreement_requires_the_same_reading_twice():
    prepared = fake_variants(["a", "b"])
    # Two variants, one psm mode each -> two attempts, both agreeing.
    reader = SequenceReader(["1234.56", "1234.56"])

    reading = read_crop(np.zeros((4, 4), np.uint8), reader,
                        psm_modes=(6,), min_agreement=2, prepared=prepared)

    assert reading.agreed is True
    assert reading.text == "1234.56"
    assert reading.votes == 2
    assert reading.confidence == 1.0


def test_a_single_hallucination_does_not_win():
    """The failure mode this whole module exists to prevent.

    Four attempts: three produce junk that never repeats, one produces
    a plausible value. Accepting any hit would return the plausible
    value with full confidence. The vote refuses it instead.
    """
    prepared = fake_variants(["a", "b", "c", "d"])
    reader = SequenceReader(["9999.99", "~~x", "nnn", "   "])

    reading = read_crop(np.zeros((4, 4), np.uint8), reader,
                        psm_modes=(6,), min_agreement=2, prepared=prepared)

    assert reading.agreed is False
    assert reading.votes == 1
    assert reading.confidence < 0.5


def test_majority_wins_when_variants_disagree():
    prepared = fake_variants(["a", "b", "c"])
    reader = SequenceReader(["1234.56", "1234.56", "l234.56"])

    reading = read_crop(np.zeros((4, 4), np.uint8), reader,
                        psm_modes=(6,), min_agreement=2, prepared=prepared)

    assert reading.text == "1234.56"
    assert reading.votes == 2
    assert reading.agreed is True
    assert ("l234.56", 1) in reading.alternatives


def test_confusion_folding_turns_disagreement_into_agreement():
    """O/0 and l/1 differences should not split the vote on a number."""
    prepared = fake_variants(["a", "b"])
    reader = SequenceReader(["1O0", "100"])

    folded = read_crop(np.zeros((4, 4), np.uint8), reader,
                       psm_modes=(6,), min_agreement=2,
                       fold_confusions=True, prepared=prepared)
    assert folded.agreed is True
    assert folded.text == "100"


def test_blank_readings_are_not_votes():
    """An unreadable crop must not agree with itself."""
    prepared = fake_variants(["a", "b", "c"])
    reader = SequenceReader(["", "   ", "\n"])

    reading = read_crop(np.zeros((4, 4), np.uint8), reader,
                        psm_modes=(6,), min_agreement=2, prepared=prepared)

    assert reading.agreed is False
    assert reading.votes == 0
    assert reading.text == ""
    assert reading.confidence == 0.0


def test_raising_the_bar_rejects_a_two_vote_reading():
    """min_agreement is a per-field dial, and it must actually bite."""
    prepared = fake_variants(["a", "b", "c"])
    reader = SequenceReader(["42.00", "42.00", "rubbish"])

    lenient = read_crop(np.zeros((4, 4), np.uint8), reader,
                        psm_modes=(6,), min_agreement=2, prepared=prepared)
    assert lenient.agreed is True

    reader = SequenceReader(["42.00", "42.00", "rubbish"])
    strict = read_crop(np.zeros((4, 4), np.uint8), reader,
                       psm_modes=(6,), min_agreement=3, prepared=prepared)
    assert strict.agreed is False
    assert strict.text == "42.00"   # still reported, just not trusted


def test_every_variant_and_mode_is_tried():
    prepared = fake_variants(["a", "b", "c"])
    reader = SequenceReader([""] * 99)

    reading = read_crop(np.zeros((4, 4), np.uint8), reader,
                        psm_modes=(6, 7), prepared=prepared)

    assert reading.total == 6   # 3 variants x 2 modes


def test_sources_name_the_agreeing_combinations():
    prepared = fake_variants(["otsu", "fixed150"])
    reader = SequenceReader(["TOTAL", "TOTAL"])

    reading = read_crop(np.zeros((4, 4), np.uint8), reader,
                        psm_modes=(6,), min_agreement=2, prepared=prepared)

    assert reading.sources == ["otsu/psm6", "fixed150/psm6"]


def test_reader_exceptions_cost_one_vote_not_the_read():
    """A variant that blows up should be survivable."""
    class Flaky:
        def __init__(self):
            self.calls = 0

        def __call__(self, image, psm):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("engine fell over")
            return "OK"

    prepared = fake_variants(["a", "b", "c"])

    # read_crop does not catch reader errors itself; the supplied reader
    # is responsible, which is what tesseract_reader does. Verify the
    # contract by wrapping.
    flaky = Flaky()

    def guarded(image, psm):
        try:
            return flaky(image, psm)
        except RuntimeError:
            return ""

    reading = read_crop(np.zeros((4, 4), np.uint8), guarded,
                        psm_modes=(6,), min_agreement=2, prepared=prepared)

    assert reading.agreed is True
    assert reading.votes == 2
    assert reading.total == 3


def test_confidence_is_the_share_of_agreeing_attempts():
    reading = Reading(text="x", votes=3, total=12, agreed=True)
    assert reading.confidence == pytest.approx(0.25)
