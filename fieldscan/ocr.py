"""Consensus OCR.

The central idea of this project.

The obvious way to improve a shaky OCR result is to try several
preprocessing variants and take any reading that looks plausible. That
is backwards. Each extra variant is another chance to hallucinate, so
OR-ing them together makes a confident wrong answer *more* likely, not
less. Pile on fifteen noisy reads and accept the first hit and you have
built a machine for producing false positives.

What actually helps is demanding agreement. A field is accepted only
when several independent preparations of the same pixels — different
thresholds, different page-segmentation modes — produce the *same*
normalised string. Genuine print survives that easily: it reads the
same whether you threshold it at 120 or at 180. Noise does not, because
noise reads differently every time.

The reader is injected rather than imported, so the consensus logic can
be tested without Tesseract installed and so a different engine can be
dropped in without touching this module.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import numpy as np

from .preprocess import Variant, variants as make_variants

# A reader takes a prepared image and a page-segmentation mode, and
# returns raw text.
Reader = Callable[[np.ndarray, int], str]


class _Engine(Protocol):
    def image_to_string(self, image, config: str) -> str: ...


def tesseract_reader(engine: _Engine | None = None) -> Reader:
    """Build a reader backed by pytesseract.

    Imported lazily so that importing :mod:`fieldscan.ocr` does not
    require Tesseract to be installed — useful in tests and in any
    deployment that supplies its own engine.
    """
    if engine is None:
        import pytesseract as engine  # type: ignore[no-redef]

    def read(image: np.ndarray, psm: int) -> str:
        try:
            return engine.image_to_string(image, config=f"--psm {psm}")
        except Exception:
            # A single failed variant must not sink the whole read; the
            # consensus simply has one fewer vote.
            return ""

    return read


# ----------------------------------------------------------------------
# normalisation
# ----------------------------------------------------------------------

_WS = re.compile(r"\s+")

# Glyph pairs Tesseract confuses in both directions.
_CONFUSIONS = str.maketrans({
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "|": "1", "!": "1",
    "S": "5", "s": "5",
    "B": "8",
    "Z": "2", "z": "2",
})

_RUN = re.compile(r"[0-9A-Za-z|!]+")


def _fold_run(run: str) -> str:
    """Fold a single alphanumeric run, but only if it is mostly digits.

    Blanket folding is tempting and wrong. Mapping every O to a zero
    turns the perfectly good reference "INV-2026-0042" into
    "1NV-2026-0042", which then fails its own pattern check — the fix
    for misreadings becomes a source of them.

    The deciding question is what the run is *meant* to be. A run with
    more digits than letters is a number that picked up a stray glyph,
    so folding repairs it. A run with more letters than digits is a
    word, and folding would wreck it. Runs that are already pure
    digits or pure letters are unaffected either way.
    """
    digits = sum(character.isdigit() for character in run)
    letters = sum(character.isalpha() for character in run)

    if digits > letters:
        return run.translate(_CONFUSIONS)
    return run


def normalise(text: str, *, fold_confusions: bool = False) -> str:
    """Reduce a raw reading to a comparable form.

    With ``fold_confusions`` the result is also the canonical reading:
    because the fold only touches runs that are already mostly digits,
    the folded string is a repair rather than a distortion, and is what
    the caller wants to parse.
    """
    cleaned = _WS.sub(" ", text).strip()
    if fold_confusions:
        cleaned = _RUN.sub(lambda match: _fold_run(match.group(0)), cleaned)
    return cleaned


# ----------------------------------------------------------------------
# the vote
# ----------------------------------------------------------------------

@dataclass
class Reading:
    """The outcome of reading one crop."""

    text: str
    """The agreed reading, or the best available one when nothing agreed."""

    votes: int
    """How many variant/mode combinations produced it."""

    total: int
    """How many combinations were tried."""

    agreed: bool
    """Whether ``votes`` reached the required threshold."""

    sources: list[str] = field(default_factory=list)
    """Which variant/mode combinations produced the agreed reading."""

    alternatives: list[tuple[str, int]] = field(default_factory=list)
    """Runner-up readings and their vote counts, strongest first."""

    @property
    def confidence(self) -> float:
        """Share of attempts that agreed, 0.0 to 1.0.

        Deliberately not Tesseract's own per-character confidence, which
        is notoriously willing to be certain about nonsense. Agreement
        across independent preparations is the more honest signal.
        """
        return self.votes / self.total if self.total else 0.0


def read_crop(
    crop: np.ndarray,
    reader: Reader,
    *,
    psm_modes: Sequence[int] = (6, 7),
    min_agreement: int = 2,
    fold_confusions: bool = False,
    preprocess_options: dict | None = None,
    prepared: Sequence[Variant] | None = None,
) -> Reading:
    """Read one crop through every variant and mode, and take the vote.

    Parameters
    ----------
    psm_modes:
        Tesseract page-segmentation modes. 6 treats the crop as a block
        of text, 7 as a single line. A field region is usually one or
        the other and the two disagree loudly when the region is wrong,
        which is itself useful information.
    min_agreement:
        How many combinations must produce the identical normalised
        string before the reading is accepted. Two is enough to kill
        most one-off hallucinations; raise it for fields where a wrong
        value is expensive.
    fold_confusions:
        Treat O/0, I/1, S/5 and friends as the same character when
        comparing. Use it for numeric and reference fields; leave it off
        for prose, where it would merge genuinely different words.
    prepared:
        Pre-built variants, bypassing preprocessing. Mainly for tests.
    """
    options = preprocess_options or {}
    prepared_variants = list(prepared) if prepared is not None \
        else make_variants(crop, **options)

    tally: Counter[str] = Counter()
    sources: dict[str, list[str]] = {}
    attempts = 0

    for variant in prepared_variants:
        for psm in psm_modes:
            attempts += 1
            raw = reader(variant.image, psm)
            text = normalise(raw, fold_confusions=fold_confusions)
            if not text:
                # Blank readings are not evidence of anything; counting
                # them would let an unreadable crop "agree" with itself.
                continue
            tally[text] += 1
            sources.setdefault(text, []).append(f"{variant.name}/psm{psm}")

    if not tally:
        return Reading(text="", votes=0, total=attempts, agreed=False)

    ranked = tally.most_common()
    best_text, best_votes = ranked[0]

    return Reading(
        text=best_text,
        votes=best_votes,
        total=attempts,
        agreed=best_votes >= min_agreement,
        sources=sources.get(best_text, []),
        alternatives=ranked[1:4],
    )
