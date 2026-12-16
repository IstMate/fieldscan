# fieldscan

Pull typed fields — dates, amounts, reference numbers — out of scanned
documents, and refuse to guess.

A field is accepted only when several independent preparations of the same
pixels read it the same way. Anything they disagree about comes back flagged
rather than filled in with the most confident-looking answer.

```
$ python -m fieldscan templates/invoice-example.json samples/invoice-clean.png

samples/invoice-clean.png
    invoice_no  INV-2026-0042   [100% agreement]
    issue_date  2026-03-14      [100% agreement]
    total       1234.56         [100% agreement]
    supplier    ACME LTD        [83% agreement]
```

```
$ python -m fieldscan templates/invoice-example.json samples/invoice-tilted.png

samples/invoice-tilted.png
  ! invoice_no  <does not match 'INV-\d{4}-\d{4}': 'INV-2026-011/'>   [50% agreement]
    issue_date  2026-04-02      [100% agreement]
    total       89.90           [100% agreement]
    supplier    /-ACME LTD o    [33% agreement]
  needs review: invoice_no
```

The second scan is tilted, and a 7 came back as a slash. The value is wrong,
the agreement is only 50%, the pattern check rejects it, and the process exits
non-zero so a batch job can route that document to a human. Nothing silently
enters a wrong invoice number into anything.

## The idea

I built an earlier OCR pipeline that had to read small, noisy text off a
screen in real time and act on it. The first version did the obvious thing
when a reading looked shaky: try harder. Five threshold levels, three
page-segmentation modes, and accept any variant that produced something
plausible.

It got worse, not better. Fifteen chances to misread is fifteen chances to
hallucinate, and OR-ing them together means a single bad reading out of
fifteen is enough to act on. Piling on noisy attempts and taking the best one
is not verification; it is a machine for manufacturing false positives.

What fixed it was inverting the rule: **stop asking whether any variant saw
the value, and start asking how many saw the same one.** Real print survives
that comfortably — it reads identically whether you threshold at 120 or at
180. Noise does not, because noise reads differently every time.

That is the whole idea here, moved from screen capture to paper.

## How it works

```
page image
   ↓  deskew            straighten the whole page, before cropping anything
   ↓  anchor match      find a known mark, shift every region by the offset
   ↓  crop              a region, as a fraction of the page
   ↓  variants          grey, three fixed thresholds, Otsu, adaptive
   ↓  read              each variant × each page-segmentation mode
   ↓  vote              group identical readings, require N agreeing
   ↓  parse             to a date / amount / integer / pattern, or fail
field value + confidence + a reason when it failed
```

Five things in there are load-bearing.

**Deskewing happens on the page, not on the crop.** A crop taken from a tilted
page has already lost the text that drifted out of the rectangle; straightening
afterwards cannot bring it back.

**Regions are fractions, not pixels,** so one template works on a 150 DPI scan
and a 600 DPI one. The loader rejects a region with transposed corners,
because an empty crop produces an empty reading, and an empty reading looks
exactly like a blank form — a miserable thing to debug from the far end of a
batch.

**An anchor absorbs misalignment.** Give the template a small image of
something always printed in the same place — a logo, a form code — and the
page is matched against it, with the resulting offset applied to every region.
When the anchor is not found the offset degrades to zero and the template is
used as written, rather than throwing the regions somewhere arbitrary.

**Blank readings are not votes.** Counting them would let an unreadable crop
agree with itself and come back with high confidence and no content.

**The confidence number is agreement, not Tesseract's own score.** The engine's
per-character confidence is notoriously willing to be certain about nonsense.
How many independent preparations concurred is a more honest signal, and it is
the one a reviewer can act on.

### Character folding, and why it is narrow

Tesseract swaps `O`/`0`, `I`/`1`, `S`/`5` constantly, so two variants can
disagree about a number purely over glyph shape. Folding those together before
the vote fixes it — but a blanket fold is actively harmful. Map every `O` to a
zero and the valid reference `INV-2026-0042` becomes `1NV-2026-0042`, which
then fails the very pattern check meant to validate it. The repair becomes the
defect.

So the fold is applied per alphanumeric run, and only where the run already
holds more digits than letters. `1O0` becomes `100`. `INV` is left alone.
A run that is evenly split is left alone too: that is a coin flip, and a
flagged field beats a confidently wrong one.

## Writing a template

```json
{
  "name": "example-invoice",
  "deskew": true,
  "anchor": {
    "image": "acme-logo.png",
    "expected": [0.20, 0.09],
    "threshold": 0.75
  },
  "fields": [
    {
      "name": "invoice_no",
      "region": [0.60, 0.10, 0.98, 0.17],
      "type": "pattern",
      "pattern": "INV-\\d{4}-\\d{4}",
      "required": true
    },
    {
      "name": "total",
      "region": [0.60, 0.73, 0.98, 0.81],
      "type": "amount",
      "min_agreement": 3
    }
  ]
}
```

`region` is `[x1, y1, x2, y2]` as fractions of page width and height.

Field types: `text`, `amount`, `date`, `integer`, `pattern`.

`min_agreement` is per field. The default of 2 kills most one-off
hallucinations; raise it where a wrong value is expensive. A wrong total is a
wrong payment, while a wrong free-text description is an inconvenience, and the
template is where that judgement belongs.

The amount parser handles both European conventions: `1,234.56` and `1.234,56`
are the same number, and whichever separator appears last is taken as the
decimal point. The date parser tries day-first layouts before `%m/%d/%Y`, so
`03/04/2026` reads as 3 April; pass a `formats` list for US documents.

## Install and run

```
pip install -r requirements.txt
```

Tesseract itself is a separate, non-Python install:

```
sudo apt install tesseract-ocr        # Debian / Ubuntu
brew install tesseract                # macOS
winget install UB-Mannheim.TesseractOCR   # Windows
```

Then:

```
python -m fieldscan <template.json> <image> [image ...] [--json out.json] [--quiet]
```

The exit code is 1 when any document needs review, so a batch run can branch on
it without parsing the output.

### As a library

```python
from fieldscan import extract_file, load_template

template = load_template("templates/invoice-example.json")
result = extract_file("scan.png", template)

if result.needs_review:
    queue_for_a_human(result)
else:
    post(result.fields["total"].value)      # a Decimal
```

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

69 tests, no fixture files in the repository — test documents are rendered with
Pillow at run time. That means a test can ask for a specific defect (a three
degree tilt, a ninety pixel shift) instead of needing someone to go and scan
one, and reviewing a change does not mean squinting at binary diffs.

The consensus tests use a scripted reader rather than Tesseract, because the
question they ask is not whether OCR works but whether the vote behaves when
readings disagree — which is precisely the situation that is hard to provoke on
demand with a real engine. The end-to-end tests use real OCR and skip
themselves when Tesseract is absent.

## Limits

Worth being straight about:

- It reads **fixed-layout** documents. A template says where the total is. For
  invoices whose layout varies by supplier, you need layout analysis, which
  this is not.
- PDFs must be rendered to PNG or JPEG first (`pdftoppm -png`).
- Accuracy is Tesseract's accuracy. The consensus does not make it read better;
  it makes it honest about when it has not.
- The anchor handles translation. A page that is also scaled or rotated needs
  the deskew step plus, for scaling, a second anchor — not implemented.

## Licence

MIT — see `LICENSE`.
