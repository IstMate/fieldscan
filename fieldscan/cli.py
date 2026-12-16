"""Command line entry point.

    python -m fieldscan templates/receipt.json scan.png
    python -m fieldscan templates/receipt.json scans/*.png --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import extract_file
from .template import load as load_template


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fieldscan",
        description="Extract typed fields from scanned documents.",
    )
    parser.add_argument("template", help="path to the template JSON file")
    parser.add_argument("images", nargs="+", help="one or more page images")
    parser.add_argument("--json", dest="json_out", metavar="FILE",
                        help="write results as JSON to FILE")
    parser.add_argument("--quiet", action="store_true",
                        help="only print documents that need review")
    return parser


def _print_document(result, quiet: bool) -> None:
    flagged = result.needs_review

    if quiet and not flagged:
        return

    print(f"\n{result.source}")
    if result.anchor_found is not None:
        state = "found" if result.anchor_found else "NOT FOUND"
        print(f"  anchor: {state} (score {result.anchor_score:.2f})")

    width = max((len(name) for name in result.fields), default=0)
    for name, field in result.fields.items():
        mark = " " if field.ok else "!"
        value = field.value if field.value is not None else f"<{field.note}>"
        print(f"  {mark} {name.ljust(width)}  {value}"
              f"   [{field.confidence:.0%} agreement]")

    if flagged:
        print(f"  needs review: {', '.join(flagged)}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        template = load_template(args.template)
    except (OSError, ValueError) as err:
        print(f"template error: {err}", file=sys.stderr)
        return 2

    results = []
    any_flagged = False

    for image_path in args.images:
        try:
            result = extract_file(image_path, template)
        except (OSError, ValueError) as err:
            print(f"{image_path}: {err}", file=sys.stderr)
            any_flagged = True
            continue

        results.append(result)
        if result.needs_review:
            any_flagged = True
        _print_document(result, args.quiet)

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps([r.to_dict() for r in results], indent=2),
            encoding="utf-8",
        )
        print(f"\nwrote {args.json_out}")

    # Non-zero when anything needs a human, so a batch job can branch on it.
    return 1 if any_flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
