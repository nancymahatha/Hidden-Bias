"""Produce committable copies of the metadata CSVs with filenames de-identified.

Why this exists
---------------
The collection was form-based, so every source filename carries the uploader's
real name:

    "Face Image Collection .../1587c1c4-... - Firstname Lastname.jpeg"  ->  P001

Committing that alongside the participant ID publishes a direct
name-to-biometric-ID link, which defeats the anonymisation the whole study
depends on. The pipeline also needs those files to be reproducible, so simply
deleting them is not an option.

This script writes a mirrored copy of every metadata CSV into
``metadata/public/`` with the ``source_file`` column replaced by a stable
token (the first 12 hex characters of its SHA-256). Everything else - row
order, counts, angles, quality scores, pass/fail status - is preserved, so the
public copies still document exactly what happened to each image without
naming anyone.

Stable means the same filename always produces the same token, so the public
CSVs still join to each other and to a private copy of the data.

Usage
-----
    python src/sanitise_metadata.py
    python src/sanitise_metadata.py --check     # fail if a name is still present
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_DIR = PROJECT_ROOT / "metadata"
PUBLIC_DIR = METADATA_DIR / "public"

#: Columns that can carry an original upload filename.
NAME_COLUMNS = ("source_file", "original_file", "source_path", "input_file")

#: "Firstname Lastname.jpeg" - used only to verify the output is clean.
NAME_PATTERN = re.compile(r"[A-Z][a-z]+ [A-Z][a-z]+\.(?:jpe?g|png|JPG|PNG)")


def tokenise(value: str) -> str:
    """Stable, non-reversible token for a source filename."""
    if not value.strip():
        return ""
    digest = hashlib.sha256(value.strip().encode("utf-8")).hexdigest()[:12]
    suffix = Path(value).suffix.lower()
    return f"file_{digest}{suffix}"


def sanitise_file(path: Path) -> tuple[Path, int]:
    """Write a de-identified copy and return (output path, cells replaced)."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    replaced = 0
    for row in rows:
        for column in NAME_COLUMNS:
            if column in row and row[column]:
                row[column] = tokenise(row[column])
                replaced += 1

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    output = PUBLIC_DIR / path.name
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return output, replaced


def scan_for_names(path: Path):
    """Return lines in a file that still look like they contain a person's name."""
    hits = []
    with path.open(newline="", encoding="utf-8", errors="replace") as file:
        for number, line in enumerate(file, start=1):
            if NAME_PATTERN.search(line):
                hits.append((number, line.strip()[:120]))
    return hits


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="only verify that metadata/public/ is free of names",
    )
    args = parser.parse_args()

    if args.check:
        targets = sorted(PUBLIC_DIR.glob("*.csv")) if PUBLIC_DIR.exists() else []
        if not targets:
            raise SystemExit(
                f"No public metadata found. Run: python src/sanitise_metadata.py"
            )
        dirty = 0
        for path in targets:
            hits = scan_for_names(path)
            if hits:
                dirty += 1
                print(f"FAIL {path.name}: {len(hits)} suspicious line(s)")
                for number, line in hits[:3]:
                    print(f"     line {number}: {line}")
        if dirty:
            raise SystemExit(f"{dirty} file(s) still contain names - do not push.")
        print(f"Clean: {len(targets)} file(s) in {PUBLIC_DIR} contain no names.")
        return

    sources = sorted(
        path for path in METADATA_DIR.glob("*.csv") if path.is_file()
    )
    if not sources:
        raise SystemExit(f"No metadata CSVs found in {METADATA_DIR}")

    print(f"Sanitising {len(sources)} metadata file(s) -> {PUBLIC_DIR}")
    print()
    total = 0
    for path in sources:
        output, replaced = sanitise_file(path)
        total += replaced
        print(f"  {path.name:<38} {replaced:>4} filename(s) tokenised")

    print()
    print(f"Total cells replaced: {total}")
    print()

    dirty = 0
    for path in sorted(PUBLIC_DIR.glob("*.csv")):
        hits = scan_for_names(path)
        if hits:
            dirty += 1
            print(f"WARNING {path.name} still looks like it contains a name")
            for number, line in hits[:3]:
                print(f"        line {number}: {line}")

    if dirty:
        raise SystemExit("Sanitised output still contains names - do not commit.")
    print(f"Verified: {len(list(PUBLIC_DIR.glob('*.csv')))} public file(s) contain no names.")
    print("Commit metadata/public/, never the top-level metadata CSVs.")


if __name__ == "__main__":
    main()
