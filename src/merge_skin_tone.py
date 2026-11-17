"""Merge the user's self-annotated Monk Skin Tone labels into participants.csv.

The skin-tone dimension was never collected during the study, so FR18 (skin-tone
fairness) had an empty column. The user later self-annotated every participant on
the Monk Skin Tone (MST) scale 1-10 in a hand-kept CSV. This script folds that
"extra work" into the single metadata file the fairness layer reads:

  1. Read the annotation CSV (participant_id, mst_tone, mst_hex).
  2. Fill ``skin_tone_monk`` for every matching participant in participants.csv.
  3. Recompute ``skin_tone_category`` (light/medium/dark) from the Monk value via
     ``demographics.skin_tone_category()``. Monk wins over Fitzpatrick, so the
     Fitzpatrick column is deliberately left blank.
  4. Archive the user's file as ``metadata/skin_tone_annotation_self.csv`` so the
     self-annotated source is preserved alongside the derived column.
  5. Report how many were filled and which IDs still have no tone.

Usage:
    python src/merge_skin_tone.py
    python src/merge_skin_tone.py --annotation /path/to/skin_tone_annotation.csv
    python src/merge_skin_tone.py --dry-run
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from demographics import (
    METADATA_DIR,
    PARTICIPANTS_FILE,
    read_participants,
    skin_tone_category,
    write_participants,
)

DEFAULT_ANNOTATION = Path.home() / "Downloads" / "skin_tone_annotation.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotation",
        type=Path,
        default=DEFAULT_ANNOTATION,
        help="self-annotated Monk tone CSV (participant_id, mst_tone, mst_hex)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="validate and report, write nothing"
    )
    args = parser.parse_args()

    if not args.annotation.exists():
        raise SystemExit(f"Annotation file not found: {args.annotation}")

    # participant_id -> (monk_tone, hex)
    ann: dict[str, tuple[str, str]] = {}
    with args.annotation.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            pid = (row.get("participant_id") or "").strip().upper()
            monk = (row.get("mst_tone") or "").strip()
            hex_value = (row.get("mst_hex") or "").strip()
            if pid:
                ann[pid] = (monk, hex_value)

    rows = read_participants(PARTICIPANTS_FILE)
    if not rows:
        raise SystemExit(f"No participants found at {PARTICIPANTS_FILE}")

    filled: list[str] = []
    missing: list[str] = []
    for row in rows:
        pid = row["participant_id"].upper()
        if pid in ann:
            monk, _hex = ann[pid]
            row["skin_tone_monk"] = monk
            # Derive the analysis grouping from the instrument (Monk wins).
            row["skin_tone_category"] = skin_tone_category("", monk)
            filled.append(pid)
        else:
            missing.append(pid)

    # Annotation IDs that do not correspond to any participant are a data error.
    known = {row["participant_id"].upper() for row in rows}
    unknown = sorted(set(ann) - known)

    category_counts: dict[str, int] = {}
    for row in rows:
        cat = row.get("skin_tone_category") or ""
        if cat:
            category_counts[cat] = category_counts.get(cat, 0) + 1

    print(f"Annotation source : {args.annotation}")
    print(f"Participants in CSV : {len(rows)}")
    print(f"Filled skin_tone_monk : {len(filled)}")
    print(f"Missing (no annotation) : {len(missing)} -> {', '.join(missing) or 'none'}")
    print(f"Derived skin_tone_category counts : {category_counts}")
    if unknown:
        print(f"WARNING: annotation IDs not in participants.csv: {', '.join(unknown)}")

    if args.dry_run:
        print("\nDry run - nothing written.")
        return 0

    # Preserve the self-annotated source as the record of the "extra work".
    archive = METADATA_DIR / "skin_tone_annotation_self.csv"
    shutil.copyfile(args.annotation, archive)
    print(f"\nArchived self-annotation -> {archive}")

    write_participants(rows, PARTICIPANTS_FILE)
    print(f"Wrote {len(rows)} participants -> {PARTICIPANTS_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
