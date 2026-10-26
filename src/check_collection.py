"""Is the collected data complete enough to analyse?

A readiness gate to run before any modelling: it answers "can I start?" with a
verdict instead of leaving you to read five intermediate reports.

It checks the things that silently break a fairness audit:

1. Every participant has all in-scope angles.
2. No participant has fewer than MIN_IMAGES_PER_PARTICIPANT images (below that
   there is not a single genuine pair to score).
3. Out-of-scope angles are absent (or already moved aside).
4. No two different people share a filename name. Two participants with the
   same name are the dangerous case: if identity is derived from the filename,
   they collapse into one person, the impostor pairs between them become
   "genuine", and the error is invisible in every downstream table.

It does not check demographics - that is what metadata/participants.csv is for,
and merge_demographics.py validates it.

Usage
-----
    python src/check_collection.py
    python src/check_collection.py --strict     # exit 1 if not ready
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from protocol import (
    ANGLES_IN_SCOPE,
    MIN_IMAGES_PER_PARTICIPANT,
    OPTIONAL_ANGLES,
    TARGET_PARTICIPANTS,
    angle_is_excluded,
    describe,
    has_optional_angles,
    identity_key,
    missing_angles,
    normalise_angle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INVENTORY = PROJECT_ROOT / "metadata" / "image_inventory.csv"
REPORT = PROJECT_ROOT / "metadata" / "collection_readiness.csv"


def name_token(name: str) -> str:
    """Stable pseudonym, so the console never prints a real participant name."""
    return "name_" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero when the data is not ready",
    )
    parser.add_argument(
        "--show-names",
        action="store_true",
        help="print real names instead of pseudonyms (do not use in a shared log)",
    )
    args = parser.parse_args()

    if not INVENTORY.exists():
        print(f"Inventory not found: {INVENTORY}")
        return 1

    with INVENTORY.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        print("Inventory is empty.")
        return 1

    by_participant: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_participant[row["participant_id"].strip()].append(row)

    print(f"Protocol: {describe()}")
    print(f"Rows: {len(rows)}   Participants: {len(by_participant)}   "
          f"Target: {TARGET_PARTICIPANTS}")
    print()

    # --- per participant completeness -------------------------------------
    header = f"{'id':<6} {'imgs':>4}  {'angles present':<40} {'missing'}"
    print(header)
    print("-" * len(header))

    report_rows = []
    incomplete = []
    optional_count = 0
    for participant in sorted(by_participant):
        participant_rows = by_participant[participant]
        angles = [row["angle"] for row in participant_rows]
        missing = missing_angles(angles)
        count = len(participant_rows)
        optional = has_optional_angles(angles)
        optional_count += int(optional)

        status = "ok"
        if count < MIN_IMAGES_PER_PARTICIPANT:
            status = "too_few_images"
        elif missing:
            status = "incomplete_angles"

        if status != "ok":
            incomplete.append(participant)

        present_text = ", ".join(sorted({normalise_angle(a) for a in angles}))
        print(
            f"{participant:<6} {count:>4}  {present_text:<40} "
            f"{', '.join(missing) if missing else '-'}"
        )

        report_rows.append(
            {
                "participant_id": participant,
                "images": count,
                "angles_present": ";".join(sorted({normalise_angle(a) for a in angles})),
                "angles_missing": ";".join(missing),
                "has_optional_angle": "yes" if optional else "no",
                "status": status,
            }
        )

    if OPTIONAL_ANGLES:
        print()
        print(f"Optional {'/'.join(OPTIONAL_ANGLES)} coverage: "
              f"{optional_count}/{len(by_participant)} participants. "
              "Absence is not a defect.")

    print()

    # --- duplicate names ---------------------------------------------------
    name_angle_counts: dict[str, Counter] = defaultdict(Counter)
    name_participants: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        kind, value = identity_key(row["source_file"])
        if kind == "id" or not value:
            continue
        name_angle_counts[value][normalise_angle(row["angle"])] += 1
        name_participants[value].add(row["participant_id"].strip())

    collisions = {
        name: counts
        for name, counts in name_angle_counts.items()
        if any(count > 1 for count in counts.values())
    }

    if collisions:
        print(f"NAME COLLISIONS: {len(collisions)} filename name(s) appear more than "
              f"once for the same angle.")
        print("  Either two different people share a name, or one person submitted twice.")
        print("  Check these by hand before trusting the identity grouping:")
        for name, counts in sorted(collisions.items()):
            label = name if args.show_names else name_token(name)
            spread = ", ".join(f"{angle} x{count}" for angle, count in counts.items())
            ids = ", ".join(sorted(name_participants[name]))
            print(f"    {label:<18} {ids:<22} {spread}")
        print()
    else:
        print("Name collisions: none.")
        print()

    # --- out-of-scope rows -------------------------------------------------
    excluded_present = [row for row in rows if angle_is_excluded(row["angle"])]
    if excluded_present:
        print(f"Out-of-scope rows still in the inventory: {len(excluded_present)}")
        print("  Run: python src/apply_angle_scope.py")
        print()

    # --- verdict -----------------------------------------------------------
    complete = len(by_participant) - len(incomplete)
    print(f"Complete participants: {complete}/{len(by_participant)}")
    if incomplete:
        print(f"  Incomplete: {', '.join(sorted(incomplete))}")

    has_labels = (PROJECT_ROOT / "metadata" / "participants.csv").exists()
    if not has_labels:
        print()
        print("Demographics: metadata/participants.csv not found.")
        print("  Fill metadata/participants_annotation.xlsx, then:")
        print("    python src/merge_demographics.py --form metadata/participants_annotation.xlsx")

    ready = not incomplete and not excluded_present and has_labels
    print()
    if ready:
        print("READY: images and labels are in place.")
    elif not incomplete and not excluded_present:
        print("IMAGES READY, LABELS MISSING: the pipeline will run, but the fairness")
        print("analysis (FR15-FR18) cannot start until the sheet is filled in.")
    else:
        print("NOT READY: fix the rows flagged above first.")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)
    print(f"Report: {REPORT.relative_to(PROJECT_ROOT)}")

    if args.strict and not ready:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
