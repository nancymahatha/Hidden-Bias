"""Assign participant IDs to inventory rows.

Two naming conventions are understood, in this order of preference:

1. **Explicit ID in the filename** - ``P012_front.jpg``, ``P012-3-4 Left.jpg``.
   The ID is read straight off the file. This is exact, survives renaming, and
   is what the collection protocol asks for.

2. **Google Form upload names** - ``IMG_2024... - Sita Sharma.jpg``. The name
   after the last " - " is used as the identity key. This is a heuristic, and
   it has a failure mode worth stating plainly: two different people can share
   a name. If they do, they are merged into one identity, and the pairs between
   them - genuinely different people - get labelled "genuine". That inflates the
   genuine distribution, deflates the impostor one, and makes every downstream
   metric look better than it is, with no error anywhere.

So the script reports every name that appears more than once for the same
angle, which is the signature of either a duplicate submission or two people
sharing a name. Read that list by hand before preprocessing.

It is idempotent: rows that already carry an ID keep it, and new rows continue
the numbering. Re-running will not renumber your dataset.

Usage
-----
    python src/assign_test_ids.py
    python src/assign_test_ids.py --show-names
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from protocol import identity_key, normalise_angle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METADATA_FILE = PROJECT_ROOT / "metadata" / "image_inventory.csv"
ID_PATTERN = re.compile(r"^P(\d+)$")


def token(name: str) -> str:
    return "name_" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]


def report_collisions(rows: list[dict], show_names: bool) -> list[str]:
    """Names used by more than one image at the same angle.

    Only name-derived identities can collide; an explicit P012 prefix cannot.
    """
    per_name: dict[str, Counter] = defaultdict(Counter)
    ids_for: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        kind, value = identity_key(row["source_file"])
        if kind == "id":
            continue
        per_name[value][normalise_angle(row["angle"])] += 1
        ids_for[value].add(row["participant_id"].strip())

    flagged = []
    for name, counts in sorted(per_name.items()):
        if not any(count > 1 for count in counts.values()):
            continue
        flagged.append(name)
        label = name if show_names else token(name)
        spread = ", ".join(f"{angle} x{count}" for angle, count in counts.items())
        ids = ", ".join(sorted(ids_for[name]))
        print(f"  {label:<18} {ids:<18} {spread}")
    return flagged


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--show-names", action="store_true", help="print real names instead of pseudonyms"
    )
    args = parser.parse_args()

    if not METADATA_FILE.exists():
        print(f"Inventory not found: {METADATA_FILE}")
        return 1

    with METADATA_FILE.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)

    # Highest ID already in use, so new rows continue the sequence.
    highest = 0
    for row in rows:
        match = ID_PATTERN.match(row["participant_id"].strip())
        if match:
            highest = max(highest, int(match.group(1)))
        kind, value = identity_key(row["source_file"])
        if kind == "id":
            highest = max(highest, int(value[1:]))

    key_to_id: dict[tuple[str, str], str] = {}
    for row in rows:
        if row["participant_id"].strip():
            key_to_id.setdefault(identity_key(row["source_file"]), row["participant_id"].strip())

    assigned_now = 0
    from_id = 0
    for row in rows:
        if row["participant_id"].strip():
            continue
        key = identity_key(row["source_file"])
        if key[0] == "id":
            row["participant_id"] = key[1]
            key_to_id[key] = key[1]
            from_id += 1
            assigned_now += 1
            continue
        if key not in key_to_id:
            highest += 1
            key_to_id[key] = f"P{highest:03d}"
        row["participant_id"] = key_to_id[key]
        assigned_now += 1

    if assigned_now:
        with METADATA_FILE.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    participants = {row["participant_id"] for row in rows}
    print(f"Inventory rows      : {len(rows)}")
    print(f"Participant IDs     : {len(participants)}")
    if assigned_now:
        print(f"Newly assigned      : {assigned_now} row(s)"
              + (f", {from_id} read from the filename" if from_id else ""))
    else:
        print("Newly assigned      : 0 (inventory already had IDs)")

    print()
    print("Name collisions (same name, same angle, more than once):")
    flagged = report_collisions(rows, args.show_names)
    if not flagged:
        print("  none")
    else:
        print()
        print(f"  {len(flagged)} name(s) need a manual look. Two different people who")
        print("  share a name would be merged into one identity, and the pairs")
        print("  between them would be scored as genuine.")
        print("  Re-run with --show-names to see which names these are.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
