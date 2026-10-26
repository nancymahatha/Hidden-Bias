"""Import the annotation export into the canonical participant table.

The annotation page writes ``annotation.csv`` with the columns

    participant_id, unique_label, ethnicity, gender, age_category,
    consent, self_reported, notes

Two things make the import non-trivial:

1. **Participant IDs are positional.** They come from roster order, so removing
   one person renumbers everyone after them. Matching on ``participant_id``
   would therefore attach the wrong demographics to the wrong face. This script
   matches on the **photo filenames** instead, which cannot shift.

2. **Angles may have been corrected.** The annotator can overrule the angle
   implied by a filename. Those corrections are written to
   ``metadata/photo_angles.csv`` so the rename-and-file step uses the corrected
   value rather than the one in the filename.

Run:
    python src/import_annotation.py --csv metadata/annotation.csv --dry-run
    python src/import_annotation.py --csv metadata/annotation.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_roster import PROJECT_ROOT, build, parse_filename  # noqa: E402

METADATA = PROJECT_ROOT / "metadata"
PARTICIPANTS = METADATA / "participants.csv"
PHOTO_ANGLES = METADATA / "private" / "photo_angles.csv"

FIELDNAMES = (
    "participant_id",
    "ethnicity",
    "gender",
    "age",
    "age_category",
    "skin_tone_fitzpatrick",
    "skin_tone_monk",
    "skin_tone_category",
    "consent",
    "self_reported",
    "session_date",
    "data_source",
    "notes",
)


def read_annotation(path: Path) -> list[dict]:
    """Rows plus the filename -> angle mapping parsed out of ``notes``."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        photos = {}
        text = (row.get("notes") or "").replace("photos:", "").strip()
        for part in text.split("|"):
            part = part.strip()
            if "=" not in part:
                continue
            name, angle = part.rsplit("=", 1)
            photos[name.strip()] = angle.strip()
        row["_photos"] = photos
        row["_files"] = set(photos)
    return rows


def match(people: list[dict], rows: list[dict]) -> tuple[dict, list[dict]]:
    """Pair each roster person with the annotation row sharing their filenames."""
    remaining = list(rows)
    pairs: dict[str, dict] = {}
    unmatched_people: list[dict] = []

    # exact filename-set matches first, so an overlap heuristic can never
    # steal a row that belongs somewhere else
    for person in people:
        files = {Path(item["path"]).name for item in person["files"]}
        hit = next((r for r in remaining if r["_files"] == files), None)
        if hit:
            pairs[person["id"]] = hit
            remaining.remove(hit)
        else:
            unmatched_people.append(person)

    # then best-overlap for anything left
    still: list[dict] = []
    for person in unmatched_people:
        files = {Path(item["path"]).name for item in person["files"]}
        best, score = None, 0.0
        for row in remaining:
            overlap = len(files & row["_files"]) / max(len(files), 1)
            if overlap > score:
                best, score = row, overlap
        if best is not None and score >= 0.5:
            pairs[person["id"]] = best
            remaining.remove(best)
        else:
            still.append(person)
    return pairs, still


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="the annotation export")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    rows = read_annotation(args.csv)
    people = build()
    pairs, missing = match(people, rows)

    print(f"annotation rows : {len(rows)}")
    print(f"people on disk  : {len(people)}")
    print(f"matched         : {len(pairs)}")

    if missing:
        print(f"\n{len(missing)} person(s) on disk have no annotation:")
        for person in missing:
            print(f"  {person['id']}  {person['label']}")
    leftover = [r for r in rows if r not in pairs.values()]
    if leftover:
        print(f"\n{len(leftover)} annotation row(s) match nothing on disk:")
        for row in leftover:
            print(f"  {row['participant_id']}  {row.get('unique_label','')}")

    # --- participant table -------------------------------------------------
    table = []
    for person in people:
        row = pairs.get(person["id"])
        if not row:
            continue
        table.append(
            {
                "participant_id": person["id"],
                "ethnicity": row.get("ethnicity", "").strip(),
                "gender": row.get("gender", "").strip(),
                "age": "",
                "age_category": row.get("age_category", "").strip(),
                "skin_tone_fitzpatrick": "",
                "skin_tone_monk": "",
                "skin_tone_category": "",
                "consent": row.get("consent", "yes").strip() or "yes",
                "self_reported": row.get("self_reported", "yes").strip() or "yes",
                "session_date": "",
                "data_source": "collected",
                "notes": row.get("unique_label", "").strip(),
            }
        )

    # --- corrected angles --------------------------------------------------
    angle_rows = []
    corrections = 0
    for person in people:
        row = pairs.get(person["id"])
        if not row:
            continue
        for item in person["files"]:
            name = Path(item["path"]).name
            if person["pool"] == "imported":
                # these names carry no angle and repeat across folders, so the
                # folder-derived angle stays authoritative
                angle = item["angle"]
            else:
                angle = row["_photos"].get(name) or item["angle"]
                _, derived = parse_filename(Path(name).stem)
                expected = derived[0] if len(derived) == 1 else ""
                if expected and angle and angle != expected:
                    corrections += 1
            angle_rows.append(
                {
                    "participant_id": person["id"],
                    "file": name,
                    "path": item["path"],
                    "angle": angle,
                }
            )

    print(f"\nphoto rows      : {len(angle_rows)}")
    print(f"angle overrides : {corrections}")

    if args.dry_run:
        print("\nDry run - nothing written.")
        for row in table[:3]:
            print("  ", row["participant_id"], row["ethnicity"], row["gender"], row["age_category"])
        return 0

    METADATA.mkdir(parents=True, exist_ok=True)
    with PARTICIPANTS.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(table)
    with PHOTO_ANGLES.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("participant_id", "file", "path", "angle"))
        writer.writeheader()
        writer.writerows(angle_rows)

    print(f"\nwritten {PARTICIPANTS}  ({len(table)} participants)")
    print(f"written {PHOTO_ANGLES}  ({len(angle_rows)} photos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
