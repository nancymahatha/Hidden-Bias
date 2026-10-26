"""Import the annotation export into the canonical participant table.

The annotation page writes ``annotation.csv`` with the columns

    participant_id, unique_label, ethnicity, gender, age_category,
    skin_tone_monk, consent, self_reported, notes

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
PRIVATE = METADATA / "private"
ID_MAP = PRIVATE / "id_map.csv"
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


def original_names() -> dict[str, set[str]]:
    """participant_id -> the original upload filenames, from the private id map.

    This is the durable key for matching an annotation export back to a person.
    Participant IDs are **positional**: deleting one participant renumbers
    everyone after them, so an export made before a deletion carries IDs that no
    longer mean what they say (a row labelled P043 may now belong to P042).
    Filenames survive that renumbering, but the *current* filenames are
    ``P017_left.jpg`` while the export still records the upload name, so the
    original name is the only value that agrees on both sides.
    """
    if not ID_MAP.exists():
        return {}
    mapping: dict[str, set[str]] = {}
    with ID_MAP.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            pid = (row.get("participant_id") or "").strip()
            name = (row.get("original_name") or "").strip()
            if pid and name:
                mapping.setdefault(pid, set()).add(name)
    return mapping


def candidate_sets(person: dict, originals: dict[str, set[str]]) -> list[set[str]]:
    """Filename sets that could identify *person* in an annotation export.

    Two separate sets, not their union. A union would be larger than either side
    whenever the two disagree, so exact-set equality could never hold - and for a
    participant whose uploads all shared one name (P009's four images are all
    ``image - Kiran Basnet.jpg``) the union is 5 names against the export's 1.
    """
    current = {Path(item["path"]).name for item in person["files"]}
    sets = [current]
    original = originals.get(person.get("id", ""), set())
    if original and original != current:
        sets.append(original)
    return sets


def clean_monk(value: str) -> str:
    """Normalise a Monk skin tone answer to "1".."10", or blank.

    The dropdown offers 1-10 plus "unknown". Anything else - a stray float from
    a spreadsheet, an empty cell, the literal "unknown" - becomes blank, so the
    downstream derivation treats it as *not recorded* rather than inventing a
    category. Blank and "unknown" are deliberately the same value: neither is
    data, and distinguishing them would suggest one carries information.
    """
    text = (value or "").strip()
    if not text or text.lower() in {"unknown", "na", "n/a", "-"}:
        return ""
    try:
        number = int(float(text))
    except ValueError:
        return ""
    return str(number) if 1 <= number <= 10 else ""


def match(people: list[dict], rows: list[dict]) -> tuple[dict, list[dict]]:
    """Pair each roster person with the annotation row that belongs to them.

    Matching is on filenames, never on the exported participant ID, because IDs
    are positional and an export made before a deletion carries stale ones.
    Each person is compared against both their current filenames and their
    original upload names, so the match works before *and* after materialisation.

    Two passes: exact filename-set equality first, so the overlap heuristic can
    never steal a row that belongs somewhere else; then best overlap >= 0.5.
    """
    originals = original_names()
    remaining = list(rows)
    pairs: dict[str, dict] = {}
    unmatched_people: list[dict] = []

    # exact filename-set matches first
    for person in people:
        sets = candidate_sets(person, originals)
        hit = next(
            (row for row in remaining if any(row["_files"] == s for s in sets)), None
        )
        if hit:
            pairs[person["id"]] = hit
            remaining.remove(hit)
        else:
            unmatched_people.append(person)

    # then best-overlap for anything left
    still: list[dict] = []
    for person in unmatched_people:
        sets = candidate_sets(person, originals)
        best, score = None, 0.0
        for row in remaining:
            overlap = max(
                (len(s & row["_files"]) / max(len(s), 1) for s in sets), default=0.0
            )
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
                "skin_tone_monk": clean_monk(row.get("skin_tone_monk", "")),
                "skin_tone_category": "",
                "consent": row.get("consent", "yes").strip() or "yes",
                "self_reported": row.get("self_reported", "yes").strip() or "yes",
                "session_date": "",
                "data_source": "collected",
                "notes": row.get("unique_label", "").strip(),
            }
        )

    # --- corrected angles --------------------------------------------------
    # The annotator is looking at the photo, so their angle always wins over the
    # one implied by the filename or folder. This applies to already-materialised
    # participants too: the export now names their photos (P049_left.jpg), so a
    # correction there is just as meaningful as one for a fresh upload. Angles are
    # labels only - they never decide which pairs are compared - so honouring a
    # correction cannot move any metric.
    angle_rows = []
    corrections = 0
    for person in people:
        row = pairs.get(person["id"])
        if not row:
            continue
        for item in person["files"]:
            name = Path(item["path"]).name
            chosen = row["_photos"].get(name)
            angle = chosen or item["angle"]
            if chosen and item["angle"] and chosen != item["angle"]:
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
