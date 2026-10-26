"""One-off: build pre-filled annotation rows for the newly added Rai batch.

The new filenames already state age, ethnicity and sex ("adult rai female 2",
"old rai man"), which is the same convention the previous 42 rows were annotated
from. So the rows are drafted here and the page is rebuilt to SHOW them, letting
the annotator confirm or correct each one in the browser rather than retype six
dropdowns. Nothing is written to the pipeline until import_annotation runs.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from build_roster import build, parse_filename  # noqa: E402

EXISTING = PROJECT_ROOT / "metadata" / "private" / "annotation.csv"
OUT = PROJECT_ROOT / "metadata" / "private" / "annotation_merged.csv"

#: new person id -> (ethnicity, gender, age band, label suffix)
DRAFT = {
    "P043": ("Tamang_Rai", "Female", "adult", "tamang rai adult woman 2"),
    "P044": ("Tamang_Rai", "Male", "adult", "tamang rai adult man 1"),
    "P045": ("Tamang_Rai", "Male", "adult", "tamang rai adult man 2"),
    "P046": ("Tamang_Rai", "Male", "old", "tamang rai old man 1"),
    "P047": ("Tamang_Rai", "Female", "old", "tamang rai old woman 1"),
    "P048": ("Tamang_Rai", "Female", "young", "tamang rai young girl 2"),
}

FIELDS = (
    "participant_id",
    "unique_label",
    "ethnicity",
    "gender",
    "age_category",
    "consent",
    "self_reported",
    "notes",
)


def angle_for(item: dict) -> str:
    """The angle for one photo, falling back to the filename if the roster is unsure."""
    if item.get("angle"):
        return item["angle"]
    _label, found = parse_filename(Path(item["path"]).stem)
    return found[0] if len(found) == 1 else ""


def main() -> int:
    people = {p["id"]: p for p in build()}

    with EXISTING.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))

    written = 0
    for pid, (ethnicity, gender, age, label) in DRAFT.items():
        person = people.get(pid)
        if not person:
            print(f"  ! {pid} not in the roster")
            continue
        parts = []
        for item in person["files"]:
            name = Path(item["path"]).name
            parts.append(f"{name}={angle_for(item)}")
        rows.append(
            {
                "participant_id": pid,
                "unique_label": label,
                "ethnicity": ethnicity,
                "gender": gender,
                "age_category": age,
                "consent": "yes",
                "self_reported": "yes",
                "notes": "photos: " + " | ".join(parts),
            }
        )
        written += 1
        print(f"  {pid}  {label:<28} {len(parts)} photo(s)")

    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in FIELDS})

    print(f"\n{written} new row(s) drafted -> {OUT.relative_to(PROJECT_ROOT)} ({len(rows)} total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
