"""Build metadata/image_inventory.csv from the raw collection folders.

Three folder layouts are understood, because the collection has moved through
them:

    A. <Angle>/<file>                  the original Google Drive export
    B. <Ethnicity>/<ID>_<angle>.jpg    one folder per group, angle in the name
    C. <Ethnicity>/<Angle>/<file>      group folder, then angle folder

In every case the row gets an angle and, where the folders carry it, an
ethnicity. Ethnicity is only ever *read from a folder you created*, never
guessed - if the folder says "Newar" it is because the participant said Newar
when the folder was made.

Participant IDs are left empty here. Identity assignment is a separate,
deliberate step (src/assign_test_ids.py) because it is the one place where a
mistake is invisible downstream.

Re-running REPLACES the inventory, which also wipes the IDs already assigned to
it. So the script refuses to overwrite an inventory that has IDs unless --force.

Usage
-----
    python src/create_inventory.py
    python src/create_inventory.py --dry-run
    python src/create_inventory.py --root path/to/photos
    python src/create_inventory.py --force
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from demographics import canonical_ethnicity
from protocol import (
    ANGLES_IN_SCOPE,
    angle_counts,
    angle_from_filename,
    angle_in_scope,
    angle_is_excluded,
    describe,
    split_by_scope,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "raw" / "extracted"
OUTPUT_FILE = PROJECT_ROOT / "metadata" / "image_inventory.csv"
EXCLUDED_FILE = PROJECT_ROOT / "metadata" / "excluded_images.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

FIELDNAMES = [
    "source_file",
    "participant_id",
    "angle",
    "ethnicity",
    "gender",
    "age_category",
    "skin_tone_category",
]


def existing_ids() -> int:
    """How many rows in the current inventory already carry a participant ID."""
    if not OUTPUT_FILE.exists():
        return 0
    with OUTPUT_FILE.open(newline="", encoding="utf-8") as handle:
        return sum(1 for row in csv.DictReader(handle) if row.get("participant_id", "").strip())


def classify(relative_path: Path) -> tuple[str, str]:
    """Work out (angle, ethnicity) from a photo's folder path and filename.

    Folder wins over filename for the angle, because a folder is a deliberate
    statement about a whole batch; the filename is a fallback for flat layouts.
    """
    folders = list(relative_path.parts[:-1])
    angle = ""
    ethnicity = ""

    # Innermost folder that names an angle; everything above it is still
    # eligible to name the ethnicity.
    for depth in range(len(folders) - 1, -1, -1):
        name = folders[depth].replace(" (File responses)", "").strip()
        if angle_in_scope(name) or angle_is_excluded(name):
            angle = name
            folders = folders[:depth]
            break

    for depth in range(len(folders) - 1, -1, -1):
        canonical = canonical_ethnicity(folders[depth])
        if canonical:
            ethnicity = canonical
            break

    if not angle:
        angle = angle_from_filename(relative_path.name) or ""

    return angle, ethnicity


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--force", action="store_true", help="overwrite an assigned inventory")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="folder holding the photos")
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.exists():
        print(f"Raw data folder not found: {root}")
        return 1

    assigned = existing_ids()
    if assigned and not args.force and not args.dry_run:
        print(f"{OUTPUT_FILE.name} already has {assigned} assigned participant ID(s).")
        print("Re-running would wipe them. If the photos genuinely changed, re-run")
        print("with --force and check the ID assignment before preprocessing.")
        return 1

    image_paths = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    rows = []
    for image_path in image_paths:
        relative = image_path.relative_to(root)
        angle, ethnicity = classify(relative)
        rows.append(
            {
                "source_file": str(relative),
                "participant_id": "",
                "angle": angle,
                "ethnicity": ethnicity,
                "gender": "",
                "age_category": "",
                "skin_tone_category": "",
            }
        )

    in_scope, excluded, unknown = split_by_scope(rows)

    print(f"Protocol: {describe()}")
    print(f"Found {len(rows)} image(s) under {root.name}/")
    print()
    print("By angle:")
    for angle, count in angle_counts(rows).items():
        label = angle or "<none>"
        verdict = "keep" if angle_in_scope(angle) else "drop" if angle else "NO ANGLE"
        print(f"  {label:<14} {count:>3}  {verdict}")

    found_ethnicity = Counter(row["ethnicity"] for row in rows if row["ethnicity"])
    if found_ethnicity:
        print()
        print("Ethnicity read from folder names:")
        for group, count in sorted(found_ethnicity.items()):
            print(f"  {group:<10} {count:>3} image(s)")
        missing_group = sum(1 for row in rows if not row["ethnicity"])
        if missing_group:
            print(f"  {'(unset)':<10} {missing_group:>3} image(s) - folder name is not one "
                  f"of the five groups")

    if unknown:
        labels = sorted({row["angle"] for row in unknown})
        print()
        print(f"WARNING: {len(unknown)} image(s) have no recognisable angle: "
              f"{', '.join(label or '<empty>' for label in labels)}")
        print("  Use a folder named Front / 3-4 Left / 3-4 Right / From Top,")
        print("  or a filename like P010_front.jpg.")

    print()
    if args.dry_run:
        print(f"Dry run - would write {len(in_scope)} row(s) to {OUTPUT_FILE.name} "
              f"and {len(excluded)} to {EXCLUDED_FILE.name}.")
        return 0

    write_rows(OUTPUT_FILE, in_scope)
    write_rows(EXCLUDED_FILE, excluded)

    print(f"Wrote {len(in_scope)} row(s) to {OUTPUT_FILE.relative_to(PROJECT_ROOT)}")
    if excluded:
        print(f"Wrote {len(excluded)} out-of-scope row(s) to "
              f"{EXCLUDED_FILE.relative_to(PROJECT_ROOT)}")
    print()
    print("Next: python src/assign_test_ids.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
