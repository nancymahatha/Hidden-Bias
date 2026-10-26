"""Materialise the anonymised dataset the pretrained models are allowed to see.

After this step no filename anywhere in ``data/raw/`` contains a person's name.
Every photo becomes ``<Angle>/P012_front.jpg``, where the ID is the participant
number and the angle is the one the annotator confirmed - which is not always
the one the old filename claimed.

Inputs
    metadata/photo_angles.csv   participant, photo, corrected angle  (from the annotation)
    data/raw/**                 the photos, under whatever names they were collected

Outputs
    data/raw/extracted/<Angle>/P###_<slug>[_n].jpg    what the pipeline reads
    data/_source/...                                   the untouched originals, same tree
    metadata/private/id_map.csv                        audit trail: old name -> new name

Why copy-then-move rather than rename in place: if anything fails halfway the
originals are still exactly where they were, so the operation can be re-run.
The map file is the only place that still links a name to an ID, and it stays
in ``metadata/private/`` which is gitignored.

Run:
    python src/materialise_dataset.py --dry-run
    python src/materialise_dataset.py --apply
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_roster import PROJECT_ROOT  # noqa: E402

METADATA = PROJECT_ROOT / "metadata"
ANGLES_CSV = METADATA / "private" / "photo_angles.csv"
ID_MAP = METADATA / "private" / "id_map.csv"
RAW = PROJECT_ROOT / "data" / "raw"
EXTRACTED = RAW / "extracted"
SOURCE_KEEP = PROJECT_ROOT / "data" / "_source"

#: angle -> the slug used in the filename
SLUG = {
    "Front": "front",
    "3-4 Left": "left",
    "3-4 Right": "right",
    "From Top": "top",
}

#: fixed order so the numbering is stable between runs
ANGLE_ORDER = {"Front": 0, "3-4 Left": 1, "3-4 Right": 2, "From Top": 3}


def resolve(source: str) -> Path:
    """Find a photo on disk from the path recorded in photo_angles.csv."""
    relative = source.replace("\\", "/")
    for candidate in (PROJECT_ROOT / relative, EXTRACTED / relative, RAW / relative):
        if candidate.exists():
            return candidate
    return PROJECT_ROOT / relative


def plan() -> tuple[list[dict], list[str]]:
    """Work out every (source -> destination) move without touching anything."""
    with ANGLES_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    problems: list[str] = []
    for row in rows:
        if row["angle"] not in SLUG:
            problems.append(f"{row['participant_id']} {row['file']}: unknown angle '{row['angle']}'")

    # group so duplicates of one angle get a stable _2, _3 suffix
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        buckets[(row["participant_id"], row["angle"])].append(row)

    operations: list[dict] = []
    for (participant, angle), items in sorted(
        buckets.items(), key=lambda kv: (kv[0][0], ANGLE_ORDER.get(kv[0][1], 9))
    ):
        items.sort(key=lambda r: r["file"])
        for position, item in enumerate(items, start=1):
            suffix = "" if position == 1 else f"_{position}"
            destination = EXTRACTED / angle / f"{participant}_{SLUG[angle]}{suffix}.jpg"
            operations.append(
                {
                    "participant_id": participant,
                    "source": resolve(item["path"]),
                    "destination": destination,
                    "angle": angle,
                    "original_name": item["file"],
                }
            )
    return operations, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="actually move the files")
    parser.add_argument("--dry-run", action="store_true", help="print the plan only")
    parser.add_argument(
        "--only-new",
        action="store_true",
        help="process only participants not already in the id map, and append to it "
             "instead of rewriting. Use this when adding a batch to an existing dataset.",
    )
    args = parser.parse_args()
    apply = args.apply and not args.dry_run

    operations, problems = plan()

    # Participants already materialised. Re-processing them would rewrite the
    # audit map with the post-move source path and lose the true original, so a
    # batch addition must touch only the new IDs and append to the map.
    existing: list[dict] = []
    if args.only_new and ID_MAP.exists():
        with ID_MAP.open(newline="", encoding="utf-8-sig") as handle:
            existing = list(csv.DictReader(handle))
        known = {(row.get("participant_id") or "").strip() for row in existing}
        before = len(operations)
        operations = [op for op in operations if op["participant_id"] not in known]
        print(f"--only-new: {len(operations)} of {before} photos are new "
              f"({len(known)} participants already in the id map)")

    missing = [op for op in operations if not op["source"].exists()]
    print(f"photos planned      : {len(operations)}")
    print(f"participants        : {len({op['participant_id'] for op in operations})}")
    print(f"source files missing: {len(missing)}")
    for op in missing[:10]:
        print(f"   ! {op['participant_id']}  {op['source']}")

    by_angle = Counter(op["angle"] for op in operations)
    print("\nby angle:")
    for angle in sorted(by_angle, key=lambda a: ANGLE_ORDER.get(a, 9)):
        print(f"  {angle:<12} {by_angle[angle]:>3}")

    if problems:
        print(f"\n{len(problems)} problem(s):")
        for line in problems[:10]:
            print("  !", line)

    # destinations must not collide
    destinations = [op["destination"] for op in operations]
    duplicates = [d for d, n in Counter(destinations).items() if n > 1]
    if duplicates:
        print(f"\n{len(duplicates)} destination collision(s) - aborting")
        for d in duplicates[:5]:
            print("  !", d)
        return 1

    print("\nsample of the rename:")
    for op in operations[:4]:
        print(f"  {op['original_name'][:46]:<46} -> {op['destination'].relative_to(PROJECT_ROOT)}")

    if not apply:
        print("\nDry run - nothing changed. Re-run with --apply to move the files.")
        return 0

    # --- copy into the new structure -------------------------------------
    copied = 0
    for op in operations:
        if not op["source"].exists():
            continue
        op["destination"].parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(op["source"], op["destination"])
        copied += 1
    print(f"\ncopied {copied} file(s) into data/raw/extracted/<Angle>/")

    if copied != len(operations):
        print("copy count does not match the plan - originals left untouched, stopping")
        return 1

    # --- move the originals aside, preserving their tree -----------------
    moved = 0
    for op in operations:
        source = op["source"]
        if not source.exists():
            continue
        try:
            relative = source.relative_to(PROJECT_ROOT / "data")
        except ValueError:
            relative = Path("external") / source.name
        target = SOURCE_KEEP / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target = target.with_name(f"{target.stem}__{op['participant_id']}{target.suffix}")
        shutil.move(str(source), str(target))
        moved += 1
    print(f"moved {moved} original(s) to data/_source/ (nothing deleted)")

    # --- audit trail ------------------------------------------------------
    ID_MAP.parent.mkdir(parents=True, exist_ok=True)
    with ID_MAP.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("participant_id", "new_file", "angle", "original_name", "original_path"),
        )
        writer.writeheader()
        for row in existing:
            writer.writerow(row)
        for op in operations:
            writer.writerow(
                {
                    "participant_id": op["participant_id"],
                    "new_file": str(op["destination"].relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "angle": op["angle"],
                    "original_name": op["original_name"],
                    "original_path": str(op["source"]),
                }
            )
    print(f"audit map written to {ID_MAP.relative_to(PROJECT_ROOT)} "
          f"({len(existing)} existing + {len(operations)} new rows)")

    # --- clear the emptied collection tree --------------------------------
    for folder in sorted(EXTRACTED.rglob("*"), reverse=True):
        if folder.is_dir() and not any(folder.iterdir()):
            folder.rmdir()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
