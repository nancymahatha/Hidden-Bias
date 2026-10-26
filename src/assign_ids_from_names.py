"""Turn ``Name_front.jpg`` into ``P010_front.jpg``.

The collection filenames carry a person's name. Everything downstream should
carry an ID instead: the name is personally identifying, it is not unique (two
people can be called Sita Sharma), and it is easy to mistype. This script does
the conversion once, at the door, and keeps the only record of who is who in
``metadata/private/id_map.csv`` - a file that is gitignored and must stay on
this machine.

What it does
------------
1. Reads every image under the collection root.
2. Splits each filename into (name, angle): ``Kiran Basnet_left.jpg`` ->
   ("Kiran Basnet", "3-4 Left").
3. Groups by name, case-insensitive, whitespace-collapsed.
4. Assigns each group one participant ID, continuing from the highest ID
   already in the inventory, so the pilot's P001-P009 are never reused.
5. Renames every file to ``P010_front.jpg`` and writes the mapping.

After this runs, no filename contains a name, and ``create_inventory.py`` reads
the ID straight off the file.

The dangerous case, stated plainly
----------------------------------
Two different people with the same name are indistinguishable from one person
who submitted twice. The script cannot tell them apart. It prints every group
with more than one image per angle, which is the signature of the problem, and
expects you to look. If you find two people merged, rename the files to
``P010_...`` and ``P011_...`` by hand before running this.

Usage
-----
    python src/assign_ids_from_names.py                    # preview, no changes
    python src/assign_ids_from_names.py --apply            # rename + write map
    python src/assign_ids_from_names.py --apply --start 10
    python src/assign_ids_from_names.py --hide-names       # pseudonyms in output
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "raw" / "extracted"
INVENTORY = PROJECT_ROOT / "metadata" / "image_inventory.csv"
MAP_FILE = PROJECT_ROOT / "metadata" / "private" / "id_map.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

#: Longest patterns first, so "3-4 left" is not read as "left" and "from top"
#: is not read as "top".
ANGLE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"from[\s._-]*top", "From Top"),
    (r"3[\s._-]*4[\s._-]*left", "3-4 Left"),
    (r"3[\s._-]*4[\s._-]*right", "3-4 Right"),
    (r"front", "Front"),
    (r"left", "3-4 Left"),
    (r"right", "3-4 Right"),
    (r"top", "From Top"),
)

ANGLE_SLUG = {
    "Front": "front",
    "3-4 Left": "left",
    "3-4 Right": "right",
    "From Top": "top",
}


def split_name_angle(stem: str) -> tuple[str, str | None]:
    """Split ``Kiran Basnet_left`` into ("Kiran Basnet", "3-4 Left")."""
    for pattern, angle in ANGLE_PATTERNS:
        match = re.match(rf"^(?P<name>.+?)[\s._-]*(?:{pattern})$", stem, re.IGNORECASE)
        if match:
            name = match.group("name").strip(" _-.")
            if name:
                return name, angle
    return stem.strip(" _-."), None


def name_key(name: str) -> str:
    return " ".join(name.casefold().split())


def pseudonym(name: str) -> str:
    return "name_" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]


def highest_existing_id() -> int:
    """Continue numbering after the IDs already in the inventory."""
    if not INVENTORY.exists():
        return 0
    highest = 0
    with INVENTORY.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            match = re.match(r"^P(\d+)$", (row.get("participant_id") or "").strip())
            if match:
                highest = max(highest, int(match.group(1)))
    return highest


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--apply", action="store_true", help="rename files and write the map")
    parser.add_argument("--start", type=int, default=None, help="first ID to assign")
    parser.add_argument("--hide-names", action="store_true", help="print pseudonyms")
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.exists():
        print(f"Folder not found: {root}")
        return 1

    images = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        print(f"No images under {root}")
        return 1

    groups: dict[str, list[tuple[Path, str | None]]] = defaultdict(list)
    display: dict[str, str] = {}
    for path in images:
        name, angle = split_name_angle(path.stem)
        key = name_key(name)
        groups[key].append((path, angle))
        display.setdefault(key, " ".join(name.split()))

    start = args.start if args.start is not None else highest_existing_id() + 1

    print(f"Root   : {root.relative_to(PROJECT_ROOT) if root.is_relative_to(PROJECT_ROOT) else root}")
    print(f"Images : {len(images)}   People found: {len(groups)}   First ID: P{start:03d}")
    print()

    header = f"{'id':<6} {'name':<26} {'imgs':>4}  angles"
    print(header)
    print("-" * len(header))

    assignments = []
    for offset, key in enumerate(sorted(groups)):
        participant = f"P{start + offset:03d}"
        files = groups[key]
        angles = sorted({angle or "?" for _, angle in files})
        label = pseudonym(display[key]) if args.hide_names else display[key]
        print(f"{participant:<6} {label:<26} {len(files):>4}  {', '.join(angles)}")
        assignments.append((participant, key, display[key], files))

    print()

    # --- the failure mode worth stopping for ------------------------------
    suspect = []
    for participant, key, name, files in assignments:
        per_angle = Counter(angle or "?" for _, angle in files)
        duplicated = {angle: count for angle, count in per_angle.items() if count > 1}
        if duplicated:
            suspect.append((participant, name, duplicated))

    if suspect:
        print("CHECK BEFORE APPLYING - more than one image at the same angle:")
        for participant, name, duplicated in suspect:
            label = pseudonym(name) if args.hide_names else name
            spread = ", ".join(f"{angle} x{count}" for angle, count in duplicated.items())
            print(f"  {participant}  {label:<24} {spread}")
        print()
        print("  Either two people share this name, or one person submitted twice.")
        print("  If they are different people, split them by hand into two IDs first.")
        print()

    no_angle = [(p, n) for p, _, n, files in assignments for _, a in files if a is None]
    if no_angle:
        print(f"{len(no_angle)} image(s) have no angle in the filename and will be left")
        print("unrenamed. Add _front / _left / _right / _top and run again.")
        print()

    if not args.apply:
        print("Preview only. Nothing changed.")
        print("Run with --apply to rename the files and write the mapping.")
        return 0

    # --- rename -----------------------------------------------------------
    renames = []
    clashes = []
    for participant, key, name, files in assignments:
        for path, angle in files:
            if angle is None:
                continue
            target = path.with_name(f"{participant}_{ANGLE_SLUG[angle]}{path.suffix.lower()}")
            if target.exists() and target != path:
                clashes.append((path, target))
                continue
            if target != path:
                renames.append((path, target, participant, name, angle))

    # Two sources can map onto the same target when one person has two images at
    # the same angle. Detect that before touching the filesystem, or the second
    # rename would silently overwrite the first.
    target_counts = Counter(target for _, target, _, _, _ in renames)
    for source, target, _, _, _ in renames:
        if target_counts[target] > 1:
            clashes.append((source, target))

    if clashes:
        print(f"{len(clashes)} rename(s) would collide - nothing renamed.")
        seen = set()
        for source, target in clashes:
            if target in seen:
                continue
            seen.add(target)
            print(f"  {source.name} -> {target.name}")
        print()
        print("Two images want the same name. Split them by hand: rename one to a")
        print("different participant ID (a second person) or delete the duplicate.")
        return 1

    for source, target, _, _, _ in renames:
        source.rename(target)

    MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
    with MAP_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["participant_id", "name", "images", "angles"])
        for participant, key, name, files in assignments:
            angles = sorted({angle or "" for _, angle in files})
            writer.writerow([participant, name, len(files), ";".join(angles)])

    print(f"Renamed {len(renames)} file(s).")
    print(f"Mapping written to {MAP_FILE.relative_to(PROJECT_ROOT)} (gitignored - keep it local).")
    print()
    print("Next: python src/create_inventory.py --force")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
