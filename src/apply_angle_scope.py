"""Remove out-of-protocol angles from the inventory.

The inventory is the single source of truth for which images enter the
pipeline: preprocessing, quality control, the eligible manifest and embedding
extraction all read it. So dropping an angle is done here, once, rather than
being re-checked at every downstream stage.

What happens to the dropped rows
--------------------------------
They are not deleted. They move to ``metadata/excluded_images.csv`` with the
original participant ID intact, so the decision is auditable and reversible
(``--restore`` puts the full inventory back). A one-time backup of the
pre-filter inventory is kept at ``metadata/inventory_before_angle_scope.csv``.

Participant IDs are preserved exactly as they are. This script never reassigns
identities - see ``assign_test_ids.py`` for why that matters.

Usage
-----
    python src/apply_angle_scope.py --dry-run     # show what would happen
    python src/apply_angle_scope.py               # apply
    python src/apply_angle_scope.py --restore     # undo
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from protocol import ANGLES_IN_SCOPE, EXCLUDED_ANGLES, angle_counts, describe, split_by_scope

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INVENTORY = PROJECT_ROOT / "metadata" / "image_inventory.csv"
EXCLUDED_FILE = PROJECT_ROOT / "metadata" / "excluded_images.csv"
BACKUP = PROJECT_ROOT / "metadata" / "inventory_before_angle_scope.csv"


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    parser.add_argument("--restore", action="store_true", help="undo a previous scoping")
    args = parser.parse_args()

    if not INVENTORY.exists():
        print(f"Inventory not found: {INVENTORY}")
        print("Run src/create_inventory.py first.")
        return 1

    if args.restore:
        if not BACKUP.exists():
            print(f"No backup to restore from: {BACKUP}")
            return 1
        if args.dry_run:
            print(f"Would restore {BACKUP.name} -> {INVENTORY.name}")
            return 0
        shutil.copy2(BACKUP, INVENTORY)
        if EXCLUDED_FILE.exists():
            EXCLUDED_FILE.unlink()
        print(f"Restored {INVENTORY.name} from {BACKUP.name}.")
        return 0

    rows = read_rows(INVENTORY)
    fieldnames = list(rows[0].keys()) if rows else []

    in_scope, excluded, unknown = split_by_scope(rows)

    print(f"Protocol: {describe()}")
    print(f"Inventory: {INVENTORY.relative_to(PROJECT_ROOT)}  ({len(rows)} rows)")
    print()
    print("By angle:")
    for angle, count in angle_counts(rows).items():
        if angle in ANGLES_IN_SCOPE:
            verdict = "keep"
        elif angle in EXCLUDED_ANGLES:
            verdict = "drop"
        else:
            verdict = "UNKNOWN - kept, but check the folder name"
        print(f"  {angle:<14} {count:>3}  {verdict}")
    print()

    if unknown:
        labels = sorted({row["angle"] for row in unknown})
        print(f"WARNING: {len(unknown)} row(s) carry an angle outside both lists: "
              f"{', '.join(labels)}")
        print("  These are kept. Fix the folder name and re-run create_inventory.py,")
        print("  or add the label to protocol.ANGLES_IN_SCOPE if it is intentional.")
        print()

    participants_kept = len({row["participant_id"] for row in in_scope if row["participant_id"]})
    print(f"Result: keep {len(in_scope)} rows / {participants_kept} participants, "
          f"drop {len(excluded)} rows")

    if not excluded:
        print("Nothing to drop - the inventory is already scoped.")
        return 0

    if args.dry_run:
        print()
        print("Dry run - no files written.")
        for row in excluded:
            print(f"  would drop {row['participant_id']}  {row['angle']}")
        return 0

    if not BACKUP.exists():
        shutil.copy2(INVENTORY, BACKUP)
        print(f"Backup written: {BACKUP.name}")

    write_rows(INVENTORY, in_scope, fieldnames)
    write_rows(EXCLUDED_FILE, excluded, fieldnames)

    print()
    print(f"Rewrote {INVENTORY.name} with {len(in_scope)} rows.")
    print(f"Dropped rows saved to {EXCLUDED_FILE.name} ({len(excluded)} rows).")
    print()
    print("Next: re-run preprocessing so the aligned crops match the new inventory.")
    print("  python src/preprocess_faces.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
