"""Keep exactly one source image per (participant, angle).

The collection protocol allows a participant to be photographed more than once
at the same angle (the roster builder reports repeated angles as a bonus, not an
error). Those repeats are useful while shooting but harmful in the analysis: two
crops of the same angle from the same session inflate the genuine-pair count
without adding new identity information, and they double-count one face in every
fairness cell.

This script reduces every participant to at most one image per required angle,
keeping the shot that the detector was most confident about (ties broken by the
higher Laplacian-variance blur score, i.e. the sharper crop). Losers are moved to
``data/_removed_extra_angles/<participant>/`` rather than deleted, and their rows
are dropped from ``metadata/image_inventory.csv`` so the rest of the pipeline
never sees them again.

After running, re-run the pipeline:
    python src/preprocess_faces.py --overwrite
    python src/quality_check_aligned.py
    python src/create_eligible_manifest.py
    bash run_all.sh

Usage
-----
    python src/dedupe_extra_angles.py            # dry run, report only
    python src/dedupe_extra_angles.py --apply    # move files and rewrite inventory
"""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "extracted"
INVENTORY = PROJECT_ROOT / "metadata" / "image_inventory.csv"
REPORT = PROJECT_ROOT / "metadata" / "face_preprocessing_report.csv"
ELIGIBLE = PROJECT_ROOT / "metadata" / "eligible_aligned_images.csv"
QUARANTINE = PROJECT_ROOT / "data" / "_removed_extra_angles"

REQUIRED_ANGLES = ("Front", "3-4 Left", "3-4 Right")


def load_quality() -> dict[str, tuple[float, float]]:
    """source_file -> (confidence, blur) for the crop that actually aligned."""
    quality: dict[str, tuple[float, float]] = {}
    if not REPORT.exists():
        return quality
    with REPORT.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") != "aligned":
                continue
            source = (row.get("source_file") or "").strip()
            if not source:
                continue
            try:
                confidence = float(row.get("confidence") or 0)
            except ValueError:
                confidence = 0.0
            quality[source] = (confidence, 0.0)
    # Blur is recorded on the aligned crop, not the source; map it through the
    # eligible manifest, which carries aligned_file + blur_score.
    if ELIGIBLE.exists():
        aligned_blur: dict[str, float] = {}
        with ELIGIBLE.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    aligned_blur[row["aligned_file"]] = float(row.get("blur_score") or 0)
                except (ValueError, KeyError):
                    continue
        if REPORT.exists():
            with REPORT.open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row.get("status") != "aligned":
                        continue
                    source = (row.get("source_file") or "").strip()
                    output = (row.get("output_file") or "").strip()
                    if source and output and output in aligned_blur:
                        conf = quality.get(source, (0.0, 0.0))[0]
                        quality[source] = (conf, aligned_blur[output])
    return quality


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="move files and rewrite the inventory")
    args = parser.parse_args()

    with INVENTORY.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fieldnames = list(rows[0].keys())

    quality = load_quality()

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["participant_id"].strip(), row["angle"].strip())].append(row)

    keep_rows: list[dict] = []
    drop_rows: list[dict] = []
    for (pid, angle), group in grouped.items():
        if len(group) == 1:
            keep_rows.append(group[0])
            continue
        # Highest detector confidence wins; sharper crop breaks ties.
        ranked = sorted(
            group,
            key=lambda r: quality.get(r["source_file"].strip(), (0.0, 0.0)),
            reverse=True,
        )
        keep_rows.append(ranked[0])
        drop_rows.extend(ranked[1:])

    keep_rows.sort(key=lambda r: (r["participant_id"], REQUIRED_ANGLES.index(r["angle"]) if r["angle"] in REQUIRED_ANGLES else 9))

    print(f"Inventory rows : {len(rows)}")
    print(f"Keep           : {len(keep_rows)}")
    print(f"Remove (extra) : {len(drop_rows)}")

    if drop_rows:
        print("\nExtras to remove:")
        for row in drop_rows:
            conf, blur = quality.get(row["source_file"].strip(), (0.0, 0.0))
            print(
                f"  {row['participant_id']} | {row['angle']:>10} | "
                f"{row['source_file']:<34} | conf={conf:.3f} blur={blur:8.1f}"
            )

    # Coverage after dedupe.
    present: dict[str, set[str]] = defaultdict(set)
    for row in keep_rows:
        present[row["participant_id"]].add(row["angle"])
    missing = {pid: [a for a in REQUIRED_ANGLES if a not in angles] for pid, angles in present.items()}
    missing = {pid: angles for pid, angles in missing.items() if angles}

    print(f"\nParticipants after dedupe : {len(present)}")
    print(f"Participants missing a required angle : {len(missing)}")
    for pid in sorted(missing):
        print(f"  {pid}: missing {', '.join(missing[pid])}")

    if not args.apply:
        print("\nDry run. Re-run with --apply to move files and rewrite the inventory.")
        return 0

    # Move the losing source files out of the pipeline's view.
    moved = 0
    for row in drop_rows:
        source = DATA_ROOT / row["source_file"].strip()
        if not source.exists():
            continue
        destination_dir = QUARANTINE / row["participant_id"]
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / source.name
        if destination.exists():
            destination.unlink()
        shutil.move(str(source), str(destination))
        moved += 1

    with INVENTORY.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(keep_rows)

    print(f"\nMoved {moved} file(s) to {QUARANTINE.relative_to(PROJECT_ROOT)}")
    print(f"Rewrote {INVENTORY.relative_to(PROJECT_ROOT)} with {len(keep_rows)} row(s)")
    print("\nNext:")
    print("  python src/preprocess_faces.py --overwrite")
    print("  python src/quality_check_aligned.py")
    print("  python src/create_eligible_manifest.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
