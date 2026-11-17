"""Identify which participant and angle each downloaded replacement belongs to.

Replacement photos arrive as a pile of files whose names say nothing about who is
in them. Renaming by hand is error-prone: a front photo filed as a profile
silently corrupts that person's genuine pairs.

Two things also break detection on real-world replacements, both seen in practice:

* **Lost orientation.** Phone photos carry their rotation in EXIF. WhatsApp and
  most browsers strip it, so a portrait shot lands on disk on its side and the
  detector finds nothing.
* **Face too large for the detector.** SCRFD is run at ``det_size=640``; when a
  face fills the frame, downscaling to 640 puts it past the largest anchor and it
  is missed. Padding the border fixes it without touching the face itself.

So each candidate is tried under four rotations and a couple of border paddings.
Every variant that yields exactly one face is embedded with ArcFace and matched
against the participants still missing an angle. The winning variant is the one
that is both detectable *and* most similar to a known participant — two
independent signals agreeing. The runner-up score is printed so a weak match is
visible rather than silent.

Nothing is written unless --apply is given, and only matches above --min-score.

Usage
-----
    python src/match_replacements.py --pattern "WhatsApp Image 2026-11-01 at *"
    python src/match_replacements.py --pattern "..." --apply
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from model_zoo import load_embedder  # noqa: E402
from preprocess_faces import load_detector  # noqa: E402

METADATA = PROJECT_ROOT / "metadata"
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "extracted"
EMBEDDINGS = PROJECT_ROOT / "results" / "arcface_embeddings.npz"
REQUIRED_ANGLES = ("Front", "3-4 Left", "3-4 Right")
ANGLE_FOLDER = {"Front": "Front", "3-4 Left": "3-4 Left", "3-4 Right": "3-4 Right"}
ANGLE_SUFFIX = {"Front": "front", "3-4 Left": "left", "3-4 Right": "right"}

ROTATIONS = (
    ("0", None),
    ("90", cv2.ROTATE_90_CLOCKWISE),
    ("180", cv2.ROTATE_180),
    ("270", cv2.ROTATE_90_COUNTERCLOCKWISE),
)
PADDINGS = (0.0, 0.2, 0.4)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def pad(image: np.ndarray, fraction: float) -> np.ndarray:
    if fraction <= 0:
        return image
    border = int(max(image.shape[:2]) * fraction)
    return cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_REPLICATE)


def variants(image: np.ndarray):
    """Every (label, image) worth trying: four rotations, then border padding."""
    for label, code in ROTATIONS:
        rotated = image if code is None else cv2.rotate(image, code)
        for fraction in PADDINGS:
            yield f"rot{label}+pad{int(fraction * 100)}", pad(rotated, fraction)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern", required=True, help="glob for the candidate files")
    parser.add_argument("--folder", default=str(Path.home() / "Downloads"))
    parser.add_argument("--min-score", type=float, default=0.35)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    candidates = sorted(Path(args.folder).glob(args.pattern))
    if not candidates:
        print(f"No files matched {args.pattern!r} in {args.folder}")
        return 1

    eligible = read_csv(METADATA / "eligible_aligned_images.csv")
    present: dict[str, set[str]] = defaultdict(set)
    for row in eligible:
        present[row["participant_id"]].add(row["angle"])
    missing = {
        pid: [a for a in REQUIRED_ANGLES if a not in angles]
        for pid, angles in present.items()
        if len(angles) < 3
    }
    if not missing:
        print("Nobody is missing an angle — nothing to match.")
        return 0

    store = np.load(EMBEDDINGS, allow_pickle=True)
    references: list[tuple[str, str, np.ndarray]] = [
        (str(pid), str(angle), vector)
        for pid, angle, vector in zip(store["participant_ids"], store["angles"], store["embeddings"])
        if str(pid) in missing
    ]

    detector = load_detector()
    embedder = load_embedder("arcface")
    from insightface.utils import face_align

    results = []
    for path in candidates:
        image = cv2.imread(str(path))
        if image is None:
            print(f"  ! unreadable: {path.name}")
            continue

        best = None
        for label, variant in variants(image):
            faces = detector.get(variant)
            if len(faces) != 1:
                continue
            face = faces[0]
            aligned = face_align.norm_crop(variant, landmark=face.kps, image_size=112)
            embedding = embedder.embed([aligned])[0]
            scores = sorted(
                ((float(np.dot(embedding, ref)), pid, angle) for pid, angle, ref in references),
                reverse=True,
            )
            top_score, top_pid, _ = scores[0]
            if best is None or top_score > best["score"]:
                runner = next((s for s in scores if s[1] != top_pid), (0.0, "-", "-"))
                best = {
                    "file": path,
                    "variant": label,
                    "image": variant,
                    "pid": top_pid,
                    "score": top_score,
                    "runner_up": runner[0],
                    "runner_pid": runner[1],
                    "det": float(face.det_score),
                }
        if best is None:
            print(f"  ! {path.name}: no usable face in any rotation or padding — skipped")
            continue
        best["needed"] = missing[best["pid"]][0]
        results.append(best)

    by_pid: dict[str, list[dict]] = defaultdict(list)
    for row in results:
        by_pid[row["pid"]].append(row)

    print(f"\nCandidates: {len(candidates)}   Participants missing an angle: {len(missing)}")
    print(f"{'file':<44}{'variant':<16}{'pid':<6}{'angle':<11}{'match':>7}{'runner':>8}{'det':>6}")
    print("-" * 100)
    for row in sorted(results, key=lambda r: -r["score"]):
        print(
            f"{row['file'].name[:42]:<44}{row['variant']:<16}{row['pid']:<6}{row['needed']:<11}"
            f"{row['score']:>7.3f}{row['runner_up']:>8.3f}{row['det']:>6.2f}"
        )

    collisions = {pid: items for pid, items in by_pid.items() if len(items) > 1}
    unassigned = sorted(pid for pid in missing if pid not in by_pid)
    weak = [row for row in results if row["score"] < args.min_score]

    if collisions:
        print("\nSeveral candidates matched the same person:")
        for pid, items in collisions.items():
            print(f"  {pid}: " + ", ".join(item["file"].name for item in items))
    if unassigned:
        print(f"\nStill missing, no candidate matched: {', '.join(unassigned)}")
    if weak:
        print(f"\nBelow --min-score {args.min_score}: " + ", ".join(r['file'].name for r in weak))

    if not args.apply:
        print("\nDry run. Add --apply to write the confident matches into data/raw/extracted/.")
        return 0

    copied = 0
    for row in results:
        if row["score"] < args.min_score or len(by_pid[row["pid"]]) > 1:
            continue
        pid, angle = row["pid"], row["needed"]
        target = DATA_ROOT / ANGLE_FOLDER[angle] / f"{pid}_{ANGLE_SUFFIX[angle]}.jpg"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            shutil.copy2(target, target.with_suffix(".previous.jpg"))
        # Re-check that what we are about to save is detectable by the real pipeline.
        check = detector.get(row["image"])
        if len(check) != 1:
            print(f"  ! {pid}: chosen variant not detectable on re-check — skipped")
            continue
        cv2.imwrite(str(target), row["image"], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        copied += 1
        print(f"  {row['file'].name}  [{row['variant']}]  ->  {target.relative_to(PROJECT_ROOT)}")

    print(f"\nCopied {copied} file(s). Re-run: python src/preprocess_faces.py --overwrite")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
