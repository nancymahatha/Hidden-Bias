"""Check a new batch of loose photos against the identities already imported.

Adding photos is the one step where a silent mistake is expensive. Two failure
modes both corrupt the analysis without raising an error:

1. **The same person imported twice.** The pairs between the two copies are
   labelled impostor but are really genuine, which inflates the false match
   rate. This is invisible in the filenames when the batch is numbered
   inconsistently (``adult rai male`` vs ``adult rai male 2``).
2. **Two people merged into one ID.** Their genuine pairs become impostor
   pairs, which deflates the false match rate and creates fake "hard" pairs.

Neither is detectable from names alone, so this script asks the model. It
aligns and embeds the new files, then reports the highest similarity between
each new person and every identity already in the pipeline.

Reading the output:

    max similarity > 0.50   almost certainly the same person - do not add
    0.35 - 0.50             ambiguous - look at the thumbnails before deciding
    < 0.35                  different people

The thresholds come from the measured distributions on this dataset: genuine
pairs average 0.66, impostor pairs average 0.03 and reach 0.35 at the extreme.
So 0.50 is comfortably above anything a stranger produces, and 0.35 is the
observed impostor ceiling.

Run:
    python src/check_new_batch.py
    python src/check_new_batch.py --folder data/raw
    python src/check_new_batch.py --model adaface
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_roster import parse_filename, person_key  # noqa: E402
from model_zoo import load_embedder  # noqa: E402
from preprocess_faces import MIN_CONFIDENCE, load_detector  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "data" / "raw"
RESULTS = PROJECT_ROOT / "results"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

#: Similarity above which two groups are treated as the same person.
DUPLICATE_AT = 0.50
#: Similarity above which the answer is "look at the pictures".
AMBIGUOUS_AT = 0.35


def align_image(detector, path: Path):
    """Detect the largest face and return the 112x112 aligned crop, or None."""
    import cv2
    from insightface.utils import face_align

    image = cv2.imread(str(path))
    if image is None:
        return None, "unreadable"
    faces = detector.get(image)
    if not faces:
        return None, "no face"
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    if float(face.det_score) < MIN_CONFIDENCE:
        return None, f"low confidence {float(face.det_score):.2f}"
    return face_align.norm_crop(image, landmark=face.kps, image_size=112), ""


def group_new_files(folder: Path) -> dict[str, list[Path]]:
    """Group loose files in *folder* by the person label parsed from the name."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label, _angles = parse_filename(path.stem)
        groups[person_key(label) or path.stem.casefold()].append(path)
    return dict(groups)


def load_existing(model: str) -> tuple[list[str], np.ndarray]:
    """Participant IDs and embeddings already in the pipeline."""
    path = RESULTS / f"{model}_embeddings.npz"
    if not path.exists():
        raise SystemExit(f"missing {path} - run extract_embeddings.py first")
    data = np.load(path, allow_pickle=True)
    return list(data["participant_ids"]), data["embeddings"].astype(np.float32)


def max_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Highest cosine similarity between any row of *a* and any row of *b*."""
    return float(np.max(a @ b.T))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--folder", default=str(RAW), help="folder of loose photos")
    parser.add_argument("--model", default="arcface", help="embedder used to compare")
    args = parser.parse_args()

    folder = Path(args.folder)
    groups = group_new_files(folder)
    if not groups:
        print(f"no loose photos in {folder}")
        return 0

    print(f"checking {sum(len(v) for v in groups.values())} photos "
          f"across {len(groups)} new people in {folder}")
    print(f"comparing with {args.model}\n")

    detector = load_detector()
    embedder = load_embedder(args.model)

    # --- embed the new batch -------------------------------------------------
    new_vectors: dict[str, np.ndarray] = {}
    failures: list[str] = []
    for key, paths in sorted(groups.items()):
        vectors = []
        for path in paths:
            crop, why = align_image(detector, path)
            if crop is None:
                failures.append(f"{path.name}: {why}")
                continue
            vectors.append(embedder.embed([crop])[0])
        if vectors:
            new_vectors[key] = np.vstack(vectors)
        else:
            failures.append(f"{key}: no usable images at all")

    if failures:
        print("images that could not be used:")
        for line in failures:
            print(f"  {line}")
        print()

    # --- compare against the existing identities ----------------------------
    participant_ids, existing = load_existing(args.model)
    by_participant: dict[str, list[np.ndarray]] = defaultdict(list)
    for pid, vector in zip(participant_ids, existing):
        by_participant[pid].append(vector)
    stacked = {
        pid: np.vstack(vectors) for pid, vectors in by_participant.items()
    }

    print("closest existing identity for each new person")
    print(f"{'new person':<24} {'best match':<10} {'sim':>6}  verdict")
    print("-" * 68)
    duplicates: list[str] = []
    for key in sorted(new_vectors):
        scores = [
            (pid, max_similarity(new_vectors[key], vectors))
            for pid, vectors in stacked.items()
        ]
        scores.sort(key=lambda item: item[1], reverse=True)
        pid, score = scores[0]
        if score >= DUPLICATE_AT:
            verdict = "DUPLICATE - do not add"
            duplicates.append(key)
        elif score >= AMBIGUOUS_AT:
            verdict = "ambiguous - inspect"
        else:
            verdict = "new person"
        print(f"{key:<24} {pid:<10} {score:>6.3f}  {verdict}")

    # --- compare the new people with each other -----------------------------
    if len(new_vectors) > 1:
        print("\nclosest other new person (catches one person split across labels)")
        print(f"{'person':<24} {'closest':<24} {'sim':>6}  verdict")
        print("-" * 74)
        keys = sorted(new_vectors)
        for index, key in enumerate(keys):
            best_key, best_score = "", -1.0
            for other in keys:
                if other == key:
                    continue
                score = max_similarity(new_vectors[key], new_vectors[other])
                if score > best_score:
                    best_key, best_score = other, score
            if best_score >= DUPLICATE_AT:
                verdict = "SAME PERSON - merge these labels"
                duplicates.append(f"{key} == {best_key}")
            elif best_score >= AMBIGUOUS_AT:
                verdict = "ambiguous - inspect"
            else:
                verdict = "different people"
            print(f"{key:<24} {best_key:<24} {best_score:>6.3f}  {verdict}")

    print()
    if duplicates:
        print("ACTION NEEDED:")
        for item in sorted(set(duplicates)):
            print(f"  {item}")
        return 1
    print("no duplicates detected - safe to import this batch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
