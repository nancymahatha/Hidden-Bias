"""Score all genuine and impostor pairs for a given model.

Generalises the original ArcFace-only pairing script. Embeddings are already
L2-normalised, so cosine similarity is the dot product.

Impostor sampling (FR12)
------------------------
Every unordered image pair is a candidate. Genuine pairs are always kept in
full, because they are the scarce class. Impostor pairs can be capped per
*participant-pair cluster* with ``--max-impostor-per-cluster``: the same two
people photographed four times each contribute 16 near-duplicate impostor
pairs, which adds no information but does inflate the apparent sample size.
Capping keeps the effective number of independent comparisons honest and makes
the pair count scale linearly rather than quadratically with dataset size.
Default is 0 (keep all pairs), matching the original behaviour.

Usage:
    python src/score_pairs.py --model arcface
    python src/score_pairs.py --model adaface
    python src/score_pairs.py --model edgeface
    python src/score_pairs.py --model arcface --max-impostor-per-cluster 4
"""

import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from model_zoo import AVAILABLE_MODELS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_FILE = PROJECT_ROOT / "metadata" / "eligible_aligned_images.csv"
RESULTS_DIR = PROJECT_ROOT / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=AVAILABLE_MODELS)
    parser.add_argument(
        "--max-impostor-per-cluster",
        type=int,
        default=0,
        help="cap impostor image pairs per participant-pair (0 = keep all)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    embeddings_file = RESULTS_DIR / f"{args.model}_embeddings.npz"
    output_file = RESULTS_DIR / f"{args.model}_pair_scores.csv"

    data = np.load(embeddings_file)
    embeddings = data["embeddings"].reshape(data["embeddings"].shape[0], -1)
    image_names = data["image_names"].astype(str)

    if embeddings.shape[1] != 512:
        raise ValueError(f"Expected 512-d embeddings, got {embeddings.shape}")

    with MANIFEST_FILE.open(newline="", encoding="utf-8") as file:
        manifest_rows = list(csv.DictReader(file))

    participant_by_image = {
        row["aligned_file"]: row["participant_id"].strip() for row in manifest_rows
    }
    angle_by_image = {
        row["aligned_file"]: row["angle"].strip() for row in manifest_rows
    }

    rows = []
    impostor_by_cluster = defaultdict(list)

    for first_index, second_index in combinations(range(len(image_names)), 2):
        first_image = image_names[first_index]
        second_image = image_names[second_index]

        first_participant = participant_by_image[first_image]
        second_participant = participant_by_image[second_image]

        similarity = float(np.dot(embeddings[first_index], embeddings[second_index]))
        pair_type = (
            "genuine" if first_participant == second_participant else "impostor"
        )

        row = {
            "model": args.model,
            "pair_type": pair_type,
            "first_participant_id": first_participant,
            "second_participant_id": second_participant,
            "first_angle": angle_by_image[first_image],
            "second_angle": angle_by_image[second_image],
            "first_image": first_image,
            "second_image": second_image,
            "cosine_similarity": round(similarity, 6),
        }

        if pair_type == "genuine" or args.max_impostor_per_cluster <= 0:
            rows.append(row)
        else:
            cluster = tuple(sorted((first_participant, second_participant)))
            impostor_by_cluster[cluster].append(row)

    capped_from = 0
    if impostor_by_cluster:
        rng = np.random.default_rng(args.seed)
        cap = args.max_impostor_per_cluster
        for cluster in sorted(impostor_by_cluster):
            candidates = impostor_by_cluster[cluster]
            capped_from += len(candidates)
            if len(candidates) <= cap:
                rows.extend(candidates)
                continue
            chosen = rng.choice(len(candidates), size=cap, replace=False)
            rows.extend(candidates[int(index)] for index in sorted(chosen))

    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    genuine = [r["cosine_similarity"] for r in rows if r["pair_type"] == "genuine"]
    impostor = [r["cosine_similarity"] for r in rows if r["pair_type"] == "impostor"]

    print(f"Model: {args.model}")
    print(f"Embedding array shape: {embeddings.shape}")
    print(f"Images compared: {len(image_names)}")
    print(f"Total pairs: {len(rows)}")
    print(f"Genuine pairs: {len(genuine)}")
    print(f"Impostor pairs: {len(impostor)}")
    if capped_from:
        print(
            f"Impostor sampling: capped at {args.max_impostor_per_cluster} "
            f"per participant-pair ({capped_from} candidates before capping)"
        )
    if genuine:
        print(f"Genuine similarity range: {min(genuine):.4f} to {max(genuine):.4f}")
    if impostor:
        print(f"Impostor similarity range: {min(impostor):.4f} to {max(impostor):.4f}")
    print(f"Saved scores to: {output_file}")


if __name__ == "__main__":
    main()
