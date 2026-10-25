"""Cohort score normalisation - an implementable fairness mitigation.

Why this exists
---------------
Raw cosine similarity is not comparable across people. Some faces simply sit
closer to the population mean, so they score higher against *everyone*: their
genuine scores go up, but so do their impostor scores. If a demographic group
happens to contain more "high-similarity" faces, its FMR rises at a fixed
global threshold and the audit reports a group effect that is really a
score-scale effect.

Cohort normalisation removes that person-specific offset. For each image ``i``
we compute its similarity to a cohort of *other* identities:

    mu_i    = mean_{j in cohort(i)} s_ij
    sigma_i = std_{j in cohort(i)} s_ij

and rescale a pair score symmetrically (S-norm):

    s'_ij = 0.5 * [ (s_ij - mu_i) / sigma_i + (s_ij - mu_j) / sigma_j ]

The cohort for image ``i`` deliberately **excludes every image of i's own
participant**. Otherwise genuine scores leak into the cohort statistics and the
normalisation quietly shrinks exactly the signal it is meant to preserve.

This is a post-hoc, model-agnostic mitigation: no retraining, no extra data.
Running the fairness audit with and without it answers a concrete question -
*how much of the observed group gap is a score-scale artefact?* - instead of
only recommending normalisation in the future work section.

Outputs
-------
results/<model>_pair_scores_znorm.csv   same schema as the raw pair file, with
                                        cosine_similarity holding the
                                        normalised score and an extra
                                        raw_cosine_similarity column
results/<model>_cohort_stats.csv        per-image mu/sigma, useful on its own:
                                        a group whose members all have high
                                        mu is a red flag

Usage
-----
    python src/score_normalization.py --model arcface
    python src/score_normalization.py --model arcface --method znorm
"""

from __future__ import annotations

import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from model_zoo import AVAILABLE_MODELS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
MANIFEST_FILE = PROJECT_ROOT / "metadata" / "eligible_aligned_images.csv"

EPSILON = 1e-8


def load_embeddings(model: str):
    path = RESULTS_DIR / f"{model}_embeddings.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run: python src/extract_embeddings.py --model {model}"
        )
    data = np.load(path)
    embeddings = data["embeddings"].reshape(data["embeddings"].shape[0], -1)
    return (
        embeddings,
        data["image_names"].astype(str),
        data["participant_ids"].astype(str),
        data["angles"].astype(str) if "angles" in data else None,
    )


def cohort_statistics(similarity: np.ndarray, participant_ids: np.ndarray):
    """Per-image mean/std of similarity to all *other-identity* images."""
    n_images = similarity.shape[0]
    mu = np.zeros(n_images, dtype=np.float64)
    sigma = np.ones(n_images, dtype=np.float64)

    for index in range(n_images):
        own_identity = participant_ids[index]
        mask = participant_ids != own_identity
        if mask.sum() < 2:
            # Degenerate cohort (e.g. a single participant in the dataset).
            continue
        values = similarity[index, mask]
        mu[index] = float(values.mean())
        std = float(values.std(ddof=1))
        sigma[index] = std if std > EPSILON else 1.0

    return mu, sigma


def normalised_matrix(similarity, mu, sigma, method: str) -> np.ndarray:
    """Apply S-norm (symmetric) or Z-norm (probe side only)."""
    standardised = (similarity - mu[:, None]) / sigma[:, None]

    if method == "znorm":
        # Asymmetric: only the first image of the pair is normalised. Kept for
        # comparison because it is the classical Z-norm; it is not symmetric,
        # so s'_ij != s'_ji. Not recommended for verification scoring.
        return standardised

    symmetric = 0.5 * (standardised + standardised.T)
    return symmetric


def read_angles(image_names):
    if not MANIFEST_FILE.exists():
        return {}
    with MANIFEST_FILE.open(newline="", encoding="utf-8") as file:
        return {
            row["aligned_file"]: row.get("angle", "")
            for row in csv.DictReader(file)
        }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, choices=AVAILABLE_MODELS)
    parser.add_argument(
        "--method",
        default="snorm",
        choices=("snorm", "znorm"),
        help="snorm = symmetric cohort normalisation (recommended)",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    embeddings, image_names, participant_ids, angles = load_embeddings(args.model)
    if angles is None:
        angle_by_image = read_angles(image_names)
    else:
        angle_by_image = dict(zip(image_names, angles))

    similarity = embeddings @ embeddings.T
    mu, sigma = cohort_statistics(similarity, participant_ids)
    normalised = normalised_matrix(similarity, mu, sigma, args.method)

    stats_file = RESULTS_DIR / f"{args.model}_cohort_stats.csv"
    with stats_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "image",
                "participant_id",
                "cohort_mean",
                "cohort_std",
                "raw_mean_similarity_all",
            ],
        )
        writer.writeheader()
        for index, image in enumerate(image_names):
            writer.writerow(
                {
                    "image": image,
                    "participant_id": participant_ids[index],
                    "cohort_mean": round(float(mu[index]), 6),
                    "cohort_std": round(float(sigma[index]), 6),
                    "raw_mean_similarity_all": round(
                        float(similarity[index].mean()), 6
                    ),
                }
            )

    output_file = RESULTS_DIR / f"{args.model}_pair_scores_znorm.csv"
    rows = []
    for first, second in combinations(range(len(image_names)), 2):
        same_participant = participant_ids[first] == participant_ids[second]
        rows.append(
            {
                "model": args.model,
                "pair_type": "genuine" if same_participant else "impostor",
                "first_participant_id": participant_ids[first],
                "second_participant_id": participant_ids[second],
                "first_angle": angle_by_image.get(image_names[first], ""),
                "second_angle": angle_by_image.get(image_names[second], ""),
                "first_image": image_names[first],
                "second_image": image_names[second],
                "cosine_similarity": round(float(normalised[first, second]), 6),
                "raw_cosine_similarity": round(float(similarity[first, second]), 6),
            }
        )

    with output_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    raw_genuine = np.array(
        [r["raw_cosine_similarity"] for r in rows if r["pair_type"] == "genuine"]
    )
    raw_impostor = np.array(
        [r["raw_cosine_similarity"] for r in rows if r["pair_type"] == "impostor"]
    )
    norm_genuine = np.array(
        [r["cosine_similarity"] for r in rows if r["pair_type"] == "genuine"]
    )
    norm_impostor = np.array(
        [r["cosine_similarity"] for r in rows if r["pair_type"] == "impostor"]
    )

    print(f"Model: {args.model}   method: {args.method}")
    print(f"Images: {len(image_names)}   pairs: {len(rows)}")
    print()
    print("Cohort statistics (per image, leave-one-identity-out):")
    print(f"  mu    range {mu.min():+.4f} .. {mu.max():+.4f}   spread {mu.std():.4f}")
    print(f"  sigma range {sigma.min():.4f} .. {sigma.max():.4f}")
    print()
    print("Score separation before / after normalisation:")
    print(
        f"  raw        genuine {raw_genuine.mean():+.4f}  "
        f"impostor {raw_impostor.mean():+.4f}  "
        f"gap {raw_genuine.mean() - raw_impostor.mean():.4f}"
    )
    print(
        f"  normalised genuine {norm_genuine.mean():+.4f}  "
        f"impostor {norm_impostor.mean():+.4f}  "
        f"gap {norm_genuine.mean() - norm_impostor.mean():.4f}"
    )
    print()
    print("(normalised scores are in cohort standard deviations, so the scale")
    print(" differs from raw cosine; compare the gaps, not the levels)")
    print()
    print(f"Saved: {output_file.name}, {stats_file.name}")


if __name__ == "__main__":
    main()
