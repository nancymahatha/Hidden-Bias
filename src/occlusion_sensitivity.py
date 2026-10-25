"""Occlusion-based sensitivity analysis.

For every genuine verification pair, a facial region is occluded (filled with
black) in *both* images, the embeddings are recomputed with the same model, and
the change in cosine similarity is recorded:

    delta = similarity(occluded pair) - similarity(original pair)

A large negative delta means the model relies heavily on that region; a delta
near zero means the region contributes little to the pair score.

Region coordinates are defined on the 112x112 ArcFace-aligned template and are
therefore identical across models.

Outputs:
    results/occlusion_sensitivity.csv           - per-pair, per-region deltas
    results/occlusion_sensitivity_summary.csv   - per-model, per-region summary
    results/occlusion_sensitivity.png           - grouped bar chart
    results/occlusion_region_map.png            - region layout on a sample face

Usage:
    python src/occlusion_sensitivity.py --models arcface adaface edgeface
"""

import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import cv2
import numpy as np

from model_zoo import AVAILABLE_MODELS, load_embedder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_FILE = PROJECT_ROOT / "metadata" / "eligible_aligned_images.csv"
IMAGE_ROOT = PROJECT_ROOT / "data" / "processed" / "retinaface_aligned"
RESULTS_DIR = PROJECT_ROOT / "results"

# (x1, y1, x2, y2) boxes on the 112x112 aligned face.
REGIONS = {
    "left_eye": [(24, 38, 52, 66)],
    "right_eye": [(60, 38, 88, 66)],
    "nose": [(44, 62, 68, 86)],
    "mouth": [(38, 82, 74, 104)],
    "cheeks": [(16, 62, 38, 92), (74, 62, 96, 92)],
}

MODEL_COLOURS = {
    "arcface": "#378ADD",
    "adaface": "#639922",
    "edgeface": "#D4537E",
}


def occlude(image: np.ndarray, boxes) -> np.ndarray:
    occluded = image.copy()
    for x1, y1, x2, y2 in boxes:
        occluded[y1:y2, x1:x2] = 0
    return occluded


def load_eligible():
    with MANIFEST_FILE.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    images = []
    names = []
    participants = []
    for row in rows:
        image = cv2.imread(str(IMAGE_ROOT / row["aligned_file"]))
        if image is None:
            continue
        images.append(image)
        names.append(row["aligned_file"])
        participants.append(row["participant_id"])

    return images, names, participants


def genuine_pair_indices(participants):
    pairs = []
    for first, second in combinations(range(len(participants)), 2):
        if participants[first] == participants[second]:
            pairs.append((first, second))
    return pairs


def similarity_matrix(embeddings):
    return embeddings @ embeddings.T


def analyse_model(model_name, images, names, pairs):
    embedder = load_embedder(model_name)
    base_embeddings = embedder.embed(images)
    base_similarities = similarity_matrix(base_embeddings)

    per_pair_rows = []
    summary = {}

    for region, boxes in REGIONS.items():
        occluded_images = [occlude(image, boxes) for image in images]
        occluded_embeddings = embedder.embed(occluded_images)
        occluded_similarities = similarity_matrix(occluded_embeddings)

        deltas = []
        for first, second in pairs:
            base_score = float(base_similarities[first, second])
            occluded_score = float(occluded_similarities[first, second])
            delta = occluded_score - base_score
            deltas.append(delta)
            per_pair_rows.append(
                {
                    "model": model_name,
                    "region": region,
                    "first_image": names[first],
                    "second_image": names[second],
                    "base_similarity": round(base_score, 6),
                    "occluded_similarity": round(occluded_score, 6),
                    "delta": round(delta, 6),
                }
            )

        deltas = np.asarray(deltas)
        summary[region] = {
            "model": model_name,
            "region": region,
            "n_pairs": int(len(deltas)),
            "mean_base_similarity": round(float(np.mean(base_similarities[pairs[:, 0], pairs[:, 1]])), 6)
            if len(pairs)
            else "",
            "mean_delta": round(float(np.mean(deltas)), 6),
            "mean_abs_delta": round(float(np.mean(np.abs(deltas))), 6),
            "std_delta": round(float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0, 6),
            "max_drop": round(float(np.min(deltas)), 6),
        }

    return per_pair_rows, summary


def save_region_map(images):
    sample = images[0].copy()
    for boxes in REGIONS.values():
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(sample, (x1, y1), (x2, y2), (0, 0, 255), 1)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
    axes[0].imshow(cv2.cvtColor(images[0], cv2.COLOR_BGR2RGB))
    axes[0].set_title("Aligned face (112x112)")
    axes[1].imshow(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Occlusion regions")
    for axis in axes:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "occlusion_region_map.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=list(AVAILABLE_MODELS))
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    images, names, participants = load_eligible()
    pairs = np.asarray(genuine_pair_indices(participants))

    save_region_map(images)
    print(f"Aligned images: {len(images)}")
    print(f"Genuine pairs analysed: {len(pairs)}")
    print(f"Regions: {', '.join(REGIONS)}")
    print()

    all_pair_rows = []
    summaries = defaultdict(dict)

    for model_name in args.models:
        print(f"Running occlusion analysis for {model_name} ...")
        per_pair_rows, summary = analyse_model(model_name, images, names, pairs)
        all_pair_rows.extend(per_pair_rows)
        for region, values in summary.items():
            summaries[region][model_name] = values

    pair_file = RESULTS_DIR / "occlusion_sensitivity.csv"
    with pair_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_pair_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_pair_rows)

    summary_rows = [
        summaries[region][model]
        for region in REGIONS
        for model in args.models
        if model in summaries[region]
    ]
    summary_file = RESULTS_DIR / "occlusion_sensitivity_summary.csv"
    with summary_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    regions = list(REGIONS)
    x = np.arange(len(regions))
    width = 0.8 / len(args.models)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for index, model in enumerate(args.models):
        means = [summaries[region][model]["mean_delta"] for region in regions]
        ax.bar(
            x + index * width,
            means,
            width,
            label=model,
            color=MODEL_COLOURS.get(model, "#888780"),
        )
    ax.set_xticks(x + width * (len(args.models) - 1) / 2)
    ax.set_xticklabels(regions)
    ax.set_ylabel("Mean similarity change (occluded - original)")
    ax.set_title("Occlusion sensitivity by facial region")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "occlusion_sensitivity.png", dpi=200)
    plt.close(fig)

    print()
    print("Mean similarity change by region (more negative = more sensitive):")
    header = "region".ljust(12) + "".join(m.rjust(12) for m in args.models)
    print(header)
    for region in regions:
        line = region.ljust(12)
        for model in args.models:
            line += f"{summaries[region][model]['mean_delta']:>12.4f}"
        print(line)

    print()
    print(f"Saved: {pair_file.name}, {summary_file.name}")
    print("Saved: occlusion_sensitivity.png, occlusion_region_map.png")


if __name__ == "__main__":
    main()
