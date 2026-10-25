"""Bootstrap confidence intervals for verification metrics.

Two resampling schemes are computed, because verification pairs are not
independent observations:

    pair     - resample individual genuine and impostor pairs with replacement
               (simple, but understates uncertainty because pairs that share a
               participant are correlated).
    subject  - cluster bootstrap: resample participants with replacement and
               take all of their genuine pairs, and resample participant-pair
               clusters for impostor scores. More conservative and preferred
               when reporting uncertainty.

Metrics bootstrapped: EER, TAR @ FMR=1%, TAR @ FMR=0.1%, ROC AUC.

Outputs:
    results/<model>_bootstrap_ci.csv
    results/<model>_bootstrap_distributions.png

Usage:
    python src/bootstrap_ci.py --model arcface --n-boot 2000
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from model_zoo import AVAILABLE_MODELS
from verification import eer, roc_auc, tar_at_fmr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

METRIC_NAMES = ("eer", "tar_at_fmr_1pct", "tar_at_fmr_0.1pct", "roc_auc")


def compute_metrics(genuine: np.ndarray, impostor: np.ndarray) -> dict:
    if len(genuine) == 0 or len(impostor) == 0:
        raise ValueError("Both genuine and impostor scores are required")

    eer_stats = eer(genuine, impostor)
    tar_1, _ = tar_at_fmr(genuine, impostor, 0.01)
    tar_01, _ = tar_at_fmr(genuine, impostor, 0.001)

    return {
        "eer": eer_stats["fmr"] / 2.0 + eer_stats["fnmr"] / 2.0,
        "tar_at_fmr_1pct": tar_1,
        "tar_at_fmr_0.1pct": tar_01,
        "roc_auc": roc_auc(genuine, impostor),
    }


def read_pair_rows(model: str):
    scores_file = RESULTS_DIR / f"{model}_pair_scores.csv"
    with scores_file.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def bootstrap_pair_level(genuine, impostor, n_boot, rng):
    samples = {name: [] for name in METRIC_NAMES}
    for _ in range(n_boot):
        resampled_genuine = rng.choice(genuine, size=len(genuine), replace=True)
        resampled_impostor = rng.choice(impostor, size=len(impostor), replace=True)
        try:
            metrics = compute_metrics(resampled_genuine, resampled_impostor)
        except ValueError:
            continue
        for name in METRIC_NAMES:
            samples[name].append(metrics[name])
    return {name: np.asarray(values) for name, values in samples.items()}


def bootstrap_subject_level(rows, n_boot, rng):
    genuine_by_subject = defaultdict(list)
    impostor_by_cluster = defaultdict(list)

    for row in rows:
        score = float(row["cosine_similarity"])
        if row["pair_type"] == "genuine":
            genuine_by_subject[row["first_participant_id"]].append(score)
        else:
            key = tuple(
                sorted(
                    (row["first_participant_id"], row["second_participant_id"])
                )
            )
            impostor_by_cluster[key].append(score)

    subject_keys = list(genuine_by_subject)
    cluster_keys = list(impostor_by_cluster)

    samples = {name: [] for name in METRIC_NAMES}
    for _ in range(n_boot):
        subject_index = rng.integers(0, len(subject_keys), len(subject_keys))
        cluster_index = rng.integers(0, len(cluster_keys), len(cluster_keys))

        genuine = np.concatenate(
            [genuine_by_subject[subject_keys[i]] for i in subject_index]
        )
        impostor = np.concatenate(
            [impostor_by_cluster[cluster_keys[i]] for i in cluster_index]
        )

        try:
            metrics = compute_metrics(genuine, impostor)
        except ValueError:
            continue
        for name in METRIC_NAMES:
            samples[name].append(metrics[name])

    return {name: np.asarray(values) for name, values in samples.items()}


def summarise_samples(point, samples, method, n_boot):
    rows = []
    for name in METRIC_NAMES:
        values = samples[name]
        if len(values) == 0:
            continue
        rows.append(
            {
                "model": None,
                "method": method,
                "metric": name,
                "point_estimate": round(float(point[name]), 6),
                "bootstrap_mean": round(float(np.mean(values)), 6),
                "bootstrap_std": round(float(np.std(values, ddof=1)), 6),
                "ci_low_2.5pct": round(float(np.percentile(values, 2.5)), 6),
                "ci_high_97.5pct": round(float(np.percentile(values, 97.5)), 6),
                "n_boot": int(len(values)),
                "n_boot_requested": int(n_boot),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=AVAILABLE_MODELS)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows = read_pair_rows(args.model)
    genuine = np.asarray(
        [float(r["cosine_similarity"]) for r in rows if r["pair_type"] == "genuine"],
        dtype=np.float32,
    )
    impostor = np.asarray(
        [float(r["cosine_similarity"]) for r in rows if r["pair_type"] == "impostor"],
        dtype=np.float32,
    )

    point = compute_metrics(genuine, impostor)

    pair_samples = bootstrap_pair_level(genuine, impostor, args.n_boot, rng)
    subject_samples = bootstrap_subject_level(rows, args.n_boot, rng)

    output_rows = summarise_samples(point, pair_samples, "pair", args.n_boot)
    output_rows += summarise_samples(point, subject_samples, "subject", args.n_boot)
    for row in output_rows:
        row["model"] = args.model

    fieldnames = [
        "model",
        "method",
        "metric",
        "point_estimate",
        "bootstrap_mean",
        "bootstrap_std",
        "ci_low_2.5pct",
        "ci_high_97.5pct",
        "n_boot",
        "n_boot_requested",
    ]
    ci_file = RESULTS_DIR / f"{args.model}_bootstrap_ci.csv"
    with ci_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(subject_samples["eer"], bins=40, color="#378ADD", alpha=0.85)
    axes[0].axvline(point["eer"], color="#A32D2D", linestyle="--", label="point")
    axes[0].set_title(f"{args.model} bootstrap EER (subject)")
    axes[0].set_xlabel("EER")
    axes[0].legend()

    axes[1].hist(
        subject_samples["tar_at_fmr_1pct"], bins=40, color="#639922", alpha=0.85
    )
    axes[1].axvline(
        point["tar_at_fmr_1pct"], color="#A32D2D", linestyle="--", label="point"
    )
    axes[1].set_title(f"{args.model} bootstrap TAR @ FMR=1% (subject)")
    axes[1].set_xlabel("TAR")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(RESULTS_DIR / f"{args.model}_bootstrap_distributions.png", dpi=200)
    plt.close(figure)

    print(f"Model: {args.model}  (n_boot requested = {args.n_boot}, seed = {args.seed})")
    print()
    print("metric              point    subject 95% CI        pair 95% CI")
    for name in METRIC_NAMES:
        subject_low = np.percentile(subject_samples[name], 2.5)
        subject_high = np.percentile(subject_samples[name], 97.5)
        pair_low = np.percentile(pair_samples[name], 2.5)
        pair_high = np.percentile(pair_samples[name], 97.5)
        print(
            f"{name:<19} {point[name]:.4f}   "
            f"[{subject_low:.4f}, {subject_high:.4f}]   "
            f"[{pair_low:.4f}, {pair_high:.4f}]"
        )
    print()
    print(f"Saved: {ci_file.name} and {args.model}_bootstrap_distributions.png")


if __name__ == "__main__":
    main()
