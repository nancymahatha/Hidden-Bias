import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    det_curve,
    roc_curve,
)


SCORES_FILE = Path("results/arcface_pair_scores.csv")
RESULTS_DIR = Path("results")
METRICS_FILE = RESULTS_DIR / "arcface_metrics.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

genuine_scores = []
impostor_scores = []

with SCORES_FILE.open(newline="", encoding="utf-8") as file:
    rows = list(csv.DictReader(file))

for row in rows:
    score = float(row["cosine_similarity"])

    if row["pair_type"] == "genuine":
        genuine_scores.append(score)
    elif row["pair_type"] == "impostor":
        impostor_scores.append(score)

genuine_scores = np.array(genuine_scores, dtype=np.float32)
impostor_scores = np.array(impostor_scores, dtype=np.float32)

scores = np.concatenate([genuine_scores, impostor_scores])
labels = np.concatenate(
    [
        np.ones(len(genuine_scores), dtype=np.int32),
        np.zeros(len(impostor_scores), dtype=np.int32),
    ]
)

false_positive_rate, true_positive_rate, roc_thresholds = roc_curve(
    labels,
    scores,
)
roc_auc = auc(false_positive_rate, true_positive_rate)

det_fmr, det_fnmr, det_thresholds = det_curve(labels, scores)

thresholds = np.unique(scores)
threshold_rows = []

for threshold in thresholds:
    false_matches = np.sum(impostor_scores >= threshold)
    false_non_matches = np.sum(genuine_scores < threshold)

    fmr = false_matches / len(impostor_scores)
    fnmr = false_non_matches / len(genuine_scores)
    tar = 1.0 - fnmr

    threshold_rows.append(
        {
            "threshold": threshold,
            "fmr": fmr,
            "fnmr": fnmr,
            "tar": tar,
            "difference": abs(fmr - fnmr),
        }
    )

eer_row = min(threshold_rows, key=lambda row: row["difference"])

with METRICS_FILE.open("w", newline="", encoding="utf-8") as file:
    fieldnames = ["threshold", "fmr", "fnmr", "tar", "difference"]
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(threshold_rows)

plt.figure()
plt.plot(false_positive_rate, true_positive_rate, label=f"AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Match Rate")
plt.ylabel("True Acceptance Rate")
plt.title("ArcFace ROC Curve")
plt.legend()
plt.grid(True)
plt.savefig(RESULTS_DIR / "arcface_roc_curve.png", dpi=200)
plt.close()

plt.figure()
plt.plot(det_fmr, det_fnmr)
plt.xlabel("False Match Rate")
plt.ylabel("False Non-Match Rate")
plt.title("ArcFace DET Curve")
plt.grid(True)
plt.savefig(RESULTS_DIR / "arcface_det_curve.png", dpi=200)
plt.close()

print(f"Images scored: {len(set(row['first_image'] for row in rows) | set(row['second_image'] for row in rows))}")
print(f"Genuine pairs: {len(genuine_scores)}")
print(f"Impostor pairs: {len(impostor_scores)}")
print(f"ROC AUC: {roc_auc:.4f}")
print()
print("Approximate equal-error threshold:")
print(f"Threshold: {eer_row['threshold']:.4f}")
print(f"FMR: {eer_row['fmr']:.4f}")
print(f"FNMR: {eer_row['fnmr']:.4f}")
print(f"TAR: {eer_row['tar']:.4f}")
print()
print(f"Saved metrics: {METRICS_FILE}")
print("Saved ROC curve: results/arcface_roc_curve.png")
print("Saved DET curve: results/arcface_det_curve.png")