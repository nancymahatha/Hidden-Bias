"""Compute verification metrics and ROC/DET curves for a model.

Produces, per model:
    results/<model>_metrics.csv     - FMR/FNMR/TAR threshold sweep
    results/<model>_summary.csv     - headline metrics (EER, TAR@FMR, AUC, ...)
    results/<model>_roc_curve.png
    results/<model>_det_curve.png

Usage:
    python src/evaluate_model.py --model arcface
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, det_curve, roc_curve

from model_zoo import AVAILABLE_MODELS
from verification import load_pair_scores, summarise

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=AVAILABLE_MODELS)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    genuine, impostor = load_pair_scores(args.model)

    scores = np.concatenate([genuine, impostor])
    labels = np.concatenate(
        [np.ones(len(genuine), dtype=np.int32), np.zeros(len(impostor), dtype=np.int32)]
    )

    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc_value = auc(fpr, tpr)
    det_fmr, det_fnmr, _ = det_curve(labels, scores)

    metrics_file = RESULTS_DIR / f"{args.model}_metrics.csv"
    threshold_rows = []
    for threshold in np.unique(scores):
        fmr = float(np.mean(impostor >= threshold))
        fnmr = float(np.mean(genuine < threshold))
        threshold_rows.append(
            {
                "threshold": float(threshold),
                "fmr": fmr,
                "fnmr": fnmr,
                "tar": 1.0 - fnmr,
                "difference": abs(fmr - fnmr),
            }
        )

    with metrics_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["threshold", "fmr", "fnmr", "tar", "difference"]
        )
        writer.writeheader()
        writer.writerows(threshold_rows)

    summary = summarise(genuine, impostor)
    summary_file = RESULTS_DIR / f"{args.model}_summary.csv"
    with summary_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    plt.figure()
    plt.plot(fpr, tpr, label=f"{args.model} (AUC = {roc_auc_value:.4f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="grey")
    plt.xlabel("False Match Rate")
    plt.ylabel("True Acceptance Rate")
    plt.title(f"{args.model} ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig(RESULTS_DIR / f"{args.model}_roc_curve.png", dpi=200)
    plt.close()

    plt.figure()
    plt.plot(det_fmr, det_fnmr, label=args.model)
    plt.xlabel("False Match Rate")
    plt.ylabel("False Non-Match Rate")
    plt.title(f"{args.model} DET Curve")
    plt.grid(True)
    plt.savefig(RESULTS_DIR / f"{args.model}_det_curve.png", dpi=200)
    plt.close()

    print(f"Model: {args.model}")
    print(f"Genuine pairs: {len(genuine)}")
    print(f"Impostor pairs: {len(impostor)}")
    print(f"ROC AUC: {summary['roc_auc']:.4f}")
    print(
        "EER: {:.4f} (threshold {:.4f}, FMR {:.4f}, FNMR {:.4f})".format(
            summary["eer"],
            summary["eer_threshold"],
            summary["fmr_at_eer"],
            summary["fnmr_at_eer"],
        )
    )
    print(f"TAR @ FMR=1%: {summary['tar_at_fmr_1pct']:.4f}")
    print(f"TAR @ FMR=0.1%: {summary['tar_at_fmr_0.1pct']:.4f}")
    print(f"Saved: {metrics_file.name}, {summary_file.name}, ROC and DET curves")


if __name__ == "__main__":
    main()
