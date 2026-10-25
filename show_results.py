"""Print a readable summary of all saved results.

Reads the CSV files already in results/ — it does not recompute anything, so it
runs in under a second.

Usage:
    python show_results.py
"""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ["arcface", "adaface", "edgeface"]
WIDTH = 68


def read_csv(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def rule(char="="):
    print(char * WIDTH)


def main():
    rule()
    print(" FACE VERIFICATION RESULTS")
    print(f" project: {ROOT}")
    rule()

    summaries = {model: read_csv(RESULTS / f"{model}_summary.csv") for model in MODELS}

    first = next((rows[0] for rows in summaries.values() if rows), None)
    if first is None:
        print("No summary files found. Run the pipeline first (see run_all.sh).")
        return

    print(
        f"Dataset : {int(first['genuine_pairs']) + 0} genuine + "
        f"{int(first['impostor_pairs'])} impostor pairs "
        f"({int(first['genuine_pairs']) + int(first['impostor_pairs'])} total)"
    )
    print()

    print("--- Verification metrics by model ---")
    print(f"{'model':<10}{'ROC AUC':>10}{'EER':>9}{'TAR@1%':>10}{'TAR@0.1%':>11}")
    for model in MODELS:
        rows = summaries[model]
        if not rows:
            continue
        row = rows[0]
        print(
            f"{model:<10}{float(row['roc_auc']):>10.4f}"
            f"{float(row['eer']) * 100:>8.2f}%"
            f"{float(row['tar_at_fmr_1pct']):>10.4f}"
            f"{float(row['tar_at_fmr_0.1pct']):>11.4f}"
        )
    print()

    print("--- Similarity score distributions ---")
    print(f"{'model':<10}{'genuine mean':>14}{'impostor mean':>15}{'gap':>9}")
    for model in MODELS:
        rows = summaries[model]
        if not rows:
            continue
        row = rows[0]
        genuine_mean = float(row["genuine_mean"])
        impostor_mean = float(row["impostor_mean"])
        print(
            f"{model:<10}{genuine_mean:>14.4f}{impostor_mean:>15.4f}"
            f"{genuine_mean - impostor_mean:>9.4f}"
        )
    print()

    print("--- Bootstrap 95% CI (subject-clustered, 2000 resamples) ---")
    print(f"{'model':<10}{'metric':<18}{'point':>9}{'95% CI':>22}")
    for model in MODELS:
        rows = [
            r
            for r in read_csv(RESULTS / f"{model}_bootstrap_ci.csv")
            if r["method"] == "subject"
        ]
        for row in rows:
            ci = f"[{float(row['ci_low_2.5pct']):.3f}, {float(row['ci_high_97.5pct']):.3f}]"
            print(
                f"{model:<10}{row['metric']:<18}"
                f"{float(row['point_estimate']):>9.4f}{ci:>22}"
            )
    print()

    occlusion = read_csv(RESULTS / "occlusion_sensitivity_summary.csv")
    if occlusion:
        regions = []
        for row in occlusion:
            if row["region"] not in regions:
                regions.append(row["region"])
        lookup = {(r["model"], r["region"]): float(r["mean_delta"]) for r in occlusion}

        print("--- Occlusion sensitivity (mean similarity change) ---")
        print(f"{'region':<12}" + "".join(f"{m:>11}" for m in MODELS))
        for region in regions:
            line = f"{region:<12}"
            for model in MODELS:
                value = lookup.get((model, region))
                line += f"{value:>11.4f}" if value is not None else f"{'-':>11}"
            print(line)
        print("  (more negative = the model relies on that region more)")
        print()

    figures = sorted(RESULTS.glob("*.png"))
    if figures:
        print("--- Figures (open these to view the charts) ---")
        for figure in figures:
            print(f"  results/{figure.name}")


if __name__ == "__main__":
    main()
