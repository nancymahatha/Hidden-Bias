"""FR19 - cross-model consistency of the per-group differences.

A fairness finding is only worth reporting if it survives a change of model. If
ArcFace ranks Newar worst and EdgeFace ranks Newar best, the "finding" is a
property of the embedder, not of the population - which is itself a result, but
a completely different one.

This stage reads the per-model fairness tables and answers two questions:

1. **Do the models agree on the ordering of the groups?**
   Kendall's tau on the EER ranking (``RANK_METRIC``), pairwise between models. tau
   near +1 means the models rank the groups identically; near 0 means the ranking
   carries no shared signal. EER is used rather than TAR because TAR saturates at
   1.000 for most groups at this sample size, which ties every group and makes the
   ranking uninformative.

2. **Do the models agree on the direction of every pairwise difference?**
   For each pair of groups, the sign of (EER_a - EER_b) is computed per model.
   ``sign_agreement`` is the fraction of group pairs where all models point the
   same way. This is stricter than tau and easier to state in a report.

Outputs (per attribute, plus one summary):
    results/cross_model_<attribute>_ranks.csv
    results/cross_model_<attribute>_pairs.csv
    results/cross_model_summary.csv
    results/cross_model_<attribute>.png

Run:
    python src/cross_model_fairness.py
    python src/cross_model_fairness.py --attributes ethnicity gender
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

MODELS = ("arcface", "adaface", "edgeface")

#: metric -> whether a larger value is better, used to orient the ranking
METRICS = {
    "eer": False,
    "tar_at_global_thr": True,
    "tar_at_fmr_1pct": True,
    "fmr_at_global_thr": False,
}

#: The ranking metric. TAR is the natural choice but it saturates at 1.000 once
#: a group's genuine pairs all clear the threshold, which happens for most
#: groups at this sample size - every group then ties and Kendall's tau
#: collapses to 0 for a reason that has nothing to do with disagreement.
#: EER stays continuous in that regime, so it carries the ranking instead.
RANK_METRIC = "eer"

#: Two groups is enough for a sign comparison (one pair); tau needs three.
MIN_GROUPS_FOR_SIGN = 2
MIN_GROUPS_FOR_TAU = 3


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, fieldnames, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def load_groups(model: str, attribute: str) -> dict[str, dict]:
    """Usable group rows for one model x attribute, keyed by group."""
    rows = read_csv(RESULTS_DIR / f"fairness_{model}_{attribute}_groups.csv")
    usable = [row for row in rows if row.get("status") == "ok"]
    return {row["group"]: row for row in usable}


def kendall_tau(rank_a: list[float], rank_b: list[float]) -> tuple[float, float]:
    """Kendall's tau-b with a normal approximation p-value.

    Implemented directly so the stage does not depend on scipy's tie handling
    for the tiny group counts here (5 groups at most).
    """
    n = len(rank_a)
    if n < 3:
        return float("nan"), float("nan")
    concordant = discordant = 0
    ties_a = ties_b = 0
    for i, j in itertools.combinations(range(n), 2):
        da = rank_a[i] - rank_a[j]
        db = rank_b[i] - rank_b[j]
        if da == 0 and db == 0:
            continue
        if da == 0:
            ties_a += 1
        elif db == 0:
            ties_b += 1
        elif (da > 0) == (db > 0):
            concordant += 1
        else:
            discordant += 1
    pairs = n * (n - 1) / 2
    denominator = math.sqrt((pairs - ties_a) * (pairs - ties_b))
    if denominator == 0:
        return float("nan"), float("nan")
    tau = (concordant - discordant) / denominator
    # normal approximation, adequate for the n here and reported as a guide
    variance = 2.0 * (2 * n + 5) / (9 * n * (n - 1))
    z = tau / math.sqrt(variance) if variance > 0 else 0.0
    p_value = math.erfc(abs(z) / math.sqrt(2))
    return tau, p_value


def sign_agreement(table: dict[str, dict[str, float]], groups: list[str]) -> float:
    """Fraction of group pairs where every model orders the two the same way."""
    comparable = 0
    agree = 0
    for first, second in itertools.combinations(groups, 2):
        signs = []
        for model_values in table.values():
            a, b = model_values.get(first), model_values.get(second)
            if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)):
                signs = []
                break
            signs.append(1 if a > b else -1 if a < b else 0)
        if not signs or 0 in signs:
            continue
        comparable += 1
        if len(set(signs)) == 1:
            agree += 1
    return agree / comparable if comparable else float("nan")


def analyse_attribute(attribute: str) -> dict | None:
    per_model = {model: load_groups(model, attribute) for model in MODELS}
    per_model = {model: rows for model, rows in per_model.items() if rows}
    if len(per_model) < 2:
        print(f"  [skip] {attribute}: fewer than 2 models have usable groups")
        return None

    # only groups every model could score, so the ranking is comparable
    common = sorted(set.intersection(*[set(rows) for rows in per_model.values()]))
    if len(common) < MIN_GROUPS_FOR_SIGN:
        print(f"  [skip] {attribute}: only {len(common)} group(s) shared by all models")
        return None

    print(f"  {attribute}: {len(common)} groups, {len(per_model)} models -> {', '.join(common)}")

    summary_rows = []
    for metric, higher_is_better in METRICS.items():
        table = {}
        for model, rows in per_model.items():
            values = {}
            for group in common:
                try:
                    value = float(rows[group][metric])
                except (KeyError, TypeError, ValueError):
                    value = float("nan")
                values[group] = value
            table[model] = values

        # rank 1 = best, orienting on whether high or low is good
        rank_table = {}
        for model, values in table.items():
            ordered = sorted(
                common,
                key=lambda g: values[g] if np.isfinite(values[g]) else float("-inf"),
                reverse=higher_is_better,
            )
            rank_table[model] = {group: position + 1 for position, group in enumerate(ordered)}

        for model_a, model_b in itertools.combinations(sorted(table), 2):
            rank_a = [rank_table[model_a][g] for g in common]
            rank_b = [rank_table[model_b][g] for g in common]
            tau, p_value = (
                kendall_tau(rank_a, rank_b)
                if len(common) >= MIN_GROUPS_FOR_TAU
                else (float("nan"), float("nan"))
            )
            agreement = sign_agreement(
                {model_a: table[model_a], model_b: table[model_b]}, common
            )
            summary_rows.append(
                {
                    "attribute": attribute,
                    "metric": metric,
                    "model_a": model_a,
                    "model_b": model_b,
                    "groups_compared": len(common),
                    "kendall_tau": round(tau, 4) if np.isfinite(tau) else "",
                    "p_value": round(p_value, 4) if np.isfinite(p_value) else "",
                    "sign_agreement": round(agreement, 4) if np.isfinite(agreement) else "",
                }
            )

    # --- rank table for the ranking metric -------------------------------
    rank_rows = []
    for group in common:
        row = {"group": group, "n_participants": per_model[next(iter(per_model))][group].get("n_participants", "")}
        ranks = []
        for model in sorted(per_model):
            try:
                value = float(per_model[model][group][RANK_METRIC])
            except (KeyError, TypeError, ValueError):
                value = float("nan")
            row[f"{model}_{RANK_METRIC}"] = round(value, 4) if np.isfinite(value) else ""
            ordered = sorted(
                common,
                key=lambda g: float(per_model[model][g][RANK_METRIC])
                if per_model[model][g].get(RANK_METRIC) not in ("", None)
                else float("inf"),
                reverse=False,  # lower EER is better
            )
            rank = ordered.index(group) + 1
            row[f"{model}_rank"] = rank
            ranks.append(rank)
        row["rank_spread"] = max(ranks) - min(ranks) if ranks else ""
        rank_rows.append(row)

    write_csv(
        RESULTS_DIR / f"cross_model_{attribute}_ranks.csv",
        ["group", "n_participants"]
        + [f"{model}_{kind}" for model in sorted(per_model)
           for kind in (RANK_METRIC, "rank")]
        + ["rank_spread"],
        sorted(rank_rows, key=lambda r: r.get(f"{sorted(per_model)[0]}_rank", 99)),
    )
    write_csv(
        RESULTS_DIR / f"cross_model_{attribute}_pairs.csv",
        (
            "attribute",
            "metric",
            "model_a",
            "model_b",
            "groups_compared",
            "kendall_tau",
            "p_value",
            "sign_agreement",
        ),
        summary_rows,
    )

    plot_ranks(attribute, rank_rows, sorted(per_model))
    return {"attribute": attribute, "groups": len(common), "models": len(per_model), "rows": summary_rows}


def plot_ranks(attribute: str, rank_rows: list[dict], models: list[str]) -> None:
    """Group x model TAR heatmap - the fastest way to see disagreement."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    groups = [row["group"] for row in rank_rows]
    matrix = np.array(
        [
            [float(row.get(f"{model}_{RANK_METRIC}") or "nan") for model in models]
            for row in rank_rows
        ]
    )
    figure, axis = plt.subplots(figsize=(1.6 + 1.4 * len(models), 0.55 * len(groups) + 1.8))
    image = axis.imshow(matrix, cmap="RdYlGn_r", aspect="auto")
    axis.set_xticks(range(len(models)))
    axis.set_xticklabels([m.capitalize() for m in models])
    axis.set_yticks(range(len(groups)))
    axis.set_yticklabels(groups)
    for row in range(len(groups)):
        for column in range(len(models)):
            value = matrix[row, column]
            if np.isfinite(value):
                axis.text(column, row, f"{value * 100:.1f}%", ha="center", va="center", fontsize=9)
    axis.set_title(f"EER by group - {attribute} (lower is better)")
    figure.colorbar(image, ax=axis, label="EER")
    figure.tight_layout()
    figure.savefig(RESULTS_DIR / f"cross_model_{attribute}.png", dpi=150)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attributes", nargs="+",
                        default=["ethnicity", "gender", "age_category"])
    args = parser.parse_args()

    print("Cross-model agreement (FR19)")
    results = [analyse_attribute(attribute) for attribute in args.attributes]
    results = [result for result in results if result]

    if not results:
        print("\nNo attribute had enough models with usable groups. Run fairness_analysis.py first.")
        return 1

    rows = [row for result in results for row in result["rows"]]
    write_csv(
        RESULTS_DIR / "cross_model_summary.csv",
        (
            "attribute",
            "metric",
            "model_a",
            "model_b",
            "groups_compared",
            "kendall_tau",
            "p_value",
            "sign_agreement",
        ),
        rows,
    )

    print("\nSummary")
    print(f"  {'attribute':<14}{'metric':<20}{'pair':<22}{'tau':>7}{'sign':>7}")
    for row in rows:
        if row["metric"] != RANK_METRIC:
            continue
        pair = f"{row['model_a'][:4]}/{row['model_b'][:4]}"
        print(
            f"  {row['attribute']:<14}{row['metric']:<20}{pair:<22}"
            f"{row['kendall_tau'] if row['kendall_tau'] != '' else 'n/a':>7}"
            f"{row['sign_agreement'] if row['sign_agreement'] != '' else 'n/a':>7}"
        )

    print(f"\nWrote {RESULTS_DIR / 'cross_model_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
