"""Quality-stratified confound check for the ethnicity disparity.

Why this exists
---------------
The first question any reviewer asks about a demographic false-match disparity is
whether it is really an *image quality* disparity wearing a demographic label. If
one group's photographs happen to be softer, darker or more poorly lit, a model
will confuse them more often for reasons that have nothing to do with who the
people are. That objection cannot be answered by pointing at the demographic
tables; it has to be tested.

The test here is deliberately blunt and hard to argue with:

1. Score every impostor pair by the quality of its *worse* image, because a pair
   is limited by its weaker photograph.
2. Cut the impostor pairs into quality tertiles, so each tertile is an
   approximately quality-matched sub-population.
3. Recompute each group's false match rate **inside each tertile**.

If the group ordering survives inside the tertiles, the disparity is not a
quality artefact. If the ordering collapses once quality is held roughly
constant, then quality was the explanation and the demographic claim must be
withdrawn. Either answer is a result; the script does not presume which.

Pair quality uses ``blur_score`` from the aligned quality report (higher is
sharper). Brightness is reported alongside for context but is not used to
stratify, because in this cohort it varies by only a few grey levels across
groups and would produce meaningless strata.

Usage
-----
    python src/quality_stratified.py --models arcface adaface edgeface
    python src/quality_stratified.py --model arcface --attribute ethnicity

Outputs
-------
    results/quality_stratified_<model>.csv          per group x tertile detail
    results/quality_stratified_summary.csv          gap per tertile + verdict
    results/quality_stratified_<model>.png          FMR by group within tertile
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from verification import clopper_pearson

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
METADATA = PROJECT_ROOT / "metadata"

TARGET_FMR = 0.01
N_TERTILES = 3
N_BOOT = 2000
SEED = 42
MIN_GROUP = 3  # a group needs this many participants to enter a comparison

PALETTE = ("#2F6FB0", "#4E8A3E", "#A3442D", "#7A5AA6", "#B0762A", "#2E7F7A")


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_quality() -> dict[str, dict[str, float]]:
    """aligned_file -> {blur, brightness}."""
    quality: dict[str, dict[str, float]] = {}
    for row in read(METADATA / "eligible_aligned_images.csv"):
        name = (row.get("aligned_file") or "").strip()
        if not name:
            continue
        try:
            quality[name] = {
                "blur": float(row["blur_score"]),
                "brightness": float(row["brightness"]),
            }
        except (KeyError, TypeError, ValueError):
            continue
    return quality


def load_labels(attribute: str) -> dict[str, str]:
    """participant_id -> group label, for the attribute under test."""
    labels: dict[str, str] = {}
    for row in read(METADATA / "participants.csv"):
        pid = (row.get("participant_id") or "").strip()
        value = (row.get(attribute) or "").strip()
        if pid and value:
            labels[pid] = value
    return labels


def global_threshold(model: str, attribute: str) -> float:
    """The pooled deployment threshold, read from the fairness table.

    Taken rather than recomputed so that this check conditions on exactly the
    operating point the main analysis reports, not a second one that happens to
    be close.
    """
    for row in read(RESULTS / f"fairness_{model}_{attribute}_groups.csv"):
        try:
            value = float(row["global_threshold"])
        except (KeyError, TypeError, ValueError):
            continue
        if value == value:  # not NaN
            return value
    raise SystemExit(
        f"Missing fairness_{model}_{attribute}_groups.csv - run fairness_analysis.py first."
    )


def load_impostor_pairs(model: str, attribute: str, quality, labels):
    """Impostor pairs inside one ethnic group, each tagged with pair quality.

    A pair is assigned to the group only when both participants share the label,
    matching the within-group definition used by the main fairness analysis.
    """
    by_group: dict[str, list[tuple[str, float, float]]] = defaultdict(list)
    for row in read(RESULTS / f"{model}_pair_scores.csv"):
        if row.get("pair_type") != "impostor":
            continue
        first = (row.get("first_participant_id") or "").strip()
        second = (row.get("second_participant_id") or "").strip()
        group = labels.get(first)
        if group is None or labels.get(second) != group:
            continue
        first_q = quality.get((row.get("first_image") or "").strip())
        second_q = quality.get((row.get("second_image") or "").strip())
        if not first_q or not second_q:
            continue
        try:
            score = float(row["cosine_similarity"])
        except (KeyError, TypeError, ValueError):
            continue
        # The pair is limited by its weaker photograph.
        blur = min(first_q["blur"], second_q["blur"])
        # Cluster on the lexicographically first participant so each pair is
        # counted exactly once when participants are resampled.
        cluster = first if first <= second else second
        by_group[group].append((cluster, blur, score))
    return by_group


def tertile_bounds(all_pairs) -> list[float]:
    blurs = np.array([item[1] for item in all_pairs], dtype=float)
    if len(blurs) < N_TERTILES * 10:
        return []
    cuts = np.quantile(blurs, np.linspace(0.0, 1.0, N_TERTILES + 1))
    return [float(value) for value in cuts]


def assign_tertile(blur: float, cuts: list[float]) -> int:
    for index in range(len(cuts) - 1):
        if blur <= cuts[index + 1]:
            return index
    return len(cuts) - 2


def group_stats(pairs, threshold) -> dict:
    """FMR for one group inside one tertile, with counts and exact interval."""
    if not pairs:
        return {"n": 0, "k": 0, "fmr": float("nan"), "low": float("nan"),
                "high": float("nan"), "top_share": float("nan")}
    scores = np.array([item[2] for item in pairs], dtype=float)
    hits = scores >= threshold
    k = int(np.sum(hits))
    n = int(len(scores))
    low, high = clopper_pearson(k, n)

    # How concentrated are the false matches? If one participant accounts for
    # most of them, the cell is measuring a look-alike pair rather than a
    # group-level property, and the number should not be read as a group rate.
    top_share = float("nan")
    if k:
        per_cluster: dict[str, int] = defaultdict(int)
        for item, hit in zip(pairs, hits):
            if hit:
                per_cluster[item[0]] += 1
        top_share = max(per_cluster.values()) / k

    return {"n": n, "k": k, "fmr": k / n, "low": low, "high": high,
            "top_share": top_share}


def bootstrap_gap(pairs_by_group, threshold, rng, n_boot: int = N_BOOT):
    """Subject-clustered bootstrap of (worst FMR - best FMR) inside a tertile."""
    eligible = [group for group, pairs in pairs_by_group.items() if pairs]
    if len(eligible) < 2:
        return float("nan"), float("nan")

    # Pre-split each group's pairs by cluster so resampling is a concatenation.
    by_cluster: dict[str, dict[str, list[tuple[str, float, float]]]] = {}
    for group in eligible:
        buckets: dict[str, list] = defaultdict(list)
        for item in pairs_by_group[group]:
            buckets[item[0]].append(item)
        by_cluster[group] = dict(buckets)

    draws = []
    for _ in range(n_boot):
        rates = []
        for group in eligible:
            clusters = list(by_cluster[group].keys())
            picked = rng.choice(len(clusters), size=len(clusters), replace=True)
            pooled = []
            for index in picked:
                pooled.extend(by_cluster[group][clusters[index]])
            stats = group_stats(pooled, threshold)
            rates.append(stats["fmr"])
        if all(rate == rate for rate in rates):
            draws.append(max(rates) - min(rates))

    if not draws:
        return float("nan"), float("nan")
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def write_csv(path: Path, fieldnames, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot(model: str, detail: list[dict], attribute: str, path: Path) -> None:
    groups = sorted({row["group"] for row in detail})
    tertiles = sorted({row["tertile"] for row in detail})
    if not groups or not tertiles:
        return

    fig, axes = plt.subplots(
        1, len(tertiles), figsize=(4.2 * len(tertiles), 3.9), sharey=True, squeeze=False
    )
    for column, tertile in enumerate(tertiles):
        axis = axes[0][column]
        rows = {row["group"]: row for row in detail if row["tertile"] == tertile}
        values, lows, highs = [], [], []
        for group in groups:
            row = rows.get(group)
            if not row or row["fmr"] != row["fmr"]:
                values.append(0.0)
                lows.append(0.0)
                highs.append(0.0)
                continue
            values.append(row["fmr"] * 100)
            lows.append(max(0.0, (row["fmr"] - row["fmr_ci_low"]) * 100))
            highs.append(max(0.0, (row["fmr_ci_high"] - row["fmr"]) * 100))
        axis.bar(
            range(len(groups)),
            values,
            yerr=[lows, highs],
            color=PALETTE[: len(groups)],
            edgecolor="#333333",
            linewidth=0.6,
            capsize=3,
            error_kw={"linewidth": 0.9, "ecolor": "#444444"},
        )
        axis.set_xticks(range(len(groups)))
        axis.set_xticklabels(groups, rotation=30, ha="right", fontsize=9)
        axis.set_title(f"quality tertile {tertile + 1}", fontsize=10)
        axis.grid(axis="y", linewidth=0.4, alpha=0.4)
        axis.set_axisbelow(True)
        if column == 0:
            axis.set_ylabel("false match rate (%)")

    fig.suptitle(
        f"{model}: false match rate by {attribute} within image-quality tertiles",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def run(model: str, attribute: str, seed: int) -> list[dict]:
    quality = load_quality()
    labels = load_labels(attribute)
    if not quality or not labels:
        raise SystemExit("Missing quality report or participant labels.")

    threshold = global_threshold(model, attribute)
    by_group = load_impostor_pairs(model, attribute, quality, labels)
    if not by_group:
        raise SystemExit(f"No impostor pairs found for {model} / {attribute}.")

    all_pairs = [item for pairs in by_group.values() for item in pairs]
    cuts = tertile_bounds(all_pairs)
    if not cuts:
        raise SystemExit("Too few impostor pairs to form quality tertiles.")

    rng = np.random.default_rng(seed)
    detail: list[dict] = []
    summary: list[dict] = []

    for tertile in range(N_TERTILES):
        split: dict[str, list] = {}
        for group, pairs in by_group.items():
            split[group] = [item for item in pairs if assign_tertile(item[1], cuts) == tertile]

        for group in sorted(split):
            pairs = split[group]
            stats = group_stats(pairs, threshold)
            participants = len({item[0] for item in pairs})
            detail.append(
                {
                    "model": model,
                    "attribute": attribute,
                    "tertile": tertile + 1,
                    "blur_low": round(cuts[tertile], 1),
                    "blur_high": round(cuts[tertile + 1], 1),
                    "group": group,
                    "n_participants": participants,
                    "n_impostor": stats["n"],
                    "n_false_matches": stats["k"],
                    "fmr": stats["fmr"],
                    "fmr_ci_low": stats["low"],
                    "fmr_ci_high": stats["high"],
                    "top_participant_share": stats["top_share"],
                }
            )

        eligible = {
            group: pairs
            for group, pairs in split.items()
            if len({item[0] for item in pairs}) >= MIN_GROUP
        }
        rates = {group: group_stats(pairs, threshold)["fmr"] for group, pairs in eligible.items()}
        if len(rates) >= 2:
            worst = max(rates, key=rates.get)
            best = min(rates, key=rates.get)
            gap = rates[worst] - rates[best]
            low, high = bootstrap_gap(eligible, threshold, rng)
            worst_share = group_stats(eligible[worst], threshold)["top_share"]
        else:
            worst = best = ""
            gap = low = high = worst_share = float("nan")

        summary.append(
            {
                "model": model,
                "attribute": attribute,
                "tertile": tertile + 1,
                "blur_low": round(cuts[tertile], 1),
                "blur_high": round(cuts[tertile + 1], 1),
                "n_impostor": sum(stats["n"] for stats in
                                  (group_stats(p, threshold) for p in split.values())),
                "groups_compared": len(rates),
                "best_group": best,
                "worst_group": worst,
                "gap": gap,
                "ci_low": low,
                "ci_high": high,
                "ci_excludes_zero": "yes" if (low == low and low > 0) else "no",
                "worst_group_top_share": worst_share,
            }
        )

    detail_fields = [
        "model", "attribute", "tertile", "blur_low", "blur_high", "group",
        "n_participants", "n_impostor", "n_false_matches",
        "fmr", "fmr_ci_low", "fmr_ci_high", "top_participant_share",
    ]
    write_csv(RESULTS / f"quality_stratified_{model}.csv", detail_fields, detail)
    plot(model, detail, attribute, RESULTS / f"quality_stratified_{model}.png")

    survivors = [row for row in summary if row["ci_excludes_zero"] == "yes"]
    worst_groups = {row["worst_group"] for row in summary if row["worst_group"]}
    concentrated = [
        row for row in summary
        if row["worst_group_top_share"] == row["worst_group_top_share"]
        and row["worst_group_top_share"] >= 0.5
    ]
    verdict = "inconclusive"
    if len(survivors) == N_TERTILES and len(worst_groups) == 1:
        verdict = "survives every quality tertile"
    elif survivors:
        verdict = "survives some tertiles, not all"
    elif summary:
        verdict = "does not survive quality stratification"
    if concentrated:
        verdict += "; false matches concentrated in one participant in some strata"
    for row in summary:
        row["verdict"] = verdict

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", default=["arcface", "adaface", "edgeface"])
    parser.add_argument("--model", help="single model (overrides --models)")
    parser.add_argument("--attribute", default="ethnicity")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    models = [args.model] if args.model else args.models
    summary_fields = [
        "model", "attribute", "tertile", "blur_low", "blur_high", "n_impostor",
        "groups_compared", "best_group", "worst_group", "gap", "ci_low", "ci_high",
        "ci_excludes_zero", "worst_group_top_share", "verdict",
    ]

    all_rows: list[dict] = []
    for model in models:
        rows = run(model, args.attribute, args.seed)
        all_rows.extend(rows)
        print(f"\n{model} - {args.attribute} by quality tertile")
        for row in rows:
            gap = row["gap"]
            interval = (
                f"[{row['ci_low'] * 100:.1f}, {row['ci_high'] * 100:.1f}] pp"
                if row["ci_low"] == row["ci_low"]
                else "-"
            )
            print(
                f"  tertile {row['tertile']}  blur {row['blur_low']:>6.1f}-{row['blur_high']:<6.1f} "
                f"worst={str(row['worst_group']):<10s} gap={gap * 100:5.1f} pp {interval}"
            )
        if rows:
            print(f"  verdict: {rows[0]['verdict']}")

    write_csv(RESULTS / "quality_stratified_summary.csv", summary_fields, all_rows)
    print(f"\nSaved: quality_stratified_summary.csv and quality_stratified_<model>.csv/.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
