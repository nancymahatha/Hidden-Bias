"""Per-demographic-group verification fairness analysis (FR15-FR18).

Computes FMR, FNMR, TAR, EER and ROC AUC for each value of a demographic
attribute, together with the *disparity* between groups, uncertainty on that
disparity, effect sizes, and a permutation test. Three deliberate choices make
this a defensible audit rather than a table of numbers:

1. **Within-group impostor pairs.** A group's FMR is measured against impostor
   pairs drawn from *inside* that group. Using cross-group pairs instead would
   make every group's FMR depend on which other groups happen to be in the
   sample, which is exactly the confound a fairness audit must avoid. Cross
   group impostor pairs are still reported separately, as their own quantity.

2. **Two threshold policies.** Group differences can be an artefact of applying
   one global threshold to scores with different scales. Both views are
   reported:
     - ``global``     - one threshold for everyone, set at the pooled FMR
                        target. This is the deployment view: it answers "who
                        gets rejected more often in practice?".
     - ``calibrated`` - each group gets its own threshold at the same FMR
                        target. This answers "if we equalised FMR, how much TAR
                        would each group actually get?".
   The gap between these two tells you how much of the disparity is threshold
   placement versus genuine score separation.

3. **Uncertainty on the gap, not just the levels.** The fairness claim is about
   a difference between groups, so the bootstrap resamples participants within
   each group and recomputes the gap each time. A gap whose CI spans zero is
   reported as inconclusive, not as a finding.

Usage
-----
    python src/fairness_analysis.py --model arcface --attribute ethnicity
    python src/fairness_analysis.py --all-models --all-attributes
    python src/fairness_analysis.py --model arcface --attribute ethnicity \
        --score-variant znorm

Outputs (per model x attribute)
-------------------------------
    results/fairness_<model>_<attribute>_groups.csv
    results/fairness_<model>_<attribute>_disparity.csv
    results/fairness_<model>_<attribute>_effects.csv
    results/fairness_<model>_<attribute>_permutation.csv
    results/fairness_<model>_<attribute>_tar.png
    results/fairness_<model>_<attribute>_distributions.png
    results/fairness_<model>_<attribute>_forest.png
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from demographics import (
    ATTRIBUTE_LABELS,
    ATTRIBUTES,
    DemographicsError,
    eligible_groups,
    is_demo,
    load_participants,
    participant_index,
)
from model_zoo import AVAILABLE_MODELS
from verification import clopper_pearson, eer, roc_auc, tar_at_fmr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

TARGET_FMR = 0.01

GROUP_COLUMNS = (
    "model",
    "attribute",
    "score_variant",
    "group",
    "status",
    "n_participants",
    "n_images",
    "n_genuine",
    "n_impostor_within",
    "n_impostor_cross",
    "global_threshold",
    "group_threshold",
    "n_false_matches",
    "fmr_at_global_thr",
    "fmr_ci_low",
    "fmr_ci_high",
    "n_true_accepts",
    "n_false_rejects",
    "fnmr_at_global_thr",
    "tar_at_global_thr",
    "tar_ci_low",
    "tar_ci_high",
    "tar_at_fmr_1pct",
    "eer",
    "eer_threshold",
    "roc_auc",
    "d_prime",
    "genuine_mean",
    "genuine_std",
    "impostor_mean",
    "impostor_std",
)

DISPARITY_COLUMNS = (
    "model",
    "attribute",
    "score_variant",
    "metric",
    "value",
    "ci_low",
    "ci_high",
    "ci_excludes_zero",
    "best_group",
    "worst_group",
    "note",
)

EFFECT_COLUMNS = (
    "model",
    "attribute",
    "score_variant",
    "group_a",
    "group_b",
    "n_genuine_a",
    "n_genuine_b",
    "genuine_mean_a",
    "genuine_mean_b",
    "sd_a",
    "sd_b",
    "variance_ratio",
    "cohens_d",
    "cohens_d_raw",
    "cliffs_delta",
    "cles",
    "mwu_p",
    "mwu_p_holm",
    "magnitude",
    "direction",
    "caution",
)

PALETTE = ("#2F6FB0", "#4E8A3E", "#A3442D", "#7A5AA6", "#B0762A", "#2E7F7A")

NUMERIC_METRICS = (
    "global_threshold",
    "group_threshold",
    "fmr_at_global_thr",
    "fmr_ci_low",
    "fmr_ci_high",
    "fnmr_at_global_thr",
    "tar_at_global_thr",
    "tar_ci_low",
    "tar_ci_high",
    "tar_at_fmr_1pct",
    "eer",
    "eer_threshold",
    "roc_auc",
    "d_prime",
    "genuine_mean",
    "genuine_std",
    "impostor_mean",
    "impostor_std",
)

# Counts behind each rate. A rate without its denominator is not evidence, so
# every proportion reported by this module is written out with the raw numerator
# and denominator beside it, and the exact intervals below are computed from
# these counts rather than from a normal approximation.
COUNT_METRICS = ("n_false_matches", "n_true_accepts", "n_false_rejects")


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_scores(model: str, variant: str):
    suffix = "" if variant == "raw" else "_znorm"
    path = RESULTS_DIR / f"{model}_pair_scores{suffix}.csv"
    if not path.exists():
        hint = (
            f"python src/score_normalization.py --model {model}"
            if variant != "raw"
            else f"python src/score_pairs.py --model {model}"
        )
        raise FileNotFoundError(f"Missing {path}. Run: {hint}")

    rows = []
    images_by_participant = defaultdict(set)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            rows.append(
                {
                    "pair_type": row["pair_type"],
                    "first": row["first_participant_id"],
                    "second": row["second_participant_id"],
                    "score": float(row["cosine_similarity"]),
                }
            )
            if "first_image" in row:
                images_by_participant[row["first_participant_id"]].add(row["first_image"])
                images_by_participant[row["second_participant_id"]].add(row["second_image"])
    return rows, images_by_participant


def index_pairs(rows):
    """Split scores into per-participant genuine clusters and impostor clusters.

    Clustering is essential for the bootstrap: pairs that share a participant are
    not independent, so resampling must happen at participant level.
    """
    genuine_by_participant = defaultdict(list)
    impostor_by_cluster = defaultdict(list)

    for row in rows:
        if row["pair_type"] == "genuine":
            genuine_by_participant[row["first"]].append(row["score"])
        else:
            key = tuple(sorted((row["first"], row["second"])))
            impostor_by_cluster[key].append(row["score"])

    return (
        {key: np.asarray(value, dtype=np.float64) for key, value in genuine_by_participant.items()},
        {key: np.asarray(value, dtype=np.float64) for key, value in impostor_by_cluster.items()},
    )


def collect(scores, keys):
    """Concatenate score arrays for an iterable of cluster keys."""
    arrays = [scores[key] for key in keys if key in scores and len(scores[key])]
    if not arrays:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(arrays)


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def safe_eer(genuine, impostor):
    if len(genuine) < 2 or len(impostor) < 2:
        return float("nan"), float("nan")
    stats = eer(genuine, impostor)
    return stats["fmr"] / 2.0 + stats["fnmr"] / 2.0, stats["threshold"]


def safe_auc(genuine, impostor):
    if len(genuine) < 2 or len(impostor) < 2:
        return float("nan")
    return roc_auc(genuine, impostor)


def d_prime(genuine, impostor):
    """Sensitivity index: separation in pooled standard deviation units."""
    if len(genuine) < 2 or len(impostor) < 2:
        return float("nan")
    variance = 0.5 * (np.var(genuine, ddof=1) + np.var(impostor, ddof=1))
    if variance <= 0:
        return float("nan")
    return float((np.mean(genuine) - np.mean(impostor)) / math.sqrt(variance))


def threshold_at_fmr(impostor, target):
    if len(impostor) < 2:
        return float("nan")
    return float(np.quantile(impostor, 1.0 - target))


def group_metrics(genuine, impostor_within, impostor_cross, global_threshold, target):
    """All per-group numbers, computed once for point estimates and bootstrap."""
    n_genuine, n_impostor = len(genuine), len(impostor_within)
    result = {
        "n_genuine": n_genuine,
        "n_impostor_within": n_impostor,
        "n_impostor_cross": len(impostor_cross),
    }

    if n_genuine == 0 or n_impostor == 0:
        result.update({key: float("nan") for key in NUMERIC_METRICS})
        result.update({key: 0 for key in COUNT_METRICS})
        return result

    group_threshold = threshold_at_fmr(impostor_within, target)

    # Counts first, rates second. Every proportion below is derived from these
    # integers so a reader can recompute it, and so that a zero reads as
    # "0 of 3,618" rather than a bare 0.000 that looks like certainty.
    n_false_matches = int(np.sum(impostor_within >= global_threshold))
    n_true_accepts = int(np.sum(genuine >= global_threshold))
    n_false_rejects = int(n_genuine - n_true_accepts)
    fmr = n_false_matches / n_impostor
    tar = n_true_accepts / n_genuine
    fmr_low, fmr_high = clopper_pearson(n_false_matches, n_impostor)
    tar_low, tar_high = clopper_pearson(n_true_accepts, n_genuine)

    result.update(
        {
            "global_threshold": global_threshold,
            "group_threshold": group_threshold,
            "n_false_matches": n_false_matches,
            "fmr_at_global_thr": fmr,
            "fmr_ci_low": fmr_low,
            "fmr_ci_high": fmr_high,
            "n_true_accepts": n_true_accepts,
            "n_false_rejects": n_false_rejects,
            "fnmr_at_global_thr": float(np.mean(genuine < global_threshold)),
            "tar_at_global_thr": tar,
            "tar_ci_low": tar_low,
            "tar_ci_high": tar_high,
            "tar_at_fmr_1pct": float(np.mean(genuine >= group_threshold)),
            "genuine_mean": float(np.mean(genuine)),
            "genuine_std": float(np.std(genuine, ddof=1)) if n_genuine > 1 else float("nan"),
            "impostor_mean": float(np.mean(impostor_within)),
            "impostor_std": float(np.std(impostor_within, ddof=1))
            if n_impostor > 1
            else float("nan"),
        }
    )

    # No TAR @ FMR=0.1% is reported. Estimating a 0.1% rate needs roughly
    # 10,000 impostor comparisons before even one false match is expected; at
    # this cohort's ~3,500 within-group comparisons the estimate is driven by a
    # handful of pairs and moves by several points under resampling. Reporting
    # it would put a number in the paper that the data cannot support.
    result["eer"], result["eer_threshold"] = safe_eer(genuine, impostor_within)
    result["roc_auc"] = safe_auc(genuine, impostor_within)
    result["d_prime"] = d_prime(genuine, impostor_within)
    return result


# --------------------------------------------------------------------------- #
# bootstrap
# --------------------------------------------------------------------------- #
def bootstrap_gaps(
    genuine_by_participant,
    impostor_by_cluster,
    members,
    global_threshold,
    target,
    n_boot,
    rng,
):
    """Cluster bootstrap over participants, returning per-iteration metrics.

    Each iteration resamples participants with replacement inside every group,
    rebuilds that group's genuine and within-group impostor score sets from the
    resampled participants, and recomputes the metrics. Resampling at
    participant level (not pair level) is what keeps the intervals honest, since
    one participant contributes many correlated pairs.
    """
    samples = defaultdict(list)
    groups = list(members)

    for _ in range(n_boot):
        iteration = {}
        for group in groups:
            people = members[group]
            if not people:
                continue
            chosen = rng.choice(len(people), size=len(people), replace=True)
            resampled = [people[int(index)] for index in chosen]

            genuine = collect(
                genuine_by_participant, [person for person in resampled]
            )
            cluster_keys = [
                tuple(sorted((first, second)))
                for position, first in enumerate(resampled)
                for second in resampled[position + 1:]
                if first != second
            ]
            impostor = collect(impostor_by_cluster, cluster_keys)

            if len(genuine) < 2 or len(impostor) < 2:
                continue
            iteration[group] = {
                "tar_at_global_thr": float(np.mean(genuine >= global_threshold)),
                "fmr_at_global_thr": float(np.mean(impostor >= global_threshold)),
                "eer": safe_eer(genuine, impostor)[0],
                "tar_at_fmr_1pct": float(
                    np.mean(genuine >= threshold_at_fmr(impostor, target))
                ),
            }

        if len(iteration) < 2:
            continue

        for metric in (
            "tar_at_global_thr",
            "fmr_at_global_thr",
            "eer",
            "tar_at_fmr_1pct",
        ):
            values = np.array(
                [iteration[group][metric] for group in iteration], dtype=np.float64
            )
            if np.all(np.isnan(values)):
                continue
            samples[f"gap_{metric}"].append(float(np.nanmax(values) - np.nanmin(values)))
            samples[f"ratio_{metric}"].append(
                float(np.nanmin(values) / np.nanmax(values))
                if np.nanmax(values) > 0
                else float("nan")
            )

    return {key: np.asarray(value) for key, value in samples.items()}


def summarise_gap(values, observed, best, worst, note=""):
    values = values[np.isfinite(values)]
    if len(values) < 10:
        return {
            "value": round(observed, 6),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "ci_excludes_zero": "",
            "best_group": best,
            "worst_group": worst,
            "note": (note + "; too few usable bootstrap replicates").strip("; "),
        }
    low, high = float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))
    # A gap whose interval spans zero is inconclusive, and saying so explicitly
    # stops a reader from treating a wide interval as a finding.
    excludes = "yes" if (low > 0 or high < 0) else "no"
    return {
        "value": round(observed, 6),
        "ci_low": round(low, 6),
        "ci_high": round(high, 6),
        "ci_excludes_zero": excludes,
        "best_group": best,
        "worst_group": worst,
        "note": note,
    }


# --------------------------------------------------------------------------- #
# effect sizes
# --------------------------------------------------------------------------- #
def cohens_d(first, second):
    n_first, n_second = len(first), len(second)
    if n_first < 2 or n_second < 2:
        return float("nan"), float("nan")
    pooled = math.sqrt(
        ((n_first - 1) * np.var(first, ddof=1) + (n_second - 1) * np.var(second, ddof=1))
        / (n_first + n_second - 2)
    )
    if pooled == 0:
        return float("nan"), float("nan")
    raw = float((np.mean(first) - np.mean(second)) / pooled)
    # Hedges' correction for small samples.
    correction = 1.0 - 3.0 / (4.0 * (n_first + n_second) - 9.0)
    return raw * correction, raw


def cliffs_delta(first, second):
    """Non-parametric effect size: P(A>B) - P(A<B). Robust with tiny n."""
    from scipy.stats import mannwhitneyu

    if len(first) < 2 or len(second) < 2:
        return float("nan"), float("nan"), float("nan")
    statistic = mannwhitneyu(first, second, alternative="two-sided")
    u_value = statistic.statistic
    total = len(first) * len(second)
    cles = u_value / total
    return 2.0 * cles - 1.0, cles, float(statistic.pvalue)


def magnitude_label(value):
    """Romano et al. (2006) thresholds for Cliff's delta."""
    magnitude = abs(value)
    if not np.isfinite(magnitude):
        return "n/a"
    if magnitude < 0.147:
        return "negligible"
    if magnitude < 0.33:
        return "small"
    if magnitude < 0.474:
        return "medium"
    return "large"


def cohen_magnitude(value):
    """Conventional Cohen thresholds, used only to compare against Cliff's."""
    magnitude = abs(value)
    if not np.isfinite(magnitude):
        return "n/a"
    if magnitude < 0.2:
        return "negligible"
    if magnitude < 0.5:
        return "small"
    if magnitude < 0.8:
        return "medium"
    return "large"


def effect_caution(d_value, delta_value, variance_ratio):
    """Flag the case where the two effect sizes tell different stories.

    Cohen's d divides the mean difference by a pooled SD, so it is inflated when
    one group is much more variable than the other. Cliff's delta is rank based
    and is unaffected. When they disagree, the rank-based measure is the more
    honest one at small n - and the disagreement itself is informative, because
    it means the groups differ in spread rather than in typical score.
    """
    if not (np.isfinite(d_value) and np.isfinite(delta_value)):
        return ""
    levels = {"negligible": 0, "small": 1, "medium": 2, "large": 3}
    gap = abs(levels[cohen_magnitude(d_value)] - levels[magnitude_label(delta_value)])
    if gap >= 1 and np.isfinite(variance_ratio) and variance_ratio >= 1.5:
        return (
            f"Cohen's d ({cohen_magnitude(d_value)}) and Cliff's delta "
            f"({magnitude_label(delta_value)}) disagree; variance ratio "
            f"{variance_ratio:.1f}x - trust the rank-based delta"
        )
    return ""


def holm_adjust(p_values):
    """Holm-Bonferroni step-down adjustment."""
    count = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.ones(count, dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (count - rank) * p_values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted


# --------------------------------------------------------------------------- #
# permutation test
# --------------------------------------------------------------------------- #
def permutation_test(
    genuine_by_participant,
    impostor_by_cluster,
    participants,
    labels,
    eligible,
    global_threshold,
    observed_gap,
    n_perm,
    rng,
):
    """Permute group labels across participants and recompute the TAR gap.

    Tests the null hypothesis that group membership carries no information about
    verification outcome. Labels are permuted among *participants*, which
    preserves the per-group sample sizes and the within-participant pair
    structure - the only thing destroyed is the link between a person and their
    demographic group.
    """
    if n_perm <= 0 or len(eligible) < 2:
        return float("nan"), 0

    people = [person for person in participants if labels.get(person) in eligible]
    if len(people) < 3:
        return float("nan"), 0

    label_array = np.array([labels[person] for person in people])

    counts = 0
    usable = 0

    for _ in range(n_perm):
        # Shuffling the label vector and then grouping participants by their
        # shuffled label produces a random partition with exactly the observed
        # group sizes. Slicing ``people`` by position instead would hand every
        # permutation the *same* partition, making the test vacuous.
        shuffled = rng.permutation(label_array)
        iteration = []
        for group in eligible:
            members = [
                person
                for person, label in zip(people, shuffled)
                if label == group
            ]
            genuine = collect(genuine_by_participant, members)
            cluster_keys = [
                tuple(sorted((first, second)))
                for position, first in enumerate(members)
                for second in members[position + 1:]
                if first != second
            ]
            impostor = collect(impostor_by_cluster, cluster_keys)
            if len(genuine) == 0 or len(impostor) == 0:
                iteration.append(float("nan"))
                continue
            iteration.append(float(np.mean(genuine >= global_threshold)))

        values = np.array(iteration, dtype=np.float64)
        if np.sum(np.isfinite(values)) < 2:
            continue
        usable += 1
        if (np.nanmax(values) - np.nanmin(values)) >= observed_gap:
            counts += 1

    if usable == 0:
        return float("nan"), 0
    return (1.0 + counts) / (1.0 + usable), usable


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def style_axis(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", alpha=0.25, linewidth=0.7)
    axis.set_axisbelow(True)


def plot_tar(rows, label, path, target):
    groups = [row["group"] for row in rows]
    calibrated = [row["tar_at_fmr_1pct"] for row in rows]
    deployment = [row["tar_at_global_thr"] for row in rows]
    counts = [row["n_participants"] for row in rows]

    positions = np.arange(len(groups))
    width = 0.38

    figure, axis = plt.subplots(figsize=(max(7, 1.6 * len(groups)), 4.4))
    bars_a = axis.bar(
        positions - width / 2,
        calibrated,
        width,
        label=f"group-calibrated @ FMR={target:.0%}",
        color=PALETTE[0],
    )
    bars_b = axis.bar(
        positions + width / 2,
        deployment,
        width,
        label="global threshold",
        color=PALETTE[4],
    )
    for bars in (bars_a, bars_b):
        for bar in bars:
            height = bar.get_height()
            if np.isfinite(height):
                axis.annotate(
                    f"{height:.2f}",
                    (bar.get_x() + bar.get_width() / 2, height),
                    textcoords="offset points",
                    xytext=(0, 3),
                    ha="center",
                    fontsize=8,
                )

    axis.set_xticks(positions)
    axis.set_xticklabels(
        [f"{group}\nn={count}" for group, count in zip(groups, counts)], fontsize=9
    )
    axis.set_ylabel("True Acceptance Rate")
    axis.set_ylim(0, 1.08)
    axis.set_title(f"TAR by {label}")
    axis.legend(fontsize=8, frameon=False, loc="lower right")
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_distributions(rows, genuine_by_group, label, path, global_threshold):
    figure, axis = plt.subplots(figsize=(7.6, 4.4))
    for index, row in enumerate(rows):
        scores = genuine_by_group.get(row["group"], np.empty(0))
        if len(scores) < 3:
            continue
        axis.hist(
            scores,
            bins=min(20, max(6, len(scores) // 2)),
            density=True,
            histtype="step",
            linewidth=1.6,
            color=PALETTE[index % len(PALETTE)],
            label=f"{row['group']} (n={len(scores)})",
        )
    if np.isfinite(global_threshold):
        axis.axvline(
            global_threshold,
            color="#A32D2D",
            linestyle="--",
            linewidth=1.2,
            label="global threshold",
        )
    axis.set_xlabel("genuine similarity")
    axis.set_ylabel("density")
    axis.set_title(f"Genuine score distributions by {label}")
    axis.legend(fontsize=8, frameon=False)
    style_axis(axis)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_forest(rows, label, path, pooled_tar):
    groups = [row["group"] for row in rows]
    values = np.array([row["tar_at_fmr_1pct"] for row in rows], dtype=np.float64)
    differences = values - pooled_tar

    figure, axis = plt.subplots(figsize=(7.0, 0.55 * len(groups) + 1.8))
    axis.axvline(0.0, color="#555555", linewidth=1.0)
    for index, (group, difference) in enumerate(zip(groups, differences)):
        if not np.isfinite(difference):
            continue
        axis.plot([difference], [index], marker="o", color=PALETTE[index % len(PALETTE)])
        axis.annotate(
            f"{difference:+.3f}",
            (difference, index),
            textcoords="offset points",
            xytext=(8, 0),
            va="center",
            fontsize=8,
        )
    axis.set_yticks(range(len(groups)))
    axis.set_yticklabels(groups, fontsize=9)
    axis.set_xlabel(f"TAR difference vs pooled mean (FMR={TARGET_FMR:.0%})")
    axis.set_title(f"Deviation from pooled performance by {label}")
    axis.invert_yaxis()
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="x", alpha=0.25, linewidth=0.7)
    axis.set_axisbelow(True)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


# --------------------------------------------------------------------------- #
# main analysis
# --------------------------------------------------------------------------- #
def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def run_attribute(
    model,
    attribute,
    variant,
    n_boot,
    n_perm,
    seed,
    min_participants,
    min_genuine,
    min_impostor,
    demo_suffix,
    participants,
    issues,
):
    index = participant_index(participants)

    pair_rows, images_by_participant = load_scores(model, variant)
    genuine_by_participant, impostor_by_cluster = index_pairs(pair_rows)

    # Keep only participants that actually have genuine pairs in this run.
    available = sorted(genuine_by_participant)
    known = [person for person in available if person in index]

    labels = {person: (index[person].get(attribute) or "") for person in known}
    labelled = [person for person in known if labels[person]]
    eligible, excluded = eligible_groups(
        [index[person] for person in labelled], attribute, min_participants
    )

    tag = f"{model}_{attribute}"
    suffix = demo_suffix

    if len(eligible) < 2:
        path = RESULTS_DIR / f"fairness_{tag}{suffix}_BLOCKED.csv"
        write_csv(
            path,
            ("model", "attribute", "reason", "groups_found", "groups_eligible"),
            [
                {
                    "model": model,
                    "attribute": attribute,
                    "reason": "fewer than 2 groups meet the minimum participant count",
                    "groups_found": ";".join(sorted(set(labels.values()))),
                    "groups_eligible": ";".join(eligible),
                }
            ],
        )
        print(
            f"  [skip] {tag}: only {len(eligible)} eligible group(s) "
            f"(min {min_participants} participants). See {path.name}"
        )
        return None

    members = {group: [p for p in labelled if labels[p] == group] for group in eligible}

    pooled_impostor = collect(impostor_by_cluster, list(impostor_by_cluster))
    global_threshold = threshold_at_fmr(pooled_impostor, TARGET_FMR)

    rows = []
    genuine_by_group = {}
    for group in eligible:
        people = members[group]
        genuine = collect(genuine_by_participant, people)
        within_keys = [
            tuple(sorted((first, second)))
            for position, first in enumerate(people)
            for second in people[position + 1:]
            if first != second
        ]
        cross_keys = [
            key
            for key in impostor_by_cluster
            if (key[0] in people) != (key[1] in people)
        ]
        impostor_within = collect(impostor_by_cluster, within_keys)
        impostor_cross = collect(impostor_by_cluster, cross_keys)

        genuine_by_group[group] = genuine
        metrics = group_metrics(
            genuine, impostor_within, impostor_cross, global_threshold, TARGET_FMR
        )
        status = "ok"
        if metrics["n_genuine"] < min_genuine:
            status = f"insufficient genuine pairs (<{min_genuine})"
        if metrics["n_impostor_within"] < min_impostor:
            status = f"insufficient within-group impostor pairs (<{min_impostor})"

        metrics.update(
            {
                "model": model,
                "attribute": attribute,
                "score_variant": variant,
                "group": group,
                "status": status,
                "n_participants": len(people),
                "n_images": int(
                    sum(len(images_by_participant.get(person, ())) for person in people)
                ),
            }
        )
        rows.append(metrics)

    usable = [row for row in rows if row["status"] == "ok"]

    rng = np.random.default_rng(seed)
    samples = bootstrap_gaps(
        genuine_by_participant,
        impostor_by_cluster,
        members,
        global_threshold,
        TARGET_FMR,
        n_boot,
        rng,
    )

    disparity_rows = []
    if len(usable) >= 2:
        # ``gap`` is always max - min (a spread). Which end is "best" depends on
        # the metric: high TAR is good, high FMR/EER is bad.
        for metric, higher_is_better in (
            ("tar_at_global_thr", True),
            ("tar_at_fmr_1pct", True),
            ("fmr_at_global_thr", False),
            ("eer", False),
        ):
            values = [(row[metric], row["group"]) for row in usable]
            values = [(value, group) for value, group in values if np.isfinite(value)]
            if len(values) < 2:
                continue
            highest = max(values)
            lowest = min(values)
            observed = float(highest[0] - lowest[0])
            if higher_is_better:
                best_group, worst_group = highest[1], lowest[1]
            else:
                best_group, worst_group = lowest[1], highest[1]
            tie_note = ""
            if observed == 0:
                # With no spread there is no best or worst group; naming one
                # would be an artefact of sort order.
                best_group = worst_group = ""
                tie_note = "no spread: every group scored the same"
            summary = summarise_gap(
                samples.get(f"gap_{metric}", np.array([])),
                observed,
                best_group,
                worst_group,
                note=tie_note,
            )
            disparity_rows.append(
                {
                    "model": model,
                    "attribute": attribute,
                    "score_variant": variant,
                    "metric": f"gap_{metric}",
                    **summary,
                }
            )

            if metric in {"tar_at_global_thr", "fmr_at_global_thr"} and highest[0] > 0:
                ratio = float(lowest[0] / highest[0])
                ratio_summary = summarise_gap(
                    samples.get(f"ratio_{metric}", np.array([])),
                    ratio,
                    best_group,
                    worst_group,
                    note="min/max; 0.80 is the conventional adverse-impact floor",
                )
                disparity_rows.append(
                    {
                        "model": model,
                        "attribute": attribute,
                        "score_variant": variant,
                        "metric": f"ratio_{metric}",
                        **ratio_summary,
                    }
                )

        # Threshold-policy decomposition: how much of the gap survives when
        # every group is allowed its own FMR-calibrated threshold?
        deployment_gap = next(
            (
                row["value"]
                for row in disparity_rows
                if row["metric"] == "gap_tar_at_global_thr"
            ),
            float("nan"),
        )
        calibrated_values = [
            row["tar_at_fmr_1pct"] for row in usable if np.isfinite(row["tar_at_fmr_1pct"])
        ]
        calibrated_gap = (
            float(max(calibrated_values) - min(calibrated_values))
            if len(calibrated_values) >= 2
            else float("nan")
        )
        disparity_rows.append(
            {
                "model": model,
                "attribute": attribute,
                "score_variant": variant,
                "metric": "gap_tar_calibrated",
                "value": calibrated_gap,
                "ci_low": float("nan"),
                "ci_high": float("nan"),
                "ci_excludes_zero": "",
                "best_group": "",
                "worst_group": "",
                "note": "residual gap after per-group threshold calibration",
            }
        )
        if np.isfinite(deployment_gap) and np.isfinite(calibrated_gap) and deployment_gap > 0:
            share = 1.0 - calibrated_gap / deployment_gap
            disparity_rows.append(
                {
                    "model": model,
                    "attribute": attribute,
                    "score_variant": variant,
                    "metric": "share_of_gap_from_threshold",
                    "value": float(share),
                    "ci_low": float("nan"),
                    "ci_high": float("nan"),
                    "ci_excludes_zero": "",
                    "best_group": "",
                    "worst_group": "",
                    "note": "fraction of the deployment TAR gap removed by equalising FMR",
                }
            )

    # Pairwise effect sizes on genuine scores.
    effect_rows = []
    group_names = [row["group"] for row in usable]
    for position, first in enumerate(group_names):
        for second in group_names[position + 1:]:
            scores_a = genuine_by_group[first]
            scores_b = genuine_by_group[second]
            if len(scores_a) < 2 or len(scores_b) < 2:
                continue
            d_value, d_raw = cohens_d(scores_a, scores_b)
            delta, cles, p_value = cliffs_delta(scores_a, scores_b)
            sd_a = float(np.std(scores_a, ddof=1)) if len(scores_a) > 1 else float("nan")
            sd_b = float(np.std(scores_b, ddof=1)) if len(scores_b) > 1 else float("nan")
            smallest_sd = min(sd_a, sd_b)
            variance_ratio = (
                max(sd_a, sd_b) / smallest_sd if smallest_sd > 0 else float("nan")
            )
            effect_rows.append(
                {
                    "model": model,
                    "attribute": attribute,
                    "score_variant": variant,
                    "group_a": first,
                    "group_b": second,
                    "n_genuine_a": len(scores_a),
                    "n_genuine_b": len(scores_b),
                    "genuine_mean_a": round(float(np.mean(scores_a)), 4),
                    "genuine_mean_b": round(float(np.mean(scores_b)), 4),
                    "sd_a": round(sd_a, 4),
                    "sd_b": round(sd_b, 4),
                    "variance_ratio": round(variance_ratio, 3)
                    if np.isfinite(variance_ratio)
                    else "",
                    "cohens_d": round(d_value, 4) if np.isfinite(d_value) else "",
                    "cohens_d_raw": round(d_raw, 4) if np.isfinite(d_raw) else "",
                    "cliffs_delta": round(delta, 4) if np.isfinite(delta) else "",
                    "cles": round(cles, 4) if np.isfinite(cles) else "",
                    "mwu_p": round(p_value, 6) if np.isfinite(p_value) else "",
                    "magnitude": magnitude_label(delta),
                    "direction": f"{first} > {second}"
                    if np.isfinite(delta) and delta > 0
                    else f"{second} > {first}"
                    if np.isfinite(delta)
                    else "",
                    "caution": effect_caution(d_value, delta, variance_ratio),
                }
            )

    if effect_rows:
        p_values = np.array([row["mwu_p"] or 1.0 for row in effect_rows], dtype=np.float64)
        adjusted = holm_adjust(p_values)
        for row, value in zip(effect_rows, adjusted):
            row["mwu_p_holm"] = round(float(value), 6)

    # Permutation test on the deployment TAR gap.
    permutation_rows = []
    deployment_gap = next(
        (row["value"] for row in disparity_rows if row["metric"] == "gap_tar_at_global_thr"),
        float("nan"),
    )
    if np.isfinite(deployment_gap):
        p_value, usable_perms = permutation_test(
            genuine_by_participant,
            impostor_by_cluster,
            labelled,
            labels,
            [row["group"] for row in usable],
            global_threshold,
            deployment_gap,
            n_perm,
            np.random.default_rng(seed + 1),
        )
        permutation_rows.append(
            {
                "model": model,
                "attribute": attribute,
                "score_variant": variant,
                "statistic": "gap_tar_at_global_thr",
                "observed": round(deployment_gap, 6),
                "p_value": round(p_value, 6) if np.isfinite(p_value) else "",
                "n_perm": usable_perms,
            }
        )

    write_csv(RESULTS_DIR / f"fairness_{tag}{suffix}_groups.csv", GROUP_COLUMNS, rows)
    write_csv(
        RESULTS_DIR / f"fairness_{tag}{suffix}_disparity.csv",
        DISPARITY_COLUMNS,
        disparity_rows,
    )
    write_csv(
        RESULTS_DIR / f"fairness_{tag}{suffix}_effects.csv", EFFECT_COLUMNS, effect_rows
    )
    write_csv(
        RESULTS_DIR / f"fairness_{tag}{suffix}_permutation.csv",
        (
            "model",
            "attribute",
            "score_variant",
            "statistic",
            "observed",
            "p_value",
            "n_perm",
        ),
        permutation_rows,
    )

    label = ATTRIBUTE_LABELS.get(attribute, attribute)
    plot_tar(rows, label, RESULTS_DIR / f"fairness_{tag}{suffix}_tar.png", TARGET_FMR)
    plot_distributions(
        rows,
        genuine_by_group,
        label,
        RESULTS_DIR / f"fairness_{tag}{suffix}_distributions.png",
        global_threshold,
    )
    pooled_tar = float(
        np.mean([row["tar_at_fmr_1pct"] for row in usable if np.isfinite(row["tar_at_fmr_1pct"])])
    ) if usable else float("nan")
    plot_forest(
        rows, label, RESULTS_DIR / f"fairness_{tag}{suffix}_forest.png", pooled_tar
    )

    # Console summary.
    print(f"  {tag} ({variant})  groups: {', '.join(eligible)}")
    print(
        f"    {'group':<16}{'n':>4}{'gen':>6}{'imp':>6}"
        f"{'TAR@glob':>10}{'TAR@cal':>9}{'FMR':>8}{'EER':>8}{'AUC':>8}"
    )
    for row in rows:
        print(
            f"    {row['group']:<16}{row['n_participants']:>4}"
            f"{row['n_genuine']:>6}{row['n_impostor_within']:>6}"
            f"{row['tar_at_global_thr']:>10.3f}{row['tar_at_fmr_1pct']:>9.3f}"
            f"{row['fmr_at_global_thr']:>8.3f}{row['eer']:>8.3f}{row['roc_auc']:>8.3f}"
        )
    for row in disparity_rows:
        if row["metric"] in {"gap_tar_at_global_thr", "gap_tar_at_fmr_1pct"}:
            interval = (
                f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
                if np.isfinite(row["ci_low"])
                else "[n/a]"
            )
            groups_note = (
                f" ({row['best_group']} best, {row['worst_group']} worst)"
                if row["best_group"]
                else " (no spread)"
            )
            print(f"    {row['metric']}: {row['value']:+.3f} {interval}{groups_note}")
    if permutation_rows and permutation_rows[0]["p_value"] != "":
        print(
            f"    permutation p = {permutation_rows[0]['p_value']:.3f} "
            f"({permutation_rows[0]['n_perm']} perms)"
        )
    if excluded:
        print("    excluded: " + "; ".join(f"{k} ({v})" for k, v in excluded.items()))

    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=AVAILABLE_MODELS)
    parser.add_argument("--attribute", choices=ATTRIBUTES)
    parser.add_argument("--all-models", action="store_true")
    parser.add_argument("--all-attributes", action="store_true")
    parser.add_argument(
        "--score-variant",
        default="raw",
        choices=("raw", "znorm"),
        help="raw cosine similarity, or cohort-normalised scores",
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-participants-per-group", type=int, default=3)
    parser.add_argument("--min-genuine-pairs", type=int, default=10)
    parser.add_argument("--min-impostor-pairs", type=int, default=50)
    parser.add_argument(
        "--participants",
        type=Path,
        default=None,
        help="alternative demographics file (default: metadata/participants.csv)",
    )
    parser.add_argument(
        "--allow-demo",
        action="store_true",
        help="allow synthetic demo labels (outputs are suffixed _DEMO)",
    )
    args = parser.parse_args()

    if not args.model and not args.all_models:
        parser.error("pass --model or --all-models")
    if not args.attribute and not args.all_attributes:
        parser.error("pass --attribute or --all-attributes")

    models = list(AVAILABLE_MODELS) if args.all_models else [args.model]
    attributes = list(ATTRIBUTES) if args.all_attributes else [args.attribute]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    participants, issues = (
        load_participants(path=args.participants, strict=False)
        if args.participants
        else load_participants(strict=False)
    )
    demo = is_demo(participants)
    if demo and not args.allow_demo:
        raise SystemExit(
            "The demographics file contains synthetic DEMO labels. These must never\n"
            "be reported as findings. Re-run with --allow-demo to smoke-test the\n"
            "code (outputs are suffixed _DEMO), or point --participants at the real\n"
            "form responses produced by src/merge_demographics.py."
        )
    demo_suffix = "_DEMO" if demo else ""

    fatal = [issue for issue in issues if issue["severity"] == "fatal"]
    if fatal:
        print(f"Warning: {len(fatal)} fatal demographic issue(s); affected rows skipped.")
        for issue in fatal[:5]:
            print(f"  {issue['participant_id']}.{issue['field']}: {issue['message']}")

    print(f"Participants with demographics: {len(participants)}")
    if demo_suffix:
        print("*** DEMO LABELS - outputs are for code validation only ***")
    print()

    for model in models:
        for attribute in attributes:
            try:
                run_attribute(
                    model,
                    attribute,
                    args.score_variant,
                    args.n_boot,
                    args.n_perm,
                    args.seed,
                    args.min_participants_per_group,
                    args.min_genuine_pairs,
                    args.min_impostor_pairs,
                    demo_suffix,
                    participants,
                    issues,
                )
            except FileNotFoundError as error:
                print(f"  [skip] {model}/{attribute}: {error}")
            print()


if __name__ == "__main__":
    try:
        main()
    except DemographicsError as error:
        raise SystemExit(f"Demographics error: {error}")
