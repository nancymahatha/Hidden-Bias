"""Cluster-robust model of the false match rate by demographic group.

Why this exists
---------------
The per-group tables report one FMR per group, and the disparity tables report the
difference between the worst and best group. Neither says whether the *group*
coefficient survives once the dependence between pairs is accounted for, or once
image quality is held constant. This script fits that model.

Why a linear probability model rather than logistic regression
--------------------------------------------------------------
Logistic regression is the obvious choice and it does not work here. Two of the
four ethnic groups record **zero** false matches, and a logistic coefficient for
a zero-event group diverges to minus infinity - the maximum likelihood estimate
does not exist. The usual remedies (drop the group, add a fudge constant, or
collapse groups) all damage exactly the comparison the paper is about.

A linear probability model - ordinary least squares on the 0/1 false-match
outcome - has no such problem, and its coefficients are **risk differences in
percentage points**, which is the quantity the paper actually reports. Its known
weakness (fitted probabilities outside [0, 1]) does not matter here, because no
fitted value is used as a prediction; only the coefficients and their standard
errors are interpreted. This is the standard econometric answer to separation in
a binary outcome and it is stated as such rather than hidden.

Why two-way clustering
----------------------
An impostor pair involves two people. Its outcome is not independent of other
pairs sharing either person, so standard errors must be clustered on both. The
Cameron-Gelbach-Miller combination is used:

    V = V_first + V_second - V_pair

which is conservative in the right direction: it subtracts the overlap that would
otherwise be double-counted. One-way clustering on the first participant alone
would understate the uncertainty, because a look-alike inflates the FMR of both
people involved.

Usage
-----
    python src/cluster_robust.py --models arcface adaface edgeface
    python src/cluster_robust.py --model arcface --attribute ethnicity

Outputs
-------
    results/cluster_robust_<model>_<attribute>.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
METADATA = PROJECT_ROOT / "metadata"

MIN_GROUP = 3  # participants needed for a group to enter the model


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_labels(attribute: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    for row in read(METADATA / "participants.csv"):
        pid = (row.get("participant_id") or "").strip()
        value = (row.get(attribute) or "").strip()
        if pid and value:
            labels[pid] = value
    return labels


def load_quality() -> dict[str, float]:
    """aligned_file -> blur score (higher is sharper)."""
    quality: dict[str, float] = {}
    for row in read(METADATA / "eligible_aligned_images.csv"):
        name = (row.get("aligned_file") or "").strip()
        if not name:
            continue
        try:
            quality[name] = float(row["blur_score"])
        except (KeyError, TypeError, ValueError):
            continue
    return quality


def global_threshold(model: str, attribute: str) -> float:
    for row in read(RESULTS / f"fairness_{model}_{attribute}_groups.csv"):
        try:
            value = float(row["global_threshold"])
        except (KeyError, TypeError, ValueError):
            continue
        if value == value:
            return value
    raise SystemExit(
        f"Missing fairness_{model}_{attribute}_groups.csv - run fairness_analysis.py first."
    )


def build_design(model: str, attribute: str, labels, quality):
    """Impostor pairs inside the analysed groups, with outcome and covariates."""
    threshold = global_threshold(model, attribute)
    rows = []
    for row in read(RESULTS / f"{model}_pair_scores.csv"):
        if row.get("pair_type") != "impostor":
            continue
        first = (row.get("first_participant_id") or "").strip()
        second = (row.get("second_participant_id") or "").strip()
        group = labels.get(first)
        if group is None or labels.get(second) != group:
            continue
        try:
            score = float(row["cosine_similarity"])
        except (KeyError, TypeError, ValueError):
            continue
        first_blur = quality.get((row.get("first_image") or "").strip())
        second_blur = quality.get((row.get("second_image") or "").strip())
        blur = (
            min(first_blur, second_blur)
            if first_blur is not None and second_blur is not None
            else float("nan")
        )
        rows.append(
            {
                "group": group,
                "first": first,
                "second": second,
                "y": 1.0 if score >= threshold else 0.0,
                "blur": blur,
            }
        )
    return rows, threshold


def cluster_meat(design: np.ndarray, residuals: np.ndarray, keys: list[str]) -> np.ndarray:
    """Sum of squared cluster score contributions, one cluster set at a time."""
    buckets: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(design.shape[1]))
    for index, key in enumerate(keys):
        buckets[key] += design[index] * residuals[index]
    meat = np.zeros((design.shape[1], design.shape[1]))
    for contribution in buckets.values():
        meat += np.outer(contribution, contribution)
    return meat


def fit_lpm(design: np.ndarray, outcome: np.ndarray, first, second) -> dict:
    """OLS with two-way cluster-robust covariance (Cameron-Gelbach-Miller)."""
    xtx_inv = np.linalg.pinv(design.T @ design)
    beta = xtx_inv @ (design.T @ outcome)
    residuals = outcome - design @ beta

    pair_keys = [f"{a}|{b}" for a, b in zip(first, second)]
    meat_first = cluster_meat(design, residuals, list(first))
    meat_second = cluster_meat(design, residuals, list(second))
    meat_pair = cluster_meat(design, residuals, pair_keys)

    # Small-sample correction, as in Stata's cluster option: G/(G-1).
    def scale(meat, groups):
        g = len(groups)
        return meat * (g / (g - 1)) if g > 1 else meat

    n = design.shape[0]
    k = design.shape[1]
    dof = (n - 1) / max(n - k, 1)

    covariance = (
        scale(meat_first, set(first))
        + scale(meat_second, set(second))
        - scale(meat_pair, set(pair_keys))
    ) * dof
    covariance = xtx_inv @ covariance @ xtx_inv

    # A negative variance on the diagonal means the subtraction over-corrected at
    # this sample size; clip to the one-way estimate rather than reporting a NaN.
    one_way = xtx_inv @ (scale(meat_first, set(first)) * dof) @ xtx_inv
    for index in range(k):
        if covariance[index, index] <= 0:
            covariance[index, index] = one_way[index, index]

    return {
        "beta": beta,
        "covariance": covariance,
        "n_obs": n,
        "n_clusters_first": len(set(first)),
        "n_clusters_second": len(set(second)),
    }


def wald_joint(beta, covariance, indices) -> tuple[float, float, int]:
    """Joint Wald test that a set of coefficients is jointly zero."""
    sub_beta = beta[indices]
    sub_cov = covariance[np.ix_(indices, indices)]
    try:
        statistic = float(sub_beta.T @ np.linalg.pinv(sub_cov) @ sub_beta)
    except np.linalg.LinAlgError:
        return float("nan"), float("nan"), len(indices)
    df = len(indices)
    return statistic, float(scipy_stats.chi2.sf(statistic, df)), df


def run(model: str, attribute: str) -> list[dict]:
    labels = load_labels(attribute)
    quality = load_quality()
    rows, threshold = build_design(model, attribute, labels, quality)
    if not rows:
        raise SystemExit(f"No impostor pairs for {model} / {attribute}.")

    counts = defaultdict(set)
    for row in rows:
        counts[row["group"]].add(row["first"])
    eligible = sorted(group for group, people in counts.items() if len(people) >= MIN_GROUP)
    if len(eligible) < 2:
        raise SystemExit(f"Fewer than two analysable groups for {model} / {attribute}.")

    rows = [row for row in rows if row["group"] in eligible]
    reference = max(eligible, key=lambda g: len(counts[g]))
    others = [group for group in eligible if group != reference]

    has_blur = all(row["blur"] == row["blur"] for row in rows)
    blur_values = np.array([row["blur"] for row in rows], dtype=float)
    blur_std = (blur_values - blur_values.mean()) / (blur_values.std(ddof=1) or 1.0)

    outcome = np.array([row["y"] for row in rows], dtype=float)
    first = [row["first"] for row in rows]
    second = [row["second"] for row in rows]

    output: list[dict] = []
    variants = [("unadjusted", False)]
    if has_blur:
        variants.append(("quality_adjusted", True))

    for variant, use_blur in variants:
        columns = [np.ones(len(rows))]
        names = ["intercept"]
        for group in others:
            columns.append(np.array([1.0 if row["group"] == group else 0.0 for row in rows]))
            names.append(f"group[{group}] vs {reference}")
        if use_blur:
            columns.append(blur_std)
            names.append("blur_per_sd")
        design = np.column_stack(columns)

        fit = fit_lpm(design, outcome, first, second)
        beta, covariance = fit["beta"], fit["covariance"]
        standard_error = np.sqrt(np.diag(covariance))
        with np.errstate(divide="ignore", invalid="ignore"):
            z = beta / standard_error
        p = 2.0 * scipy_stats.norm.sf(np.abs(z))

        group_indices = [index for index, name in enumerate(names) if name.startswith("group[")]
        statistic, p_joint, df = wald_joint(beta, covariance, group_indices)

        for index, name in enumerate(names):
            output.append(
                {
                    "model": model,
                    "attribute": attribute,
                    "variant": variant,
                    "reference_group": reference,
                    "term": name,
                    "risk_difference": float(beta[index]),
                    "robust_se": float(standard_error[index]),
                    "ci_low": float(beta[index] - 1.96 * standard_error[index]),
                    "ci_high": float(beta[index] + 1.96 * standard_error[index]),
                    "z": float(z[index]),
                    "p_value": float(p[index]),
                    "n_obs": fit["n_obs"],
                    "n_clusters_first": fit["n_clusters_first"],
                    "n_clusters_second": fit["n_clusters_second"],
                    "joint_wald_chi2": statistic if index == 0 else "",
                    "joint_wald_p": p_joint if index == 0 else "",
                    "joint_wald_df": df if index == 0 else "",
                }
            )

    return output


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--models", nargs="+", default=["arcface", "adaface", "edgeface"])
    parser.add_argument("--model")
    parser.add_argument("--attribute", default="ethnicity")
    args = parser.parse_args()

    models = [args.model] if args.model else args.models
    fields = [
        "model", "attribute", "variant", "reference_group", "term",
        "risk_difference", "robust_se", "ci_low", "ci_high", "z", "p_value",
        "n_obs", "n_clusters_first", "n_clusters_second",
        "joint_wald_chi2", "joint_wald_p", "joint_wald_df",
    ]

    for model in models:
        rows = run(model, args.attribute)
        path = RESULTS / f"cluster_robust_{model}_{args.attribute}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        print(f"\n{model} - {args.attribute}, reference = {rows[0]['reference_group']}")
        for row in rows:
            if not row["term"].startswith("group["):
                continue
            print(
                f"  {row['variant']:<17s} {row['term']:<38s} "
                f"RD={row['risk_difference'] * 100:+6.2f} pp  "
                f"[{row['ci_low'] * 100:+.2f}, {row['ci_high'] * 100:+.2f}]  "
                f"p={row['p_value']:.4f}"
            )
        head = rows[0]
        print(
            f"  joint Wald: chi2={float(head['joint_wald_chi2']):.2f} "
            f"df={head['joint_wald_df']} p={float(head['joint_wald_p']):.4f}  "
            f"(clusters: {head['n_clusters_first']} first / {head['n_clusters_second']} second)"
        )

    print("\nSaved: results/cluster_robust_<model>_<attribute>.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
