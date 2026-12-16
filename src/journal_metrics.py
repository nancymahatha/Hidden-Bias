"""Journal-grade fairness, mitigation, and explainability metrics (pure Python).

Computes three publication-ready tables directly from the verified CSVs in
``results/`` and ``metadata/`` without external compiled dependencies:

1. ``results/journal_iso19795_fairness.csv``
   Standardised biometric demographic differential metrics aligned with
   ISO/IEC 19795-10, de Freitas Pereira & Marcel (2022), and Howard et al.
   (2022): Fairness Discrepancy Rate (FDR at alpha=0.5 and alpha=1.0),
   FMR Gini / GARBE-FMR, and Worst-to-Global FMR ratio.

2. ``results/journal_mitigation_snorm.csv``
   Before-vs.-after comparison of raw cosine similarity against cohort score
   normalisation (``results/<model>_pair_scores_znorm.csv``) at the global
   FMR = 1% operating point, for overall performance, ethnicity, and gender.

3. ``results/journal_xai_by_ethnicity.csv``
   Per-ethnicity occlusion sensitivity and Grad-CAM attention, aggregated to
   the participant level (n = 10 independent subjects per ethnic group) with
   Kruskal-Wallis H tests across the five ethnic groups.

Run:
    python src/journal_metrics.py
"""

from __future__ import annotations

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
METADATA = PROJECT_ROOT / "metadata"

MODELS = ("arcface", "adaface", "edgeface")
ATTRIBUTES = ("ethnicity", "gender", "age_category", "skin_tone_category")
ETHNICITIES = ("Chettri", "Brahmin", "Madheshi", "Newar", "Tamang_Rai")
REGIONS = ("left_eye", "right_eye", "nose", "mouth", "cheeks")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def quantile_higher(values: list[float], q: float) -> float:
    """Linear-interpolated percentile matching numpy's default percentile."""
    s = sorted(values)
    n = len(s)
    if n == 0:
        return float("nan")
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def chi2_sf(x: float, df: int) -> float:
    """Upper-tail survival function P(Chi2_df >= x) using exact series for even df."""
    if x <= 0.0:
        return 1.0
    if df == 4:
        # Exact closed form for chi-square with df=4: (1 + x/2) * exp(-x/2)
        half = x / 2.0
        return (1.0 + half) * math.exp(-half)
    if df == 2:
        return math.exp(-x / 2.0)
    # Regularised upper incomplete gamma Q(df/2, x/2) via series / CF not needed
    # here since ethnicity has 5 groups -> df = 4. Fallback for general df:
    k = df / 2.0
    t = x / 2.0
    # Lower incomplete gamma via power series for small t
    term = 1.0 / k
    total = term
    for m in range(1, 200):
        term *= t / (k + m)
        total += term
        if term < 1e-14 * total:
            break
    p_lower = total * math.exp(-t + k * math.log(t) - math.lgamma(k))
    return max(0.0, min(1.0, 1.0 - p_lower))


def kruskal_wallis(groups: list[list[float]]) -> tuple[float, float]:
    """Kruskal-Wallis H statistic (with tie correction) and chi-square p-value."""
    non_empty = [g for g in groups if g]
    k = len(non_empty)
    if k < 2:
        return float("nan"), float("nan")

    tagged = []
    for gi, vals in enumerate(non_empty):
        for v in vals:
            tagged.append((v, gi))
    tagged.sort(key=lambda item: item[0])
    n = len(tagged)

    rank_sums = [0.0] * k
    tie_corr_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and tagged[j + 1][0] == tagged[i][0]:
            j += 1
        avg_rank = (i + j + 2) / 2.0  # 1-based ranks
        count = j - i + 1
        if count > 1:
            tie_corr_sum += count ** 3 - count
        for idx in range(i, j + 1):
            rank_sums[tagged[idx][1]] += avg_rank
        i = j + 1

    h_raw = (12.0 / (n * (n + 1))) * sum(
        (rank_sums[gi] ** 2) / len(non_empty[gi]) for gi in range(k)
    ) - 3.0 * (n + 1)

    denom = 1.0 - tie_corr_sum / (n ** 3 - n) if n > 1 else 1.0
    h = h_raw / denom if denom > 0 else 0.0
    p = chi2_sf(h, k - 1)
    return h, p


# ---------------------------------------------------------------------------
# 1. ISO/IEC 19795-10 & Biometric Fairness Indices
# ---------------------------------------------------------------------------
def compute_iso_fairness() -> list[dict]:
    out = []
    for model in MODELS:
        for attr in ATTRIBUTES:
            path = RESULTS / f"fairness_{model}_{attr}_groups.csv"
            if not path.exists():
                continue
            rows = [r for r in read_csv(path) if r.get("score_variant", "raw") == "raw"]
            if len(rows) < 2:
                continue

            fmrs = [float(r["fmr_at_global_thr"]) for r in rows]
            fnmrs = [float(r["fnmr_at_global_thr"]) for r in rows]
            names = [r["group"] for r in rows]

            fmr_max = max(fmrs)
            fmr_min = min(fmrs)
            fnmr_max = max(fnmrs)
            fnmr_min = min(fnmrs)

            gap_fmr = fmr_max - fmr_min
            gap_fnmr = fnmr_max - fnmr_min

            # Fairness Discrepancy Rate (de Freitas Pereira & Marcel, 2022)
            fdr_05 = 1.0 - (0.5 * gap_fmr + 0.5 * gap_fnmr)
            fdr_10 = 1.0 - gap_fmr

            # Gini & normalised GARBE-FMR (Howard et al., 2022)
            k = len(fmrs)
            total_fmr = sum(fmrs)
            if total_fmr > 0:
                abs_diffs = sum(abs(a - b) for a in fmrs for b in fmrs)
                gini_fmr = abs_diffs / (2.0 * k * total_fmr)
                garbe_fmr = gini_fmr * (k / (k - 1))
            else:
                gini_fmr = 0.0
                garbe_fmr = 0.0

            # Worst-to-global FMR ratio (global FMR target = 0.01)
            worst_to_global = fmr_max / 0.01
            worst_to_best = fmr_max / fmr_min if fmr_min > 0 else float("inf")

            worst_group = names[fmrs.index(fmr_max)]
            best_group = names[fmrs.index(fmr_min)]

            out.append({
                "model": model,
                "attribute": attr,
                "n_groups": k,
                "best_group": best_group,
                "worst_group": worst_group,
                "fmr_min": round(fmr_min, 6),
                "fmr_max": round(fmr_max, 6),
                "fmr_gap": round(gap_fmr, 6),
                "fnmr_gap": round(gap_fnmr, 6),
                "fdr_alpha_0_5": round(fdr_05, 6),
                "fdr_alpha_1_0": round(fdr_10, 6),
                "gini_fmr": round(gini_fmr, 6),
                "garbe_fmr": round(garbe_fmr, 6),
                "worst_to_global_fmr_ratio": round(worst_to_global, 3),
                "worst_to_best_fmr_ratio": (
                    "inf" if math.isinf(worst_to_best) else round(worst_to_best, 3)
                ),
            })

    write_csv(
        RESULTS / "journal_iso19795_fairness.csv",
        list(out[0].keys()),
        out,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Mitigation Before-vs.-After (Raw vs. Cohort S-Norm / Z-Norm)
# ---------------------------------------------------------------------------
def evaluate_score_column(
    pair_rows: list[dict],
    pmeta: dict[str, dict],
    score_col: str,
    attr: str,
) -> dict:
    gen_scores = []
    imp_scores = []
    for r in pair_rows:
        s = float(r[score_col])
        if r["pair_type"] == "genuine":
            gen_scores.append(s)
        else:
            imp_scores.append(s)

    # Global threshold at global FMR = 1% (99th percentile of impostor scores)
    thr = quantile_higher(imp_scores, 0.99)
    overall_tar = sum(1 for s in gen_scores if s >= thr) / len(gen_scores)
    overall_fmr = sum(1 for s in imp_scores if s >= thr) / len(imp_scores)

    # Within-group FMR and TAR at global threshold
    group_imp = defaultdict(list)
    group_gen = defaultdict(list)
    for r in pair_rows:
        p1 = r["first_participant_id"]
        p2 = r["second_participant_id"]
        g1 = pmeta[p1][attr]
        g2 = pmeta[p2][attr]
        s = float(r[score_col])
        if r["pair_type"] == "genuine":
            group_gen[g1].append(s)
        elif g1 == g2:
            group_imp[g1].append(s)

    per_group_fmr = {}
    per_group_tar = {}
    for g in sorted(group_imp.keys()):
        imps = group_imp[g]
        gens = group_gen[g]
        per_group_fmr[g] = sum(1 for s in imps if s >= thr) / len(imps)
        per_group_tar[g] = sum(1 for s in gens if s >= thr) / len(gens)

    fmr_vals = list(per_group_fmr.values())
    fnmr_vals = [1.0 - v for v in per_group_tar.values()]
    fmr_gap = max(fmr_vals) - min(fmr_vals)
    fnmr_gap = max(fnmr_vals) - min(fnmr_vals)
    fdr_05 = 1.0 - (0.5 * fmr_gap + 0.5 * fnmr_gap)
    worst_g = max(per_group_fmr, key=per_group_fmr.get)
    best_g = min(per_group_fmr, key=per_group_fmr.get)

    return {
        "threshold": thr,
        "overall_tar": overall_tar,
        "overall_fmr": overall_fmr,
        "fmr_gap": fmr_gap,
        "fnmr_gap": fnmr_gap,
        "fdr_05": fdr_05,
        "worst_group": worst_g,
        "worst_fmr": per_group_fmr[worst_g],
        "best_group": best_g,
        "best_fmr": per_group_fmr[best_g],
        "per_group_fmr": per_group_fmr,
    }


def compute_mitigation_comparison(pmeta: dict[str, dict]) -> list[dict]:
    out = []
    for model in MODELS:
        path = RESULTS / f"{model}_pair_scores_znorm.csv"
        if not path.exists():
            continue
        pair_rows = read_csv(path)
        for attr in ("ethnicity", "gender"):
            raw = evaluate_score_column(pair_rows, pmeta, "raw_cosine_similarity", attr)
            norm = evaluate_score_column(pair_rows, pmeta, "cosine_similarity", attr)
            gap_change_pp = (norm["fmr_gap"] - raw["fmr_gap"]) * 100.0
            rel_change_pct = (
                ((norm["fmr_gap"] - raw["fmr_gap"]) / raw["fmr_gap"]) * 100.0
                if raw["fmr_gap"] > 0
                else 0.0
            )
            out.append({
                "model": model,
                "attribute": attr,
                "raw_overall_tar": round(raw["overall_tar"], 6),
                "snorm_overall_tar": round(norm["overall_tar"], 6),
                "raw_fmr_gap": round(raw["fmr_gap"], 6),
                "snorm_fmr_gap": round(norm["fmr_gap"], 6),
                "fmr_gap_change_pp": round(gap_change_pp, 3),
                "fmr_gap_rel_change_pct": round(rel_change_pct, 1),
                "raw_fdr_0_5": round(raw["fdr_05"], 6),
                "snorm_fdr_0_5": round(norm["fdr_05"], 6),
                "raw_worst_group": f"{raw['worst_group']} ({raw['worst_fmr']*100:.2f}%)",
                "snorm_worst_group": f"{norm['worst_group']} ({norm['worst_fmr']*100:.2f}%)",
                "raw_best_group": f"{raw['best_group']} ({raw['best_fmr']*100:.2f}%)",
                "snorm_best_group": f"{norm['best_group']} ({norm['best_fmr']*100:.2f}%)",
            })

    write_csv(
        RESULTS / "journal_mitigation_snorm.csv",
        list(out[0].keys()),
        out,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Per-Ethnicity Explainability (Occlusion + Grad-CAM, Subject-Level KW Test)
# ---------------------------------------------------------------------------
def compute_xai_by_ethnicity(pmeta: dict[str, dict]) -> list[dict]:
    out = []

    # 3a. Occlusion sensitivity (participant-level mean delta per region)
    occ_rows = read_csv(RESULTS / "occlusion_sensitivity.csv")
    # (model, region, pid) -> list of deltas across 3 genuine pairs
    occ_subj = defaultdict(list)
    for r in occ_rows:
        pid = r["first_image"].split("_")[0]
        occ_subj[(r["model"], r["region"], pid)].append(float(r["delta"]))

    for model in MODELS:
        for region in REGIONS:
            by_eth = {e: [] for e in ETHNICITIES}
            for pid, meta in pmeta.items():
                vals = occ_subj.get((model, region, pid), [])
                if vals:
                    by_eth[meta["ethnicity"]].append(statistics.mean(vals))
            h, p = kruskal_wallis([by_eth[e] for e in ETHNICITIES])
            row = {
                "method": "occlusion_delta",
                "model": model,
                "metric": region,
            }
            for e in ETHNICITIES:
                vals = by_eth[e]
                row[f"{e}_mean"] = round(statistics.mean(vals), 4)
                row[f"{e}_sd"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
            row["kruskal_H"] = round(h, 3)
            row["kruskal_p"] = round(p, 4)
            row["significant_0_05"] = "yes" if p < 0.05 else "no"
            out.append(row)

    # 3b. Grad-CAM attention (participant-level mean across 3 angles)
    gc_path = RESULTS / "gradcam" / "gradcam_attention_full.csv"
    if gc_path.exists():
        gc_rows = read_csv(gc_path)
        for metric in ("core_mass", "cheek_mass", "rest_mass", "top10_mass"):
            gc_subj = defaultdict(list)
            for r in gc_rows:
                gc_subj[(r["model"], r["participant_id"])].append(float(r[metric]))
            for model in MODELS:
                by_eth = {e: [] for e in ETHNICITIES}
                for pid, meta in pmeta.items():
                    vals = gc_subj.get((model, pid), [])
                    if vals:
                        by_eth[meta["ethnicity"]].append(statistics.mean(vals))
                h, p = kruskal_wallis([by_eth[e] for e in ETHNICITIES])
                row = {
                    "method": "gradcam",
                    "model": model,
                    "metric": metric,
                }
                for e in ETHNICITIES:
                    vals = by_eth[e]
                    row[f"{e}_mean"] = round(statistics.mean(vals), 4)
                    row[f"{e}_sd"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
                row["kruskal_H"] = round(h, 3)
                row["kruskal_p"] = round(p, 4)
                row["significant_0_05"] = "yes" if p < 0.05 else "no"
                out.append(row)

    write_csv(
        RESULTS / "journal_xai_by_ethnicity.csv",
        list(out[0].keys()),
        out,
    )
    return out


def main() -> None:
    parts = read_csv(METADATA / "participants.csv")
    pmeta = {r["participant_id"]: r for r in parts}

    iso = compute_iso_fairness()
    mit = compute_mitigation_comparison(pmeta)
    xai = compute_xai_by_ethnicity(pmeta)

    print(f"Wrote results/journal_iso19795_fairness.csv ({len(iso)} rows)")
    print(f"Wrote results/journal_mitigation_snorm.csv  ({len(mit)} rows)")
    print(f"Wrote results/journal_xai_by_ethnicity.csv  ({len(xai)} rows)")

    print("\n=== 1. ISO/IEC 19795-10 FAIRNESS (Ethnicity & Gender) ===")
    for r in iso:
        if r["attribute"] in ("ethnicity", "gender"):
            print(
                f"{r['model']:8s} | {r['attribute']:9s} | gap={r['fmr_gap']*100:5.2f}% "
                f"| FDR(0.5)={r['fdr_alpha_0_5']:.4f} | GARBE-FMR={r['garbe_fmr']:.3f} "
                f"| worst/global={r['worst_to_global_fmr_ratio']:4.2f}x ({r['worst_group']})"
            )

    print("\n=== 2. MITIGATION BEFORE vs AFTER (Cohort Score Norm) ===")
    for r in mit:
        print(
            f"{r['model']:8s} | {r['attribute']:9s} | TAR: {r['raw_overall_tar']*100:.1f}%->{r['snorm_overall_tar']*100:.1f}% "
            f"| FMR gap: {r['raw_fmr_gap']*100:.2f}%->{r['snorm_fmr_gap']*100:.2f}% "
            f"({r['fmr_gap_change_pp']:+.2f} pp, {r['fmr_gap_rel_change_pct']:+.1f}%) "
            f"| worst: {r['raw_worst_group']} -> {r['snorm_worst_group']}"
        )

    print("\n=== 3. EXPLAINABILITY BY ETHNICITY (Kruskal-Wallis, n=10/group) ===")
    for r in xai:
        if r["significant_0_05"] == "yes" or r["metric"] in ("left_eye", "core_mass"):
            print(
                f"{r['method']:15s} | {r['model']:8s} | {r['metric']:10s} | "
                f"H={r['kruskal_H']:5.2f}, p={r['kruskal_p']:.4f} ({r['significant_0_05']}) | "
                f"Ch={r['Chettri_mean']:.3f} Br={r['Brahmin_mean']:.3f} Ma={r['Madheshi_mean']:.3f} "
                f"Ne={r['Newar_mean']:.3f} TR={r['Tamang_Rai_mean']:.3f}"
            )


if __name__ == "__main__":
    main()
