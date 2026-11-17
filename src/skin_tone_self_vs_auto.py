"""Compare self-annotated Monk tones against the pixel-measured tones.

Now that the user has self-annotated every participant on the Monk Skin Tone
(MST) scale, we finally have a reference label to test the earlier pixel-matcher
(now removed; its method is documented in the 2026-11-04 work log) against. The
question this answers is simple and important for the fairness claim:

    *How close is an automatic, camera-based skin-tone estimate to what a person
     says about their own skin?*

If the two disagree a lot, the automatic estimate is dominated by camera
white-balance / lighting rather than true skin colour - which is exactly why the
fairness analysis (FR18) uses the self-annotated tones and NOT the measured
ones. This script quantifies that gap.

It also correlates the dermatometric ITA index (from skin_tone_analysis.py) with
the self-annotated MST, as a second, independent check.

Outputs:
    results/skin_tone_self_vs_auto.csv   - per-participant comparison
    results/skin_tone_self_vs_auto.png   - self vs auto scatter
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
METADATA = PROJECT_ROOT / "metadata"


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def to_int(text: str):
    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def main() -> int:
    participants = read_csv(METADATA / "participants.csv")
    auto_rows = read_csv(RESULTS / "skin_tone_auto.csv")

    # self Monk tone from participants.csv
    self_tone = {}
    for row in participants:
        pid = row["participant_id"]
        monk = to_int(row.get("skin_tone_monk"))
        tone_cat = row.get("skin_tone_category", "")
        self_tone[pid] = (monk, tone_cat)

    # ITA per participant (median across that person's crops, if available)
    ita = {}
    per_image = RESULTS / "skin_tone_per_image.csv"
    if per_image.exists():
        for row in read_csv(per_image):
            pid = row["participant_id"]
            try:
                value = float(row["ita"])
            except (TypeError, ValueError):
                continue
            if not np.isnan(value):
                ita.setdefault(pid, []).append(value)
    ita_median = {pid: float(np.median(vals)) for pid, vals in ita.items() if vals}

    # Join self vs auto
    rows_out = []
    self_vals, auto_vals, ita_vals = [], [], []
    for row in auto_rows:
        pid = row["participant_id"]
        auto_mst = to_int(row.get("auto_mst"))
        self_m, self_cat = self_tone.get(pid, (None, ""))
        if self_m is None or auto_mst is None:
            continue
        diff = auto_mst - self_m
        if diff == 0:
            agree = "exact"
        elif abs(diff) <= 1:
            agree = "within_1"
        elif abs(diff) <= 2:
            agree = "within_2"
        else:
            agree = "off_by_3plus"
        rows_out.append(
            {
                "participant_id": pid,
                "self_monk": self_m,
                "auto_mst": auto_mst,
                "difference_auto_minus_self": diff,
                "abs_difference": abs(diff),
                "agreement": agree,
                "self_skin_tone_category": self_cat,
                "auto_mst_label": row.get("mst_label", ""),
                "ita_median": round(ita_median.get(pid, float("nan")), 2)
                if pid in ita_median
                else "",
                "measured_hex": row.get("measured_hex", ""),
            }
        )
        self_vals.append(self_m)
        auto_vals.append(auto_mst)
        if pid in ita_median:
            ita_vals.append(ita_median[pid])

    if not rows_out:
        raise SystemExit("No overlapping participants between self labels and auto measurement.")

    out_csv = RESULTS / "skin_tone_self_vs_auto.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    # Summary statistics
    n = len(rows_out)
    exact = sum(1 for r in rows_out if r["agreement"] == "exact")
    within1 = sum(1 for r in rows_out if r["agreement"] in ("exact", "within_1"))
    within2 = sum(1 for r in rows_out if r["agreement"] in ("exact", "within_1", "within_2"))
    mean_abs = float(np.mean([r["abs_difference"] for r in rows_out]))
    self_arr = np.array(self_vals, dtype=float)
    auto_arr = np.array(auto_vals, dtype=float)

    from scipy.stats import spearmanr

    rho_self_auto, p_self_auto = spearmanr(self_arr, auto_arr)
    rho_ita_self, p_ita_self = (float("nan"), float("nan"))
    if len(ita_vals) >= 5:
        rho_ita_self, p_ita_self = spearmanr(np.array(ita_vals), self_arr[: len(ita_vals)])

    print(f"Compared {n} participants with both self-annotated and auto-measured tones.")
    print(f"  Exact match        : {exact}/{n}  ({100*exact/n:.0f}%)")
    print(f"  Within +/-1 MST     : {within1}/{n}  ({100*within1/n:.0f}%)")
    print(f"  Within +/-2 MST     : {within2}/{n}  ({100*within2/n:.0f}%)")
    print(f"  Mean |auto - self|  : {mean_abs:.2f} MST steps")
    print(f"  Spearman(self, auto): rho={rho_self_auto:+.2f}  p={p_self_auto:.2g}")
    if not np.isnan(rho_ita_self):
        print(
            f"  Spearman(ITA, self) : rho={rho_ita_self:+.2f}  p={p_ita_self:.2g}"
            "  (negative = lighter ITA goes with lower Monk)"
        )

    # Scatter plot: self (x) vs auto (y)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.5, 5.0))
        ax.scatter(self_arr, auto_arr, c="#378ADD", s=28, alpha=0.8, edgecolors="k", linewidths=0.4)
        lims = [1, 10]
        ax.plot(lims, lims, "k--", linewidth=0.8, label="perfect agreement")
        ax.set_xlabel("Self-annotated Monk tone (1=light .. 10=dark)")
        ax.set_ylabel("Auto-measured Monk tone")
        ax.set_title("Self vs camera-measured skin tone")
        ax.set_xticks(range(1, 11))
        ax.set_yticks(range(1, 11))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(RESULTS / "skin_tone_self_vs_auto.png", dpi=200)
        plt.close(fig)
        print(f"  wrote {RESULTS / 'skin_tone_self_vs_auto.png'}")
    except Exception as exc:  # pragma: no cover - plotting is best-effort
        print(f"  (scatter plot skipped: {exc})")

    print(f"\nWrote {out_csv}")
    print("Interpretation: a large auto-vs-self gap means the camera-based estimate")
    print("is unreliable for fairness, so FR18 uses the self-annotated tones.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
