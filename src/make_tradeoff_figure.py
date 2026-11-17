"""The central fairness trade-off figure.

Row 1: one shared threshold -> false-match rate per group (unfair).
Row 2: each group gets its own threshold holding FMR at 1% -> true-accept rate
        per group (the price of that fairness).
Two independent y-scales, because the two rates live on different scales.
"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ["arcface", "adaface", "edgeface"]
LABEL = {"arcface": "ArcFace", "adaface": "AdaFace", "edgeface": "EdgeFace"}
ETH = ["Chettri", "Brahmin", "Madheshi", "Newar", "Tamang_Rai"]
COL = {"Chettri": "#ff7f0e", "Brahmin": "#2ca02c", "Madheshi": "#d62728",
       "Newar": "#1f77b4", "Tamang_Rai": "#9467bd"}

fig, axes = plt.subplots(2, 3, figsize=(16, 8.4), dpi=130)

for col, m in enumerate(MODELS):
    rows = {r["group"]: r for r in
            csv.DictReader(open(f"results/fairness_{m}_ethnicity_groups.csv"))}
    xs = np.arange(len(ETH))
    colors = [COL[g] for g in ETH]

    # ---- row 1: FMR at the shared threshold ----
    ax = axes[0][col]
    fmr = [100 * float(rows[g]["fmr_at_global_thr"]) for g in ETH]
    lo = [100 * float(rows[g]["fmr_ci_low"]) for g in ETH]
    hi = [100 * float(rows[g]["fmr_ci_high"]) for g in ETH]
    ax.bar(xs, fmr, 0.58, color=colors, zorder=2)
    ax.errorbar(xs, fmr, yerr=[np.array(fmr) - np.array(lo),
                               np.array(hi) - np.array(fmr)],
                fmt="none", ecolor="#222", elinewidth=1.5, capsize=5, zorder=3)
    for x, v, h in zip(xs, fmr, hi):
        ax.text(x, h + 0.14, f"{v:.2f}%", ha="center", fontsize=9.5, weight="bold")
    ax.set_ylim(0, max(hi) * 1.30)
    ax.set_title(LABEL[m], fontsize=13, weight="bold")
    ax.set_ylabel("false-match rate (%)", fontsize=10)
    ax.grid(True, axis="y", alpha=0.2)
    if col == 0:
        ax.text(0.02, 0.94, "ONE SHARED THRESHOLD\n→ false matches spread unevenly",
                transform=ax.transAxes, fontsize=9.5, weight="bold", va="top",
                bbox=dict(boxstyle="round,pad=0.4", fc="#fff3cd", ec="#d39e00"))

    # ---- row 2: TAR at the per-group threshold ----
    ax2 = axes[1][col]
    tar = [100 * float(rows[g]["tar_at_fmr_1pct"]) for g in ETH]
    thr = [float(rows[g]["group_threshold"]) for g in ETH]
    ax2.bar(xs, tar, 0.58, color=colors, alpha=0.75, zorder=2)
    for x, v, t in zip(xs, tar, thr):
        ax2.text(x, v + 2.2, f"{v:.0f}%", ha="center", fontsize=10, weight="bold",
                 color="#b00020" if v < 50 else "#333")
        ax2.text(x, -7.5, f"thr {t:.3f}", ha="center", fontsize=8, color="#666")
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("true-accept rate (%)", fontsize=10)
    ax2.grid(True, axis="y", alpha=0.2)
    ax2.axhline(100, color="#333", ls=":", lw=1.4)
    if col == 0:
        ax2.text(0.02, 0.94, "EACH GROUP'S OWN THRESHOLD (FMR = 1%)\n"
                             "→ Tamang_Rai must use 0.726 and loses 70 points",
                 transform=ax2.transAxes, fontsize=9.5, weight="bold", va="top",
                 bbox=dict(boxstyle="round,pad=0.4", fc="#f8d7da", ec="#b00020"))

for ax in axes[1]:
    ax.set_xticks(range(len(ETH)))
    ax.set_xticklabels(ETH, fontsize=9.5, rotation=18, ha="right")
for ax in axes[0]:
    ax.set_xticks(range(len(ETH)))
    ax.set_xticklabels(ETH, fontsize=9.5, rotation=18, ha="right")

fig.suptitle(
    "The disparity cannot be thresholded away.\n"
    "Top: one shared threshold gives Chettri 0% false matches but Madheshi 6.2%.\n"
    "Bottom: giving each group its own threshold that holds FMR at 1% costs "
    "Tamang_Rai 70 points of true-accept rate.",
    fontsize=12.5, weight="bold", y=1.03)
fig.tight_layout()
fig.savefig("results/FIG_calibration_tradeoff.png", bbox_inches="tight")
plt.close(fig)
print("saved FIG_calibration_tradeoff.png")
