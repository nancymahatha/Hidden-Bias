"""Build the final figure set for the project guide.

1. FMR by ethnicity with Clopper-Pearson CIs (the real forest plot).
2. FMR by gender with CIs.
3. Within- vs cross-ethnicity false-match rate (the mechanism figure).
4. Genuine vs impostor score distributions per model.
"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

MODELS = ["arcface", "adaface", "edgeface"]
LABEL = {"arcface": "ArcFace", "adaface": "AdaFace", "edgeface": "EdgeFace"}
ETH_ORDER = ["Chettri", "Brahmin", "Madheshi", "Newar", "Tamang_Rai"]
COL = {
    "arcface": "#1f77b4", "adaface": "#d62728", "edgeface": "#2ca02c",
    "Chettri": "#ff7f0e", "Brahmin": "#2ca02c", "Madheshi": "#d62728",
    "Newar": "#1f77b4", "Tamang_Rai": "#9467bd",
    "Female": "#d62728", "Male": "#1f77b4",
}


def load_groups(model, attr):
    path = f"results/fairness_{model}_{attr}_groups.csv"
    with open(path) as f:
        return list(csv.DictReader(f))


# ---------- Figure 1: FMR by ethnicity, forest style ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True, dpi=130)
for ax, m in zip(axes, MODELS):
    rows = {r["group"]: r for r in load_groups(m, "ethnicity")}
    ys = list(range(len(ETH_ORDER)))[::-1]
    for y, g in zip(ys, ETH_ORDER):
        r = rows[g]
        fmr = float(r["fmr_at_global_thr"]) * 100
        lo = float(r["fmr_ci_low"]) * 100
        hi = float(r["fmr_ci_high"]) * 100
        n = int(r["n_false_matches"])
        ax.errorbar(fmr, y, xerr=[[fmr - lo], [hi - fmr]], fmt="o",
                    color=COL[g], ecolor=COL[g], elinewidth=2,
                    capsize=4, markersize=9, zorder=3)
        ax.text(hi + 0.9, y, f"{fmr:.2f}%  (n={n})", va="center",
                fontsize=8.5, color="#333")
    ax.set_yticks(ys)
    ax.set_yticklabels(ETH_ORDER, fontsize=10)
    ax.set_xlabel("False-match rate at global threshold (%)", fontsize=9.5)
    ax.set_title(LABEL[m], fontsize=12, weight="bold")
    ax.grid(True, axis="x", alpha=0.2)
    ax.set_xlim(left=-0.6)
fig.suptitle("False-match rate by ethnic group — 95% Clopper-Pearson intervals\n"
             "Madheshi highest in ArcFace (6.67%) and AdaFace (6.42%); Newar highest in EdgeFace (3.95%)",
             fontsize=12.5, weight="bold", y=1.02)
fig.tight_layout()
fig.savefig("results/FIG_fmr_by_ethnicity.png", bbox_inches="tight")
plt.close(fig)
print("saved FIG_fmr_by_ethnicity.png")

# ---------- Figure 2: FMR by gender ----------
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=130)
for ax, m in zip(axes, MODELS):
    rows = {r["group"]: r for r in load_groups(m, "gender")}
    for i, g in enumerate(["Male", "Female"]):
        r = rows[g]
        fmr = float(r["fmr_at_global_thr"]) * 100
        lo = float(r["fmr_ci_low"]) * 100
        hi = float(r["fmr_ci_high"]) * 100
        ax.bar(i, fmr, color=COL[g], width=0.55, zorder=2)
        ax.errorbar(i, fmr, yerr=[[fmr - lo], [hi - fmr]], fmt="none",
                    ecolor="#333", elinewidth=1.6, capsize=5, zorder=3)
        ax.text(i, hi + 0.12, f"{fmr:.2f}%", ha="center", fontsize=10, weight="bold")
        ax.text(i, 0.02, f"n={r['n_false_matches']} false\nmatches", ha="center",
                fontsize=7.5, color="white", weight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Male", "Female"], fontsize=10)
    ax.set_ylabel("False-match rate (%)", fontsize=9.5)
    ax.set_title(LABEL[m], fontsize=12, weight="bold")
    ax.grid(True, axis="y", alpha=0.2); ax.set_ylim(0, 4.6)
fig.suptitle("False-match rate by gender — women get more false matches in all three models",
             fontsize=12.5, weight="bold", y=1.03)
fig.tight_layout()
fig.savefig("results/FIG_fmr_by_gender.png", bbox_inches="tight")
plt.close(fig)
print("saved FIG_fmr_by_gender.png")

# ---------- Figure 3: within vs cross ethnicity FMR ----------
meta = {}
with open("metadata/participants.csv") as f:
    for r in csv.DictReader(f):
        meta[r["participant_id"]] = r["ethnicity"]

fig, ax = plt.subplots(figsize=(10, 5.4), dpi=130)
w = 0.36
for i, m in enumerate(MODELS):
    rows = list(csv.DictReader(open(f"results/{m}_pair_scores.csv")))
    thr = float(load_groups(m, "ethnicity")[0]["global_threshold"])
    same, cross = [], []
    for r in rows:
        if r["pair_type"] != "impostor":
            continue
        a = meta.get(r["first_participant_id"]); b = meta.get(r["second_participant_id"])
        if not a or not b:
            continue
        hit = float(r["cosine_similarity"]) >= thr
        (same if a == b else cross).append(hit)
    sv, cv = 100 * np.mean(same), 100 * np.mean(cross)
    ax.bar(i - w / 2, sv, w, color="#d62728", zorder=2)
    ax.bar(i + w / 2, cv, w, color="#7fb3d5", zorder=2)
    ax.text(i - w / 2, sv + 0.06, f"{sv:.2f}%\nn={len(same)}", ha="center",
            fontsize=9, weight="bold")
    ax.text(i + w / 2, cv + 0.06, f"{cv:.2f}%\nn={len(cross)}", ha="center",
            fontsize=9, weight="bold")
    ax.text(i, max(sv, cv) + 0.52, f"{sv/cv:.1f}x", ha="center",
            fontsize=14, weight="bold", color="#d62728")
ax.set_xticks(range(3)); ax.set_xticklabels([LABEL[m] for m in MODELS], fontsize=11)
ax.set_ylabel("False-match rate (%)", fontsize=10)
ax.set_title("False matches concentrate INSIDE ethnic groups\n"
             "same-ethnicity pairs are mistaken for the same person far more often "
             "than cross-ethnicity pairs", fontsize=12.5, weight="bold")
ax.legend(handles=[Patch(color="#d62728", label="same ethnicity"),
                    Patch(color="#7fb3d5", label="different ethnicity")],
          fontsize=10, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
ax.grid(True, axis="y", alpha=0.2); ax.set_ylim(0, 5.0)
fig.tight_layout()
fig.savefig("results/FIG_within_vs_cross.png", bbox_inches="tight")
plt.close(fig)
print("saved FIG_within_vs_cross.png")

# ---------- Figure 4: genuine vs impostor distributions ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=130)
for ax, m in zip(axes, MODELS):
    rows = list(csv.DictReader(open(f"results/{m}_pair_scores.csv")))
    thr = float(load_groups(m, "ethnicity")[0]["global_threshold"])
    gen = np.array([float(r["cosine_similarity"]) for r in rows if r["pair_type"] == "genuine"])
    imp = np.array([float(r["cosine_similarity"]) for r in rows if r["pair_type"] == "impostor"])
    bins = np.linspace(-0.35, 1.0, 70)
    ax.hist(gen, bins=bins, color="#2ca02c", alpha=0.75, label=f"genuine (n={len(gen)})")
    ax.hist(imp, bins=bins, color="#d62728", alpha=0.65, label=f"impostor (n={len(imp)})")
    ax.axvline(thr, color="#222", lw=2, ls="--")
    ax.text(thr + 0.02, ax.get_ylim()[1] * 0.82,
            f"threshold {thr:.3f}\nimpostor tail = false matches",
            fontsize=8, color="#222")
    ax.set_title(LABEL[m], fontsize=12, weight="bold")
    ax.set_xlabel("cosine similarity", fontsize=9.5)
    ax.legend(fontsize=8.5)
    ax.grid(True, alpha=0.15)
axes[0].set_ylabel("pair count", fontsize=10)
fig.suptitle("Score distributions — the overlap on the right of the dashed line is where false matches come from",
             fontsize=12.5, weight="bold", y=1.04)
fig.tight_layout()
fig.savefig("results/FIG_score_distributions.png", bbox_inches="tight")
plt.close(fig)
print("saved FIG_score_distributions.png")
