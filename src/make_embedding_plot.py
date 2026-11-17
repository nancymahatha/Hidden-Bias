"""Project the 150 face embeddings into 2D and colour by ethnicity + gender.
This is the visual proof of the same-ethnicity clustering finding.
"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

npz = np.load("results/arcface_embeddings.npz", allow_pickle=True)
emb = npz["embeddings"].astype(np.float64)
pids = npz["participant_ids"]
imgs = npz["image_names"]

meta = {}
with open("metadata/participants.csv") as f:
    for r in csv.DictReader(f):
        meta[r["participant_id"]] = r

eth = [meta[p]["ethnicity"] for p in pids]
gen = [meta[p]["gender"] for p in pids]

ETH_ORDER = ["Newar", "Madheshi", "Brahmin", "Chettri", "Tamang_Rai"]
COLORS = {
    "Newar": "#1f77b4",
    "Madheshi": "#d62728",
    "Brahmin": "#2ca02c",
    "Chettri": "#ff7f0e",
    "Tamang_Rai": "#9467bd",
}
MARK = {"Female": "o", "Male": "s"}

# PCA
pca = PCA(n_components=2, random_state=0).fit_transform(emb)
# t-SNE
ts = TSNE(n_components=2, random_state=0, init="pca", learning_rate="auto").fit_transform(emb)


def plot(xy, title, fname):
    fig, ax = plt.subplots(figsize=(9, 7), dpi=130)
    for e in ETH_ORDER:
        for g in ["Female", "Male"]:
            m = [(i) for i in range(len(eth)) if eth[i] == e and gen[i] == g]
            if not m:
                continue
            ax.scatter(
                xy[m, 0], xy[m, 1],
                s=70, c=COLORS[e], marker=MARK[g],
                edgecolors="white", linewidths=0.7,
                label=f"{e} · {g}" if g == "Female" else None,
                alpha=0.9,
            )
    ax.set_title(title, fontsize=13, weight="bold")
    ax.set_xlabel("component 1"); ax.set_ylabel("component 2")
    ax.tick_params(labelsize=8)
    # legend: one entry per ethnicity (colour), gender shown by marker note
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS[e],
                          markersize=10, label=e) for e in ETH_ORDER]
    leg1 = ax.legend(handles=handles, loc="upper right", fontsize=9, title="ethnicity", framealpha=0.9)
    ax.add_artist(leg1)
    ax.text(0.01, 0.01, "● = female   ■ = male", transform=ax.transAxes, fontsize=8, color="#444")
    ax.grid(True, alpha=0.15)
    fig.tight_layout()
    fig.savefig(fname, bbox_inches="tight")
    plt.close(fig)
    print("saved", fname)


plot(pca, "ArcFace embeddings (PCA, 2D) — coloured by ethnicity", "results/embedding_pca_arcface.png")
plot(ts, "ArcFace embeddings (t-SNE, 2D) — coloured by ethnicity", "results/embedding_tsne_arcface.png")

# Centroid separation: mean embedding per ethnicity, then mean pairwise cosine
from numpy.linalg import norm
norm_emb = emb / norm(emb, axis=1, keepdims=True)
cent = {}
for e in ETH_ORDER:
    idx = [i for i in range(len(eth)) if eth[i] == e]
    cent[e] = norm_emb[idx].mean(axis=0)
print("\nMean pairwise cosine between ethnic centroids:")
for i, a in enumerate(ETH_ORDER):
    for b in ETH_ORDER[i + 1:]:
        c = float(cent[a] @ cent[b])
        print(f"  {a:11s} vs {b:11s}  {c:+.3f}")
