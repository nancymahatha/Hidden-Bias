#!/usr/bin/env python3
"""Explainability audit: linear probing + same-group impostor scores + disaggregated occlusion.

Outputs:
    results/explain_linear_probing.csv       — ethnicity/gender predictability from embeddings
    results/explain_samegroup_scores.csv     — same-group vs cross-group impostor similarity
    results/explain_occlusion_disaggregated.csv — occlusion delta by pair demographics
"""
from pathlib import Path
import csv
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, GroupKFold, StratifiedKFold
from scipy import stats

RESULTS = Path("results")
METADATA = Path("metadata")

MODELS = ("arcface", "adaface", "edgeface")


def load_participants():
    """participant_id -> demographics dict."""
    mapping = {}
    with (METADATA / "participants.csv").open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            mapping[r["participant_id"]] = {
                "ethnicity": r["ethnicity"],
                "gender": r["gender"],
                "age_category": r["age_category"],
            }
    return mapping


def load_embeddings(model):
    """Return (image_names, embeddings_array)."""
    npz = np.load(RESULTS / f"{model}_embeddings.npz", allow_pickle=True)
    names = npz["image_names"]
    embeddings = npz["embeddings"]
    return names, embeddings


def image_to_participant(name):
    """P001_3_4_left_002.jpg -> P001."""
    stem = str(name).replace("\\", "/").split("/")[-1]
    return stem.split("_")[0]


def participant_from_pair(first, second):
    """Return (p1, p2) from image names."""
    return image_to_participant(first), image_to_participant(second)


# ------------------------------------------------------------------ #
# 1. Linear Probing
# ------------------------------------------------------------------ #
def run_linear_probing():
    """Can ethnicity / gender be read out of the embedding?

    The split must be by **participant**, not by image. Each person contributes
    three crops, so an image-level split leaves the other two crops of the same
    face in the training fold — the classifier then only has to recognise the
    individual and read their label off, which measures identity leakage rather
    than demographic encoding. Grouped cross-validation asks the question we
    actually care about: can a label be predicted for a person the probe has
    never seen?
    """
    participants = load_participants()
    rows = []
    naive_rows = []
    for model in MODELS:
        names, embeddings = load_embeddings(model)
        # build labels
        eth_labels = []
        gen_labels = []
        group_labels = []
        valid = []
        for i, name in enumerate(names):
            pid = image_to_participant(name)
            demo = participants.get(pid)
            if demo and demo["ethnicity"] and demo["gender"]:
                eth_labels.append(demo["ethnicity"])
                gen_labels.append(demo["gender"])
                group_labels.append(pid)
                valid.append(i)
        X = embeddings[valid]
        y_eth = np.array(eth_labels)
        y_gen = np.array(gen_labels)
        groups = np.array(group_labels)

        # honest split: folds never contain the same person twice
        cv = GroupKFold(n_splits=5)
        # leakage-prone split, kept only so the inflation is visible
        cv_naive = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        clf_eth = LogisticRegression(max_iter=1000, multi_class="multinomial")
        clf_gen = LogisticRegression(max_iter=1000)

        acc_eth = cross_val_score(clf_eth, X, y_eth, cv=cv, groups=groups, scoring="accuracy")
        acc_gen = cross_val_score(clf_gen, X, y_gen, cv=cv, groups=groups, scoring="accuracy")

        acc_eth_naive = cross_val_score(clf_eth, X, y_eth, cv=cv_naive, scoring="accuracy")
        acc_gen_naive = cross_val_score(clf_gen, X, y_gen, cv=cv_naive, scoring="accuracy")

        # baseline (random)
        n_classes_eth = len(set(eth_labels))
        baseline_eth = 1.0 / n_classes_eth
        baseline_gen = 0.5

        rows.append({
            "model": model,
            "attribute": "ethnicity",
            "n_samples": len(y_eth),
            "n_classes": n_classes_eth,
            "baseline": round(baseline_eth, 4),
            "accuracy_mean": round(float(acc_eth.mean()), 4),
            "accuracy_std": round(float(acc_eth.std()), 4),
        })
        rows.append({
            "model": model,
            "attribute": "gender",
            "n_samples": len(y_gen),
            "n_classes": 2,
            "baseline": round(baseline_gen, 4),
            "accuracy_mean": round(float(acc_gen.mean()), 4),
            "accuracy_std": round(float(acc_gen.std()), 4),
        })

        naive_rows.append({
            "model": model,
            "attribute": "ethnicity",
            "baseline": round(baseline_eth, 4),
            "accuracy_grouped": round(float(acc_eth.mean()), 4),
            "accuracy_image_split": round(float(acc_eth_naive.mean()), 4),
        })
        naive_rows.append({
            "model": model,
            "attribute": "gender",
            "baseline": round(baseline_gen, 4),
            "accuracy_grouped": round(float(acc_gen.mean()), 4),
            "accuracy_image_split": round(float(acc_gen_naive.mean()), 4),
        })

    out = RESULTS / "explain_linear_probing.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "attribute", "n_samples", "n_classes", "baseline", "accuracy_mean", "accuracy_std"])
        w.writeheader()
        w.writerows(rows)
    print(f"Written: {out}")

    out2 = RESULTS / "explain_linear_probing_split_comparison.csv"
    with out2.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "attribute", "baseline", "accuracy_grouped", "accuracy_image_split"])
        w.writeheader()
        w.writerows(naive_rows)
    print(f"Written: {out2}")


# ------------------------------------------------------------------ #
# 2. Same-Group vs Cross-Group Impostor Scores
# ------------------------------------------------------------------ #
def run_samegroup_scores():
    participants = load_participants()
    rows = []
    for model in MODELS:
        with (RESULTS / f"{model}_pair_scores.csv").open(newline="", encoding="utf-8") as fh:
            pair_rows = list(csv.DictReader(fh))

        for attr in ("ethnicity", "gender"):
            same_group_scores = []
            cross_group_scores = []
            for r in pair_rows:
                if r["pair_type"] != "impostor":  # only impostor
                    continue
                p1, p2 = participant_from_pair(r["first_image"], r["second_image"])
                d1 = participants.get(p1, {})
                d2 = participants.get(p2, {})
                g1, g2 = d1.get(attr), d2.get(attr)
                if not g1 or not g2:
                    continue
                sim = float(r["cosine_similarity"])
                if g1 == g2:
                    same_group_scores.append(sim)
                else:
                    cross_group_scores.append(sim)

            if same_group_scores and cross_group_scores:
                same_mean = float(np.mean(same_group_scores))
                cross_mean = float(np.mean(cross_group_scores))
                cohens_d = (same_mean - cross_mean) / np.sqrt(
                    (np.var(same_group_scores, ddof=1) + np.var(cross_group_scores, ddof=1)) / 2
                )
                t_stat, p_val = stats.ttest_ind(same_group_scores, cross_group_scores)
                rows.append({
                    "model": model,
                    "attribute": attr,
                    "same_group_mean": round(same_mean, 6),
                    "cross_group_mean": round(cross_mean, 6),
                    "difference": round(same_mean - cross_mean, 6),
                    "cohens_d": round(float(cohens_d), 4),
                    "t_statistic": round(float(t_stat), 4),
                    "p_value": round(float(p_val), 6),
                    "n_same": len(same_group_scores),
                    "n_cross": len(cross_group_scores),
                })

    out = RESULTS / "explain_samegroup_scores.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "attribute", "same_group_mean", "cross_group_mean",
                                           "difference", "cohens_d", "t_statistic", "p_value", "n_same", "n_cross"])
        w.writeheader()
        w.writerows(rows)
    print(f"Written: {out}")


# ------------------------------------------------------------------ #
# 3. Disaggregated Occlusion Sensitivity
# ------------------------------------------------------------------ #
def run_occlusion_disaggregated():
    participants = load_participants()
    rows = []
    with (RESULTS / "occlusion_sensitivity.csv").open(newline="", encoding="utf-8") as fh:
        occ_rows = list(csv.DictReader(fh))

    for model in MODELS:
        for attr in ("ethnicity", "gender"):
            # group deltas by the shared attribute value of the pair
            groups = {}
            for r in occ_rows:
                if r["model"] != model:
                    continue
                p1, p2 = participant_from_pair(r["first_image"], r["second_image"])
                d1 = participants.get(p1, {})
                d2 = participants.get(p2, {})
                g1, g2 = d1.get(attr), d2.get(attr)
                if not g1 or not g2:
                    continue
                # For disaggregation we care about: same-group pairs only
                if g1 != g2:
                    continue
                key = g1
                groups.setdefault(key, []).append(float(r["delta"]))

            for region in ("left_eye", "right_eye", "nose", "mouth", "cheeks"):
                region_groups = {}
                for r in occ_rows:
                    if r["model"] != model or r["region"] != region:
                        continue
                    p1, p2 = participant_from_pair(r["first_image"], r["second_image"])
                    d1 = participants.get(p1, {})
                    d2 = participants.get(p2, {})
                    g1, g2 = d1.get(attr), d2.get(attr)
                    if not g1 or not g2 or g1 != g2:
                        continue
                    region_groups.setdefault(g1, []).append(float(r["delta"]))

                for group, deltas in region_groups.items():
                    if len(deltas) < 5:
                        continue
                    rows.append({
                        "model": model,
                        "attribute": attr,
                        "group": group,
                        "region": region,
                        "mean_delta": round(float(np.mean(deltas)), 6),
                        "std_delta": round(float(np.std(deltas, ddof=1)), 6),
                        "n_pairs": len(deltas),
                    })

    out = RESULTS / "explain_occlusion_disaggregated.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "attribute", "group", "region", "mean_delta", "std_delta", "n_pairs"])
        w.writeheader()
        w.writerows(rows)
    print(f"Written: {out}")


if __name__ == "__main__":
    run_linear_probing()
    run_samegroup_scores()
    run_occlusion_disaggregated()
    print("Done.")
