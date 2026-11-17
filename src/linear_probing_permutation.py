"""Is the grouped linear-probe accuracy above chance, or just noise?

The probe is now split by participant, so it measures whether a demographic label
can be recovered for a person the classifier has never seen. With only 50 people
(10 per ethnicity) that number needs a null distribution before it means
anything: a 5-class problem on 150 correlated samples can look better than 20%
by luck.

Null: shuffle ethnicity labels **across participants** (keeping the 10-per-group
structure) and re-run the identical grouped cross-validation. Repeat N times.
The p-value is the share of shuffles that match or beat the real accuracy.

Usage
-----
    python src/linear_probing_permutation.py --n-perm 100
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from explainability_audit import MODELS, image_to_participant, load_embeddings, load_participants  # noqa: E402

RESULTS = PROJECT_ROOT / "results"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-perm", type=int, default=100)
    parser.add_argument("--attribute", default="ethnicity", choices=("ethnicity", "gender"))
    args = parser.parse_args()

    participants = load_participants()
    rows = []

    for model in MODELS:
        names, embeddings = load_embeddings(model)
        labels, groups, valid = [], [], []
        for i, name in enumerate(names):
            pid = image_to_participant(name)
            demo = participants.get(pid)
            if demo and demo.get(args.attribute):
                labels.append(demo[args.attribute])
                groups.append(pid)
                valid.append(i)

        X = embeddings[valid]
        y = np.array(labels)
        g = np.array(groups)
        cv = GroupKFold(n_splits=5)
        clf = LogisticRegression(max_iter=1000, multi_class="multinomial")

        observed = float(cross_val_score(clf, X, y, cv=cv, groups=g, scoring="accuracy").mean())

        # Shuffle labels at the participant level: every crop of a person keeps
        # the same (now randomised) label, which preserves the 3-images-per-person
        # structure that the grouped split relies on.
        unique_people = sorted(set(g))
        person_label = {}
        for pid, label in zip(g, y):
            person_label[pid] = label
        base = np.array([person_label[p] for p in unique_people])

        rng = np.random.default_rng(42)
        null = []
        for _ in range(args.n_perm):
            shuffled = rng.permutation(base)
            mapping = dict(zip(unique_people, shuffled))
            y_perm = np.array([mapping[p] for p in g])
            score = cross_val_score(clf, X, y_perm, cv=cv, groups=g, scoring="accuracy").mean()
            null.append(float(score))

        null = np.array(null)
        p_value = float((np.sum(null >= observed) + 1) / (len(null) + 1))
        n_classes = len(set(labels))

        print(
            f"{model:>9} {args.attribute:>9}  observed={observed:.3f}  "
            f"chance={1 / n_classes:.2f}  null mean={null.mean():.3f} "
            f"null 95th={np.quantile(null, 0.95):.3f}  p={p_value:.3f}"
        )
        rows.append(
            {
                "model": model,
                "attribute": args.attribute,
                "n_permutations": args.n_perm,
                "chance": round(1 / n_classes, 4),
                "observed_accuracy": round(observed, 4),
                "null_mean": round(float(null.mean()), 4),
                "null_p95": round(float(np.quantile(null, 0.95)), 4),
                "p_value": round(p_value, 4),
            }
        )

    out = RESULTS / f"explain_linear_probing_permutation_{args.attribute}.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
