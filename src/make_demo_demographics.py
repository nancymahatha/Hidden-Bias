"""Generate SYNTHETIC demographic labels so the fairness code can be tested.

This exists for one reason: the fairness analysis needs demographic labels to
execute, and the real labels are still being annotated. Rather than block all
code validation on that, this script fabricates labels for the participants that
already have embeddings.

The labels are meaningless. They must never be reported as findings.

Guard rails
-----------
- Every row is written with ``data_source = DEMO_SYNTHETIC``.
- The output is ``metadata/participants_DEMO.csv`` - never the real
  ``participants.csv``, so it cannot be mistaken for annotated data.
- ``fairness_analysis.py`` refuses to run on it unless ``--allow-demo`` is
  passed, and then suffixes every output with ``_DEMO``.

Usage
-----
    python src/make_demo_demographics.py              # spread over 5 groups
    python src/make_demo_demographics.py --groups 3   # 3 groups -> eligible
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from demographics import (
    ETHNIC_GROUPS,
    FITZPATRICK_SCALE,
    GENDERS,
    METADATA_DIR,
    age_band,
    skin_tone_category,
    write_participants,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
OUTPUT_FILE = METADATA_DIR / "participants_DEMO.csv"


def participants_with_images():
    for model in ("arcface", "adaface", "edgeface"):
        path = RESULTS_DIR / f"{model}_embeddings.npz"
        if path.exists():
            return sorted(set(np.load(path)["participant_ids"].astype(str)))
    raise SystemExit("No embeddings found - run src/extract_embeddings.py first.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--groups", type=int, default=5, help="how many ethnic groups to populate"
    )
    parser.add_argument("--out", type=Path, default=OUTPUT_FILE)
    args = parser.parse_args()

    people = participants_with_images()
    if not people:
        raise SystemExit("No participants found.")

    groups = list(ETHNIC_GROUPS[: max(1, min(args.groups, len(ETHNIC_GROUPS)))])

    rows = []
    for index, participant in enumerate(people):
        age = 22 + 3 * index
        fitzpatrick = FITZPATRICK_SCALE[index % 4]
        rows.append(
            {
                "participant_id": participant,
                "ethnicity": groups[index % len(groups)],
                "gender": GENDERS[index % 2],
                "age": str(age),
                "age_category": age_band(age),
                "skin_tone_fitzpatrick": fitzpatrick,
                "skin_tone_monk": "",
                "skin_tone_category": skin_tone_category(fitzpatrick),
                "consent": "yes",
                "self_reported": "yes",
                "session_date": "",
                "data_source": "DEMO_SYNTHETIC",
                "notes": "synthetic label for code validation only",
            }
        )

    write_participants(rows, args.out)

    print("=" * 66)
    print(" DEMO LABELS - SYNTHETIC, NOT REAL PARTICIPANT DATA")
    print("=" * 66)
    print(f"Wrote {len(rows)} rows -> {args.out}")
    print()
    print("Assignment (meaningless, for code paths only):")
    for row in rows:
        print(
            f"  {row['participant_id']}  {row['ethnicity']:<8} "
            f"{row['gender']:<18} age {row['age']:<3} "
            f"{row['skin_tone_category']}"
        )
    print()
    counts = {}
    for row in rows:
        counts[row["ethnicity"]] = counts.get(row["ethnicity"], 0) + 1
    print("Group sizes: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    print()
    print("Run the fairness layer against these with:")
    print(
        "  python src/fairness_analysis.py --all-models --all-attributes \\\n"
        f"      --participants {args.out} --allow-demo"
    )


if __name__ == "__main__":
    main()
