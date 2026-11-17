"""Test whether skin tone, measured from the images, explains the FMR disparity.

Skin tone was never collected as a demographic variable, so the fairness tables
have an empty skin-tone dimension (FR18). That does not stop the question being
asked: tone can be *measured* from the aligned crop without asking anyone to
self-identify, which sidesteps the ethical objection to inferring ethnicity while
still letting us test the mechanism.

Measurement
-----------
Individual Typology Angle (ITA), the standard dermatometric index:

    ITA = arctan((L* - 50) / b*) * 180 / pi

Higher ITA means lighter skin. It is computed from the CIELAB median of skin
pixels inside two cheek patches of the 112x112 ArcFace crop, so hair, eyes and
lips are excluded by both position and a YCbCr skin mask.

What it tests
-------------
1. Does estimated tone differ across ethnic groups at all? (sanity check)
2. Does impostor similarity rise as tone gets darker? (Spearman)
3. Does FMR rise with tone, and by how much?
4. **The important one:** within a single tone band, is Madheshi still worse than
   everyone else? If the ethnicity gap disappears once tone is held constant,
   tone is the mechanism. If it survives, ethnicity carries information beyond
   tone (annotation style, pose habit, image quality, or something not measured).

Usage
-----
    python src/skin_tone_analysis.py
    python src/skin_tone_analysis.py --model arcface
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CROPS = PROJECT_ROOT / "data" / "processed" / "retinaface_aligned"
METADATA = PROJECT_ROOT / "metadata"
RESULTS = PROJECT_ROOT / "results"

# Cheek patches in the 112x112 ArcFace template: below the eyes, above the mouth,
# inside the face outline.
CHEEKS = ((22, 62, 46, 92), (66, 62, 90, 92))

# YCbCr bounds commonly used for skin segmentation. The lower Cr bound is relaxed
# from the usual 133 because darker skin sits below it and would otherwise be
# dropped entirely — the very faces this analysis is about.
CB_RANGE = (70, 130)
CR_RANGE = (120, 180)


def ita_from_lab(lightness: float, yellow: float) -> float:
    """Individual Typology Angle in degrees; higher = lighter."""
    if yellow == 0:
        return float("nan")
    return math.degrees(math.atan((lightness - 50.0) / yellow))


def measure(path: Path):
    image = cv2.imread(str(path))
    if image is None:
        return None
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

    # OpenCV order is Y, Cr, Cb — channel 1 is Cr, channel 2 is Cb.
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin = (cb >= CB_RANGE[0]) & (cb <= CB_RANGE[1]) & (cr >= CR_RANGE[0]) & (cr <= CR_RANGE[1])

    region = np.zeros(image.shape[:2], dtype=bool)
    for x0, y0, x1, y1 in CHEEKS:
        region[y0:y1, x0:x1] = True

    mask = skin & region
    if mask.sum() < 40:
        # Fall back to the raw cheek patches: the median is robust to a little
        # hair or lip at the edge, and losing the image entirely is worse.
        mask = region
    if mask.sum() < 40:
        return None

    # OpenCV stores L in 0-255 and a/b offset by 128.
    lightness = lab[:, :, 0][mask].astype(np.float32) * (100.0 / 255.0)
    yellow = lab[:, :, 2][mask].astype(np.float32) - 128.0

    l_med = float(np.median(lightness))
    b_med = float(np.median(yellow))
    return {
        "ita": ita_from_lab(l_med, b_med),
        "L": l_med,
        "b": b_med,
        "skin_pixels": int(mask.sum()),
    }


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="arcface")
    args = parser.parse_args()

    eligible = read_csv(METADATA / "eligible_aligned_images.csv")
    participants = {r["participant_id"]: r for r in read_csv(METADATA / "participants.csv")}

    per_image = []
    for row in eligible:
        path = CROPS / row["aligned_file"]
        stats = measure(path)
        if stats is None:
            print(f"  ! could not measure skin tone: {row['aligned_file']}")
            continue
        demo = participants.get(row["participant_id"], {})
        per_image.append(
            {
                "participant_id": row["participant_id"],
                "aligned_file": row["aligned_file"],
                "angle": row["angle"],
                "ethnicity": demo.get("ethnicity", "?"),
                "gender": demo.get("gender", "?"),
                **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in stats.items()},
            }
        )

    with (RESULTS / "skin_tone_per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_image[0].keys()))
        writer.writeheader()
        writer.writerows(per_image)

    by_ethnicity = defaultdict(list)
    by_gender = defaultdict(list)
    for row in per_image:
        if not math.isnan(row["ita"]):
            by_ethnicity[row["ethnicity"]].append(row["ita"])
            by_gender[row["gender"]].append(row["ita"])

    print(f"\nMeasured {len(per_image)} images")
    print("\nEstimated ITA by ethnicity (higher = lighter skin)")
    print(f"  {'group':<12}{'n':>4}{'mean':>9}{'median':>9}{'range':>16}")
    for group in sorted(by_ethnicity, key=lambda g: -np.mean(by_ethnicity[g])):
        values = np.array(by_ethnicity[group])
        print(
            f"  {group:<12}{len(values):>4}{values.mean():>9.1f}{np.median(values):>9.1f}"
            f"{f'{values.min():.0f} to {values.max():.0f}':>16}"
        )
    print("\nEstimated ITA by gender")
    for group in sorted(by_gender, key=lambda g: -np.mean(by_gender[g])):
        values = np.array(by_gender[group])
        print(f"  {group:<12}{len(values):>4}{values.mean():>9.1f}{np.median(values):>9.1f}")

    # ---- Pair-level test -------------------------------------------------
    tone = {row["aligned_file"]: row for row in per_image}
    pairs = read_csv(RESULTS / f"{args.model}_pair_scores.csv")
    threshold = float(read_csv(RESULTS / f"fairness_{args.model}_ethnicity_groups.csv")[0]["global_threshold"])

    impostor_rows = []
    for pair in pairs:
        first = tone.get(pair["first_image"])
        second = tone.get(pair["second_image"])
        if first is None or second is None:
            continue
        if math.isnan(first["ita"]) or math.isnan(second["ita"]):
            continue
        pair_tone = (first["ita"] + second["ita"]) / 2.0
        similarity = float(pair["cosine_similarity"])
        same_eth = first["ethnicity"] == second["ethnicity"]
        impostor_rows.append(
            {
                "tone": pair_tone,
                "similarity": similarity,
                "false_match": int(similarity >= threshold),
                "ethnicity": first["ethnicity"] if same_eth else "cross",
                "same_ethnicity": int(same_eth),
                "pair_type": pair["pair_type"],
            }
        )

    imp = [r for r in impostor_rows if r["pair_type"] == "impostor"]
    gen = [r for r in impostor_rows if r["pair_type"] == "genuine"]

    from scipy.stats import spearmanr

    rho, p_value = spearmanr([r["tone"] for r in imp], [r["similarity"] for r in imp])
    print(f"\nImpostor pairs: {len(imp)}")
    print(f"  Spearman(tone, impostor similarity) = {rho:+.3f}   p = {p_value:.3g}")
    print("  (negative rho = darker pairs score higher = more false matches)")

    # FMR by tone quartile
    tones = np.array([r["tone"] for r in imp])
    edges = np.quantile(tones, [0, 0.25, 0.5, 0.75, 1.0])
    print(f"\nFMR by tone quartile (threshold {threshold:.3f})")
    print(f"  {'tone band (ITA)':<20}{'pairs':>8}{'FMR':>9}")
    band_rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        subset = [r for r in imp if low <= r["tone"] <= high]
        if not subset:
            continue
        fmr = sum(r["false_match"] for r in subset) / len(subset)
        label = f"{low:.0f} to {high:.0f}"
        print(f"  {label:<20}{len(subset):>8}{fmr * 100:>8.2f}%")
        band_rows.append({"band": label, "pairs": len(subset), "fmr": round(fmr, 6)})

    # Within-tone-band ethnicity comparison
    print("\nWithin each tone band, is Madheshi still worse?")
    print(f"  {'tone band':<20}{'Madheshi FMR':>14}{'others FMR':>12}{'gap':>9}")
    for low, high in zip(edges[:-1], edges[1:]):
        subset = [r for r in imp if low <= r["tone"] <= high]
        mad = [r for r in subset if r["ethnicity"] == "Madheshi"]
        oth = [r for r in subset if r["ethnicity"] != "Madheshi"]
        if len(mad) < 20 or len(oth) < 20:
            continue
        fmr_mad = sum(r["false_match"] for r in mad) / len(mad)
        fmr_oth = sum(r["false_match"] for r in oth) / len(oth)
        print(
            f"  {f'{low:.0f} to {high:.0f}':<20}{fmr_mad * 100:>13.2f}%"
            f"{fmr_oth * 100:>11.2f}%{(fmr_mad - fmr_oth) * 100:>8.2f}"
        )

    # Genuine pairs: does tone spread within a person hurt similarity?
    if gen:
        spread = []
        for pair in pairs:
            if pair["pair_type"] != "genuine":
                continue
            first = tone.get(pair["first_image"])
            second = tone.get(pair["second_image"])
            if not first or not second:
                continue
            if math.isnan(first["ita"]) or math.isnan(second["ita"]):
                continue
            spread.append((abs(first["ita"] - second["ita"]), float(pair["cosine_similarity"])))
        if spread:
            rho_g, p_g = spearmanr([s[0] for s in spread], [s[1] for s in spread])
            print(f"\nGenuine pairs: Spearman(tone spread within person, similarity) = {rho_g:+.3f} p = {p_g:.3g}")

    with (RESULTS / "skin_tone_fmr.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["band", "pairs", "fmr"])
        writer.writeheader()
        writer.writerows(band_rows)

    print(f"\nWritten: results/skin_tone_per_image.csv, results/skin_tone_fmr.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
