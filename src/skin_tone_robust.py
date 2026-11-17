"""Robust skin-tone analysis: drop the lighting-artefact images, recompute, and
re-test whether tone explains the ethnicity FMR gap.

Why this exists
---------------
The original ITA measurement produced a "darkest photo" that was a Brahmin man
who is plainly not the darkest person in the dataset. The diagnosis (see
src/skin_tone_diagnostic.py):

  * the skin mask covered only 16.6% of the cheek patch, so the median was taken
    over a sliver of pixels rather than the cheek;
  * b* was 1.0, essentially zero yellowness. Since ITA = atan((L*-50)/b*), a
    b* of 1.0 turns ITA into a pure function of how dim the photo is. A single
    unit of L* is worth ~57 degrees of ITA at b*=1 and only ~2.9 degrees at
    b*=19. Bluish dim light also cancels the yellow of real skin.

So those images measure the LIGHTING, not the skin. This script re-runs the
analysis on the images where the measurement is trustworthy, and re-tests the
fairness claim on the corrected tone.

Quality rules applied to keep an image:
  R1  skin mask covers >= 50% of the cheek patch
  R2  b* >= 8            (ITA is not a near-vertical line)
  R3  L* >= 25          (the photo is not almost black)

Writes results/skin_tone_robust.csv and results/skin_tone_robust_fairness.csv
"""
import csv, math
import cv2
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
CROPS = ROOT / "data" / "processed" / "retinaface_aligned"
RESULTS = ROOT / "results"

CHEEKS = ((22, 62, 46, 92), (66, 62, 90, 92))
CB_RANGE = (70, 130)
CR_RANGE = (120, 180)

def ita_from_lab(L, b):
    if abs(b) < 1e-6:
        return float("nan")
    return math.degrees(math.atan((L - 50.0) / b))

def measure(path):
    img = cv2.imread(str(path))
    if img is None:
        return None
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin = (cb >= CB_RANGE[0]) & (cb <= CB_RANGE[1]) & (cr >= CR_RANGE[0]) & (cr <= CR_RANGE[1])
    region = np.zeros(img.shape[:2], dtype=bool)
    for x0, y0, x1, y1 in CHEEKS:
        region[y0:y1, x0:x1] = True
    mask = skin & region
    if mask.sum() < 40:
        mask = region
    if mask.sum() < 40:
        return None
    L = lab[:, :, 0][mask].astype(np.float32) * (100.0 / 255.0)
    b = lab[:, :, 2][mask].astype(np.float32) - 128.0
    L_med = float(np.median(L))
    b_med = float(np.median(b))
    return {"ita": ita_from_lab(L_med, b_med), "L": L_med, "b": b_med,
            "cover": int(mask.sum()) / max(1, int(region.sum()))}

rows = list(csv.DictReader(open(RESULTS / "skin_tone_per_image.csv")))
out = []
for r in rows:
    m = measure(CROPS / r["aligned_file"])
    if m is None:
        continue
    reasons = []
    if m["cover"] < 0.50:
        reasons.append("R1_mask_coverage")
    if m["b"] < 8.0:
        reasons.append("R2_low_bstar")
    if m["L"] < 25.0:
        reasons.append("R3_too_dark_image")
    out.append({
        "participant_id": r["participant_id"],
        "aligned_file": r["aligned_file"],
        "angle": r["angle"],
        "ethnicity": r["ethnicity"],
        "gender": r["gender"],
        "ita": round(m["ita"], 2), "L": round(m["L"], 2), "b": round(m["b"], 2),
        "cover": round(m["cover"], 3),
        "reliable": int(not reasons),
        "flag": ";".join(reasons),
    })

with (RESULTS / "skin_tone_robust.csv").open("w", newline="", encoding="utf-8") as h:
    w = csv.DictWriter(h, fieldnames=list(out[0].keys()))
    w.writeheader(); w.writerows(out)

good = [o for o in out if o["reliable"]]
bad = [o for o in out if not o["reliable"]]
print(f"Total {len(out)} images | reliable {len(good)} | rejected {len(bad)}")
print("\nRejected images (measurement is lighting, not skin):")
for o in bad:
    print(f"  {o['aligned_file']:28s} {o['ethnicity']:<11s} cover={o['cover']:.0%} L*={o['L']:5.1f} b*={o['b']:5.1f}  [{o['flag']}]")

# ---- group means on reliable images only, person-level ----
print("\n=== ITA by ethnicity (reliable images only) ===")
print(f"  {'group':<12}{'n_img':>6}{'mean':>8}{'median':>8}{'n_people':>10}{'person mean SD':>16}")
from collections import defaultdict
for g in sorted({o["ethnicity"] for o in good}, key=lambda g: -np.mean([o["ita"] for o in good if o["ethnicity"] == g])):
    sub = [o for o in good if o["ethnicity"] == g]
    per = defaultdict(list)
    for o in sub: per[o["participant_id"]].append(o["ita"])
    pm = [np.mean(v) for v in per.values()]
    print(f"  {g:<12}{len(sub):6d}{np.mean([o['ita'] for o in sub]):8.1f}{np.median([o['ita'] for o in sub]):8.1f}{len(pm):10d}{np.std(pm, ddof=1):16.1f}")

# ---- darkest 5 on reliable images ----
print("\n=== 'Darkest' 5 among reliable images ===")
for o in sorted(good, key=lambda o: o["ita"])[:5]:
    print(f"  {o['aligned_file']:28s} {o['ethnicity']:<11s} ITA={o['ita']:7.1f}  L*={o['L']:5.1f} b*={o['b']:5.1f} cover={o['cover']:.0%}")

# ---- fairness re-test on corrected tone ----
model = "arcface"
thr_rows = list(csv.DictReader(open(RESULTS / f"fairness_{model}_ethnicity_groups.csv")))
threshold = float(thr_rows[0]["global_threshold"])
tone = {o["aligned_file"]: o for o in out}
pairs = list(csv.DictReader(open(RESULTS / f"{model}_pair_scores.csv")))

imp = []
for p in pairs:
    if p["pair_type"] != "impostor":
        continue
    a, b = tone.get(p["first_image"]), tone.get(p["second_image"])
    if not a or not b or not a["reliable"] or not b["reliable"]:
        continue
    imp.append({
        "tone": (a["ita"] + b["ita"]) / 2.0,
        "sim": float(p["cosine_similarity"]),
        "fm": int(float(p["cosine_similarity"]) >= threshold),
        "eth": a["ethnicity"] if a["ethnicity"] == b["ethnicity"] else "cross",
    })

rho, pv = spearmanr([r["tone"] for r in imp], [r["sim"] for r in imp])
print(f"\n=== Fairness re-test on CORRECTED tone ({model}, {len(imp)} impostor pairs) ===")
print(f"  Spearman(tone, impostor similarity) = {rho:+.3f}   p = {pv:.3g}")
print("  (negative = darker pairs score higher = more false matches)")

tones = np.array([r["tone"] for r in imp])
edges = np.quantile(tones, [0, 0.25, 0.5, 0.75, 1.0])
print("\n  FMR by tone quartile:")
band_rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    sub = [r for r in imp if lo <= r["tone"] <= hi]
    if not sub: continue
    f = sum(r["fm"] for r in sub) / len(sub)
    print(f"    {lo:6.0f} to {hi:6.0f}   n={len(sub):4d}   FMR={f*100:6.2f}%")
    band_rows.append({"band": f"{lo:.0f} to {hi:.0f}", "pairs": len(sub), "fmr": round(f, 6)})

print("\n  Within each tone band, is Madheshi still worse?")
for lo, hi in zip(edges[:-1], edges[1:]):
    sub = [r for r in imp if lo <= r["tone"] <= hi]
    mad = [r for r in sub if r["eth"] == "Madheshi"]
    oth = [r for r in sub if r["eth"] not in ("Madheshi", "cross")]
    if len(mad) < 20 or len(oth) < 20: continue
    fm_m = sum(r["fm"] for r in mad)/len(mad)
    fm_o = sum(r["fm"] for r in oth)/len(oth)
    print(f"    {lo:6.0f} to {hi:6.0f}   Madheshi {fm_m*100:6.2f}%  others {fm_o*100:6.2f}%   gap {(fm_m-fm_o)*100:+6.2f} pp")

with (RESULTS / "skin_tone_robust_fairness.csv").open("w", newline="", encoding="utf-8") as h:
    w = csv.DictWriter(h, fieldnames=["band", "pairs", "fmr"]); w.writeheader(); w.writerows(band_rows)
print("\nWritten: results/skin_tone_robust.csv, results/skin_tone_robust_fairness.csv")
