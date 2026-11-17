"""Diagnostic: is the ITA ranking real skin tone, or a lighting/white-balance artefact?

Three checks:
  1. Sensitivity of ITA to lighting: ITA = atan((L*-50)/b*). When b* is small the
     angle is wildly sensitive to L*. How many images have a tiny b*?
  2. Mask coverage: how many cheek pixels actually passed the skin mask? A median
     over 239 out of 1440 pixels is a median over a sliver, not over the cheek.
  3. Recompute ITA after grey-world white balance (removes the colour cast of the
     light) and after taking the full cheek patch. Does the ranking change?

Writes results/skin_tone_diagnostic.csv
"""
import csv, math
import cv2
import numpy as np
from pathlib import Path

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

def gray_world(img):
    """Divide each channel by its own mean -> removes the colour cast of the light."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    means = np.where(means < 1e-6, 1.0, means)
    out = f / means * 128.0
    return np.clip(out, 0, 255).astype(np.uint8)

def measure(img, use_mask=True, wb=False):
    if wb:
        img = gray_world(img)
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin = (cb >= CB_RANGE[0]) & (cb <= CB_RANGE[1]) & (cr >= CR_RANGE[0]) & (cr <= CR_RANGE[1])

    region = np.zeros(img.shape[:2], dtype=bool)
    for x0, y0, x1, y1 in CHEEKS:
        region[y0:y1, x0:x1] = True

    if use_mask:
        mask = skin & region
        if mask.sum() < 40:
            mask = region
    else:
        mask = region

    L = lab[:, :, 0][mask].astype(np.float32) * (100.0 / 255.0)
    b = lab[:, :, 2][mask].astype(np.float32) - 128.0
    L_med = float(np.median(L))
    b_med = float(np.median(b))
    return {
        "ita": ita_from_lab(L_med, b_med),
        "L": L_med,
        "b": b_med,
        "cover": int(mask.sum()) / max(1, int(region.sum())),
        "n_px": int(mask.sum()),
    }

rows = list(csv.DictReader(open(RESULTS / "skin_tone_per_image.csv")))
out = []
for r in rows:
    p = CROPS / r["aligned_file"]
    img = cv2.imread(str(p))
    if img is None:
        continue
    raw = measure(img, use_mask=True, wb=False)
    wbc = measure(img, use_mask=True, wb=True)
    full = measure(img, use_mask=False, wb=False)
    fullwb = measure(img, use_mask=False, wb=True)
    out.append({
        "participant_id": r["participant_id"],
        "aligned_file": r["aligned_file"],
        "angle": r["angle"],
        "ethnicity": r["ethnicity"],
        "ita_raw": round(raw["ita"], 2),
        "L_raw": round(raw["L"], 2),
        "b_raw": round(raw["b"], 2),
        "cover": round(raw["cover"], 3),
        "ita_wb": round(wbc["ita"], 2),
        "L_wb": round(wbc["L"], 2),
        "b_wb": round(wbc["b"], 2),
        "ita_fullpatch": round(full["ita"], 2),
        "ita_fullpatch_wb": round(fullwb["ita"], 2),
    })

with (RESULTS / "skin_tone_diagnostic.csv").open("w", newline="", encoding="utf-8") as h:
    w = csv.DictWriter(h, fieldnames=list(out[0].keys()))
    w.writeheader()
    w.writerows(out)

print(f"Measured {len(out)} images\n")

# ---- 1. how fragile is ITA when b* is small? ----
bs = np.array([o["b_raw"] for o in out])
print("=== 1. b* distribution (the denominator of ITA) ===")
print(f"  b* <  3 (near-zero -> ITA explodes):  {int((bs < 3).sum()):3d} images")
print(f"  b* <  8 (still fragile):             {int((bs < 8).sum()):3d} images")
print(f"  b* >= 8 (stable):                    {int((bs >= 8).sum()):3d} images")
print(f"  median b* = {np.median(bs):.1f}")

print("\n=== 2. skin-mask coverage of the cheek patch ===")
cov = np.array([o["cover"] for o in out])
for thr in (0.9, 0.5, 0.25):
    print(f"  coverage < {thr:.0%}: {int((cov < thr).sum()):3d} images")
worst = sorted(out, key=lambda o: o["cover"])[:8]
print("  weakest coverage:")
for o in worst:
    print(f"    {o['aligned_file']:28s} {o['ethnicity']:<11s} cover={o['cover']:.2%}  b*={o['b_raw']:6.1f}  ITA={o['ita_raw']:7.1f}")

# ---- 3. does white balance change the ranking? ----
def by_group(rows_, key):
    d = {}
    for e in ["Brahmin", "Chettri", "Madheshi", "Newar", "Tamang_Rai"]:
        v = [o[key] for o in rows_ if o["ethnicity"] == e and not math.isnan(o[key])]
        d[e] = (np.mean(v), np.median(v))
    return d

for key, label in [("ita_raw", "AS MEASURED (no white balance)"),
                   ("ita_wb", "AFTER grey-world white balance"),
                   ("ita_fullpatch", "full cheek patch, no WB"),
                   ("ita_fullpatch_wb", "full patch + white balance")]:
    g = by_group(out, key)
    order = sorted(g, key=lambda e: -g[e][0])
    print(f"\n=== {label} ===")
    print("  group        mean   median")
    for e in order:
        print(f"  {e:<11s} {g[e][0]:6.1f}  {g[e][1]:7.1f}")
    print(f"  order: {' > '.join(order)}")

# ---- 4. rank correlation between the raw ranking and the corrected ones ----
from scipy.stats import spearmanr
raw_rank = np.argsort([o["ita_raw"] for o in out])
for key in ("ita_wb", "ita_fullpatch", "ita_fullpatch_wb"):
    rho, p = spearmanr([o["ita_raw"] for o in out], [o[key] for o in out])
    print(f"\nSpearman(ita_raw, {key}) = {rho:+.3f}  p = {p:.3g}")

# ---- 5. what does the LIGHTEST photo look like vs the DARKEST, under each method ----
print("\n=== 5. the 'darkest 5' under each method ===")
for key, label in [("ita_raw", "as measured"), ("ita_fullpatch_wb", "corrected")]:
    s = sorted(out, key=lambda o: o[key])[:5]
    print(f"  {label}:")
    for o in s:
        print(f"    {o['aligned_file']:28s} {o['ethnicity']:<11s} {key}={o[key]:7.1f}")
