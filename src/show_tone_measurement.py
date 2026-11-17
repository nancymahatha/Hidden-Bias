"""Show exactly what skin_tone_analysis.py measured on specific photos.

Draws the cheek patch rectangles and the skin mask on the aligned crop,
then prints the L*, b*, and ITA values so the user can see the pixels
the number came from.
"""
import csv, math, sys
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CROPS = ROOT / "data" / "processed" / "retinaface_aligned"
OUT = ROOT / "results" / "_skin_tone_measurement_visual.png"

CHEEKS = ((22, 62, 46, 92), (66, 62, 90, 92))
CB_RANGE = (70, 130)
CR_RANGE = (120, 180)

def ita_from_lab(L, b):
    if b == 0:
        return float("nan")
    return math.degrees(math.atan((L - 50.0) / b))

def analyze(path):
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
    used_fallback = False
    if mask.sum() < 40:
        mask = region
        used_fallback = True

    L_chan = lab[:, :, 0][mask].astype(np.float32) * (100.0 / 255.0)
    b_chan = lab[:, :, 2][mask].astype(np.float32) - 128.0
    L_med = float(np.median(L_chan))
    b_med = float(np.median(b_chan))
    ita = ita_from_lab(L_med, b_med)

    # draw
    vis = img.copy()
    # skin mask in green
    overlay = vis.copy()
    overlay[mask] = (0, 255, 0)
    vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)
    # cheek patch rectangles in red
    for x0, y0, x1, y1 in CHEEKS:
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 1)
    return {
        "vis": vis,
        "L": L_med,
        "b": b_med,
        "ita": ita,
        "skin_pixels": int(mask.sum()),
        "fallback": used_fallback,
        "total_cheek_pixels": int(region.sum()),
    }

# pick the photos to show
targets = [
    ("P005_front_014.jpg", "DARKEST measured"),
    ("P013_front_038.jpg", "2nd LIGHTEST (Madheshi)"),
    ("P034_front_098.jpg", "LIGHTEST (Newar)"),
    ("P038_front_110.jpg", "2nd darkest"),
]
# also add a medium one
rows = list(csv.DictReader(open(ROOT / "results" / "skin_tone_per_image.csv")))
valid = [r for r in rows if r["ita"] and r["ita"] != "nan" and not np.isnan(float(r["ita"]))]
valid.sort(key=lambda r: float(r["ita"]))
medium = valid[len(valid)//2]
targets.append((medium["aligned_file"], "MEDIAN ITA"))

S = 112
LABEL_H = 56
tiles = []
for fname, desc in targets:
    p = CROPS / fname
    r = analyze(p)
    if r is None:
        print(f"  ! could not load {fname}")
        continue
    vis = r["vis"]
    # upscale 2x for readability
    vis = cv2.resize(vis, (S*2, S*2), interpolation=cv2.INTER_NEAREST)
    bar = np.full((LABEL_H, S*2, 3), 245, np.uint8)
    cv2.putText(bar, desc, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (40,40,40), 1, cv2.LINE_AA)
    cv2.putText(bar, f"{fname}", (4, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80,80,80), 1, cv2.LINE_AA)
    cv2.putText(bar, f"L*={r['L']:.1f}  b*={r['b']:.1f}  ITA={r['ita']:.1f}", (4, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (20,20,180), 1, cv2.LINE_AA)
    tag = "FALLBACK (raw patch)" if r["fallback"] else f"skin px={r['skin_pixels']}/{r['total_cheek_pixels']}"
    cv2.putText(bar, tag, (140, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,120,0), 1, cv2.LINE_AA)
    tile = np.vstack([vis, bar])
    tiles.append(tile)

while len(tiles) % 3:
    tiles.append(np.full((S*2+LABEL_H, S*2, 3), 245, np.uint8))

grid = np.vstack([np.hstack(tiles[i:i+3]) for i in range(0, len(tiles), 3)])
cv2.imwrite(str(OUT), grid)
print(f"saved {OUT}  shape={grid.shape}")

# also print the numbers
print("\n--- measurement details ---")
for fname, desc in targets:
    p = CROPS / fname
    r = analyze(p)
    if r is None:
        continue
    print(f"{fname:30s}  {desc:25s}  L*={r['L']:6.1f}  b*={r['b']:6.1f}  ITA={r['ita']:7.1f}  skin_px={r['skin_pixels']:4d}/{r['total_cheek_pixels']}  fallback={r['fallback']}")
