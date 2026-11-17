"""Visual proof that the 'darkest' Brahmin photo is a lighting artefact.

Panel A: the 4 photos in question, full size, with the L*/b* numbers.
Panel B: a scatter of every image's L* (x) against b* (y), with the ITA
         iso-lines, showing how images near b*=0 shoot off to -90 degrees.
"""
import csv, math
import cv2
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CROPS = ROOT / "data" / "processed" / "retinaface_aligned"
RESULTS = ROOT / "results"

rows = list(csv.DictReader(open(RESULTS / "skin_tone_robust.csv")))
bad = [r for r in rows if r["reliable"] == "0"]
good = [r for r in rows if r["reliable"] == "1"]

# ---------- Panel A ----------
picks = [
    ("P005_front_014.jpg", "CLAIMED DARKEST"),
    ("P035_3_4_right_103.jpg", "ACTUALLY DARKEST (reliable)"),
    ("P016_3_4_left_045.jpg", "3rd darkest (reliable)"),
    ("P038_front_110.jpg", "4th darkest (reliable)"),
]
info = {r["aligned_file"]: r for r in rows}
S = 260
LAB = 74
tiles = []
for fname, desc in picks:
    r = info[fname]
    img = cv2.imread(str(CROPS / fname))
    if img is None:
        continue
    # raw image brightened so the user can see the person (not the lighting)
    norm = cv2.resize(img, (S, S), interpolation=cv2.INTER_CUBIC)
    bright = cv2.convertScaleAbs(norm, alpha=1.0, beta=70)
    strip = np.full((22, S, 3), 240, np.uint8)
    cv2.putText(strip, "as captured", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA)
    bright = np.vstack([strip, bright])
    bar = np.full((LAB, S, 3), 248, np.uint8)
    cv2.putText(bar, desc, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.putText(bar, f"{fname}", (5, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (95, 95, 95), 1, cv2.LINE_AA)
    cv2.putText(bar, f"L*={r['L']}  b*={r['b']}  ITA={r['ita']}", (5, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (170, 30, 30), 1, cv2.LINE_AA)
    flag = r["flag"] if r["reliable"] == "0" else "reliable"
    cv2.putText(bar, flag[:28], (5, 71), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (0, 110, 0), 1, cv2.LINE_AA)
    tiles.append(np.vstack([bright, bar]))

panelA = np.hstack(tiles[:2]) if len(tiles) >= 2 else None
row2 = np.hstack(tiles[2:]) if len(tiles) >= 4 else None
panelA = np.vstack([panelA, row2])

# ---------- Panel B: L* vs b* scatter ----------
W, H = 680, 460
canvas = np.full((H, W, 3), 252, np.uint8)
x0, y0, x1, y1 = 70, 30, 650, 380
Lx0, Lx1 = 20.0, 80.0
bx0, bx1 = -4.0, 30.0
def sx(L): return int(x0 + (L - Lx0) / (Lx1 - Lx0) * (x1 - x0))
def sy(b): return int(y1 - (b - bx0) / (bx1 - bx0) * (y1 - y0))

# ITA iso-lines
for ita in (-80, -60, -40, -20, 0, 20, 40, 60):
    pts = []
    for L in np.linspace(Lx0, Lx1, 200):
        b = (L - 50.0) / math.tan(math.radians(ita))
        if bx0 <= b <= bx1:
            pts.append((sx(L), sy(b)))
    if len(pts) > 1:
        col = (190, 190, 190) if ita != 0 else (150, 150, 150)
        for i in range(len(pts) - 1):
            cv2.line(canvas, pts[i], pts[i+1], col, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{ita}", (pts[-1][0] + 4, pts[-1][1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 150, 150), 1, cv2.LINE_AA)

# axes
cv2.rectangle(canvas, (x0, y0), (x1, y1), (170, 170, 170), 1)
cv2.line(canvas, (sx(50), y0), (sx(50), y1), (120, 120, 120), 1, cv2.LINE_AA)
cv2.line(canvas, (x0, sy(0)), (x1, sy(0)), (120, 120, 120), 1, cv2.LINE_AA)
for L in range(20, 81, 10):
    cv2.putText(canvas, str(L), (sx(L) - 8, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (70, 70, 70), 1, cv2.LINE_AA)
for b in range(0, 31, 10):
    cv2.putText(canvas, str(b), (x0 - 30, sy(b) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (70, 70, 70), 1, cv2.LINE_AA)
cv2.putText(canvas, "L*  (lightness)  ->", (x1 - 200, y1 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (50, 50, 50), 1, cv2.LINE_AA)
cv2.putText(canvas, "b*  (yellowness)  ->", (x0, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (50, 50, 50), 1, cv2.LINE_AA)

# scatter: reliable = blue, rejected = red
for r in rows:
    L, b = float(r["L"]), float(r["b"])
    px, py = sx(L), sy(b)
    ok = r["reliable"] == "1"
    col = (200, 90, 40) if ok else (30, 30, 220)
    cv2.circle(canvas, (px, py), 4, col, -1, cv2.LINE_AA)
# highlight the P005 point
r5 = info["P005_front_014.jpg"]
cv2.circle(canvas, (sx(float(r5["L"])), sy(float(r5["b"]))), 9, (0, 0, 0), 2, cv2.LINE_AA)
cv2.putText(canvas, "P005", (sx(float(r5["L"])) + 12, sy(float(r5["b"])) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

cv2.putText(canvas, "ITA = atan((L*-50)/b*)   grey lines = equal ITA", (x0, y1 + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (50, 50, 50), 1, cv2.LINE_AA)
cv2.putText(canvas, "blue = reliable measurement    red = rejected (lighting artefact)", (x0, y1 + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1, cv2.LINE_AA)

# stack panel B under panel A, padded to same width
padw = max(panelA.shape[1], W)
def pad(img, w, h=None):
    if h is None: h = img.shape[0]
    outp = np.full((h, w, 3), 255, np.uint8)
    outp[:img.shape[0], :img.shape[1]] = img
    return outp
panelA = pad(panelA, padw)
canvas = pad(canvas, padw, H)
out = np.vstack([panelA, np.full((14, padw, 3), 255, np.uint8), canvas])
cv2.imwrite(str(RESULTS / "_lighting_artefact_proof.png"), out)
print("saved", RESULTS / "_lighting_artefact_proof.png", out.shape)
