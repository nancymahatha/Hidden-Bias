"""Build a dataset contact sheet: a grid of aligned faces, one row per participant.

Shows exactly what the models see: 112x112 aligned crops, three angles per person.
"""
import csv
import os
import numpy as np
import cv2

BASE = "data/processed/retinaface_aligned"

meta = {}
with open("metadata/participants.csv") as f:
    for r in csv.DictReader(f):
        meta[r["participant_id"]] = r

inv = list(csv.DictReader(open("results/skin_tone_per_image.csv")))

# one representative participant per ethnicity (first P-id), to show balance
by_eth = {}
for r in inv:
    by_eth.setdefault(r["ethnicity"], []).append(r)

ANGLES = ["Front", "3-4 Left", "3-4 Right"]
ETH_ORDER = ["Newar", "Madheshi", "Brahmin", "Chettri", "Tamang_Rai"]

# pick 5 participants per ethnicity (first 5 P-ids) -> 25 rows is too many;
# pick 3 per ethnicity -> 15 rows of 3 = 45 tiles. Good size.
rows_sel = []
for e in ETH_ORDER:
    pids = sorted({r["participant_id"] for r in by_eth[e]})
    for p in pids[:3]:
        rows_sel.append((e, p))

S = 112
PAD_L = 150
BAR = 26
tiles = []
for eth, pid in rows_sel:
    row_imgs = []
    for a in ANGLES:
        cand = [r for r in inv if r["participant_id"] == pid and r["angle"] == a]
        if not cand:
            row_imgs.append((np.full((S, S, 3), 235, np.uint8), f"{pid} {a} MISSING"))
            continue
        fn = cand[0]["aligned_file"]
        path = os.path.join(BASE, fn)
        img = cv2.imread(path) if os.path.exists(path) else None
        if img is None:
            row_imgs.append((np.full((S, S, 3), 235, np.uint8), f"{pid} {a} MISSING"))
            continue
        row_imgs.append((img, f"{pid} {a}"))

    # label column
    lab = np.full((S, PAD_L, 3), 250, np.uint8)
    m = meta.get(pid, {})
    cv2.putText(lab, pid, (6, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.putText(lab, eth, (6, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(lab, m.get("gender", "")[:1], (6, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(lab, m.get("age_category", ""), (6, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1, cv2.LINE_AA)
    tiles.append(np.hstack([lab] + [im for im, _ in row_imgs]))

grid = np.vstack(tiles)
# header bar with column labels
hdr = np.full((30, grid.shape[1], 3), 60, np.uint8)
for i, a in enumerate(ANGLES):
    cv2.putText(hdr, a, (PAD_L + i * S + 10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
cv2.putText(hdr, "participant", (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

out = np.vstack([hdr, grid])
cv2.imwrite("results/FIG_dataset_grid.png", out)
print("saved FIG_dataset_grid.png", out.shape)
