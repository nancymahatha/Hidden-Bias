import csv, numpy as np, cv2, os

rows = [r for r in csv.DictReader(open("results/skin_tone_per_image.csv"))
        if r["ita"] and r["ita"] != "nan" and not np.isnan(float(r["ita"]))]
rows.sort(key=lambda r: float(r["ita"]))
dark = rows[:5]
light = rows[-5:][::-1]

BASE = "data/processed/retinaface_aligned"
S = 120

def load(r):
    p = os.path.join(BASE, r["aligned_file"])
    img = cv2.imread(p)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    if h > w:
        img = cv2.resize(img, (int(w * S / h), S))
    else:
        img = cv2.resize(img, (S, int(h * S / w)))
    pad = np.full((S, S, 3), 235, np.uint8)
    y = (S - img.shape[0]) // 2
    x = (S - img.shape[1]) // 2
    pad[y:y + img.shape[0], x:x + img.shape[1]] = img
    return pad

def tile(img, rank_word, ita, sub, bg, bg2):
    bar = np.full((46, S, 3), bg, np.uint8)
    cv2.putText(bar, "#%d %s  ITA %.0f" % (rank_word[0], rank_word[1], ita),
                (4, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, bg2, 1, cv2.LINE_AA)
    cv2.putText(bar, sub, (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                (90, 90, 90), 1, cv2.LINE_AA)
    return np.vstack([img, bar])

tiles = []
for i, r in enumerate(dark, 1):
    img = load(r)
    if img is None:
        continue
    tiles.append(tile(img, (i, "darkest"), float(r["ita"]),
                      "%s  %s  %s" % (r["participant_id"], r["ethnicity"], r["angle"]),
                      (255, 235, 230), (160, 60, 40)))

sep = np.full((166, S, 3), 255, np.uint8)
cv2.putText(sep, "LIGHTEST ->", (6, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (60, 60, 60), 1, cv2.LINE_AA)
tiles.append(sep)

for i, r in enumerate(light, 1):
    img = load(r)
    if img is None:
        continue
    tiles.append(tile(img, (i, "lightest"), float(r["ita"]),
                      "%s  %s  %s" % (r["participant_id"], r["ethnicity"], r["angle"]),
                      (230, 245, 230), (40, 100, 40)))

while len(tiles) % 6:
    tiles.append(np.full((166, S, 3), 255, np.uint8))

grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])
cv2.imwrite("results/_darkest_vs_lightest.png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
print("saved", grid.shape)
