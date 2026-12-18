#!/usr/bin/env python
"""Build README figure panels in the same warm-editorial style as the deck.

Each panel is a 1600x900 PNG combining committed result figures
(results/*.png) with a kicker, headline, short caption and headline numbers.
The README embeds these panels; the underlying raw figures stay where they are.

One panel (XAI method schematic) is drawn purely as vector art so the README
can illustrate the two explainability methods without publishing participant
photographs -- Grad-CAM overlays are gitignored for that reason.

Run:  .torchenv/Scripts/python.exe src/make_readme_figures.py
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "results" / "readme_figures"
OUT.mkdir(parents=True, exist_ok=True)

# Palette copied from FINAL_PRESENTATION_DECK.html
PAPER = (250, 247, 242)
PAPER_WARM = (242, 236, 225)
SURFACE = (255, 255, 255)
BORDER = (229, 221, 210)
INK = (28, 25, 23)
INK_SOFT = (68, 64, 60)
INK_MUTED = (120, 113, 108)
COBALT = (47, 62, 140)
OCHRE = (180, 83, 9)
SAGE = (15, 118, 110)
CLAY = (190, 59, 44)

W, H = 1600, 900
PAD = 56


def font(size: int, bold: bool = False, serif: bool = False) -> ImageFont.FreeTypeFont:
    if serif:
        candidates = [r"C:\Windows\Fonts\georgia.ttf", r"C:\Windows\Fonts\pala.ttf"]
    else:
        candidates = [
            r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        ]
    for c in candidates:
        try:
            return ImageFont.truetype(c, size)
        except Exception:
            continue
    return ImageFont.load_default()


def wrap(draw: ImageDraw.ImageDraw, text: str, fnt, max_w: int) -> list[str]:
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if draw.textlength(trial, font=fnt) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def rounded(draw, box, radius=18, fill=SURFACE, outline=BORDER, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def base_canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (W, H), PAPER)
    wash = Image.new("RGB", (W, H), PAPER)
    wd = ImageDraw.Draw(wash)
    wd.ellipse([-220, -220, 520, 520], fill=(228, 242, 238))
    wd.ellipse([W - 520, H - 420, W + 220, H + 220], fill=(250, 232, 222))
    wash = wash.filter(ImageFilter.GaussianBlur(90))
    img = Image.blend(img, wash, 0.55)
    return img, ImageDraw.Draw(img)


def header(d, kicker: str, title: str, subtitle: str) -> int:
    d.text((PAD, PAD - 8), kicker.upper(), font=font(20, bold=True), fill=COBALT)
    d.line([(PAD, PAD + 26), (PAD + 46, PAD + 26)], fill=COBALT, width=3)
    d.text((PAD, PAD + 38), title, font=font(46, serif=True), fill=INK)
    sf = font(21)
    sy = PAD + 38 + 58
    for line in wrap(d, subtitle, sf, 1240)[:2]:
        d.text((PAD, sy), line, font=sf, fill=INK_MUTED)
        sy += 30
    return sy + 26


def chips_column(d, chips, top: int, width: int = 330):
    cx = W - PAD - width
    n = len(chips)
    ch_h = (H - top - PAD - 14 * (n - 1)) // n
    for i, (val, label) in enumerate(chips):
        cy = top + i * (ch_h + 14)
        rounded(d, [cx, cy, cx + width, cy + ch_h], radius=20)
        vf = font(44 if len(val) <= 8 else 34, bold=True)
        d.text((cx + 22, cy + 18), val, font=vf, fill=CLAY if i == 0 else COBALT)
        d.text((cx + 22, cy + 78), label, font=font(18), fill=INK_MUTED)


def panel(
    filename: str,
    kicker: str,
    title: str,
    subtitle: str,
    figures: list[tuple[Path, str | None]],
    *,
    note: str | None = None,
    chips: list[tuple[str, str]] | None = None,
    layout: str = "single",
):
    """Compose one README figure panel.

    figures: list of (path, caption).  layout: single | two | three
    chips:   list of (value, label) shown as KPI cards on the right.
    """
    img, d = base_canvas()
    top = header(d, kicker, title, subtitle)

    if chips:
        chips_column(d, chips, top)
        left_w = W - 2 * PAD - 330 - 24
    else:
        left_w = W - 2 * PAD

    gap = 22
    n = max(1, len(figures))
    if layout == "single" or n == 1:
        slots = [(PAD, top, left_w, H - top - PAD)]
    elif layout == "two":
        cw = (left_w - gap) // 2
        slots = [(PAD + i * (cw + gap), top, cw, H - top - PAD) for i in range(min(n, 2))]
    else:
        cw = (left_w - gap * (n - 1)) // n
        slots = [(PAD + i * (cw + gap), top, cw, H - top - PAD) for i in range(n)]

    for (path, cap), (x, y, w, h) in zip(figures, slots):
        rounded(d, [x, y, x + w, y + h], radius=20)
        try:
            src = Image.open(path).convert("RGB")
        except Exception:
            d.text((x + 20, y + 20), f"missing: {path.name}", font=font(20), fill=CLAY)
            continue
        inner_w = w - 24
        inner_h = h - 24 - (34 if cap else 0)
        scale = min(inner_w / src.width, inner_h / src.height)
        nw, nh = int(src.width * scale), int(src.height * scale)
        src = src.resize((nw, nh), Image.LANCZOS)
        ox = x + (w - nw) // 2
        oy = y + 12 + (inner_h - nh) // 2
        img.paste(src, (ox, oy))
        if cap:
            cf = font(17)
            lines = wrap(d, cap, cf, w - 28)[:2]
            cy = y + h - 12 - 24 * len(lines)
            for line in lines:
                tw = d.textlength(line, font=cf)
                d.text((x + (w - tw) / 2, cy), line, font=cf, fill=INK_SOFT)
                cy += 24

    if note:
        d.text((PAD, H - 26), note, font=font(16), fill=INK_MUTED)

    out = OUT / filename
    img.save(out, "PNG", optimize=True)
    print("saved", out.relative_to(ROOT), f"{out.stat().st_size / 1024:.0f} KB")
    return out


# ---------------------------------------------------------------------------
# Synthetic schematic for the XAI methods (no photographs)
# ---------------------------------------------------------------------------

def _face(d, cx, cy, scale, heat: bool = False):
    """Simple vector face used in the method schematic.

    The face is drawn at a fixed reference size and the caller scales the
    coordinates, so the same proportions hold at any `scale`.
    """
    s = scale
    r = 100 * s
    d.rounded_rectangle(
        [cx - r * 1.05, cy - r * 1.20, cx + r * 1.05, cy + r * 1.20],
        radius=int(26 * s), fill=(250, 247, 242), outline=BORDER, width=max(2, int(2 * s)),
    )
    # face oval
    d.ellipse(
        [cx - r * 0.72, cy - r * 0.88, cx + r * 0.72, cy + r * 0.92],
        fill=(255, 255, 255), outline=COBALT if not heat else INK_SOFT, width=max(2, int(3 * s)),
    )
    if heat:
        for col, k in [((15, 118, 110), 0.58), ((180, 83, 9), 0.42), ((190, 59, 44), 0.26)]:
            rr = r * k
            d.ellipse([cx - rr, cy - rr * 0.80, cx + rr, cy + rr * 0.80], fill=col)
    # eyes
    for sx in (-1, 1):
        ex, ey = cx + sx * r * 0.30, cy - r * 0.14
        er = r * 0.085
        d.ellipse([ex - er, ey - er, ex + er, ey + er], fill=INK)
    # nose + mouth
    d.line([(cx, cy - r * 0.02), (cx, cy + r * 0.26)], fill=INK_SOFT, width=max(2, int(3 * s)))
    d.arc([cx - r * 0.26, cy + r * 0.32, cx + r * 0.26, cy + r * 0.60],
          start=15, end=165, fill=INK, width=max(2, int(4 * s)))


def panel_xai_methods():
    img, d = base_canvas()
    top = header(
        d,
        "06 · Explainability methods",
        "Occlusion sensitivity and Grad-CAM",
        "Occlusion masks one region at a time and measures the similarity drop; Grad-CAM weights the last "
        "convolutional map by gradients to show where the model looks.",
    )

    gap = 22
    cw = (W - 2 * PAD - gap) // 2
    card_h = H - top - PAD

    # ---- left card: occlusion ----
    x, y = PAD, top
    rounded(d, [x, y, x + cw, y + card_h], radius=20)
    d.text((x + 26, y + 22), "Occlusion sensitivity", font=font(30, bold=True), fill=INK)
    d.text((x + 26, y + 64), "Causal: mask a region, measure the drop", font=font(18), fill=INK_MUTED)

    # face with 5 region boxes (boxes sized to the same 100px reference as _face)
    fx, fy = x + 150, y + 300
    s = 1.30
    _face(d, fx, fy, s)
    regions = [
        ("left eye", (-98, -74, -12, -8), OCHRE),
        ("right eye", (12, -74, 98, -8), OCHRE),
        ("nose", (-38, -2, 38, 68), SAGE),
        ("mouth", (-60, 74, 60, 124), COBALT),
        ("cheeks", (-128, 8, -76, 96), CLAY),
    ]
    for name, (x0, y0, x1, y1), col in regions:
        d.rectangle([fx + x0 * s, fy + y0 * s, fx + x1 * s, fy + y1 * s], outline=col, width=4)
    d.text((fx, fy + 172), "five regions, one mask at a time", font=font(16), fill=INK_MUTED, anchor="mm")

    # bar list on the right of the card
    bars = [("left eye", 0.074, OCHRE), ("right eye", 0.064, OCHRE), ("nose", 0.039, SAGE),
            ("mouth", 0.028, COBALT), ("cheeks", 0.015, CLAY)]
    bx = x + 348
    by = y + 150
    d.text((bx, by - 30), "mean similarity drop", font=font(16, bold=True), fill=INK_MUTED)
    for i, (name, val, col) in enumerate(bars):
        yy = by + i * 62
        d.text((bx, yy), name, font=font(18), fill=INK_SOFT)
        track_x = bx + 96
        track_w = 190
        d.rounded_rectangle([track_x, yy + 6, track_x + track_w, yy + 26], radius=8, fill=PAPER_WARM)
        fill_w = int(track_w * (val / 0.08))
        d.rounded_rectangle([track_x, yy + 6, track_x + fill_w, yy + 26], radius=8, fill=col)
        d.text((track_x + track_w + 10, yy + 4), f"-{val:.3f}", font=font(17), fill=INK)
    d.text((bx, by + 5 * 62 + 8), "larger drop = stronger reliance", font=font(16), fill=INK_MUTED)

    # ---- right card: Grad-CAM ----
    x = PAD + cw + gap
    rounded(d, [x, y, x + cw, y + card_h], radius=20)
    d.text((x + 26, y + 22), "Grad-CAM", font=font(30, bold=True), fill=INK)
    d.text((x + 26, y + 64), "Visual: weight conv maps by gradients", font=font(18), fill=INK_MUTED)

    # mini flow: face -> maps -> heatmap
    steps = [
        ("face crop", lambda cx, cy: _face(d, cx, cy, 0.72)),
        ("conv maps", None),
        ("heatmap", lambda cx, cy: _face(d, cx, cy, 0.72, heat=True)),
    ]
    positions = [x + 120, x + cw // 2, x + cw - 120]
    for i, ((label, fn), px) in enumerate(zip(steps, positions)):
        py = y + 290
        if fn:
            fn(px, py)
        else:
            for k in range(3):
                d.rounded_rectangle(
                    [px - 62 + k * 14, py - 72 + k * 10, px + 62 + k * 14, py + 72 + k * 10],
                    radius=14, fill=PAPER_WARM, outline=BORDER, width=2,
                )
            for k, col in enumerate((COBALT, SAGE, OCHRE)):
                d.ellipse([px - 30 + k * 22, py - 20 + k * 16, px - 14 + k * 22, py - 4 + k * 16], fill=col)
        d.text((px, py + 112), label, font=font(17), fill=INK_SOFT, anchor="mm")
        if i < 2:
            ax = positions[i] + 78
            d.line([(ax, py), (positions[i + 1] - 78, py)], fill=INK_MUTED, width=3)
            d.polygon([(positions[i + 1] - 78, py), (positions[i + 1] - 92, py - 7), (positions[i + 1] - 92, py + 7)],
                      fill=INK_MUTED)

    d.text((x + 26, y + card_h - 96),
           "Core-attention mass (mean over 150 images):", font=font(17, bold=True), fill=INK_MUTED)
    d.text((x + 26, y + card_h - 66),
           "ArcFace 44.7%  ·  AdaFace 19.8%  ·  EdgeFace 13.9%", font=font(19), fill=INK)

    out = OUT / "06_xai_methods.png"
    img.save(out, "PNG", optimize=True)
    print("saved", out.relative_to(ROOT), f"{out.stat().st_size / 1024:.0f} KB")


def panel_dataset_counts():
    """Anonymised dataset summary -- no photographs, only aggregate counts."""
    import csv
    from collections import Counter

    rows = list(csv.DictReader(open(ROOT / "metadata" / "public" / "participants.csv", encoding="utf-8")))

    img, d = base_canvas()
    top = header(
        d,
        "01 · Dataset",
        "50 Nepali volunteers, 150 aligned crops",
        "Three angles per person (Front · 3/4 Left · 3/4 Right). Ten participants per self-reported ethnic group. "
        "Photographs and biometric embeddings are not published — counts are from metadata/public/participants.csv.",
    )

    gap = 22
    n = 4
    cw = (W - 2 * PAD - gap * (n - 1)) // n
    specs = [
        ("Ethnicity", Counter(r["ethnicity"] for r in rows), COBALT),
        ("Sex", Counter(r["gender"] for r in rows), SAGE),
        ("Age category", Counter(r["age_category"] for r in rows), OCHRE),
        ("Monk skin tone", Counter(r["skin_tone_category"] for r in rows), CLAY),
    ]
    for i, (title, counts, col) in enumerate(specs):
        x = PAD + i * (cw + gap)
        y = top
        rounded(d, [x, y, x + cw, H - PAD], radius=20)
        d.text((x + 24, y + 20), title, font=font(22, bold=True), fill=INK)
        maxv = max(counts.values())
        items = sorted(counts.items(), key=lambda kv: -kv[1])
        bar_x = x + 24
        bar_w = cw - 48
        by = y + 92
        step = (H - PAD - by - 30) // len(items)
        for name, v in items:
            d.text((bar_x, by), name.replace("_", " "), font=font(19), fill=INK_SOFT)
            d.text((bar_x + bar_w, by), str(v), font=font(19, bold=True), fill=INK, anchor="ra")
            ty = by + 28
            d.rounded_rectangle([bar_x, ty, bar_x + bar_w, ty + 16], radius=8, fill=PAPER_WARM)
            fw = max(6, int(bar_w * v / maxv))
            d.rounded_rectangle([bar_x, ty, bar_x + fw, ty + 16], radius=8, fill=col)
            by += step
        d.text((bar_x, y + (H - PAD - y) - 40), f"n = {sum(counts.values())}", font=font(17), fill=INK_MUTED)

    out = OUT / "01_dataset.png"
    img.save(out, "PNG", optimize=True)
    print("saved", out.relative_to(ROOT), f"{out.stat().st_size / 1024:.0f} KB")


def main():
    # 1. Dataset (aggregate counts only -- no photographs)
    panel_dataset_counts()

    # 2. Score distributions
    panel(
        "02_scores.png",
        "02 · Score distributions",
        "Genuine vs impostor similarity",
        "The overlap on the right of each dashed threshold is where false matches come from. One global threshold per model.",
        [(RESULTS / "FIG_score_distributions.png",
          "ArcFace · AdaFace · EdgeFace — 150 genuine / 11,025 impostor pairs")],
        chips=[("0.199", "ArcFace threshold"), ("0.205", "AdaFace threshold"), ("0.321", "EdgeFace threshold")],
        layout="single",
    )

    # 3. Ethnicity FMR
    panel(
        "03_ethnicity_fmr.png",
        "03 · Headline finding",
        "False-match rate by ethnic group",
        "Chettri is lowest in all three models. Madheshi is highest in ArcFace (6.67%) and AdaFace (6.42%); Newar is highest in EdgeFace (3.95%).",
        [(RESULTS / "FIG_fmr_by_ethnicity.png",
          "95% Clopper-Pearson intervals at the global 1% FMR threshold")],
        chips=[("6.67%", "Madheshi, ArcFace"), ("6.67×", "worst / global"),
               ("p<0.0001", "AdaFace cluster-robust")],
        layout="single",
    )

    # 4. Gender + within vs cross
    panel(
        "04_gender_and_within.png",
        "04 · Two consistent signals",
        "Gender gap and within-ethnicity concentration",
        "Women get more false matches in every model. False matches also concentrate inside ethnic groups rather than across them.",
        [
            (RESULTS / "FIG_fmr_by_gender.png", "FMR by sex — Female higher in all three models"),
            (RESULTS / "FIG_within_vs_cross.png", "Same-ethnicity vs different-ethnicity false matches"),
        ],
        layout="two",
    )

    # 5. Embeddings -- point clouds only (no face thumbnails)
    panel(
        "05_embeddings.png",
        "05 · Embedding geometry",
        "ArcFace embeddings coloured by ethnicity",
        "Two-dimensional projections of the 512-d embeddings. Each point is one aligned image; the axes are arbitrary components, not physical units.",
        [
            (RESULTS / "embedding_pca_arcface.png", "PCA — first two components"),
            (RESULTS / "embedding_tsne_arcface.png", "t-SNE — two dimensions"),
        ],
        layout="two",
    )

    # 6a. XAI method schematic (synthetic, no photos)
    panel_xai_methods()

    # 6b. Occlusion results
    panel(
        "06_occlusion.png",
        "06 · Explainability — occlusion sensitivity",
        "Which facial regions do the models rely on?",
        "Each region is masked in turn and the similarity drop is measured. Eyes > nose > mouth > cheeks in all three models.",
        [
            (RESULTS / "occlusion_region_map.png", "Five occlusion regions on the aligned 112×112 crop"),
            (RESULTS / "occlusion_sensitivity.png", "Mean similarity change by region (negative = drop)"),
        ],
        layout="two",
    )

    # 7. Grad-CAM results
    panel(
        "07_gradcam.png",
        "07 · Explainability — Grad-CAM",
        "Where the models look",
        "Gradient-weighted attention over the last convolutional map. ArcFace concentrates most on the face core; EdgeFace spreads attention to the surroundings.",
        [(RESULTS / "gradcam" / "arcface" / "grid.png",
          "ArcFace attention grid — ArcFace · AdaFace · EdgeFace all audited")],
        chips=[("44.7%", "ArcFace core mass"), ("19.8%", "AdaFace core mass"), ("13.9%", "EdgeFace core mass")],
        layout="single",
    )
    # 8. Mitigation
    panel(
        "08_mitigation.png",
        "08 · Mitigation",
        "Cohort S-Norm narrows the gaps",
        "Score normalisation uses cohort statistics to rescale similarity. Ethnicity gap falls 37.0% (ArcFace), 32.0% (AdaFace), 6.7% (EdgeFace); TAR stays at 1.0.",
        [(RESULTS / "FIG_calibration_tradeoff.png",
          "One shared threshold vs each group's own threshold at FMR = 1%")],
        chips=[("−37.0%", "ArcFace ethnicity gap"), ("−44.8%", "AdaFace sex gap"), ("1.0", "TAR retained")],
        layout="single",
    )


if __name__ == "__main__":
    main()
