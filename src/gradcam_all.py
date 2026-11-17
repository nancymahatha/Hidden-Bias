"""Grad-CAM heatmaps for EVERY eligible aligned photo, for all three models.

Unlike ``gradcam_xai.py`` (which shows 13 curated examples), this script runs
Grad-CAM on all 150 aligned crops x 3 models = 450 heatmaps and saves each one
to disk, grouped into one folder per model at the project root:

    arcface_gradcam/    adaface_gradcam/    edgeface_gradcam/
        <pid>_<ethnicity>_<angle>.png   one overlay per photo (150 files)
        grid_<ethnicity>.png            contact sheet per ethnicity
        attention_all.csv               per-photo attention metrics
        attention_by_ethnicity.csv      aggregated by ethnicity
        index.html                      self-contained viewer (images inlined)

It also writes the cross-model answer document at the project root:
    GRADCAM_ETHNICITY_REPORT.html       "what does each model focus on, per ethnicity"

All HTML inlines its PNGs as base64 data URIs, so the pages render correctly no
matter where they are opened from.

Usage:
    python src/gradcam_all.py
    python src/gradcam_all.py --models arcface adaface
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gradcam_xai import (  # noqa: E402
    CHANNEL_ORDER,
    CROPS,
    ETHNIC_ORDER,
    METADATA,
    PREFERRED_SPATIAL,
    GradCAM,
    attention_metrics,
    choose_target_layer,
    load_participants,
    overlay,
    _data_uri,
)
from model_zoo import _to_tensor, load_embedder  # noqa: E402
from arcface_torch import arcface_input_tensor, load_arcface_torch  # noqa: E402

MODELS = ("arcface", "adaface", "edgeface")
MODEL_LABELS = {
    "arcface": "ArcFace",
    "adaface": "AdaFace",
    "edgeface": "EdgeFace",
}


def slug(text: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()


def load_eligible():
    with (METADATA / "eligible_aligned_images.csv").open(
        newline="", encoding="utf-8"
    ) as fh:
        return list(csv.DictReader(fh))


def build_model(name: str):
    """Return (torch_module, make_tensor)."""
    if name == "arcface":
        return load_arcface_torch(), arcface_input_tensor
    embedder = load_embedder(name)
    order = CHANNEL_ORDER.get(name, "bgr")
    return embedder.model, (lambda img: _to_tensor(img, order))


def make_grid(items, out_path: Path, title: str):
    """Contact sheet from (caption, png_path) pairs."""
    if not items:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 5
    n = len(items)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.4))
    axes = np.array(axes).reshape(-1)
    for ax, (caption, path) in zip(axes, items):
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(caption, fontsize=6)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def run_model(name: str, eligible: list[dict], demo: dict):
    print(f"\n=== {name}: generating heatmaps for {len(eligible)} photos ===", flush=True)
    out_dir = PROJECT_ROOT / f"{name}_gradcam"
    out_dir.mkdir(parents=True, exist_ok=True)

    torch_model, make_tensor = build_model(name)
    torch_model.eval()

    # Three faces score how localised the map is; ALL crops are checked for
    # blank (all-zero ReLU) maps. The second check is what guarantees that no
    # saved heatmap comes out empty - see choose_target_layer's docstring.
    def as_tensor(row):
        img = cv2.imread(str(CROPS / Path(row["aligned_file"]).name))
        if img is None:
            return None
        t = make_tensor(img)
        t.requires_grad_(True)
        return t

    probes, validate_tensors = [], []
    for row in eligible:
        t = as_tensor(row)
        if t is None:
            continue
        validate_tensors.append(t)
        if len(probes) < 3:
            probes.append(t)
    print(
        f"  validating target layer on all {len(validate_tensors)} crops",
        flush=True,
    )

    target_layer, description, concentration = choose_target_layer(
        torch_model,
        probes,
        PREFERRED_SPATIAL.get(name),
        validate_tensors=validate_tensors,
    )
    if target_layer is None:
        raise RuntimeError(f"no usable Grad-CAM layer for {name}")
    print(f"  target layer: {description} (concentration {concentration:.2f})", flush=True)
    cam = GradCAM(torch_model, target_layer)

    records = []
    by_eth_images = defaultdict(list)
    for i, row in enumerate(eligible, 1):
        pid = row["participant_id"]
        angle = row["angle"]
        d = demo.get(pid, {})
        eth = d.get("ethnicity", "unknown") or "unknown"
        tone = d.get("skin_tone_category", "") or "unknown"
        monk = d.get("skin_tone_monk", "") or ""
        fpath = CROPS / Path(row["aligned_file"]).name
        img = cv2.imread(str(fpath))
        if img is None:
            print(f"  ! missing {fpath}", flush=True)
            continue

        tensor = make_tensor(img)
        tensor.requires_grad_(True)
        heat = cam(tensor)
        heat112 = cv2.resize(heat, (img.shape[1], img.shape[0]))
        metrics = attention_metrics(heat112)
        cam_valid = int(float(heat.sum()) > 0)

        blended = overlay(img, heat)
        fname = f"{pid}_{slug(eth)}_{slug(angle)}.png"
        dest = out_dir / fname
        cv2.imwrite(str(dest), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

        rec = {
            "model": name,
            "participant_id": pid,
            "ethnicity": eth,
            "angle": angle,
            "skin_tone_monk": monk,
            "skin_tone_category": tone,
            "aligned_file": row["aligned_file"],
            "heatmap_png": f"{name}_gradcam/{fname}",
            "cam_valid": cam_valid,
            **metrics,
        }
        records.append(rec)
        by_eth_images[eth].append((f"{pid} {angle}" + ("" if cam_valid else " [blank]"), dest))
        if i % 25 == 0:
            print(f"  {i}/{len(eligible)} done", flush=True)

    cam.remove()

    # ---- per-photo CSV ---------------------------------------------------
    csv_path = out_dir / "attention_all.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    print(f"  wrote {csv_path.name} ({len(records)} rows)", flush=True)

    # ---- ethnicity aggregation -------------------------------------------
    agg = []
    for eth in ETHNIC_ORDER:
        items = [r for r in records if r["ethnicity"] == eth]
        if not items:
            continue
        valid = [r for r in items if int(r["cam_valid"]) == 1]
        base = valid or items  # report on valid heatmaps when any exist
        agg.append(
            {
                "model": name,
                "ethnicity": eth,
                "n_photos": len(items),
                "n_valid_heatmaps": len(valid),
                "core_pct": round(100 * np.mean([r["core_mass"] for r in base]), 1),
                "cheek_pct": round(100 * np.mean([r["cheek_mass"] for r in base]), 1),
                "rest_pct": round(100 * np.mean([r["rest_mass"] for r in base]), 1),
                "peak_in_core_pct": round(
                    100 * np.mean([int(r["peak_in_core"]) for r in base]), 1
                ),
            }
        )
    agg_path = out_dir / "attention_by_ethnicity.csv"
    with agg_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(agg[0].keys()))
        w.writeheader()
        w.writerows(agg)
    print(f"  wrote {agg_path.name}", flush=True)

    # ---- contact sheets ---------------------------------------------------
    grids = []
    for eth in ETHNIC_ORDER:
        imgs = by_eth_images.get(eth, [])
        if not imgs:
            continue
        gp = out_dir / f"grid_{slug(eth)}.png"
        make_grid(imgs, gp, f"{MODEL_LABELS[name]} - {eth} ({len(imgs)} photos)")
        grids.append((eth, gp))
    print(f"  wrote {len(grids)} ethnicity grids", flush=True)

    # ---- self-contained viewer -------------------------------------------
    write_viewer(name, out_dir, description, agg, grids, records)
    print(f"  wrote index.html", flush=True)
    return agg


def write_viewer(name, out_dir, description, agg, grids, records):
    grid_html = []
    for eth, gp in grids:
        uri = _data_uri(str(gp))
        if uri:
            grid_html.append(
                f'  <h3>{eth}</h3>\n  <img class="grid" src="{uri}" alt="{eth}">'
            )

    rows = "\n".join(
        f"      <tr><td>{a['ethnicity']}</td><td>{a['n_photos']}</td>"
        f"<td>{a['n_valid_heatmaps']}</td><td>{a['core_pct']:.1f}%</td>"
        f"<td>{a['cheek_pct']:.1f}%</td><td>{a['rest_pct']:.1f}%</td>"
        f"<td>{a['peak_in_core_pct']:.1f}%</td></tr>"
        for a in agg
    )

    # Individual heatmaps, grouped by ethnicity, inlined.
    by_eth = defaultdict(list)
    for r in records:
        by_eth[r["ethnicity"]].append(r)
    sections = []
    for eth in ETHNIC_ORDER:
        items = by_eth.get(eth, [])
        if not items:
            continue
        figs = []
        for r in items:
            uri = _data_uri(str(PROJECT_ROOT / r["heatmap_png"]))
            if not uri:
                continue
            flag = "" if int(r["cam_valid"]) else ' <span style="color:#c00">(blank)</span>'
            figs.append(
                f'      <figure style="margin:0">\n'
                f'        <img src="{uri}" style="width:140px;border:1px solid #ccc;border-radius:5px">\n'
                f'        <figcaption style="font-size:10px">{r["participant_id"]} &middot; {r["angle"]}'
                f'<br>core {100*r["core_mass"]:.0f}%{flag}</figcaption>\n'
                f"      </figure>"
            )
        sections.append(
            f'  <h2>{eth} <span style="font-size:12px;color:#666">({len(items)} photos)</span></h2>\n'
            f'  <div style="display:flex;flex-wrap:wrap;gap:8px">'
            f"{chr(10).join(figs)}</div>"
        )

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{MODEL_LABELS[name]} Grad-CAM - all photos</title>
<style>
 body {{ font-family: system-ui, Segoe UI, Arial; max-width: 1100px; margin: 24px auto; padding: 0 16px; color:#222 }}
 h1 {{ font-size:22px }} h2 {{ font-size:17px; border-bottom:1px solid #eee; padding-bottom:4px }}
 h3 {{ font-size:14px; margin-bottom:2px }}
 .note {{ background:#f6f8fa; border-left:4px solid #378ADD; padding:10px 14px; font-size:14px }}
 table {{ border-collapse:collapse; font-size:13px; margin:8px 0 16px 0 }}
 td, th {{ border:1px solid #ddd; padding:5px 8px }}
 code {{ background:#eee; padding:0 4px; border-radius:3px }}
 .grid {{ width:100%; border:1px solid #ddd; border-radius:6px; margin:4px 0 16px 0 }}
</style></head>
<body>
<h1>{MODEL_LABELS[name]} Grad-CAM &mdash; all {len(records)} photos</h1>
<p class="note"><b>Every eligible photo of all 50 participants</b> is shown here,
not a sample. <span style="color:#d00">Red</span> = where the model pays most
attention when building that person's embedding; <span style="color:#00f">blue</span> = ignored.
Target layer: <code>{description}</code>.</p>

<h2>Attention by ethnicity</h2>
<p style="font-size:13px;color:#555">Core = eyes, nose, mouth (identity-bearing centre).
Cheeks = mid-face. Rest = forehead, hair, hat, ears, jaw edge, background.
Percentages are averages over valid heatmaps only; blank maps are excluded and counted separately.</p>
<table>
<tr style="background:#f6f8fa"><th>Ethnicity</th><th>Photos</th><th>Valid maps</th>
<th>Core</th><th>Cheeks</th><th>Rest</th><th>Peak inside core</th></tr>
{rows}
</table>

<h2>Contact sheets by ethnicity</h2>
{chr(10).join(grid_html)}

<h2>Every heatmap</h2>
{chr(10).join(sections)}

<p class="note"><b>Caveat.</b> Grad-CAM is a post-hoc visualisation, not a causal
test. Where it disagrees with occlusion sensitivity, trust occlusion. Individual
files are saved next to this page as <code>&lt;pid&gt;_&lt;ethnicity&gt;_&lt;angle&gt;.png</code>.</p>
</body></html>
"""
    (out_dir / "index.html").write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------
# Cross-model ethnicity report
# ---------------------------------------------------------------------------

FMR_WORST = {
    "arcface": "Madheshi",
    "adaface": "Madheshi",
    "edgeface": "Newar",
}

# EdgeFace's "worst" group is only nominally Newar: 16/405 false matches
# (3.95%) vs Madheshi 15/405 (3.70%) - ONE pair, with heavily overlapping
# 95% CIs ([2.27, 6.34] vs [2.09, 6.04]). Never present it as a clear winner.
FMR_NEAR_TIE = {"edgeface": "Madheshi"}
FMR_NEAR_TIE_NOTE = (
    "Newar and Madheshi are effectively tied in EdgeFace (16 vs 15 false matches "
    "out of 405, 3.95% vs 3.70%, overlapping confidence intervals), so this "
    "ranking is not statistically meaningful."
)


def write_report(all_agg: dict[str, list[dict]], out_path: Path):
    models = [m for m in MODELS if m in all_agg]
    eths = [e for e in ETHNIC_ORDER if any(
        a["ethnicity"] == e for rows in all_agg.values() for a in rows
    )]

    def get(model, eth):
        for a in all_agg.get(model, []):
            if a["ethnicity"] == eth:
                return a
        return None

    # Main matrix: core attention % per model x ethnicity
    header = "".join(f"<th>{MODEL_LABELS[m]}</th>" for m in models)
    body_rows = []
    for eth in eths:
        cells = []
        for m in models:
            a = get(m, eth)
            if not a:
                cells.append("<td>-</td>")
                continue
            cells.append(
                f'<td><b>{a["core_pct"]:.1f}%</b> core<br>'
                f'<span style="font-size:11px;color:#666">cheeks {a["cheek_pct"]:.1f}% '
                f'&middot; rest {a["rest_pct"]:.1f}%</span></td>'
            )
        body_rows.append(f"    <tr><td><b>{eth}</b></td>{''.join(cells)}</tr>")
    matrix = (
        '<table>\n'
        '  <tr style="background:#f6f8fa"><th>Ethnicity</th>'
        f"{header}</tr>\n"
        + "\n".join(body_rows)
        + "\n  </table>"
    )

    # ---- ETHNICITY-FIRST reading: for each group, what does each model do ----
    def focus_label(core: float, cheek: float, rest: float) -> str:
        if core >= 35:
            return "mainly the <b>identity centre</b> (eyes, nose, mouth)"
        if core >= 18:
            return "a <b>mix</b> - some centre, mostly hair/forehead/background"
        return "mostly the <b>periphery</b> (hair, hat, forehead, jaw, background)"

    def dominant(core: float, cheek: float, rest: float) -> str:
        vals = {"core": core, "cheeks": cheek, "rest": rest}
        key = max(vals, key=vals.get)
        return {"core": "eyes/nose/mouth", "cheeks": "cheeks", "rest": "rest of frame"}[key]

    eth_sections = []
    for eth in eths:
        rows = [(m, get(m, eth)) for m in models]
        rows = [(m, a) for m, a in rows if a]
        if not rows:
            continue
        trs = []
        for m, a in rows:
            trs.append(
                f"    <tr><td><b>{MODEL_LABELS[m]}</b></td>"
                f"<td>{a['core_pct']:.1f}%</td><td>{a['cheek_pct']:.1f}%</td>"
                f"<td>{a['rest_pct']:.1f}%</td>"
                f"<td>{dominant(a['core_pct'], a['cheek_pct'], a['rest_pct'])}</td>"
                f"<td>{focus_label(a['core_pct'], a['cheek_pct'], a['rest_pct'])}</td></tr>"
            )
        n_photos = max(a["n_photos"] for _, a in rows)
        best = max(rows, key=lambda ma: ma[1]["core_pct"])
        least = min(rows, key=lambda ma: ma[1]["core_pct"])
        # Which model is worst in the fairness test for this group?
        fairness_note = ""
        worst_models = [
            m for m, w in FMR_WORST.items()
            if w == eth and m in models and m not in FMR_NEAR_TIE
        ]
        nominal_worst = [
            m for m, w in FMR_WORST.items()
            if w == eth and m in models and m in FMR_NEAR_TIE
        ]
        if worst_models:
            names = [MODEL_LABELS[m] for m in worst_models]
            joined = " and ".join(names) if len(names) <= 2 else (
                ", ".join(names[:-1]) + " and " + names[-1]
            )
            fairness_note += (
                f" <b>{eth}</b> had the highest false-match rate in {joined}."
            )
        if nominal_worst:
            fairness_note += (
                f" <b>{eth}</b> was nominally highest in "
                + ", ".join(MODEL_LABELS[m] for m in nominal_worst)
                + ", but only by a single false match - see the caveat below."
            )
        tie_models = [m for m, w in FMR_NEAR_TIE.items() if w == eth and m in models]
        if tie_models:
            fairness_note += (
                f" <b>{eth}</b> was effectively tied for highest false-match rate "
                f"in {', '.join(MODEL_LABELS[m] for m in tie_models)} "
                "(one false match behind)."
            )
        eth_sections.append(
            f'  <section style="margin-bottom:26px">\n'
            f"  <h2>{eth}</h2>\n"
            f'  <p style="font-size:13px;color:#555;margin-top:0">{n_photos} photos '
            f"(all participants in this group, all their angles). "
            f"<b>{MODEL_LABELS[best[0]]}</b> looks most at the identity centre here "
            f"({best[1]['core_pct']:.1f}%); <b>{MODEL_LABELS[least[0]]}</b> least "
            f"({least[1]['core_pct']:.1f}%).{fairness_note}</p>\n"
            f'  <table>\n'
            f'    <tr style="background:#f6f8fa"><th>Model</th><th>Core<br>(eyes/nose/mouth)</th>'
            f"<th>Cheeks</th><th>Rest of frame</th><th>Largest share</th>"
            f"<th>What it focuses on</th></tr>\n"
            f"{chr(10).join(trs)}\n"
            f"  </table>\n"
            f"  </section>"
        )

    # Also keep a compact model-by-model summary (secondary).
    model_summary = []
    for m in models:
        rows = [a for a in all_agg[m] if a["ethnicity"] in eths]
        if not rows:
            continue
        hi = max(rows, key=lambda a: a["core_pct"])
        lo = min(rows, key=lambda a: a["core_pct"])
        avg_core = float(np.mean([a["core_pct"] for a in rows]))
        blanks = sum(a["n_photos"] - a["n_valid_heatmaps"] for a in rows)
        model_summary.append(
            f"  <li><b>{MODEL_LABELS[m]}</b>: average core {avg_core:.1f}%; "
            f"most for {hi['ethnicity']} ({hi['core_pct']:.1f}%), "
            f"least for {lo['ethnicity']} ({lo['core_pct']:.1f}%)."
            + (f" {blanks} blank heatmaps excluded." if blanks else "")
            + "</li>"
        )

    # Data-driven answer to "does attention explain the bias?". Earlier this
    # paragraph was hand-written and went stale after the EdgeFace 7x7 rerun.
    lineups, n_match = [], 0
    for m in models:
        rows = [a for a in all_agg[m] if a["ethnicity"] in eths]
        worst = FMR_WORST.get(m)
        w = get(m, worst) if worst in eths else None
        if not rows or w is None:
            continue
        lo = min(rows, key=lambda a: a["core_pct"])
        matches = lo["ethnicity"] == worst
        n_match += int(matches)
        lineups.append(
            f"  <li><b>{MODEL_LABELS[m]}</b>: highest FMR = <b>{worst}</b> "
            f"({w['core_pct']:.1f}% core); lowest core attention = "
            f"<b>{lo['ethnicity']}</b> ({lo['core_pct']:.1f}%) &rarr; "
            + ("<b>lines up</b>." if matches else "does <b>not</b> line up.")
            + "</li>"
        )
    if models and n_match == len(models):
        verdict = (
            "For all three models the worst-FMR group is also the group with the "
            "least attention to the identity centre. That is a correlation worth "
            "reporting, but it is still not proof of cause."
        )
    elif n_match == 0:
        verdict = (
            "For none of the three models does the worst-FMR group have the "
            "lowest core attention, so the attention map does not explain the "
            "false-match gaps."
        )
    else:
        verdict = (
            f"Only <b>{n_match} of {len(models)}</b> models show the worst-FMR "
            "group also having the lowest core attention. The pattern is mixed, "
            "so attention does not consistently explain the false-match gaps."
        )
    total_blanks = sum(
        a["n_photos"] - a["n_valid_heatmaps"]
        for rows in all_agg.values()
        for a in rows
        if a["ethnicity"] in eths
    )
    blank_note = (
        f"All {sum(a['n_photos'] for rows in all_agg.values() for a in rows if a['ethnicity'] in eths)} "
        "heatmaps are non-blank."
        if total_blanks == 0
        else f"{total_blanks} blank heatmaps are excluded from the averages."
    )

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>What each model focuses on, by ethnicity</title>
<style>
 body {{ font-family: system-ui, Segoe UI, Arial; max-width: 960px; margin: 24px auto; padding: 0 16px; color:#222 }}
 h1 {{ font-size:22px }} h2 {{ font-size:18px; border-bottom:1px solid #eee; padding-bottom:4px }}
 h3 {{ font-size:16px; margin-bottom:2px; margin-top:20px }}
 p {{ font-size:14px; line-height:1.55 }}
 .note {{ background:#f6f8fa; border-left:4px solid #378ADD; padding:10px 14px; font-size:14px }}
 table {{ border-collapse:collapse; font-size:13px; margin:10px 0 18px 0 }}
 td, th {{ border:1px solid #ddd; padding:7px 10px }}
</style></head>
<body>
<h1>What each model looks at, ethnicity by ethnicity</h1>
<p class="note"><b>Plain version.</b> Every one of the 150 aligned photos of all
50 participants gets a heatmap. We then ask: of the model's total attention,
what share lands on the <b>core</b> (eyes, nose, mouth), the <b>cheeks</b>, and
the <b>rest of the frame</b> (hair, hat, forehead, jaw edge, background)? The table
below averages those shares by ethnicity. Numbers are computed over all photos,
not a sample.</p>

<h2>The numbers</h2>
{matrix}

<h2>Ethnicity by ethnicity: what each model focuses on</h2>
<p style="font-size:13px;color:#555">Each section below is one of the five ethnic
groups. The table inside it tells you, for all three models, where the attention
goes for the people in <i>that</i> group.</p>
{chr(10).join(eth_sections)}

<h2>Compact model-by-model summary</h2>
<ul style="font-size:14px;line-height:1.7">
{chr(10).join(model_summary)}
</ul>

<h2>Does the attention pattern explain the bias?</h2>
<p><b>{verdict}</b> The fairness test found that <b>Madheshi</b> had the highest
false-match rate in ArcFace (27/405 = 6.7%) and AdaFace (26/405 = 6.4%).
<b>{FMR_NEAR_TIE_NOTE}</b> If "less attention to the identity-bearing centre"
were the cause, the worst group should also have the lowest core attention in
each model. Here is that check, computed from the numbers above:</p>
<ul style="font-size:14px;line-height:1.7">
{chr(10).join(lineups)}
</ul>
<p><b>Read the EdgeFace row with care.</b> Because its top two groups differ by a
single pair, swapping them would change the "lines up / does not line up" verdict.
That check is only meaningful for ArcFace and AdaFace, where the winner is clear.</p>
<p>Grad-CAM attention should therefore be reported as a <i>description</i> of
where the models look, not as proof of why the false-match gaps happen.</p>

<p>Keep the <b>occlusion sensitivity</b> result as the causal XAI evidence:
physically covering the eyes hurts the match score most in all three models
(eyes &gt; nose &gt; mouth &gt; cheeks). Grad-CAM is a noisier, post-hoc picture,
and its "rest of frame" bucket includes the face-versus-background boundary where
gradients are naturally large.</p>

<h2>Important caveats</h2>
<ul style="font-size:14px;line-height:1.6">
 <li><b>EdgeFace is a CNN+transformer hybrid whose final conv is only 3&times;3.</b>
     We therefore target a <b>7&times;7</b> stage - the same resolution as ArcFace
     and AdaFace. The <i>deepest</i> 7&times;7 conv was rejected: standard Grad-CAM
     ends with a ReLU, and for 2 of the 150 photos (P028 Front, P042 Front) its
     weighted activations were negative in every spatial cell, so the ReLU wiped
     the whole map to zero. We validate candidate layers against all 150 crops and
     use the deepest one that is non-blank on every photo. {blank_note}
     Its attention is still more diffuse than ArcFace's.</li>
 <li><b>The EdgeFace FMR ranking is a near-tie, not a clear finding.</b>
     Newar 16/405 (3.95%, CI 2.27-6.34%) vs Madheshi 15/405 (3.70%, CI 2.09-6.04%):
     one false match apart with heavily overlapping confidence intervals. By contrast
     ArcFace (27 vs 23) and AdaFace (26 vs 15) have clear Madheshi winners. Any sentence
     built on "which group is worst in EdgeFace" must carry this caveat.</li>
 <li><b>Each ethnicity has exactly 30 photos (10 participants &times; 3 angles)</b>,
     so all five groups are equally sized here. Group averages are descriptive, with no
     significance test attached.</li>
 <li><b>Grad-CAM explains where, not why.</b> It cannot tell us what the model saw
     during training; that would need the training data, which we do not have.</li>
</ul>
<p style="font-size:13px;color:#666">Source data:
<code>&lt;model&gt;_gradcam/attention_all.csv</code> and
<code>&lt;model&gt;_gradcam/attention_by_ethnicity.csv</code>.</p>
</body></html>
"""
    out_path.write_text(html, encoding="utf-8")
    print(f"  wrote {out_path.name}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    args = parser.parse_args()

    eligible = load_eligible()
    demo = load_participants()
    print(f"Loaded {len(eligible)} eligible crops for {len(demo)} participants.", flush=True)

    all_agg = {}
    for name in args.models:
        if name not in MODELS:
            print(f"  ! unknown model {name}, skipping", flush=True)
            continue
        all_agg[name] = run_model(name, eligible, demo)

    write_report(all_agg, PROJECT_ROOT / "GRADCAM_ETHNICITY_REPORT.html")
    print(f"\nDone. Per-model folders at {PROJECT_ROOT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
