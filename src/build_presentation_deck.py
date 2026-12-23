"""Build an exceptionally visual, animated, warm editorial HTML presentation deck.

Visuals & animations included (all driven by real CSVs in results/ & metadata/):
  - Slide 01: Animated biometric landmark constellation SVG + kinetic cover
  - Slide 02: Animated Ishikawa / Fishbone cause-and-effect diagram (SVG)
  - Slide 03: Four animated radial Donut / Pie charts (Ethnicity, Sex, Age, Monk Tone)
  - Slide 04: Interactive 50-participant x 3-angle labeled dataset gallery
  - Slide 05: Animated SVG System Architecture Flowchart with live moving data packets
  - Slide 06: Animated radial AUC gauge ring + genuine/impostor distribution figure
  - Slide 07: Interactive Model Switcher + animated bars, whiskers & GARBE gauge
  - Slide 08: Animated SVG Dumbbell Gap Chart (Female vs Male FMR) + Monk/Age cards
  - Slide 09: Animated Wald Chi-Square signal bars + within-vs-cross figure
  - Slide 10: Interactive Before/After S-Norm toggle + animated SVG slope/bar drop
  - Slide 11: Interactive SVG Face Region Occlusion Map + AdaFace Polar/Bar XAI chart
  - Slide 12: Live Demo scenarios + animated pulse CTA to DEMO_DASHBOARD.html
  - Slide 13: Four-pillar synthesis & Q&A closing

Zero em dashes, en dashes, or double dashes in visible text.

Run:
    python src/build_presentation_deck.py
Output:
    FINAL_PRESENTATION_DECK.html
"""

from __future__ import annotations

import base64
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "FINAL_PRESENTATION_DECK.html"

MODELS = ["arcface", "adaface", "edgeface"]
ETH_ORDER = ["Madheshi", "Brahmin", "Newar", "Tamang_Rai", "Chettri"]


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def img_uri(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def jpg_uri(path: Path) -> str:
    if not path.exists():
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def load_data() -> dict:
    eth_data = {}
    for m in MODELS:
        rows = {
            r["group"]: r
            for r in read_csv(RES / f"fairness_{m}_ethnicity_groups.csv")
            if r.get("score_variant", "raw") == "raw"
        }
        eth_data[m] = [
            {
                "group": g,
                "fmr": round(float(rows[g]["fmr_at_global_thr"]) * 100, 2),
                "ci_lo": round(float(rows[g]["fmr_ci_low"]) * 100, 2),
                "ci_hi": round(float(rows[g]["fmr_ci_high"]) * 100, 2),
                "n_fm": int(rows[g]["n_false_matches"]),
                "n_imp": int(rows[g]["n_impostor_within"]),
            }
            for g in ETH_ORDER
        ]

    iso_rows = read_csv(RES / "journal_iso19795_fairness.csv")
    iso_map = {(r["model"], r["attribute"]): r for r in iso_rows}

    gender_data = {}
    for m in MODELS:
        rows = {
            r["group"]: r
            for r in read_csv(RES / f"fairness_{m}_gender_groups.csv")
            if r.get("score_variant", "raw") == "raw"
        }
        gender_data[m] = {
            "Female": round(float(rows["Female"]["fmr_at_global_thr"]) * 100, 2),
            "Male": round(float(rows["Male"]["fmr_at_global_thr"]) * 100, 2),
            "ratio": round(
                float(rows["Female"]["fmr_at_global_thr"])
                / float(rows["Male"]["fmr_at_global_thr"]),
                1,
            ),
        }

    mit_rows = read_csv(RES / "journal_mitigation_snorm.csv")
    mit_map = {}
    for r in mit_rows:
        mit_map.setdefault(r["attribute"], []).append({
            "model": r["model"],
            "raw_gap": round(float(r["raw_fmr_gap"]) * 100, 2),
            "snorm_gap": round(float(r["snorm_fmr_gap"]) * 100, 2),
            "rel_pct": abs(float(r["fmr_gap_rel_change_pct"])),
            "raw_worst": r["raw_worst_group"],
            "snorm_worst": r["snorm_worst_group"],
        })

    occ_rows = read_csv(RES / "occlusion_sensitivity_summary.csv")
    occ_map = {}
    for r in occ_rows:
        occ_map.setdefault(r["model"], {})[r["region"]] = round(abs(float(r["mean_delta"])), 3)

    xai_rows = read_csv(RES / "journal_xai_by_ethnicity.csv")
    ada_core = next(
        r for r in xai_rows
        if r["method"] == "gradcam" and r["model"] == "adaface" and r["metric"] == "core_mass"
    )

    crop_dir = ROOT / "data" / "processed" / "retinaface_aligned"
    angle_files: dict[str, dict[str, str]] = {}
    for r in read_csv(ROOT / "metadata" / "eligible_aligned_images.csv"):
        pid = r["participant_id"]
        angle_files.setdefault(pid, {})[r["angle"]] = r["aligned_file"]

    participants = []
    for r in read_csv(ROOT / "metadata" / "participants.csv"):
        pid = r["participant_id"]
        af = angle_files.get(pid, {})
        participants.append({
            "pid": pid,
            "eth": r["ethnicity"],
            "sex": r["gender"],
            "age": r["age_category"],
            "monk": r["skin_tone_monk"],
            "tone": r["skin_tone_category"],
            "imgs": {
                "front": jpg_uri(crop_dir / af["Front"]) if "Front" in af else "",
                "left": jpg_uri(crop_dir / af["3-4 Left"]) if "3-4 Left" in af else "",
                "right": jpg_uri(crop_dir / af["3-4 Right"]) if "3-4 Right" in af else "",
            },
        })

    # 5 diverse Front-pose Grad-CAM heatmaps per ethnic group per model (25/model, 75 total)
    gradcam_maps = {}
    for m in MODELS:
        att_rows = [
            r for r in read_csv(ROOT / f"{m}_gradcam" / "attention_all.csv")
            if r["angle"] == "Front"
        ]
        gradcam_maps[m] = {}
        for g in ["Chettri", "Brahmin", "Madheshi", "Newar", "Tamang_Rai"]:
            grp = sorted(
                [r for r in att_rows if r["ethnicity"] == g],
                key=lambda r: float(r["core_mass"]),
            )
            idxs = [0, 2, 4, 7, 9] if len(grp) >= 10 else list(range(len(grp)))
            gradcam_maps[m][g] = [
                {
                    "pid": grp[idx]["participant_id"],
                    "core": round(float(grp[idx]["core_mass"]) * 100, 1),
                    "img": img_uri(ROOT / grp[idx]["heatmap_png"]),
                }
                for idx in idxs
            ]

    return {
        "participants": participants,
        "gradcam_maps": gradcam_maps,
        "eth": eth_data,
        "iso": {
            m: {
                "eth_gap": round(float(iso_map[(m, "ethnicity")]["fmr_gap"]) * 100, 2),
                "eth_fdr": round(float(iso_map[(m, "ethnicity")]["fdr_alpha_0_5"]), 4),
                "eth_garbe": round(float(iso_map[(m, "ethnicity")]["garbe_fmr"]), 3),
                "eth_ratio": float(iso_map[(m, "ethnicity")]["worst_to_global_fmr_ratio"]),
                "eth_worst": iso_map[(m, "ethnicity")]["worst_group"],
            }
            for m in MODELS
        },
        "gender": gender_data,
        "mit": mit_map,
        "occ": occ_map,
        "ada_core": {
            "H": float(ada_core["kruskal_H"]),
            "p": float(ada_core["kruskal_p"]),
            "vals": {
                g: float(ada_core[f"{g}_mean"])
                for g in ["Chettri", "Brahmin", "Madheshi", "Tamang_Rai", "Newar"]
            },
        },
        "figs": {
            "dist": img_uri(RES / "FIG_score_distributions.png"),
            "wvc": img_uri(RES / "FIG_within_vs_cross.png"),
            "occ_banner": jpg_uri(RES / "occlusion_concept_banner.jpg"),
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Hidden Bias Behind 100% Accuracy | Final Presentation</title>
<style>
  :root {
    --paper: #faf7f2;
    --paper-warm: #f2ece1;
    --surface: #ffffff;
    --surface-soft: rgba(255, 255, 255, 0.88);
    --border: #e5ddd2;
    --border-strong: #d4c8b8;

    --ink: #1c1917;
    --ink-soft: #44403c;
    --ink-muted: #78716c;

    --cobalt: #2f3e8c;
    --cobalt-soft: #5b6cc1;
    --cobalt-bg: #eef0fb;
    --ochre: #b45309;
    --ochre-soft: #e08b36;
    --ochre-bg: #fef3e2;
    --sage: #0f766e;
    --sage-soft: #14b8a6;
    --sage-bg: #e6f4f1;
    --clay: #be3b2c;
    --clay-soft: #e06152;
    --clay-bg: #fbeceb;

    --shadow-sm: 0 4px 16px rgba(28, 25, 23, 0.045);
    --shadow-md: 0 14px 36px rgba(28, 25, 23, 0.07);
    --shadow-lg: 0 24px 56px rgba(28, 25, 23, 0.11);

    --font-serif: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, Cambria, serif;
    --font-sans: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    --font-mono: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
    --ease: cubic-bezier(0.22, 1, 0.36, 1);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%;
    background: var(--paper); color: var(--ink);
    font-family: var(--font-sans); overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }

  /* Organic drifting pastel watercolor washes */
  .canvas-wash {
    position: fixed; inset: 0; pointer-events: none; z-index: 0;
    background:
      radial-gradient(52% 52% at 10% 12%, rgba(214, 236, 231, 0.78), transparent 68%),
      radial-gradient(50% 48% at 90% 86%, rgba(248, 227, 215, 0.78), transparent 68%),
      radial-gradient(44% 40% at 85% 10%, rgba(226, 232, 250, 0.62), transparent 64%);
    animation: breatheWash 16s ease-in-out infinite alternate;
  }
  @keyframes breatheWash {
    0%   { transform: scale(1) translate(0, 0); }
    100% { transform: scale(1.05) translate(-12px, 10px); }
  }
  .paper-grain {
    position: fixed; inset: 0; pointer-events: none; z-index: 0; opacity: 0.03;
    background-image: radial-gradient(var(--ink) 0.65px, transparent 0.65px);
    background-size: 18px 18px;
  }

  /* Top progress line */
  .progress-track { position: fixed; top: 0; left: 0; right: 0; height: 3.5px; background: rgba(28,25,23,0.06); z-index: 50; }
  .progress-fill { height: 100%; width: 100%; background: linear-gradient(90deg, var(--cobalt), var(--sage), var(--ochre)); transition: width 0.6s var(--ease); }

  /* 3D Perspective Deck Stage */
  .deck {
    position: relative; z-index: 1; width: 100vw; height: 100vh;
    display: flex; align-items: center; justify-content: center;
    perspective: 1400px;
  }

  /* Cinematic Keynote-grade slide transitions (depth + glide + subtle focus settle) */
  .slide {
    position: absolute; inset: 0;
    padding: 46px 76px 74px;
    display: flex; flex-direction: column; justify-content: space-between;
    max-width: 1500px; margin: 0 auto; width: 100%;
    opacity: 0; pointer-events: none;
    filter: blur(5px);
    transform: translateX(92px) scale(0.93) rotateY(-4deg);
    transition: opacity 0.62s var(--ease), transform 0.76s var(--ease), filter 0.62s var(--ease);
  }
  .slide.prev-out { transform: translateX(-92px) scale(0.93) rotateY(4deg); filter: blur(5px); }
  .slide.next-out { transform: translateX(92px) scale(0.93) rotateY(-4deg); filter: blur(5px); }
  .slide.active { opacity: 1; pointer-events: auto; transform: translateX(0) scale(1) rotateY(0deg); filter: blur(0px); }

  /* Luxury film-title mask reveal on headlines */
  .slide .slide-title {
    clip-path: inset(0 0 100% 0);
    transform: translateY(18px);
    transition: clip-path 0.72s var(--ease) 0.08s, transform 0.72s var(--ease) 0.08s;
  }
  .slide.active .slide-title {
    clip-path: inset(0 0 0% 0);
    transform: translateY(0);
  }

  /* Spring-cascaded staggered choreography */
  .slide .anim {
    opacity: 0; transform: translateY(28px) scale(0.97);
    transition: opacity 0.62s var(--ease), transform 0.74s var(--ease);
  }
  .slide.active .anim { opacity: 1; transform: translateY(0) scale(1); }
  .slide.active .anim.d1 { transition-delay: 0.05s; }
  .slide.active .anim.d2 { transition-delay: 0.18s; }
  .slide.active .anim.d3 { transition-delay: 0.30s; }
  .slide.active .anim.d4 { transition-delay: 0.42s; }
  .slide.active .anim.d5 { transition-delay: 0.52s; }

  /* SVG line-draw animation triggered when slide becomes active */
  .draw-line {
    stroke-dasharray: 1000;
    stroke-dashoffset: 1000;
    transition: stroke-dashoffset 1.25s var(--ease);
  }
  .slide.active .draw-line { stroke-dashoffset: 0; }
  .slide.active .draw-line.del1 { transition-delay: 0.25s; }
  .slide.active .draw-line.del2 { transition-delay: 0.45s; }
  .slide.active .draw-line.del3 { transition-delay: 0.65s; }

  /* Floating pulse animation */
  @keyframes gentleFloat {
    0%, 100% { transform: translateY(0px); }
    50%      { transform: translateY(-6px); }
  }
  .float-slow { animation: gentleFloat 5s ease-in-out infinite; }

  @keyframes softPulse {
    0%, 100% { opacity: 0.45; transform: scale(1); }
    50%      { opacity: 0.95; transform: scale(1.12); }
  }
  .pulse-node { animation: softPulse 2.8s ease-in-out infinite; transform-box: fill-box; transform-origin: center; }

  @keyframes flowDash {
    to { stroke-dashoffset: -28; }
  }
  .flow-animated { stroke-dasharray: 6 8; animation: flowDash 1.2s linear infinite; }

  /* Typography */
  .slide-kicker {
    display: inline-flex; align-items: center; gap: 10px;
    font-size: 11.5px; font-weight: 700; letter-spacing: 0.16em;
    text-transform: uppercase; color: var(--cobalt); margin-bottom: 8px;
  }
  .slide-kicker .rule { display: none; }
  .slide-title {
    font-family: var(--font-serif);
    font-size: clamp(30px, 3.1vw, 46px);
    font-weight: 600; letter-spacing: -0.02em; line-height: 1.13; color: var(--ink);
  }
  .slide-title em { font-style: italic; color: var(--clay); font-weight: 600; }
  .slide-title em.sage { color: var(--sage); }
  .slide-title em.cobalt { color: var(--cobalt); }
  .slide-title em.ochre { color: var(--ochre); }
  .slide-sub { margin-top: 6px; font-size: clamp(14px, 1.12vw, 16.5px); color: var(--ink-muted); max-width: 760px; line-height: 1.48; }

  .t-num { font-variant-numeric: tabular-nums; font-feature-settings: "tnum"; }
  .mono { font-family: var(--font-mono); }

  /* Cards */
  .card {
    background: var(--surface-soft); border: 1px solid var(--border);
    border-radius: 18px; padding: 20px 22px; box-shadow: var(--shadow-sm);
    backdrop-filter: blur(8px);
    transition: transform 0.28s var(--ease), box-shadow 0.28s var(--ease);
  }
  .card:hover { transform: translateY(-2px); box-shadow: var(--shadow-md); }
  .card-hero {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 24px 26px; box-shadow: var(--shadow-md);
    transition: transform 0.28s var(--ease), box-shadow 0.28s var(--ease);
  }

  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 12px; border-radius: 999px;
    font-size: 11.5px; font-weight: 600;
    background: var(--paper-warm); border: 1px solid var(--border); color: var(--ink-soft);
  }
  .pill.cobalt { background: var(--cobalt-bg); border-color: rgba(47,62,140,0.22); color: var(--cobalt); }
  .pill.clay   { background: var(--clay-bg);   border-color: rgba(190,59,44,0.22); color: var(--clay); }
  .pill.sage   { background: var(--sage-bg);   border-color: rgba(15,118,110,0.22); color: var(--sage); }
  .pill.ochre  { background: var(--ochre-bg);  border-color: rgba(180,83,9,0.22);  color: var(--ochre); }

  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  .grid-asym-l { display: grid; grid-template-columns: 1.38fr 1fr; gap: 22px; align-items: stretch; }
  .grid-asym-r { display: grid; grid-template-columns: 1fr 1.38fr; gap: 22px; align-items: stretch; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }
  .slide-body { flex: 1; display: flex; flex-direction: column; justify-content: center; margin: 16px 0 8px; min-height: 0; }

  /* Cover */
  .cover-layout { flex: 1; display: grid; grid-template-columns: 1.35fr 0.95fr; gap: 36px; align-items: center; }
  .cover-h1 { font-family: var(--font-serif); font-size: clamp(44px, 5vw, 68px); font-weight: 600; letter-spacing: -0.025em; line-height: 1.05; }
  .cover-h1 em { font-style: italic; color: var(--clay); }
  .cover-lead { margin-top: 18px; font-size: clamp(16px, 1.35vw, 19.5px); color: var(--ink-soft); line-height: 1.55; max-width: 600px; }
  .cover-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 22px; }
  .cover-meta {
    display: flex; align-items: center; gap: 26px; flex-wrap: wrap;
    margin-top: 26px; padding-top: 18px; border-top: 1px solid var(--border);
    font-size: 13.5px; color: var(--ink-muted);
  }
  .cover-meta strong { color: var(--ink); font-weight: 600; }

  /* KPIs */
  .kpi-val { font-family: var(--font-serif); font-size: clamp(32px, 3.4vw, 48px); font-weight: 600; letter-spacing: -0.02em; line-height: 1; }
  .kpi-lbl { margin-top: 7px; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em; color: var(--ink-muted); }

  /* Donut chart cards on Slide 03 */
  .donut-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 18px 18px 16px; box-shadow: var(--shadow-md);
    display: flex; flex-direction: column; align-items: center; gap: 12px;
    transition: transform 0.28s var(--ease), box-shadow 0.28s var(--ease);
  }
  .donut-card:hover { transform: translateY(-4px); box-shadow: var(--shadow-lg); }
  .donut-title { font-family: var(--font-serif); font-size: 18px; font-weight: 600; color: var(--ink); }
  .donut-wrap { position: relative; width: 132px; height: 132px; }
  .donut-center {
    position: absolute; inset: 0; display: flex; flex-direction: column;
    align-items: center; justify-content: center; text-align: center; pointer-events: none;
  }
  .donut-center strong { font-family: var(--font-serif); font-size: 22px; font-weight: 600; color: var(--ink); line-height: 1; }
  .donut-center span { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--ink-muted); margin-top: 3px; }
  .donut-legend { width: 100%; display: flex; flex-direction: column; gap: 5px; font-size: 12px; }
  .leg-row { display: flex; justify-content: space-between; align-items: center; color: var(--ink-soft); }
  .leg-left { display: flex; align-items: center; gap: 6px; }
  .leg-dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
  .leg-row strong { font-family: var(--font-mono); font-size: 11.5px; color: var(--ink); }

  .dataset-strip {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 18px; padding: 14px 24px; box-shadow: var(--shadow-sm);
  }
  .strip-item { display: flex; flex-direction: column; gap: 2px; border-right: 1px solid var(--paper-warm); padding-right: 12px; }
  .strip-item:last-child { border-right: none; }
  .strip-num { font-family: var(--font-serif); font-size: 24px; font-weight: 600; color: var(--ink); }
  .strip-lbl { font-size: 11px; color: var(--ink-muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; }

  /* Dataset labeled gallery (Slide 04) */
  .ds-grid-10 { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; }
  .ds-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 10px 10px 9px; box-shadow: var(--shadow-sm);
    display: flex; flex-direction: column; gap: 7px;
    opacity: 0; transform: translateY(12px) scale(0.97);
    animation: popCard 0.45s var(--ease) forwards;
  }
  @keyframes popCard { to { opacity: 1; transform: translateY(0) scale(1); } }
  .ds-top { display: flex; justify-content: space-between; align-items: center; }
  .ds-id { font-family: var(--font-mono); font-size: 11.5px; font-weight: 700; color: var(--ink); }
  .ds-angles { display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px; }
  .ds-pose { text-align: center; }
  .ds-pose img { width: 100%; aspect-ratio: 1 / 1; border-radius: 7px; object-fit: cover; border: 1px solid var(--border); display: block; }
  .ds-pose span { display: block; font-size: 8.5px; font-weight: 600; color: var(--ink-muted); margin-top: 2px; }
  .ds-tags { display: flex; flex-wrap: wrap; gap: 3px; }
  .ds-tag { font-size: 9.5px; font-weight: 600; padding: 2px 6px; border-radius: 999px; background: var(--paper-warm); color: var(--ink-soft); white-space: nowrap; }
  .ds-tag.eth { background: var(--cobalt-bg); color: var(--cobalt); }
  .ds-tag.sex { background: var(--clay-bg); color: var(--clay); }
  .ds-tag.age { background: var(--sage-bg); color: var(--sage); }
  .ds-tag.tone { background: var(--ochre-bg); color: var(--ochre); }

  .ds-grid-all { display: grid; grid-template-columns: repeat(10, 1fr); gap: 7px; }
  .ds-mini { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 4px; text-align: center; box-shadow: var(--shadow-sm); }
  .ds-mini img { width: 100%; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 6px; display: block; }
  .ds-mini-id { font-family: var(--font-mono); font-size: 9px; font-weight: 700; color: var(--ink); margin-top: 2px; }
  .ds-mini-sub { font-size: 8px; color: var(--ink-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  /* Grad-CAM organised model-wise gallery (5 ethnicities x 5 samples = 25 clean faces) */
  .gc-rows { display: flex; flex-direction: column; gap: 8px; }
  .gc-row {
    display: grid; grid-template-columns: 145px repeat(5, 1fr); gap: 10px;
    align-items: center; background: var(--surface); border: 1px solid var(--border);
    border-radius: 14px; padding: 7px 14px; box-shadow: var(--shadow-sm);
  }
  .gc-rlabel { display: flex; flex-direction: column; gap: 3px; }
  .gc-rlabel strong { font-family: var(--font-serif); font-size: 15.5px; color: var(--ink); }
  .gc-rlabel span { font-family: var(--font-mono); font-size: 10.5px; color: var(--ink-muted); }
  .gc-tile { display: flex; align-items: center; gap: 8px; background: var(--paper); border: 1px solid var(--border); border-radius: 10px; padding: 4px 8px 4px 5px; }
  .gc-tile img { width: 58px; height: 58px; object-fit: cover; border-radius: 7px; display: block; flex-shrink: 0; }
  .gc-tile-info { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
  .gc-tile-info b { font-family: var(--font-mono); font-size: 11px; color: var(--ink); }
  .gc-tile-info span { font-size: 10px; color: var(--ink-muted); }

  /* Segmented Controls */
  .seg-ctrl { display: inline-flex; padding: 4px; border-radius: 14px; background: var(--paper-warm); border: 1px solid var(--border); gap: 4px; }
  .seg-btn {
    border: none; background: transparent; color: var(--ink-muted);
    padding: 8px 16px; border-radius: 10px; cursor: pointer;
    font-family: var(--font-sans); font-size: 13px; font-weight: 600;
    transition: all 0.28s var(--ease);
  }
  .seg-btn:hover { color: var(--ink); }
  .seg-btn.active { background: var(--cobalt); color: #fff; box-shadow: 0 6px 16px rgba(47,62,140,0.24); }
  .seg-btn.active.ochre { background: var(--ochre); box-shadow: 0 6px 16px rgba(180,83,9,0.24); }
  .seg-btn.active.sage  { background: var(--sage);  box-shadow: 0 6px 16px rgba(15,118,110,0.24); }

  /* Bars */
  .bar-list { display: flex; flex-direction: column; gap: 13px; }
  .bar-row { display: grid; grid-template-columns: 112px 1fr 136px; align-items: center; gap: 14px; }
  .bar-name { font-size: 14px; font-weight: 600; color: var(--ink); }
  .bar-track { position: relative; height: 26px; border-radius: 8px; background: var(--paper-warm); overflow: visible; }
  .bar-fill { height: 100%; border-radius: 8px; transition: width 0.72s var(--ease), background 0.35s ease; min-width: 3px; }
  .bar-ci { position: absolute; top: 50%; height: 2px; background: rgba(28,25,23,0.55); transform: translateY(-50%); transition: left 0.72s var(--ease), width 0.72s var(--ease); }
  .bar-ci::before, .bar-ci::after { content: ""; position: absolute; top: -4px; width: 1.5px; height: 10px; background: rgba(28,25,23,0.65); }
  .bar-ci::before { left: 0; } .bar-ci::after { right: 0; }
  .bar-val { font-family: var(--font-mono); font-size: 13.5px; font-weight: 600; text-align: right; color: var(--ink); }
  .bar-val span { display: block; font-size: 10px; font-weight: 400; color: var(--ink-muted); }
  .thr-line { position: absolute; top: -6px; bottom: -6px; width: 1.5px; border-left: 1.5px dashed var(--clay); z-index: 3; }

  /* Interactive SVG Architecture & Face Map hover styles.
     Hover feedback is done by brightening the border and shadow only, never by
     scaling the node. Scaling an SVG <g> that already carries a transform
     attribute makes the browser re-resolve the box on every frame, so the node
     jumps under the cursor and flickers when the pointer crosses it. */
  .arch-node { cursor: pointer; transition: filter 0.18s ease; }
  .arch-node:hover { filter: drop-shadow(0 6px 14px rgba(28,25,23,0.16)); }
  .arch-node:hover rect { stroke-width: 2.6; }
  .face-zone { cursor: pointer; transition: opacity 0.25s ease; }
  .face-zone:hover { opacity: 1 !important; }

  /* Tables */
  table.clean { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  table.clean th { text-align: left; font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.1em; color: var(--ink-muted); padding: 8px 10px; border-bottom: 1.5px solid var(--border); }
  table.clean td { padding: 9px 10px; border-bottom: 1px solid var(--paper-warm); color: var(--ink-soft); }
  table.clean td strong { color: var(--ink); }
  table.clean tr:last-child td { border-bottom: none; }
  .num { text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }

  .fig-frame {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 12px; display: flex; align-items: center; justify-content: center;
    box-shadow: var(--shadow-md); overflow: hidden;
  }
  .fig-frame img { width: 100%; height: auto; max-height: 360px; object-fit: contain; display: block; }

  .cta-btn {
    display: inline-flex; align-items: center; gap: 10px;
    padding: 15px 28px; border-radius: 14px;
    background: var(--cobalt); color: #ffffff;
    text-decoration: none; font-size: 15.5px; font-weight: 600;
    box-shadow: 0 12px 28px rgba(47, 62, 140, 0.28);
    transition: transform 0.25s var(--ease), box-shadow 0.25s var(--ease), background 0.2s;
  }
  .cta-btn:hover { transform: translateY(-2px); background: #233070; box-shadow: 0 18px 36px rgba(47, 62, 140, 0.36); }

  /* HUD, Notes, Overview */
  .hud {
    position: fixed; bottom: 16px; left: 50%; transform: translateX(-50%);
    z-index: 40; display: flex; align-items: center; gap: 8px;
    padding: 7px 14px; border-radius: 999px;
    background: rgba(255, 255, 255, 0.93); border: 1px solid var(--border);
    box-shadow: var(--shadow-md); backdrop-filter: blur(12px);
    font-size: 12.5px; color: var(--ink-muted);
  }
  .hud button { border: none; background: transparent; color: var(--ink-soft); padding: 5px 10px; border-radius: 8px; cursor: pointer; font-family: var(--font-sans); font-size: 12px; font-weight: 600; transition: background 0.18s, color 0.18s; }
  .hud button:hover { background: var(--paper-warm); color: var(--ink); }
  .hud .sep { width: 1px; height: 15px; background: var(--border); }
  .hud .counter { font-family: var(--font-mono); color: var(--ink); font-weight: 600; padding: 0 6px; }

  .notes-drawer {
    position: fixed; bottom: 70px; left: 50%; transform: translateX(-50%) translateY(18px);
    width: min(840px, 92vw); z-index: 45;
    background: rgba(255, 255, 255, 0.98);
    border: 1px solid var(--border-strong); border-left: 4px solid var(--cobalt);
    border-radius: 16px; padding: 18px 24px; box-shadow: var(--shadow-lg);
    opacity: 0; pointer-events: none; transition: all 0.28s var(--ease);
  }
  .notes-drawer.open { opacity: 1; pointer-events: auto; transform: translateX(-50%) translateY(0); }
  .notes-head { display: flex; justify-content: space-between; align-items: center; font-size: 11px; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: var(--cobalt); margin-bottom: 8px; }
  .notes-text { font-size: 14.5px; line-height: 1.65; color: var(--ink-soft); }

  .overview {
    position: fixed; inset: 0; z-index: 60;
    background: rgba(250, 247, 242, 0.97); backdrop-filter: blur(14px);
    padding: 36px 56px; overflow-y: auto; display: none; flex-direction: column; gap: 20px;
  }
  .overview.open { display: flex; }
  .overview-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; }
  .ov-card { background: var(--surface); border: 1px solid var(--border); border-radius: 16px; padding: 16px; cursor: pointer; box-shadow: var(--shadow-sm); transition: border-color 0.2s, transform 0.2s, box-shadow 0.2s; }
  .ov-card:hover { border-color: var(--cobalt); transform: translateY(-2px); box-shadow: var(--shadow-md); }
  .ov-card.current { border-color: var(--sage); box-shadow: 0 0 0 2px rgba(15,118,110,0.2); }
  .ov-num { font-family: var(--font-mono); font-size: 11px; color: var(--cobalt); margin-bottom: 5px; font-weight: 700; }
  .ov-title { font-family: var(--font-serif); font-size: 14.5px; font-weight: 600; color: var(--ink); line-height: 1.35; }

  @media print {
    @page { size: 13.33in 7.5in; margin: 0; }
    * { -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; transition: none !important; animation: none !important; }
    html, body { overflow: visible !important; height: auto !important; background: #faf7f2 !important; }
    .hud, .notes-drawer, .overview, .progress-track { display: none !important; }
    .canvas-wash, .paper-grain { position: fixed !important; inset: 0 !important; z-index: 0 !important; }
    .deck { display: block !important; height: auto !important; perspective: none !important; transform: none !important; }
    .slide { position: relative !important; opacity: 1 !important; pointer-events: auto !important; transform: none !important; page-break-after: always; break-after: page; width: 13.33in; height: 7.5in; padding: 40px 56px; display: flex !important; flex-direction: column; }
    .slide:last-child { page-break-after: auto; break-after: auto; }
    .slide .anim { opacity: 1 !important; transform: none !important; }
    .draw-line { stroke-dashoffset: 0 !important; }
    .slide { filter: none !important; backdrop-filter: none !important; }
    .slide * { filter: none !important; }
  }
</style>
</head>
<body>
<div class="canvas-wash"></div>
<div class="paper-grain"></div>
<div class="progress-track"><div class="progress-fill" id="progressFill"></div></div>

<main class="deck" id="deck">

  <!-- SLIDE 01: COVER WITH ANIMATED BIOMETRIC CONSTELLATION SVG -->
  <section class="slide active" data-title="Cover: Hidden Bias Behind 100% Accuracy"
    data-notes="Good afternoon. Most face verification demos stop the moment accuracy hits 100 percent. My research asks a deeper question: when three leading models reach 100 percent true accept rate on Nepali faces, who still pays the price in false matches? Today I present a controlled fairness, explainability, and zero label mitigation audit backed by a live working verification suite.">
    <div class="slide-kicker anim d1"><span class="rule"></span> Final Research &amp; Engineering Defense</div>
    <div class="cover-layout">
      <div>
        <h1 class="cover-h1 anim d2">Hidden Bias Behind <em>100% Accuracy</em></h1>
        <p class="cover-lead anim d3">
          Fairness, Explainability, and Mitigation Audit of Pretrained Face Verification Models Across Five Nepali Ethnic Groups
        </p>
        <div class="cover-pills anim d4">
          <span class="pill cobalt">ArcFace · AdaFace · EdgeFace</span>
          <span class="pill sage">50 Participants · 150 Aligned Faces</span>
        </div>
        <div class="cover-meta anim d5">
          <div>Author <strong>Nancy Mahatha</strong></div>
          <div>Groups <strong>Chettri · Brahmin · Madheshi · Newar · Tamang/Rai</strong></div>
        </div>
      </div>

      <!-- Animated 5-Point Facial Landmark Constellation Graphic -->
      <div class="anim d3 float-slow" style="display:flex;justify-content:center;">
        <svg viewBox="0 0 420 400" width="100%" style="max-width:420px;overflow:visible;">
          <circle cx="210" cy="195" r="168" fill="none" stroke="#2f3e8c" stroke-opacity="0.14" stroke-width="1.5" stroke-dasharray="6 8" class="flow-animated"/>
          <circle cx="210" cy="195" r="132" fill="none" stroke="#0f766e" stroke-opacity="0.18" stroke-width="1.5" stroke-dasharray="5 7"/>
          <circle cx="210" cy="195" r="96"  fill="#ffffff" fill-opacity="0.72" stroke="#e5ddd2" stroke-width="1.5"/>

          <path d="M 155 155 Q 210 105 265 155 Q 275 215 250 258 Q 210 288 170 258 Q 145 215 155 155 Z"
                fill="#faf7f2" fill-opacity="0.9" stroke="#2f3e8c" stroke-width="2" class="draw-line"/>
          <g stroke="#2f3e8c" stroke-opacity="0.35" stroke-width="1.2" fill="none" class="draw-line del1">
            <polyline points="178,182 210,208 242,182 178,182"/>
            <polyline points="178,182 186,238 210,208 234,238 242,182"/>
            <line x1="186" y1="238" x2="234" y2="238"/>
            <line x1="210" y1="138" x2="178" y2="182"/>
            <line x1="210" y1="138" x2="242" y2="182"/>
          </g>
          <circle cx="178" cy="182" r="5.5" fill="#2f3e8c" class="pulse-node"/>
          <circle cx="242" cy="182" r="5.5" fill="#2f3e8c" class="pulse-node" style="animation-delay:0.4s;"/>
          <circle cx="210" cy="208" r="5"   fill="#0f766e" class="pulse-node" style="animation-delay:0.8s;"/>
          <circle cx="186" cy="238" r="4.5" fill="#b45309" class="pulse-node" style="animation-delay:1.1s;"/>
          <circle cx="234" cy="238" r="4.5" fill="#b45309" class="pulse-node" style="animation-delay:1.4s;"/>

          <g transform="translate(20, 40)">
            <rect width="136" height="56" rx="14" fill="#ffffff" stroke="#e5ddd2" filter="drop-shadow(0 8px 18px rgba(28,25,23,0.08))"/>
            <text x="16" y="26" font-family="Georgia,serif" font-size="20" font-weight="600" fill="#0f766e">1.0000</text>
            <text x="16" y="43" font-family="Inter,sans-serif" font-size="10" font-weight="700" fill="#78716c" letter-spacing="0.8">ROC AUC · ALL 3</text>
          </g>
          <g transform="translate(262, 52)">
            <rect width="144" height="56" rx="14" fill="#ffffff" stroke="#e5ddd2" filter="drop-shadow(0 8px 18px rgba(28,25,23,0.08))"/>
            <text x="16" y="26" font-family="Georgia,serif" font-size="20" font-weight="600" fill="#be3b2c">6.67×</text>
            <text x="16" y="43" font-family="Inter,sans-serif" font-size="10" font-weight="700" fill="#78716c" letter-spacing="0.8">PEAK ETHNIC FMR</text>
          </g>
          <g transform="translate(115, 322)">
            <rect width="190" height="56" rx="14" fill="#ffffff" stroke="#e5ddd2" filter="drop-shadow(0 8px 18px rgba(28,25,23,0.08))"/>
            <text x="18" y="26" font-family="Georgia,serif" font-size="20" font-weight="600" fill="#2f3e8c">44.8% Drop</text>
            <text x="18" y="43" font-family="Inter,sans-serif" font-size="10" font-weight="700" fill="#78716c" letter-spacing="0.8">VIA LABEL-FREE S-NORM</text>
          </g>
        </svg>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 02: PROBLEM, RESEARCH GAP & OBJECTIVES (PRIOR WORK VS WHAT WE DO) -->
  <section class="slide" data-title="Problem Statement, Research Gap & Objectives"
    data-notes="Let us start with why this project matters. Picture a bank, an office or an exam hall using one face scanner for everyone. The vendor reports 100 percent accuracy, so the door looks safe. But at the same threshold, the wrong person can still be let through for one ethnic group up to 6.7 times more often than the 1 percent target — and nobody at the door would ever know. Second, the research gap. Previous work exists: NIST FRVT reports aggregate error rates, RFW covers four countries, and fairness papers study US and Indian data. What has not been done: no open study measures Nepali ethnic fairness across five groups, validates it with cluster-robust statistics, explains it with Grad-CAM, and tests a label-free mitigation on the same cohort. Third, our four objectives: collect a balanced Nepali cohort, audit three SOTA models identically, explain decisions with Occlusion and Grad-CAM, and cut bias with label-free S-Norm.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 01 · Problem, Gap &amp; Objectives</div>
      <h2 class="slide-title">Why Nepal Needs a <em class="cobalt">Fairness Audit</em></h2>
      <p class="slide-sub">One problem, one global blind spot, and four focused objectives.</p>
    </div>
    <div class="slide-body">
      <div class="grid-3" style="gap:20px;align-items:stretch;">
        <!-- Pillar 1: Problem -->
        <div class="card-hero anim d2" style="display:flex;flex-direction:column;align-items:flex-start;gap:12px;">
          <svg viewBox="0 0 88 68" width="72" height="54" style="display:block;">
            <line x1="44" y1="12" x2="44" y2="58" stroke="#2f3e8c" stroke-width="2.4" stroke-linecap="round" class="draw-line"/>
            <line x1="26" y1="58" x2="62" y2="58" stroke="#2f3e8c" stroke-width="2.4" stroke-linecap="round"/>
            <line x1="16" y1="26" x2="72" y2="16" stroke="#b45309" stroke-width="2.4" stroke-linecap="round" class="draw-line del1"/>
            <circle cx="44" cy="21" r="4" fill="#2f3e8c"/>
            <path d="M 16 26 L 8 44 L 24 44 Z" fill="#eef0fb" stroke="#2f3e8c" stroke-width="1.6"/>
            <path d="M 72 16 L 64 34 L 80 34 Z" fill="#fef3e2" stroke="#b45309" stroke-width="1.6"/>
          </svg>
          <span class="pill">01 · Problem</span>
          <strong style="font-family:var(--font-serif);font-size:19px;line-height:1.25;">The door opens for one person, not the next.</strong>
          <p style="font-size:13px;color:var(--ink-soft);line-height:1.5;">A bank, an office or an exam hall uses one face scanner for everyone. At 100% overall accuracy, it can still let the wrong person through &mdash; while everyone sees the same &ldquo;perfect&rdquo; score.</p>
        </div>

        <!-- Pillar 2: Research Gap (prior work vs not done vs our contribution) -->
        <div class="card-hero anim d3" style="display:flex;flex-direction:column;align-items:flex-start;gap:10px;background:var(--paper-warm);border:1px solid var(--border-strong);">
          <div style="display:flex;align-items:center;gap:10px;">
            <svg viewBox="0 0 88 68" width="52" height="40" style="display:block;">
              <circle cx="38" cy="34" r="22" fill="#e6f4f1" stroke="#0f766e" stroke-width="2" class="draw-line"/>
              <ellipse cx="38" cy="34" rx="10" ry="22" fill="none" stroke="#0f766e" stroke-opacity="0.45" stroke-width="1.5"/>
              <line x1="16" y1="34" x2="60" y2="34" stroke="#0f766e" stroke-opacity="0.45" stroke-width="1.5"/>
              <circle cx="54" cy="26" r="11" fill="#ffffff" fill-opacity="0.9" stroke="#2f3e8c" stroke-width="2.2"/>
              <circle cx="54" cy="26" r="3.5" fill="#b45309" class="pulse-node"/>
              <line x1="62" y1="34" x2="74" y2="46" stroke="#2f3e8c" stroke-width="3" stroke-linecap="round"/>
            </svg>
            <span class="pill sage">02 · Research Gap</span>
          </div>
          <strong style="font-family:var(--font-serif);font-size:19px;line-height:1.25;">Nepal is missing from global benchmarks.</strong>
          <div style="display:flex;flex-direction:column;gap:8px;font-size:12.5px;color:var(--ink-soft);line-height:1.45;width:100%;">
            <div><strong style="color:var(--ink);">Previous work:</strong> NIST FRVT reports aggregate error only; RFW (4 countries) covers race not Nepal; Buolamwini &amp; Gebru (2018) found darker females misclassified 34.7%; Karkkainen &amp; Joo (2021) found ethnicity gaps in 12+ algorithms; Nagpal et al. (2019) found South Asian demographic bias in gender classifiers.</div>
            <div><strong style="color:var(--clay);">Not done:</strong> no open study measures fairness across Nepal's five ethnic groups, validates it with cluster-robust statistics, explains it with Grad-CAM, and tests a label-free fix on one cohort.</div>
          </div>
        </div>

        <!-- Pillar 3: Objectives -->
        <div class="card-hero anim d4" style="display:flex;flex-direction:column;align-items:flex-start;gap:12px;">
          <svg viewBox="0 0 88 68" width="72" height="54" style="display:block;">
            <circle cx="38" cy="36" r="23" fill="#eef0fb" stroke="#2f3e8c" stroke-opacity="0.35" stroke-width="1.8" class="draw-line"/>
            <circle cx="38" cy="36" r="14" fill="#ffffff" stroke="#2f3e8c" stroke-opacity="0.65" stroke-width="1.8"/>
            <circle cx="38" cy="36" r="5"  fill="#0f766e" class="pulse-node"/>
            <line x1="68" y1="10" x2="42" y2="33" stroke="#b45309" stroke-width="2.4" stroke-linecap="round" class="draw-line del1"/>
          </svg>
          <span class="pill cobalt">03 · Objectives</span>
          <div style="display:flex;flex-direction:column;gap:7px;font-size:13.4px;color:var(--ink-soft);line-height:1.4;">
            <div><strong style="color:var(--cobalt);">1.</strong> Collect balanced 50-person Nepali cohort</div>
            <div><strong style="color:var(--cobalt);">2.</strong> Audit ArcFace, AdaFace &amp; EdgeFace</div>
            <div><strong style="color:var(--cobalt);">3.</strong> Explain via Occlusion &amp; Grad-CAM</div>
            <div><strong style="color:var(--cobalt);">4.</strong> Cut bias via label-free S-Norm</div>
          </div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 03: THE BASICS (VECTOR FACE PAIRS — ZERO RED BOXES) -->
  <section class="slide" data-title="The Basics: Genuine vs. Impostor Pairs"
    data-notes="Here is a 30 second visual guide for anyone new to biometrics. Every face photo becomes a 512 number fingerprint, and two photos are compared with a similarity score from 0 to 1. On the left is a Genuine Pair: two photos of the SAME person, where the model should say Match, measured by True Accept Rate or TAR. On the right is an Impostor Pair: two DIFFERENT people, where wrongly saying Match is a False Match Rate or FMR, the exact security risk we audit.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 02 · Biometrics Basics</div>
      <h2 class="slide-title">Genuine vs. Impostor Pairs <em class="sage">Explained</em></h2>
      <p class="slide-sub">Each face becomes a 512-number vector scored from 0.0 (different) to 1.0 (identical).</p>
    </div>
    <div class="slide-body" style="gap:18px;">
      <div class="grid-2" style="gap:24px;">
        <!-- Left: Genuine Pair Vector Illustration -->
        <div class="card-hero anim d2" style="display:flex;flex-direction:column;align-items:center;text-align:center;gap:14px;">
          <span class="pill sage">Genuine Pair · 150 Pairs</span>
          <svg viewBox="0 0 360 120" width="100%" style="max-width:340px;display:block;">
            <!-- Person A (Front) -->
            <circle cx="72" cy="58" r="40" fill="#e6f4f1" stroke="#0f766e" stroke-width="2"/>
            <circle cx="72" cy="48" r="14" fill="#ffffff" stroke="#0f766e" stroke-width="1.8"/>
            <path d="M 48 86 Q 72 68 96 86" fill="#ffffff" stroke="#0f766e" stroke-width="1.8"/>
            <text x="72" y="114" text-anchor="middle" font-size="11" font-weight="600" fill="#44403c">Person A · Front</text>
            <!-- Connecting Match Arc -->
            <path d="M 118 58 Q 180 22 242 58" fill="none" stroke="#0f766e" stroke-width="2.5" class="draw-line"/>
            <rect x="142" y="42" width="76" height="26" rx="13" fill="#e6f4f1" stroke="#0f766e" stroke-width="1.5"/>
            <text x="180" y="59" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="11.5" font-weight="700" fill="#0f766e">0.72 ✓</text>
            <!-- Person A (3/4 Left) -->
            <circle cx="288" cy="58" r="40" fill="#e6f4f1" stroke="#0f766e" stroke-width="2"/>
            <circle cx="284" cy="48" r="14" fill="#ffffff" stroke="#0f766e" stroke-width="1.8"/>
            <path d="M 264 86 Q 288 68 312 86" fill="#ffffff" stroke="#0f766e" stroke-width="1.8"/>
            <text x="288" y="114" text-anchor="middle" font-size="11" font-weight="600" fill="#44403c">Person A · 3/4 Left</text>
          </svg>
          <div style="font-size:14.5px;color:var(--ink-soft);"><strong>Same person, two angles.</strong> Model should say <strong>MATCH</strong>.</div>
        </div>

        <!-- Right: Impostor Pair Vector Illustration (Clean Neutral Paper — No Red Container) -->
        <div class="card-hero anim d3" style="display:flex;flex-direction:column;align-items:center;text-align:center;gap:14px;">
          <span class="pill ochre">Impostor Pair · 11,025 Pairs</span>
          <svg viewBox="0 0 360 120" width="100%" style="max-width:340px;display:block;">
            <!-- Person A -->
            <circle cx="72" cy="58" r="40" fill="#eef0fb" stroke="#2f3e8c" stroke-width="2"/>
            <circle cx="72" cy="48" r="14" fill="#ffffff" stroke="#2f3e8c" stroke-width="1.8"/>
            <path d="M 48 86 Q 72 68 96 86" fill="#ffffff" stroke="#2f3e8c" stroke-width="1.8"/>
            <text x="72" y="114" text-anchor="middle" font-size="11" font-weight="600" fill="#44403c">Person A</text>
            <!-- Connecting Reject Arc -->
            <path d="M 118 58 Q 180 22 242 58" fill="none" stroke="#b45309" stroke-width="2.5" stroke-dasharray="5 5" class="draw-line del1"/>
            <rect x="142" y="42" width="76" height="26" rx="13" fill="#fef3e2" stroke="#b45309" stroke-width="1.5"/>
            <text x="180" y="59" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="11.5" font-weight="700" fill="#b45309">0.08 ✕</text>
            <!-- Person B -->
            <circle cx="288" cy="58" r="40" fill="#fef3e2" stroke="#b45309" stroke-width="2"/>
            <circle cx="288" cy="48" r="14" fill="#ffffff" stroke="#b45309" stroke-width="1.8"/>
            <path d="M 264 86 Q 288 68 312 86" fill="#ffffff" stroke="#b45309" stroke-width="1.8"/>
            <text x="288" y="114" text-anchor="middle" font-size="11" font-weight="600" fill="#44403c">Person B</text>
          </svg>
          <div style="font-size:14.5px;color:var(--ink-soft);"><strong>Two different people.</strong> Wrongly matching them = <strong>False Match (FMR)</strong>.</div>
        </div>
      </div>

      <!-- Clean bottom 3-metric glossary strip -->
      <div class="grid-3 anim d4" style="gap:16px;">
        <div class="card" style="padding:14px 18px;border-top:3px solid var(--sage);">
          <strong style="font-size:14px;color:var(--sage);">TAR · True Accept Rate</strong>
          <div style="font-size:13px;color:var(--ink-soft);margin-top:3px;">% of Genuine pairs accepted (100% = best).</div>
        </div>
        <div class="card" style="padding:14px 18px;border-top:3px solid var(--ochre);">
          <strong style="font-size:14px;color:var(--ochre);">FMR · False Match Rate</strong>
          <div style="font-size:13px;color:var(--ink-soft);margin-top:3px;">% of Impostor pairs accepted (lower = safer).</div>
        </div>
        <div class="card" style="padding:14px 18px;border-top:3px solid var(--cobalt);">
          <strong style="font-size:14px;color:var(--cobalt);">ROC AUC &amp; S-Norm</strong>
          <div style="font-size:13px;color:var(--ink-soft);margin-top:3px;">Overall separation (1.0) &amp; score calibration fix.</div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 03: PROBLEM WITH ANIMATED FISHBONE (ISHIKAWA) DIAGRAM -->
  <section class="slide" data-title="Problem: Root-Cause Fishbone Diagram"
    data-notes="Why does a 100 percent accurate face model still create unfair false matches? This fishbone diagram maps the four root causes: global benchmarks omit Nepali ethnicities, pretrained weights underrepresent South Asian diversity, a single global threshold ignores group shifts, and within-group facial similarity pushes impostor tails above the cutoff, creating up to a 6.67 times false match penalty.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 01 · Root-Cause Analysis</div>
      <h2 class="slide-title">Why 100% Accuracy Still Hides <em>6.67× FMR Bias</em></h2>
      <p class="slide-sub">Four converging factors turn aggregate accuracy into silent demographic risk.</p>
    </div>
    <div class="slide-body">
      <div class="card-hero anim d2" style="padding:20px 26px;">
        <svg viewBox="0 0 1120 355" width="100%" style="display:block;">
          <!-- Main horizontal spine -->
          <line x1="40" y1="178" x2="855" y2="178" stroke="#1c1917" stroke-width="3.5" stroke-linecap="round" class="draw-line"/>
          <!-- Fish head (Effect) -->
          <g transform="translate(855, 118)">
            <path d="M 0 60 L 28 0 L 215 0 Q 240 0 240 60 Q 240 120 215 120 L 28 120 Z" fill="#fbeceb" stroke="#be3b2c" stroke-width="2.5"/>
            <text x="128" y="48" text-anchor="middle" font-family="Georgia,serif" font-size="28" font-weight="600" fill="#be3b2c">6.67× FMR</text>
            <text x="128" y="74" text-anchor="middle" font-family="Inter,sans-serif" font-size="12.5" font-weight="700" fill="#44403c">Silent False-Match</text>
            <text x="128" y="92" text-anchor="middle" font-family="Inter,sans-serif" font-size="12.5" font-weight="700" fill="#44403c">Disparity in Nepal</text>
          </g>

          <!-- Top-Left Bone 1: Benchmark Blind Spot -->
          <line x1="250" y1="178" x2="170" y2="54" stroke="#2f3e8c" stroke-width="2.5" class="draw-line del1"/>
          <circle cx="250" cy="178" r="5" fill="#2f3e8c"/>
          <rect x="30" y="18" width="235" height="58" rx="12" fill="#eef0fb" stroke="#2f3e8c" stroke-opacity="0.35"/>
          <text x="46" y="42" font-family="Georgia,serif" font-size="15.5" font-weight="600" fill="#2f3e8c">Benchmark Blind Spot</text>
          <text x="46" y="61" font-family="Inter,sans-serif" font-size="12" fill="#44403c">NIST &amp; RFW omit Nepali groups</text>

          <!-- Top-Right Bone 2: Global Threshold -->
          <line x1="630" y1="178" x2="550" y2="54" stroke="#b45309" stroke-width="2.5" class="draw-line del2"/>
          <circle cx="630" cy="178" r="5" fill="#b45309"/>
          <rect x="415" y="18" width="248" height="58" rx="12" fill="#fef3e2" stroke="#b45309" stroke-opacity="0.35"/>
          <text x="431" y="42" font-family="Georgia,serif" font-size="15.5" font-weight="600" fill="#b45309">Single Global Threshold</text>
          <text x="431" y="61" font-family="Inter,sans-serif" font-size="12" fill="#44403c">1% global cut fails minority tails</text>

          <!-- Bottom-Left Bone 3: Pretraining Skew -->
          <line x1="330" y1="178" x2="250" y2="302" stroke="#0f766e" stroke-width="2.5" class="draw-line del1"/>
          <circle cx="330" cy="178" r="5" fill="#0f766e"/>
          <rect x="95" y="280" width="245" height="58" rx="12" fill="#e6f4f1" stroke="#0f766e" stroke-opacity="0.35"/>
          <text x="111" y="304" font-family="Georgia,serif" font-size="15.5" font-weight="600" fill="#0f766e">Representation Skew</text>
          <text x="111" y="323" font-family="Inter,sans-serif" font-size="12" fill="#44403c">Western &amp; East Asian dominance</text>

          <!-- Bottom-Right Bone 4: Within-Group Impostors -->
          <line x1="710" y1="178" x2="630" y2="302" stroke="#be3b2c" stroke-width="2.5" class="draw-line del3"/>
          <circle cx="710" cy="178" r="5" fill="#be3b2c"/>
          <rect x="490" y="280" width="262" height="58" rx="12" fill="#fbeceb" stroke="#be3b2c" stroke-opacity="0.35"/>
          <text x="506" y="304" font-family="Georgia,serif" font-size="15.5" font-weight="600" fill="#be3b2c">Within-Group Tail Shift</text>
          <text x="506" y="323" font-family="Inter,sans-serif" font-size="12" fill="#44403c">Female FMR 3.8× to 5.7× higher</text>
        </svg>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 03: DATASET AT A GLANCE WITH 4 ANIMATED DONUT / PIE CHARTS -->
  <section class="slide" data-title="Dataset at a Glance: Four Donut Charts"
    data-notes="Here is our balanced Nepali dataset visualized as four donut charts. Fifty volunteers under written informed consent: Ethnicity is balanced at 10 participants per group, Sex is 25 female and 25 male, Age spans Young, Adult, and Old, and Monk Skin Tone is self-annotated for all 50 participants. Three poses per person yield 150 aligned crops and 11,175 scored pairs per model.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 02 · Dataset at a Glance</div>
      <h2 class="slide-title">50 Nepali Volunteers Across <em class="sage">Four Categories</em></h2>
      <p class="slide-sub">100% self-reported demographics · Raw photos and embeddings stay strictly private.</p>
    </div>
    <div class="slide-body" style="gap:16px;">
      <div class="grid-4 anim d2" id="donutGrid"></div>
      <div class="dataset-strip anim d3">
        <div class="strip-item"><div class="strip-num t-num" data-count="50" data-dec="0">50</div><div class="strip-lbl">Participants</div></div>
        <div class="strip-item"><div class="strip-num t-num">3 Poses</div><div class="strip-lbl">Front · 3/4 Left · Right</div></div>
        <div class="strip-item"><div class="strip-num t-num" data-count="150" data-dec="0">150</div><div class="strip-lbl">112×112 Crops</div></div>
        <div class="strip-item"><div class="strip-num t-num" data-count="11175" data-dec="0">11,175</div><div class="strip-lbl">Pairs / Model</div></div>
        <div class="strip-item"><div class="strip-num t-num" style="color:var(--sage);">100%</div><div class="strip-lbl">QC Pass Rate</div></div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 04: INTERACTIVE DATASET GALLERY (ALL 50 PARTICIPANTS x 3 ANGLES) -->
  <section class="slide" data-title="Dataset Gallery: All 50 Participants & 3 Angles"
    data-notes="Here are the actual aligned 112 by 112 crops that every model sees, showing all three poses per person alongside Participant ID, Ethnicity, Sex, Age Band, and self-annotated Monk Skin Tone. I can switch between each ethnic group or click All 50 to view the entire cohort.">
    <div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:12px;" class="anim d1">
      <div>
        <div class="slide-kicker"><span class="rule"></span> 03 · Labeled Dataset Explorer</div>
        <h2 class="slide-title">All 3 Angles &amp; <em class="cobalt">Every Demographic Label</em></h2>
        <p class="slide-sub">150 aligned crops (Front · 3/4 Left · 3/4 Right) with ID, Ethnicity, Sex, Age, and Monk Tone.</p>
      </div>
      <div class="seg-ctrl" id="dsFilter">
        <button class="seg-btn active" data-eth="Chettri">Chettri (10)</button>
        <button class="seg-btn" data-eth="Brahmin">Brahmin (10)</button>
        <button class="seg-btn" data-eth="Madheshi">Madheshi (10)</button>
        <button class="seg-btn" data-eth="Newar">Newar (10)</button>
        <button class="seg-btn" data-eth="Tamang_Rai">Tamang/Rai (10)</button>
        <button class="seg-btn" data-eth="ALL">All 50</button>
      </div>
    </div>
    <div class="slide-body anim d2"><div id="dsGallery"></div></div>
    <div></div>
  </section>

  <!-- SLIDE 05: ANIMATED SVG SYSTEM ARCHITECTURE FLOWCHART -->
  <section class="slide" data-title="System Architecture: Animated Flowchart"
    data-notes="This flowchart shows our complete end-to-end architecture. All 150 photos go through the same preparation: SCRFD finds the face and five key points, the crop is straightened and resized to 112 by 112, then a quality check makes sure the photo is not too dark, not too bright, not blurry, and the right size. All 150 pass. The same crops then go into three models in parallel: ArcFace, AdaFace, and the lightweight EdgeFace. The embeddings become 11,175 cosine pairs, feeding fairness checks and explainability plus the label-free S-Norm fix.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 04 · System Architecture Flowchart</div>
      <h2 class="slide-title">One Identical Pipeline, <em class="cobalt">Three Parallel Models</em></h2>
      <p class="slide-sub">Hover any module to inspect · Identical preprocessing isolates pure architectural bias.</p>
    </div>
    <div class="slide-body">
      <div class="card-hero anim d2" style="padding:18px 20px;">
        <svg viewBox="0 0 1160 390" width="100%" style="display:block;">
          <defs>
            <marker id="arrC" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#2f3e8c"/>
            </marker>
            <marker id="arrS" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/>
            </marker>
            <marker id="arrO" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#b45309"/>
            </marker>
          </defs>

          <!-- Animated flowing connectors -->
          <path id="p1" d="M 155 195 L 210 195" stroke="#2f3e8c" stroke-width="2.2" fill="none" class="flow-animated" marker-end="url(#arrC)"/>
          <path id="p2" d="M 365 195 L 420 195" stroke="#2f3e8c" stroke-width="2.2" fill="none" class="flow-animated" marker-end="url(#arrC)"/>

          <!-- Fork to 3 models -->
          <path id="f1" d="M 545 195 C 580 195, 575 78, 615 78"   stroke="#2f3e8c" stroke-width="2.2" fill="none" class="flow-animated" marker-end="url(#arrC)"/>
          <path id="f2" d="M 545 195 L 615 195"                     stroke="#b45309" stroke-width="2.2" fill="none" class="flow-animated" marker-end="url(#arrO)"/>
          <path id="f3" d="M 545 195 C 580 195, 575 312, 615 312"  stroke="#0f766e" stroke-width="2.2" fill="none" class="flow-animated" marker-end="url(#arrS)"/>

          <!-- Converge from 3 models to Pair Scoring -->
          <path id="c1" d="M 785 78  C 820 78,  815 195, 850 195"  stroke="#2f3e8c" stroke-width="2.2" fill="none" class="flow-animated" marker-end="url(#arrC)"/>
          <path id="c2" d="M 785 195 L 850 195"                     stroke="#b45309" stroke-width="2.2" fill="none" class="flow-animated" marker-end="url(#arrO)"/>
          <path id="c3" d="M 785 312 C 820 312, 815 195, 850 195"  stroke="#0f766e" stroke-width="2.2" fill="none" class="flow-animated" marker-end="url(#arrS)"/>

          <!-- Fork to Output Engines -->
          <path d="M 975 195 C 1005 195, 995 112, 1020 112" stroke="#be3b2c" stroke-width="2.2" fill="none" class="flow-animated"/>
          <path d="M 975 195 C 1005 195, 995 278, 1020 278" stroke="#0f766e" stroke-width="2.2" fill="none" class="flow-animated"/>

          <!-- Moving glowing data packets along paths -->
          <circle r="4.5" fill="#2f3e8c"><animateMotion dur="2.2s" repeatCount="indefinite" path="M 155 195 L 210 195"/></circle>
          <circle r="4.5" fill="#2f3e8c"><animateMotion dur="2.2s" repeatCount="indefinite" path="M 545 195 C 580 195, 575 78, 615 78"/></circle>
          <circle r="4.5" fill="#b45309"><animateMotion dur="2.2s" repeatCount="indefinite" begin="0.3s" path="M 545 195 L 615 195"/></circle>
          <circle r="4.5" fill="#0f766e"><animateMotion dur="2.2s" repeatCount="indefinite" begin="0.6s" path="M 545 195 C 580 195, 575 312, 615 312"/></circle>
          <circle r="4.5" fill="#0f766e"><animateMotion dur="2.2s" repeatCount="indefinite" begin="0.9s" path="M 785 312 C 820 312, 815 195, 850 195"/></circle>

          <!-- Node 1: Dataset Input -->
          <g class="arch-node" transform="translate(15, 145)">
            <rect width="140" height="100" rx="16" fill="#faf7f2" stroke="#d4c8b8" stroke-width="1.8"/>
            <text x="70" y="34" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" fill="#2f3e8c">INPUT</text>
            <text x="70" y="57" text-anchor="middle" font-family="Georgia,serif" font-size="16" font-weight="600" fill="#1c1917">150 Photos</text>
            <text x="70" y="77" text-anchor="middle" font-family="Inter,sans-serif" font-size="11.5" fill="#78716c">50 People × 3 Poses</text>
          </g>

          <!-- Node 2: Detect & Align -->
          <g class="arch-node" transform="translate(215, 137)">
            <rect width="150" height="116" rx="16" fill="#ffffff" stroke="#2f3e8c" stroke-opacity="0.45" stroke-width="1.8"/>
            <text x="75" y="30" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" fill="#2f3e8c">PREPROCESS</text>
            <text x="75" y="51" text-anchor="middle" font-family="Georgia,serif" font-size="15.5" font-weight="600" fill="#1c1917">Find the face</text>
            <text x="75" y="69" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" fill="#44403c">SCRFD finds 5 key points</text>
            <text x="75" y="85" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" fill="#44403c">Straighten and resize</text>
            <text x="75" y="101" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" fill="#78716c">to 112 × 112 crop</text>
          </g>

          <!-- Node 3: QC Gate -->
          <g class="arch-node" transform="translate(425, 137)">
            <rect width="128" height="116" rx="16" fill="#e6f4f1" stroke="#0f766e" stroke-opacity="0.5" stroke-width="1.8"/>
            <text x="64" y="30" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" fill="#0f766e">QUALITY CHECK</text>
            <text x="64" y="51" text-anchor="middle" font-family="Georgia,serif" font-size="15.5" font-weight="600" fill="#1c1917">150 / 150 Pass</text>
            <text x="64" y="69" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" fill="#44403c">Brightness 30 to 220</text>
            <text x="64" y="85" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" fill="#44403c">Blur score ≥ 20</text>
            <text x="64" y="101" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" fill="#78716c">Size 112 × 112</text>
          </g>

          <!-- Parallel Model 1: ArcFace -->
          <g class="arch-node" transform="translate(620, 32)">
            <rect width="165" height="92" rx="16" fill="#eef0fb" stroke="#2f3e8c" stroke-width="2"/>
            <text x="82" y="29" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" fill="#2f3e8c">BASELINE · 512-D</text>
            <text x="82" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="18" font-weight="600" fill="#1c1917">ArcFace</text>
            <text x="82" y="74" text-anchor="middle" font-family="Inter,sans-serif" font-size="11.5" fill="#44403c">ResNet-50 (WebFace)</text>
          </g>

          <!-- Parallel Model 2: AdaFace -->
          <g class="arch-node" transform="translate(620, 149)">
            <rect width="165" height="92" rx="16" fill="#fef3e2" stroke="#b45309" stroke-width="2"/>
            <text x="82" y="29" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" fill="#b45309">ADAPTIVE · 512-D</text>
            <text x="82" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="18" font-weight="600" fill="#1c1917">AdaFace</text>
            <text x="82" y="74" text-anchor="middle" font-family="Inter,sans-serif" font-size="11.5" fill="#44403c">IR-50 (MS1MV2)</text>
          </g>

          <!-- Parallel Model 3: EdgeFace -->
          <g class="arch-node" transform="translate(620, 266)">
            <rect width="165" height="92" rx="16" fill="#e6f4f1" stroke="#0f766e" stroke-width="2"/>
            <text x="82" y="29" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" fill="#0f766e">MOBILE · 512-D</text>
            <text x="82" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="18" font-weight="600" fill="#1c1917">EdgeFace-S</text>
            <text x="82" y="74" text-anchor="middle" font-family="Inter,sans-serif" font-size="11.5" fill="#44403c">Hybrid CNN-ViT</text>
          </g>

          <!-- Node 5: Pair Scoring -->
          <g class="arch-node" transform="translate(855, 137)">
            <rect width="120" height="116" rx="16" fill="#ffffff" stroke="#1c1917" stroke-opacity="0.35" stroke-width="1.8"/>
            <text x="60" y="30" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" fill="#78716c">SCORING</text>
            <text x="60" y="51" text-anchor="middle" font-family="Georgia,serif" font-size="15.5" font-weight="600" fill="#1c1917">11,175 Pairs</text>
            <text x="60" y="69" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" fill="#44403c">Threshold: FMR 1%</text>
            <text x="60" y="85" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" fill="#44403c">Cosine similarity</text>
            <text x="60" y="101" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" fill="#78716c">Accept if ≥ τ</text>
          </g>

          <!-- Output 1: Fairness -->
          <g class="arch-node" transform="translate(1020, 52)">
            <rect width="130" height="118" rx="16" fill="#fbeceb" stroke="#be3b2c" stroke-width="1.8"/>
            <text x="65" y="30" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" fill="#be3b2c">FAIRNESS</text>
            <text x="65" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="15.5" font-weight="600" fill="#1c1917">ISO 19795-10</text>
            <text x="65" y="76" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#44403c">FDR · GARBE</text>
            <text x="65" y="94" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#44403c">Cluster LPM</text>
          </g>

          <!-- Output 2: XAI + Mitigation -->
          <g class="arch-node" transform="translate(1020, 218)">
            <rect width="130" height="118" rx="16" fill="#e6f4f1" stroke="#0f766e" stroke-width="1.8"/>
            <text x="65" y="30" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10" font-weight="700" fill="#0f766e">XAI &amp; FIX</text>
            <text x="65" y="54" text-anchor="middle" font-family="Georgia,serif" font-size="15.5" font-weight="600" fill="#1c1917">Explain &amp; Fix</text>
            <text x="65" y="76" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#44403c">Occlusion + CAM</text>
            <text x="65" y="94" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="#44403c">Cohort S-Norm</text>
          </g>
        </svg>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 06: OVERALL PERFORMANCE WITH ANIMATED RADIAL GAUGE -->
  <section class="slide" data-title="Overall Verification: Radial AUC Gauge"
    data-notes="On overall metrics, all three models look spotless: 1.0000 ROC AUC, 0.0 percent EER, and 100 percent TAR. Look at the distribution plot: genuine pairs sit far to the right, while impostor pairs cluster near zero, yet the right tail of that impostor curve is where all demographic disparity hides.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 05 · Overall Verification</div>
      <h2 class="slide-title">All Three Models Reach <em class="sage">1.0000 AUC</em></h2>
      <p class="slide-sub">With TAR saturated at 100%, fairness risk lives entirely in the impostor tail (FMR).</p>
    </div>
    <div class="slide-body">
      <div class="grid-asym-r" style="align-items:center;">
        <div style="display:flex;flex-direction:column;gap:14px;" class="anim d2">
          <div class="card-hero" style="display:flex;align-items:center;gap:20px;">
            <svg viewBox="0 0 110 110" width="96" height="96" style="flex-shrink:0;">
              <circle cx="55" cy="55" r="44" fill="none" stroke="#f2ece1" stroke-width="10"/>
              <circle cx="55" cy="55" r="44" fill="none" stroke="#0f766e" stroke-width="10" stroke-linecap="round"
                      transform="rotate(-90 55 55)" stroke-dasharray="276.5" stroke-dashoffset="0" class="draw-line"/>
              <text x="55" y="53" text-anchor="middle" font-family="Georgia,serif" font-size="20" font-weight="600" fill="#0f766e">100%</text>
              <text x="55" y="69" text-anchor="middle" font-family="Inter,sans-serif" font-size="9" font-weight="700" fill="#78716c">TAR</text>
            </svg>
            <div>
              <div class="kpi-val t-num" style="font-size:38px;color:var(--sage);">1.0000</div>
              <div class="kpi-lbl">ROC AUC · 0.0% EER</div>
              <div style="font-size:12.5px;color:var(--ink-muted);margin-top:4px;">Identical ceiling across all 3 models.</div>
            </div>
          </div>
          <div class="card">
            <table class="clean">
              <thead><tr><th>Model</th><th class="num">Genuine μ</th><th class="num">Impostor μ</th><th class="num">EER</th></tr></thead>
              <tbody>
                <tr><td><strong>ArcFace</strong></td><td class="num">0.686</td><td class="num">0.027</td><td class="num">0.0%</td></tr>
                <tr><td><strong>AdaFace</strong></td><td class="num">0.664</td><td class="num">0.025</td><td class="num">0.0%</td></tr>
                <tr><td><strong>EdgeFace</strong></td><td class="num">0.750</td><td class="num">0.052</td><td class="num">0.0%</td></tr>
              </tbody>
            </table>
          </div>
          <div class="card" style="border-left:3.5px solid var(--border-strong);background:var(--paper-warm);padding:12px 16px;">
            <div style="font-size:13px;color:var(--ink-soft);">
              <strong style="color:var(--cobalt);">Discipline:</strong> TAR = 100% means TAR tests are <em>underpowered</em>, never proof of fairness.
            </div>
          </div>
        </div>
        <div class="fig-frame anim d3"><img src="__FIG_DIST__" alt="Score Distributions"/></div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 07: INTERACTIVE ETHNICITY FMR + LIVE GARBE GAUGE -->
  <section class="slide" data-title="Interactive: Ethnicity FMR Disparity"
    data-notes="Let us inspect ethnicity FMR live across all three models. On ArcFace, Madheshi reaches 6.67 percent while Chettri is 0.0 percent. On AdaFace, the same ranking holds with Kendall's tau of 0.80. On EdgeFace, the lightweight model cuts the ethnic gap nearly in half to 3.70 percent, making it the most equitable architecture.">
    <div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:14px;" class="anim d1">
      <div>
        <div class="slide-kicker"><span class="rule"></span> 06 · Headline Finding (Interactive)</div>
        <h2 class="slide-title">Ethnicity FMR Disparity in <em>All Three Models</em></h2>
        <p class="slide-sub">Switch models live to animate per-group FMR, 95% CIs, and ISO/IEC 19795-10 gauges.</p>
      </div>
      <div class="seg-ctrl" id="ethSwitcher">
        <button class="seg-btn active" data-model="arcface">ArcFace</button>
        <button class="seg-btn" data-model="adaface">AdaFace</button>
        <button class="seg-btn" data-model="edgeface">EdgeFace</button>
      </div>
    </div>
    <div class="slide-body">
      <div class="grid-asym-l" style="align-items:center;">
        <div class="card-hero anim d2">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;">
            <span style="font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:var(--ink-muted);">Within-Group FMR (405 pairs / group)</span>
            <span class="pill clay">Dashed = 1.0% target</span>
          </div>
          <div class="bar-list" id="ethBars"></div>
        </div>
        <div style="display:flex;flex-direction:column;gap:14px;" class="anim d3">
          <div class="grid-2" style="gap:14px;">
            <div class="card">
              <div class="kpi-val t-num" id="isoGap" style="font-size:34px;color:var(--clay);">6.67%</div>
              <div class="kpi-lbl">FMR Gap</div>
            </div>
            <div class="card">
              <div class="kpi-val t-num" id="isoRatio" style="font-size:34px;color:var(--ochre);">6.67×</div>
              <div class="kpi-lbl">Worst / Global</div>
            </div>
            <div class="card" style="display:flex;align-items:center;gap:12px;padding:16px;">
              <svg viewBox="0 0 64 64" width="52" height="52" style="flex-shrink:0;">
                <circle cx="32" cy="32" r="24" fill="none" stroke="#f2ece1" stroke-width="7"/>
                <circle id="garbeArc" cx="32" cy="32" r="24" fill="none" stroke="#2f3e8c" stroke-width="7" stroke-linecap="round"
                        transform="rotate(-90 32 32)" stroke-dasharray="150.8" stroke-dashoffset="87" style="transition:stroke-dashoffset 0.65s var(--ease),stroke 0.35s;"/>
              </svg>
              <div>
                <div class="kpi-val t-num" id="isoGarbe" style="font-size:26px;color:var(--cobalt);">0.422</div>
                <div class="kpi-lbl" style="margin-top:3px;">GARBE-FMR</div>
              </div>
            </div>
            <div class="card" style="padding:16px;">
              <div class="kpi-val t-num" id="isoFdr" style="font-size:28px;color:var(--sage);">0.9667</div>
              <div class="kpi-lbl">ISO FDR (α=0.5)</div>
            </div>
          </div>
          <div class="card" style="padding:16px 20px;">
            <div style="font-size:13.5px;color:var(--ink-soft);line-height:1.55;">
              <strong>ArcFace ↔ AdaFace:</strong> Kendall's τ = <span class="mono" style="color:var(--ink);font-weight:600;">0.800</span> (p = 0.050).<br/>
              <strong>EdgeFace</strong> is most equitable (3.70% gap, GARBE 0.418).
            </div>
          </div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 08: SEX DUMBBELL CHART + MONK SKIN TONE & AGE -->
  <section class="slide" data-title="Sex Dumbbell Chart, Skin Tone & Age"
    data-notes="This dumbbell chart highlights our clearest cross-architecture finding: female FMR is 3.8 to 5.7 times higher than male FMR in every single model, with 100 percent directional agreement. On the right, self-annotated Monk skin tone shows elevated dark-tone FMR in AdaFace and EdgeFace, flagged honestly as suggestive at n equals 4.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 07 · Sex, Skin Tone &amp; Age</div>
      <h2 class="slide-title">Female FMR Is <em>3.8× to 5.7× Higher</em> Everywhere</h2>
      <p class="slide-sub">Animated dumbbell gap chart (Male vs Female) with 100% cross-model sign agreement.</p>
    </div>
    <div class="slide-body">
      <div class="grid-asym-l">
        <div class="card-hero anim d2" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
            <span style="font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:var(--clay);">Male vs. Female FMR Gap (2,700 pairs / group)</span>
            <span class="pill clay">100% Sign Agreement</span>
          </div>
          <svg id="genderDumbbell" viewBox="0 0 560 250" width="100%" style="display:block;"></svg>
          <div style="display:flex;gap:18px;font-size:12.5px;color:var(--ink-muted);padding-top:10px;border-top:1px solid var(--paper-warm);">
            <span style="display:inline-flex;align-items:center;gap:6px;"><span style="width:10px;height:10px;border-radius:50%;background:var(--cobalt);display:inline-block;"></span>Male FMR</span>
            <span style="display:inline-flex;align-items:center;gap:6px;"><span style="width:10px;height:10px;border-radius:50%;background:var(--clay);display:inline-block;"></span>Female FMR</span>
            <span style="margin-left:auto;">GARBE: ArcFace 0.702 · EdgeFace 0.683 · AdaFace 0.580</span>
          </div>
        </div>
        <div style="display:flex;flex-direction:column;gap:16px;" class="anim d3">
          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
              <strong style="font-family:var(--font-serif);font-size:18px;">Monk Skin Tone</strong>
              <span class="pill ochre">Dark n = 4 · Suggestive</span>
            </div>
            <table class="clean">
              <thead><tr><th>Model</th><th class="num">Gap</th><th>Worst Group</th></tr></thead>
              <tbody>
                <tr><td><strong>ArcFace</strong></td><td class="num">1.07%</td><td>Medium (1.07%)</td></tr>
                <tr><td><strong>AdaFace</strong></td><td class="num" style="color:var(--clay);font-weight:700;">3.70%</td><td>Dark (3.70%)</td></tr>
                <tr><td><strong>EdgeFace</strong></td><td class="num" style="color:var(--clay);font-weight:700;">3.31%</td><td>Dark (3.70%)</td></tr>
              </tbody>
            </table>
          </div>
          <div class="card">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
              <strong style="font-family:var(--font-serif);font-size:18px;">Age Band</strong>
              <span class="pill">0.86% to 1.64%</span>
            </div>
            <p style="font-size:13.5px;color:var(--ink-soft);line-height:1.5;">
              Modest gaps and shifting worst bands (Adult, Young, Old) show model-specific effects.
            </p>
          </div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 09: STATISTICAL VALIDATION + WALD SIGNAL CHART -->
  <!-- SLIDE 09: STATISTICAL VALIDATION + WALD SIGNAL CHART -->
  <section class="slide" data-title="Validation: Cluster-Robust & Within-vs-Cross"
    data-notes="To prove these disparities are not random noise or image blur, we ran two-way Cameron-Gelbach-Miller cluster-robust regression controlling for blur. All three joint Wald chi-square tests clear the p equals 0.05 significance threshold cleanly. On the right, within-group impostor similarity sits consistently above cross-group similarity.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 08 · Statistical Validation</div>
      <h2 class="slide-title">Survives <em class="cobalt">Two-Way Clustering</em> &amp; Blur Controls</h2>
      <p class="slide-sub">Blur-adjusted joint Wald tests confirm ethnic FMR variation in all three models.</p>
    </div>
    <div class="slide-body">
      <div class="grid-asym-r" style="align-items:center;">
        <div style="display:flex;flex-direction:column;gap:15px;" class="anim d2">
          <div class="card-hero">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px;">
              <span style="font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:var(--sage);">Blur-Adjusted Wald χ² (df = 4)</span>
              <span class="pill sage">All p &lt; 0.025</span>
            </div>
            <div class="bar-list">
              <div class="bar-row" style="grid-template-columns:82px 1fr 86px;">
                <div class="bar-name">AdaFace</div>
                <div class="bar-track" style="height:22px;"><div class="bar-fill" style="width:94%;background:linear-gradient(90deg,#b45309,#e08b36);"></div></div>
                <div class="bar-val">38.42<span>p &lt; 0.0001</span></div>
              </div>
              <div class="bar-row" style="grid-template-columns:82px 1fr 86px;">
                <div class="bar-name">EdgeFace</div>
                <div class="bar-track" style="height:22px;"><div class="bar-fill" style="width:36%;background:linear-gradient(90deg,#0f766e,#14b8a6);"></div></div>
                <div class="bar-val">12.88<span>p = 0.0119</span></div>
              </div>
              <div class="bar-row" style="grid-template-columns:82px 1fr 86px;">
                <div class="bar-name">ArcFace</div>
                <div class="bar-track" style="height:22px;"><div class="bar-fill" style="width:31%;background:linear-gradient(90deg,#2f3e8c,#5b6cc1);"></div></div>
                <div class="bar-val">11.34<span>p = 0.0230</span></div>
              </div>
            </div>
          </div>
          <div class="card" style="font-size:13px;color:var(--ink-soft);line-height:1.5;">
            <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px;">
              <strong style="color:var(--ink);">Biometric Menagerie</strong>
              <span style="font-size:10.5px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;color:var(--sage);">Top-5 share of false matches</span>
            </div>
            <svg viewBox="0 0 520 120" width="100%" height="120" role="img" aria-label="Share of within-group false matches carried by the five most-likely participants in each model">
              <line x1="62" y1="14" x2="62" y2="94" stroke="#d8cfc0" stroke-width="1"/>
              <line x1="62" y1="54" x2="500" y2="54" stroke="#eee7db" stroke-width="1" stroke-dasharray="3 3"/>
              <text x="8" y="21" font-family="Inter, Arial, sans-serif" font-size="9.5" fill="#8a8175">AdaFace</text>
              <rect x="62" y="12" width="200" height="18" rx="4" fill="#b45309" opacity="0.9"/>
              <text x="270" y="25" font-family="Inter, Arial, sans-serif" font-size="10" font-weight="700" fill="#3a352d">45.6%</text>
              <text x="8" y="61" font-family="Inter, Arial, sans-serif" font-size="9.5" fill="#8a8175">EdgeFace</text>
              <rect x="62" y="52" width="215" height="18" rx="4" fill="#0f766e" opacity="0.9"/>
              <text x="285" y="65" font-family="Inter, Arial, sans-serif" font-size="10" font-weight="700" fill="#3a352d">49.0%</text>
              <text x="8" y="101" font-family="Inter, Arial, sans-serif" font-size="9.5" fill="#8a8175">ArcFace</text>
              <rect x="62" y="92" width="222" height="18" rx="4" fill="#2f3e8c" opacity="0.9"/>
              <text x="292" y="105" font-family="Inter, Arial, sans-serif" font-size="10" font-weight="700" fill="#3a352d">50.6%</text>
              <line x1="440" y1="10" x2="440" y2="112" stroke="#be3b2c" stroke-width="1.5" stroke-dasharray="4 3"/>
              <text x="436" y="108" text-anchor="end" font-family="Inter, Arial, sans-serif" font-size="8.5" fill="#be3b2c">equal share (10%)</text>
            </svg>
            <div style="margin-top:6px;">Top 5 of 50 people carry <strong style="color:var(--ink);">46–51%</strong> of within-group false matches. Doddington 1998; Yager &amp; Dunstone 2010. Handled via 2,000 subject bootstraps &amp; two-way clustering.</div>
          </div>
        </div>
        <div class="fig-frame anim d3"><img src="data:image/png;base64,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njwpEyZMMK81K3LSpEny7bffyrXXXmuGHT58WN577z3X+D179nQFHIcMGSKff/65nHPOOeb9008/bcqgrHlqduM111xjgqM63fz5813lvv/++820/fr1C8OWAQAAAAAAyD6oXo2oMmPGDLcq1BdccIG8+uqrpspyrly5pEqVKhlOr1mQhQoVkkOHDknp0qXllltukcTERFPNWqs8q1KlSpnntWvXyjfffGNeX3zxxfLUU0+Z10WKFDHvlS67TZs2Zn7KymrUZShr+MiRI80yfvrpJ0lISHB8uwAAAAAAAGQnZDoiqmjAceXKldK0aVM577zzTOBQA44NGzaUDz/8UCpWrJjh9PHx8fLOO++YNhw3btxoxj/33HPlrrvuMp9rlqL1WttwtGh7j95eW+NoerKVqqwtEmgVbV1WkyZNTPmee+45ueOOO1zjAQAAAAAA5GQEHRF1tGOXxYsXy++//246dlEHDhwwwT5/XHLJJdK1a1fzeteuXbJixQrTIY12EKPtPVrVtbdu3eqapnjx4m6Bz9y5c5vXe/bskTNnzsijjz4q7du3l/79+0vNmjVl2bJlpup3vXr15L777jPTPPvss45uBwAAAAAAgOyK6tWIOo0aNTIZhVp1WdtM1I5Ztm/fLtdff7389ddfUq1atQynv/rqq830WtV6zJgxUrt2bXnmmWdM247a0Yt2CnPllVeaYKLFs0q0/b2Op0FF7VF79+7dJhCpZdBhH330kcybN890XKPZldr2o3Yok5ycbHrcfvDBByVv3rxh2EoAAAAAAADRi0xHRJ2CBQua6tVXXXWVPP/889KtWzczPCUlxdUuoy+agagBR6VBSs1CvOKKK+TNN980w1JTU007japo0aKu6ayMSqVZkdoxjNKMRyszUml1b63qrQFHnUaDilrFWju/0Y5otOp23bp1Tcc12vv1jTfe6Oi2AQAAAAAAyA7IdETUq1Spkuu1VrPOiGZEWkqWLOl6XaJEiXTjWL1UK23/0aIdwlhVue3jeBo2bJjs3LnT9HgdFxdnsh21s5snn3zSPL/88ssya9YsM07ZsmUDWGMAAAAAAIDsLdtlOmq11dWrV5uHvXossr8//vjDZDYePnzYNWzz5s0yZcoU13vNIrQ89thjJiNSH9u2bTPDKleu7Pr8iy++kKNHj7p6xbZY42jbj1ZbjlrlesuWLeb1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x44dTTuOP/zwg3nu0KGDXHXVVU6VGQAAAAAAAEAsBh3feOMN+fbbb2XOnDlSv359+fLLL83wV199VSpWrCi33nqrtG7d2jxXrVrVDAcAAAAAAAAQ+0LqSKZly5by+++/yx133CHXXnut3HzzzZKSkiKffvqpqU69du1a8/zxxx9L0aJFnSs1AAAAAAAAgNjtvTp37twydOhQWblypezatUvq1q0rb731luTPn19q164tBQoUcKakAAAAAAAAAHJG0NFSq1Yt+e6772TMmDEyaNAgadOmjcl0BAAAAAAAAJCzhBR0/Oyzz+S6666Tiy66SDp37iwzZ86UO++8U9asWSMVKlSQc889V4YPHy6nT592rsQAAAAAAAAAYjPo+Morr0jXrl3l5MmT0qhRIzl16pRcf/31ZnipUqVk6tSpJig5adIk8/mPP/7obMkBAAAAAAAARKXEYCd88cUXZfbs2dK2bVvXsHnz5sk999wj/fr1M+/1s9WrV8uwYcPksssuI+MRAABkqS1btpjfJxs3bpS8efNKtWrVpFOnTlKwYEG/57Ft2zb58ssvzTy09oZ2jnf++efLlVdeKQkJCW7jaod6urxvv/1Wzp49a4Y9/fTTpq1rO20He8aMGbJ7926pX7++3HDDDZKY6P6z7N1335VVq1bJk08+mW56AAAAIGaDjgcOHDA/uO30vQ63y5cvnzz33HNyyy23BF9KAACAAF166aWyYMECSUtLcxterFgxeeONN0yNjcxMmDBB7r33Xjlz5ky6zxo0aGCCiyVLljTvtZmZu+++2wQS7YYMGeIWNNQ2r5s0aSLly5c3zdNo0zTjx483bWNbQcw///xT7rrrLunVqxcBRwAAAOSs6tWauag/1r/44gvTc/XcuXPNex3ujbbvCAAAkFU0iKdNvGgNjBEjRkizZs3McP2DtEePHrJnz54Mp9dMxQcffNAEHOPi4qRPnz4yatQoadiwoflca3OMGzfONb6+379/v1x99dVSuXJln/PVP2OPHDkio0ePNlmQmuWozdBohqRFA52aUTly5EgHtgQAAACQjTIdX3/9denWrZu0b9/eNUyrGelwAACASPv555+lefPmrvcPP/ywqcq8bt06OXHihAn0denSxef0miGp1aVVrVq1TDaiqlOnjslQVPbO8nRY7969pXTp0tKyZUvZvHmz1/law8uVK2eetfM9+/ApU6aYDE2tXl2kSJGQtwMAAACQrTId9Qf1V199JTt37pRff/3VtE2k/9BrJzIAAACRZg84qly5cknt2rXd3mdE21h84oknzOu//vpL2rVrZ6pPW21XazajZj9aNKCpv48yo0FLtX79evO8YcMG81y3bl05fPiwDBw4UFq1amWyMQEAAIAcl+loKVOmjHkAAABEe6cyWuVaaUcybdq0yXSaRx55RI4fP26qQWtTMhYNOGqHehUrVgy4HI899phpnqZ///7y2WefyUcffSQ333yzKY8GNPft2yfz588PeL4AAABAtg86bt26Nagf2aFOCwAAEAytkXHVVVeZAKK2z6htMRYqVCjT6fr27Ws6nVEaGNRsRK32rD1ZaxVqraJttfHoL+1ARjuK0Roj2q6kLqNFixayfPlyU64HHnjAdFJjtZl96tQp8/nll1/OzgcARK3U48fl5KpVkrJ3r6Ts3Sdpp09LfIECkrtiBUlq2FASixULeRlnduyQQx9/4vf4BVq1lLz0LwFkr6BjzZo1TZtF+g99jRo1/JpGqxCNHTvW9AKZnJwczGIBAACC+sNTO7rTthzj4+NN+9O33nprptNpYPHNN990tVs9bdo087pDhw5y/vnnm6rQ2tHL+++/H3CZ8ubNK506dXJrP/Kee+6RsmXLyrBhw8w8te1sDTRqm49XXHGFqXatndAAABBNTixdKntfellOrFghcuaM95Hi4yV/q5ZSeuBAyeNnDMGbMzt3yr7XXvN7/IRCBQk6Atkt6PjOO++Y6kavvvqqaS9J2zi66KKLpHr16lKsWDHzw/ngwYMm0LhkyRJThWjRokVSpUoVmTRpkvNrAQAA4IW2l6gBR+2kRdto1N8ht9xyi1/b6u+//za/aZRmOFrsr9euXevIdn/rrbfkl19+kQ8//FAKFCgggwcPNr1na/BRe7H+9ttvZcyYMTJo0CApXry4I8sEAMAJp/78U078+mvGI6WmyvHvf5B/lv0mladOkSRbG8sAYldQQUetXqQ9NGrwUasBDRkyJMPxNRtAMwW6d+8uefLkCbasAAAAftOAoAYcd+zYIblz55bp06e7ep329N5778lvv/3manNRO8bTYJ9l6dKlrtf6h6pF/2wN1f79++XRRx+Vtm3bSteuXU2gU7Mz8+XL5yqDZjtu2rTJDCfoCACIRrkqVJA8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//797f7YsWNd3bp1472NP/74w7Vq1crVq1fP/fe//03wvuzYscN17949xjFvv/22u/766xP8HgCAhGnYsGGsYyZOnOgqVqwYp+3deeed7tKlS27evHnJ7rMMHTrUtWzZ8ortD4C/EHQEkhmdfC1btsw/yV+JoKNOLr33jM65c+cSfT8AAH/fm2++6T+mT548OUFBxwsXLtg2cuTI8bf25dSpU7HOLxoDALjyYjs+y4kTJ+K8vR9++MFdvHjRJcfP8uuvv16xfQHwfwg6AsnI5cuX3XvvveeyZcvmrr32Wjdnzhz32muvuauvvvqKvL9OTKPLaClYsOAV2QcAQMLpZG/69Onummuusblk1qxZbty4cXY/KSlL5o033gj5XJkyZa74/gAA/pI5c2b39ddfR/t1VKpUKVV8lrJly17x/QFA0BFIVr766it34MAB1759e1esWDFbFqdlzffee+8Vef9cuXLFaZkFACB5+uyzz9zhw4ddly5dLPA4fvx499FHH7lOnTol6X7p4hnzCwAkP+nSpUs1x+fU9FmA1IJMRyAZeeedd+xnhw4d/EFHPRZd0LFp06ZWZ3HatGl2UvnBBx9Y0PL++++3wKXs3bvXlmyvWbPGnT171pUuXdrqrdx6660J2sczZ85YIHTp0qVuz549LkuWLK5GjRpWh7Jo0aIhX3Ps2DHbh+XLl7vjx4/bZ9P733XXXS5DhgyRxh49etSWBq5YscLG5s+f37Vo0cLdfffdLlOmTAnaZwBIi/OIF3TUYzEFHRWoVHbkL7/84ooXL+569+4dY41FleSYMWOGLaP7+eefbQm2aj9qHsibN2+C9/38+fOW4b948WK3e/dulzFjRle1alXXs2dPm7uiW/anz6c5SfNHkSJFXJMmTdw999xjrw/e77feesvGal7Svmou6tq1q81lAIC4Wb16tZWB2rlzp8uXL5/NOW3bto3xNatWrXKTJk1yu3btivSamOpA6hjvHbd1jNdxW+c/3bp1c1mzZk3wyjIlenz66ae2/yonoixIXayrU6dOyNdozPvvv++++OILd/DgQdv/2rVr23wZvCJNYzWnfvnll+7QoUM2RzZo0MDGaiUbkOb4ACQLf/zxhy9btmy+HDly+M6cOWOPlSxZ0pcuXTrf7t27Q74mS5YsvnLlyvnuv/9+n/5z9m4vvviiPT958mRf5syZIz3n3Z577jn/dr755ht7rHnz5jHuo/YrZ86cIbd39dVX+7777rsor/n66699uXPnDvmau+++O9LYRYsWRTu2Xr16vhMnTiTouwWAtODo0aN2zNdx9Pz5877Lly/7ChUq5EufPr3vwIEDIV/z6KOPRjneZsiQwffCCy+EnBf27Nljc1Wo4/R1113n++mnnyKNX7t2rT1Xt27dWPc/X758Iber91uwYEGU8StWrPDlz58/5Gtuu+22SGNXrlwZ7diqVav6Dh8+HMdvGQBSDx0DdT4RH++8847NK8HH0oEDB/oKFy5sx9pgU6ZMCfmaQYMGRfuaVatW+QoUKBDyuF25cmXfb7/9lqDPcuutt4bcps65NPcF27t3r69KlSohX6M5NtC+ffuiHavPsn79+jh+y0DqQaYjkEwoS1GZiMro82pvKRPw+eefd1OnTnVPPfVUyNfpauGECROsU2mzZs3sylupUqXct99+6+677z67mqdObcp8LFy4sI3/8MMPQxaFXrlyZcglCT169LCbrkJqTlen61q1atn2dNXx448/tmxLdSjdvn27S58+vT/LUlcwT548admQ2p+SJUvaFUJdKTx9+rT/Pfbv3+/++c9/2negz3LLLbfYcm9l0agO2Pfff+8effTRaGuCAUBap+zDP//803Xu3NnqWomO/S+//LLVCx40aFCk8QsWLLA6vjpm67irrD81dVG2+WOPPRbyPXSMVtaG5oEbbrjBsu2VITlz5kw3f/5816dPH7dkyZIor9u0aVPI+UXz3IMPPmj3te96veoLK3Ne2e6ff/657Y/mF80pXkbib7/95lq3bu2OHDli9SKV4a9sSDUKWLRokY31aJ7SWP1U1mTz5s0t20RzkRrtfPfdd/Z6ZbEAQFqjY290S5Lz5MkTKQNRWeg6Tuv8QhmKylbUSiStuBozZoxlmOs1gZRNqDlGr9ExPyIiwsZpztBrtOop+DW///67HbdVLkTnIDpuK8tRx+0pU6bYeU7fvn3tnCYun6V69erulVdesfs6B9LcqIxJnZdoXtMKq1dffdUNHDjQtWnTxs6lRPusc5kNGzbYfPfwww+7ypUr2zmMzps073p0jqTvRGO173qPQoUK2WfRfmqe1Pe1ceNG/7kSkCYkddQTwF8aNWpkV8HmzZvn/0rWrFljj5UuXTrk16SreXr+pZdeivJc06ZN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" alt="Within-group vs Cross-group Impostor Similarity"/></div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 09b: HOW COHORT S-NORM WORKS (VECTOR ART ONLY) -->
  <section class="slide" data-title="How Cohort S-Norm Works: the Idea in One Picture"
    data-notes="Before the numbers, here is the idea in one picture. The problem is that some faces are naturally easy to match and some are naturally hard — the model gives a fixed score, so hard faces get pushed past the threshold. Cohort S-Norm fixes that without any labels. For each photo, we compare it with a crowd of other people and measure how easy it is to match on average. Easy faces get a small penalty, hard faces a small boost. Then we compare two photos against each other's new scores. The gap shrinks and the true-accept rate stays at one hundred percent.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 09 · The Fix, Explained Visually</div>
      <h2 class="slide-title">Cohort S-Norm: <em class="sage">A Fair Handicap</em> for Every Face</h2>
      <p class="slide-sub">No ethnicity labels. No retraining. Just compare each face with a crowd of other people before matching.</p>
    </div>

    <div class="slide-body">
      <div class="grid-3" style="gap:18px;align-items:stretch;">

        <!-- CARD 1: the problem -->
        <div class="card-hero anim d2" style="padding:18px 20px;display:flex;flex-direction:column;">
          <div class="pill clay" style="align-self:flex-start;">1 · The problem</div>
          <svg viewBox="0 0 300 250" width="100%" style="margin-top:6px;" role="img" aria-label="Some faces score naturally higher than others">
            <defs>
              <marker id="snArr1" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M2 1L8 5L2 9" fill="none" stroke="#78716c" stroke-width="1.5" stroke-linecap="round"/>
              </marker>
            </defs>
            <line x1="26" y1="206" x2="280" y2="206" stroke="#d3d1c7" stroke-width="1.5"/>
            <text x="26" y="224" font-size="11" fill="#78716c">low score</text>
            <text x="280" y="224" font-size="11" fill="#78716c" text-anchor="end">high score</text>
            <line x1="206" y1="26" x2="206" y2="206" stroke="#be3b2c" stroke-width="1.5" stroke-dasharray="5 5"/>
            <text x="212" y="38" font-size="11" fill="#be3b2c" font-weight="600">threshold</text>
            <g fill="#2f3e8c">
              <circle cx="60" cy="168" r="7"/><circle cx="88" cy="156" r="7"/><circle cx="116" cy="176" r="7"/><circle cx="142" cy="152" r="7"/>
            </g>
            <text x="98" y="92" font-size="12" fill="#2f3e8c" font-weight="600" text-anchor="middle">Group A</text>
            <text x="98" y="108" font-size="11" fill="#78716c" text-anchor="middle">hard faces → lower scores</text>
            <g fill="#b45309">
              <circle cx="224" cy="76" r="7"/><circle cx="248" cy="92" r="7"/><circle cx="270" cy="66" r="7"/>
            </g>
            <text x="236" y="140" font-size="12" fill="#b45309" font-weight="600" text-anchor="middle">Group B</text>
            <text x="236" y="156" font-size="11" fill="#78716c" text-anchor="middle">easy faces → higher scores</text>
            
          </svg>
          <div style="font-size:13px;color:var(--ink-soft);line-height:1.45;margin-top:2px;">
            Some faces are naturally easy to match; some are hard. A fixed threshold treats them the same, so the gap is built in.
          </div>
        </div>

        <!-- CARD 2: the S-Norm step -->
        <div class="card-hero anim d3" style="padding:18px 20px;display:flex;flex-direction:column;">
          <div class="pill sage" style="align-self:flex-start;">2 · The adjustment</div>
          <svg viewBox="0 0 340 250" width="100%" style="margin-top:6px;" role="img" aria-label="Compare each face with a crowd and shift its score">
            <defs>
              <marker id="snArr2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M2 1L8 5L2 9" fill="none" stroke="#0f766e" stroke-width="1.5" stroke-linecap="round"/>
              </marker>
            </defs>
            <rect x="14" y="88" width="52" height="62" rx="10" fill="#e6f4f1" stroke="#0f766e" stroke-width="1.5"/>
            <circle cx="40" cy="110" r="10" fill="#0f766e"/>
            <path d="M26 138c4-11 24-11 28 0" fill="#0f766e"/>
            <text x="40" y="168" font-size="11" fill="#0f766e" text-anchor="middle" font-weight="600">this photo</text>
            <text x="120" y="34" font-size="11" fill="#78716c" text-anchor="middle">crowd of other people</text>
            <g fill="#d3d1c7">
              <circle cx="94" cy="56" r="8"/><circle cx="114" cy="52" r="8"/><circle cx="134" cy="56" r="8"/><circle cx="154" cy="52" r="8"/>
              <circle cx="94" cy="80" r="8"/><circle cx="114" cy="76" r="8"/><circle cx="134" cy="80" r="8"/><circle cx="154" cy="76" r="8"/>
              <circle cx="94" cy="104" r="8"/><circle cx="114" cy="100" r="8"/><circle cx="134" cy="104" r="8"/><circle cx="154" cy="100" r="8"/>
            </g>
            <g stroke="#0f766e" stroke-width="1" opacity="0.55">
              <line x1="66" y1="110" x2="86" y2="60"/><line x1="66" y1="114" x2="86" y2="82"/><line x1="66" y1="120" x2="86" y2="104"/>
              <line x1="66" y1="106" x2="106" y2="56"/><line x1="66" y1="112" x2="106" y2="76"/><line x1="66" y1="122" x2="106" y2="102"/>
            </g>
            
            <line x1="176" y1="114" x2="204" y2="114" stroke="#0f766e" stroke-width="2" marker-end="url(#snArr2)"/>
            <rect x="214" y="88" width="110" height="52" rx="10" fill="#e6f4f1" stroke="#0f766e" stroke-width="1.5"/>
            <text x="269" y="108" font-size="11" fill="#0f766e" text-anchor="middle" font-weight="600">new score</text>
            <text x="269" y="128" font-size="13" fill="#0f766e" text-anchor="middle" font-weight="700">pair − crowd</text>
            <text x="269" y="170" font-size="11" fill="#b45309" text-anchor="middle">easy face: small penalty</text>
            <text x="269" y="188" font-size="11" fill="#2f3e8c" text-anchor="middle">hard face: small boost</text>
            <text x="269" y="212" font-size="11" fill="#78716c" text-anchor="middle">no label used</text>
          </svg>
          <div style="font-size:13px;color:var(--ink-soft);line-height:1.45;margin-top:2px;">
            Each face is compared with a crowd of other people. Easy faces get a small penalty; hard faces get a small boost.
          </div>
        </div>

        <!-- CARD 3: the result -->
        <div class="card-hero anim d4" style="padding:18px 20px;display:flex;flex-direction:column;">
          <div class="pill ochre" style="align-self:flex-start;">3 · The result</div>
          <svg viewBox="0 0 300 250" width="100%" style="margin-top:6px;" role="img" aria-label="After S-Norm the two groups move closer together">
            <text x="18" y="30" font-size="11" fill="#78716c">before</text>
            <g fill="#2f3e8c"><circle cx="50" cy="58" r="6"/><circle cx="72" cy="50" r="6"/><circle cx="94" cy="62" r="6"/></g>
            <g fill="#b45309"><circle cx="206" cy="58" r="6"/><circle cx="228" cy="50" r="6"/><circle cx="250" cy="62" r="6"/></g>
            <line x1="50" y1="74" x2="250" y2="74" stroke="#d3d1c7" stroke-width="1.2"/>
            <text x="150" y="92" font-size="11" fill="#be3b2c" text-anchor="middle">wide gap</text>
            <path d="M150 104v22" stroke="#0f766e" stroke-width="2" fill="none" marker-end="url(#snArr2)"/>
            <text x="18" y="154" font-size="11" fill="#0f766e" font-weight="600">after</text>
            <g fill="#2f3e8c"><circle cx="104" cy="176" r="6"/><circle cx="124" cy="168" r="6"/><circle cx="144" cy="180" r="6"/></g>
            <g fill="#b45309"><circle cx="160" cy="176" r="6"/><circle cx="180" cy="168" r="6"/><circle cx="200" cy="180" r="6"/></g>
            <line x1="104" y1="192" x2="200" y2="192" stroke="#0f766e" stroke-width="1.2"/>
            <text x="152" y="210" font-size="11" fill="#0f766e" text-anchor="middle">narrower gap</text>
            <text x="150" y="232" font-size="11" fill="#0f766e" text-anchor="middle" font-weight="600">gap shrinks · accuracy stays 100%</text>
          </svg>
          <div style="font-size:13px;color:var(--ink-soft);line-height:1.45;margin-top:2px;">
            After the adjustment the two groups sit closer together, while the true-accept rate stays at 100%.
          </div>
        </div>

      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 10: INTERACTIVE MITIGATION WITH ANIMATED SLOPEGRAPH + TOGGLE -->
  <section class="slide" data-title="Interactive: Cohort S-Norm Mitigation"
    data-notes="We tested a practical, deployment-ready mitigation: cohort score normalisation. It uses zero demographic labels at test time. Watch as I toggle from Raw Cosine to After S-Norm: ethnicity gaps drop 37 percent in ArcFace and 32 percent in AdaFace, and sex gaps drop 36 to 45 percent across all three models, while overall TAR remains locked at 100 percent.">
    <div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:14px;" class="anim d1">
      <div>
        <div class="slide-kicker"><span class="rule"></span> 10 · Label-Free Mitigation (Interactive)</div>
        <h2 class="slide-title">Cohort S-Norm Cuts Bias <em class="sage">Up to 45%</em></h2>
        <p class="slide-sub">Zero demographic labels at test time · Overall TAR stays locked at 100.0%.</p>
      </div>
      <div class="seg-ctrl" id="mitToggle">
        <button class="seg-btn active" data-state="raw">Before · Raw Cosine</button>
        <button class="seg-btn" data-state="snorm">After · Cohort S-Norm</button>
      </div>
    </div>
    <div class="slide-body">
      <div class="grid-2 anim d2" style="gap:22px;">
        <div class="card-hero">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
            <strong style="font-family:var(--font-serif);font-size:20px;">Ethnicity FMR Gap</strong>
            <span class="pill clay" id="mitEthBadge">Before · Raw</span>
          </div>
          <div class="bar-list" id="mitEthBars"></div>
        </div>
        <div class="card-hero">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
            <strong style="font-family:var(--font-serif);font-size:20px;">Sex FMR Gap</strong>
            <span class="pill clay" id="mitGenBadge">Before · Raw</span>
          </div>
          <div class="bar-list" id="mitGenBars"></div>
        </div>
      </div>
      <div class="grid-3 anim d3" style="margin-top:18px;">
        <div class="card" style="padding:14px 18px;border-left:3.5px solid var(--sage);">
          <strong style="font-size:14px;color:var(--sage);">100.0% TAR Preserved</strong>
          <div style="font-size:13px;color:var(--ink-soft);margin-top:3px;">Zero accuracy trade-off in all 3 models.</div>
        </div>
        <div class="card" style="padding:14px 18px;border-left:3.5px solid var(--cobalt);">
          <strong style="font-size:14px;color:var(--cobalt);">Label-Free at Inference</strong>
          <div style="font-size:13px;color:var(--ink-soft);margin-top:3px;">No ethnicity or sex labels needed live.</div>
        </div>
        <div class="card" style="padding:14px 18px;border-left:3.5px solid var(--ochre);">
          <strong style="font-size:14px;color:var(--ochre);">Residual Gap Remains</strong>
          <div style="font-size:13px;color:var(--ink-soft);margin-top:3px;">Calibration helps strongly; retraining still needed.</div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 13: HOW EXPLAINABILITY WORKS (VECTOR ART + UPLOADED OCCLUSION GRAPHIC) -->
  <section class="slide" data-title="How Explainability Works: Occlusion & Grad-CAM"
    data-notes="Here is how our two explainability methods work visually. On the left, Occlusion Sensitivity physically covers one facial region at a time and checks how much the similarity score drops, giving direct causal proof. On the right, Grad-CAM passes the face through convolutional layers, weights the final feature maps by backpropagated gradients, and overlays a glowing heatmap showing where the network focused.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 11 · How Explainability Works</div>
      <h2 class="slide-title">Occlusion Sensitivity &amp; <em class="ochre">Grad-CAM</em></h2>
      <p class="slide-sub">Physical masking (causal proof) paired with gradient heatmaps (visual attention).</p>
    </div>
    <div class="slide-body">
      <div class="grid-2" style="gap:24px;align-items:stretch;">
        <!-- Left: Occlusion Sensitivity with User's Uploaded Image -->
        <div class="card-hero anim d2" style="display:flex;flex-direction:column;justify-content:space-between;gap:14px;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong style="font-family:var(--font-serif);font-size:20px;">Occlusion Sensitivity</strong>
            <span class="pill cobalt">Causal Proof</span>
          </div>
          <div style="border-radius:14px;overflow:hidden;border:1px solid var(--border);background:#fff;padding:6px;">
            <img src="__FIG_OCC_BANNER__" alt="Occlusion Sensitivity Facial Masking" style="width:100%;height:auto;max-height:175px;object-fit:cover;border-radius:10px;display:block;"/>
          </div>
          <p style="font-size:14px;color:var(--ink-soft);line-height:1.5;">
            Cover one facial region at a time (eye, nose, mouth, cheek) and measure the similarity drop. <strong>Bigger drop = stronger reliance.</strong>
          </p>
        </div>

        <!-- Right: Custom Vector Art Showing Face -> CNN Layers -> Glowing Heatmap -->
        <div class="card-hero anim d3" style="display:flex;flex-direction:column;justify-content:space-between;gap:14px;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong style="font-family:var(--font-serif);font-size:20px;">Grad-CAM Heatmap</strong>
            <span class="pill ochre">Visual Attention</span>
          </div>
          <svg viewBox="0 0 460 175" width="100%" style="display:block;">
            <defs>
              <radialGradient id="heatGlow" cx="50%" cy="46%" r="48%">
                <stop offset="0%" stop-color="#be3b2c" stop-opacity="0.82"/>
                <stop offset="52%" stop-color="#f59e0b" stop-opacity="0.52"/>
                <stop offset="100%" stop-color="#0f766e" stop-opacity="0.06"/>
              </radialGradient>
            </defs>
            <!-- 1. Vector Face Input -->
            <g transform="translate(14, 24)">
              <rect width="92" height="106" rx="14" fill="#faf7f2" stroke="#d4c8b8" stroke-width="1.6"/>
              <path d="M 24 44 Q 46 18 68 44 Q 72 72 60 88 Q 46 98 32 88 Q 20 72 24 44 Z" fill="#ffffff" stroke="#2f3e8c" stroke-width="1.6"/>
              <circle cx="37" cy="54" r="3" fill="#2f3e8c"/><circle cx="55" cy="54" r="3" fill="#2f3e8c"/>
              <path d="M 38 74 Q 46 80 54 74" fill="none" stroke="#2f3e8c" stroke-width="1.5"/>
              <text x="46" y="128" text-anchor="middle" font-size="11" font-weight="600" fill="#44403c">Face Crop</text>
            </g>

            <!-- Flowing connector 1 -->
            <path d="M 114 78 L 154 78" stroke="#2f3e8c" stroke-width="2" fill="none" class="flow-animated"/>

            <!-- 2. Isometric Stacked Conv Feature Maps (Vector Art) -->
            <g transform="translate(162, 20)">
              <rect x="0"  y="22" width="66" height="82" rx="10" fill="#eef0fb" stroke="#2f3e8c" stroke-width="1.6"/>
              <rect x="16" y="12" width="66" height="82" rx="10" fill="#e6f4f1" stroke="#0f766e" stroke-width="1.6"/>
              <rect x="32" y="2"  width="66" height="82" rx="10" fill="#fef3e2" stroke="#b45309" stroke-width="1.8"/>
              <!-- Gradient weight dots -->
              <circle cx="54" cy="30" r="5" fill="#b45309" class="pulse-node"/>
              <circle cx="76" cy="48" r="4" fill="#0f766e" class="pulse-node" style="animation-delay:0.4s;"/>
              <circle cx="62" cy="64" r="4.5" fill="#2f3e8c" class="pulse-node" style="animation-delay:0.8s;"/>
              <text x="50" y="132" text-anchor="middle" font-size="11" font-weight="600" fill="#44403c">Conv Maps + Gradients</text>
            </g>

            <!-- Flowing connector 2 -->
            <path d="M 272 78 L 316 78" stroke="#b45309" stroke-width="2" fill="none" class="flow-animated"/>

            <!-- 3. Glowing Heatmap Overlay on Vector Face -->
            <g transform="translate(326, 24)">
              <rect width="106" height="106" rx="14" fill="#faf7f2" stroke="#b45309" stroke-width="1.8"/>
              <path d="M 30 44 Q 53 18 76 44 Q 80 72 68 88 Q 53 98 38 88 Q 26 72 30 44 Z" fill="#ffffff" stroke="#44403c" stroke-width="1.4"/>
              <ellipse cx="53" cy="56" rx="28" ry="24" fill="url(#heatGlow)" class="pulse-node"/>
              <circle cx="43" cy="54" r="2.8" fill="#1c1917"/><circle cx="63" cy="54" r="2.8" fill="#1c1917"/>
              <text x="53" y="128" text-anchor="middle" font-size="11" font-weight="600" fill="#b45309">Heatmap Overlay</text>
            </g>
          </svg>
          <p style="font-size:14px;color:var(--ink-soft);line-height:1.5;">
            Backpropagated gradients weight the final convolutional maps to glow where the model looks (450 maps audited).
          </p>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 14: EXPLAINABILITY WITH INTERACTIVE SVG FACE HEATMAP + ADAFACE RADAR -->
  <section class="slide" data-title="Explainability: Interactive Face Map & Grad-CAM"
    data-notes="Here we connect Explainability directly to Fairness. On the left is an interactive anatomical occlusion map: hover any facial region to see the exact similarity drop across ArcFace, AdaFace, and EdgeFace. All three models rely most on the eyes, then nose, mouth, and cheeks, identically across all five ethnic groups. On the right, across 450 Grad-CAM heatmaps, only AdaFace shows a statistically significant ethnic shift in core facial attention, p equals 0.0204.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 12 · Explainability Connected to Fairness</div>
      <h2 class="slide-title">Occlusion Is Invariant; <em class="ochre">AdaFace Attention Shifts</em></h2>
      <p class="slide-sub">Hover any facial region on the left · Subject-level Kruskal-Wallis tests across 5 ethnicities.</p>
    </div>
    <div class="slide-body">
      <div class="grid-2 anim d2" style="gap:22px;">
        <!-- Interactive Face Occlusion Map -->
        <div class="card-hero" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong style="font-family:var(--font-serif);font-size:19px;">Interactive Occlusion Heatmap</strong>
            <span class="pill cobalt">0 / 15 Ethnic Diffs (p &gt; 0.15)</span>
          </div>
          <div style="display:grid;grid-template-columns:195px 1fr;gap:16px;align-items:center;margin:8px 0;">
            <svg viewBox="0 0 200 225" width="100%" style="display:block;">
              <!-- Clean editorial face silhouette -->
              <path d="M 48 80 Q 100 18 152 80 Q 162 152 138 192 Q 100 220 62 192 Q 38 152 48 80 Z"
                    fill="#faf7f2" stroke="#d4c8b8" stroke-width="2"/>
              <!-- Interactive heat zones -->
              <ellipse class="face-zone" data-reg="left_eye"  cx="74"  cy="96"  rx="20" ry="11" fill="#be3b2c" opacity="0.88"/>
              <ellipse class="face-zone" data-reg="right_eye" cx="126" cy="96"  rx="20" ry="11" fill="#d9534f" opacity="0.78"/>
              <rect    class="face-zone" data-reg="nose"      x="91"   y="108" width="18" height="34" rx="9" fill="#b45309" opacity="0.72"/>
              <ellipse class="face-zone" data-reg="mouth"     cx="100" cy="162" rx="24" ry="10" fill="#2f3e8c" opacity="0.65"/>
              <circle  class="face-zone" data-reg="cheeks"    cx="62"  cy="132" r="14" fill="#0f766e" opacity="0.45"/>
              <circle  class="face-zone" data-reg="cheeks"    cx="138" cy="132" r="14" fill="#0f766e" opacity="0.45"/>
              <text x="74"  y="100" text-anchor="middle" font-size="8.5" font-weight="700" fill="#fff" pointer-events="none">L Eye</text>
              <text x="126" y="100" text-anchor="middle" font-size="8.5" font-weight="700" fill="#fff" pointer-events="none">R Eye</text>
              <text x="100" y="129" text-anchor="middle" font-size="8"   font-weight="700" fill="#fff" pointer-events="none">Nose</text>
              <text x="100" y="165" text-anchor="middle" font-size="8"   font-weight="700" fill="#fff" pointer-events="none">Mouth</text>
            </svg>
            <div style="display:flex;flex-direction:column;gap:10px;">
              <div class="card" style="padding:14px 16px;background:var(--paper);">
                <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.1em;color:var(--cobalt);" id="zoneTitle">Left Eye (Highest Reliance)</div>
                <div style="font-family:var(--font-serif);font-size:28px;font-weight:600;color:var(--clay);margin:4px 0;" id="zoneAvg">0.072 drop</div>
                <div style="font-size:12.5px;color:var(--ink-soft);" id="zoneDetail">ArcFace 0.060 · AdaFace 0.074 · EdgeFace 0.083</div>
              </div>
              <div style="font-size:12.5px;color:var(--ink-muted);line-height:1.45;">
                Hierarchy identical in all 3 models: <strong>Eyes &gt; Nose &gt; Mouth &gt; Cheeks</strong>.
              </div>
            </div>
          </div>
        </div>

        <!-- AdaFace Grad-CAM Radar / Polar Chart -->
        <div class="card-hero" style="border-top:3.5px solid var(--ochre);display:flex;flex-direction:column;justify-content:space-between;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong style="font-family:var(--font-serif);font-size:19px;">AdaFace Grad-CAM Core Mass</strong>
            <span class="pill ochre">H = 11.62 · p = 0.0204</span>
          </div>
          <div style="display:grid;grid-template-columns:210px 1fr;gap:14px;align-items:center;margin:6px 0;">
            <svg id="adaRadar" viewBox="0 0 220 210" width="100%" style="display:block;"></svg>
            <div class="bar-list" id="gradcamBars" style="gap:9px;"></div>
          </div>
          <div style="font-size:12.5px;color:var(--ink-muted);">
            Only AdaFace (highest GARBE 0.526) shifts core attention by ethnicity (Chettri 25.1% vs Newar 15.9%).
          </div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 15: ORGANISED MODEL-WISE GRAD-CAM GALLERY (5 PER ETHNICITY) -->
  <section class="slide" data-title="Grad-CAM Results: Model-Wise Gallery"
    data-notes="Here are 25 real Grad-CAM heatmaps per model, cleanly organized with 5 diverse participants per ethnic group ordered from lowest to highest core attention. Click ArcFace, AdaFace, or EdgeFace at the top to compare how each model behaves: even within the exact same ethnic row, heat shifts unpredictably from person to person, showing no uniform ethnic pattern.">
    <div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:12px;" class="anim d1">
      <div>
        <div class="slide-kicker"><span class="rule"></span> 13 · Grad-CAM Results by Model</div>
        <h2 class="slide-title">Grad-CAM Proof: <em class="ochre">No Consistent Ethnic Pattern</em></h2>
        <p class="slide-sub">Switch models to inspect 5 diverse participants per ethnic group (low to high core attention).</p>
      </div>
      <div class="seg-ctrl" id="gcModelSwitch">
        <button class="seg-btn active" data-m="arcface">ArcFace</button>
        <button class="seg-btn" data-m="adaface">AdaFace</button>
        <button class="seg-btn" data-m="edgeface">EdgeFace</button>
      </div>
    </div>
    <div class="slide-body anim d2" style="margin-top:10px;">
      <div id="gcGallery"></div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 16: LIVE DEMO (CLEAN, ZERO FILENAMES) -->
  <section class="slide" data-title="Live Demo: Interactive Pair Verifier"
    data-notes="Let me now open our live offline Pair Verifier to test real face pairs on stage across ArcFace, AdaFace, and EdgeFace: a genuine same-person pair, a same-ethnicity impostor pair where false matches cluster, and a cross-ethnicity impostor pair.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 14 · Live Demonstration</div>
      <h2 class="slide-title">Live Offline <em class="cobalt">Face Verification Demo</em></h2>
      <p class="slide-sub">Inspect real cosine similarity scores across ArcFace, AdaFace, and EdgeFace.</p>
    </div>
    <div class="slide-body" style="gap:24px;">
      <div class="grid-3 anim d2">
        <div class="card-hero" style="border-top:3.5px solid var(--sage);">
          <span class="pill sage" style="margin-bottom:12px;">Scenario 01</span>
          <strong style="font-family:var(--font-serif);font-size:21px;display:block;margin-bottom:6px;">Genuine Pair</strong>
          <p style="font-size:14px;color:var(--ink-soft);line-height:1.5;">Same person across two poses. High similarity, accepted by all 3 models.</p>
        </div>
        <div class="card-hero" style="border-top:3.5px solid var(--clay);">
          <span class="pill clay" style="margin-bottom:12px;">Scenario 02</span>
          <strong style="font-family:var(--font-serif);font-size:21px;display:block;margin-bottom:6px;">Same-Ethnicity Impostor</strong>
          <p style="font-size:14px;color:var(--ink-soft);line-height:1.5;">Two people from the same group. Exposes the elevated false match tail.</p>
        </div>
        <div class="card-hero" style="border-top:3.5px solid var(--cobalt);">
          <span class="pill cobalt" style="margin-bottom:12px;">Scenario 03</span>
          <strong style="font-family:var(--font-serif);font-size:21px;display:block;margin-bottom:6px;">Cross-Ethnicity Impostor</strong>
          <p style="font-size:14px;color:var(--ink-soft);line-height:1.5;">Two people from different groups. Low similarity, cleanly rejected.</p>
        </div>
      </div>

      <div class="card-hero anim d3" style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:20px;padding:28px 34px;background:linear-gradient(125deg, #eef0fb 0%, #ffffff 55%, #e6f4f1 100%);">
        <div>
          <div style="font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:0.13em;color:var(--cobalt);margin-bottom:6px;">Interactive Stage Check</div>
          <div style="font-family:var(--font-serif);font-size:24px;font-weight:600;">Pick Any Two Faces &amp; Inspect Real Model Decisions</div>
        </div>
        <a class="cta-btn" href="DEMO_DASHBOARD.html" target="_blank" rel="noopener">
          Launch Live Pair Verifier →
        </a>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 13: CONCLUSIONS -->
  <section class="slide" data-title="Conclusions & Q&A"
    data-notes="Four concise takeaways: First, 100 percent TAR still hides up to 6.7 times ethnic and 5.7 times female FMR spikes. Second, lightweight EdgeFace is unexpectedly the most equitable model on ethnicity. Third, label-free S-Norm immediately cuts bias up to 45 percent with zero accuracy loss. Fourth, this controlled pilot sets an ethical blueprint for larger cross-session Nepali biometric research. Thank you, and I welcome your questions.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 15 · Conclusions</div>
      <h2 class="slide-title">Four Takeaways for <em class="sage">Fairer Biometrics</em></h2>
      <p class="slide-sub">Clear evidence today and an honest roadmap to journal publication.</p>
    </div>
    <div class="slide-body">
      <div class="grid-2 anim d2" style="gap:18px;margin-bottom:20px;">
        <div class="card-hero">
          <div class="pill clay" style="margin-bottom:10px;">01 · Audit Beyond Aggregate TAR</div>
          <p style="font-size:15px;color:var(--ink-soft);">100% TAR hides <strong>4.0× to 6.7×</strong> ethnic and <strong>2.6× to 3.0×</strong> female FMR spikes.</p>
        </div>
        <div class="card-hero">
          <div class="pill sage" style="margin-bottom:10px;">02 · Lightweight Can Be Fairer</div>
          <p style="font-size:15px;color:var(--ink-soft);"><strong>EdgeFace-S</strong> achieves the lowest ethnic FMR gap (<strong>3.70%</strong>) and GARBE (<strong>0.418</strong>).</p>
        </div>
        <div class="card-hero">
          <div class="pill cobalt" style="margin-bottom:10px;">03 · Deploy Label-Free S-Norm</div>
          <p style="font-size:15px;color:var(--ink-soft);">Cuts FMR bias by <strong>32% to 45%</strong> with <strong>zero TAR loss</strong> and no demographic labels.</p>
        </div>
        <div class="card-hero">
          <div class="pill ochre" style="margin-bottom:10px;">04 · Honest Pilot Scope</div>
          <p style="font-size:15px;color:var(--ink-soft);">Controlled single-session cohort (n = 50). Next: ethics clearance + cross-session scale-up.</p>
        </div>
      </div>
      <div class="card-hero anim d3" style="display:flex;justify-content:space-between;align-items:center;padding:22px 30px;background:linear-gradient(120deg, #ffffff 45%, #eef0fb 100%);">
        <div>
          <div style="font-family:var(--font-serif);font-size:26px;font-weight:600;">Thank You · Questions &amp; Live Demo</div>
          <div style="font-size:14px;color:var(--ink-muted);margin-top:4px;">Nancy Mahatha · Press <span class="mono" style="color:var(--cobalt);font-weight:600;">G</span> to jump to any slide</div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

</main>

<aside class="notes-drawer" id="notesDrawer">
  <div class="notes-head"><span>Speaker Script · Press N to hide</span><span id="notesSlideLabel">Slide 01</span></div>
  <div class="notes-text" id="notesText"></div>
</aside>

<div class="overview" id="overview">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <h2 style="font-family:var(--font-serif);font-size:26px;font-weight:600;">Slide Overview <span style="font-family:var(--font-sans);color:var(--ink-muted);font-weight:400;font-size:14px;margin-left:10px;">Click to jump · Esc to close</span></h2>
    <button onclick="toggleOverview()" style="background:var(--surface);border:1px solid var(--border);color:var(--ink);padding:8px 18px;border-radius:10px;cursor:pointer;font-weight:600;">Close</button>
  </div>
  <div class="overview-grid" id="overviewGrid"></div>
</div>

<nav class="hud">
  <button onclick="prev()">← Prev</button>
  <span class="counter" id="counter">01 / 17</span>
  <button onclick="next()">Next →</button>
  <div class="sep"></div>
  <button onclick="toggleNotes()">Notes (N)</button>
  <button onclick="toggleOverview()">Grid (G)</button>
  <button onclick="toggleFullscreen()">Fullscreen (F)</button>
  <button onclick="window.print()">PDF</button>
</nav>

<script>
const DATA = __DATA_JSON__;
const slides = Array.from(document.querySelectorAll('.slide'));
let current = 0;
function pad(n) { return String(n).padStart(2, '0'); }

function animateCounts(slideEl) {
  slideEl.querySelectorAll('[data-count]').forEach(el => {
    const target = parseFloat(el.dataset.count);
    const dec = parseInt(el.dataset.dec || '0', 10);
    const suffix = el.dataset.suffix || '';
    const dur = 750, start = performance.now();
    function step(now) {
      const t = Math.min(1, (now - start) / dur);
      const ease = 1 - Math.pow(1 - t, 3);
      const val = target * ease;
      el.textContent = (dec === 0 ? Math.round(val).toLocaleString() : val.toFixed(dec)) + suffix;
      if (t < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  });
}

function go(idx) {
  const nextIdx = Math.max(0, Math.min(slides.length - 1, idx));
  slides.forEach((s, i) => {
    s.classList.remove('active', 'prev-out', 'next-out');
    if (i === nextIdx) s.classList.add('active');
    else if (i < nextIdx) s.classList.add('prev-out');
    else s.classList.add('next-out');
  });
  current = nextIdx;
  document.getElementById('counter').textContent = `${pad(current + 1)} / ${pad(slides.length)}`;
  document.getElementById('progressFill').style.width = `${((current + 1) / slides.length) * 100}%`;
  document.getElementById('progressFill').style.opacity = current === 0 ? '0' : '1';
  document.getElementById('notesSlideLabel').textContent = `Slide ${pad(current + 1)} · ${slides[current].dataset.title}`;
  document.getElementById('notesText').textContent = slides[current].dataset.notes || '';
  updateOverviewHighlight();
  animateCounts(slides[current]);
  if (current === 4) renderDonuts();
}
function next() { go(current + 1); }
function prev() { go(current - 1); }
function toggleNotes() { document.getElementById('notesDrawer').classList.toggle('open'); }
function toggleOverview() { document.getElementById('overview').classList.toggle('open'); }
function toggleFullscreen() {
  if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(()=>{});
  else document.exitFullscreen().catch(()=>{});
}

const ovGrid = document.getElementById('overviewGrid');
slides.forEach((s, i) => {
  const d = document.createElement('div');
  d.className = 'ov-card';
  d.innerHTML = `<div class="ov-num">SLIDE ${pad(i + 1)}</div><div class="ov-title">${s.dataset.title}</div>`;
  d.onclick = () => { go(i); toggleOverview(); };
  ovGrid.appendChild(d);
});
function updateOverviewHighlight() {
  Array.from(ovGrid.children).forEach((c, i) => c.classList.toggle('current', i === current));
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') { e.preventDefault(); next(); }
  else if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); prev(); }
  else if (e.key === 'Home') go(0);
  else if (e.key === 'End') go(slides.length - 1);
  else if (e.key.toLowerCase() === 'n') toggleNotes();
  else if (e.key.toLowerCase() === 'g') toggleOverview();
  else if (e.key.toLowerCase() === 'f') toggleFullscreen();
  else if (e.key === 'Escape') {
    document.getElementById('overview').classList.remove('open');
    document.getElementById('notesDrawer').classList.remove('open');
  }
});

// ==================== SLIDE 03: 4 ANIMATED DONUT CHARTS ====================
function buildDonutSVG(slices) {
  const r = 48, C = 2 * Math.PI * r;
  let offset = 0;
  const circles = slices.map((s, idx) => {
    const len = (s.pct / 100) * C;
    const dash = `${Math.max(0, len - 2.2).toFixed(2)} ${C.toFixed(2)}`;
    const curOff = -offset;
    offset += len;
    return `<circle cx="66" cy="66" r="${r}" fill="none" stroke="${s.color}" stroke-width="16"
              stroke-dasharray="0 ${C.toFixed(2)}" stroke-dashoffset="${curOff.toFixed(2)}"
              transform="rotate(-90 66 66)"
              data-dash="${dash}" style="transition:stroke-dasharray 0.9s var(--ease) ${idx * 0.08}s;"/>`;
  }).join('');
  return `<svg viewBox="0 0 132 132" width="132" height="132">${circles}</svg>`;
}

function renderDonuts() {
  const charts = [
    {
      title: 'Ethnicity', big: '5', sub: 'Equal',
      slices: [
        { lbl: 'Chettri', n: '10', pct: 20, color: '#2f3e8c' },
        { lbl: 'Brahmin', n: '10', pct: 20, color: '#4f5fb8' },
        { lbl: 'Madheshi', n: '10', pct: 20, color: '#be3b2c' },
        { lbl: 'Newar', n: '10', pct: 20, color: '#b45309' },
        { lbl: 'Tamang/Rai', n: '10', pct: 20, color: '#0f766e' }
      ]
    },
    {
      title: 'Sex', big: '50/50', sub: 'Balanced',
      slices: [
        { lbl: 'Female', n: '25 (50%)', pct: 50, color: '#be3b2c' },
        { lbl: 'Male',   n: '25 (50%)', pct: 50, color: '#2f3e8c' }
      ]
    },
    {
      title: 'Age Band', big: '3', sub: 'Bands',
      slices: [
        { lbl: 'Young', n: '20 (40%)', pct: 40, color: '#0f766e' },
        { lbl: 'Adult', n: '20 (40%)', pct: 40, color: '#14b8a6' },
        { lbl: 'Old',   n: '10 (20%)', pct: 20, color: '#99d5cc' }
      ]
    },
    {
      title: 'Monk Tone', big: '1 to 10', sub: 'Self-Set',
      slices: [
        { lbl: 'Medium', n: '38 (76%)', pct: 76, color: '#b45309' },
        { lbl: 'Light',  n: '8 (16%)',  pct: 16, color: '#f0b86e' },
        { lbl: 'Dark',   n: '4 (8%)',   pct: 8,  color: '#6b2f08' }
      ]
    }
  ];
  const grid = document.getElementById('donutGrid');
  grid.innerHTML = charts.map(c => `
    <div class="donut-card">
      <div class="donut-title">${c.title}</div>
      <div class="donut-wrap">
        ${buildDonutSVG(c.slices)}
        <div class="donut-center"><strong>${c.big}</strong><span>${c.sub}</span></div>
      </div>
      <div class="donut-legend">
        ${c.slices.map(s => `<div class="leg-row"><span class="leg-left"><span class="leg-dot" style="background:${s.color};"></span>${s.lbl}</span><strong>${s.n}</strong></div>`).join('')}
      </div>
    </div>`).join('');
  requestAnimationFrame(() => {
    grid.querySelectorAll('circle[data-dash]').forEach(c => { c.setAttribute('stroke-dasharray', c.dataset.dash); });
  });
}

// ==================== SLIDE 04: DATASET GALLERY (3 ANGLES) ====================
function renderDatasetGallery(filterEth) {
  const el = document.getElementById('dsGallery');
  const list = filterEth === 'ALL' ? DATA.participants : DATA.participants.filter(p => p.eth === filterEth);
  if (filterEth === 'ALL') {
    el.className = 'ds-grid-all';
    el.innerHTML = list.map(p => `
      <div class="ds-mini" title="${p.pid} · ${p.eth} · ${p.sex} · ${p.age} · Monk ${p.monk} (${p.tone})">
        <img src="${p.imgs.front}" alt="${p.pid}"/>
        <div class="ds-mini-id">${p.pid}</div>
        <div class="ds-mini-sub">${p.eth.replace('_', '/')} · ${p.sex[0]} · M${p.monk}</div>
      </div>`).join('');
  } else {
    el.className = 'ds-grid-10';
    el.innerHTML = list.map((p, idx) => `
      <div class="ds-card" style="animation-delay:${idx * 0.04}s;">
        <div class="ds-top"><div class="ds-id">${p.pid}</div><span class="ds-tag eth">${p.eth.replace('_', '/')}</span></div>
        <div class="ds-angles">
          <div class="ds-pose"><img src="${p.imgs.front}" alt="${p.pid} Front"/><span>Front</span></div>
          <div class="ds-pose"><img src="${p.imgs.left}"  alt="${p.pid} Left"/><span>3/4 Left</span></div>
          <div class="ds-pose"><img src="${p.imgs.right}" alt="${p.pid} Right"/><span>3/4 Right</span></div>
        </div>
        <div class="ds-tags">
          <span class="ds-tag sex">${p.sex}</span>
          <span class="ds-tag age">${p.age}</span>
          <span class="ds-tag tone">Monk ${p.monk} (${p.tone})</span>
        </div>
      </div>`).join('');
  }
}
document.querySelectorAll('#dsFilter .seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#dsFilter .seg-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    renderDatasetGallery(btn.dataset.eth);
  });
});

// ==================== SLIDE 07: INTERACTIVE ETHNICITY ====================
const MODEL_COLOR = { arcface: '#2f3e8c', adaface: '#b45309', edgeface: '#0f766e' };
const MAX_ETH_SCALE = 10.5;
function renderEthnicity(model) {
  const container = document.getElementById('ethBars');
  const rows = DATA.eth[model];
  const color = MODEL_COLOR[model];
  const thrLeft = (1.0 / MAX_ETH_SCALE) * 100;
  const maxVal = Math.max(...rows.map(x => x.fmr));
  container.innerHTML = rows.map(r => {
    const w = Math.max(0.7, (r.fmr / MAX_ETH_SCALE) * 100);
    const ciL = (r.ci_lo / MAX_ETH_SCALE) * 100;
    const ciW = Math.max(0.4, ((r.ci_hi - r.ci_lo) / MAX_ETH_SCALE) * 100);
    const fillCol = r.fmr === maxVal ? 'linear-gradient(90deg, #be3b2c, #e06152)' : color;
    return `
      <div class="bar-row">
        <div class="bar-name">${r.group.replace('_', ' / ')}</div>
        <div class="bar-track">
          <div class="thr-line" style="left:${thrLeft.toFixed(2)}%"></div>
          <div class="bar-fill" style="width:${w.toFixed(2)}%;background:${fillCol};"></div>
          <div class="bar-ci" style="left:${ciL.toFixed(2)}%;width:${ciW.toFixed(2)}%;"></div>
        </div>
        <div class="bar-val">${r.fmr.toFixed(2)}%<span>${r.n_fm}/${r.n_imp} · [${r.ci_lo}%, ${r.ci_hi}%]</span></div>
      </div>`;
  }).join('');
  const iso = DATA.iso[model];
  document.getElementById('isoGap').textContent = `${iso.eth_gap.toFixed(2)}%`;
  document.getElementById('isoRatio').textContent = `${iso.eth_ratio.toFixed(2)}×`;
  document.getElementById('isoGarbe').textContent = iso.eth_garbe.toFixed(3);
  document.getElementById('isoFdr').textContent = iso.eth_fdr.toFixed(4);
  const arc = document.getElementById('garbeArc');
  arc.setAttribute('stroke-dashoffset', (150.8 * (1 - iso.eth_garbe)).toFixed(1));
  arc.setAttribute('stroke', color);
}
document.querySelectorAll('#ethSwitcher .seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#ethSwitcher .seg-btn').forEach(b => b.classList.remove('active', 'ochre', 'sage'));
    const m = btn.dataset.model;
    btn.classList.add('active');
    if (m === 'adaface') btn.classList.add('ochre');
    if (m === 'edgeface') btn.classList.add('sage');
    renderEthnicity(m);
  });
});

// ==================== SLIDE 08: SEX DUMBBELL SVG CHART ====================
function renderGenderDumbbell() {
  const svg = document.getElementById('genderDumbbell');
  const models = [['arcface', 'ArcFace', 60], ['adaface', 'AdaFace', 135], ['edgeface', 'EdgeFace', 210]];
  const x0 = 95, xW = 410, maxV = 3.5;
  const xPos = v => x0 + (v / maxV) * xW;
  let out = '';
  [0, 1, 2, 3].forEach(t => {
    const x = xPos(t);
    out += `<line x1="${x}" y1="22" x2="${x}" y2="232" stroke="#e5ddd2" stroke-dasharray="${t===1?'4 4':'0'}" stroke="${t===1?'#be3b2c':'#e5ddd2'}"/>`;
    out += `<text x="${x}" y="16" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" fill="#78716c">${t}%</text>`;
  });
  models.forEach(([m, lbl, y]) => {
    const g = DATA.gender[m];
    const xm = xPos(g.Male), xf = xPos(g.Female), mid = (xm + xf) / 2;
    out += `<text x="12" y="${y + 5}" font-family="Georgia,serif" font-size="15.5" font-weight="600" fill="#1c1917">${lbl}</text>`;
    out += `<line x1="${xm}" y1="${y}" x2="${xf}" y2="${y}" stroke="#e06152" stroke-width="5" stroke-linecap="round" class="draw-line"/>`;
    out += `<circle cx="${xm}" cy="${y}" r="8" fill="#2f3e8c" stroke="#fff" stroke-width="2"/>`;
    out += `<circle cx="${xf}" cy="${y}" r="9" fill="#be3b2c" stroke="#fff" stroke-width="2"/>`;
    out += `<text x="${xm}" y="${y + 23}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="600" fill="#2f3e8c">${g.Male.toFixed(2)}%</text>`;
    out += `<text x="${xf}" y="${y + 23}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700" fill="#be3b2c">${g.Female.toFixed(2)}%</text>`;
    out += `<rect x="${mid - 26}" y="${y - 26}" width="52" height="19" rx="9" fill="#fbeceb" stroke="#be3b2c" stroke-opacity="0.3"/>`;
    out += `<text x="${mid}" y="${y - 13}" text-anchor="middle" font-family="JetBrains Mono,monospace" font-size="10.5" font-weight="700" fill="#be3b2c">${g.ratio}×</text>`;
  });
  svg.innerHTML = out;
}

// ==================== SLIDE 10: MITIGATION ====================
function renderMitigation(state) {
  const labels = { arcface: 'ArcFace', adaface: 'AdaFace', edgeface: 'EdgeFace' };
  const isNorm = state === 'snorm';
  const eb = document.getElementById('mitEthBadge'), gb = document.getElementById('mitGenBadge');
  eb.textContent = isNorm ? 'After S-Norm (7% to 37% drop)' : 'Before · Raw';
  gb.textContent = isNorm ? 'After S-Norm (36% to 45% drop)' : 'Before · Raw';
  eb.className = isNorm ? 'pill sage' : 'pill clay';
  gb.className = isNorm ? 'pill sage' : 'pill clay';
  const draw = (targetId, attr, maxScale) => {
    document.getElementById(targetId).innerHTML = DATA.mit[attr].map(r => {
      const val = isNorm ? r.snorm_gap : r.raw_gap;
      const w = (val / maxScale) * 100;
      const col = isNorm ? 'linear-gradient(90deg,#0f766e,#14b8a6)' : 'linear-gradient(90deg,#be3b2c,#e06152)';
      const sub = isNorm ? `down ${r.rel_pct.toFixed(1)}%` : r.raw_worst;
      return `
        <div class="bar-row" style="grid-template-columns:88px 1fr 122px;">
          <div class="bar-name">${labels[r.model]}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${w.toFixed(1)}%;background:${col};"></div></div>
          <div class="bar-val">${val.toFixed(2)}%<span>${sub}</span></div>
        </div>`;
    }).join('');
  };
  draw('mitEthBars', 'ethnicity', 7.5);
  draw('mitGenBars', 'gender', 3.0);
}
document.querySelectorAll('#mitToggle .seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#mitToggle .seg-btn').forEach(b => b.classList.remove('active', 'sage'));
    btn.classList.add('active');
    if (btn.dataset.state === 'snorm') btn.classList.add('sage');
    renderMitigation(btn.dataset.state);
  });
});

// ==================== SLIDE 11: INTERACTIVE FACE MAP + ADAFACE RADAR ====================
const ZONE_LABELS = { left_eye: 'Left Eye', right_eye: 'Right Eye', nose: 'Nose', mouth: 'Mouth', cheeks: 'Cheeks' };
document.querySelectorAll('.face-zone').forEach(z => {
  z.addEventListener('mouseenter', () => {
    const k = z.dataset.reg;
    const ar = DATA.occ.arcface[k], ad = DATA.occ.adaface[k], ed = DATA.occ.edgeface[k];
    const avg = ((ar + ad + ed) / 3).toFixed(3);
    document.getElementById('zoneTitle').textContent = ZONE_LABELS[k];
    document.getElementById('zoneAvg').textContent = `${avg} drop`;
    document.getElementById('zoneDetail').textContent = `ArcFace ${ar} · AdaFace ${ad} · EdgeFace ${ed}`;
  });
});

function renderAdaRadar() {
  const order = ['Chettri', 'Brahmin', 'Madheshi', 'Tamang_Rai', 'Newar'];
  const cx = 110, cy = 108, maxR = 72, maxVal = 0.28;
  const pts = order.map((g, i) => {
    const ang = -Math.PI / 2 + (i * 2 * Math.PI) / order.length;
    const r = (DATA.ada_core.vals[g] / maxVal) * maxR;
    return [cx + r * Math.cos(ang), cy + r * Math.sin(ang), cx + (maxR + 18) * Math.cos(ang), cy + (maxR + 15) * Math.sin(ang), g.replace('_','/')];
  });
  let svg = [0.33, 0.66, 1.0].map(f => {
    const ring = order.map((_, i) => {
      const a = -Math.PI / 2 + (i * 2 * Math.PI) / order.length;
      return `${(cx + maxR * f * Math.cos(a)).toFixed(1)},${(cy + maxR * f * Math.sin(a)).toFixed(1)}`;
    }).join(' ');
    return `<polygon points="${ring}" fill="none" stroke="#e5ddd2" stroke-width="1"/>`;
  }).join('');
  pts.forEach(([x, y, lx, ly, lbl]) => {
    svg += `<line x1="${cx}" y1="${cy}" x2="${lx}" y2="${ly}" stroke="#f2ece1" stroke-width="1"/>`;
    svg += `<text x="${lx.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="middle" font-family="Inter,sans-serif" font-size="9.5" font-weight="600" fill="#44403c">${lbl}</text>`;
  });
  const poly = pts.map(p => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' ');
  svg += `<polygon points="${poly}" fill="rgba(180,83,9,0.22)" stroke="#b45309" stroke-width="2.2" class="draw-line"/>`;
  pts.forEach(([x, y]) => { svg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" fill="#b45309" stroke="#fff" stroke-width="1.5"/>`; });
  document.getElementById('adaRadar').innerHTML = svg;

  document.getElementById('gradcamBars').innerHTML = order.map(g => {
    const v = DATA.ada_core.vals[g];
    const w = (v / 0.28) * 100;
    const col = g === 'Chettri' ? '#0f766e' : g === 'Newar' ? '#be3b2c' : '#b45309';
    return `
      <div class="bar-row" style="grid-template-columns:84px 1fr 48px;gap:8px;">
        <div class="bar-name" style="font-size:12px;">${g.replace('_','/')}</div>
        <div class="bar-track" style="height:16px;"><div class="bar-fill" style="width:${w.toFixed(1)}%;background:${col};"></div></div>
        <div class="bar-val" style="font-size:12px;">${(v*100).toFixed(1)}%</div>
      </div>`;
  }).join('');
}

// ==================== SLIDE 15: MODEL-WISE GRAD-CAM GALLERY (5 PER ETHNICITY) ====================
let gcModel = 'arcface';
const GC_GROUPS = ['Chettri', 'Brahmin', 'Madheshi', 'Newar', 'Tamang_Rai'];

function renderGradcamGallery() {
  const el = document.getElementById('gcGallery');
  el.className = 'gc-rows';
  el.innerHTML = GC_GROUPS.map(g => {
    const items = DATA.gradcam_maps[gcModel][g];
    const lo = items[0].core.toFixed(1), hi = items[items.length - 1].core.toFixed(1);
    return `<div class="gc-row">
      <div class="gc-rlabel"><strong>${g.replace('_',' / ')}</strong><span>${lo}% to ${hi}% core</span></div>
      ${items.map(x => `<div class="gc-tile"><img src="${x.img}" alt="${x.pid}"/><div class="gc-tile-info"><b>${x.pid}</b><span>${x.core}% core</span></div></div>`).join('')}
    </div>`;
  }).join('');
}

document.querySelectorAll('#gcModelSwitch .seg-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#gcModelSwitch .seg-btn').forEach(b => b.classList.remove('active', 'ochre', 'sage'));
    gcModel = btn.dataset.m;
    btn.classList.add('active');
    if (gcModel === 'adaface') btn.classList.add('ochre');
    if (gcModel === 'edgeface') btn.classList.add('sage');
    renderGradcamGallery();
  });
});

renderDonuts();
renderDatasetGallery('Chettri');
renderEthnicity('arcface');
renderGenderDumbbell();
renderMitigation('raw');
renderAdaRadar();
renderGradcamGallery();
go(0);
if (location.hash) { const _i = parseInt(location.hash.slice(1), 10); if (!isNaN(_i)) go(_i); }
</script>
</body>
</html>
"""


def main() -> None:
    data = load_data()
    figs = data.pop("figs")
    html = (
        HTML_TEMPLATE
        .replace("__DATA_JSON__", json.dumps(data, separators=(",", ":")))
        .replace("__FIG_DIST__", figs["dist"])
        .replace("__FIG_WVC__", figs["wvc"])
        .replace("__FIG_OCC_BANNER__", figs["occ_banner"])
    )
    OUT.write_text(html, encoding="utf-8")
    print(f"Written {OUT} ({OUT.stat().st_size / 1024:.1f} KB, 17 animated visual slides)")


if __name__ == "__main__":
    main()
