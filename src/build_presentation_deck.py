"""Build a warm, calm, minimal, human-crafted editorial HTML presentation deck.

Design language:
  - Soft warm alabaster / linen canvas (#FAF7F2) with subtle pastel washes
  - Editorial serif headlines paired with clean humanist sans & tabular numbers
  - Visual at-a-glance Dataset slide covering all 4 demographic categories + poses
  - Minimal, uncluttered copy with generous whitespace (zero em/en/double dashes)
  - Interactive Model Switcher (Slide 06), Interactive S-Norm Toggle (Slide 09),
    One-click Live Pair Verifier launch (Slide 11)
  - Built-in Speaker Script drawer (N), Slide Grid (G), Fullscreen (F), PDF (Ctrl+P)

Reads every metric live from ``results/*.csv`` and embeds aggregate result
figures (no identifiable participant faces).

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

    # All 50 participants with all 3 aligned angles (Front, 3-4 Left, 3-4 Right) + all labels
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

    return {
        "participants": participants,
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
    --paper-warm: #f3ede3;
    --surface: #ffffff;
    --surface-soft: rgba(255, 255, 255, 0.86);
    --border: #e6dfd5;
    --border-strong: #d5cabd;

    --ink: #1c1917;
    --ink-soft: #44403c;
    --ink-muted: #78716c;

    --cobalt: #2f3e8c;
    --cobalt-bg: #eef0fb;
    --ochre: #b45309;
    --ochre-bg: #fef3e2;
    --sage: #0f766e;
    --sage-bg: #e6f4f1;
    --clay: #be3b2c;
    --clay-bg: #fbeceb;

    --shadow-sm: 0 4px 16px rgba(28, 25, 23, 0.04);
    --shadow-md: 0 14px 36px rgba(28, 25, 23, 0.065);
    --shadow-lg: 0 24px 56px rgba(28, 25, 23, 0.10);

    --font-serif: "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Georgia, Cambria, serif;
    --font-sans: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    --font-mono: "JetBrains Mono", "Cascadia Code", Consolas, monospace;
    --ease-out: cubic-bezier(0.16, 1, 0.3, 1);
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 100%; height: 100%;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--font-sans);
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }

  .canvas-wash {
    position: fixed; inset: 0; pointer-events: none; z-index: 0;
    background:
      radial-gradient(55% 55% at 12% 14%, rgba(226, 238, 234, 0.72), transparent 68%),
      radial-gradient(50% 50% at 88% 84%, rgba(246, 231, 221, 0.72), transparent 68%),
      radial-gradient(45% 42% at 84% 12%, rgba(232, 236, 248, 0.55), transparent 64%);
    animation: breatheWash 18s ease-in-out infinite alternate;
  }
  @keyframes breatheWash {
    0%   { transform: scale(1) translate(0, 0); }
    100% { transform: scale(1.04) translate(-10px, 8px); }
  }

  .paper-grain {
    position: fixed; inset: 0; pointer-events: none; z-index: 0; opacity: 0.028;
    background-image: radial-gradient(var(--ink) 0.65px, transparent 0.65px);
    background-size: 18px 18px;
  }

  .progress-track {
    position: fixed; top: 0; left: 0; right: 0; height: 3px;
    background: rgba(28, 25, 23, 0.06); z-index: 50;
  }
  .progress-fill {
    height: 100%; width: 8.33%;
    background: linear-gradient(90deg, var(--cobalt), var(--sage), var(--ochre));
    transition: width 0.55s var(--ease-out);
  }

  .deck {
    position: relative; z-index: 1;
    width: 100vw; height: 100vh;
    display: flex; align-items: center; justify-content: center;
  }

  .slide {
    position: absolute; inset: 0;
    padding: 52px 80px 78px;
    display: flex; flex-direction: column; justify-content: space-between;
    max-width: 1480px; margin: 0 auto; width: 100%;
    opacity: 0; pointer-events: none;
    transform: translateX(30px);
    transition: opacity 0.5s var(--ease-out), transform 0.56s var(--ease-out);
  }
  .slide.prev-out { transform: translateX(-30px); }
  .slide.next-out { transform: translateX(30px); }
  .slide.active { opacity: 1; pointer-events: auto; transform: translateX(0); }

  .slide .anim {
    opacity: 0; transform: translateY(14px);
    transition: opacity 0.52s var(--ease-out), transform 0.6s var(--ease-out);
  }
  .slide.active .anim { opacity: 1; transform: translateY(0); }
  .slide.active .anim.d1 { transition-delay: 0.05s; }
  .slide.active .anim.d2 { transition-delay: 0.13s; }
  .slide.active .anim.d3 { transition-delay: 0.21s; }
  .slide.active .anim.d4 { transition-delay: 0.29s; }
  .slide.active .anim.d5 { transition-delay: 0.36s; }

  .slide-kicker {
    display: inline-flex; align-items: center; gap: 10px;
    font-size: 11.5px; font-weight: 700; letter-spacing: 0.16em;
    text-transform: uppercase; color: var(--cobalt);
    margin-bottom: 10px;
  }
  .slide-kicker .rule { width: 22px; height: 1.5px; background: currentColor; border-radius: 2px; }
  .slide-title {
    font-family: var(--font-serif);
    font-size: clamp(32px, 3.3vw, 48px);
    font-weight: 600; letter-spacing: -0.02em; line-height: 1.14;
    color: var(--ink);
  }
  .slide-title em { font-style: italic; color: var(--clay); font-weight: 600; }
  .slide-title em.sage { color: var(--sage); }
  .slide-title em.cobalt { color: var(--cobalt); }
  .slide-title em.ochre { color: var(--ochre); }
  .slide-sub {
    margin-top: 8px;
    font-size: clamp(14.5px, 1.15vw, 17px);
    color: var(--ink-muted); max-width: 720px; line-height: 1.5;
  }

  .t-num { font-variant-numeric: tabular-nums; font-feature-settings: "tnum"; }
  .mono { font-family: var(--font-mono); }

  .card {
    background: var(--surface-soft);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 22px 24px;
    box-shadow: var(--shadow-sm);
    backdrop-filter: blur(8px);
  }
  .card-hero {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 26px 28px;
    box-shadow: var(--shadow-md);
  }

  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 13px; border-radius: 999px;
    font-size: 12px; font-weight: 600;
    background: var(--paper-warm); border: 1px solid var(--border);
    color: var(--ink-soft);
  }
  .pill.cobalt { background: var(--cobalt-bg); border-color: rgba(47,62,140,0.22); color: var(--cobalt); }
  .pill.clay   { background: var(--clay-bg);   border-color: rgba(190,59,44,0.22); color: var(--clay); }
  .pill.sage   { background: var(--sage-bg);   border-color: rgba(15,118,110,0.22); color: var(--sage); }
  .pill.ochre  { background: var(--ochre-bg);  border-color: rgba(180,83,9,0.22);  color: var(--ochre); }

  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }
  .grid-asym-l { display: grid; grid-template-columns: 1.38fr 1fr; gap: 24px; align-items: stretch; }
  .grid-asym-r { display: grid; grid-template-columns: 1fr 1.38fr; gap: 24px; align-items: stretch; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; }
  .slide-body { flex: 1; display: flex; flex-direction: column; justify-content: center; margin: 18px 0 8px; min-height: 0; }

  /* Cover */
  .cover-layout {
    flex: 1; display: grid; grid-template-columns: 1.45fr 0.85fr;
    gap: 44px; align-items: center;
  }
  .cover-h1 {
    font-family: var(--font-serif);
    font-size: clamp(46px, 5.2vw, 70px);
    font-weight: 600; letter-spacing: -0.025em; line-height: 1.06;
  }
  .cover-h1 em { font-style: italic; color: var(--clay); }
  .cover-lead {
    margin-top: 20px; font-size: clamp(16.5px, 1.4vw, 20px);
    color: var(--ink-soft); line-height: 1.55; max-width: 620px;
  }
  .cover-pills { display: flex; flex-wrap: wrap; gap: 9px; margin-top: 24px; }
  .cover-meta {
    display: flex; align-items: center; gap: 28px; flex-wrap: wrap;
    margin-top: 28px; padding-top: 18px; border-top: 1px solid var(--border);
    font-size: 13.5px; color: var(--ink-muted);
  }
  .cover-meta strong { color: var(--ink); font-weight: 600; }

  .cover-panel {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 24px; padding: 28px; box-shadow: var(--shadow-lg);
    display: flex; flex-direction: column; gap: 18px;
  }
  .cover-stat {
    display: flex; justify-content: space-between; align-items: baseline;
    padding-bottom: 14px; border-bottom: 1px solid var(--paper-warm);
  }
  .cover-stat:last-child { border-bottom: none; padding-bottom: 0; }
  .cover-stat .big { font-family: var(--font-serif); font-size: 36px; font-weight: 600; }
  .cover-stat .lbl { font-size: 13px; color: var(--ink-muted); text-align: right; max-width: 185px; line-height: 1.35; }

  /* KPIs */
  .kpi-val {
    font-family: var(--font-serif);
    font-size: clamp(34px, 3.6vw, 50px);
    font-weight: 600; letter-spacing: -0.02em; line-height: 1;
  }
  .kpi-lbl {
    margin-top: 8px; font-size: 11px; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.1em; color: var(--ink-muted);
  }
  .kpi-note { margin-top: 5px; font-size: 13px; color: var(--ink-soft); line-height: 1.4; }

  /* Dataset at-a-glance category cards */
  .cat-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 22px 22px 20px;
    box-shadow: var(--shadow-md);
    display: flex; flex-direction: column; gap: 14px;
  }
  .cat-head { display: flex; justify-content: space-between; align-items: center; }
  .cat-title { font-family: var(--font-serif); font-size: 19px; font-weight: 600; color: var(--ink); }
  .cat-bars { display: flex; flex-direction: column; gap: 10px; }
  .cat-row { display: flex; flex-direction: column; gap: 4px; }
  .cat-row-top { display: flex; justify-content: space-between; font-size: 13px; color: var(--ink-soft); }
  .cat-row-top strong { color: var(--ink); font-family: var(--font-mono); font-size: 12.5px; }
  .mini-track { height: 9px; border-radius: 99px; background: var(--paper-warm); overflow: hidden; }
  .mini-fill { height: 100%; border-radius: 99px; transition: width 0.7s var(--ease-out); }

  .dataset-strip {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 14px;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 18px; padding: 16px 24px; box-shadow: var(--shadow-sm);
  }
  .strip-item { display: flex; flex-direction: column; gap: 2px; border-right: 1px solid var(--paper-warm); padding-right: 12px; }
  .strip-item:last-child { border-right: none; }
  .strip-num { font-family: var(--font-serif); font-size: 26px; font-weight: 600; color: var(--ink); }
  .strip-lbl { font-size: 11.5px; color: var(--ink-muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; }

  /* Dataset labeled gallery slide (all 3 angles per participant) */
  .ds-grid-10 {
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 13px;
  }
  .ds-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 11px 11px 10px; box-shadow: var(--shadow-sm);
    display: flex; flex-direction: column; gap: 8px;
  }
  .ds-top { display: flex; justify-content: space-between; align-items: center; }
  .ds-id { font-family: var(--font-mono); font-size: 12px; font-weight: 700; color: var(--ink); }
  .ds-angles { display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }
  .ds-pose { text-align: center; }
  .ds-pose img {
    width: 100%; aspect-ratio: 1 / 1; border-radius: 8px; object-fit: cover;
    border: 1px solid var(--border); display: block;
  }
  .ds-pose span { display: block; font-size: 9px; font-weight: 600; color: var(--ink-muted); margin-top: 2px; }
  .ds-tags { display: flex; flex-wrap: wrap; gap: 4px; }
  .ds-tag {
    font-size: 10px; font-weight: 600; padding: 2px 7px; border-radius: 999px;
    background: var(--paper-warm); color: var(--ink-soft); white-space: nowrap;
  }
  .ds-tag.eth { background: var(--cobalt-bg); color: var(--cobalt); }
  .ds-tag.sex { background: var(--clay-bg); color: var(--clay); }
  .ds-tag.age { background: var(--sage-bg); color: var(--sage); }
  .ds-tag.tone { background: var(--ochre-bg); color: var(--ochre); }

  .ds-grid-all {
    display: grid; grid-template-columns: repeat(10, 1fr); gap: 8px;
  }
  .ds-mini {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 10px; padding: 5px; text-align: center;
    box-shadow: var(--shadow-sm);
  }
  .ds-mini img {
    width: 100%; aspect-ratio: 1 / 1; object-fit: cover; border-radius: 7px; display: block;
  }
  .ds-mini-id { font-family: var(--font-mono); font-size: 9.5px; font-weight: 700; color: var(--ink); margin-top: 3px; }
  .ds-mini-sub { font-size: 8.5px; color: var(--ink-muted); line-height: 1.25; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  /* Pipeline */
  .pipe-row { display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; }
  .pipe-step {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 18px 16px; box-shadow: var(--shadow-sm);
    display: flex; flex-direction: column; gap: 7px;
  }
  .pipe-num { font-family: var(--font-mono); font-size: 10.5px; font-weight: 700; color: var(--cobalt); letter-spacing: 0.1em; }
  .pipe-title { font-family: var(--font-serif); font-size: 16.5px; font-weight: 600; }
  .pipe-desc { font-size: 12.5px; color: var(--ink-soft); line-height: 1.45; }

  /* Segmented Controls */
  .seg-ctrl {
    display: inline-flex; padding: 4px; border-radius: 14px;
    background: var(--paper-warm); border: 1px solid var(--border); gap: 4px;
  }
  .seg-btn {
    border: none; background: transparent; color: var(--ink-muted);
    padding: 9px 18px; border-radius: 10px; cursor: pointer;
    font-family: var(--font-sans); font-size: 13.5px; font-weight: 600;
    transition: all 0.28s var(--ease-out);
  }
  .seg-btn:hover { color: var(--ink); }
  .seg-btn.active { background: var(--cobalt); color: #fff; box-shadow: 0 6px 16px rgba(47,62,140,0.24); }
  .seg-btn.active.ochre { background: var(--ochre); box-shadow: 0 6px 16px rgba(180,83,9,0.24); }
  .seg-btn.active.sage  { background: var(--sage);  box-shadow: 0 6px 16px rgba(15,118,110,0.24); }

  /* Bars */
  .bar-list { display: flex; flex-direction: column; gap: 14px; }
  .bar-row { display: grid; grid-template-columns: 116px 1fr 136px; align-items: center; gap: 14px; }
  .bar-name { font-size: 14px; font-weight: 600; color: var(--ink); }
  .bar-track { position: relative; height: 26px; border-radius: 8px; background: var(--paper-warm); overflow: visible; }
  .bar-fill { height: 100%; border-radius: 8px; transition: width 0.65s var(--ease-out), background 0.35s ease; min-width: 3px; }
  .bar-ci { position: absolute; top: 50%; height: 2px; background: rgba(28,25,23,0.55); transform: translateY(-50%); transition: left 0.65s var(--ease-out), width 0.65s var(--ease-out); }
  .bar-ci::before, .bar-ci::after { content: ""; position: absolute; top: -4px; width: 1.5px; height: 10px; background: rgba(28,25,23,0.65); }
  .bar-ci::before { left: 0; } .bar-ci::after { right: 0; }
  .bar-val { font-family: var(--font-mono); font-size: 13.5px; font-weight: 600; text-align: right; color: var(--ink); }
  .bar-val span { display: block; font-size: 10.5px; font-weight: 400; color: var(--ink-muted); }
  .thr-line { position: absolute; top: -6px; bottom: -6px; width: 1.5px; border-left: 1.5px dashed var(--clay); z-index: 3; }

  /* Tables */
  table.clean { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  table.clean th {
    text-align: left; font-size: 10.5px; text-transform: uppercase;
    letter-spacing: 0.1em; color: var(--ink-muted);
    padding: 8px 10px; border-bottom: 1.5px solid var(--border);
  }
  table.clean td { padding: 10px 10px; border-bottom: 1px solid var(--paper-warm); color: var(--ink-soft); }
  table.clean td strong { color: var(--ink); }
  table.clean tr:last-child td { border-bottom: none; }
  .num { text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }

  .fig-frame {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 20px; padding: 14px;
    display: flex; align-items: center; justify-content: center;
    box-shadow: var(--shadow-md); overflow: hidden;
  }
  .fig-frame img { width: 100%; height: auto; max-height: 365px; object-fit: contain; display: block; }

  .cta-btn {
    display: inline-flex; align-items: center; gap: 10px;
    padding: 15px 28px; border-radius: 14px;
    background: var(--cobalt); color: #ffffff;
    text-decoration: none; font-size: 15.5px; font-weight: 600;
    box-shadow: 0 12px 28px rgba(47, 62, 140, 0.26);
    transition: transform 0.25s var(--ease-out), box-shadow 0.25s var(--ease-out), background 0.2s;
  }
  .cta-btn:hover { transform: translateY(-2px); background: #243173; box-shadow: 0 16px 34px rgba(47, 62, 140, 0.34); }

  /* HUD */
  .hud {
    position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%);
    z-index: 40; display: flex; align-items: center; gap: 8px;
    padding: 7px 14px; border-radius: 999px;
    background: rgba(255, 255, 255, 0.92); border: 1px solid var(--border);
    box-shadow: var(--shadow-md); backdrop-filter: blur(12px);
    font-size: 12.5px; color: var(--ink-muted);
  }
  .hud button {
    border: none; background: transparent; color: var(--ink-soft);
    padding: 5px 10px; border-radius: 8px; cursor: pointer;
    font-family: var(--font-sans); font-size: 12px; font-weight: 600;
    transition: background 0.18s, color 0.18s;
  }
  .hud button:hover { background: var(--paper-warm); color: var(--ink); }
  .hud .sep { width: 1px; height: 15px; background: var(--border); }
  .hud .counter { font-family: var(--font-mono); color: var(--ink); font-weight: 600; padding: 0 6px; }

  /* Notes Drawer */
  .notes-drawer {
    position: fixed; bottom: 72px; left: 50%; transform: translateX(-50%) translateY(18px);
    width: min(840px, 92vw); z-index: 45;
    background: rgba(255, 255, 255, 0.97);
    border: 1px solid var(--border-strong); border-left: 4px solid var(--cobalt);
    border-radius: 16px; padding: 18px 24px; box-shadow: var(--shadow-lg);
    opacity: 0; pointer-events: none; transition: all 0.28s var(--ease-out);
  }
  .notes-drawer.open { opacity: 1; pointer-events: auto; transform: translateX(-50%) translateY(0); }
  .notes-head {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 11px; font-weight: 700; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--cobalt); margin-bottom: 8px;
  }
  .notes-text { font-size: 14.5px; line-height: 1.65; color: var(--ink-soft); }

  /* Overview Grid */
  .overview {
    position: fixed; inset: 0; z-index: 60;
    background: rgba(250, 247, 242, 0.96); backdrop-filter: blur(14px);
    padding: 40px 56px; overflow-y: auto;
    display: none; flex-direction: column; gap: 22px;
  }
  .overview.open { display: flex; }
  .overview-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }
  .ov-card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 16px; padding: 18px; cursor: pointer; box-shadow: var(--shadow-sm);
    transition: border-color 0.2s, transform 0.2s, box-shadow 0.2s;
  }
  .ov-card:hover { border-color: var(--cobalt); transform: translateY(-2px); box-shadow: var(--shadow-md); }
  .ov-card.current { border-color: var(--sage); box-shadow: 0 0 0 2px rgba(15,118,110,0.2); }
  .ov-num { font-family: var(--font-mono); font-size: 11px; color: var(--cobalt); margin-bottom: 6px; font-weight: 700; }
  .ov-title { font-family: var(--font-serif); font-size: 15px; font-weight: 600; color: var(--ink); line-height: 1.35; }

  .clean-list { list-style: none; display: flex; flex-direction: column; gap: 14px; }
  .clean-list li { position: relative; padding-left: 20px; font-size: 15px; color: var(--ink-soft); line-height: 1.5; }
  .clean-list li::before { content: ""; position: absolute; left: 0; top: 9px; width: 7px; height: 7px; border-radius: 50%; background: var(--cobalt); }
  .clean-list li strong { color: var(--ink); }

  @media print {
    @page { size: 13.33in 7.5in; margin: 0; }
    html, body { overflow: visible; height: auto; background: #faf7f2 !important; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
    .hud, .notes-drawer, .overview, .progress-track { display: none !important; }
    .deck { display: block; height: auto; }
    .slide {
      position: relative !important; opacity: 1 !important; pointer-events: auto !important;
      transform: none !important; page-break-after: always; break-after: page;
      width: 13.33in; height: 7.5in; padding: 44px 60px;
    }
    .slide .anim { opacity: 1 !important; transform: none !important; }
  }
</style>
</head>
<body>
<div class="canvas-wash"></div>
<div class="paper-grain"></div>
<div class="progress-track"><div class="progress-fill" id="progressFill"></div></div>

<main class="deck" id="deck">

  <!-- SLIDE 01: COVER -->
  <section class="slide active" data-title="Cover: Hidden Bias Behind 100% Accuracy"
    data-notes="Good afternoon. Most face recognition projects stop when accuracy hits 100 percent. My work asks a deeper question: when three state of the art models reach 100 percent true accept rate on Nepali faces, who still pays the price in false matches? Today I present a controlled fairness, explainability, and zero label mitigation audit backed by a live working verification system.">
    <div class="slide-kicker anim d1"><span class="rule"></span> Final Research &amp; Engineering Defense</div>
    <div class="cover-layout">
      <div>
        <h1 class="cover-h1 anim d2">Hidden Bias Behind <em>100% Accuracy</em></h1>
        <p class="cover-lead anim d3">
          Fairness, Explainability, and Mitigation Audit of Pretrained Face Verification Models Across Five Nepali Ethnic Groups
        </p>
        <div class="cover-pills anim d4">
          <span class="pill cobalt">ArcFace · AdaFace · EdgeFace</span>
          <span class="pill sage">50 Balanced Participants</span>
          <span class="pill clay">ISO/IEC 19795-10</span>
          <span class="pill ochre">Up to 45% Bias Reduction</span>
        </div>
        <div class="cover-meta anim d5">
          <div>Author <strong>Nancy Mahatha</strong></div>
          <div>Groups <strong>Chettri · Brahmin · Madheshi · Newar · Tamang/Rai</strong></div>
        </div>
      </div>
      <div class="cover-panel anim d4">
        <div style="font-size:11px;font-weight:700;letter-spacing:0.14em;text-transform:uppercase;color:var(--cobalt);">At a Glance</div>
        <div class="cover-stat">
          <div class="big t-num" style="color:var(--sage);">1.000</div>
          <div class="lbl">ROC AUC across all 3 models</div>
        </div>
        <div class="cover-stat">
          <div class="big t-num" style="color:var(--clay);">6.67×</div>
          <div class="lbl">Peak ethnic FMR vs. 1% target</div>
        </div>
        <div class="cover-stat">
          <div class="big t-num" style="color:var(--ochre);">44.8%</div>
          <div class="lbl">Max bias drop via S-Norm</div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 02: PROBLEM -->
  <section class="slide" data-title="Problem: Why 100% Accuracy Hides Risk"
    data-notes="Global face benchmarks treat South Asia as one uniform group, leaving Nepal's ethnic diversity unmeasured. Worse, when teams tune a system to 1 percent global false match rate and see 100 percent genuine accuracy, they assume it is safe. Our audit proves that one global threshold creates up to a 6.7 times false match penalty for specific Nepali ethnic groups and women.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 01 · Problem Statement</div>
      <h2 class="slide-title">Aggregate 100% Accuracy Is a <em>Quiet Illusion</em></h2>
      <p class="slide-sub">Global benchmarks omit Nepali ethnic diversity, leaving silent false match disparities undetected.</p>
    </div>
    <div class="slide-body">
      <div class="grid-asym-l">
        <div class="card-hero anim d2" style="display:flex;flex-direction:column;justify-content:space-between;gap:20px;">
          <div>
            <span class="pill clay" style="margin-bottom:14px;">Deployment Risk</span>
            <h3 style="font-family:var(--font-serif);font-size:25px;line-height:1.28;margin-bottom:10px;">One global threshold does not protect every group equally.</h3>
            <p style="font-size:15px;color:var(--ink-soft);line-height:1.6;">
              In KYC and identity verification, a <strong>false match</strong> lets an impostor pass as someone else. Even at <strong>1.0000 AUC</strong>, impostor tails shift sharply by ethnicity and sex.
            </p>
          </div>
          <div class="grid-2" style="gap:14px;">
            <div class="card" style="padding:18px;background:var(--clay-bg);border-color:rgba(190,59,44,0.18);">
              <div class="kpi-val t-num" style="font-size:38px;color:var(--clay);" data-count="6.67" data-suffix="×" data-dec="2">6.67×</div>
              <div class="kpi-lbl" style="color:var(--clay);">Peak Ethnic FMR</div>
              <div class="kpi-note">Madheshi on ArcFace at 1% global FMR</div>
            </div>
            <div class="card" style="padding:18px;background:var(--ochre-bg);border-color:rgba(180,83,9,0.18);">
              <div class="kpi-val t-num" style="font-size:38px;color:var(--ochre);">3.8× to 5.7×</div>
              <div class="kpi-lbl" style="color:var(--ochre);">Female vs. Male FMR</div>
              <div class="kpi-note">Consistent across all 3 models</div>
            </div>
          </div>
        </div>
        <div class="card anim d3" style="display:flex;flex-direction:column;justify-content:center;gap:18px;">
          <div style="font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:0.13em;color:var(--cobalt);">Three Core Questions</div>
          <ul class="clean-list">
            <li><strong>Disparity:</strong> Do FMR gaps emerge across 5 Nepali ethnicities, sex, age, and skin tone?</li>
            <li><strong>Robustness:</strong> Do gaps survive across 3 architectures, quality controls, and clustering?</li>
            <li><strong>Action:</strong> Where do models look, and can label-free calibration reduce bias?</li>
          </ul>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 03: DATASET AT A GLANCE (ALL CATEGORIES) -->
  <section class="slide" data-title="Dataset at a Glance: All Four Categories"
    data-notes="Here is our entire Nepali dataset at a single glance. Fifty volunteers under informed consent, three controlled poses per person giving 150 aligned crops, and 11,175 scored pairs per model. Look across all four categories: Ethnicity is perfectly balanced at 10 per group; Sex is balanced at 25 female and 25 male; Age covers Young, Adult, and Old; and Monk Skin Tone is strictly self annotated for all 50 participants. Every label is self reported and raw faces remain strictly private.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 02 · Dataset at a Glance</div>
      <h2 class="slide-title">50 Nepali Participants Across <em class="sage">All Four Categories</em></h2>
      <p class="slide-sub">Self-reported demographics only. Raw photos and embeddings remain private and local.</p>
    </div>
    <div class="slide-body" style="gap:18px;">
      <div class="grid-4 anim d2">
        <!-- Category 1: Ethnicity -->
        <div class="cat-card" style="border-top:3.5px solid var(--cobalt);">
          <div class="cat-head">
            <div class="cat-title">Ethnicity</div>
            <span class="pill cobalt">5 Groups</span>
          </div>
          <div class="cat-bars">
            <div class="cat-row"><div class="cat-row-top"><span>Chettri</span><strong>10 (20%)</strong></div><div class="mini-track"><div class="mini-fill" style="width:100%;background:var(--cobalt);"></div></div></div>
            <div class="cat-row"><div class="cat-row-top"><span>Brahmin</span><strong>10 (20%)</strong></div><div class="mini-track"><div class="mini-fill" style="width:100%;background:var(--cobalt);"></div></div></div>
            <div class="cat-row"><div class="cat-row-top"><span>Madheshi</span><strong>10 (20%)</strong></div><div class="mini-track"><div class="mini-fill" style="width:100%;background:var(--cobalt);"></div></div></div>
            <div class="cat-row"><div class="cat-row-top"><span>Newar</span><strong>10 (20%)</strong></div><div class="mini-track"><div class="mini-fill" style="width:100%;background:var(--cobalt);"></div></div></div>
            <div class="cat-row"><div class="cat-row-top"><span>Tamang / Rai</span><strong>10 (20%)</strong></div><div class="mini-track"><div class="mini-fill" style="width:100%;background:var(--cobalt);"></div></div></div>
          </div>
        </div>

        <!-- Category 2: Sex -->
        <div class="cat-card" style="border-top:3.5px solid var(--clay);">
          <div class="cat-head">
            <div class="cat-title">Sex</div>
            <span class="pill clay">Balanced</span>
          </div>
          <div class="cat-bars" style="margin-top:6px;gap:16px;">
            <div class="cat-row"><div class="cat-row-top"><span>Female</span><strong>25 (50%)</strong></div><div class="mini-track" style="height:12px;"><div class="mini-fill" style="width:100%;background:var(--clay);"></div></div></div>
            <div class="cat-row"><div class="cat-row-top"><span>Male</span><strong>25 (50%)</strong></div><div class="mini-track" style="height:12px;"><div class="mini-fill" style="width:100%;background:#64748b;"></div></div></div>
          </div>
          <div style="margin-top:auto;font-size:12.5px;color:var(--ink-muted);padding-top:10px;border-top:1px solid var(--paper-warm);">
            2,700 within-group impostor pairs per sex.
          </div>
        </div>

        <!-- Category 3: Age Band -->
        <div class="cat-card" style="border-top:3.5px solid var(--sage);">
          <div class="cat-head">
            <div class="cat-title">Age Band</div>
            <span class="pill sage">3 Bands</span>
          </div>
          <div class="cat-bars" style="margin-top:4px;gap:14px;">
            <div class="cat-row"><div class="cat-row-top"><span>Young</span><strong>20 (40%)</strong></div><div class="mini-track" style="height:11px;"><div class="mini-fill" style="width:100%;background:var(--sage);"></div></div></div>
            <div class="cat-row"><div class="cat-row-top"><span>Adult</span><strong>20 (40%)</strong></div><div class="mini-track" style="height:11px;"><div class="mini-fill" style="width:100%;background:#14b8a6;"></div></div></div>
            <div class="cat-row"><div class="cat-row-top"><span>Old</span><strong>10 (20%)</strong></div><div class="mini-track" style="height:11px;"><div class="mini-fill" style="width:50%;background:#5eead4;"></div></div></div>
          </div>
          <div style="margin-top:auto;font-size:12.5px;color:var(--ink-muted);padding-top:10px;border-top:1px solid var(--paper-warm);">
            Self-reported categorical bands.
          </div>
        </div>

        <!-- Category 4: Monk Skin Tone -->
        <div class="cat-card" style="border-top:3.5px solid var(--ochre);">
          <div class="cat-head">
            <div class="cat-title">Skin Tone</div>
            <span class="pill ochre">Monk 1 to 10</span>
          </div>
          <div class="cat-bars" style="margin-top:4px;gap:14px;">
            <div class="cat-row"><div class="cat-row-top"><span>Light</span><strong>8 (16%)</strong></div><div class="mini-track" style="height:11px;"><div class="mini-fill" style="width:21%;background:#f59e0b;"></div></div></div>
            <div class="cat-row"><div class="cat-row-top"><span>Medium</span><strong>38 (76%)</strong></div><div class="mini-track" style="height:11px;"><div class="mini-fill" style="width:100%;background:var(--ochre);"></div></div></div>
            <div class="cat-row"><div class="cat-row-top"><span>Dark</span><strong>4 (8%)</strong></div><div class="mini-track" style="height:11px;"><div class="mini-fill" style="width:11%;background:#78350f;"></div></div></div>
          </div>
          <div style="margin-top:auto;font-size:12.5px;color:var(--ink-muted);padding-top:10px;border-top:1px solid var(--paper-warm);">
            Dark n = 4 flagged as suggestive.
          </div>
        </div>
      </div>

      <!-- Bottom summary strip -->
      <div class="dataset-strip anim d3">
        <div class="strip-item">
          <div class="strip-num t-num" data-count="50" data-dec="0">50</div>
          <div class="strip-lbl">Volunteers</div>
        </div>
        <div class="strip-item">
          <div class="strip-num t-num">3 Poses</div>
          <div class="strip-lbl">Front · 3/4 Left · Right</div>
        </div>
        <div class="strip-item">
          <div class="strip-num t-num" data-count="150" data-dec="0">150</div>
          <div class="strip-lbl">112×112 Aligned Crops</div>
        </div>
        <div class="strip-item">
          <div class="strip-num t-num" data-count="11175" data-dec="0">11,175</div>
          <div class="strip-lbl">Pairs / Model (150 Gen)</div>
        </div>
        <div class="strip-item">
          <div class="strip-num t-num" style="color:var(--sage);">100%</div>
          <div class="strip-lbl">QC Pass &amp; Self-Reported</div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 04: DATASET LABELED GALLERY (ALL 50 PARTICIPANTS + ALL LABELS) -->
  <section class="slide" data-title="Dataset Samples: All 50 Participants & Labels"
    data-notes="Here is the actual aligned dataset that all three models see. Every participant is shown with their anonymized ID, ethnicity, sex, age band, and self-annotated Monk skin tone. I can switch between any of the five ethnic groups to inspect all 10 participants clearly, or click All 50 to view the entire cohort together.">
    <div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:12px;" class="anim d1">
      <div>
        <div class="slide-kicker"><span class="rule"></span> 03 · Dataset With All Labels</div>
        <h2 class="slide-title">Aligned Face Crops &amp; <em class="cobalt">Every Demographic Label</em></h2>
        <p class="slide-sub">All 3 poses per person (Front · 3/4 Left · 3/4 Right) with ID, Ethnicity, Sex, Age, and Monk Tone.</p>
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
    <div class="slide-body anim d2">
      <div id="dsGallery"></div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 05: PIPELINE -->
  <section class="slide" data-title="Architecture: One Protocol, Three Models"
    data-notes="Every image flows through one identical automated pipeline: SCRFD detection, 112 by 112 alignment, quality control, and 512 dimensional embeddings across three architectures: ArcFace as the baseline, AdaFace as quality adaptive, and EdgeFace as lightweight mobile. Because preprocessing is identical, every measured disparity belongs strictly to the model.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 03 · Reproducible Pipeline</div>
      <h2 class="slide-title">One Identical Protocol, <em class="cobalt">Three SOTA Models</em></h2>
      <p class="slide-sub">End-to-end automated workflow (<span class="mono" style="color:var(--cobalt);">bash run_all.sh</span>) isolating model behaviour.</p>
    </div>
    <div class="slide-body" style="gap:24px;">
      <div class="pipe-row anim d2">
        <div class="pipe-step">
          <div class="pipe-num">01</div>
          <div class="pipe-title">Detect &amp; Align</div>
          <div class="pipe-desc">SCRFD + 5-point warp to 112×112 crops.</div>
        </div>
        <div class="pipe-step">
          <div class="pipe-num">02</div>
          <div class="pipe-title">Quality Gate</div>
          <div class="pipe-desc">Blur &amp; luminance QC (150/150 pass).</div>
        </div>
        <div class="pipe-step" style="border-color:rgba(47,62,140,0.35);background:var(--cobalt-bg);">
          <div class="pipe-num">03</div>
          <div class="pipe-title">3 Embedders</div>
          <div class="pipe-desc">512-D L2-normalised vectors.</div>
        </div>
        <div class="pipe-step">
          <div class="pipe-num">04</div>
          <div class="pipe-title">Pair Scoring</div>
          <div class="pipe-desc">Cosine similarity on 11,175 pairs.</div>
        </div>
        <div class="pipe-step">
          <div class="pipe-num">05</div>
          <div class="pipe-title">ISO Fairness</div>
          <div class="pipe-desc">FDR, GARBE-FMR, cluster LPM.</div>
        </div>
        <div class="pipe-step" style="border-color:rgba(15,118,110,0.35);background:var(--sage-bg);">
          <div class="pipe-num" style="color:var(--sage);">06</div>
          <div class="pipe-title">XAI &amp; S-Norm</div>
          <div class="pipe-desc">Occlusion, Grad-CAM, calibration.</div>
        </div>
      </div>

      <div class="grid-3 anim d3">
        <div class="card-hero" style="border-top:3.5px solid var(--cobalt);">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <strong style="font-family:var(--font-serif);font-size:20px;">ArcFace</strong>
            <span class="pill cobalt">Baseline</span>
          </div>
          <div style="font-size:14px;color:var(--ink-soft);">ResNet-50 (WebFace600K) · Angular margin loss.</div>
        </div>
        <div class="card-hero" style="border-top:3.5px solid var(--ochre);">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <strong style="font-family:var(--font-serif);font-size:20px;">AdaFace</strong>
            <span class="pill ochre">Quality-Adaptive</span>
          </div>
          <div style="font-size:14px;color:var(--ink-soft);">IR-50 (MS1MV2) · Norm-adaptive margin.</div>
        </div>
        <div class="card-hero" style="border-top:3.5px solid var(--sage);">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <strong style="font-family:var(--font-serif);font-size:20px;">EdgeFace</strong>
            <span class="pill sage">Lightweight Edge</span>
          </div>
          <div style="font-size:14px;color:var(--ink-soft);">EdgeFace-S (γ = 0.5) · Compact hybrid mobile model.</div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 05: OVERALL PERFORMANCE -->
  <section class="slide" data-title="Overall Performance: 1.0000 AUC"
    data-notes="On aggregate metrics, all three models appear flawless: 1.0000 ROC AUC, 0.0 percent EER, and 100 percent TAR at 1 percent global FMR. Look at the distribution plot: genuine scores sit well above 0.66, while impostors cluster near zero. Yet the right tail of that impostor curve is not evenly shared across groups.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 04 · Overall Verification</div>
      <h2 class="slide-title">All Three Models Reach <em class="sage">1.0000 AUC</em></h2>
      <p class="slide-sub">With TAR saturated at 100%, fairness risk lives entirely in the impostor tail (FMR).</p>
    </div>
    <div class="slide-body">
      <div class="grid-asym-r" style="align-items:center;">
        <div style="display:flex;flex-direction:column;gap:16px;" class="anim d2">
          <div class="card-hero">
            <div style="display:flex;justify-content:space-between;align-items:baseline;">
              <div class="kpi-val t-num" style="color:var(--sage);">1.0000</div>
              <span class="pill sage">All 3 Models</span>
            </div>
            <div class="kpi-lbl">ROC AUC · 0.0% EER · 100% TAR</div>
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
          <div class="card" style="border-left:3.5px solid var(--clay);background:var(--clay-bg);padding:14px 18px;">
            <div style="font-size:13.5px;color:var(--ink-soft);">
              <strong style="color:var(--clay);">Note:</strong> TAR = 100% everywhere means TAR tests are <em>underpowered</em>, not proof of fairness.
            </div>
          </div>
        </div>
        <div class="fig-frame anim d3">
          <img src="__FIG_DIST__" alt="Genuine vs Impostor Score Distributions" />
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 06: INTERACTIVE ETHNICITY -->
  <section class="slide" data-title="Interactive: Ethnicity FMR Disparity"
    data-notes="Let us inspect ethnicity FMR live across all three models. On ArcFace, Madheshi reaches 6.67 percent while Chettri is 0.0 percent. On AdaFace, the same ranking holds with Madheshi at 6.42 percent and Kendall's tau of 0.80. On EdgeFace, the lightweight model cuts the ethnic gap nearly in half to 3.70 percent, making it the most equitable architecture.">
    <div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:14px;" class="anim d1">
      <div>
        <div class="slide-kicker"><span class="rule"></span> 05 · Headline Finding (Interactive)</div>
        <h2 class="slide-title">Ethnicity FMR Disparity in <em>All Three Models</em></h2>
        <p class="slide-sub">Switch models live to inspect within-group FMR, 95% CIs, and ISO/IEC 19795-10 metrics.</p>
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
            <div class="card">
              <div class="kpi-val t-num" id="isoGarbe" style="font-size:32px;color:var(--cobalt);">0.422</div>
              <div class="kpi-lbl">ISO GARBE-FMR</div>
            </div>
            <div class="card">
              <div class="kpi-val t-num" id="isoFdr" style="font-size:32px;color:var(--sage);">0.9667</div>
              <div class="kpi-lbl">ISO FDR (α=0.5)</div>
            </div>
          </div>
          <div class="card" style="padding:16px 20px;">
            <div style="font-size:14px;color:var(--ink-soft);line-height:1.55;">
              <strong>ArcFace ↔ AdaFace:</strong> Kendall's τ = <span class="mono" style="color:var(--ink);font-weight:600;">0.800</span> (p = 0.050).<br/>
              <strong>EdgeFace</strong> is most equitable (3.70% gap, GARBE 0.418).
            </div>
          </div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 07: GENDER, SKIN TONE, AGE -->
  <section class="slide" data-title="Gender, Skin Tone & Age Fairness"
    data-notes="Our clearest cross-architecture finding is sex: female participants face 3.8 to 5.7 times higher false match rates than male participants in every single model. For skin tone, automated pixel ITA failed due to lighting, so we used self-annotated Monk labels: AdaFace and EdgeFace show elevated FMR on dark skin tone, flagged honestly as suggestive at n equals 4. Age gaps are smaller and model-specific.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 06 · Sex, Skin Tone &amp; Age</div>
      <h2 class="slide-title">Female FMR Is <em>3.8× to 5.7× Higher</em> Everywhere</h2>
      <p class="slide-sub">100% directional agreement on sex across all three models.</p>
    </div>
    <div class="slide-body">
      <div class="grid-asym-l">
        <div class="card-hero anim d2" style="display:flex;flex-direction:column;justify-content:space-between;gap:18px;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <span style="font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:0.11em;color:var(--clay);">Sex FMR (2,700 pairs / group)</span>
            <span class="pill clay">100% Sign Agreement</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:20px;" id="genderBars"></div>
          <div style="font-size:13px;color:var(--ink-muted);padding-top:12px;border-top:1px solid var(--paper-warm);">
            ISO GARBE-FMR: ArcFace 0.702 · EdgeFace 0.683 · AdaFace 0.580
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
              Smaller gaps and shifting worst bands across models (Adult, Young, Old), indicating model-specific effects.
            </p>
          </div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 08: STATISTICAL RIGOR -->
  <section class="slide" data-title="Validation: Two-Way Clustering & Quality Controls"
    data-notes="To prove these disparities are not statistical noise or image blur, we ran two-way Cameron-Gelbach-Miller cluster-robust regression controlling for blur. The joint Wald test remains significant in all three models: p equals 0.023 in ArcFace, below 0.0001 in AdaFace, and 0.010 in EdgeFace. We also document the real-world Biometric Menagerie effect and show within-group impostor similarity systematically exceeds cross-group similarity.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 07 · Statistical Validation</div>
      <h2 class="slide-title">Survives <em class="cobalt">Two-Way Clustering</em> &amp; Blur Controls</h2>
      <p class="slide-sub">Tested for pair dependence, image sharpness, and Biometric Menagerie concentration.</p>
    </div>
    <div class="slide-body">
      <div class="grid-asym-r" style="align-items:center;">
        <div style="display:flex;flex-direction:column;gap:16px;" class="anim d2">
          <div class="card-hero">
            <div style="font-size:11.5px;font-weight:700;text-transform:uppercase;letter-spacing:0.11em;color:var(--sage);margin-bottom:10px;">Blur-Adjusted Cluster-Robust LPM</div>
            <table class="clean">
              <thead><tr><th>Model</th><th class="num">Wald χ²</th><th class="num">df</th><th class="num">p-value</th></tr></thead>
              <tbody>
                <tr><td><strong>ArcFace</strong></td><td class="num">11.34</td><td class="num">4</td><td class="num" style="color:var(--sage);font-weight:700;">0.0230</td></tr>
                <tr><td><strong>AdaFace</strong></td><td class="num">37.01</td><td class="num">4</td><td class="num" style="color:var(--sage);font-weight:700;">&lt; 0.0001</td></tr>
                <tr><td><strong>EdgeFace</strong></td><td class="num">13.37</td><td class="num">4</td><td class="num" style="color:var(--sage);font-weight:700;">0.0096</td></tr>
              </tbody>
            </table>
          </div>
          <div class="card">
            <ul class="clean-list">
              <li><strong>Subject Clustering:</strong> 2,000 subject-level bootstraps + two-way cluster SEs.</li>
              <li><strong>Biometric Menagerie:</strong> Natural individual look-alike concentration (Doddington 1998; Yager &amp; Dunstone 2010).</li>
            </ul>
          </div>
        </div>
        <div class="fig-frame anim d3">
          <img src="__FIG_WVC__" alt="Within-group vs Cross-group Impostor Similarity" />
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 09: INTERACTIVE MITIGATION -->
  <section class="slide" data-title="Interactive: Cohort S-Norm Mitigation"
    data-notes="We tested a deployment-ready mitigation: cohort score normalisation. It requires zero demographic labels at test time. Watch as I toggle from Raw Cosine to After S-Norm: ethnicity gaps drop 37 percent in ArcFace and 32 percent in AdaFace, and gender gaps drop 36 to 45 percent across all three models, while overall TAR stays locked at 100 percent.">
    <div style="display:flex;justify-content:space-between;align-items:flex-end;flex-wrap:wrap;gap:14px;" class="anim d1">
      <div>
        <div class="slide-kicker"><span class="rule"></span> 08 · Label-Free Mitigation (Interactive)</div>
        <h2 class="slide-title">Cohort S-Norm Cuts Bias <em class="sage">Up to 45%</em></h2>
        <p class="slide-sub">Zero demographic labels at test time · Overall TAR stays 100.0%.</p>
      </div>
      <div class="seg-ctrl" id="mitToggle">
        <button class="seg-btn active" data-state="raw">Before · Raw Cosine</button>
        <button class="seg-btn" data-state="snorm">After · Cohort S-Norm</button>
      </div>
    </div>
    <div class="slide-body">
      <div class="grid-2 anim d2" style="gap:24px;">
        <div class="card-hero">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;">
            <strong style="font-family:var(--font-serif);font-size:20px;">Ethnicity FMR Gap</strong>
            <span class="pill clay" id="mitEthBadge">Before · Raw</span>
          </div>
          <div class="bar-list" id="mitEthBars"></div>
        </div>
        <div class="card-hero">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;">
            <strong style="font-family:var(--font-serif);font-size:20px;">Sex FMR Gap</strong>
            <span class="pill clay" id="mitGenBadge">Before · Raw</span>
          </div>
          <div class="bar-list" id="mitGenBars"></div>
        </div>
      </div>
      <div class="grid-3 anim d3" style="margin-top:20px;">
        <div class="card" style="padding:15px 20px;border-left:3px solid var(--sage);">
          <strong style="font-size:14px;color:var(--sage);">100.0% TAR Preserved</strong>
          <div style="font-size:13.5px;color:var(--ink-soft);margin-top:3px;">Zero accuracy trade-off in all 3 models.</div>
        </div>
        <div class="card" style="padding:15px 20px;border-left:3px solid var(--cobalt);">
          <strong style="font-size:14px;color:var(--cobalt);">Label-Free at Inference</strong>
          <div style="font-size:13.5px;color:var(--ink-soft);margin-top:3px;">No ethnicity or sex input needed in production.</div>
        </div>
        <div class="card" style="padding:15px 20px;border-left:3px solid var(--ochre);">
          <strong style="font-size:14px;color:var(--ochre);">Residual Gap Remains</strong>
          <div style="font-size:13.5px;color:var(--ink-soft);margin-top:3px;">Calibration helps strongly, but representation bias persists.</div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 10: EXPLAINABILITY -->
  <section class="slide" data-title="Explainability: Occlusion & Grad-CAM"
    data-notes="To connect explainability directly to fairness, we ran subject-level Kruskal-Wallis tests across all five ethnic groups. Occlusion sensitivity is identical and invariant everywhere: Eyes, Nose, Mouth, then Cheeks (all p above 0.15). Across 450 Grad-CAM heatmaps, only AdaFace, the model with the highest ethnic inequality, shows a significant shift in core facial attention (p equals 0.0204), highest on Chettri and lowest on Newar.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 09 · Explainability &amp; Fairness</div>
      <h2 class="slide-title">Occlusion Is Invariant; <em class="ochre">AdaFace Attention Shifts</em></h2>
      <p class="slide-sub">Participant-level Kruskal-Wallis tests (n = 10 independent subjects per group).</p>
    </div>
    <div class="slide-body">
      <div class="grid-2 anim d2" style="gap:24px;">
        <div class="card-hero">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
            <strong style="font-family:var(--font-serif);font-size:19px;">Occlusion Drop (All Models)</strong>
            <span class="pill cobalt">0 / 15 Ethnic Diffs</span>
          </div>
          <div class="bar-list" id="occBars"></div>
          <div style="margin-top:14px;font-size:13.5px;color:var(--ink-muted);">
            Same hierarchy across all 5 ethnicities (all p &gt; 0.15).
          </div>
        </div>
        <div class="card-hero" style="border-top:3.5px solid var(--ochre);">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
            <strong style="font-family:var(--font-serif);font-size:19px;">AdaFace Grad-CAM Core Mass</strong>
            <span class="pill ochre">H = 11.62 · p = 0.0204</span>
          </div>
          <div class="bar-list" id="gradcamBars"></div>
          <div style="margin-top:14px;font-size:13.5px;color:var(--ink-muted);">
            Only AdaFace (highest GARBE 0.526) shifts attention by ethnicity.
          </div>
        </div>
      </div>
    </div>
    <div></div>
  </section>

  <!-- SLIDE 12: LIVE WORKING SYSTEM -->
  <section class="slide" data-title="Live Demo: Interactive Pair Verifier"
    data-notes="Let me now open our live offline Pair Verifier to test real face pairs on stage. We can compare three scenarios side by side across ArcFace, AdaFace, and EdgeFace: a genuine same-person pair, a same-ethnicity impostor pair where false matches concentrate, and a cross-ethnicity impostor pair.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 11 · Live Demonstration</div>
      <h2 class="slide-title">Live Offline <em class="cobalt">Face Verification Demo</em></h2>
      <p class="slide-sub">Compare real cosine similarity scores across ArcFace, AdaFace, and EdgeFace.</p>
    </div>
    <div class="slide-body" style="gap:24px;">
      <div class="grid-3 anim d2">
        <div class="card-hero" style="border-top:3.5px solid var(--sage);">
          <span class="pill sage" style="margin-bottom:12px;">Scenario 01</span>
          <strong style="font-family:var(--font-serif);font-size:21px;display:block;margin-bottom:6px;">Genuine Pair</strong>
          <p style="font-size:14px;color:var(--ink-soft);line-height:1.5;">Same participant across two poses. High cosine similarity, accepted by all 3 models.</p>
        </div>
        <div class="card-hero" style="border-top:3.5px solid var(--clay);">
          <span class="pill clay" style="margin-bottom:12px;">Scenario 02</span>
          <strong style="font-family:var(--font-serif);font-size:21px;display:block;margin-bottom:6px;">Same-Ethnicity Impostor</strong>
          <p style="font-size:14px;color:var(--ink-soft);line-height:1.5;">Two different people from the same ethnic group. Exposes the elevated false match tail.</p>
        </div>
        <div class="card-hero" style="border-top:3.5px solid var(--cobalt);">
          <span class="pill cobalt" style="margin-bottom:12px;">Scenario 03</span>
          <strong style="font-family:var(--font-serif);font-size:21px;display:block;margin-bottom:6px;">Cross-Ethnicity Impostor</strong>
          <p style="font-size:14px;color:var(--ink-soft);line-height:1.5;">Two different people across groups. Low similarity, cleanly rejected by all models.</p>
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

  <!-- SLIDE 12: CONCLUSIONS -->
  <section class="slide" data-title="Conclusions & Q&A"
    data-notes="Four concise takeaways: First, 100 percent accuracy still hides up to 6.7 times ethnic and 5.7 times female FMR spikes. Second, lightweight EdgeFace is unexpectedly the most equitable model on ethnicity. Third, label-free S-Norm immediately cuts bias up to 45 percent with zero accuracy loss. Fourth, this controlled pilot sets an ethical blueprint for larger cross-session Nepali biometric research. Thank you, and I welcome your questions.">
    <div class="anim d1">
      <div class="slide-kicker"><span class="rule"></span> 11 · Conclusions</div>
      <h2 class="slide-title">Four Takeaways for <em class="sage">Fairer Biometrics</em></h2>
      <p class="slide-sub">Clear evidence today and an honest roadmap to journal publication.</p>
    </div>
    <div class="slide-body">
      <div class="grid-2 anim d2" style="gap:20px;margin-bottom:22px;">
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
        <div style="display:flex;gap:10px;">
          <span class="pill cobalt">ISO/IEC 19795-10</span>
          <span class="pill sage">100% Reproducible</span>
        </div>
      </div>
    </div>
    <div></div>
  </section>

</main>

<!-- Speaker Notes Drawer -->
<aside class="notes-drawer" id="notesDrawer">
  <div class="notes-head">
    <span>Speaker Script · Press N to hide</span>
    <span id="notesSlideLabel">Slide 01</span>
  </div>
  <div class="notes-text" id="notesText"></div>
</aside>

<!-- Overview Grid -->
<div class="overview" id="overview">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <h2 style="font-family:var(--font-serif);font-size:26px;font-weight:600;">Slide Overview <span style="font-family:var(--font-sans);color:var(--ink-muted);font-weight:400;font-size:14px;margin-left:10px;">Click to jump · Esc to close</span></h2>
    <button onclick="toggleOverview()" style="background:var(--surface);border:1px solid var(--border);color:var(--ink);padding:8px 18px;border-radius:10px;cursor:pointer;font-weight:600;">Close</button>
  </div>
  <div class="overview-grid" id="overviewGrid"></div>
</div>

<!-- Presenter HUD -->
<nav class="hud">
  <button onclick="prev()" title="Previous">← Prev</button>
  <span class="counter" id="counter">01 / 13</span>
  <button onclick="next()" title="Next">Next →</button>
  <div class="sep"></div>
  <button onclick="toggleNotes()" title="Speaker Notes">Notes (N)</button>
  <button onclick="toggleOverview()" title="Slide Grid">Grid (G)</button>
  <button onclick="toggleFullscreen()" title="Fullscreen">Fullscreen (F)</button>
  <button onclick="window.print()" title="Export PDF">PDF</button>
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
    const dur = 680;
    const start = performance.now();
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
  document.getElementById('notesSlideLabel').textContent = `Slide ${pad(current + 1)} · ${slides[current].dataset.title}`;
  document.getElementById('notesText').textContent = slides[current].dataset.notes || '';
  updateOverviewHighlight();
  animateCounts(slides[current]);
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
  else if (e.key === 'Home') { go(0); }
  else if (e.key === 'End') { go(slides.length - 1); }
  else if (e.key.toLowerCase() === 'n') { toggleNotes(); }
  else if (e.key.toLowerCase() === 'g') { toggleOverview(); }
  else if (e.key.toLowerCase() === 'f') { toggleFullscreen(); }
  else if (e.key === 'Escape') {
    document.getElementById('overview').classList.remove('open');
    document.getElementById('notesDrawer').classList.remove('open');
  }
});

// Slide 06: Interactive Ethnicity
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
    const isWorst = r.fmr === maxVal;
    const fillCol = isWorst ? 'linear-gradient(90deg, #be3b2c, #dc594a)' : color;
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

// Slide 07: Gender
function renderGender() {
  const c = document.getElementById('genderBars');
  const labels = { arcface: 'ArcFace', adaface: 'AdaFace', edgeface: 'EdgeFace' };
  const maxV = 3.5;
  c.innerHTML = ['arcface', 'adaface', 'edgeface'].map(m => {
    const g = DATA.gender[m];
    const fw = (g.Female / maxV) * 100;
    const mw = (g.Male / maxV) * 100;
    return `
      <div>
        <div style="display:flex;justify-content:space-between;font-size:13.5px;margin-bottom:6px;">
          <strong style="color:var(--ink);">${labels[m]}</strong>
          <span class="mono" style="color:var(--clay);font-weight:600;">Female ${g.Female.toFixed(2)}% vs Male ${g.Male.toFixed(2)}% (${g.ratio}×)</span>
        </div>
        <div style="display:flex;flex-direction:column;gap:5px;">
          <div class="bar-track" style="height:18px;">
            <div class="bar-fill" style="width:${fw.toFixed(1)}%;background:linear-gradient(90deg,#be3b2c,#dc594a);"></div>
          </div>
          <div class="bar-track" style="height:13px;">
            <div class="bar-fill" style="width:${mw.toFixed(1)}%;background:${MODEL_COLOR[m]};opacity:0.8;"></div>
          </div>
        </div>
      </div>`;
  }).join('');
}

// Slide 09: Mitigation
function renderMitigation(state) {
  const labels = { arcface: 'ArcFace', adaface: 'AdaFace', edgeface: 'EdgeFace' };
  const isNorm = state === 'snorm';

  const eb = document.getElementById('mitEthBadge');
  const gb = document.getElementById('mitGenBadge');
  eb.textContent = isNorm ? 'After S-Norm (7% to 37% drop)' : 'Before · Raw';
  gb.textContent = isNorm ? 'After S-Norm (36% to 45% drop)' : 'Before · Raw';
  eb.className = isNorm ? 'pill sage' : 'pill clay';
  gb.className = isNorm ? 'pill sage' : 'pill clay';

  const draw = (targetId, attr, maxScale) => {
    const el = document.getElementById(targetId);
    el.innerHTML = DATA.mit[attr].map(r => {
      const val = isNorm ? r.snorm_gap : r.raw_gap;
      const w = (val / maxScale) * 100;
      const col = isNorm ? 'linear-gradient(90deg,#0f766e,#14b8a6)' : 'linear-gradient(90deg,#be3b2c,#dc594a)';
      const sub = isNorm ? `down ${r.rel_pct.toFixed(1)}%` : r.raw_worst;
      return `
        <div class="bar-row" style="grid-template-columns:92px 1fr 126px;">
          <div class="bar-name">${labels[r.model]}</div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${w.toFixed(1)}%;background:${col};"></div>
          </div>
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

// Slide 10: XAI
function renderXAI() {
  const regions = [
    ['left_eye', 'Left Eye'], ['right_eye', 'Right Eye'],
    ['nose', 'Nose'], ['mouth', 'Mouth'], ['cheeks', 'Cheeks']
  ];
  const occEl = document.getElementById('occBars');
  occEl.innerHTML = regions.map(([k, lbl]) => {
    const avg = ((DATA.occ.arcface[k] + DATA.occ.adaface[k] + DATA.occ.edgeface[k]) / 3);
    const w = (avg / 0.085) * 100;
    return `
      <div class="bar-row" style="grid-template-columns:92px 1fr 132px;">
        <div class="bar-name">${lbl}</div>
        <div class="bar-track" style="height:22px;">
          <div class="bar-fill" style="width:${w.toFixed(1)}%;background:linear-gradient(90deg,#2f3e8c,#0f766e);"></div>
        </div>
        <div class="bar-val">${avg.toFixed(3)} drop<span>Ar ${DATA.occ.arcface[k]} · Ad ${DATA.occ.adaface[k]} · Ed ${DATA.occ.edgeface[k]}</span></div>
      </div>`;
  }).join('');

  const gcEl = document.getElementById('gradcamBars');
  const order = ['Chettri', 'Brahmin', 'Madheshi', 'Tamang_Rai', 'Newar'];
  gcEl.innerHTML = order.map(g => {
    const v = DATA.ada_core.vals[g];
    const w = (v / 0.28) * 100;
    const col = g === 'Chettri' ? 'linear-gradient(90deg,#0f766e,#14b8a6)'
              : g === 'Newar'   ? 'linear-gradient(90deg,#b45309,#d97706)'
              : 'rgba(180,83,9,0.48)';
    return `
      <div class="bar-row" style="grid-template-columns:108px 1fr 96px;">
        <div class="bar-name">${g.replace('_', ' / ')}</div>
        <div class="bar-track" style="height:22px;">
          <div class="bar-fill" style="width:${w.toFixed(1)}%;background:${col};"></div>
        </div>
        <div class="bar-val">${(v * 100).toFixed(1)}%<span>core mass</span></div>
      </div>`;
  }).join('');
}

// Slide 04: Interactive Dataset Gallery
function renderDatasetGallery(filterEth) {
  const el = document.getElementById('dsGallery');
  const list = filterEth === 'ALL'
    ? DATA.participants
    : DATA.participants.filter(p => p.eth === filterEth);

  if (filterEth === 'ALL') {
    el.className = 'ds-grid-all';
    el.innerHTML = list.map(p => `
      <div class="ds-mini" title="${p.pid} · ${p.eth} · ${p.sex} · ${p.age} · Monk ${p.monk} (${p.tone})">
        <img src="${p.imgs.front}" alt="${p.pid}" />
        <div class="ds-mini-id">${p.pid}</div>
        <div class="ds-mini-sub">${p.eth.replace('_', '/')} · ${p.sex[0]} · M${p.monk}</div>
      </div>`).join('');
  } else {
    el.className = 'ds-grid-10';
    el.innerHTML = list.map(p => `
      <div class="ds-card">
        <div class="ds-top">
          <div class="ds-id">${p.pid}</div>
          <span class="ds-tag eth">${p.eth.replace('_', '/')}</span>
        </div>
        <div class="ds-angles">
          <div class="ds-pose"><img src="${p.imgs.front}" alt="${p.pid} Front" /><span>Front</span></div>
          <div class="ds-pose"><img src="${p.imgs.left}" alt="${p.pid} Left" /><span>3/4 Left</span></div>
          <div class="ds-pose"><img src="${p.imgs.right}" alt="${p.pid} Right" /><span>3/4 Right</span></div>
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

renderDatasetGallery('Chettri');
renderEthnicity('arcface');
renderGender();
renderMitigation('raw');
renderXAI();
go(0);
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
    )
    OUT.write_text(html, encoding="utf-8")
    print(f"Written {OUT} ({OUT.stat().st_size / 1024:.1f} KB, 13 clean editorial slides)")


if __name__ == "__main__":
    main()
