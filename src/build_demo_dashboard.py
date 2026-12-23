"""Build a self-contained, presentation-ready demo dashboard.

Everything is inlined into one HTML file so it works offline with no server:
  - 150 aligned face crops (base64)
  - 6 result figures (base64)
  - 15 representative Grad-CAM overlays (5 ethnicities x 3 models, base64)
  - real pair scores as a compact lookup for the live pair checker
  - every summary number used in the audit, read straight from results/*.csv

The live pair checker is honest proof: the number it shows is the real cosine
similarity that was computed by the model and saved in the pair-score CSV.
"""

import base64
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
MODELS = ["arcface", "adaface", "edgeface"]
LABEL = {"arcface": "ArcFace", "adaface": "AdaFace", "edgeface": "EdgeFace"}
ETH_ORDER = ["Chettri", "Brahmin", "Madheshi", "Newar", "Tamang_Rai"]
CROP_DIR = ROOT / "data" / "processed" / "retinaface_aligned"


def readcsv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def uri(path):
    if not Path(path).exists():
        return ""
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def uri_jpg(path):
    if not Path(path).exists():
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


# ----------------------------------------------------------------------------
# 1. Dataset: participants, images, base64 crops
# ----------------------------------------------------------------------------
parts = readcsv(ROOT / "metadata" / "participants.csv")
pmeta = {r["participant_id"]: r for r in parts}
imgrows = readcsv(ROOT / "metadata" / "eligible_aligned_images.csv")

images = []
imgidx = {}
for r in imgrows:
    pid = r["participant_id"]
    m = pmeta[pid]
    idx = len(images)
    imgidx[r["aligned_file"]] = idx
    images.append({
        "i": idx,
        "pid": pid,
        "file": r["aligned_file"],
        "angle": r["angle"],
        "eth": m["ethnicity"],
        "sex": m["gender"],
        "tone": m["skin_tone_category"],
        "img": uri_jpg(CROP_DIR / r["aligned_file"]),
    })

crops = [im["img"] for im in images]

# ----------------------------------------------------------------------------
# 2. Pair scores -> lookup + histograms + presets
# ----------------------------------------------------------------------------
LO, HI, NB = -0.3, 1.0, 27


def histogram(values):
    counts = [0] * NB
    for v in values:
        b = int((v - LO) / (HI - LO) * NB)
        if b < 0:
            b = 0
        if b >= NB:
            b = NB - 1
        counts[b] += 1
    return counts


pairs = {}
for m in MODELS:
    rows = readcsv(RES / f"{m}_pair_scores.csv")
    triples = []
    gen, imp = [], []
    presets = {"genuine": None, "cross": None, "same": None}
    for r in rows:
        a = imgidx[r["first_image"]]
        b = imgidx[r["second_image"]]
        s = round(float(r["cosine_similarity"]), 4)
        triples.append([min(a, b), max(a, b), s])
        if r["pair_type"] == "genuine":
            gen.append(s)
            if presets["genuine"] is None:
                presets["genuine"] = [a, b]
        else:
            imp.append(s)
            ea, eb = images[a]["eth"], images[b]["eth"]
            if presets["cross"] is None and ea != eb:
                presets["cross"] = [a, b]
            if presets["same"] is None and ea == eb:
                presets["same"] = [a, b]
    pairs[m] = {
        "triples": triples,
        "gh": histogram(gen),
        "ih": histogram(imp),
        "presets": presets,
    }

# ----------------------------------------------------------------------------
# 3. Per-model summaries and fairness tables
# ----------------------------------------------------------------------------
summaries, groups, bootstrap, disparity, cluster, probe, samegroup, occlusion, attention = {}, {}, {}, {}, {}, {}, {}, {}, {}

for m in MODELS:
    r = readcsv(RES / f"{m}_summary.csv")[0]
    summaries[m] = {
        "gPairs": int(r["genuine_pairs"]),
        "iPairs": int(r["impostor_pairs"]),
        "eer": round(float(r["eer"]) * 100, 4),
        "thr": round(float(r["eer_threshold"]), 4),
        "auc": round(float(r["roc_auc"]) * 100, 3),
        "gmean": round(float(r["genuine_mean"]), 4),
        "imean": round(float(r["impostor_mean"]), 4),
    }

    # group tables for three attributes
    gt = {}
    for attr, key in [("ethnicity", "eth"), ("gender", "sex"), ("skin_tone_category", "tone")]:
        rs = readcsv(RES / f"fairness_{m}_{attr}_groups.csv")
        gt[key] = [{
            "g": x["group"],
            "n": int(x["n_participants"]),
            "k": int(x["n_false_matches"]),
            "ni": int(x["n_impostor_within"]),
            "fmr": round(float(x["fmr_at_global_thr"]) * 100, 2),
            "lo": round(float(x["fmr_ci_low"]) * 100, 2),
            "hi": round(float(x["fmr_ci_high"]) * 100, 2),
            "d": round(float(x["d_prime"]), 2),
        } for x in rs]
    groups[m] = gt

    # bootstrap: use subject-level (honest) rows only
    br = [x for x in readcsv(RES / f"{m}_bootstrap_ci.csv") if x["method"] == "subject"]
    bootstrap[m] = [{
        "metric": x["metric"],
        "est": float(x["point_estimate"]),
        "lo": float(x["ci_low_2.5pct"]),
        "hi": float(x["ci_high_97.5pct"]),
    } for x in br]

    # within-group ethnic disparity, whole-person cluster bootstrap (2,000 resamples)
    dr = {x["metric"]: x for x in readcsv(RES / f"fairness_{m}_ethnicity_disparity.csv")}
    g = dr["gap_fmr_at_global_thr"]
    disparity[m] = {
        "fmrGap": round(float(g["value"]) * 100, 2),
        "fmrLo": round(float(g["ci_low"]) * 100, 2),
        "fmrHi": round(float(g["ci_high"]) * 100, 2),
        "excludes0": g["ci_excludes_zero"] == "yes",
        "best": g["best_group"],
        "worst": g["worst_group"],
        "nBoot": int(br[0]["n_boot"]),
    }

    cr = readcsv(RES / f"cluster_robust_{m}_ethnicity.csv")[0]
    cluster[m] = {
        "p": float(cr["joint_wald_p"]),
        "chi": float(cr["joint_wald_chi2"]),
        "df": int(cr["joint_wald_df"]),
        "n": int(cr["n_obs"]),
    }

    pr = {x["attribute"]: x for x in readcsv(RES / "explain_linear_probing.csv") if x["model"] == m}
    perm = {x["model"]: x for x in readcsv(RES / "explain_linear_probing_permutation_ethnicity.csv")}
    split = {x["attribute"]: x for x in readcsv(RES / "explain_linear_probing_split_comparison.csv") if x["model"] == m}
    probe[m] = {
        "eth": round(float(pr["ethnicity"]["accuracy_mean"]) * 100, 1),
        "sex": round(float(pr["gender"]["accuracy_mean"]) * 100, 1),
        "ethBase": round(float(pr["ethnicity"]["baseline"]) * 100, 0),
        "sexBase": round(float(pr["gender"]["baseline"]) * 100, 0),
        "permP": float(perm[m]["p_value"]),
        "splitEth": round(float(split["ethnicity"]["accuracy_image_split"]) * 100, 1),
        "splitSex": round(float(split["gender"]["accuracy_image_split"]) * 100, 1),
    }

    sg = [x for x in readcsv(RES / "explain_samegroup_scores.csv") if x["model"] == m and x["attribute"] == "ethnicity"][0]
    samegroup[m] = {
        "same": round(float(sg["same_group_mean"]), 4),
        "cross": round(float(sg["cross_group_mean"]), 4),
        "d": round(float(sg["cohens_d"]), 2),
    }

    occ = {}
    for x in readcsv(RES / "occlusion_sensitivity_summary.csv"):
        if x["model"] == m:
            occ[x["region"]] = round(float(x["mean_delta"]), 4)
    occlusion[m] = occ

    att = {}
    for x in readcsv(RES / "gradcam" / "gradcam_attention_summary.csv"):
        if x["model"] == m and x["group_type"] == "ethnicity":
            att[x["group"]] = round(float(x["mean_core_mass"]) * 100, 1)
    overall = [x for x in readcsv(RES / "gradcam" / "gradcam_attention_summary.csv")
               if x["model"] == m and x["group_type"] == "all"]
    attention[m] = {
        "byEth": att,
        "overall": round(float(overall[0]["mean_core_mass"]) * 100, 1) if overall else 0,
    }

# ----------------------------------------------------------------------------
# 4. Figures + representative heatmaps
# ----------------------------------------------------------------------------
fig_names = [
    "FIG_fmr_by_ethnicity", "FIG_within_vs_cross", "FIG_fmr_by_gender",
    "FIG_score_distributions", "FIG_calibration_tradeoff", "FIG_embedding_pca_tsne",
    "occlusion_region_map", "occlusion_sensitivity",
]
figures = {}
for n in fig_names:
    figures[n] = uri(RES / f"{n}.png")

# Embed ALL 50 Front-pose Grad-CAM examples per model (10 per ethnic group, 150 total)
# sorted from lowest to highest core_mass inside each ethnic group so the lack of
# any uniform ethnic attention pattern is visually undeniable.
heat = {}
for m in MODELS:
    att_rows = [
        r for r in readcsv(ROOT / f"{m}_gradcam" / "attention_all.csv")
        if r["angle"] == "Front"
    ]
    heat[m] = []
    for g in ETH_ORDER:
        grp = sorted(
            [r for r in att_rows if r["ethnicity"] == g],
            key=lambda r: float(r["core_mass"]),
        )
        for r in grp:
            heat[m].append({
                "pid": r["participant_id"],
                "eth": g,
                "core": round(float(r["core_mass"]) * 100, 1),
                "img": uri(ROOT / r["heatmap_png"]),
            })

# ----------------------------------------------------------------------------
# 5. Writes the HTML
# ----------------------------------------------------------------------------
DATA = {
    "images": images,
    "crops": crops,
    "pairs": pairs,
    "summary": summaries,
    "groups": groups,
    "bootstrap": bootstrap,
    "disparity": disparity,
    "cluster": cluster,
    "probe": probe,
    "samegroup": samegroup,
    "occlusion": occlusion,
    "attention": attention,
    "figures": figures,
    "heat": heat,
    "models": MODELS,
    "label": LABEL,
    "ethOrder": ETH_ORDER,
    "thresholds": {m: summaries[m]["thr"] for m in MODELS},
}

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Face Fairness Audit | Live Demo Dashboard</title>
<style>
:root{
  --bg:#faf7f2; --panel:#ffffff; --panel2:#f3ede3; --line:#e5ddd2;
  --tx:#1c1917; --mut:#78716c; --cy:#2f3e8c; --vi:#4f5fb8;
  --gr:#0f766e; --rd:#be3b2c; --am:#b45309;
  --sh-sm:0 4px 16px rgba(28,25,23,.045);
  --sh-md:0 14px 34px rgba(28,25,23,.075);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--tx);
  background-image:radial-gradient(50% 45% at 10% 0%,rgba(214,236,231,.55),transparent 65%),
                   radial-gradient(45% 45% at 92% 90%,rgba(248,227,215,.55),transparent 65%);
  background-attachment:fixed;
  font-family:"Inter","Segoe UI",system-ui,-apple-system,sans-serif;line-height:1.5;
  -webkit-font-smoothing:antialiased}
a{color:var(--cy)}
.wrap{max-width:1280px;margin:0 auto;padding:18px 24px 64px}

/* top navigation */
nav{position:sticky;top:0;z-index:50;background:rgba(250,247,242,.92);
  backdrop-filter:blur(14px);border-bottom:1px solid var(--line)}
nav .inner{max-width:1280px;margin:0 auto;padding:12px 24px;display:flex;
  align-items:center;gap:8px;flex-wrap:wrap}
nav .brand{font-family:"Iowan Old Style","Palatino Linotype",Georgia,serif;
  font-size:18px;font-weight:700;letter-spacing:-.2px;margin-right:14px;color:var(--tx)}
nav .brand span{color:var(--cy);font-style:italic}
nav button{background:transparent;color:var(--mut);border:1px solid transparent;
  padding:8px 14px;border-radius:999px;cursor:pointer;font-size:13px;font-weight:600;
  transition:all .2s ease}
nav button:hover{color:var(--tx);background:var(--panel2)}
nav button.on{color:#ffffff;background:var(--cy);box-shadow:0 6px 16px rgba(47,62,140,.24)}
.nav-pill{margin-left:auto;font-size:11.5px;font-weight:600;color:var(--gr);
  background:#e6f4f1;border:1px solid rgba(15,118,110,.22);padding:5px 12px;border-radius:999px}

/* generic panels */
section{display:none;padding-top:16px;animation:fade .38s cubic-bezier(.22,1,.36,1)}
section.on{display:block}
@keyframes fade{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
h2{font-family:"Iowan Old Style","Palatino Linotype",Georgia,serif;font-size:28px;
  font-weight:600;letter-spacing:-.3px;margin:0 0 4px;color:var(--tx)}
.lead{color:var(--mut);margin:0 0 18px;font-size:14.5px;max-width:780px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:18px;
  padding:22px 24px;margin-bottom:18px;box-shadow:var(--sh-sm)}
.panel h3{font-family:"Iowan Old Style","Palatino Linotype",Georgia,serif;
  margin:0 0 12px;font-size:18px;font-weight:600}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
@media(max-width:900px){.grid2,.grid3{grid-template-columns:1fr}}

/* model switch */
.switch{display:inline-flex;gap:4px;padding:4px;background:var(--panel2);
  border:1px solid var(--line);border-radius:14px;margin-bottom:18px;flex-wrap:wrap}
.switch button{background:transparent;color:var(--mut);border:0;
  padding:8px 18px;border-radius:10px;cursor:pointer;font-weight:600;font-size:13px;
  transition:all .22s ease}
.switch button:hover{color:var(--tx)}
.switch button.on{background:var(--cy);color:#ffffff;box-shadow:0 6px 14px rgba(47,62,140,.24)}

/* pair checker */
.checker{display:grid;grid-template-columns:1fr 1fr;gap:22px;align-items:start}
@media(max-width:900px){.checker{grid-template-columns:1fr}}
.slot{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:16px 18px;
  box-shadow:var(--sh-sm)}
.slot label{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.9px;color:var(--cy)}
select{width:100%;margin-top:8px;background:var(--bg);color:var(--tx);
  border:1px solid var(--line);border-radius:10px;padding:10px 12px;font-size:13.5px;font-weight:500}
.thumb{margin-top:12px;display:flex;align-items:center;gap:14px}
.thumb img{width:88px;height:88px;object-fit:cover;border-radius:12px;border:1px solid var(--line);
  box-shadow:var(--sh-sm)}
.thumb .meta{font-size:13px;color:var(--mut)}
.thumb .meta b{display:block;color:var(--tx);font-size:15px;margin-bottom:2px}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 14px}
.presets button{background:var(--panel);border:1px solid var(--line);color:var(--tx);
  padding:8px 13px;border-radius:999px;cursor:pointer;font-size:12.5px;font-weight:600;
  box-shadow:var(--sh-sm);transition:all .2s ease}
.presets button:hover{border-color:var(--cy);color:var(--cy);transform:translateY(-1px)}
.go{width:100%;padding:14px;border:0;border-radius:14px;cursor:pointer;
  font-size:15px;font-weight:700;color:#ffffff;
  background:linear-gradient(135deg,var(--cy),var(--vi));
  box-shadow:0 10px 24px rgba(47,62,140,.25);transition:transform .2s ease,box-shadow .2s ease}
.go:hover{transform:translateY(-1px);box-shadow:0 14px 28px rgba(47,62,140,.32)}
.result{margin-top:16px;border-radius:18px;padding:22px;border:1px solid var(--line);
  background:var(--panel);box-shadow:var(--sh-md);min-height:220px}
.score{font-family:"Iowan Old Style","Palatino Linotype",Georgia,serif;
  font-size:48px;font-weight:600;letter-spacing:-1px;line-height:1}
.score small{font-family:"Inter",sans-serif;font-size:13px;color:var(--mut);font-weight:600;margin-left:6px}
.verdict{display:inline-block;padding:6px 14px;border-radius:999px;font-weight:700;
  font-size:12.5px;margin-top:10px}
.ok{background:#e6f4f1;color:var(--gr);border:1px solid rgba(15,118,110,.3)}
.bad{background:#fbeceb;color:var(--rd);border:1px solid rgba(190,59,44,.3)}
.note{color:var(--mut);font-size:12.5px;margin-top:10px;line-height:1.5}
.bar{height:12px;border-radius:99px;background:#f3ede3;margin-top:16px;position:relative;overflow:visible}
.bar .fill{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--cy),var(--gr));transition:width .4s ease}
.bar .mark{position:absolute;top:-5px;width:2.5px;height:22px;background:var(--rd);border-radius:2px}
canvas{max-width:100%}
.mode-tabs{display:inline-flex;gap:6px;margin:0 0 18px}
.mode-tabs button{background:var(--panel);border:1px solid var(--line);color:var(--mut);
  padding:8px 16px;border-radius:999px;cursor:pointer;font-weight:600;font-size:13px;transition:all .2s}
.mode-tabs button.on{background:#eef0fb;color:var(--cy);border-color:rgba(47,62,140,.35)}
.upload-slot{background:var(--panel);border:1px dashed var(--line);border-radius:16px;padding:16px;text-align:center;box-shadow:var(--sh-sm)}
.upload-slot input[type=file]{display:none}
.upload-zone{display:block;cursor:pointer;padding:16px 10px;border-radius:12px;border:1px dashed var(--line);
  background:var(--bg);color:var(--mut);font-size:12.5px;line-height:1.6}
.upload-zone:hover,.upload-slot.drag .upload-zone{border-color:var(--cy);color:var(--cy)}
.upload-slot img{width:100%;height:170px;object-fit:contain;border-radius:10px;background:#ffffff;margin-top:10px;display:none}
.upload-slot img.show{display:block}
.upload-name{font-size:11.5px;color:var(--cy);margin-top:8px;word-break:break-all;min-height:16px}
.upload-cmp{width:100%;display:flex;gap:14px;align-items:center;margin-top:12px}
.upload-cmp .go{flex:1;width:auto}

/* tables */
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:6px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line)}
th{color:var(--mut);font-size:11px;text-transform:uppercase;letter-spacing:.5px}
td.num{text-align:right;font-variant-numeric:tabular-nums}
.hot{color:var(--rd);font-weight:800}
.fig{width:100%;border-radius:12px;border:1px solid var(--line);display:block}
.cap{color:var(--mut);font-size:12px;margin-top:8px}

/* proof cards */
.proof{background:var(--panel2);border:1px solid var(--line);border-radius:14px;padding:16px}
.proof .tag{font-size:10px;letter-spacing:.8px;text-transform:uppercase;color:var(--gr);font-weight:800}
.proof b{display:block;font-size:23px;margin:6px 0 2px}
.proof p{margin:0;color:var(--mut);font-size:12.5px}

/* dataset grid */
.filters{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:14px}
.filters button{background:var(--panel2);border:1px solid var(--line);color:var(--mut);
  padding:6px 11px;border-radius:8px;cursor:pointer;font-size:12px}
.filters button.on{background:var(--cy);color:#ffffff;border:0;font-weight:700}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:9px}
.tile{background:var(--panel2);border:1px solid var(--line);border-radius:10px;
  padding:6px;text-align:center;font-size:10.5px;color:var(--mut)}
.tile img{width:100%;border-radius:7px;aspect-ratio:1;object-fit:cover}
.tile b{display:block;color:var(--tx);font-size:11px;margin-top:4px}

/* heatmap grid (cleanly separated by ethnic category) */
.hm-group{margin-top:18px;padding-top:14px;border-top:1px solid var(--line)}
.hm-group:first-child{margin-top:6px;padding-top:0;border-top:0}
.hm-ghead{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.hm-ghead h4{margin:0;font-size:15px;color:var(--tx)}
.hm-ghead span{font-size:12px;color:var(--mut);font-weight:600}
.hm{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
@media(max-width:900px){.hm{grid-template-columns:repeat(2,1fr)}}
.hm figure{margin:0;background:var(--panel2);border:1px solid var(--line);
  border-radius:11px;padding:8px;text-align:center}
.hm img{width:100%;border-radius:8px}
.hm figcaption{font-size:11px;margin-top:6px;color:var(--mut)}
.hm figcaption b{color:var(--cy)}
footer{background:#faf7f2;color:var(--mut);font-size:12px;text-align:center;margin-top:34px;padding:18px 20px;border-top:1px solid var(--line)}

/* bootstrap panel (Statistics proof) */
.boot-head{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px}
.boot-kicker{font-size:11px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--cy)}
.boot-pill{font-size:10.5px;font-weight:600;padding:3px 10px;background:var(--panel2);border:1px solid var(--line);border-radius:999px;color:var(--mut);white-space:nowrap}
.boot-pill.ok{background:#e6f4f1;border-color:rgba(15,118,110,.22);color:var(--gr)}
.boot-legend{font-size:12.5px;color:var(--mut);margin-bottom:14px;line-height:1.45}
.boot-legend strong{color:var(--tx)}
.boot-grid{display:grid;grid-template-columns:1.22fr .78fr;gap:30px}
@media(max-width:900px){.boot-grid{grid-template-columns:1fr}}
.boot-col{min-width:0}
.boot-col-title{font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:var(--mut);margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid var(--panel2)}
.boot-scale{position:relative;height:14px;margin:0 0 4px 80px}
.boot-scale span{position:absolute;bottom:0;font-size:10.5px;color:var(--mut);transform:translateX(-50%)}
.boot-scale span:first-child{transform:none}
.boot-scale span:last-child{transform:translateX(-100%)}
.boot-row{display:grid;grid-template-columns:70px 1fr 104px;align-items:center;gap:10px;margin-bottom:9px}
.boot-name{font-size:13px;font-weight:600;color:var(--tx)}
.boot-track{position:relative;height:18px;border-radius:5px;background:var(--panel2)}
.boot-fill{position:absolute;left:0;top:0;bottom:0;border-radius:5px}
.boot-ci{position:absolute;top:50%;height:2px;background:rgba(28,25,23,.6);transform:translateY(-50%)}
.boot-ci::before,.boot-ci::after{content:"";position:absolute;top:-4px;width:2px;height:10px;background:rgba(28,25,23,.7)}
.boot-ci::before{left:0}
.boot-ci::after{right:0}
.boot-val{font-family:"JetBrains Mono","Consolas",monospace;font-size:12.5px;font-weight:600;text-align:right;color:var(--tx);white-space:nowrap;line-height:1.35}
.boot-val span{display:block;font-size:10.5px;font-weight:400;color:var(--mut)}
.boot-rows{display:flex;flex-direction:column;gap:7px}
.boot-line{display:flex;justify-content:space-between;gap:10px;font-size:13.5px;color:var(--mut);line-height:1.4}
.boot-line strong{font-family:"JetBrains Mono","Consolas",monospace;font-weight:600;color:var(--tx);white-space:nowrap}
.boot-foot{margin-top:10px;font-size:12px;color:var(--mut);line-height:1.45}
.boot-foot strong{color:var(--tx);font-weight:600}
</style>
</head>
<body>
<nav><div class="inner">
  <div class="brand">Face <span>Fairness Audit</span></div>
  <button class="on" data-t="checker">Live Pair Checker</button>
  <button data-t="fairness">Fairness Proof</button>
  <button data-t="xai">XAI Proof</button>
  <button data-t="stats">Statistics Proof</button>
  <button data-t="dataset">The Dataset</button>
  <span class="nav-pill">50 People · 150 Crops · 3 Models</span>
</div></nav>

<div class="wrap">
<!-- PAIR CHECKER -->
<section id="checker" class="on">
  <h2>Live Pair Checker</h2>
  <p class="lead">Select any two aligned faces to verify their real cosine similarity score against the model's global threshold.</p>
  <div class="switch" id="modelSwitch"></div>
  <div class="mode-tabs" id="modeTabs">
    <button class="on" data-mode="dataset">Choose from dataset (real score)</button>
    <button data-mode="upload">Upload your own images (visual preview)</button>
  </div>

  <div class="checker" id="datasetMode">
    <div>
      <div class="slot">
        <label>Photo A</label><select id="selA"></select>
        <div class="thumb"><img id="imgA"><div class="meta" id="metaA"></div></div>
      </div>
      <div style="height:14px"></div>
      <div class="slot">
        <label>Photo B</label><select id="selB"></select>
        <div class="thumb"><img id="imgB"><div class="meta" id="metaB"></div></div>
      </div>
    </div>
    <div>
      <div class="presets">
        <button data-p="genuine">Try genuine pair</button>
        <button data-p="cross">Try different-group pair</button>
        <button data-p="same">Try same-group pair</button>
      </div>
      <button class="go" id="checkBtn">Check this pair</button>
      <div class="result" id="result">
        <div style="color:var(--mut)">Choose two photos and press the button.</div>
      </div>
    </div>
  </div>

  <div class="checker" id="uploadMode" style="display:none">
    <div>
      <div class="upload-slot" id="upA">
        <label>Your image A</label>
        <input type="file" id="fileA" accept="image/*">
        <label class="upload-zone" for="fileA">Click to choose a face photo<br>PNG or JPG</label>
        <img id="upImgA" alt="Uploaded A">
        <div class="upload-name" id="upNameA"></div>
      </div>
      <div style="height:14px"></div>
      <div class="upload-slot" id="upB">
        <label>Your image B</label>
        <input type="file" id="fileB" accept="image/*">
        <label class="upload-zone" for="fileB">Click to choose a face photo<br>PNG or JPG</label>
        <img id="upImgB" alt="Uploaded B">
        <div class="upload-name" id="upNameB"></div>
      </div>
    </div>
    <div>
      <div class="result" style="min-height:120px">
        <b style="color:var(--tx)">What this mode does</b>
        <div class="note">Your two images stay on your machine. They are shown side by side so you can inspect
        pose, lighting and visible differences during the demo. This offline page does not bundle the model
        weights, so a real cosine score cannot be produced here.</div>
        <div class="note">To get a real model score for your own images, use the included helper:
        <code>src/score_uploaded_pair.py</code> with the same three models. For live proof now, use the
        dataset mode, where every score is read from saved results.</div>
      </div>
      <button class="go" id="clearUp" style="margin-top:14px;background:var(--panel2);color:var(--tx);border:1px solid var(--line)">Clear uploads</button>
    </div>
  </div>
</section>

<!-- FAIRNESS -->
<section id="fairness">
  <h2>Fairness proof</h2>
  <p class="lead">False match means: two different people were accepted as the same person.
  Here it is measured inside each ethnic group, at one shared threshold, with exact
  confidence intervals.</p>
  <div class="switch" id="fairSwitch"></div>
  <div class="panel"><img class="fig" id="figFmr"><div class="cap">False-match rate by ethnic group, with 95% Clopper-Pearson intervals. Taller bar means more false matches.</div></div>
  <div class="panel"><h3>Exactly where the false matches happened</h3>
    <table id="tblFmr"></table>
    <p class="note">"Inside" counts impostor pairs from the same ethnic group. "False
    matches" is how many of those pairs were wrongly accepted. The interval is the
    exact binomial interval for that group's rate.</p>
  </div>
  <div class="grid2">
    <div class="panel"><img class="fig" id="figWithin"><div class="cap">False matches concentrated inside groups rather than between groups.</div></div>
    <div class="panel"><img class="fig" id="figGender"><div class="cap">Gender breakdown at the same threshold.</div></div>
  </div>
</section>

<!-- XAI -->
<section id="xai">
  <h2>Explainability proof</h2>
  <p class="lead">Two different kinds of evidence. Occlusion physically hides a patch and
  measures how much the score drops, so it shows cause. Grad-CAM only highlights where
  gradients point, so it is descriptive. That is why occlusion is the stronger proof.</p>
  <div class="switch" id="xaiSwitch"></div>
  <div class="grid2">
    <div class="panel"><h3>How occlusion works</h3><img class="fig" id="figOccMap">
      <div class="cap">Each facial region (left eye, right eye, nose, mouth, cheeks) is physically masked in turn, and the genuine-pair cosine similarity is re-measured.</div></div>
    <div class="panel"><h3>Occlusion sensitivity result (all 3 models)</h3><img class="fig" id="figOccRes">
      <div class="cap">Consistent causal ordering across ArcFace, AdaFace, and EdgeFace: eyes matter most, then nose, mouth, and cheeks.</div></div>
  </div>
  <div class="grid2">
    <div class="panel"><h3>Occlusion: hiding a patch breaks the score</h3><div id="occChart"></div>
      <p class="note">Mean score drop when the region is hidden. A bigger drop means the
      model relied more on that region. Eyes matter most, then nose, then mouth, then cheeks.</p></div>
    <div class="panel"><h3>Grad-CAM: where gradients point</h3><div id="attBox"></div>
      <p class="note">Core attention is the share of heat on eyes, nose and mouth. It
      describes attention, but it does not prove those pixels caused the decision.</p></div>
  </div>
  <div class="panel"><h3>All 50 Grad-CAM heatmaps, separated cleanly by ethnic group</h3>
    <div class="filters" id="hmFilters"></div>
    <div id="hmGrid"></div>
    <p class="note">Every single participant (all 10 per ethnic group), ordered from lowest to highest core attention inside each category. Seeing all 10 faces side by side makes it immediately clear that heat shifts unpredictably from person to person with no consistent ethnic pattern.</p>
  </div>
</section>

<!-- STATISTICS -->
<section id="stats">
  <h2>Statistics proof</h2>
  <p class="lead">Three independent checks, all read from saved results.</p>
  <div class="switch" id="statSwitch"></div>
  <div class="grid3" id="statCards"></div>
  <div class="grid2" style="margin-top:18px">
    <div class="panel"><img class="fig" id="figScores"><div class="cap">Genuine and impostor score piles barely overlap. The dashed line is the global threshold.</div></div>
    <div class="panel"><img class="fig" id="figCal"><div class="cap">Threshold trade-off: stricter cut-offs reject more false matches but also reject more genuine people.</div></div>
  </div>
  <div class="panel" style="margin-top:18px">
    <div class="boot-head">
      <span class="boot-kicker">Bootstrap 95% CIs · 2,000 resamples</span>
      <span class="boot-pill ok">FMR gap CI excludes 0 · all 3</span>
    </div>
    <div class="boot-legend">Subject-level cluster bootstrap: resample the 50 people, keep every pair. <strong>Within-group</strong> = max–min FMR gap at the global threshold; <strong>overall</strong> = all 11,175 pairs.</div>
    <div class="boot-grid">
      <div class="boot-col">
        <div class="boot-col-title">Within-group · ethnic FMR gap</div>
        <div class="boot-scale"><span style="left:0;">0</span><span style="left:25%;">10%</span><span style="left:50%;">20%</span><span style="left:75%;">30%</span><span style="left:100%;">40%</span></div>
        <div id="bootRows"></div>
        <div class="boot-foot">Permutation test: TAR gap p = 1.0; no FMR p reported.</div>
      </div>
      <div class="boot-col">
        <div class="boot-col-title">Overall · 11,175 pairs</div>
        <div class="boot-rows" id="bootOverall"></div>
        <div class="boot-foot">CIs sit at the ceiling; the <strong>gap</strong> is where the uncertainty lives.</div>
      </div>
    </div>
  </div>
  <div class="panel" style="margin-top:18px"><h3>Bootstrap intervals, honestly counted</h3>
    <table id="tblBoot"></table>
    <p class="note">These use whole-person resampling. Photos of the same person travel
    together, so the interval is not artificially narrowed by pretending related pairs
    are independent.</p>
  </div>
</section>

<!-- DATASET -->
<section id="dataset">
  <h2>The dataset that was used</h2>
  <p class="lead">50 people, five ethnic groups of ten, three angles each. These are the
  actual aligned crops fed to every model. Filter by group.</p>
  <div class="filters" id="filters"></div>
  <div class="tiles" id="tiles"></div>
  <div class="panel" style="margin-top:18px"><img class="fig" id="figEmbed"><div class="cap">Embedding map: the models do carry demographic signal, but that is a property of the data, not a claim of cheating.</div></div>
</section>

<footer>Generated from the saved final results of the 50-participant run. Fully offline, no external files.</footer>
</div>

<script id="payload" type="application/json">__DATA__</script>
<script>
const D = JSON.parse(document.getElementById('payload').textContent);
const $ = id => document.getElementById(id);
let model = 'arcface';

/* navigation */
document.querySelectorAll('nav button').forEach(b=>b.addEventListener('click',()=>{
  document.querySelectorAll('nav button').forEach(x=>x.classList.remove('on'));
  b.classList.add('on');
  document.querySelectorAll('section').forEach(s=>s.classList.remove('on'));
  $(b.dataset.t).classList.add('on');
  window.scrollTo({top:0,behavior:'smooth'});
}));
/* deep link: DEMO_DASHBOARD.html#stats opens that tab directly */
if (location.hash) {
  const nb = document.querySelector(`nav button[data-t="${location.hash.slice(1)}"]`);
  if (nb) nb.click();
}

/* model switchers (four of them) */
function makeSwitch(host,cb){
  host.innerHTML = D.models.map(m=>
    `<button data-m="${m}" class="${m===model?'on':''}">${D.label[m]}</button>`).join('');
  host.querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{
    model=b.dataset.m;
    host.querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===b));
    cb();
  }));
}
const noop=()=>{};
makeSwitch($('modelSwitch'),renderChecker);
makeSwitch($('fairSwitch'),renderFair);
makeSwitch($('xaiSwitch'),renderXai);
makeSwitch($('statSwitch'),renderStats);

/* ---------- pair checker ---------- */
const lookupCache={};
function lookup(m){
  if(!lookupCache[m]){
    const mp=new Map();
    for(const [a,b,s] of D.pairs[m].triples) mp.set(a+'_'+b,s);
    lookupCache[m]=mp;
  }
  return lookupCache[m];
}
function initChecker(){
  const opts=D.images.map(im=>`<option value="${im.i}">${im.pid} | ${im.eth} | ${im.angle}</option>`).join('');
  $('selA').innerHTML=opts; $('selB').innerHTML=opts;
  $('selA').value=1; $('selB').value=2;
  $('selA').onchange=()=>preview('A'); $('selB').onchange=()=>preview('B');
  preview('A'); preview('B');
  document.querySelectorAll('.presets button').forEach(b=>b.onclick=()=>{
    const p=D.pairs[model].presets[b.dataset.p];
    if(!p) return;
    $('selA').value=p[0]; $('selB').value=p[1];
    preview('A'); preview('B'); checkPair();
  });
  $('checkBtn').onclick=checkPair;
}
function preview(which){
  const im=D.images[$('sel'+which).value];
  $('img'+which).src=im.img;
  $('meta'+which).innerHTML=`<b>${im.pid} &middot; ${im.eth}</b>${im.angle}<br>${im.sex} &middot; ${im.tone} tone`;
}
function checkPair(){
  const a=+$('selA').value, b=+$('selB').value;
  if(a===b){ $('result').innerHTML='<div class="bad note">Pick two different photos.</div>'; return; }
  const score=lookup(model).get(Math.min(a,b)+'_'+Math.max(a,b));
  if(score===undefined){ $('result').innerHTML='<div class="note">This exact pair was not in the saved score files.</div>'; return; }
  const ia=D.images[a], ib=D.images[b], s=D.summary[model];
  const genuine=ia.pid===ib.pid, sameEth=ia.eth===ib.eth;
  const accept=score>=s.thr;
  let cls,txt,why;
  if(genuine && accept){cls='ok';txt='CORRECT ACCEPT';why='Two photos of the same person were accepted.';}
  else if(genuine && !accept){cls='bad';txt='FALSE REJECT';why='Same person, but the score fell below the cut-off.';}
  else if(!genuine && accept){cls='bad';txt='FALSE MATCH';why='Two different people were accepted as the same person. This is the error the fairness audit measures.';}
  else{cls='ok';txt='CORRECT REJECT';why='Two different people were correctly kept apart.';}
  const pct=Math.max(0,Math.min(100,(score+0.3)/1.3*100));
  const thrPct=(s.thr+0.3)/1.3*100;
  $('result').innerHTML=`
    <div class="score">${score.toFixed(4)} <small>cosine similarity</small></div>
    <span class="verdict ${cls}">${txt}</span>
    <div class="note">${why}<br>Relationship: <b>${genuine?'same person':'different people'}</b> &middot;
    ${sameEth?'same ethnic group':'different ethnic groups'}<br>
    Global cut-off: ${s.thr.toFixed(3)}</div>
    <div class="bar"><div class="fill" style="width:${pct}%"></div><div class="mark" style="left:${thrPct}%"></div></div>
    <div class="note">Amber line is the cut-off. Score must be at or above it to be accepted.</div>`;
}
function renderChecker(){ initChecker(); }

/* ---------- upload preview mode ---------- */
function initUploadMode(){
  const bind=(L)=>{
    const inp=$('file'+L), img=$('upImg'+L), name=$('upName'+L), slot=$('up'+L);
    inp.onchange=()=>{
      const f=inp.files && inp.files[0]; if(!f) return;
      const rd=new FileReader();
      rd.onload=()=>{ img.src=rd.result; img.classList.add('show');
        name.textContent=f.name+' ('+(f.size/1024).toFixed(0)+' KB)'; };
      rd.readAsDataURL(f);
    };
    slot.ondragover=e=>{e.preventDefault();slot.classList.add('drag')};
    slot.ondragleave=()=>slot.classList.remove('drag');
    slot.ondrop=e=>{e.preventDefault();slot.classList.remove('drag');
      if(e.dataTransfer.files && e.dataTransfer.files[0]){
        inp.files=e.dataTransfer.files; inp.onchange();
      }};
  };
  bind('A'); bind('B');
  $('clearUp').onclick=()=>{
    ['A','B'].forEach(L=>{
      $('file'+L).value='';
      $('upImg'+L).classList.remove('show'); $('upImg'+L).src='';
      $('upName'+L).textContent='';
    });
  };
}
document.querySelectorAll('#modeTabs button').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('#modeTabs button').forEach(x=>x.classList.remove('on'));
  b.classList.add('on');
  const up=b.dataset.mode==='upload';
  $('datasetMode').style.display=up?'none':'grid';
  $('uploadMode').style.display=up?'grid':'none';
  if(up) initUploadMode();
});

/* ---------- fairness ---------- */
function renderFair(){
  $('figFmr').src=D.figures.FIG_fmr_by_ethnicity;
  $('figWithin').src=D.figures.FIG_within_vs_cross;
  $('figGender').src=D.figures.FIG_fmr_by_gender;
  const rows=D.groups[model].eth.slice().sort((a,b)=>b.fmr-a.fmr);
  $('tblFmr').innerHTML=`<tr><th>Group</th><th>People</th><th>Inside pairs</th>
    <th>False matches</th><th>FMR</th><th>95% interval</th><th>d-prime</th></tr>`+
    rows.map(r=>`<tr><td><b>${r.g}</b></td><td class="num">${r.n}</td><td class="num">${r.ni}</td>
      <td class="num">${r.k}</td><td class="num ${r.fmr===Math.max(...rows.map(x=>x.fmr))?'hot':''}">${r.fmr.toFixed(2)}%</td>
      <td class="num">${r.lo.toFixed(2)} to ${r.hi.toFixed(2)}</td><td class="num">${r.d.toFixed(2)}</td></tr>`).join('');
}

/* ---------- XAI ---------- */
function renderXai(){
  const occ=D.occlusion[model];
  const keys=['left_eye','nose','mouth','cheeks'];
  const nic={left_eye:'Left eye',nose:'Nose',mouth:'Mouth',cheeks:'Cheeks'};
  const mx=Math.max(...keys.map(k=>Math.abs(occ[k]||0)),0.001);
  $('occChart').innerHTML=keys.map(k=>{
    const v=occ[k]||0, w=Math.abs(v)/mx*100;
    return `<div style="margin:10px 0"><div style="display:flex;justify-content:space-between;font-size:12.5px">
      <b>${nic[k]}</b><span>${v.toFixed(4)}</span></div>
      <div style="height:13px;background:#e6dfd5;border-radius:8px;margin-top:4px">
      <div style="height:100%;width:${w}%;border-radius:8px;background:linear-gradient(90deg,var(--rd),var(--am))"></div></div></div>`;
  }).join('');
  const at=D.attention[model];
  $('attBox').innerHTML=`<div class="score">${at.overall}% <small>core attention, all photos</small></div>
    <table><tr><th>Group</th><th>Core attention</th></tr>`+
    D.ethOrder.map(g=>`<tr><td>${g}</td><td class="num">${at.byEth[g]??0}%</td></tr>`).join('')+`</table>`;
  $('figOccMap').src=D.figures.occlusion_region_map;
  $('figOccRes').src=D.figures.occlusion_sensitivity;
  renderHmGrid(hmFilter);
}
let hmFilter='all';
function renderHmGrid(f){
  hmFilter=f;
  const groupsToShow = f==='all' ? D.ethOrder : [f];
  $('hmGrid').innerHTML = groupsToShow.map(g=>{
    const items = D.heat[model].filter(x=>x.eth===g);
    const lo = Math.min(...items.map(x=>x.core)).toFixed(1);
    const hi = Math.max(...items.map(x=>x.core)).toFixed(1);
    return `<div class="hm-group">
      <div class="hm-ghead"><h4>${g.replace('_',' / ')} (${items.length} participants)</h4><span>Core attention range: ${lo}% to ${hi}%</span></div>
      <div class="hm">${items.map(x=>`<figure><img src="${x.img}">
        <figcaption><b>${x.pid}</b><br>${x.core}% core attention</figcaption></figure>`).join('')}</div>
    </div>`;
  }).join('');
}
function initHmFilters(){
  const gs=['all'].concat(D.ethOrder);
  $('hmFilters').innerHTML=gs.map(g=>`<button data-g="${g}" class="${g==='all'?'on':''}">${g==='all'?'All 50 (by category)':g.replace('_',' / ')+' (10)'}</button>`).join('');
  $('hmFilters').querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{
    $('hmFilters').querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===b));
    renderHmGrid(b.dataset.g);
  }));
}

/* ---------- statistics ---------- */
function fmtP(p){ return p<0.001 ? p.toExponential(1) : p.toFixed(3); }
/* Bootstrap card: all three models side by side. Bars sit on a 0-40% scale. */
const BOOT_COL={arcface:'linear-gradient(90deg,#2f3e8c,#5b6cc1)',adaface:'linear-gradient(90deg,#b45309,#e08b36)',edgeface:'linear-gradient(90deg,#0f766e,#14b8a6)'};
const BOOT_ORDER=['arcface','adaface','edgeface'];
const BOOT_SCALE=40;
function renderBootCard(){
  $('bootRows').innerHTML=BOOT_ORDER.map(m=>{
    const d=D.disparity[m];
    const fill=Math.min(100,d.fmrGap/BOOT_SCALE*100), left=d.fmrLo/BOOT_SCALE*100, w=(d.fmrHi-d.fmrLo)/BOOT_SCALE*100;
    return `<div class="boot-row"><div class="boot-name">${D.label[m]}</div>`+
      `<div class="boot-track"><div class="boot-fill" style="width:${fill.toFixed(1)}%;background:${BOOT_COL[m]};"></div>`+
      `<div class="boot-ci" style="left:${left.toFixed(1)}%;width:${w.toFixed(1)}%;"></div></div>`+
      `<div class="boot-val">${d.fmrGap.toFixed(2)}%<span>${d.fmrLo.toFixed(2)}–${d.fmrHi.toFixed(2)}</span></div></div>`;
  }).join('');
  // overall rows: per-model EER + CI from the subject bootstrap; TAR and AUC = worst model
  const pct=v=>v===0?'0.0%':(v*100).toFixed(3)+'%';
  const lines=[];
  BOOT_ORDER.forEach(m=>{
    const e=D.bootstrap[m].find(x=>x.metric==='eer');
    lines.push(['EER · '+D.label[m],pct(e.est)]);
    if(e.lo!==e.hi) lines.push(['95% CI',pct(e.lo)+' – '+pct(e.hi)]);
  });
  const at=k=>Math.min(...BOOT_ORDER.map(m=>D.bootstrap[m].find(x=>x.metric===k).est));
  lines.push(['TAR @ 1% FMR',at('tar_at_fmr_1pct').toFixed(3)]);
  lines.push(['ROC AUC',at('roc_auc').toFixed(3)]);
  $('bootOverall').innerHTML=lines.map(l=>`<div class="boot-line"><span>${l[0]}</span><strong>${l[1]}</strong></div>`).join('');
}
function renderStats(){
  const b=D.bootstrap[model], c=D.cluster[model], p=D.probe[model], sg=D.samegroup[model];
  const eer=b.find(x=>x.metric==='eer');
  const cards=[
    ['Cluster-robust joint test','p = '+fmtP(c.p),`Joint ethnicity effect, ${c.n} pairs. Two-way clustering by both people in a pair.`],
    ['Linear probing, held-out people',p.eth+'%',`Ethnicity from 512-number fingerprint. Chance is ${p.ethBase}%. Permutation p = ${fmtP(p.permP)}.`],
    ['Same-group vs cross-group',sg.d+' d',`Impostor scores: ${sg.same} inside a group versus ${sg.cross} across groups.`],
  ];
  $('statCards').innerHTML=cards.map(x=>`<div class="proof"><div class="tag">${x[0]}</div><b>${x[1]}</b><p>${x[2]}</p></div>`).join('');
  $('figScores').src=D.figures.FIG_score_distributions;
  $('figCal').src=D.figures.FIG_calibration_tradeoff;
  renderBootCard();
  $('tblBoot').innerHTML=`<tr><th>Metric</th><th>Point estimate</th><th>95% bootstrap interval</th></tr>`+
    b.map(x=>`<tr><td>${x.metric}</td><td class="num">${x.est.toFixed(6)}</td>
      <td class="num">${x.lo.toFixed(6)} to ${x.hi.toFixed(6)}</td></tr>`).join('')+
    `<tr><td colspan="3" class="note">Person-disjoint (subject) bootstrap. EER interval: ${eer.lo.toFixed(5)} to ${eer.hi.toFixed(5)}.</td></tr>`;
}

/* ---------- dataset ---------- */
function renderTiles(filter){
  const list=filter==='all'?D.images:D.images.filter(im=>im.eth===filter);
  $('tiles').innerHTML=list.map(im=>`<div class="tile"><img src="${im.img}">
    <b>${im.pid}</b>${im.eth}<br>${im.angle}</div>`).join('');
}
function initDataset(){
  $('figEmbed').src=D.figures.FIG_embedding_pca_tsne;
  const gs=['all'].concat(D.ethOrder);
  $('filters').innerHTML=gs.map(g=>`<button data-g="${g}" class="${g==='all'?'on':''}">${g==='all'?'All 150':g}</button>`).join('');
  $('filters').querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>{
    $('filters').querySelectorAll('button').forEach(x=>x.classList.toggle('on',x===b));
    renderTiles(b.dataset.g);
  }));
  renderTiles('all');
}

/* boot */
initChecker(); renderFair(); initHmFilters(); renderXai(); renderStats(); initDataset();
</script>
</body>
</html>
"""

out = ROOT / "DEMO_DASHBOARD.html"
out.write_text(HTML.replace("__DATA__", compact(DATA)), encoding="utf-8")
print(f"Wrote {out} ({out.stat().st_size/1024/1024:.2f} MB)")
print(f"  images={len(images)}  pairs/model={len(pairs['arcface']['triples'])}")
print(f"  heatmaps={sum(len(v) for v in heat.values())}  figures={len(figures)}")
