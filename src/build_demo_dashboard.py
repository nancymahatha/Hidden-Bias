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
summaries, groups, bootstrap, cluster, probe, samegroup, occlusion, attention = {}, {}, {}, {}, {}, {}, {}, {}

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
]
figures = {}
for n in fig_names:
    figures[n] = uri(RES / f"{n}.png")

heat = {}
for m in MODELS:
    heat[m] = {}
    for g in ETH_ORDER:
        p = RES / "gradcam" / m / f"cam_{g}_rep.png"
        heat[m][g] = uri(p)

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
<title>Face Fairness Audit - Live Demo Dashboard</title>
<style>
:root{
  --bg:#080d1a; --panel:#111a30; --panel2:#16213b; --line:#26345a;
  --tx:#e9f0ff; --mut:#93a4c4; --cy:#38bdf8; --vi:#a78bfa;
  --gr:#34d399; --rd:#fb7185; --am:#fbbf24;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--tx);
  font-family:"Segoe UI",system-ui,-apple-system,sans-serif;line-height:1.5}
a{color:var(--cy)}
.wrap{max-width:1280px;margin:0 auto;padding:0 22px 70px}

/* top navigation */
nav{position:sticky;top:0;z-index:50;background:rgba(8,13,26,.92);
  backdrop-filter:blur(12px);border-bottom:1px solid var(--line)}
nav .inner{max-width:1280px;margin:0 auto;padding:11px 22px;display:flex;
  align-items:center;gap:10px;flex-wrap:wrap}
nav .brand{font-weight:800;letter-spacing:.3px;margin-right:14px}
nav .brand span{background:linear-gradient(90deg,var(--cy),var(--vi));
  -webkit-background-clip:text;background-clip:text;color:transparent}
nav button{background:transparent;color:var(--mut);border:1px solid transparent;
  padding:7px 13px;border-radius:9px;cursor:pointer;font-size:13.5px;font-weight:600}
nav button:hover{color:var(--tx);background:var(--panel2)}
nav button.on{color:#06121f;background:linear-gradient(90deg,var(--cy),var(--vi));border:0}

/* hero */
header{padding:42px 0 8px}
h1{margin:0;font-size:35px;line-height:1.15;letter-spacing:-.5px}
.sub{color:var(--mut);margin-top:10px;font-size:15.5px;max-width:820px}
.badge{display:inline-block;padding:4px 10px;border-radius:999px;font-size:11px;
  font-weight:700;letter-spacing:.6px;text-transform:uppercase;
  background:rgba(56,189,248,.13);color:var(--cy);border:1px solid rgba(56,189,248,.35)}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
  gap:12px;margin-top:24px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px}
.stat b{display:block;font-size:27px;letter-spacing:-.5px;
  background:linear-gradient(90deg,var(--cy),var(--vi));-webkit-background-clip:text;
  background-clip:text;color:transparent}
.stat span{font-size:12px;color:var(--mut);text-transform:uppercase;letter-spacing:.5px}

/* generic panels */
section{display:none;padding-top:30px;animation:fade .35s ease}
section.on{display:block}
@keyframes fade{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
h2{font-size:23px;margin:0 0 4px}
.lead{color:var(--mut);margin:0 0 20px;font-size:14px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:16px;
  padding:22px;margin-bottom:18px}
.panel h3{margin:0 0 12px;font-size:16px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
@media(max-width:900px){.grid2,.grid3{grid-template-columns:1fr}}

/* model switch */
.switch{display:flex;gap:8px;margin-bottom:18px;flex-wrap:wrap}
.switch button{background:var(--panel);color:var(--mut);border:1px solid var(--line);
  padding:9px 18px;border-radius:10px;cursor:pointer;font-weight:700;font-size:13px}
.switch button.on{background:linear-gradient(90deg,var(--cy),var(--vi));
  color:#06121f;border:0}

/* pair checker */
.checker{display:grid;grid-template-columns:1fr 1fr;gap:20px}
@media(max-width:900px){.checker{grid-template-columns:1fr}}
.slot{background:var(--panel2);border:1px solid var(--line);border-radius:14px;padding:14px}
.slot label{font-size:11px;text-transform:uppercase;letter-spacing:.7px;color:var(--mut)}
select{width:100%;margin-top:7px;background:#0c1427;color:var(--tx);
  border:1px solid var(--line);border-radius:9px;padding:9px;font-size:13px}
.thumb{margin-top:10px;display:flex;align-items:center;gap:12px}
.thumb img{width:82px;height:82px;object-fit:cover;border-radius:10px;border:2px solid var(--line)}
.thumb .meta{font-size:12.5px;color:var(--mut)}
.thumb .meta b{display:block;color:var(--tx);font-size:14px}
.presets{display:flex;gap:8px;flex-wrap:wrap;margin:16px 0}
.presets button{background:var(--panel2);border:1px solid var(--line);color:var(--tx);
  padding:8px 12px;border-radius:9px;cursor:pointer;font-size:12.5px}
.presets button:hover{border-color:var(--cy)}
.go{width:100%;padding:13px;border:0;border-radius:11px;cursor:pointer;
  font-size:15px;font-weight:800;color:#06121f;
  background:linear-gradient(90deg,var(--cy),var(--vi))}
.result{margin-top:16px;border-radius:14px;padding:18px;border:1px solid var(--line);
  background:var(--panel2);min-height:210px}
.score{font-size:44px;font-weight:800;letter-spacing:-1px}
.score small{font-size:14px;color:var(--mut);font-weight:600}
.verdict{display:inline-block;padding:5px 12px;border-radius:999px;font-weight:800;
  font-size:13px;margin-top:6px}
.ok{background:rgba(52,211,153,.15);color:var(--gr);border:1px solid rgba(52,211,153,.4)}
.bad{background:rgba(251,113,133,.15);color:var(--rd);border:1px solid rgba(251,113,133,.4)}
.note{color:var(--mut);font-size:12.5px;margin-top:10px}
.bar{height:12px;border-radius:99px;background:#0b1427;margin-top:14px;position:relative;overflow:visible}
.bar .fill{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--cy),var(--vi))}
.bar .mark{position:absolute;top:-5px;width:2px;height:22px;background:var(--am)}
canvas{max-width:100%}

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
.filters button.on{background:var(--cy);color:#06121f;border:0;font-weight:700}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(112px,1fr));gap:9px}
.tile{background:var(--panel2);border:1px solid var(--line);border-radius:10px;
  padding:6px;text-align:center;font-size:10.5px;color:var(--mut)}
.tile img{width:100%;border-radius:7px;aspect-ratio:1;object-fit:cover}
.tile b{display:block;color:var(--tx);font-size:11px;margin-top:4px}

/* heatmap grid */
.hm{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
@media(max-width:900px){.hm{grid-template-columns:repeat(2,1fr)}}
.hm figure{margin:0;background:var(--panel2);border:1px solid var(--line);
  border-radius:11px;padding:8px;text-align:center}
.hm img{width:100%;border-radius:8px}
.hm figcaption{font-size:11px;margin-top:6px;color:var(--mut)}
.hm figcaption b{color:var(--cy)}
footer{color:var(--mut);font-size:12px;text-align:center;margin-top:34px}
</style>
</head>
<body>
<nav><div class="inner">
  <div class="brand">FACE <span>FAIRNESS AUDIT</span></div>
  <button class="on" data-t="overview">Overview</button>
  <button data-t="checker">Live Pair Checker</button>
  <button data-t="fairness">Fairness Proof</button>
  <button data-t="xai">XAI Proof</button>
  <button data-t="stats">Statistics Proof</button>
  <button data-t="dataset">The Dataset</button>
</div></nav>

<div class="wrap">
<header>
  <span class="badge">Final 50-participant run</span>
  <h1>Face recognition fairness, made visible.</h1>
  <p class="sub">Five Nepali ethnic groups. Three face models. One question: does the
  model make the same mistakes for everyone? Every number on this page is read
  directly from the saved results. Nothing is recomputed or invented.</p>
  <div class="stats" id="heroStats"></div>
</header>

<!-- OVERVIEW -->
<section id="overview" class="on">
  <div class="panel">
    <h3>What this audit actually did</h3>
    <p class="lead" style="margin-bottom:12px">Each of the 50 people gave three angles. The
    original uploads were never scored. Every photo went through detection and alignment
    first, then the model turned it into a 512-number fingerprint. We then compared
    fingerprints: two photos of the same person should match, two different people should not.</p>
    <div class="grid3">
      <div class="proof"><div class="tag">Pipeline</div><b>150 crops</b><p>3 angles x 50 people, aligned to 112x112 after quality checks.</p></div>
      <div class="proof"><div class="tag">Comparisons</div><b>11,175 pairs</b><p>150 genuine plus 11,025 impostor pairs, for each of 3 models.</p></div>
      <div class="proof"><div class="tag">Global threshold</div><b id="ovThr"></b><p>One fixed cut-off for every group, so the comparison is fair.</p></div>
    </div>
  </div>
  <div class="grid2">
    <div class="panel"><h3>What we found</h3><p class="lead">
    All three models separated the two piles of scores extremely well, but the
    false-match rate was not equal across ethnic groups. The gap was real in all
    three models. We could not prove that one single group was worst, because the
    groups are small and the pairs are related to each other.
    </p></div>
    <div class="panel"><h3>Proof on this dashboard</h3><p class="lead">
    Try the live pair checker with a real saved score. Then look at the fairness
    charts, the occlusion proof, and the statistical checks. Each section shows
    the actual evidence, not just a claim.
    </p></div>
  </div>
</section>

<!-- PAIR CHECKER -->
<section id="checker">
  <h2>Live pair checker</h2>
  <p class="lead">Pick any two of the 150 aligned photos. The score shown is the real
  cosine similarity the model computed and saved. The cut-off is the model's global threshold.</p>
  <div class="switch" id="modelSwitch"></div>
  <div class="checker">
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
    <div class="panel"><h3>Occlusion: hiding a patch breaks the score</h3><div id="occChart"></div>
      <p class="note">Mean score drop when the region is hidden. A bigger drop means the
      model relied more on that region. Eyes matter most, then nose, then mouth, then cheeks.</p></div>
    <div class="panel"><h3>Grad-CAM: where gradients point</h3><div id="attBox"></div>
      <p class="note">Core attention is the share of heat on eyes, nose and mouth. It
      describes attention, but it does not prove those pixels caused the decision.</p></div>
  </div>
  <div class="panel"><h3>One representative heatmap per ethnic group (all three models)</h3>
    <div class="hm" id="hmGrid"></div>
    <p class="note">These are real Grad-CAM overlays saved by the project. Different
    ethnic groups do not show a clean, consistent attention pattern, so we do not claim
    a Grad-CAM-based bias story.</p>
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

/* hero */
$('heroStats').innerHTML = [
  ['50','people'],
  ['5','ethnic groups'],
  ['150','aligned crops'],
  ['11,175','pairs per model'],
  ['3','face models'],
  ['450','Grad-CAM maps']
].map(x=>`<div class="stat"><b>${x[0]}</b><span>${x[1]}</span></div>`).join('');
$('ovThr').textContent = D.summary.arcface.thr.toFixed(3);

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
      <div style="height:13px;background:#0b1427;border-radius:8px;margin-top:4px">
      <div style="height:100%;width:${w}%;border-radius:8px;background:linear-gradient(90deg,var(--rd),var(--am))"></div></div></div>`;
  }).join('');
  const at=D.attention[model];
  $('attBox').innerHTML=`<div class="score">${at.overall}% <small>core attention, all photos</small></div>
    <table><tr><th>Group</th><th>Core attention</th></tr>`+
    D.ethOrder.map(g=>`<tr><td>${g}</td><td class="num">${at.byEth[g]??0}%</td></tr>`).join('')+`</table>`;
  $('hmGrid').innerHTML=D.ethOrder.map(g=>`<figure><img src="${D.heat[model][g]}">
    <figcaption><b>${g}</b><br>${at.byEth[g]??0}% core attention</figcaption></figure>`).join('');
}

/* ---------- statistics ---------- */
function fmtP(p){ return p<0.001 ? p.toExponential(1) : p.toFixed(3); }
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
initChecker(); renderFair(); renderXai(); renderStats(); initDataset();
</script>
</body>
</html>
"""

out = ROOT / "DEMO_DASHBOARD.html"
out.write_text(HTML.replace("__DATA__", compact(DATA)), encoding="utf-8")
print(f"Wrote {out} ({out.stat().st_size/1024/1024:.2f} MB)")
print(f"  images={len(images)}  pairs/model={len(pairs['arcface']['triples'])}")
print(f"  heatmaps={sum(len(v) for v in heat.values())}  figures={len(figures)}")
