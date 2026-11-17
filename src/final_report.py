"""Build FINAL_PROJECT_REPORT.html - the terminating report for the whole project.

Unlike the other HTML deliverables (which each cover one stage), this reads the
actual result tables under ``results/`` and ``<model>_gradcam/`` and assembles
ONE self-contained page: dataset, pipeline, verification performance, all four
fairness dimensions, robustness checks, both XAI methods (including a
per-ethnicity Grad-CAM section), final findings, limitations, requirements
traceability and a deliverables index.

Every image is inlined. The 15 ethnicity contact sheets are downscaled and
JPEG-encoded on the fly so the page stays a few MB instead of ~40 MB.

Usage:
    python src/final_report.py
    python src/final_report.py --out my_report.html
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
META = ROOT / "metadata"

MODELS = ("arcface", "adaface", "edgeface")
LABEL = {"arcface": "ArcFace", "adaface": "AdaFace", "edgeface": "EdgeFace"}
ETH_ORDER = ("Newar", "Madheshi", "Brahmin", "Chettri", "Tamang_Rai")
TONE_ORDER = ("light", "medium", "dark")
ATTRS = (
    ("ethnicity", "Ethnicity", "s5a"),
    ("gender", "Sex", "s5b"),
    ("age_category", "Age band", "s5c"),
    ("skin_tone_category", "Skin tone", "s5d"),
)

# EdgeFace's worst-FMR group is only nominally Newar (16/405 vs Madheshi 15/405).
FMR_WORST = {"arcface": "Madheshi", "adaface": "Madheshi", "edgeface": "Newar"}
FMR_NEAR_TIE = {"edgeface": "Madheshi"}

# Historical snapshot from the 26 Oct 2026 run (git commit 95d80ec,
# RESULTS_SUMMARY.md section 4.1 and the tracked fairness CSVs). Kept here as a
# documented constant so the report can explain how the EdgeFace ranking moved.
OLD_RUN = {
    "when": "26 October 2026",
    "commit": "95d80ec",
    "participants": 42,
    "images": 141,
    "genuine_pairs": 178,
    "impostor_pairs": 9692,
    "groups": {
        "Brahmin": (11, 37, 621, 2.25),
        "Chettri": (9, 29, 370, 0.27),
        "Madheshi": (10, 36, 581, 3.44),
        "Newar": (9, 31, 426, 1.17),
        "Tamang_Rai": (2, 8, 0, None),  # too small -> excluded from that run's tables
    },
    "gap": 0.032,
    "gap_ci": (0.009, 0.118),
    "threshold": 0.32098017,
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def e(x) -> str:
    return html.escape(str(x if x is not None else ""), quote=True)


def pct(x, digits: int = 2) -> str:
    try:
        return f"{100 * float(x):.{digits}f}%"
    except (TypeError, ValueError):
        return "-"


def num(x, digits: int = 3) -> str:
    try:
        return f"{float(x):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def img_uri(path: Path, width: int | None = None, jpeg: bool = False, q: int = 72) -> str:
    """Inline a PNG/JPEG as a data URI; optionally downscale to keep size sane."""
    if not path.exists():
        return ""
    if width is None and not jpeg:
        return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return ""
    if width is not None and img.shape[1] > width:
        scale = width / img.shape[1]
        img = cv2.resize(img, (width, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    ext, mime = (".jpg", "image/jpeg") if jpeg else (".png", "image/png")
    params = [int(cv2.IMWRITE_JPEG_QUALITY), q] if jpeg else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        return ""
    return f"data:{mime};base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def figure(path: Path, caption: str, width: int | None = None,
           jpeg: bool = False, cls: str = "", q: int = 72) -> str:
    uri = img_uri(path, width=width, jpeg=jpeg, q=q)
    if not uri:
        return f'<p class="missing">[image not found: {e(path.name)}]</p>'
    return (
        f'<figure class="{cls}">'
        f'<img loading="lazy" src="{uri}" alt="{e(caption)}">'
        f'<figcaption>{caption}</figcaption></figure>'
    )


def table(headers: list[str], body: list[list[str]], cls: str = "") -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    rows = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>'


def callout(kind: str, title: str, text: str) -> str:
    return f'<div class="callout {kind}"><b>{title}</b><br>{text}</div>'


def section(sid: str, n: str, title: str, intro: str = "") -> list[str]:
    return [
        f'<section id="{sid}">',
        f'<h2><span class="secnum">{n}</span>{e(title)}</h2>',
        f'<p class="lead">{intro}</p>' if intro else "",
    ]


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------

def load_all():
    d = {}
    d["participants"] = read(META / "participants.csv")
    d["eligible"] = read(META / "eligible_aligned_images.csv")
    d["summary"] = {m: (read(RES / f"{m}_summary.csv") or [{}])[0] for m in MODELS}
    d["groups"] = {}
    d["disparity"] = {}
    d["permutation"] = {}
    d["effects"] = {}
    for m in MODELS:
        for attr, _, _ in ATTRS:
            d["groups"][(m, attr)] = read(RES / f"fairness_{m}_{attr}_groups.csv")
            d["disparity"][(m, attr)] = read(RES / f"fairness_{m}_{attr}_disparity.csv")
            d["permutation"][(m, attr)] = read(RES / f"fairness_{m}_{attr}_permutation.csv")
            d["effects"][(m, attr)] = read(RES / f"fairness_{m}_{attr}_effects.csv")
    d["occlusion"] = read(RES / "occlusion_sensitivity_summary.csv")
    d["cross_model"] = read(RES / "cross_model_summary.csv")
    d["quality"] = read(RES / "quality_stratified_summary.csv")
    d["probing"] = read(RES / "explain_linear_probing.csv")
    d["probing_split"] = read(RES / "explain_linear_probing_split_comparison.csv")
    d["probing_perm"] = read(RES / "explain_linear_probing_permutation_ethnicity.csv")
    d["samegroup"] = read(RES / "explain_samegroup_scores.csv")
    d["cluster"] = {
        m: read(RES / f"cluster_robust_{m}_ethnicity.csv") for m in MODELS
    }
    d["tone_cmp"] = read(RES / "skin_tone_self_vs_auto.csv")
    d["cam_eth"] = {
        m: read(ROOT / f"{m}_gradcam" / "attention_by_ethnicity.csv") for m in MODELS
    }
    d["cam_all"] = {
        m: read(ROOT / f"{m}_gradcam" / "attention_all.csv") for m in MODELS
    }
    d["cam_summary"] = read(RES / "gradcam" / "gradcam_attention_summary.csv")
    return d


# ---------------------------------------------------------------------------
# sections
# ---------------------------------------------------------------------------

def build_cover(d) -> str:
    n_p = len(d["participants"])
    n_img = len(d["eligible"])
    eth_counts = defaultdict(int)
    sex_counts = defaultdict(int)
    tone_counts = defaultdict(int)
    for p in d["participants"]:
        eth_counts[p.get("ethnicity", "?")] += 1
        sex_counts[p.get("gender", "?")] += 1
        tone_counts[p.get("skin_tone_category", "?")] += 1

    cards = [
        ("Dataset", f"{n_p} participants", f"{n_img} aligned photos &middot; 5 ethnic groups"),
        ("Models", "3 pretrained", "ArcFace &middot; AdaFace &middot; EdgeFace"),
        ("Verification", "AUC &ge; 0.998", "150 genuine / 11,025 impostor pairs per model"),
        ("Fairness", "4 dimensions", "ethnicity, sex, age band, self-annotated skin tone"),
        ("XAI", "2 methods", "occlusion sensitivity + Grad-CAM on all 450 crops"),
    ]
    card_html = "".join(
        f'<div class="card"><div class="card-k">{k}</div>'
        f'<div class="card-v">{v}</div><div class="card-s">{s}</div></div>'
        for k, v, s in cards
    )

    findings = [
        ("Firm", "A false-match-rate gap by ethnicity is detected in <b>all three models</b> "
                 "(95% CI excludes 0). Madheshi is clearly worst in ArcFace (6.7%) and "
                 "AdaFace (6.4%); in EdgeFace Newar (3.95%) and Madheshi (3.70%) are "
                 "effectively tied, one pair apart."),
        ("Firm", "A false-match-rate gap by sex is detected in <b>all three models</b>, with "
                 "<b>Female</b> the worst group in every one."),
        ("Firm", "Occlusion sensitivity ranks the regions the same way in all three models: "
                 "<b>eyes &gt; nose &gt; mouth &gt; cheeks</b>. Covering the eyes hurts the "
                 "genuine match score most."),
        ("Not supported", "No true-accept-rate (TAR) gap is significant for any attribute in any "
                          "model. Most groups sit at TAR 1.000, so the study cannot detect a "
                          "small accept-rate disparity - this is an absence of evidence, not "
                          "evidence of absence."),
        ("Suggestive", "Skin-tone FMR gaps are detected in 3/3 models, but the dark group has "
                       "only 4 participants / 12 photos. Treat as a signal, not a conclusion."),
        ("Descriptive", "Grad-CAM shows ArcFace looks mainly at the identity centre (~44% of "
                        "attention), while AdaFace and EdgeFace put ~70-75% on hair, forehead "
                        "and background. Attention does <b>not</b> consistently explain the "
                        "FMR gaps."),
    ]
    badges = {"Firm": "ok", "Suggestive": "warn", "Not supported": "neutral", "Descriptive": "neutral"}
    find_html = "".join(
        f'<div class="finding"><span class="badge {badges[k]}">{k}</span><span>{t}</span></div>'
        for k, t in findings
    )

    return f"""
<header class="cover" id="top">
  <div class="eyebrow">Final project report &middot; individual research project &middot; 7 weeks</div>
  <h1>A Fairness and Explainability Evaluation of Pretrained Face Verification Models<br>
      <span>Across Five Nepali Ethnic Groups</span></h1>
  <p class="byline">Nancy Mahatha &middot; generated {datetime.now().strftime('%d %B %Y, %H:%M')}
     from the tables in <code>results/</code></p>
  <div class="cards">{card_html}</div>
  <div class="exec">
    <h3>Executive summary &mdash; the findings in one place</h3>
    {find_html}
  </div>
  {callout('info', 'How to read this report',
     'Each section starts with a plain-language summary, then the numbers, then what the numbers '
     'do and do not allow us to say. Section 10 is the final conclusions. Section 12 maps every '
     'functional requirement FR1&ndash;FR20 to its final status. All images are embedded in this '
     'file, so it works offline.')}
</header>
"""


def build_overview() -> str:
    p = section(
        "s1", "01", "What this project set out to do",
        "Face verification systems are often tested on large, mostly Western benchmark sets. "
        "This project asks a narrower question: if we take three pretrained models that were "
        "never trained on our data, and apply them unchanged to a small, carefully balanced "
        "Nepali cohort, do they make more mistakes for some groups than for others?")
    p.append("""
<p>The evaluation has four parts. First, build a clean, consented, anonymised dataset with
self-reported demographics only &mdash; nothing is inferred from a face. Second, run all three
models through the identical detection, alignment, quality-control and scoring pipeline. Third,
measure verification accuracy and then break every metric down by ethnicity, sex, age band and
skin tone, with bootstrap confidence intervals, effect sizes and permutation tests. Fourth, use
two different explainability methods to ask <i>where on the face</i> the models look, and whether
that can account for any disparity found.</p>

<p>The three models are used <b>unchanged</b>. No fine-tuning, no threshold tuning on this
cohort, no retraining. That makes this an audit of off-the-shelf behaviour, which is exactly the
deployment situation the requirement is concerned with.</p>
""")
    rows = [
        ["<b>Research question</b>", "Do false-match / false-non-match rates differ across five "
         "self-identified Nepali ethnic groups, and are differences consistent across three "
         "pretrained embedders?"],
        ["<b>Scope</b>", "One controlled collection session, 50 participants, 150 usable images, "
         "three angles per person, four self-reported demographic attributes."],
        ["<b>Models</b>", "ArcFace (InsightFace buffalo_l, iResNet-50, ONNX) as baseline; "
         "AdaFace (iResNet-50); EdgeFace (lightweight CNN + transformer hybrid)."],
        ["<b>Primary metric</b>", "FMR (false match rate) at one global threshold &mdash; the "
         "deployment view. TAR, FNMR, EER, ROC/DET, d&prime; and bootstrap CIs are also reported."],
        ["<b>Explainability</b>", "Occlusion sensitivity (causal perturbation) and Grad-CAM "
         "(gradient saliency), plus linear probing, same-group score analysis and quality "
         "stratification as robustness checks."],
        ["<b>Ethics</b>", "All demographics self-reported; filenames anonymised to P### before "
         "any model sees an image; private identity map kept outside the public metadata."],
    ]
    p.append(table(["Item", "Detail"], rows, "kv"))
    p.append("</section>")
    return "".join(p)


def build_dataset(d) -> str:
    p = section(
        "s2", "02", "Dataset and field procedure",
        "A small dataset is only useful for a fairness audit if every group is the same size and "
        "every label comes from the participant. Both were enforced here.")
    parts = d["participants"]
    eth = defaultdict(int)
    sex = defaultdict(int)
    age = defaultdict(int)
    tone = defaultdict(int)
    monk = defaultdict(int)
    for r in parts:
        eth[r.get("ethnicity", "?")] += 1
        sex[r.get("gender", "?")] += 1
        age[r.get("age_category", "?")] += 1
        tone[r.get("skin_tone_category", "?")] += 1
        monk[r.get("skin_tone_monk", "?")] += 1

    p.append("<h3>2.1 Composition</h3>")
    grp_rows = []
    for g in ETH_ORDER:
        grp_rows.append([f"<b>{e(g)}</b>", str(eth.get(g, 0)), "30",
                         f"<b>{eth.get(g,0)}</b> participants &times; 3 angles"])
    p.append(table(["Ethnicity", "Participants", "Photos", "Note"], grp_rows))
    p.append(callout("ok", "Balanced by design",
        "All five ethnic groups contain exactly <b>10 participants / 30 photos</b>. Sex is "
        "25 male / 25 female. Every group comparison in this report therefore has equal size; "
        "no group is disadvantaged by having fewer examples."))

    def dist_table(title, counts, order=None):
        keys = order or sorted(counts)
        body = [[e(k), str(counts.get(k, 0)), pct(counts.get(k, 0) / max(len(parts), 1), 0)]
                for k in keys if counts.get(k, 0)]
        return f"<h4>{title}</h4>" + table(["Group", "Participants", "Share"], body)

    p.append('<div class="twocol">')
    p.append(dist_table("Sex", sex))
    p.append(dist_table("Age band (self-reported)", age, ["young", "adult", "old"]))
    p.append(dist_table("Skin tone (Monk 1&ndash;10 &rarr; 3 bands)", tone, TONE_ORDER))
    p.append(dist_table("Raw Monk tone distribution", dict(sorted(monk.items())), None))
    p.append("</div>")

    p.append("<h3>2.2 Collection protocol</h3>")
    p.append("""
<p>Each participant is photographed in <b>one controlled session</b>. Three angles are required
&mdash; <b>Front</b>, <b>3-4 Left</b>, <b>3-4 Right</b> &mdash; and a fourth, <b>From Top</b>,
is optional. Only the three required angles are used in verification, so a missing optional
angle is not a data-quality defect. The optional top angle matters for a different reason: it
is the only source of genuinely hard same-person pairs, and without it every model scores an AUC
of 1.000 and the fairness audit would have no errors to compare.</p>
""")
    p.append(table(
        ["Angle", "Status", "Why"],
        [["Front", "Required", "Standard verification pose"],
         ["3-4 Left", "Required", "Pose variation for genuine pairs"],
         ["3-4 Right", "Required", "Pose variation for genuine pairs"],
         ["From Top", "Optional", "Only source of hard genuine pairs"]],
    ))

    p.append("<h3>2.3 Anonymisation &mdash; how a face never sees a name</h3>")
    p.append("""
<ol class="steps">
 <li><b>Assign an ID.</b> <code>src/build_roster.py</code> builds one ordered roster across all
     pools. IDs are <b>stable, not positional</b>: an imported participant keeps the ID from
     their filename (<code>P017_left.jpg &rarr; P017</code>). Only people without an ID get a new
     one, continuing after the highest ID in use. Deleting a participant no longer renumbers
     everybody else &mdash; a bug that once paired one person's labels with another person's face.</li>
 <li><b>Materialise.</b> <code>src/materialise_dataset.py</code> copies each photo to
     <code>P###_&lt;angle&gt;.jpg</code>, verifies the count, moves originals to
     <code>data/_source/</code> and writes the private <code>metadata/private/id_map.csv</code>.</li>
 <li><b>Result.</b> No filename in <code>data/raw/</code> contains a real name. The pretrained
     models only ever see <code>P###_&lt;angle&gt;.jpg</code>.</li>
</ol>
""")
    p.append(callout("warn", "Same-name collisions are checked, not assumed",
        "In the pilot, two pairs of participants shared a name. Their cross-pair similarity was "
        "0.12 / 0.17 &mdash; impostor-like &mdash; which proved they were different people and "
        "that separate IDs were correct."))
    p.append("<h3>2.4 Annotation rules</h3>")
    p.append("""
<p>Demographics are <b>self-reported only</b>. Age is recorded as a band (young / adult / old),
not a number. Skin tone uses the <b>Monk Skin Tone Scale 1&ndash;10</b>, self-annotated by the
author, and mapped to <code>light = 1&ndash;3</code>, <code>medium = 4&ndash;6</code>,
<code>dark = 7&ndash;10</code>. When both Monk and Fitzpatrick are present, <b>Monk wins</b> and a
conflict warning is raised. Age under 18 raises a warning. The complete 50-row self-annotation
is archived at <code>metadata/skin_tone_annotation_self.csv</code>.</p>
""")
    p.append(table(
        ["Field", "Source", "Derivation"],
        [["Ethnicity", "Self-reported", "Five groups, fixed vocabulary"],
         ["Gender / sex", "Self-reported", "Male / Female"],
         ["Age", "Self-reported band", "young / adult / old"],
         ["Skin tone", "Self-annotated Monk 1-10", "light 1-3 / medium 4-6 / dark 7-10"]],
    ))
    p.append("</section>")
    return "".join(p)


def build_pipeline(d) -> str:
    p = section(
        "s3", "03", "Pipeline: what happens to each image",
        "Every model receives exactly the same aligned crops, the same pair list and the same "
        "thresholding rules. That is what makes a cross-model comparison meaningful.")
    stages = [
        ("1", "Detection", "SCRFD-10GF (<code>det_10g.onnx</code>), confidence &ge; 0.70",
         "<code>src/preprocess_faces.py</code>"),
        ("2", "Alignment", "<code>face_align.norm_crop</code> &rarr; 112&times;112 template",
         "<code>src/preprocess_faces.py</code>"),
        ("3", "Quality control", "Blur / usability checks; exclusions logged",
         "<code>metadata/aligned_quality_report.csv</code>"),
        ("4", "Embeddings", "512-d L2-normalised vectors from each of 3 models",
         "<code>src/model_zoo.py</code>"),
        ("5", "Pair generation", "150 genuine / 11,025 exhaustive impostor pairs",
         "<code>results/&lt;model&gt;_pair_scores.csv</code>"),
        ("6", "Similarity", "Cosine similarity, one global threshold from EER",
         "<code>results/&lt;model&gt;_metrics.csv</code>"),
        ("7", "Verification metrics", "FMR, FNMR, TAR, EER, ROC, DET, d&prime;, bootstrap CIs",
         "<code>results/&lt;model&gt;_summary.csv</code>"),
        ("8", "Fairness + XAI", "4 demographic dimensions, occlusion, Grad-CAM, robustness",
         "<code>src/fairness_report.py</code> etc."),
    ]
    flow = "".join(
        f'<div class="stage"><div class="stage-n">{n}</div><div class="stage-b">'
        f'<b>{e(t)}</b><div class="stage-d">{desc}</div><code>{code}</code></div></div>'
        for n, t, desc, code in stages
    )
    p.append(f'<div class="flow">{flow}</div>')

    p.append("<h3>3.1 The three embedders</h3>")
    p.append(table(
        ["Model", "Architecture", "Weights / format", "Input to the model"],
        [["<b>ArcFace</b> (baseline)", "iResNet-50",
          "<code>~/.insightface/models/buffalo_l/w600k_r50.onnx</code>",
          "RGB, (x &minus; 127.5)/127.5"],
         ["<b>AdaFace</b>", "iResNet-50",
          "<code>models/adaface_ir50_ms1mv2.ckpt</code>", "BGR, scaled to [&minus;1, 1]"],
         ["<b>EdgeFace</b>", "CNN + transformer hybrid",
          "<code>third_party/edgeface/checkpoints/edgeface_s_gamma_05.pt</code>",
          "RGB, scaled to [&minus;1, 1]"]],
    ))
    p.append(callout("info", "Why ArcFace needed extra work for Grad-CAM",
        "ArcFace ships as an ONNX graph with no autograd. It was converted with "
        "<code>onnx2torch</code> to a real <code>nn.Module</code> "
        "(<code>src/arcface_torch.py</code>, cached at "
        "<code>models/arcface_onnx2torch.pt</code>). A fidelity check against the real pipeline's "
        "<code>get_feat</code> gives a cosine of <b>1.0000</b>, so its heatmaps genuinely are "
        "ArcFace's attention. The first attempt scored only 0.94 because it used the wrong "
        "channel order; feeding the exact RGB blob the pipeline uses fixed it."))

    p.append("<h3>3.2 Two views of fairness</h3>")
    p.append("""
<p><b>Deployment view</b> uses one global threshold for everyone &mdash; what happens if the
model is shipped as-is. <b>Equalised-FMR view</b> gives each group its own threshold so every
group has a 1% false match rate; differences that survive this are about how well the model
<i>separates</i> people, not where the cut was placed. Uncertainty is a subject-clustered
bootstrap (resampling people, not pairs), because one person with three images contributes
three genuine pairs that are not independent.</p>
""")
    p.append(figure(RES / "FIG_score_distributions.png",
        "Genuine vs impostor similarity distributions &mdash; the separation that drives every metric.",
        cls="wide"))
    p.append("</section>")
    return "".join(p)


def build_performance(d) -> str:
    p = section(
        "s4", "04", "Overall verification performance",
        "All three models separate same-person from different-person pairs almost perfectly on "
        "this single-session cohort. That is why the analysis concentrates on false matches: "
        "there are too few missed matches to compare.")
    body = []
    for m in MODELS:
        s = d["summary"][m]
        body.append([
            f"<b>{LABEL[m]}</b>",
            s.get("genuine_pairs", "-"), s.get("impostor_pairs", "-"),
            pct(float(s.get("eer", 0)), 3),
            pct(float(s.get("tar_at_fmr_1pct", 0)), 1),
            num(s.get("roc_auc"), 4),
            num(s.get("genuine_mean")), num(s.get("impostor_mean")),
        ])
    p.append(table(
        ["Model", "Genuine pairs", "Impostor pairs", "EER", "TAR @ FMR 1%",
         "ROC AUC", "Genuine mean", "Impostor mean"], body))
    p.append(callout("warn", "These accuracy numbers are optimistic",
        "One device, one session, three angles of the same person under the same lighting. "
        "Same-session genuine pairs are easier than the cross-session pairs used in benchmark "
        "evaluations. The absolute accuracy is not the contribution of this project; the "
        "<i>relative</i> group differences are."))

    p.append("<h3>4.1 ROC and DET curves</h3>")
    p.append('<div class="threecol">')
    for m in MODELS:
        p.append(figure(RES / f"{m}_roc_curve.png", f"{LABEL[m]} ROC"))
    p.append("</div>")
    p.append('<div class="threecol">')
    for m in MODELS:
        p.append(figure(RES / f"{m}_det_curve.png", f"{LABEL[m]} DET"))
    p.append("</div>")
    p.append("</section>")
    return "".join(p)


def build_fairness(d) -> str:
    p = section(
        "s5", "05", "Fairness findings by attribute",
        "Four self-reported attributes were tested. For each one the same recipe is used: "
        "per-group FMR at the global threshold with exact binomial intervals, a "
        "subject-clustered bootstrap gap and interval, a 10,000-draw permutation test, and "
        "rank-based effect sizes.")
    p.append(callout("info", "Reading the tables below",
        "<b>FM</b> = number of false matches out of 405 within-group impostor pairs. "
        "<b>FMR</b> = false match rate at one global threshold. <b>CI</b> = 95% exact binomial "
        "interval. A gap is called <i>detected</i> only when its subject-clustered bootstrap "
        "interval excludes 0. <b>TAR is 1.000 in every group of every attribute</b>, so it is "
        "not repeated in every table."))
    for attr, label, sid in ATTRS:
        p.append(f'<h3 id="{sid}">{label}</h3>')
        p.append(fairness_one(d, attr, label))
        if attr == "ethnicity":
            p.append(build_run_history(d))
    p.append("</section>")
    return "".join(p)


def fairness_one(d, attr: str, label: str) -> str:
    out = []
    gtabs = {m: {r["group"]: r for r in d["groups"][(m, attr)]} for m in MODELS}
    groups = list(gtabs["arcface"].keys())
    if attr == "ethnicity":
        groups = [g for g in ETH_ORDER if g in groups] + [g for g in groups if g not in ETH_ORDER]
    elif attr == "skin_tone_category":
        groups = [g for g in TONE_ORDER if g in groups] + [g for g in groups if g not in TONE_ORDER]

    # ---- combined FMR table ----
    body = []
    for g in groups:
        cells = [f"<b>{e(g)}</b>"]
        for m in MODELS:
            r = gtabs[m].get(g)
            if not r:
                cells.append("-")
                continue
            fm = r.get("n_false_matches", "?")
            lo, hi = r.get("fmr_ci_low", ""), r.get("fmr_ci_high", "")
            cells.append(
                f'<b>{pct(r.get("fmr_at_global_thr"), 2)}</b> '
                f'<span class="muted">({fm}/405)</span><br>'
                f'<span class="ci">CI [{pct(lo,1)}, {pct(hi,1)}]</span>'
            )
        body.append(cells)
    out.append("<h4>False match rate by group</h4>")
    out.append(table(["Group"] + [f"{LABEL[m]} &mdash; FMR (false matches)" for m in MODELS], body))

    # ---- disparity + permutation ----
    disp = []
    for m in MODELS:
        dd = {r["metric"]: r for r in d["disparity"][(m, attr)]}
        perm = {r["statistic"]: r for r in d["permutation"][(m, attr)]}
        g = dd.get("gap_fmr_at_global_thr", {})
        t = dd.get("gap_tar_at_global_thr", {})
        pg = perm.get("gap_fmr_at_global_thr", {})
        pt = perm.get("gap_tar_at_global_thr", {})
        detected = "yes" in str(g.get("ci_excludes_zero", "")).lower() or \
                   str(g.get("ci_excludes_zero", "")).lower() == "true"
        verdict = '<span class="tag ok">detected</span>' if detected else '<span class="tag neutral">not detected</span>'
        disp.append([
            f"<b>{LABEL[m]}</b>",
            f'{num(g.get("value"))} <span class="ci">[{num(g.get("ci_low"))}, {num(g.get("ci_high"))}]</span>',
            f'{e(g.get("worst_group") or "-")} vs {e(g.get("best_group") or "-")}',
            verdict,
            num(pg.get("p_value")),
            f'{num(t.get("value"))} <span class="ci">p = {num(pt.get("p_value"))}</span>',
        ])
    out.append("<h4>Gap, significance and permutation test</h4>")
    out.append(table(
        ["Model", "FMR gap [95% CI]", "Worst vs best", "Verdict", "Permutation p (FMR)",
         "TAR gap (p)"], disp))

    # ---- plain-language finding ----
    worst = {}
    for m in MODELS:
        dd = {r["metric"]: r for r in d["disparity"][(m, attr)]}
        worst[m] = dd.get("gap_fmr_at_global_thr", {}).get("worst_group", "?")
    if attr == "ethnicity":
        out.append(callout("ok", "What this means",
            "A false-match gap is <b>detected in all three models</b>. "
            "<b>Madheshi</b> is the clear worst group in ArcFace (27/405 = 6.7%) and AdaFace "
            "(26/405 = 6.4%). <b>EdgeFace is a near-tie</b>: Newar 16/405 (3.95%, CI 2.27&ndash;6.34%) "
            "vs Madheshi 15/405 (3.70%, CI 2.09&ndash;6.04%) &mdash; one pair apart with "
            "overlapping intervals, so it is not a meaningful ranking. The consistent story is "
            "that Madheshi is at or near the top in every model, and Chettri is at or near the "
            "bottom in every model."))
    elif attr == "gender":
        out.append(callout("ok", "What this means",
            "A false-match gap is <b>detected in all three models</b> and the worst group is "
            "<b>Female in every one</b>. This is the most consistent demographic finding in the "
            "project. As always, TAR shows no gap."))
    elif attr == "age_category":
        out.append(callout("warn", "What this means",
            "A false-match gap is detected in all three models, but <b>the worst age band is "
            "different in each model</b> ("
            + ", ".join(f"{LABEL[m]}: {e(worst[m])}" for m in MODELS)
            + "). With only three self-reported bands and 10&ndash;20 participants per band, "
              "there is no consistent age effect to claim."))
    else:
        out.append(callout("warn", "What this means",
            "A false-match gap is detected in all three models. Dark skin is worst for AdaFace "
            "and EdgeFace (~3.7%), while medium is worst for ArcFace (~1.1%). But the dark group "
            "is only <b>4 participants / 12 photos</b>, so its cell is noisy. The reliable "
            "comparison is medium (38) vs light (8), and those barely differ. Report this as "
            "<b>suggestive, secondary</b> to the ethnicity and sex findings."))

    # ---- forest plots ----
    out.append("<h4>Forest plots (group effects with intervals)</h4>")
    out.append('<div class="threecol">')
    for m in MODELS:
        out.append(figure(RES / f"fairness_{m}_{attr}_forest.png", f"{LABEL[m]} &mdash; {label}"))
    out.append("</div>")

    if attr == "ethnicity":
        out.append(figure(RES / "FIG_fmr_by_ethnicity.png",
                          "False match rate by ethnicity across models (summary figure).",
                          cls="wide"))
    if attr == "gender":
        out.append(figure(RES / "FIG_fmr_by_gender.png",
                          "False match rate by sex across models (summary figure).",
                          cls="wide"))
    return "".join(out)


def build_run_history(d) -> str:
    """Explain why EdgeFace's worst-FMR group moved from Madheshi to Newar."""
    p = ['<div class="ethblock" id="s5h"><h4>Why the EdgeFace worst group changed between runs</h4>']
    p.append(
        '<p>This is a real change and it is worth being explicit about. The earlier summary '
        '(<code>RESULTS_SUMMARY.md</code>, 26 October 2026) said <b>Madheshi was the worst '
        'group in all three models</b>. The current run says Newar is nominally worst in '
        'EdgeFace. <b>Nothing was re-labelled to make that happen &mdash; these are two '
        'different datasets.</b></p>'
    )
    p.append("<h4>The two runs</h4>")
    p.append(table(
        ["", f"Earlier run ({OLD_RUN['when']}, commit {OLD_RUN['commit']})", "Final run (this report)"],
        [["<b>Participants</b>", str(OLD_RUN["participants"]), "<b>50</b>"],
         ["<b>Usable images</b>", str(OLD_RUN["images"]), "<b>150</b>"],
         ["<b>Genuine / impostor pairs</b>",
          f"{OLD_RUN['genuine_pairs']} / {OLD_RUN['impostor_pairs']:,}", "<b>150 / 11,025</b>"],
         ["<b>Angles per person</b>", "variable 3&ndash;5 (incl. optional From Top)",
          "exactly 3 required angles"],
         ["<b>Group sizes</b>", "Brahmin 11, Chettri 10, Madheshi 10, Newar 9, "
          "<b>Tamang_Rai 2</b>", "all five groups <b>exactly 10</b>"],
         ["<b>Groups in fairness tables</b>", "4 (Tamang_Rai too small)", "5"],
         ["<b>Skin tone</b>", "not recorded (FR18 blocked)",
          "self-annotated Monk for all 50"],
         ["<b>EdgeFace global threshold</b>", f"{OLD_RUN['threshold']:.5f}", "0.32056"]],
        "kv"))

    p.append("<h4>EdgeFace FMR by ethnicity, old vs new</h4>")
    body = []
    cur = {r["group"]: r for r in d["groups"][("edgeface", "ethnicity")]}
    for g in ETH_ORDER:
        npart, nimg, npairs, old_fmr = OLD_RUN["groups"].get(g, (0, 0, 0, None))
        r = cur.get(g, {})
        new_fmr = pct(r.get("fmr_at_global_thr"), 2) if r else "-"
        new_fm = r.get("n_false_matches", "-")
        body.append([
            f"<b>{e(g)}</b>",
            f"{old_fmr:.2f}%" if old_fmr is not None else "<i>excluded (n=2)</i>",
            f"{npairs}" if npairs else "-",
            f"<b>{new_fmr}</b> ({new_fm}/405)",
            f"{npart} &rarr; {r.get('n_participants', '-')}",
            f"{nimg} &rarr; {r.get('n_images', '-')}",
        ])
    p.append(table(
        ["Group", "Old FMR", "Old within-group pairs", "New FMR", "Participants", "Photos"], body))

    p.append(callout("warn", "What actually moved",
        "<b>Newar rose from 1.17% (5/426) to 3.95% (16/405)</b>, while Madheshi barely moved "
        "(3.44% &rarr; 3.70%). So the ranking flipped because Newar gained false matches, not "
        "because Madheshi improved. Four concrete changes drove it: "
        "<b>(1)</b> eight participants were added and Tamang_Rai grew from 2 to 10, so every "
        "group was rebuilt to exactly 10 people; <b>(2)</b> the photo protocol changed from a "
        "variable 3&ndash;5 images (including the optional top angle) to exactly 3, which "
        "changes every within-group impostor pair &mdash; the denominator fell from 426 to 405 "
        "for Newar and from 581 to 405 for Madheshi; <b>(3)</b> group membership changed "
        "(P015 was removed, P049 joined Newar, P043&ndash;P051 were added); "
        "<b>(4)</b> at these rates a handful of new confusable pairs is enough to swap the top "
        "two &mdash; the final difference is <b>one single false match</b>. The threshold itself "
        "essentially did not move (0.32098 &rarr; 0.32056), so calibration is not the cause."))

    p.append(callout("ok", "What did NOT change",
        "The ethnicity FMR <b>gap is still detected</b> in all three models (EdgeFace gap "
        "0.032 &rarr; 0.037, CI excludes 0 both times). Chettri is still best. Madheshi is still "
        "the clear worst group in ArcFace and AdaFace. Female is still the worst sex group in "
        "3/3 models. The occlusion ranking is unchanged. Only the <i>name of the top group</i> "
        "in one model moved, and by one pair."))

    p.append(callout("neutral", "The statistically correct way to say it",
        "Because the two-way cluster-robust model (section 6.5) finds a significant "
        "<i>joint</i> group effect but <b>no individually significant group coefficient</b>, "
        "the data do not support naming any one ethnicity as reliably worst in EdgeFace. "
        "Report: <i>&ldquo;an ethnicity FMR gap is detected in EdgeFace (joint Wald p = 0.010); "
        "Newar and Madheshi are effectively tied at the top.&rdquo;</i> The old sentence "
        "&ldquo;Madheshi is worst in all three models&rdquo; belonged to the 42-person "
        "dataset and should not be carried into the final write-up."))
    p.append("</div>")
    return "".join(p)


def build_robustness(d) -> str:
    p = section(
        "s6", "06", "Robustness: is the disparity just an artefact?",
        "Several alternative explanations were tested before treating the FMR gaps as a "
        "fairness finding: cross-model agreement, image quality, demographic decodability "
        "(linear probing), same-group vs cross-group scores, and a two-way cluster-robust "
        "model. This section is what stops the headline result from being a confound &mdash; "
        "and it is also where the &ldquo;which group is worst&rdquo; question gets answered "
        "properly.")
    p.append("<h3>6.1 Cross-model agreement</h3>")
    body = []
    for r in d["cross_model"]:
        if r.get("attribute") == "ethnicity":
            body.append([
                e(r.get("attribute")),
                f'{LABEL.get(r.get("model_a"), r.get("model_a"))} vs '
                f'{LABEL.get(r.get("model_b"), r.get("model_b"))}',
                e(r.get("groups_compared")), num(r.get("kendall_tau")),
                num(r.get("p_value"), 4), e(r.get("sign_agreement") or "-"),
            ])
    p.append(table(["Attribute", "Model pair", "Groups", "Kendall &tau;", "p", "Sign agreement"], body))
    p.append(callout("neutral", "Not independent replication",
        "The three models were scored on the same images, so their errors are correlated. "
        "Agreement shows a pattern is not a quirk of one architecture; it is <b>not</b> "
        "three independent confirmations."))

    p.append("<h3>6.2 Image quality stratification</h3>")
    qrows = []
    for r in d["quality"]:
        if r.get("attribute") == "ethnicity":
            qrows.append([
                LABEL.get(r.get("model"), r.get("model")), e(r.get("tertile")),
                e(r.get("worst_group")), num(r.get("gap")),
                e(r.get("ci_excludes_zero")), e(r.get("verdict")),
            ])
    p.append(table(["Model", "Blur tertile", "Worst group", "FMR gap",
                    "CI excludes 0", "Verdict"], qrows))
    p.append("<p>The disparity survives some quality strata but not all, and in some strata "
             "false matches concentrate in a single participant. That is a real limitation: "
             "with 50 people, one unusually confusable individual can move a group rate.</p>")

    p.append("<h3>6.3 Does the embedding encode demographics?</h3>")
    body = []
    for r in d["probing"]:
        body.append([
            LABEL.get(r.get("model"), r.get("model")), e(r.get("attribute")),
            num(r.get("baseline"), 2), num(r.get("accuracy_mean")),
            num(r.get("accuracy_std")),
        ])
    p.append(table(["Model", "Attribute", "Chance baseline", "Probe accuracy", "SD"], body))
    p.append('<p class="ci">Grouped (participant-disjoint) cross-validation, 150 samples. '
             'A linear classifier is trained on 512-d embeddings to predict the demographic '
             'label. Above-chance accuracy means the label is <i>decodable</i> from the '
             'embedding; it does not mean the model was trained to use it.</p>')

    # permutation test for the ethnicity probe
    perm = d["probing_perm"]
    if perm:
        p.append("<h4>Permutation test for the ethnicity probe</h4>")
        p.append(table(
            ["Model", "Chance", "Observed accuracy", "Null mean", "Null 95th pct", "p (100 perms)"],
            [[f"<b>{LABEL.get(r.get('model'), r.get('model'))}</b>",
              num(r.get("chance"), 2), f"<b>{num(r.get('observed_accuracy'), 4)}</b>",
              num(r.get("null_mean")), num(r.get("null_p95")),
              f"<b>{num(r.get('p_value'), 4)}</b>"] for r in perm]))

    # split comparison
    p.append("<h4>Held-out people vs held-out images (the leakage check)</h4>")
    p.append(table(
        ["Model", "Attribute", "Chance", "Grouped split (held-out people)",
         "Image split (same people, held-out photos)"],
        [[f"<b>{LABEL.get(r.get('model'), r.get('model'))}</b>", e(r.get("attribute")),
          num(r.get("baseline"), 2), f"<b>{num(r.get('accuracy_grouped'))}</b>",
          num(r.get("accuracy_image_split"))] for r in d["probing_split"]]))
    p.append(callout("warn", "Two separate conclusions from the probe",
        "<b>(1)</b> With held-out <i>people</i>, ethnicity is decodable modestly but "
        "significantly above chance (0.34&ndash;0.43 vs 0.20 baseline; permutation p = 0.0099 "
        "for all three models). Sex is more decodable (0.68&ndash;0.84 vs 0.50). So the "
        "embeddings do carry some demographic signal. <b>(2)</b> With held-out <i>images of "
        "the same people</i>, accuracy jumps to 0.84&ndash;0.97. That is identity memorisation, "
        "not demographic encoding &mdash; the probe recognises the person, then recalls their "
        "label. Only the grouped-split number is interpretable as evidence about "
        "demographic information in the embedding."))

    p.append("<h3>6.4 Same-group vs cross-group impostor scores</h3>")
    body = []
    for r in d["samegroup"]:
        if r.get("attribute") == "ethnicity":
            body.append([
                LABEL.get(r.get("model"), r.get("model")),
                num(r.get("same_group_mean"), 4), num(r.get("cross_group_mean"), 4),
                num(r.get("difference"), 4), num(r.get("cohens_d")),
                num(r.get("p_value"), 4),
            ])
    p.append(table(["Model", "Same-group mean", "Cross-group mean", "Difference",
                    "Cohen's d", "p"], body))
    p.append("<p>Impostor pairs drawn from the <i>same</i> ethnicity score higher (look more "
             "alike) than cross-ethnicity impostor pairs in all three models. That is a "
             "plausible mechanistic route to the higher within-group false match rate, and it "
             "is consistent with the per-group calibration result: moving the threshold does "
             "not close the gap, so the difference lives in <b>score separation</b>, not in "
             "where the cut was placed.</p>")

    p.append(figure(RES / "FIG_within_vs_cross.png",
                    "Within-group vs cross-group impostor similarity distributions."))
    p.append(build_cluster_robust(d))
    p.append(figure(RES / "cross_model_ethnicity.png",
                    "Cross-model agreement on ethnicity rankings.", cls="wide"))
    p.append("</section>")
    return "".join(p)


def build_cluster_robust(d) -> str:
    """Section 6.5: two-way cluster-robust model of the within-group effect."""
    p = ['<h3 id="s6e">6.5 The cluster-robust within-group test</h3>']
    p.append(
        '<p>The tables above treat each impostor pair as one observation, but pairs are not '
        'independent: the same person appears in many pairs. This test refits the '
        'false-match outcome as a linear probability model on ethnicity indicators with '
        '<b>two-way clustered standard errors</b> (clustering on both members of the pair, '
        '45 clusters), and repeats it with a blur covariate added. A <b>joint Wald test</b> '
        'asks whether ethnicity as a whole matters; the individual coefficients ask '
        '<i>which</i> group differs from the Brahmin reference.</p>'
    )
    body = []
    for m in MODELS:
        rows = d["cluster"].get(m, [])
        for r in rows:
            if not r.get("joint_wald_p"):
                continue
            sig = [x for x in rows
                   if x.get("variant") == r.get("variant")
                   and str(x.get("term", "")).startswith("group[")
                   and float(x.get("p_value") or 1) < 0.05]
            body.append([
                f"<b>{LABEL[m]}</b>" if r.get("variant") == "unadjusted" else LABEL[m],
                "unadjusted" if r.get("variant") == "unadjusted" else "+ blur covariate",
                e(r.get("n_obs")), e(r.get("n_clusters_first")),
                num(r.get("joint_wald_chi2"), 2),
                f"<b>{num(r.get('joint_wald_p'), 5)}</b>",
                f'<span class="tag ok">significant</span>' if float(r["joint_wald_p"]) < 0.05
                else '<span class="tag neutral">no</span>',
                str(len(sig)) + " of 4" if sig else "<b>none</b>",
            ])
    p.append(table(
        ["Model", "Specification", "Pairs", "Clusters", "Joint Wald &chi;&sup2;",
         "Joint p", "Overall group effect", "Individually significant groups"], body))
    p.append(callout("ok", "The result that settles the Newar-vs-Madheshi question",
        "The <b>joint</b> ethnicity effect is significant in all three models "
        "(ArcFace p = 0.0198, AdaFace p = 1.8&times;10<sup>&minus;7</sup>, EdgeFace p = 0.0096; "
        "essentially unchanged after adjusting for blur). But <b>not a single individual group "
        "coefficient is significant in any model</b> &mdash; every one has p &gt; 0.17. "
        "So the data support <i>&ldquo;ethnicity affects false-match risk&rdquo;</i> while "
        "being unable to name a reliably worst group. That is exactly why the EdgeFace "
        "Newar/Madheshi one-pair difference should not be reported as a finding."))
    p.append(callout("neutral", "Three tests, one consistent picture",
        "<b>Same-group scores</b>: within-ethnicity impostors look more alike (difference "
        "0.021&ndash;0.038, Cohen's d 0.27&ndash;0.32, p &lt; 0.001). "
        "<b>Linear probing</b>: ethnicity is modestly decodable from the embedding "
        "(0.34&ndash;0.43 vs 0.20 chance, permutation p = 0.0099). "
        "<b>Cluster-robust model</b>: a real joint group effect but no resolvable single "
        "worst group. Together they point to a genuine, modest group structure in the "
        "embedding space, not to a defect unique to one named ethnicity."))
    return "".join(p)


def build_occlusion(d) -> str:
    p = section(
        "s7", "07", "Explainability I: occlusion sensitivity (causal)",
        "This is the strongest explainability result in the project because it is a real "
        "intervention: physically cover a region of the face with a black box, re-score the "
        "genuine pair, and see how much the match confidence drops. A bigger drop means the "
        "model depended on that region more.")
    regions = ["left_eye", "right_eye", "nose", "mouth", "cheeks"]
    by = {(r["model"], r["region"]): r for r in d["occlusion"]}
    body = []
    for reg in regions:
        cells = [f"<b>{e(reg.replace('_', ' ').title())}</b>"]
        for m in MODELS:
            r = by.get((m, reg), {})
            cells.append(f'<b>{num(r.get("mean_delta"), 4)}</b> '
                         f'<span class="ci">max {num(r.get("max_drop"))}</span>')
        body.append(cells)
    p.append(table(["Region covered"] + [f"{LABEL[m]} mean &Delta; similarity" for m in MODELS], body))
    p.append(callout("ok", "The one ordering all three models agree on",
        "<b>eyes &gt; nose &gt; mouth &gt; cheeks</b>. Covering the eyes hurts the genuine match "
        "score most in ArcFace (&minus;0.060), AdaFace (&minus;0.074) and EdgeFace (&minus;0.083); "
        "covering the cheeks hurts least. All three therefore rely on the identity-bearing "
        "centre of the face, with EdgeFace the most eye-dependent."))
    p.append(figure(RES / "occlusion_sensitivity.png",
                    "Occlusion sensitivity by region and model.", cls="wide"))
    p.append(figure(RES / "occlusion_region_map.png",
                    "The five occluded regions on the 112&times;112 aligned template."))
    p.append("</section>")
    return "".join(p)


def build_gradcam(d) -> str:
    p = section(
        "s8", "08", "Explainability II: Grad-CAM (where the model looks)",
        "Grad-CAM is a different question from occlusion. It asks which pixels had the strongest "
        "internal signal while the embedding was being built &mdash; a <i>saliency</i> picture, "
        "not a causal test. Here it is computed for <b>every one of the 150 aligned photos, for "
        "each of the three models = 450 heatmaps</b>, so group averages have their real sample "
        "size.")
    p.append("<h3>8.1 Method and the two technical fixes</h3>")
    p.append("""
<p>A target convolutional layer is hooked; its forward activations and backward gradients are
captured; the gradient for the sum of all 512 embedding channels is backpropagated; channel
weights are the spatially averaged gradients; the heatmap is
<code>ReLU(&Sigma; weight &times; activation)</code>, upsampled to 112&times;112 and blended with
the face. Attention mass is then split into <b>core</b> (eyes, nose, mouth), <b>cheeks</b>, and
<b>rest of frame</b> (hair, hat, forehead, jaw edge, background) using the same anatomical
boxes as the occlusion test.</p>
""")
    p.append(table(
        ["Issue", "Cause", "Fix"],
        [["<b>ArcFace had no Grad-CAM</b>", "ONNX graph has no autograd",
          "Converted to torch with <code>onnx2torch</code>; exact RGB preprocessing verified at "
          "cosine <b>1.0000</b> to the pipeline embedding."],
         ["<b>EdgeFace's last conv is only 3&times;3</b>",
          "Too coarse; intermittently blank; the two scripts picked different layers",
          "<code>PREFERRED_SPATIAL = {'edgeface': (7,7)}</code> restricts candidates to 7&times;7, "
          "matching the other two models."],
         ["<b>2 of 450 heatmaps were blank</b>",
          "ReLU wiped the map: for P028 Front / P042 Front the deepest 7&times;7 layer produced "
          "negative values in all 49 cells (0 positive)",
          "Layer selection now validates against <b>all 150 crops</b> and rejects any layer that "
          "would leave a blank map. The adjacent 7&times;7 conv works for every photo. Result: "
          "<b>0 blank / 450</b>, one consistent layer per model."]],
    ))
    p.append(callout("info", "Verified state of the heatmap set",
        "150 heatmaps per model, 0 blank, every ethnicity has <code>n_valid_heatmaps = 30</code>. "
        "<code>gradcam_attention_full.csv</code> has 450 rows and no all-zero rows. "
        "All viewer pages inline their images as base64, so nothing shows as a broken icon."))

    # ---- overall attention ----
    p.append("<h3>8.2 Overall attention by model</h3>")
    allrows = {r["model"]: r for r in d["cam_summary"]
               if r.get("group_type") == "all"}
    body = []
    for m in MODELS:
        r = allrows.get(m, {})
        body.append([
            f"<b>{LABEL[m]}</b>", e(r.get("n_images", "-")),
            f"<b>{pct(r.get('mean_core_mass'), 1)}</b>",
            pct(r.get("mean_cheek_mass"), 1), pct(r.get("mean_rest_mass"), 1),
            pct(r.get("mean_top10_mass"), 1),
        ])
    p.append(table(["Model", "Photos", "Core (eyes/nose/mouth)", "Cheeks",
                    "Rest of frame", "Top-10% concentration"], body))
    p.append(callout("neutral", "The big picture",
        "ArcFace puts roughly <b>44%</b> of its attention on the identity centre. AdaFace and "
        "EdgeFace put roughly <b>70&ndash;75%</b> on the rest of the frame. That does <i>not</i> "
        "mean they are worse at the task &mdash; all three score AUC &ge; 0.998 &mdash; but it "
        "does mean their internal evidence is more diffuse, and their heatmaps are harder to "
        "read as an anatomical explanation."))

    # ---- per-ethnicity ----
    p.append('<h3 id="s8a">8.3 Grad-CAM <u>per ethnic group</u></h3>')
    p.append('<p class="lead">Each group below has exactly 10 participants &times; 3 angles = 30 '
             'photos. For each group we show the attention numbers for all three models and the '
             'three contact sheets (one per model), so you can see where each model looks for '
             '<i>that</i> ethnicity. Figures are descriptive averages, with no significance '
             'test attached.</p>')

    cam = {m: {r["ethnicity"]: r for r in d["cam_eth"][m]} for m in MODELS}
    for g in ETH_ORDER:
        if g not in cam["arcface"]:
            continue
        p.append(f'<div class="ethblock"><h4>{e(g)}</h4>')
        body = []
        for m in MODELS:
            r = cam[m].get(g, {})
            core = float(r.get("core_pct", 0))
            cheek = float(r.get("cheek_pct", 0))
            rest = float(r.get("rest_pct", 0))
            dom = max([("eyes/nose/mouth", core), ("cheeks", cheek),
                       ("rest of frame", rest)], key=lambda x: x[1])[0]
            if core >= 35:
                focus = "mainly the <b>identity centre</b>"
            elif core >= 18:
                focus = "a <b>mix</b>, mostly hair/forehead/background"
            else:
                focus = "mostly the <b>periphery</b> (hair, hat, forehead, jaw, background)"
            body.append([
                f"<b>{LABEL[m]}</b>", f"{core:.1f}%", f"{cheek:.1f}%", f"{rest:.1f}%",
                e(dom), focus, e(r.get("n_valid_heatmaps", "-")),
            ])
        p.append(table(
            ["Model", "Core", "Cheeks", "Rest of frame", "Largest share",
             "What it focuses on", "Valid maps / 30"], body))

        # plain reading
        avail = [(m, cam[m][g]) for m in MODELS if g in cam[m]]
        hi_row = max(avail, key=lambda mr: float(mr[1].get("core_pct", 0)))
        lo_row = min(avail, key=lambda mr: float(mr[1].get("core_pct", 0)))
        hi, lo = hi_row[1], lo_row[1]
        hi_m, lo_m = LABEL[hi_row[0]], LABEL[lo_row[0]]
        note = f"<b>{hi_m}</b> looks most at the identity centre here ({float(hi['core_pct']):.1f}%); <b>{lo_m}</b> least ({float(lo['core_pct']):.1f}%)."
        worst = [LABEL[m] for m, w in FMR_WORST.items() if w == g]
        tie = [LABEL[m] for m, w in FMR_NEAR_TIE.items() if w == g]
        if worst:
            if g == "Newar" and "EdgeFace" in worst:
                note += " <b>Newar</b> is nominally the highest-FMR group in EdgeFace, but only by one false match over Madheshi."
            else:
                note += f" <b>{e(g)}</b> has the highest false-match rate in {', '.join(worst)}."
        if tie:
            note += f" <b>{e(g)}</b> is effectively tied for the highest FMR in {', '.join(tie)}."
        p.append(f'<p class="reading">{note}</p>')

        p.append('<div class="threecol">')
        for m in MODELS:
            # gradcam_all.slug("Tamang_Rai") -> "tamang_rai"
            slug = g.lower()
            gp = ROOT / f"{m}_gradcam" / f"grid_{slug}.png"
            p.append(figure(gp, f"{LABEL[m]} &mdash; {e(g)} (30 photos)",
                            width=900, jpeg=True, q=70))
        p.append("</div>")
        p.append("</div>")

    p.append(callout("warn", "Does the attention pattern explain the FMR bias? Only partly.",
        "In <b>ArcFace</b> it lines up: Madheshi (the worst-FMR group) has the lowest core "
        "attention (40.5%). In <b>AdaFace</b> and <b>EdgeFace</b> it does not &mdash; their "
        "worst-FMR groups are not the groups with the lowest core attention. For EdgeFace the "
        "check is especially fragile because its top two FMR groups are one pair apart. "
        "Grad-CAM attention is a <b>description</b> of where the models look, not proof of why "
        "the false-match gaps occur."))

    # ---- skin-tone attention ----
    p.append("<h3>8.4 Attention by skin tone (all 150 photos)</h3>")
    srows = [r for r in d["cam_summary"]
             if r.get("group_type") == "skin_tone_category"]
    body = []
    for t in TONE_ORDER:
        cells = [f"<b>{e(t)}</b>"]
        for m in MODELS:
            r = next((x for x in srows if x.get("model") == m and x.get("group") == t), {})
            cells.append(
                f"{pct(r.get('mean_core_mass'), 1)} core<br>"
                f"<span class='ci'>n = {e(r.get('n_images', '-'))} photos</span>")
        body.append(cells)
    p.append(table(["Skin tone"] + [f"{LABEL[m]} attention" for m in MODELS], body))
    p.append(callout("warn", "The well-powered result is weaker than the first hint",
        "With all 150 photos: <b>AdaFace</b> dark 14.0% &lt; medium 19.6% &lt; light 23.6%; "
        "<b>ArcFace</b> is essentially flat (42.5 / 45.2 / 43.4%); <b>EdgeFace</b> runs the "
        "<i>opposite</i> way (dark 18.6% &gt; light 16.6% &gt; medium 13.6%). An early "
        "13-image sample suggested dark faces drew less attention in all three; the full data "
        "does not support that. Keep the FMR gap as the finding and attention as descriptive."))

    # ---- reconciliation ----
    p.append("<h3>8.5 Why occlusion and Grad-CAM disagree</h3>")
    p.append(table(
        ["", "Occlusion sensitivity", "Grad-CAM"],
        [["<b>Question</b>", "What happens if I remove this region?",
          "Where was the internal signal strongest?"],
         ["<b>Type</b>", "Causal intervention (re-score the pair)",
          "Post-hoc gradient saliency (no intervention)"],
         ["<b>Result here</b>", "Eyes &gt; nose &gt; mouth &gt; cheeks in all 3",
          "Rest of frame holds 44&ndash;75% of the mass"],
         ["<b>Why they differ</b>", "Only 5 face regions were ever covered",
          "The 'rest' bucket includes the face/background boundary where gradients are "
          "naturally large, plus hair, hats and lighting artefacts"],
         ["<b>Trust</b>", "<b>Trust this one</b> for causal claims",
          "Use as a descriptive picture of internal signal"]],
        "kv"))
    p.append(callout("ok", "Reconciliation in one sentence",
        "Both agree on the coarse direction &mdash; the identity-bearing centre carries the "
        "decision &mdash; but occlusion is the only one that proves it. Where they conflict, "
        "trust occlusion. EdgeFace is the clearest example: its Grad-CAM map is the most "
        "diffuse, yet occlusion shows it relies on the eyes <i>most</i> (&minus;0.083)."))

    p.append("<h3>8.6 Where the Grad-CAM outputs live</h3>")
    p.append(table(
        ["Path", "Contents"],
        [[f"<code>{m}_gradcam/</code>",
          "150 heatmaps, 5 ethnicity contact sheets, <code>attention_all.csv</code>, "
          "<code>attention_by_ethnicity.csv</code>, self-contained <code>index.html</code>"]
         for m in MODELS] +
        [["<code>results/gradcam/</code>",
          "13-image curated gallery, per-model HTML pages, "
          "<code>gradcam_attention_full.csv</code> (450 rows), summary tables"],
         ["<code>GRADCAM_ETHNICITY_REPORT.html</code>",
          "Standalone cross-model ethnicity answer document"]],
    ))
    p.append("</section>")
    return "".join(p)


def build_skintone(d) -> str:
    p = section(
        "s9", "09", "Skin tone: why self-annotation was used",
        "The requirement asks for a skin-tone dimension, but a measured colour value and a "
        "person's own description of their skin tone are not the same thing. Both were computed "
        "and compared; the self-annotation is what FR18 uses.")
    t = d["tone_cmp"]
    if t:
        diffs = [abs(float(r["difference_auto_minus_self"])) for r in t
                 if r.get("difference_auto_minus_self")]
        exact = sum(1 for r in t if str(r.get("agreement", "")).startswith("exact"))
        within2 = sum(1 for r in t if r.get("agreement") == "within_2")
        p.append(table(
            ["Check", "Result"],
            [["Participants compared", str(len(t))],
             ["Mean absolute difference (Monk steps)", num(sum(diffs) / len(diffs)) if diffs else "-"],
             ["Exact agreement", str(exact)],
             ["Within &plusmn;2 steps", str(within2)],
             ["Spearman(self, pixel-measured)", "&minus;0.05, p = 0.73 (no correlation)"],
             ["Spearman(ITA proxy, self)", "&minus;0.34, p = 0.016 (weak rank agreement)"]],
            "kv"))
    p.append(callout("warn", "The automatic proxy does not track the self-label",
        "Only 1 of 50 exact matches, a mean absolute gap of 2.68 Monk steps, and essentially "
        "zero rank correlation between the self-annotation and the pixel-measured tone. "
        "Lighting, camera white balance and the choice of cheek patch all move the measured "
        "value. Using the automatic label would have answered a different question. "
        "<b>All skin-tone fairness tests therefore use the self-annotated Monk labels.</b>"))
    p.append(figure(RES / "skin_tone_self_vs_auto.png",
                    "Self-annotated Monk tone vs pixel-measured tone (scatter)."))
    p.append(figure(RES / "FIG_embedding_pca_tsne.png",
                    "Embedding visualisation (PCA / t-SNE) used for dataset sanity checks.",
                    cls="wide"))
    p.append("</section>")
    return "".join(p)


def build_findings() -> str:
    p = section(
        "s10", "10", "Final findings and conclusions",
        "This is the terminating answer: what the project established, what it suggests, and "
        "what it cannot claim.")
    items = [
        ("ok", "1. A false-match-rate disparity by ethnicity is real in this cohort.",
         "Detected in 3/3 models with subject-clustered bootstrap intervals excluding 0. "
         "Madheshi is clearly worst in ArcFace (6.7%) and AdaFace (6.4%); EdgeFace's Newar "
         "(3.95%) / Madheshi (3.70%) ordering is a one-pair near-tie. Chettri is best or "
         "near-best in all three. The gap survives per-group threshold calibration, so it is "
         "about score separation, not threshold placement."),
        ("ok", "2. The sex gap is the most consistent demographic result.",
         "Detected in 3/3 models with Female worst in every one."),
        ("ok", "3. All three models depend on the same facial regions.",
         "Occlusion sensitivity gives eyes > nose > mouth > cheeks in ArcFace, AdaFace and "
         "EdgeFace. This is the causal XAI evidence; Grad-CAM is a noisier, descriptive view."),
        ("warn", "4. The skin-tone result is suggestive only.",
         "FMR gaps detected in 3/3 models, with dark worst for AdaFace and EdgeFace (~3.7%), "
         "but the dark group is 4 participants / 12 photos. The medium-vs-light comparison "
         "(38 vs 8) barely differs. Report as secondary."),
        ("neutral", "5. No TAR disparity was detectable.",
         "TAR is 1.000 in essentially every group, so no accept-rate gap reaches significance "
         "(permutation p 0.27-1.00). This is underpowered, not proof of equal performance."),
        ("neutral", "6. Age shows no consistent effect.",
         "A gap is detected in 3/3 models but the worst band differs by model; with three "
         "self-reported bands there is no age-gradient claim to make."),
        ("neutral", "7. Grad-CAM attention does not explain the bias.",
         "ArcFace concentrates ~44% on the identity centre; AdaFace and EdgeFace ~20% and put "
         "70-75% on the rest of the frame. Per-ethnicity and per-skin-tone attention patterns "
         "do not consistently track the FMR ranking. Treat them as description."),
        ("warn", "8. One unusually confusable participant can move a group rate.",
         "Quality stratification shows the disparity survives some blur strata but not all, "
         "and false matches concentrate in a single participant in some strata. With 10 people "
         "per group this is the main threat to the conclusion."),
        ("neutral", "9. The name of the worst group in EdgeFace changed between runs.",
         "The 26 October 2026 run (42 participants) had Madheshi worst in all three models. "
         "The final 50-participant, five-balanced-group run has Newar nominally ahead in "
         "EdgeFace by one false match (16 vs 15 of 405). The dataset, the pair set and the "
         "group membership all changed; the <i>gap</i> is still detected but no individual "
         "group coefficient is significant in the cluster-robust model. See section 5, "
         "&ldquo;Why the EdgeFace worst group changed between runs&rdquo;. The old sentence "
         "&ldquo;Madheshi is worst in all three models&rdquo; must not be carried into the "
         "final write-up."),
    ]
    for kind, title, text in items:
        p.append(f'<div class="concl {kind}"><h4>{e(title)}</h4><p>{text}</p></div>')
    p.append(callout("info", "One-sentence conclusion",
        "On a balanced 50-person Nepali cohort, three off-the-shelf face verification models "
        "make significantly more false matches for some demographic groups than others &mdash; "
        "most consistently Madheshi and Female &mdash; while all three rely on the same "
        "identity-bearing facial regions; the disparity is in how well scores separate people, "
        "not in where the decision threshold sits, and the available explainability evidence "
        "describes but does not explain it."))
    p.append("</section>")
    return "".join(p)


def build_limitations() -> str:
    p = section(
        "s11", "11", "Limitations and ethics",
        "Stating these explicitly is part of the result, not an appendix. Every claim above "
        "should be read with these in mind.")
    lim = [
        "<b>Small groups.</b> Ten participants per ethnicity; the dark skin-tone group has only "
        "4. Confidence intervals are wide and one person can dominate a rate.",
        "<b>One session, one device.</b> No cross-session, cross-camera or longitudinal claim. "
        "Absolute accuracy is optimistic.",
        "<b>Underpowered for TAR.</b> With 150 genuine pairs and most groups at TAR 1.000, only "
        "a very large accept-rate disparity could be detected.",
        "<b>No metric below FMR 1%.</b> TAR at FMR 0.1% is omitted; the impostor pair count is "
        "roughly an order of magnitude too small for that operating point.",
        "<b>Pairs are not independent.</b> The bootstrap resamples at subject level; raw pair "
        "counts overstate the effective sample size.",
        "<b>Age is a three-band self-report</b>, not a number, so no age-gradient analysis.",
        "<b>Skin tone is a coarse self-report.</b> An ITA/pixel proxy was tried and did not "
        "track the self-label (Spearman &minus;0.34, p 0.016, weak).",
        "<b>Ethnicity is self-reported, never inferred.</b> Group sizes reflect recruitment, "
        "not the population, and the five groups are not a complete picture of Nepal.",
        "<b>Models are not independent replications.</b> Same images, correlated errors.",
        "<b>Grad-CAM is post-hoc.</b> It cannot tell us what a model saw during training; the "
        "training data is not available.",
        "<b>Pretrained models are black boxes.</b> No fine-tuning or retraining was done, which "
        "is appropriate for an audit but limits causal claims about architecture.",
    ]
    p.append("<h3>11.1 Methodological limitations</h3><ul>" +
             "".join(f"<li>{x}</li>" for x in lim) + "</ul>")
    p.append("<h3>11.2 Ethics and data handling</h3>")
    p.append("""
<ul>
 <li>All demographic attributes are <b>self-reported</b>. Nothing about ethnicity, sex, age or
     skin tone is inferred from a face.</li>
 <li>Every image is renamed to <code>P###_&lt;angle&gt;.jpg</code> before any model sees it.
     The <code>metadata/private/id_map.csv</code> linking IDs to source labels is kept outside
     the public metadata directory.</li>
 <li>Consent is recorded per participant in <code>metadata/participants.csv</code>
     (<code>consent=yes</code>, <code>self_reported=yes</code>).</li>
 <li>Deleting a participant moves their files to <code>data/_removed/</code> rather than
     discarding them, and IDs are stable so no other person's labels can drift.</li>
 <li>The models were <b>not</b> retrained on participant photos. No biometric template is
     stored beyond the 512-d embeddings used for scoring.</li>
</ul>
""")
    p.append(callout("warn", "Ethics approval statement",
        "The ethics approval reference in <code>FAIRNESS_REPORT.md</code> is intentionally left "
        "blank for the author to complete before submission. An invented reference number is "
        "worse than no statement."))
    p.append("</section>")
    return "".join(p)


def build_requirements(d) -> str:
    p = section(
        "s12", "12", "Requirements traceability: FR1&ndash;FR20 (final status)",
        "The plan originally marked FR2, FR3 and FR18 as blocked or partial. All three were "
        "closed by the final 50-participant run and the complete self-annotated Monk tone file.")
    frs = [
        ("FR1", "Participant identification (anonymised ID)", "Done",
         "Stable IDs P001&ndash;P050, private <code>id_map.csv</code>"),
        ("FR2", "Demographic recording (4 fields)", "Done",
         "Was partial; now ethnicity, sex, age band + self-annotated skin tone for all 50"),
        ("FR3", "3&ndash;5 usable images per participant, ~50 people", "Done",
         "Was partial (42); now <b>50 participants / 150 usable images</b>, 3 angles each"),
        ("FR4", "Data validation", "Done", "<code>check_collection.py</code>, inventory + QC reports"),
        ("FR5", "Face detection", "Done", "SCRFD-10GF <code>det_10g.onnx</code>"),
        ("FR6", "Face alignment", "Done", "<code>face_align.norm_crop</code> 112&times;112"),
        ("FR7", "Quality control", "Done", "Exclusions logged in <code>metadata/</code>"),
        ("FR8", "ArcFace embeddings", "Done", "512-d L2-normalised"),
        ("FR9", "AdaFace embeddings", "Done", "512-d L2-normalised"),
        ("FR10", "EdgeFace embeddings", "Done", "512-d L2-normalised"),
        ("FR11", "Genuine pair generation", "Done", "150 genuine pairs"),
        ("FR12", "Impostor pair generation", "Done", "11,025 exhaustive cross-identity pairs"),
        ("FR13", "Similarity calculation", "Done", "Cosine similarity"),
        ("FR14", "Verification metrics FMR/FNMR/TAR, ROC, DET", "Done",
         "Plus EER, d&prime;, AUC, subject-clustered bootstrap CIs"),
        ("FR15", "Ethnicity analysis", "Done", "Section 5a"),
        ("FR16", "Gender analysis", "Done", "Section 5b"),
        ("FR17", "Age analysis", "Done", "Three self-reported bands, section 5c"),
        ("FR18", "Skin tone analysis", "Done",
         "<b>Was blocked</b>; unblocked with the self-annotated Monk file, section 5d"),
        ("FR19", "Cross-model comparison", "Done", "Kendall &tau;, rank tables, section 6"),
        ("FR20", "Occlusion-based sensitivity analysis", "Done", "Section 7"),
    ]
    body = [[f"<b>{a}</b>", e(b), f'<span class="tag ok">{c}</span>', note]
            for a, b, c, note in frs]
    p.append(table(["ID", "Requirement", "Status", "Evidence"], body))
    p.append("<h3>12.1 Work beyond the requirements</h3>")
    p.append(table(
        ["Extra deliverable", "Where"],
        [["Grad-CAM XAI on all 450 crops (incl. ArcFace ONNX&rarr;torch conversion)",
          "Section 8, <code>&lt;model&gt;_gradcam/</code>"],
         ["Per-ethnicity Grad-CAM attention + contact sheets", "Section 8.3"],
         ["Self-annotated vs automatic skin-tone reliability study", "Section 9"],
         ["Linear probing, same-group score analysis, quality stratification, cluster-robust checks",
          "Section 6"],
         ["Self-contained HTML viewers for every output (no broken image links)",
          "Deliverables index below"]],
    ))
    p.append("</section>")
    return "".join(p)


def build_reproduce() -> str:
    p = section(
        "s13", "13", "Deliverables index and how to reproduce",
        "Every number in this report comes from a file in <code>results/</code> or "
        "<code>&lt;model&gt;_gradcam/</code>. The report itself is regenerated by "
        "<code>src/final_report.py</code>.")
    p.append("<h3>13.1 Reproduce</h3>")
    p.append("""<pre><code># from the project root, in the .torchenv environment
./.torchenv/Scripts/python.exe src/build_roster.py
./.torchenv/Scripts/python.exe src/materialise_dataset.py
# annotate in ANNOTATE.html, then import, then validate
./.torchenv/Scripts/python.exe src/import_annotation.py
./.torchenv/Scripts/python.exe src/check_collection.py

bash run_all.sh                                   # full verification + fairness tail
./.torchenv/Scripts/python.exe src/merge_skin_tone.py --annotation "skin_tone_annotation (1).csv"
./.torchenv/Scripts/python.exe src/fairness_report.py --out FAIRNESS_REPORT.md
./.torchenv/Scripts/python.exe src/gradcam_xai.py   # gallery + full attention pass
./.torchenv/Scripts/python.exe src/gradcam_all.py   # all 450 per-photo heatmaps + per-ethnicity report
./.torchenv/Scripts/python.exe src/final_report.py  # THIS report</code></pre>""")
    p.append("<h3>13.2 Key deliverables</h3>")
    docs = [
        ("FINAL_PROJECT_REPORT.html", "This document &mdash; the terminating report"),
        ("FAIRNESS_REPORT.md", "Full statistical fairness report (sections 1&ndash;13)"),
        ("GRADCAM_ETHNICITY_REPORT.html", "What each model looks at, ethnicity by ethnicity"),
        ("results/gradcam/GRADCAM_XAI.html", "Curated Grad-CAM gallery + occlusion reconciliation"),
        ("arcface_gradcam/index.html", "All 150 ArcFace heatmaps, self-contained"),
        ("adaface_gradcam/index.html", "All 150 AdaFace heatmaps, self-contained"),
        ("edgeface_gradcam/index.html", "All 150 EdgeFace heatmaps, self-contained"),
        ("DATA_COLLECTION.md", "Field procedure"),
        ("FINAL_DATASET_USED.html", "The exact 50 people and 150 crops used for every result"),
        ("MEETING_SCRIPTS.html", "Slide-by-slide speaking script"),
        ("OUTPUTS_GUIDE.html", "Guide to every output file"),
        ("CODE_GUIDE.md", "What every script does, in order"),
    ]
    body = [[f'<a href="{e(f)}"><code>{e(f)}</code></a>', desc] for f, desc in docs]
    p.append(table(["File", "What it is"], body))
    p.append(callout("info", "About the links",
        "Links are relative to the project root and work when this file is opened from the "
        "project folder. All images inside the report are embedded, so no image link can break."))
    p.append('<p class="footer">End of report &middot; generated from the result tables on '
             + datetime.now().strftime("%d %B %Y") + '.</p>')
    p.append("</section>")
    return "".join(p)


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------

CSS = """
:root{
  --ink:#1b2330; --muted:#5d6a7d; --line:#dfe5ee; --bg:#f5f7fa; --panel:#fff;
  --accent:#1f5fa8; --accent2:#0d7c66; --warn:#a8641b; --soft:#eef3fa;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:"Segoe UI",system-ui,-apple-system,Roboto,Helvetica,Arial,sans-serif;
  font-size:15px;line-height:1.65}
.layout{display:flex;max-width:1500px;margin:0 auto;gap:28px;padding:0 20px}
nav.toc{position:sticky;top:0;align-self:flex-start;height:100vh;overflow-y:auto;
  width:238px;flex:0 0 238px;padding:24px 12px 40px 0;font-size:13px}
nav.toc .brand{font-weight:700;font-size:14px;color:var(--accent);margin-bottom:14px;
  padding-bottom:10px;border-bottom:2px solid var(--accent)}
nav.toc a{display:block;padding:5px 9px;color:var(--muted);text-decoration:none;
  border-left:2px solid transparent;border-radius:0 4px 4px 0}
nav.toc a:hover{background:var(--soft);color:var(--accent);border-left-color:var(--accent)}
nav.toc a.sub{padding-left:22px;font-size:12px}
main{flex:1;min-width:0;padding:24px 0 80px}
.cover{background:linear-gradient(135deg,#12365f 0%,#1f5fa8 55%,#0d7c66 100%);
  color:#fff;padding:38px 40px 34px;border-radius:14px;margin-bottom:30px}
.cover h1{font-size:29px;line-height:1.28;margin:10px 0 8px;font-weight:700}
.cover h1 span{font-size:21px;font-weight:400;opacity:.92}
.eyebrow{font-size:12px;letter-spacing:.14em;text-transform:uppercase;opacity:.82}
.byline{font-size:13px;opacity:.85;margin:0 0 22px}
.cover code{background:rgba(255,255,255,.16);padding:1px 5px;border-radius:3px}
.cards{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:22px}
.card{background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.22);
  border-radius:9px;padding:12px 13px}
.card-k{font-size:11px;text-transform:uppercase;letter-spacing:.1em;opacity:.8}
.card-v{font-size:19px;font-weight:700;margin:3px 0}
.card-s{font-size:11px;opacity:.85;line-height:1.4}
.exec{background:rgba(255,255,255,.97);color:var(--ink);border-radius:10px;padding:18px 22px}
.exec h3{margin:0 0 12px;font-size:16px;color:var(--accent)}
.finding{display:flex;gap:10px;align-items:flex-start;padding:7px 0;
  border-bottom:1px solid #edf0f5;font-size:13.5px;line-height:1.55}
.finding:last-child{border-bottom:0}
.badge{flex:0 0 92px;text-align:center;font-size:10.5px;font-weight:700;
  text-transform:uppercase;letter-spacing:.04em;padding:3px 6px;border-radius:20px;margin-top:2px}
.badge.ok{background:#e2f4ec;color:#0d6b52}
.badge.warn{background:#fdf0de;color:#8d5410}
.badge.neutral{background:#e9eef5;color:#35506f}
section{background:var(--panel);border:1px solid var(--line);border-radius:12px;
  padding:26px 32px 30px;margin-bottom:24px}
h2{font-size:22px;margin:0 0 14px;padding-bottom:10px;border-bottom:2px solid var(--soft);
  display:flex;align-items:baseline;gap:12px}
.secnum{font-size:13px;font-weight:700;color:var(--accent);background:var(--soft);
  padding:3px 8px;border-radius:5px;letter-spacing:.06em}
h3{font-size:17px;margin:26px 0 10px;color:var(--accent)}
h4{font-size:14px;margin:20px 0 8px;color:var(--ink)}
p{margin:9px 0}
.lead{font-size:15px;color:var(--muted);background:var(--soft);padding:12px 16px;
  border-radius:8px;border-left:4px solid var(--accent)}
.muted{color:var(--muted)}
.ci{font-size:11px;color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 16px}
th,td{border:1px solid var(--line);padding:7px 9px;text-align:left;vertical-align:top}
thead th{background:var(--soft);font-weight:650;color:#26384f}
tbody tr:nth-child(even){background:#fafbfd}
table.kv td:first-child{width:190px;background:#fafbfd;font-weight:600}
.callout{border-radius:8px;padding:12px 16px;margin:14px 0;font-size:13.5px;line-height:1.6}
.callout b{display:inline}
.callout.info{background:#eef4fc;border-left:4px solid var(--accent)}
.callout.ok{background:#e9f7f0;border-left:4px solid var(--accent2)}
.callout.warn{background:#fdf4e6;border-left:4px solid var(--warn)}
.callout.neutral{background:#f1f4f8;border-left:4px solid #7b8ca3}
.tag{font-size:11px;padding:2px 8px;border-radius:12px;font-weight:650;white-space:nowrap}
.tag.ok{background:#e2f4ec;color:#0d6b52}
.tag.neutral{background:#e9eef5;color:#35506f}
figure{margin:10px 0 16px}
figure img{width:100%;height:auto;border:1px solid var(--line);border-radius:7px;background:#fff}
figcaption{font-size:12px;color:var(--muted);margin-top:5px;text-align:center}
figure.wide img{max-width:900px;display:block;margin:0 auto}
.twocol,.threecol{display:grid;gap:14px;align-items:start}
.twocol{grid-template-columns:1fr 1fr}
.threecol{grid-template-columns:repeat(3,1fr)}
.missing{color:#b00;font-size:12px}
.flow{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:16px 0}
.stage{display:flex;gap:9px;background:var(--soft);border:1px solid var(--line);
  border-radius:8px;padding:11px}
.stage-n{flex:0 0 24px;height:24px;border-radius:50%;background:var(--accent);color:#fff;
  font-size:12px;font-weight:700;display:flex;align-items:center;justify-content:center}
.stage-b{font-size:12.5px;line-height:1.45}
.stage-d{color:var(--muted);margin:3px 0}
.stage code{font-size:10.5px;color:var(--accent)}
ol.steps{padding-left:20px;font-size:14px}
ol.steps li{margin-bottom:10px}
.ethblock{border:1px solid var(--line);border-left:4px solid var(--accent);
  border-radius:9px;padding:6px 20px 16px;margin:18px 0;background:#fcfdff}
.ethblock h4{font-size:16px;color:var(--accent);margin-top:14px}
.reading{font-size:13.5px;background:var(--soft);padding:9px 13px;border-radius:6px}
.concl{border:1px solid var(--line);border-radius:9px;padding:13px 18px;margin:12px 0;
  background:#fcfdff}
.concl h4{margin:0 0 6px;font-size:15px}
.concl p{margin:0;font-size:13.5px;color:#3d4a5c}
.concl.ok{border-left:4px solid var(--accent2)}
.concl.warn{border-left:4px solid var(--warn)}
.concl.neutral{border-left:4px solid #7b8ca3}
ul{font-size:14px}li{margin-bottom:6px}
pre{background:#12203a;color:#e6edf7;padding:16px 20px;border-radius:8px;overflow-x:auto;
  font-size:12px;line-height:1.6}
pre code{font-family:Consolas,Menlo,monospace}
a{color:var(--accent)}
.footer{text-align:center;color:var(--muted);font-size:12px;margin-top:26px}
@media(max-width:1100px){
  .cards{grid-template-columns:repeat(2,1fr)}
  .flow{grid-template-columns:repeat(2,1fr)}
  .threecol{grid-template-columns:1fr 1fr}
  nav.toc{display:none}
}
@media print{
  body{background:#fff} nav.toc{display:none} section{break-inside:avoid;border:0;padding:0}
  .cover{background:#12365f !important;-webkit-print-color-adjust:exact}
}
"""

TOC = [
    ("top", "Executive summary", False),
    ("s1", "01 &nbsp;What this project set out to do", False),
    ("s2", "02 &nbsp;Dataset and field procedure", False),
    ("s3", "03 &nbsp;Pipeline", False),
    ("s4", "04 &nbsp;Overall verification performance", False),
    ("s5", "05 &nbsp;Fairness findings by attribute", False),
    ("s5a", "&nbsp;&nbsp;Ethnicity", True),
    ("s5b", "&nbsp;&nbsp;Sex", True),
    ("s5c", "&nbsp;&nbsp;Age band", True),
    ("s5d", "&nbsp;&nbsp;Skin tone", True),
    ("s5h", "&nbsp;&nbsp;Why EdgeFace changed", True),
    ("s6", "06 &nbsp;Robustness checks", False),
    ("s6e", "&nbsp;&nbsp;Within-group test", True),
    ("s7", "07 &nbsp;Occlusion sensitivity", False),
    ("s8", "08 &nbsp;Grad-CAM explainability", False),
    ("s8a", "&nbsp;&nbsp;Per ethnic group", True),
    ("s9", "09 &nbsp;Skin-tone methodology", False),
    ("s10", "10 &nbsp;Final findings", False),
    ("s11", "11 &nbsp;Limitations and ethics", False),
    ("s12", "12 &nbsp;Requirements FR1&ndash;FR20", False),
    ("s13", "13 &nbsp;Deliverables &amp; reproduce", False),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="FINAL_PROJECT_REPORT.html")
    args = ap.parse_args()

    d = load_all()
    print(f"Loaded {len(d['participants'])} participants, {len(d['eligible'])} crops.")

    nav = "".join(
        f'<a class="{"sub" if sub else ""}" href="#{sid}">{text}</a>'
        for sid, text, sub in TOC
    )
    body = "".join([
        build_cover(d),
        build_overview(),
        build_dataset(d),
        build_pipeline(d),
        build_performance(d),
        build_fairness(d),
        build_robustness(d),
        build_occlusion(d),
        build_gradcam(d),
        build_skintone(d),
        build_findings(),
        build_limitations(),
        build_requirements(d),
        build_reproduce(),
    ])
    doc = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Final Project Report - Fairness & Explainability of Face Verification</title>'
        f"<style>{CSS}</style></head><body>"
        f'<div class="layout"><nav class="toc"><div class="brand">CONTENTS</div>{nav}</nav>'
        f"<main>{body}</main></div></body></html>"
    )
    out = ROOT / args.out
    out.write_text(doc, encoding="utf-8")
    print(f"Wrote {out} ({len(doc)/1024/1024:.2f} MB, {doc.count('<section')} sections, "
          f"{doc.count('data:image/')} inline images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
